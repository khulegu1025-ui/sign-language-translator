"""Automatic start/end detection of movement segments (motion signs) from hand motion energy.

Energy = (wrist speed + mean fingertip speed relative to the wrist) of the fastest visible hand,
measured in shoulder widths per second (hand-size estimate when the shoulders are not visible),
smoothed with a short exponential average.

Speeds are measured over a ~0.15 s baseline instead of frame to frame. Landmark jitter is noise, so
a 4-5 frame baseline divides its contribution by ~4 while real movement is measured the same.
Measured on a still hand with typical MediaPipe jitter: frame-to-frame energy 0.37 (close to the
start threshold, so static letters kept being paused as "moving"); 0.15 s baseline: 0.07, and 0.14
at twice that jitter.

A second signal, ``palm_energy``, is the speed of the palm centre (wrist + knuckles) only. Those
landmarks are stable, while fingertips wobble when MediaPipe is unsure of curled or hidden fingers
(recorded C, M, X, O frames move up to 0.1 palm widths per frame with the hand held still). The
engine pauses static letters, and counts a "bounce" for double letters, only on whole-hand
movement (``hand_moving``); finger-only movement still cuts motion-sign clips (e.g. NO).

Hysteresis: a segment starts after 2 frames above ``start_thr`` and ends when the energy stays below
``start_thr * stop_ratio`` for ``end_still_s``, the hands disappear for ``lost_s``, or ``max_dur``
is reached. The last ``pre_roll_s`` seconds before the start are included (pre-roll), which covers
the ~0.2 s it takes to detect a movement. The same class is used live *and* by the recorder, so
training clips are cut exactly the way live clips are.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..detection import SHOULDER_L, SHOULDER_R, FrameObservation
from ..features import palm_scale
from ..sequence import SHOULDER_PER_PALM

TIPS = (4, 8, 12, 16, 20)
PALM = (0, 5, 9, 13, 17)


@dataclass
class ClipFrame:
    hands: np.ndarray      # (2, 21, 3) slot 0 = right, slot 1 = left, NaN = absent
    pose: np.ndarray       # (33, 4), NaN = absent
    t: float


def frame_from_observation(obs: FrameObservation) -> ClipFrame:
    hands = np.full((2, 21, 3), np.nan)
    for h in obs.hands:
        slot = 1 if h.is_left else 0
        if np.all(np.isnan(hands[slot])):          # keep the first hand per slot
            hands[slot] = h.landmarks
    pose = obs.pose if obs.pose is not None else np.full((33, 4), np.nan)
    return ClipFrame(hands, pose, obs.timestamp)


@dataclass
class Segment:
    hands: np.ndarray      # (T, 2, 21, 3)
    pose: np.ndarray       # (T, 33, 4)
    t: np.ndarray          # (T,)
    width: int
    height: int
    peak_energy: float
    peak_palm_energy: float = 0.0     # whole-hand movement (a real bounce/slide, not finger wobble)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])


class MotionSegmenter:
    def __init__(self, start_thr: float = 0.4, stop_ratio: float = 0.5, min_dur: float = 0.3,
                 max_dur: float = 4.0, end_still_s: float = 0.25, lost_s: float = 0.35,
                 pre_roll_s: float = 0.3, tau_s: float = 0.08, baseline_s: float = 0.15):
        self.start_thr, self.stop_ratio = start_thr, stop_ratio
        self.baseline_s = baseline_s
        self._hist: deque[ClipFrame] = deque(maxlen=16)
        self.min_dur, self.max_dur = min_dur, max_dur
        self.end_still_s, self.lost_s = end_still_s, lost_s
        self.tau_s = tau_s
        self.pre_roll_s = pre_roll_s
        self._pre: deque[ClipFrame] = deque(maxlen=256)
        self.reset()

    def reset(self) -> None:
        self.energy = 0.0
        self.palm_energy = 0.0
        self.active = False
        self._prev: ClipFrame | None = None
        self._hist.clear()
        self._frames: list[ClipFrame] = []
        self._above = 0
        self._still = 0.0
        self._lost = 0.0
        self._peak = 0.0
        self._peak_palm = 0.0
        self._pre.clear()

    # -------------------------------------------------------------------------------------------
    @staticmethod
    def _scale(frame: ClipFrame, width: int, height: int) -> float:
        p = frame.pose
        if np.all(np.isfinite(p[[SHOULDER_L, SHOULDER_R], :2])) and np.all(p[[SHOULDER_L, SHOULDER_R], 3] > 0.5):
            d = np.hypot((p[SHOULDER_L, 0] - p[SHOULDER_R, 0]) * width, (p[SHOULDER_L, 1] - p[SHOULDER_R, 1]) * height)
            if d > 1:
                return float(d)
        for s in range(2):
            h = frame.hands[s]
            if np.all(np.isfinite(h)):
                iso = h * np.array([width, height, width])
                return max(palm_scale(iso - iso[0]) * SHOULDER_PER_PALM, 1.0)
        return 0.4 * height

    def _raw_energy(self, prev: ClipFrame, cur: ClipFrame, width: int, height: int) -> tuple[float, float]:
        """(full energy, palm-centre energy) between two frames, in shoulder widths per second."""
        dt = cur.t - prev.t
        if dt <= 1e-4:
            return 0.0, 0.0
        k = np.array([width, height])
        best, best_palm = 0.0, 0.0
        for s in range(2):
            a, b = prev.hands[s], cur.hands[s]
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                continue
            wa, wb = a[0, :2] * k, b[0, :2] * k
            v_wrist = np.linalg.norm(wb - wa) / dt
            ra = (a[list(TIPS), :2] - a[0, :2]) * k
            rb = (b[list(TIPS), :2] - b[0, :2]) * k
            v_fingers = float(np.mean(np.linalg.norm(rb - ra, axis=1))) / dt
            v_palm = float(np.linalg.norm((b[list(PALM), :2].mean(0) - a[list(PALM), :2].mean(0)) * k)) / dt
            best = max(best, v_wrist + v_fingers)
            best_palm = max(best_palm, v_palm)
        scale = self._scale(cur, width, height)
        return best / scale, best_palm / scale

    @property
    def stop_thr(self) -> float:
        return self.start_thr * self.stop_ratio

    @property
    def hand_moving(self) -> bool:
        """The whole hand is moving right now (palm centre faster than the "still" threshold)."""
        return self.palm_energy >= self.stop_thr

    def _reference(self, t: float) -> ClipFrame | None:
        """Newest earlier frame at least ``baseline_s`` old (else the oldest one kept)."""
        while self._hist and t - self._hist[0].t > max(0.4, 3 * self.baseline_s):
            self._hist.popleft()
        ref = None
        for f in self._hist:                       # oldest -> newest
            if t - f.t >= self.baseline_s - 1e-3:
                ref = f
            else:
                break
        if ref is None and self._hist:
            ref = self._hist[0]
        return ref

    # -------------------------------------------------------------------------------------------
    def update(self, frame: ClipFrame, width: int, height: int) -> Segment | None:
        """Feed one frame. Returns a finished Segment when a movement just ended, else None."""
        prev = self._prev
        self._prev = frame
        if prev is not None:
            dt = max(frame.t - prev.t, 0.0)
            ref = self._reference(frame.t)
            raw, raw_palm = self._raw_energy(ref, frame, width, height) if ref is not None else (0.0, 0.0)
            a = 1.0 - math.exp(-dt / self.tau_s) if dt > 0 else 1.0
            self.energy += a * (raw - self.energy)
            self.palm_energy += a * (raw_palm - self.palm_energy)
        else:
            dt = 0.0
        self._hist.append(frame)
        any_hand = bool(np.any(np.all(np.isfinite(frame.hands.reshape(2, -1)), axis=1)))
        if not any_hand:
            self.energy *= 0.5
            self.palm_energy *= 0.5

        if not self.active:
            self._pre.append(frame)
            while frame.t - self._pre[0].t > self.pre_roll_s:
                self._pre.popleft()
            self._above = self._above + 1 if (self.energy >= self.start_thr and any_hand) else 0
            if self._above >= 2:
                self.active = True
                self._frames = list(self._pre)
                self._still = self._lost = 0.0
                self._peak = self.energy
                self._peak_palm = self.palm_energy
            return None

        self._frames.append(frame)
        self._peak = max(self._peak, self.energy)
        self._peak_palm = max(self._peak_palm, self.palm_energy)
        self._still = self._still + dt if self.energy < self.stop_thr else 0.0
        self._lost = self._lost + dt if not any_hand else 0.0
        duration = frame.t - self._frames[0].t
        if self._still >= self.end_still_s or self._lost >= self.lost_s or duration >= self.max_dur:
            return self._finish(width, height)
        return None

    def _finish(self, width: int, height: int) -> Segment | None:
        frames = self._frames
        self.active, self._frames, self._above = False, [], 0
        self._pre.clear()
        if len(frames) < 4:
            return None
        t = np.array([f.t for f in frames])
        if t[-1] - t[0] < self.min_dur:
            return None
        hands = np.stack([f.hands for f in frames])
        present = np.any(np.all(np.isfinite(hands.reshape(len(frames), 2, -1)), axis=2), axis=1)
        if present.mean() < 0.5:
            return None
        return Segment(hands, np.stack([f.pose for f in frames]), t, width, height, self._peak,
                       self._peak_palm)
