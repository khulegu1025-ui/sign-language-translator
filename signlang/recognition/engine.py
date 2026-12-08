"""Recognition engine: runs static letters and motion signs together, no mode switching.

Per frame:
  1. pick the signing hand (dominant hand if visible, else the visible one; left/right labels are
     already stabilised by the detector's HandTracker);
  2. static model -> probabilities -> StaticDecoder (smoothing, unknown, hold, release);
  3. every frame also feeds the MotionSegmenter; while the whole hand moves, static letters are
     paused (finger wobble on a held letter does not count as movement);
  4. when a movement ends, the motion model classifies the clip. An accepted word/letter is
     emitted; the hand shape it ends in is blocked until the hand changes, and a static letter
     typed just before the movement started (the sign's starting hand shape) is retracted.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .. import config
from ..config import Settings
from ..detection import FrameObservation, HandObservation
from ..features import FeatureError
from .quality import hand_hints
from .segmenter import MotionSegmenter, frame_from_observation
from .smoothing import StaticDecoder


@dataclass
class Event:
    kind: str            # "letter" | "word" | "command" | "retract"
    text: str
    confidence: float
    source: str          # "static" | "motion"


@dataclass
class EngineOutput:
    obs: FrameObservation
    state: str = "no_hand"
    label: str | None = None
    top_label: str | None = None
    confidence: float = 0.0
    progress: float = 0.0
    motion_active: bool = False
    motion_energy: float = 0.0
    events: list[Event] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    top3: list[tuple[str, float]] = field(default_factory=list)
    last_motion: tuple[str, float, bool] | None = None
    compute_ms: float = 0.0


class RecognitionEngine:
    RETRACT_WINDOW_S = 0.5

    def __init__(self, settings: Settings, static_model=None, motion_model=None):
        self.static_model = static_model
        self.motion_model = motion_model
        self.settings = settings
        self._recent_static: deque[tuple[str, float]] = deque(maxlen=6)
        self._no_pose_since: float | None = None
        self._unknown_since: float | None = None
        self.last_motion: tuple[str, float, bool] | None = None
        self.apply_settings(settings)

    # -------------------------------------------------------------------------------------------
    def apply_settings(self, s: Settings) -> None:
        self.settings = s
        classes = self.static_model.classes if self.static_model is not None else []
        suppressed: set[str] = set()
        if not s.gesture_commands:
            suppressed |= set(config.COMMAND_GESTURES)
        if self.motion_model is not None and s.enable_motion:
            # J and Z are recognised from movement when the motion model knows them
            suppressed |= self.motion_model.letter_classes & set(config.MOTION_LETTERS)
        self.decoder = StaticDecoder(classes, s.static_min_confidence, s.static_min_margin,
                                     s.hold_seconds, suppressed=suppressed & set(classes))
        self.segmenter = MotionSegmenter(start_thr=s.motion_start_threshold)

    def reset(self) -> None:
        self.decoder.reset()
        self.segmenter.reset()
        self._recent_static.clear()

    # -------------------------------------------------------------------------------------------
    def _signing_hand(self, obs: FrameObservation) -> HandObservation | None:
        if not obs.hands:
            return None
        if len(obs.hands) == 1:
            return obs.hands[0]
        want_left = self.settings.dominant_hand == "left"
        return obs.hand(want_left) or obs.hands[0]

    def process(self, obs: FrameObservation) -> EngineOutput:
        t0 = time.perf_counter()
        out = EngineOutput(obs=obs)
        now = obs.timestamp
        hand = self._signing_hand(obs)

        # ---- motion segmentation (always on: it also pauses static letters while moving) -------
        seg = self.segmenter.update(frame_from_observation(obs), obs.width, obs.height)
        out.motion_active, out.motion_energy = self.segmenter.active, self.segmenter.energy

        # ---- static letters --------------------------------------------------------------------
        probs = None
        if hand is not None and self.static_model is not None:
            try:
                feats = self.static_model.features(hand.landmarks, obs.width, obs.height, hand.is_left)
                probs = self.static_model.predict_proba(feats)
                order = np.argsort(probs)[::-1][:3]
                out.top3 = [(self.static_model.classes[i], float(probs[i])) for i in order]
            except FeatureError:
                probs = None
        dec = self.decoder.update(probs, now, moving=self.segmenter.hand_moving)
        out.state, out.label, out.top_label = dec.state, dec.label, dec.top_label
        out.confidence, out.progress = dec.confidence, dec.progress
        if dec.committed:
            kind = "command" if dec.committed in config.COMMAND_GESTURES else "letter"
            out.events.append(Event(kind, dec.committed, dec.confidence, "static"))
            if kind == "letter":
                self._recent_static.append((dec.committed, now))

        # ---- motion signs -----------------------------------------------------------------------
        if seg is not None:
            if seg.peak_palm_energy >= self.segmenter.start_thr:
                self.decoder.notify_motion()       # a real bounce/slide: a double letter may follow
            if self.motion_model is not None and self.settings.enable_motion:
                p = self.motion_model.predict_clip(seg.hands, seg.pose, seg.t, seg.width, seg.height,
                                                   self.settings.dominant_hand)
                k = int(np.argmax(p))
                label, conf = self.motion_model.classes[k], float(p[k])
                accepted = label != config.NONE_LABEL and conf >= self.settings.motion_min_confidence
                self.last_motion = (label, conf, accepted)
                if accepted:
                    # static letters typed from the sign's start hand shape (or during it): undo,
                    # newest first so the sentence builder can delete them from the end
                    for letter, t_c in reversed(self._recent_static):
                        if t_c >= seg.t[0] - self.RETRACT_WINDOW_S:
                            out.events.append(Event("retract", letter, 1.0, "motion"))
                    self._recent_static.clear()
                    kind = "letter" if label in self.motion_model.letter_classes else "word"
                    out.events.append(Event(kind, label, conf, "motion"))
                    # the hand shape the movement ends in must not be typed as a letter next
                    if dec.label is not None:
                        self.decoder.last_committed, self.decoder.released = dec.label, False
        out.last_motion = self.last_motion

        # ---- hints ----------------------------------------------------------------------------
        out.hints = hand_hints(obs, hand.landmarks if hand is not None else None)
        if hand is None:
            out.hints.insert(0, "Show your hand to the camera")
        if (self.motion_model is not None and self.settings.enable_motion and self.settings.enable_pose
                and hand is not None and obs.pose is None):
            self._no_pose_since = self._no_pose_since or now
            if now - self._no_pose_since > 2.0:
                out.hints.append("Step back so your face and shoulders are visible (for word signs)")
        else:
            self._no_pose_since = None
        if hand is not None and dec.state == "unknown":
            self._unknown_since = self._unknown_since or now
            if now - self._unknown_since > 3.0:
                out.hints.append("Sign not recognised - hold it steady, palm toward the camera")
        else:
            self._unknown_since = None
        out.compute_ms = (time.perf_counter() - t0) * 1000.0
        return out
