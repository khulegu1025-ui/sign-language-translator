"""Stable left/right labels for detected hands, duplicate removal, and pose-guided crop geometry.

Why this exists (measured on the motion clips recorded in Data Studio):
* MediaPipe Hands decides left/right per frame from the hand's appearance. For a fist or a side-on
  hand the label flickers: in one YES clip the signing hand was called "left" in 14% of frames.
  Downstream, hands are stored per side, so a flicker makes the right hand vanish and a phantom
  left hand appear; with two hands that both get the same label, one of them was dropped.
* MediaPipe Pose knows which arm a wrist belongs to, but names sides as if the image were *not*
  mirrored. In the mirrored selfie view, its "left wrist" is the user's right wrist (the hand that
  Hands called right was next to Pose's left wrist in 98% of the recorded frames).

The tracker combines, per hand: Hands' own label (corrected for the mirror setting), which body
wrist the hand is next to (when the body is visible), and the hand's label over the last few
frames. Two hands in one frame always get different labels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .features import palm_scale

# MediaPipe Pose indices, named by Pose's own (non-mirrored) convention
P_SHOULDER_L, P_SHOULDER_R = 11, 12
P_ELBOW_L, P_ELBOW_R = 13, 14
P_WRIST_L, P_WRIST_R = 15, 16
P_PINKY_L, P_PINKY_R = 17, 18
P_INDEX_L, P_INDEX_R = 19, 20
P_HIP_L, P_HIP_R = 23, 24

MP_LOGIT_CAP = 3.0        # Hands' own label: at most this much log-odds per frame
POSE_WEIGHT = 4.0         # body-side evidence when the wrist is clearly next to one arm
VIS_MIN = 0.5


def arm_indices(user_left: bool, mirrored: bool) -> dict[str, int]:
    """Pose landmark indices of the user's left (``user_left``) or right arm."""
    pose_left = user_left != mirrored          # mirrored frame: Pose's "left" is the user's right
    if pose_left:
        return dict(shoulder=P_SHOULDER_L, elbow=P_ELBOW_L, wrist=P_WRIST_L, pinky=P_PINKY_L,
                    index=P_INDEX_L, hip=P_HIP_L)
    return dict(shoulder=P_SHOULDER_R, elbow=P_ELBOW_R, wrist=P_WRIST_R, pinky=P_PINKY_R,
                index=P_INDEX_R, hip=P_HIP_R)


def _visible(pose: np.ndarray | None, i: int) -> bool:
    return pose is not None and bool(np.all(np.isfinite(pose[i, :2]))) and pose[i, 3] >= VIS_MIN


def _iso(xy: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.asarray(xy, dtype=np.float64)[..., :2] * np.array([width, height], dtype=np.float64)


def hand_size_px(landmarks: np.ndarray, width: int, height: int) -> float:
    iso = np.asarray(landmarks, dtype=np.float64) * np.array([width, height, width])
    return max(palm_scale(iso - iso[0]), 1.0)


def same_hand(a: np.ndarray, b: np.ndarray, width: int, height: int, tol: float = 0.35) -> bool:
    """Two detections of one physical hand (MediaPipe sometimes tracks a hand twice)."""
    d = np.linalg.norm(_iso(a, width, height) - _iso(b, width, height), axis=1).mean()
    return d < tol * min(hand_size_px(a, width, height), hand_size_px(b, width, height))


def pose_side_evidence(wrist_px: np.ndarray, size_px: float, pose: np.ndarray | None,
                       width: int, height: int, mirrored: bool) -> float:
    """Log-odds that a hand with this wrist is the user's LEFT hand, from the body skeleton (0 = no idea)."""
    if pose is None:
        return 0.0
    wl, wr = arm_indices(True, mirrored)["wrist"], arm_indices(False, mirrored)["wrist"]
    vl, vr = _visible(pose, wl), _visible(pose, wr)
    reach = 2.5 * size_px                       # pose wrists are approximate; allow ~2 palm widths
    if vl and vr:
        dl = float(np.linalg.norm(wrist_px - _iso(pose[wl], width, height)))
        dr = float(np.linalg.norm(wrist_px - _iso(pose[wr], width, height)))
        if min(dl, dr) > reach:
            return 0.0
        return POSE_WEIGHT * float(np.clip(2.0 * (dr - dl) / max(dl + dr, 1e-6), -1.0, 1.0))
    for vis, idx, sign in ((vl, wl, 1.0), (vr, wr, -1.0)):
        if vis:
            d = float(np.linalg.norm(wrist_px - _iso(pose[idx], width, height)))
            if d < 0.6 * reach:
                return sign * POSE_WEIGHT * 0.5
    return 0.0


@dataclass
class _Track:
    wrist: np.ndarray       # last wrist position (px)
    size: float             # palm size (px)
    evidence: float         # smoothed log-odds of "user's left hand"
    last_t: float


@dataclass
class TrackedHand:
    landmarks: np.ndarray
    is_left: bool
    score: float
    recovered: bool = False


class HandTracker:
    """Assigns stable user-left / user-right labels to the hands of consecutive frames."""

    def __init__(self, mirrored: bool = True, tau_s: float = 0.25, max_jump: float = 3.0,
                 lost_s: float = 0.4):
        self.mirrored = mirrored
        self.tau_s, self.max_jump, self.lost_s = tau_s, max_jump, lost_s
        self.tracks: list[_Track] = []
        self.last_t: float | None = None

    def reset(self) -> None:
        self.tracks, self.last_t = [], None

    @staticmethod
    def mediapipe_evidence(is_left: bool, score: float) -> float:
        p = min(max(score, 0.5), 0.999)
        e = min(math.log(p / (1 - p)), MP_LOGIT_CAP)
        return e if is_left else -e

    def update(self, hands: list[TrackedHand], pose: np.ndarray | None, width: int, height: int,
               t: float) -> list[TrackedHand]:
        """``hands``: detections whose ``is_left``/``score`` are MediaPipe's own (mirror-corrected)."""
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.5)
        self.last_t = t
        self.tracks = [tr for tr in self.tracks if t - tr.last_t <= self.lost_s]

        # 1. drop duplicate detections of the same hand (keep the more confident one)
        hands = sorted(hands, key=lambda h: (not h.recovered, h.score), reverse=True)
        kept: list[TrackedHand] = []
        for h in hands:
            if not any(same_hand(h.landmarks, k.landmarks, width, height) for k in kept):
                kept.append(h)
        kept = kept[:2]
        if not kept:
            return []

        # 2. evidence per hand: MediaPipe label + body side
        wrists = [_iso(h.landmarks[0], width, height) for h in kept]
        sizes = [hand_size_px(h.landmarks, width, height) for h in kept]
        frame_ev = []
        for h, w, s in zip(kept, wrists, sizes):
            e = pose_side_evidence(w, s, pose, width, height, self.mirrored)
            frame_ev.append(e + (0.0 if h.recovered else self.mediapipe_evidence(h.is_left, h.score)))

        # 3. continue tracks (nearest wrist, greedy) and smooth the evidence over time
        alpha = 1.0 - math.exp(-dt / self.tau_s) if dt > 0 else 1.0
        pairs = sorted((float(np.linalg.norm(wrists[i] - tr.wrist)), i, j)
                       for i in range(len(kept)) for j, tr in enumerate(self.tracks))
        match: dict[int, int] = {}
        for d, i, j in pairs:
            if i not in match and j not in match.values() and \
                    d <= self.max_jump * max(sizes[i], self.tracks[j].size):
                match[i] = j
        evidence = []
        new_tracks = []
        for i in range(len(kept)):
            if i in match:
                tr = self.tracks[match[i]]
                tr.evidence += alpha * (frame_ev[i] - tr.evidence)
                tr.wrist, tr.size, tr.last_t = wrists[i], sizes[i], t
            else:
                tr = _Track(wrists[i], sizes[i], frame_ev[i], t)
                new_tracks.append(tr)
            evidence.append(tr.evidence)
        self.tracks.extend(new_tracks)

        # 4. labels: one hand -> sign of its evidence; two hands -> the more "left" one is left
        if len(kept) == 1:
            labels = [evidence[0] > 0 if evidence[0] != 0 else kept[0].is_left]
        else:
            a, b = evidence
            if abs(a - b) < 1e-6:                  # no evidence at all: use screen position
                left_first = (wrists[0][0] < wrists[1][0]) == self.mirrored
            else:
                left_first = a > b
            labels = [left_first, not left_first]
        out = []
        for h, lab, e in zip(kept, labels, evidence):
            conf = 1.0 / (1.0 + math.exp(-abs(e)))
            out.append(TrackedHand(h.landmarks, lab, float(conf), h.recovered))
        return out


def recovery_box(pose: np.ndarray, user_left: bool, mirrored: bool, width: int, height: int,
                 min_side: int = 96) -> tuple[int, int, int] | None:
    """Square crop (x0, y0, side) in pixels around the user's hand as located by the body skeleton.

    Returns None when that hand is not usable: wrist not visible, outside the image, or resting
    below the hips."""
    idx = arm_indices(user_left, mirrored)
    if not _visible(pose, idx["wrist"]):
        return None
    wrist = _iso(pose[idx["wrist"]], width, height)
    if not (0 <= wrist[0] < width and 0 <= wrist[1] < height):
        return None
    if _visible(pose, idx["hip"]) and wrist[1] > _iso(pose[idx["hip"]], width, height)[1]:
        return None                                       # hand resting low: not signing
    if _visible(pose, P_SHOULDER_L) and _visible(pose, P_SHOULDER_R):
        shoulder = float(np.linalg.norm(_iso(pose[P_SHOULDER_L], width, height) -
                                        _iso(pose[P_SHOULDER_R], width, height)))
    else:
        shoulder = 0.3 * width
    pts = [wrist] + [_iso(pose[idx[k]], width, height) for k in ("index", "pinky") if _visible(pose, idx[k])]
    centre = np.mean(pts, axis=0)
    if _visible(pose, idx["elbow"]):                       # the hand extends beyond the wrist
        fore = wrist - _iso(pose[idx["elbow"]], width, height)
        n = float(np.linalg.norm(fore))
        if n > 1:
            centre = centre + fore / n * 0.25 * shoulder
    side = int(max(min_side, min(1.1 * shoulder, width, height)))
    x0 = int(round(min(max(centre[0] - side / 2, 0), width - side)))
    y0 = int(round(min(max(centre[1] - side / 2, 0), height - side)))
    return x0, y0, side


def crop_to_frame(landmarks_crop: np.ndarray, box: tuple[int, int, int], width: int, height: int) -> np.ndarray:
    """Map normalised landmarks of a square crop back to normalised full-frame coordinates."""
    x0, y0, side = box
    out = np.array(landmarks_crop, dtype=np.float64)
    out[:, 0] = (x0 + out[:, 0] * side) / width
    out[:, 1] = (y0 + out[:, 1] * side) / height
    out[:, 2] = out[:, 2] * side / width                 # MediaPipe z uses the image-width scale
    return out
