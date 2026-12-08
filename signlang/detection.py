"""MediaPipe wrapper: hands (up to 2) + optional body pose, returned as plain numpy arrays.

On top of MediaPipe:
* left/right labels are stabilised by ``hand_tracking.HandTracker`` (body side + history), and two
  hands always get different labels;
* duplicate detections of one hand are removed;
* pose-guided recovery: when the body skeleton shows a raised wrist but Hands found no hand there
  (small, far, blurred or side-on hands), a second Hands model looks at an enlarged crop around that
  wrist. The palm detector works on a 192 px version of the whole frame, so a hand that is 40 px
  wide in the camera image is only ~12 px for it; in the crop it is several times larger.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .hand_tracking import HandTracker, TrackedHand, crop_to_frame, recovery_box

log = logging.getLogger(__name__)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
POSE_CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))
# pose landmark indices used as body/face references
NOSE, MOUTH_L, MOUTH_R, SHOULDER_L, SHOULDER_R = 0, 9, 10, 11, 12


@dataclass
class HandObservation:
    landmarks: np.ndarray        # (21, 3) normalised x, y in [0, 1], z relative to the wrist
    is_left: bool                # the signer's real hand (corrected for the mirror setting)
    score: float                 # handedness confidence
    recovered: bool = False      # found by the pose-guided second look, not by the first pass


@dataclass
class FrameObservation:
    width: int
    height: int
    timestamp: float
    hands: list[HandObservation] = field(default_factory=list)
    pose: np.ndarray | None = None    # (33, 4) x, y, z, visibility
    brightness: float = 0.0           # mean grey level 0..255 (for "improve lighting" hints)

    def hand(self, left: bool) -> HandObservation | None:
        for h in self.hands:
            if h.is_left == left:
                return h
        return None


class DetectorError(RuntimeError):
    pass


class LandmarkDetector:
    """Runs MediaPipe Hands (+ Pose lite). Not thread-safe: use from a single worker thread."""

    RECOVERY_RETRY_EVERY = 5      # after 3 failed second looks on one side, retry every 5th frame

    def __init__(self, max_hands: int = 2, use_pose: bool = True, model_complexity: int = 1,
                 min_detection: float = 0.5, min_tracking: float = 0.5, mirrored: bool = True,
                 recover_hands: bool = True, stabilise: bool = True):
        try:
            import mediapipe as mp
        except Exception as exc:  # pragma: no cover - depends on installation
            raise DetectorError(f"MediaPipe is not installed or failed to load: {exc}") from exc
        self._mp = mp
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=max_hands, model_complexity=model_complexity,
            min_detection_confidence=min_detection, min_tracking_confidence=min_tracking)
        self.pose = None
        self.pose_error: str | None = None
        if use_pose:
            # complexity 0 (lite) is fastest but MediaPipe downloads it on first use; complexity 1 is
            # bundled, so it is the offline fallback. Without pose, letters still work.
            for complexity in (0, 1):
                try:
                    self.pose = mp.solutions.pose.Pose(
                        static_image_mode=False, model_complexity=complexity, smooth_landmarks=True,
                        enable_segmentation=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
                    break
                except Exception as exc:
                    self.pose_error = f"Body tracking unavailable: {exc}"
                    log.warning("Pose model (complexity %d) failed to load: %s", complexity, exc)
            if self.pose is not None:
                self.pose_error = None
        self.mirrored = mirrored
        self.tracker = HandTracker(mirrored=mirrored) if stabilise else None
        self.recovery = None
        if recover_hands and self.pose is not None and max_hands >= 2:
            try:
                # always the full model: it only runs when the first pass missed a hand
                self.recovery = mp.solutions.hands.Hands(
                    static_image_mode=True, max_num_hands=1, model_complexity=1,
                    min_detection_confidence=0.5)
            except Exception as exc:  # pragma: no cover
                log.warning("hand recovery model failed to load: %s", exc)
        self._misses = {True: 0, False: 0}
        self._frame_no = 0
        self.recovered_total = 0

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> FrameObservation:
        if frame_bgr is None or frame_bgr.ndim != 3:
            raise DetectorError("invalid frame")
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        obs = FrameObservation(width=w, height=h, timestamp=timestamp)
        small = cv2.resize(frame_bgr, (64, 48), interpolation=cv2.INTER_AREA)
        obs.brightness = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())

        self._frame_no += 1
        found: list[TrackedHand] = []
        res = self.hands.process(rgb)
        if res.multi_hand_landmarks:
            for lms, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                arr = np.array([[p.x, p.y, p.z] for p in lms.landmark], dtype=np.float64)
                cls = hd.classification[0]
                # MediaPipe Hands assumes a mirrored (selfie) image; flip its label otherwise
                is_left = (cls.label == "Left") == self.mirrored
                found.append(TrackedHand(arr, is_left, float(cls.score)))
        if self.pose is not None:
            pres = self.pose.process(rgb)
            if pres.pose_landmarks:
                obs.pose = np.array([[p.x, p.y, p.z, p.visibility] for p in pres.pose_landmarks.landmark],
                                    dtype=np.float64)
        if self.recovery is not None and obs.pose is not None and len(found) < 2:
            found += self._recover(rgb, obs.pose, found, w, h)
        if self.tracker is not None:
            found = self.tracker.update(found, obs.pose, w, h, timestamp)
        obs.hands = [HandObservation(f.landmarks, f.is_left, f.score, f.recovered) for f in found]
        return obs

    def _recover(self, rgb: np.ndarray, pose: np.ndarray, found: list[TrackedHand], w: int, h: int):
        """Second look at the user's hands that the body skeleton shows but Hands missed."""
        out: list[TrackedHand] = []
        for user_left in (True, False):
            box = recovery_box(pose, user_left, self.mirrored, w, h)
            if box is None:
                self._misses[user_left] = 0
                continue
            x0, y0, side = box
            if any(x0 <= f.landmarks[0, 0] * w < x0 + side and y0 <= f.landmarks[0, 1] * h < y0 + side
                   for f in found + out):
                self._misses[user_left] = 0              # a hand is already there
                continue
            if self._misses[user_left] >= 3 and self._frame_no % self.RECOVERY_RETRY_EVERY:
                continue                                 # keep the cost down when nothing is there
            crop = np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side])
            crop.flags.writeable = False
            res = self.recovery.process(crop)
            if not res.multi_hand_landmarks:
                self._misses[user_left] += 1
                continue
            lm = res.multi_hand_landmarks[0].landmark
            arr = crop_to_frame(np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float64), box, w, h)
            self._misses[user_left] = 0
            self.recovered_total += 1
            out.append(TrackedHand(arr, user_left, 0.5, recovered=True))
        return out

    def close(self) -> None:
        for m in (self.hands, self.pose, self.recovery):
            try:
                if m is not None:
                    m.close()
            except Exception:  # pragma: no cover
                pass


# ------------------------------------------------------------------------------------------------
# Drawing helpers (work with plain arrays, also used for replaying recorded samples)
# ------------------------------------------------------------------------------------------------
def draw_hand(img: np.ndarray, landmarks: np.ndarray, color=(80, 220, 120), joint=(255, 255, 255),
              thickness: int = 2) -> None:
    h, w = img.shape[:2]
    if landmarks is None or not np.all(np.isfinite(landmarks[:, :2])):
        return
    pts = [(int(x * w), int(y * h)) for x, y in landmarks[:, :2]]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, thickness, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, p, 4 if i in (4, 8, 12, 16, 20) else 3, joint, -1, cv2.LINE_AA)
        cv2.circle(img, p, 4 if i in (4, 8, 12, 16, 20) else 3, color, 1, cv2.LINE_AA)


def draw_pose(img: np.ndarray, pose: np.ndarray, color=(170, 140, 90)) -> None:
    if pose is None:
        return
    h, w = img.shape[:2]
    for a, b in POSE_CONNECTIONS:
        if pose[a, 3] > 0.5 and pose[b, 3] > 0.5 and np.all(np.isfinite(pose[[a, b], :2])):
            cv2.line(img, (int(pose[a, 0] * w), int(pose[a, 1] * h)),
                     (int(pose[b, 0] * w), int(pose[b, 1] * h)), color, 2, cv2.LINE_AA)
    for i in (NOSE, MOUTH_L, MOUTH_R):
        if pose[i, 3] > 0.5 and np.all(np.isfinite(pose[i, :2])):
            cv2.circle(img, (int(pose[i, 0] * w), int(pose[i, 1] * h)), 3, color, -1, cv2.LINE_AA)


def draw_observation(img: np.ndarray, obs: FrameObservation, show_pose: bool = True) -> None:
    if show_pose:
        draw_pose(img, obs.pose)
    for hand in obs.hands:
        draw_hand(img, hand.landmarks, color=(240, 170, 60) if hand.is_left else (80, 220, 120))
