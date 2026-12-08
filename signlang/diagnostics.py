"""Hand-tracking check on your own camera: original detection vs improved detection, same frames.

    python app.py --hand-test            30 seconds (press Q in the window to stop early)
    python app.py --hand-test 60 --video two_hands.mp4

Both detectors see every frame. "Original" is the previous configuration (MediaPipe's raw labels,
detection threshold 0.6, no second look). "Improved" is what the app now uses. Nothing is saved.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .capture import CameraStream
from .config import Settings
from .detection import FrameObservation, LandmarkDetector, draw_hand, draw_pose


@dataclass
class TrackingStats:
    frames: int = 0
    hands: list[int] = field(default_factory=lambda: [0, 0, 0])   # frames with 0 / 1 / 2 hands
    same_label: int = 0          # two hands with the same label (one of them used to be dropped)
    switches: int = 0            # a hand's left/right label changed from one frame to the next
    recovered: int = 0           # hands found by the pose-guided second look
    ms: list[float] = field(default_factory=list)
    _prev: list = field(default_factory=list)

    def add(self, obs: FrameObservation, ms: float) -> None:
        self.frames += 1
        self.ms.append(ms)
        self.hands[min(len(obs.hands), 2)] += 1
        if len(obs.hands) == 2 and obs.hands[0].is_left == obs.hands[1].is_left:
            self.same_label += 1
        self.recovered += sum(1 for h in obs.hands if h.recovered)
        cur = [(h.landmarks[0, :2], h.is_left) for h in obs.hands]
        for w, lab in cur:                     # same physical hand = nearest wrist in the last frame
            near = [(np.linalg.norm(w - pw), pl) for pw, pl in self._prev]
            if near:
                d, pl = min(near, key=lambda z: z[0])
                if d < 0.08 and pl != lab:
                    self.switches += 1
        self._prev = cur

    def row(self, name: str, seconds: float) -> str:
        n = max(self.frames, 1)
        per_min = 60.0 / max(seconds, 1e-6)
        return (f"{name:9s} | {self.hands[0] / n * 100:5.1f}% | {self.hands[1] / n * 100:5.1f}% | "
                f"{self.hands[2] / n * 100:5.1f}% | {self.same_label:5d} | {self.switches * per_min:7.1f} | "
                f"{self.recovered:5d} | {np.mean(self.ms) if self.ms else 0:5.1f} ms")


def run_hand_test(settings: Settings, seconds: float = 30.0, source=None, show: bool = True) -> dict:
    src = source if source is not None else settings.camera_index
    cam = CameraStream(src, settings.camera_width, settings.camera_height, mirror=settings.mirror).start()
    original = LandmarkDetector(max_hands=2, use_pose=True, model_complexity=settings.model_complexity,
                                min_detection=0.6, mirrored=settings.mirror, recover_hands=False,
                                stabilise=False)
    improved = LandmarkDetector(max_hands=2, use_pose=True, model_complexity=settings.model_complexity,
                                mirrored=settings.mirror)
    stats = {"original": TrackingStats(), "improved": TrackingStats()}
    seq, t0 = 0, time.perf_counter()
    print(f"Hand-tracking test for {seconds:.0f} s. Sign with BOTH hands: move them, bring them close, "
          "turn them sideways, make fists. Press Q in the window to stop early.")
    try:
        while time.perf_counter() - t0 < seconds:
            pkt = cam.read(after_seq=seq, timeout=1.0)
            if pkt is None:
                if cam.status in ("error", "ended"):
                    print(f"Camera: {cam.message or cam.status}")
                    break
                continue
            seq = pkt.seq
            ts = pkt.timestamp
            a = time.perf_counter(); o_old = original.process(pkt.frame, ts)
            b = time.perf_counter(); o_new = improved.process(pkt.frame, ts)
            c = time.perf_counter()
            stats["original"].add(o_old, (b - a) * 1000)
            stats["improved"].add(o_new, (c - b) * 1000)
            if show:
                img = pkt.frame.copy()
                draw_pose(img, o_new.pose)
                for h in o_new.hands:
                    color = (200, 90, 220) if h.recovered else ((240, 170, 60) if h.is_left else (80, 220, 120))
                    draw_hand(img, h.landmarks, color=color)
                for i, line in enumerate((
                        f"improved: {len(o_new.hands)} hand(s)   original: {len(o_old.hands)} hand(s)",
                        "green = right, orange = left, purple = found by the second look",
                        f"{seconds - (time.perf_counter() - t0):4.0f} s left - Q to stop")):
                    cv2.putText(img, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("Hand-tracking test", img)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break
    finally:
        cam.stop()
        original.close()
        improved.close()
        if show:
            cv2.destroyAllWindows()
    secs = time.perf_counter() - t0
    print(f"\nFrames: {stats['improved'].frames} in {secs:.0f} s (both detectors ran on every frame)\n")
    print("detector  | 0 hands | 1 hand | 2 hands | same L/R | label flips/min | found by 2nd look | time/frame")
    print("          |  (frames, % of all)        | (frames) |                 |  (hands)          |")
    for name, st in stats.items():
        print(st.row(name, secs))
    print("\n'same L/R': two hands with the same left/right label - the original app dropped one of them.\n"
          "'label flips': a hand switching between left and right from one frame to the next.")
    return {k: {"frames": v.frames, "hands": v.hands, "same_label": v.same_label, "switches": v.switches,
                "recovered": v.recovered, "ms": float(np.mean(v.ms)) if v.ms else 0.0}
            for k, v in stats.items()}
