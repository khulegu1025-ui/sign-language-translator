"""Background worker: camera -> MediaPipe -> recognition engine -> annotated frame for the UI.

All heavy work runs in one worker thread (MediaPipe objects are created and used there). The UI
thread only reads the newest result and consumes recognition events from a queue, so the window
stays responsive even when detection is slow.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

import cv2
import numpy as np

from . import config
from .capture import CameraStream
from .config import Settings
from .detection import DetectorError, FrameObservation, LandmarkDetector, draw_observation
from .models.motion_model import MotionModel, ModelMissing
from .models.static_model import load_best_static_model
from .recognition.engine import EngineOutput, Event, RecognitionEngine

log = logging.getLogger(__name__)


@dataclass
class Snapshot:
    image_rgb: np.ndarray            # annotated, resized for display
    output: EngineOutput | None
    fps: float
    camera_status: str
    camera_message: str


class Pipeline:
    def __init__(self, settings: Settings, source: int | str | None = None):
        self.settings = settings
        self.source = source              # overrides settings.camera_index (e.g. a video file)
        self.events: queue.Queue[Event] = queue.Queue()
        self.display_size = (800, 600)
        self.static_model = None
        self.motion_model: MotionModel | None = None
        self.static_msg = self.motion_msg = ""
        self.error: str | None = None
        self._observers: list[Callable[[FrameObservation, np.ndarray], None]] = []
        self._lock = threading.Lock()
        self._snapshot: Snapshot | None = None
        self._pending_settings: Settings | None = None
        self._reload = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.camera: CameraStream | None = None
        self.load_models()
        self.engine = RecognitionEngine(settings, self.static_model, self.motion_model)

    # ---- models ------------------------------------------------------------------------------
    def load_models(self) -> None:
        self.static_model, self.static_msg = load_best_static_model()
        try:
            self.motion_model = MotionModel.load()
            self.motion_msg = f"Motion signs: {', '.join(c for c in self.motion_model.classes if c != config.NONE_LABEL)}"
        except ModelMissing:
            self.motion_model, self.motion_msg = None, "Motion signs: not trained yet (record them in Data Studio)"
        except Exception as exc:
            self.motion_model, self.motion_msg = None, f"Motion model could not be loaded: {exc}"
            log.warning(self.motion_msg)

    def request_model_reload(self) -> None:
        self._reload.set()

    # ---- lifecycle ---------------------------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self.camera is not None:
            self.camera.stop()

    def update_settings(self, settings: Settings) -> None:
        self._pending_settings = replace(settings)

    def add_observer(self, fn) -> None:
        self._observers.append(fn)

    def remove_observer(self, fn) -> None:
        if fn in self._observers:
            self._observers.remove(fn)

    def latest(self) -> Snapshot | None:
        with self._lock:
            return self._snapshot

    # ---- worker ------------------------------------------------------------------------------------
    def _open_camera(self) -> None:
        if self.camera is not None:
            self.camera.stop()
        src = self.source if self.source is not None else self.settings.camera_index
        s = self.settings
        self.camera = CameraStream(src, s.camera_width, s.camera_height, mirror=s.mirror).start()

    def _make_detector(self) -> LandmarkDetector | None:
        try:
            self.error = None
            return LandmarkDetector(max_hands=2, use_pose=self.settings.enable_pose,
                                    model_complexity=self.settings.model_complexity,
                                    mirrored=self.settings.mirror)
        except DetectorError as exc:
            self.error = str(exc)
            return None

    def _run(self) -> None:
        detector = self._make_detector()
        self._open_camera()
        seq, fps, last_t = 0, 0.0, None
        while not self._stop.is_set():
            if self._pending_settings is not None:
                new, old = self._pending_settings, self.settings
                self._pending_settings = None
                self.settings = new
                if (new.enable_pose, new.model_complexity, new.mirror) != \
                        (old.enable_pose, old.model_complexity, old.mirror):
                    if detector:
                        detector.close()
                    detector = self._make_detector()
                if (new.camera_index, new.camera_width, new.camera_height, new.mirror) != \
                        (old.camera_index, old.camera_width, old.camera_height, old.mirror):
                    self._open_camera()
                self.engine.apply_settings(new)
            if self._reload.is_set():
                self._reload.clear()
                self.load_models()
                self.engine = RecognitionEngine(self.settings, self.static_model, self.motion_model)

            packet = self.camera.read(after_seq=seq, timeout=0.5)
            if packet is None:
                self._publish(self._status_image(), None, 0.0)
                continue
            seq = packet.seq
            frame = packet.frame
            out = None
            if detector is not None:
                try:
                    obs = detector.process(frame, packet.timestamp)
                    out = self.engine.process(obs)
                    for ev in out.events:
                        self.events.put(ev)
                    for fn in list(self._observers):
                        try:
                            fn(obs, frame)
                        except Exception as exc:        # observer bugs must not kill recognition
                            log.warning("observer failed: %s", exc)
                    if self.settings.show_landmarks:
                        frame = frame.copy()
                        draw_observation(frame, obs, show_pose=self.settings.enable_pose)
                        self._draw_progress(frame, out)
                except Exception as exc:
                    log.exception("frame processing failed")
                    self.error = f"Processing error: {exc}"
            now = time.perf_counter()
            if last_t is not None:
                dt = now - last_t
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / max(dt, 1e-3)
            last_t = now
            self._publish(frame, out, fps)
        if detector:
            detector.close()

    def _publish(self, frame_bgr: np.ndarray, out: EngineOutput | None, fps: float) -> None:
        w, h = self.display_size
        fh, fw = frame_bgr.shape[:2]
        scale = min(w / fw, h / fh)
        if scale > 0 and abs(scale - 1.0) > 0.01:
            frame_bgr = cv2.resize(frame_bgr, (max(1, int(fw * scale)), max(1, int(fh * scale))),
                                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        cam = self.camera
        snap = Snapshot(rgb, out, fps, cam.status if cam else "error", cam.message if cam else "")
        with self._lock:
            self._snapshot = snap

    def _status_image(self) -> np.ndarray:
        img = np.full((480, 640, 3), 30, np.uint8)
        msg = self.camera.message if self.camera else "Starting..."
        y = 200
        for line in _wrap(msg or "Waiting for camera...", 60):
            cv2.putText(img, line, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
            y += 28
        return img

    @staticmethod
    def _draw_progress(frame: np.ndarray, out: EngineOutput) -> None:
        """Ring next to the hand that fills while a letter is being held."""
        hands = out.obs.hands
        if not hands:
            return
        h, w = frame.shape[:2]
        lm = hands[0].landmarks
        y0, x1 = int(lm[:, 1].min() * h), int(lm[:, 0].max() * w)
        center = (min(w - 30, x1 + 28), max(30, y0))
        if out.motion_active:
            cv2.circle(frame, center, 14, (60, 60, 230), -1, cv2.LINE_AA)
        elif out.state in ("holding", "wait_release") and out.label:
            cv2.circle(frame, center, 18, (70, 70, 70), 3, cv2.LINE_AA)
            cv2.ellipse(frame, center, (18, 18), -90, 0, 360 * out.progress,
                        (90, 220, 120) if out.progress >= 1 else (0, 200, 255), 4, cv2.LINE_AA)


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for wd in words:
        if len(cur) + len(wd) + 1 > width:
            lines.append(cur)
            cur = wd
        else:
            cur = f"{cur} {wd}".strip()
    if cur:
        lines.append(cur)
    return lines
