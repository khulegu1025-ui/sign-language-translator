"""Camera access: discovery, a low-latency threaded reader, clear errors and automatic reconnect."""
from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    pass


def _backends() -> list[int]:
    if sys.platform.startswith("win"):
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]     # DSHOW opens much faster on Windows
    if sys.platform == "darwin":
        return [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    return [cv2.CAP_V4L2, cv2.CAP_ANY]


def open_source(source: int | str, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    """Open a camera index or a video file. Raises CameraError with a helpful message."""
    if isinstance(source, str) and not source.isdigit():
        if not Path(source).exists():
            raise CameraError(f"Video file not found: {source}")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise CameraError(f"Could not open video file: {source}")
        return cap
    index = int(source)
    for backend in _backends():
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = cap.read()
        if ok and frame is not None and frame.size:
            return cap
        cap.release()
    raise CameraError(
        f"Camera {index} could not be opened. Check that it is connected, not used by another "
        "app (Teams, Zoom, browser), and that camera access is allowed in Windows Settings > "
        "Privacy & security > Camera. You can pick another camera in Settings.")


def list_cameras(max_index: int = 5) -> list[dict]:
    """Probe camera indices 0..max_index-1. Returns [{'index', 'width', 'height'}]."""
    found = []
    for i in range(max_index):
        try:
            cap = open_source(i)
        except CameraError:
            continue
        ok, frame = cap.read()
        if ok and frame is not None:
            found.append({"index": i, "width": int(frame.shape[1]), "height": int(frame.shape[0])})
        cap.release()
    return found


@dataclass
class FramePacket:
    frame: np.ndarray
    timestamp: float
    seq: int


class CameraStream:
    """Reads frames in a background thread and keeps only the newest one (no lag build-up).

    ``status`` is one of: "starting", "ok", "reconnecting", "error", "ended" (video file finished).
    """

    def __init__(self, source: int | str = 0, width: int = 640, height: int = 480, mirror: bool = True,
                 loop_video: bool = False):
        self.source, self.width, self.height, self.mirror = source, width, height, mirror
        self.loop_video = loop_video
        self.status = "starting"
        self.message = "Opening camera..."
        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._packet: FramePacket | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._is_file = isinstance(source, str) and not str(source).isdigit()

    def start(self) -> "CameraStream":
        self._thread.start()
        return self

    def _open(self) -> bool:
        try:
            self._cap = open_source(self.source, self.width, self.height)
            self.status, self.message = "ok", ""
            return True
        except CameraError as exc:
            self.status, self.message = "error", str(exc)
            return False

    def _run(self) -> None:
        if not self._open():
            # keep retrying slowly: the user may close the other app that holds the camera
            while not self._stop.wait(2.0):
                if self._open():
                    break
            else:
                return
        fails = 0
        fps = self._cap.get(cv2.CAP_PROP_FPS) if self._is_file else 0
        delay = 1.0 / fps if self._is_file and fps and fps > 0 else 0.0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if self._is_file:
                    if self.loop_video:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    self.status, self.message = "ended", "Video finished."
                    break
                fails += 1
                if fails > 30:
                    self.status, self.message = "reconnecting", "Camera disconnected - trying to reconnect..."
                    self._cap.release()
                    while not self._stop.wait(1.5):
                        if self._open():
                            break
                    fails = 0
                else:
                    time.sleep(0.03)
                continue
            fails = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._seq += 1
                self._packet = FramePacket(frame, time.perf_counter(), self._seq)
            if delay:
                time.sleep(delay)
        if self._cap is not None:
            self._cap.release()

    def read(self, after_seq: int = 0, timeout: float = 1.0) -> FramePacket | None:
        """Newest frame with seq > after_seq, waiting up to ``timeout`` seconds."""
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            with self._lock:
                p = self._packet
            if p is not None and p.seq > after_seq:
                return p
            if self.status in ("error", "ended") and not self._thread.is_alive():
                return None
            time.sleep(0.003)
        return None

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
