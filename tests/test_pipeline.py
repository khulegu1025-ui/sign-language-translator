"""Integration: the real worker pipeline (capture -> MediaPipe -> engine) on a synthetic video,
and the error path for a camera that does not exist. No webcam is used."""
import time

import cv2
import numpy as np
import pytest

from signlang.capture import CameraError, CameraStream, open_source
from signlang.config import Settings
from signlang.pipeline import Pipeline


@pytest.fixture()
def video(tmp_path):
    path = tmp_path / "clip.mp4"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    for i in range(60):
        img = np.full((480, 640, 3), 90 + i, np.uint8)
        wr.write(img)
    wr.release()
    return path


def test_video_file_stream_reads_and_ends(video):
    cam = CameraStream(str(video), mirror=True).start()
    p = cam.read(timeout=3.0)
    assert p is not None and p.frame.shape == (480, 640, 3)
    deadline = time.time() + 10
    while cam.status != "ended" and time.time() < deadline:
        time.sleep(0.05)
    cam.stop()
    assert cam.status == "ended"


def test_missing_video_file_gives_clear_error(tmp_path):
    with pytest.raises(CameraError, match="not found"):
        open_source(str(tmp_path / "nope.mp4"))


def test_pipeline_runs_on_video_without_hands(video):
    pytest.importorskip("mediapipe")
    pl = Pipeline(Settings(), source=str(video))
    pl.start()
    try:
        snap = None
        deadline = time.time() + 20
        while time.time() < deadline:
            snap = pl.latest()
            if snap is not None and snap.output is not None:
                break
            time.sleep(0.05)
        assert snap is not None and snap.output is not None, pl.error
        assert snap.output.state == "no_hand"
        assert "Show your hand to the camera" in snap.output.hints
        assert pl.error is None
    finally:
        pl.stop()


def test_pipeline_reports_missing_camera_without_crashing():
    pl = Pipeline(Settings(camera_index=9))
    pl.start()
    try:
        deadline = time.time() + 20
        snap = None
        while time.time() < deadline:
            snap = pl.latest()
            if snap is not None and snap.camera_status == "error":
                break
            time.sleep(0.1)
        assert snap is not None and snap.camera_status == "error"
        assert "could not be opened" in snap.camera_message
    finally:
        pl.stop()
