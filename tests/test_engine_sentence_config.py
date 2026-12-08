import json

import numpy as np

from helpers import FIST_HAND_PX, OPEN_HAND_PX, to_normalized
from signlang.config import Settings
from signlang.detection import FrameObservation, HandObservation
from signlang.recognition.engine import RecognitionEngine
from signlang.sentence import SentenceBuilder


class StubModel:
    """Open hand -> 'B', fist -> 'S' (stands in for a trained model)."""
    classes = ["B", "S", "SPACE"]

    def features(self, landmarks, width, height, is_left):
        spread = np.linalg.norm(landmarks[8, :2] - landmarks[0, :2])
        return np.array([spread])

    def predict_proba(self, f):
        return np.array([0.9, 0.05, 0.05]) if f[0] > 0.2 else np.array([0.05, 0.9, 0.05])


def frames(px, seconds, t0, fps=30, left=False):
    n = int(seconds * fps)
    return [FrameObservation(640, 480, t0 + i / fps, [HandObservation(to_normalized(px, left=left), left, 0.9)],
                             brightness=120) for i in range(n)], t0 + n / fps


def test_engine_types_letters_and_gives_hints():
    eng = RecognitionEngine(Settings(), static_model=StubModel())
    seq, t = frames(OPEN_HAND_PX, 1.5, 0.0)
    empty = [FrameObservation(640, 480, t + i / 30, [], brightness=120) for i in range(15)]
    seq2, _ = frames(FIST_HAND_PX, 1.5, t + 0.5, left=True)
    events, hints = [], set()
    for obs in seq + empty + seq2:
        out = eng.process(obs)
        events += [(e.kind, e.text) for e in out.events]
        hints |= set(out.hints)
    assert events == [("letter", "B"), ("letter", "S")]
    assert "Show your hand to the camera" in hints


class StubMotion:
    classes = ["HELLO", "J", "_none_"]
    letter_classes = {"J"}

    def predict_clip(self, hands, pose, t, width, height, dominant="right"):
        return np.array([0.9, 0.05, 0.05])


def test_engine_motion_word_after_movement_and_retracts_start_letter():
    eng = RecognitionEngine(Settings(), static_model=StubModel(), motion_model=StubMotion())
    seq, t = frames(OPEN_HAND_PX, 1.0, 0.0)                   # hold B -> typed
    moving = []
    for i in range(20):                                       # then move the hand quickly
        x = 320 + 8 * i
        moving.append(FrameObservation(640, 480, t + i / 30, [HandObservation(
            to_normalized(OPEN_HAND_PX, at=(x, 330)), False, 0.9)], brightness=120))
    still, _ = frames(OPEN_HAND_PX, 1.0, t + 20 / 30)
    still = [FrameObservation(o.width, o.height, o.timestamp, [HandObservation(
        to_normalized(OPEN_HAND_PX, at=(472, 330)), False, 0.9)], brightness=120) for o in still]
    events = []
    for obs in seq + moving + still:
        events += [(e.kind, e.text) for e in eng.process(obs).events]
    assert ("word", "HELLO") in events
    assert events.index(("letter", "B")) < events.index(("retract", "B")) < events.index(("word", "HELLO"))
    assert events.count(("letter", "B")) == 1                 # the end hand shape is not typed again


def test_engine_dark_image_hint():
    eng = RecognitionEngine(Settings(), static_model=StubModel())
    obs = FrameObservation(640, 480, 0.0, [HandObservation(to_normalized(OPEN_HAND_PX), False, 0.9)], brightness=20)
    assert any("lighting" in h for h in eng.process(obs).hints)


def test_engine_without_any_model_does_not_crash():
    eng = RecognitionEngine(Settings())
    seq, _ = frames(OPEN_HAND_PX, 0.5, 0.0)
    assert all(eng.process(o).events == [] for o in seq)


def test_gesture_commands_can_be_disabled():
    s = Settings(gesture_commands=False)
    eng = RecognitionEngine(s, static_model=StubModel())
    assert "SPACE" in eng.decoder.suppressed


def test_sentence_builder():
    sb = SentenceBuilder()
    for ch in "HI":
        sb.add_letter(ch)
    assert sb.text == "Hi"
    sb.add_word("THANK-YOU")
    assert sb.text == "Hi thank you "
    sb.delete_word()
    assert sb.text == "Hi thank "
    sb.delete()
    sb.space()
    sb.add_letter("x")
    assert sb.text == "Hi thank X"
    assert sb.commit() == "Hi thank X" and sb.text == "" and sb.history[-1][1] == "Hi thank X"
    sb.add_word("hello")
    assert sb.text == "Hello "


def test_web_shortcut_detection():
    sb = SentenceBuilder()
    for ch in "YOUTUBE":
        sb.add_letter(ch)
    assert sb.web_command() == "https://www.youtube.com"


def test_settings_survive_corrupt_and_invalid_files(tmp_path):
    p = tmp_path / "settings.json"
    p.write_text("{not json", encoding="utf-8")
    assert Settings.load(p) == Settings()
    p.write_text(json.dumps({"sensitivity": 7, "dominant_hand": "both", "camera_index": -2, "unknown": 1}))
    s = Settings.load(p)
    assert s.sensitivity == 1.0 and s.dominant_hand == "right" and s.camera_index == 0
    s.save(p)
    assert Settings.load(p) == s
