"""Two-hand handling: stable left/right labels, duplicates, mirror setting, pose-guided recovery."""
from types import SimpleNamespace

import numpy as np

from helpers import FIST_HAND_PX, OPEN_HAND_PX, to_normalized
from signlang.detection import LandmarkDetector
from signlang.hand_tracking import (HandTracker, TrackedHand, arm_indices, crop_to_frame,
                                    recovery_box)
from signlang.recognition.smoothing import StaticDecoder

W, H = 640, 480
RIGHT_AT, LEFT_AT = (420, 300), (220, 300)        # mirrored selfie view: user's right hand on the right


def body(right_wrist=RIGHT_AT, left_wrist=LEFT_AT, wrists_visible=True):
    """MediaPipe-style pose of a user seen in a MIRRORED frame (Pose's 'left' = user's right)."""
    p = np.zeros((33, 4))
    pts = {0: (320, 150), 11: (400, 240), 12: (240, 240), 13: (430, 330), 14: (210, 330),
           15: right_wrist, 16: left_wrist, 23: (380, 460), 24: (260, 460),
           17: (right_wrist[0] + 10, right_wrist[1] - 40), 19: (right_wrist[0] - 5, right_wrist[1] - 45),
           18: (left_wrist[0] - 10, left_wrist[1] - 40), 20: (left_wrist[0] + 5, left_wrist[1] - 45)}
    for i, (x, y) in pts.items():
        p[i] = [x / W, y / H, 0.0, 0.99]
    if not wrists_visible:
        p[[15, 16, 17, 18, 19, 20], 3] = 0.1
    return p


def right_hand(at=RIGHT_AT, label_left=False, score=0.9):
    return TrackedHand(to_normalized(OPEN_HAND_PX * 0.6, W, H, at=at), label_left, score)


def left_hand(at=LEFT_AT, label_left=True, score=0.9):
    return TrackedHand(to_normalized(FIST_HAND_PX * 0.6, W, H, at=at, left=True), label_left, score)


def test_arm_indices_account_for_mirroring():
    assert arm_indices(user_left=False, mirrored=True)["wrist"] == 15      # Pose's "left" wrist
    assert arm_indices(user_left=False, mirrored=False)["wrist"] == 16
    assert arm_indices(user_left=True, mirrored=True)["wrist"] == 16


def test_two_hands_with_the_same_label_are_separated_by_the_body():
    tr = HandTracker(mirrored=True)
    # MediaPipe calls BOTH hands "right" (the bug that used to drop one of them)
    out = tr.update([right_hand(), left_hand(label_left=False)], body(), W, H, 0.0)
    assert len(out) == 2
    labels = {round(h.landmarks[0, 0] * W): h.is_left for h in out}
    assert labels[RIGHT_AT[0]] is False and labels[LEFT_AT[0]] is True


def test_two_hands_always_get_different_labels_even_without_body():
    tr = HandTracker(mirrored=True)
    out = tr.update([right_hand(label_left=True), left_hand(label_left=True, score=0.95)], None, W, H, 0.0)
    assert sorted(h.is_left for h in out) == [False, True]


def test_label_flicker_is_smoothed():
    tr = HandTracker(mirrored=True)
    labels = []
    for i in range(40):
        flicker = i in (15, 16, 17)                # three frames where MediaPipe says "left"
        out = tr.update([right_hand(label_left=flicker)], None, W, H, i / 20)
        labels.append(out[0].is_left)
    assert not any(labels)


def test_body_overrides_a_confidently_wrong_label():
    tr = HandTracker(mirrored=True)
    labels = [tr.update([right_hand(label_left=True, score=0.97)], body(), W, H, i / 20)[0].is_left
              for i in range(10)]
    assert not any(labels)


def test_duplicate_detection_of_one_hand_is_removed():
    tr = HandTracker(mirrored=True)
    a = right_hand()
    b = TrackedHand(a.landmarks + 0.002, True, 0.7)
    out = tr.update([a, b], None, W, H, 0.0)
    assert len(out) == 1 and out[0].is_left is False


def test_tracks_follow_hands_that_move():
    tr = HandTracker(mirrored=True)
    for i in range(30):
        dx = 4 * i
        out = tr.update([right_hand(at=(RIGHT_AT[0] - dx, 300)), left_hand(at=(LEFT_AT[0] + dx, 300))],
                        None, W, H, i / 30)
    right = [h for h in out if not h.is_left][0]
    assert abs(right.landmarks[0, 0] * W - (RIGHT_AT[0] - 4 * 29)) < 1


def test_recovery_box_around_raised_wrist_and_none_when_resting_or_hidden():
    box = recovery_box(body(), user_left=False, mirrored=True, width=W, height=H)
    assert box is not None
    x0, y0, side = box
    assert x0 <= RIGHT_AT[0] < x0 + side and y0 <= RIGHT_AT[1] < y0 + side
    assert 0 <= x0 and x0 + side <= W and 0 <= y0 and y0 + side <= H
    assert recovery_box(body(right_wrist=(420, 470)), False, True, W, H) is None      # below the hips
    assert recovery_box(body(wrists_visible=False), False, True, W, H) is None


def test_crop_coordinates_map_back_to_the_frame():
    box = (100, 50, 200)
    lm = np.array([[0.5, 0.5, 0.1], [0.0, 1.0, 0.0]])
    out = crop_to_frame(lm, box, W, H)
    assert np.allclose(out[0, :2], [(100 + 100) / W, (50 + 100) / H])
    assert np.allclose(out[1, :2], [100 / W, 250 / H])
    assert np.isclose(out[0, 2], 0.1 * 200 / W)


class FakeRecoveryModel:
    """Stands in for MediaPipe Hands on the crop: finds a hand in the middle of the crop."""

    def __init__(self, finds=True):
        self.finds, self.calls = finds, 0

    def process(self, crop):
        self.calls += 1
        if not self.finds:
            return SimpleNamespace(multi_hand_landmarks=None)
        pts = to_normalized(OPEN_HAND_PX * 0.6, crop.shape[1], crop.shape[0],
                            at=(crop.shape[1] / 2, crop.shape[0] * 0.7))
        return SimpleNamespace(multi_hand_landmarks=[SimpleNamespace(
            landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in pts])])


def bare_detector(recovery):
    det = object.__new__(LandmarkDetector)
    det.mirrored, det.recovery = True, recovery
    det._misses, det._frame_no, det.recovered_total = {True: 0, False: 0}, 0, 0
    return det


def test_recovery_finds_the_missing_hand_and_labels_it_by_body_side():
    det = bare_detector(FakeRecoveryModel())
    rgb = np.zeros((H, W, 3), np.uint8)
    found = [right_hand()]                               # first pass found only the right hand
    out = det._recover(rgb, body(), found, W, H)
    assert len(out) == 1 and out[0].is_left and out[0].recovered
    x, y = out[0].landmarks[0, 0] * W, out[0].landmarks[0, 1] * H
    box = recovery_box(body(), True, True, W, H)
    assert box[0] <= x < box[0] + box[2] and box[1] <= y < box[1] + box[2]


def test_recovery_backs_off_when_nothing_is_there():
    model = FakeRecoveryModel(finds=False)
    det = bare_detector(model)
    rgb = np.zeros((H, W, 3), np.uint8)
    for _ in range(20):
        det._frame_no += 1
        det._recover(rgb, body(), [right_hand()], W, H)
    assert model.calls <= 3 + 20 // LandmarkDetector.RECOVERY_RETRY_EVERY + 1


def test_brief_hand_dropout_does_not_restart_a_held_letter():
    classes = ["A", "B"]
    dec = StaticDecoder(classes, hold_s=0.6, grace_s=0.15)
    t, commits = 0.0, []
    for i in range(45):                                  # 1.5 s at 30 fps, hand lost for 2 frames at 0.4 s
        probs = None if i in (12, 13) else np.array([0.9, 0.1])
        r = dec.update(probs, t)
        if r.committed:
            commits.append(round(t, 2))
        t += 1 / 30
    assert len(commits) == 1 and commits[0] <= 0.8
