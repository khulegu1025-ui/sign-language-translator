from types import SimpleNamespace

import numpy as np
import pytest

from helpers import FIST_HAND_PX, OPEN_HAND_PX, rotate_px, to_normalized
from signlang import features as F

SHAPE = slice(0, F.N_FEATURES - 5)          # everything except the 5 orientation features


def feats(px, width=640, height=480, at=(320, 330), left=False, is_left=None):
    lm = to_normalized(px, width, height, at, left)
    return F.hand_features(lm, width, height, left if is_left is None else is_left)


def test_feature_length_and_finite():
    f = feats(OPEN_HAND_PX)
    assert f.shape == (F.N_FEATURES,)
    assert np.all(np.isfinite(f))


def test_invariant_to_position_and_distance():
    a = feats(OPEN_HAND_PX, at=(200, 250))
    b = feats(OPEN_HAND_PX * 1.7, at=(420, 300))        # bigger = closer to the camera
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_invariant_to_camera_aspect_ratio():
    """Same hand seen by a 4:3 and a 16:9 camera (the original features were not)."""
    a = feats(OPEN_HAND_PX, 640, 480, at=(320, 240))
    b = feats(OPEN_HAND_PX, 1280, 720, at=(640, 360))
    np.testing.assert_allclose(a, b, atol=1e-5)
    la = F.legacy_features(to_normalized(OPEN_HAND_PX, 640, 480))
    lb = F.legacy_features(to_normalized(OPEN_HAND_PX, 1280, 720))
    assert np.abs(la - lb).max() > 0.05                 # documents the original bug


def test_left_hand_maps_to_right_hand():
    right = feats(OPEN_HAND_PX)
    left = feats(OPEN_HAND_PX, left=True)               # mirror image, reported as a left hand
    np.testing.assert_allclose(right, left, atol=1e-5)


def test_inplane_rotation_changes_only_orientation():
    a = feats(OPEN_HAND_PX)
    b = feats(rotate_px(OPEN_HAND_PX, 20))
    np.testing.assert_allclose(a[SHAPE], b[SHAPE], atol=1e-4)
    assert abs(np.degrees(np.arctan2(b[-5], b[-4])) - 20) < 0.5   # sin/cos of the palm angle


def test_handshapes_are_distinguishable():
    assert np.linalg.norm(feats(OPEN_HAND_PX) - feats(FIST_HAND_PX)) > 1.0


def test_legacy_features_match_original_utils():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parent.parent / "legacy" / "utils.py"   # the original project file
    spec = importlib.util.spec_from_file_location("original_utils", path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    lm = to_normalized(OPEN_HAND_PX)
    obj = SimpleNamespace(landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in lm])
    np.testing.assert_allclose(F.legacy_features(lm), np.array(original.extract_features(obj)), atol=1e-9)


@pytest.mark.parametrize("bad", [np.zeros((20, 3)), np.full((21, 3), np.nan), np.zeros((21, 3))])
def test_bad_landmarks_raise_feature_error(bad):
    with pytest.raises(F.FeatureError):
        F.hand_features(bad, 640, 480, False)


def test_augment_returns_normalised_hand():
    rng = np.random.default_rng(0)
    p = F.normalize_hand(OPEN_HAND_PX, False)
    for _ in range(20):
        q = F.augment_hand(p, rng)
        np.testing.assert_allclose(q[0], 0, atol=1e-9)
        assert abs(F.palm_scale(q) - 1.0) < 1e-6
        assert np.all(np.isfinite(F.static_features(q)))
