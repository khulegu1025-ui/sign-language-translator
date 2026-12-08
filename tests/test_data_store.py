import pickle

import numpy as np
import pytest

from helpers import OPEN_HAND_PX, to_normalized
from signlang import data_store as ds


def static_take(label="A", n=5):
    lm = np.stack([to_normalized(OPEN_HAND_PX)] * n)
    return ds.StaticTake(label, lm, np.zeros(n, bool), {"session": "s1", "width": 640, "height": 480})


def test_static_roundtrip(tmp_path):
    path = ds.save_static_take(static_take(), tmp_path)
    take = ds.load_static_take(path)
    assert take.label == "A" and len(take) == 5 and take.session == "s1"
    np.testing.assert_allclose(take.landmarks[0], to_normalized(OPEN_HAND_PX), atol=1e-6)


def test_motion_roundtrip(tmp_path):
    T = 12
    hands = np.full((T, 2, 21, 3), np.nan)
    hands[:, 0] = to_normalized(OPEN_HAND_PX)
    s = ds.MotionSample("HELLO", hands, np.full((T, 33, 4), np.nan), np.arange(T) / 30, {"session": "s"})
    loaded = ds.load_motion_sample(ds.save_motion_sample(s, tmp_path))
    assert loaded.label == "HELLO" and len(loaded) == T
    assert np.isnan(loaded.hands[:, 1]).all()


def test_corrupt_files_are_skipped_and_reported(tmp_path):
    ds.save_static_take(static_take("B"), tmp_path)
    bad = tmp_path / "C" / "broken.npz"
    bad.parent.mkdir()
    bad.write_bytes(b"not a zip file")
    takes, problems = ds.load_static_dataset(tmp_path)
    assert [t.label for t in takes] == ["B"]
    assert len(problems) == 1 and "broken.npz" in problems[0]


def test_nonfinite_frames_are_dropped(tmp_path):
    take = static_take(n=4)
    take.landmarks[1] = np.nan
    take2 = ds.load_static_take(ds.save_static_take(take, tmp_path))
    assert len(take2) == 3


def test_invalid_label_rejected(tmp_path):
    with pytest.raises(ds.DataError):
        ds.save_static_take(static_take("../evil"), tmp_path)


def test_delete_only_inside_samples_root(tmp_path):
    path = ds.save_static_take(static_take(), tmp_path / "samples")
    outside = tmp_path / "other.npz"
    outside.write_bytes(b"x")
    with pytest.raises(ds.DataError):
        ds.delete_sample(outside, tmp_path / "samples")
    ds.delete_sample(path, tmp_path / "samples")
    assert not path.exists()


def test_legacy_import_once(tmp_path):
    lm = to_normalized(OPEN_HAND_PX)
    rel = lm - lm[0]
    feats = list(rel.ravel()) + [0.0] * 10
    legacy = tmp_path / "dataset.pkl"
    with open(legacy, "wb") as fh:
        pickle.dump({"data": [feats] * 6, "labels": ["A"] * 3 + ["B"] * 3}, fh)
    root = tmp_path / "static"
    assert ds.ensure_legacy_imported(root, legacy) == 2
    takes, _ = ds.load_static_dataset(root)
    assert sorted(t.label for t in takes) == ["A", "B"] and all(len(t) == 3 for t in takes)
    ds.delete_sample(takes[0].path, root)
    assert ds.ensure_legacy_imported(root, legacy) == 0          # deleted take is not re-imported
    assert len(ds.load_static_dataset(root)[0]) == 1
