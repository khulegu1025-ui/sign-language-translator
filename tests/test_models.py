import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from helpers import FIST_HAND_PX, OPEN_HAND_PX, rotate_px, to_normalized
from signlang import data_store as ds
from signlang.config import MotionTrainConfig, StaticTrainConfig
from signlang.models.fast_forest import FastForest
from signlang.models.motion_model import MotionModel, ModelMissing as MotionMissing
from signlang.models.static_model import StaticModel, load_best_static_model


@pytest.mark.parametrize("cls", [ExtraTreesClassifier, RandomForestClassifier])
def test_fast_forest_matches_sklearn(cls):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 12))
    y = (X[:, 0] + X[:, 1] ** 2 > 0.5).astype(int) + (X[:, 2] > 1)
    f = cls(40, random_state=0).fit(X, y)
    q = rng.normal(size=(50, 12))
    np.testing.assert_allclose(FastForest(f).predict_proba(q), f.predict_proba(q), atol=1e-6)
    np.testing.assert_allclose(FastForest(f).predict_proba(q[0]), f.predict_proba(q[:1]), atol=1e-6)


def _static_dataset(root, rng):
    for label, px in (("A", OPEN_HAND_PX), ("S", FIST_HAND_PX)):
        frames = [to_normalized(rotate_px(px, rng.uniform(-8, 8)) + rng.normal(0, 1.5, px.shape)) for _ in range(40)]
        ds.save_static_take(ds.StaticTake(label, np.stack(frames), np.zeros(40, bool),
                                          {"session": "s1", "width": 640, "height": 480}), root)


def test_static_training_save_load_and_predict(tmp_path):
    from signlang.training.train_static import train_static
    rng = np.random.default_rng(1)
    root = tmp_path / "static"
    _static_dataset(root, rng)
    cfg = StaticTrainConfig(augment_copies=2)
    report = train_static(cfg, samples_root=root, model_dir=tmp_path / "m", report_dir=tmp_path / "r",
                          import_legacy=False, log=lambda *_: None)
    assert report["stress"]["clean"]["accuracy"] > 0.95
    assert (tmp_path / "r" / "static_confusion_clean.png").exists()
    m = StaticModel.load(tmp_path / "m")
    for label, px in (("A", OPEN_HAND_PX), ("S", FIST_HAND_PX)):
        p = m.predict_proba(m.features(to_normalized(px, left=True), 640, 480, is_left=True))   # other hand
        assert abs(p.sum() - 1) < 1e-6 and m.classes[int(np.argmax(p))] == label


def test_model_fallbacks_when_files_missing(tmp_path):
    model, msg = load_best_static_model(tmp_path / "none", tmp_path / "none.pkl")
    assert model is None and "No letter model" in msg
    with pytest.raises(MotionMissing):
        MotionModel.load(tmp_path / "none")


def _synthetic_motion(root, rng, n=6):
    """Synthetic trajectories (NOT real signs): used only to check that training runs end to end."""
    def clip(kind):
        T = int(rng.integers(20, 30))
        a = np.linspace(0, 1, T)
        if kind == "UP":
            xy = np.stack([np.full(T, 320.0), 380 - 160 * a], 1)
        elif kind == "CIRCLE":
            xy = np.stack([320 + 60 * np.cos(2 * np.pi * a), 330 + 60 * np.sin(2 * np.pi * a)], 1)
        else:
            xy = np.stack([250 + 140 * a, np.full(T, 330.0)], 1)
        hands = np.full((T, 2, 21, 3), np.nan)
        for i, (x, y) in enumerate(xy + rng.normal(0, 2, xy.shape)):
            hands[i, 0] = to_normalized(OPEN_HAND_PX * 0.5, at=(x, y))
        return hands, np.full((T, 33, 4), np.nan), np.arange(T) / 30.0
    for kind in ("UP", "CIRCLE", "SIDE"):
        for _ in range(n):
            h, p, t = clip(kind)
            ds.save_motion_sample(ds.MotionSample(kind, h, p, t, {"session": "syn"}), root)


def test_motion_training_end_to_end_on_synthetic_clips(tmp_path):
    from signlang.training.train_motion import train_motion
    rng = np.random.default_rng(2)
    _synthetic_motion(tmp_path / "motion", rng)
    cfg = MotionTrainConfig(epochs=25, batch_size=16)
    report = train_motion(cfg, samples_root=tmp_path / "motion", model_dir=tmp_path / "mm",
                          report_dir=tmp_path / "r", copies=4, log=lambda *_: None)
    assert report["metrics"]["accuracy"] >= 0.8
    m = MotionModel.load(tmp_path / "mm")
    samples, _ = ds.load_motion_dataset(tmp_path / "motion")
    p = m.predict_clip(samples[0].hands, samples[0].pose, samples[0].t, 640, 480)
    assert p.shape == (3,) and abs(p.sum() - 1) < 1e-5


def test_motion_training_refuses_too_little_data(tmp_path):
    from signlang.training.train_motion import TrainingError, train_motion
    with pytest.raises(TrainingError):
        train_motion(samples_root=tmp_path / "empty", model_dir=tmp_path / "m", report_dir=tmp_path / "r",
                     log=lambda *_: None)
