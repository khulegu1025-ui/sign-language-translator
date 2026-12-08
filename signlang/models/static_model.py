"""Static (single-frame) letter models.

``StaticModel``       new pipeline: v2 hand features -> ExtraTrees probabilities (vectorised
                      inference). "Unknown" is decided by the decoder from confidence and margin.
                      (A nearest-neighbour out-of-distribution check was tried and removed: it did
                      not reduce false acceptance of transition poses, see docs/RESULTS.md.)
``LegacyStaticModel`` adapter that keeps the original ``model/sign_model.pkl`` usable, with three
                      fixes applied at inference time: left hands are mirrored, coordinates are
                      converted to the 4:3 units it was trained on, and random-forest threading is
                      disabled (60 ms -> a few ms per frame).

Model files are produced by this project's own training scripts. joblib/pickle can execute code
when loading, so only load model files you trained yourself or otherwise trust.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np

from .. import config
from ..features import FEATURE_VERSION, N_FEATURES, hand_features, legacy_features, to_isotropic
from .fast_forest import FastForest

log = logging.getLogger(__name__)


class ModelMissing(FileNotFoundError):
    pass


def _single_thread(est) -> None:
    """Recursively set n_jobs=1: per-frame thread start-up made the original model take 60 ms."""
    if hasattr(est, "n_jobs"):
        est.n_jobs = 1
    for attr in ("named_steps", "named_estimators_"):
        for child in dict(getattr(est, attr, None) or {}).values():
            _single_thread(child)


class StaticModel:
    kind = "v2"

    def __init__(self, estimator, classes: list[str], meta: dict | None = None):
        self.estimator = estimator
        self.classes = [str(c) for c in classes]
        self.meta = meta or {}
        est_classes = [str(c) for c in getattr(estimator, "classes_", self.classes)]
        self._order = np.array([est_classes.index(c) for c in self.classes])
        _single_thread(estimator)
        self._fast = None
        if hasattr(estimator, "estimators_") and all(hasattr(e, "tree_") for e in estimator.estimators_):
            self._fast = FastForest(estimator)        # ~0.6 ms instead of ~10 ms per frame

    # -------------------------------------------------------------------------------------------
    def features(self, landmarks: np.ndarray, width: int, height: int, is_left: bool) -> np.ndarray:
        return hand_features(landmarks, width, height, is_left)

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        return self.predict_proba_batch(np.asarray(feats, dtype=np.float32).reshape(1, -1))[0]

    def predict_proba_batch(self, feats: np.ndarray) -> np.ndarray:
        x = np.asarray(feats, dtype=np.float32)
        p = self._fast.predict_proba(x) if self._fast is not None else self.estimator.predict_proba(x)
        return p[:, self._order]


    # -------------------------------------------------------------------------------------------
    def save(self, directory: Path = config.STATIC_MODEL_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimator, directory / "model.joblib", compress=3)
        meta = {**self.meta, "classes": self.classes, "feature_version": FEATURE_VERSION,
                "n_features": N_FEATURES, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        (directory / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path = config.STATIC_MODEL_DIR) -> "StaticModel":
        mp, jp = directory / "model.joblib", directory / "meta.json"
        if not mp.exists() or not jp.exists():
            raise ModelMissing(f"No trained static model in {directory}")
        meta = json.loads(jp.read_text(encoding="utf-8"))
        if meta.get("feature_version") != FEATURE_VERSION or meta.get("n_features") != N_FEATURES:
            raise ValueError("static model uses an old feature version; retrain with train.py static")
        estimator = joblib.load(mp)          # our own trained file (see module docstring)
        return cls(estimator, meta["classes"], meta)


class LegacyStaticModel:
    """The original RF+SVM ensemble (73 legacy features), wrapped with inference-time fixes."""

    kind = "legacy"

    def __init__(self, estimator):
        self.estimator = estimator
        self.classes = [str(c) for c in estimator.classes_]
        self.meta = {"source": str(config.LEGACY_MODEL)}
        _single_thread(estimator)

    def features(self, landmarks: np.ndarray, width: int, height: int, is_left: bool) -> np.ndarray:
        iso = to_isotropic(landmarks, width, height)
        iso = iso - iso[0]
        if is_left:
            iso[:, 0] = -iso[:, 0]
        return legacy_features(iso / np.array([640.0, 480.0, 640.0]))

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(np.asarray(feats, dtype=np.float32).reshape(1, -1))[0]

    def predict_proba_batch(self, feats: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(np.asarray(feats, dtype=np.float32))

    @classmethod
    def load(cls, path: Path = config.LEGACY_MODEL) -> "LegacyStaticModel":
        if not path.exists():
            raise ModelMissing(f"Legacy model not found: {path}")
        return cls(joblib.load(path))        # the project's original model file


def load_best_static_model(directory: Path = config.STATIC_MODEL_DIR, legacy: Path = config.LEGACY_MODEL):
    """New model if trained, else the original model. Returns (model, message)."""
    try:
        return StaticModel.load(directory), f"Letter model loaded ({directory.name})"
    except ModelMissing:
        pass
    except Exception as exc:
        log.warning("Could not load new static model: %s", exc)
    try:
        return LegacyStaticModel.load(legacy), "Using the original letter model - run 'python train.py static' for the improved one"
    except Exception as exc:
        log.warning("Could not load legacy model: %s", exc)
    return None, "No letter model found - open Data Studio to record letters and train"
