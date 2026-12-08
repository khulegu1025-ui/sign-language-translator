"""Sample storage: one ``.npz`` file per recording, raw landmarks + JSON metadata.

Why: the original stored only derived features in a pickle, so features could never be recomputed
and there was no session/hand/resolution information to evaluate fairly. Here every take keeps the
raw MediaPipe landmarks, and files are read with ``allow_pickle=False`` (no code execution).

Layout::

    data/samples/static/<LABEL>/<id>.npz   landmarks (T,21,3), is_left (T,), meta
    data/samples/motion/<LABEL>/<id>.npz   hands (T,2,21,3) [slot 0 = right, 1 = left, NaN = absent],
                                           pose (T,33,4) [NaN = absent], t (T,), meta
"""
from __future__ import annotations

import json
import logging
import pickle
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config

log = logging.getLogger(__name__)
FORMAT_VERSION = 1
_LABEL_RE = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")
LEGACY_MARKER = ".legacy_imported"


class DataError(ValueError):
    pass


def valid_label(label: str) -> bool:
    return bool(_LABEL_RE.match(label or ""))


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _new_id(session: str) -> str:
    return f"{session}_{uuid.uuid4().hex[:8]}"


# ------------------------------------------------------------------------------------------------
@dataclass
class StaticTake:
    label: str
    landmarks: np.ndarray            # (T, 21, 3) normalised MediaPipe coordinates
    is_left: np.ndarray              # (T,) bool
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def session(self) -> str:
        return str(self.meta.get("session", "unknown"))

    @property
    def width(self) -> int:
        return int(self.meta.get("width", 640))

    @property
    def height(self) -> int:
        return int(self.meta.get("height", 480))

    def __len__(self) -> int:
        return int(self.landmarks.shape[0])


@dataclass
class MotionSample:
    label: str
    hands: np.ndarray                # (T, 2, 21, 3)  slot 0 = right hand, slot 1 = left hand
    pose: np.ndarray                 # (T, 33, 4)
    t: np.ndarray                    # (T,) seconds
    meta: dict = field(default_factory=dict)
    path: Path | None = None

    @property
    def session(self) -> str:
        return str(self.meta.get("session", "unknown"))

    @property
    def width(self) -> int:
        return int(self.meta.get("width", 640))

    @property
    def height(self) -> int:
        return int(self.meta.get("height", 480))

    def __len__(self) -> int:
        return int(self.hands.shape[0])


# ------------------------------------------------------------------------------------------------
def _write_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)                       # atomic: never leaves a half-written sample behind


def _meta_array(meta: dict) -> np.ndarray:
    return np.array(json.dumps(meta))


def _read_meta(z) -> dict:
    meta = json.loads(str(z["meta"]))
    if not isinstance(meta, dict):
        raise DataError("meta is not a JSON object")
    return meta


def save_static_take(take: StaticTake, root: Path = config.STATIC_SAMPLES_DIR) -> Path:
    if not valid_label(take.label):
        raise DataError(f"invalid label {take.label!r}")
    lm = np.asarray(take.landmarks, dtype=np.float32)
    left = np.asarray(take.is_left, dtype=bool)
    if lm.ndim != 3 or lm.shape[1:] != (21, 3) or lm.shape[0] == 0 or left.shape != (lm.shape[0],):
        raise DataError(f"bad static take shape {lm.shape} / {left.shape}")
    meta = {"label": take.label, "format": FORMAT_VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            **take.meta}
    sid = meta.setdefault("id", _new_id(str(meta.get("session", "s"))))
    path = root / take.label / f"{sid}.npz"
    _write_npz(path, landmarks=lm, is_left=left, meta=_meta_array(meta))
    take.path, take.meta = path, meta
    return path


def save_motion_sample(s: MotionSample, root: Path = config.MOTION_SAMPLES_DIR) -> Path:
    if not valid_label(s.label):
        raise DataError(f"invalid label {s.label!r}")
    hands = np.asarray(s.hands, dtype=np.float32)
    pose = np.asarray(s.pose, dtype=np.float32)
    t = np.asarray(s.t, dtype=np.float64)
    n = hands.shape[0]
    if hands.shape[1:] != (2, 21, 3) or pose.shape != (n, 33, 4) or t.shape != (n,) or n < 2:
        raise DataError(f"bad motion sample shapes {hands.shape} {pose.shape} {t.shape}")
    meta = {"label": s.label, "format": FORMAT_VERSION, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            **s.meta}
    sid = meta.setdefault("id", _new_id(str(meta.get("session", "s"))))
    path = root / s.label / f"{sid}.npz"
    _write_npz(path, hands=hands, pose=pose, t=t, meta=_meta_array(meta))
    s.path, s.meta = path, meta
    return path


def load_static_take(path: Path) -> StaticTake:
    with np.load(path, allow_pickle=False) as z:
        lm = np.asarray(z["landmarks"], dtype=np.float64)
        left = np.asarray(z["is_left"], dtype=bool)
        meta = _read_meta(z)
    if lm.ndim != 3 or lm.shape[1:] != (21, 3) or left.shape != (lm.shape[0],) or lm.shape[0] == 0:
        raise DataError(f"bad shapes {lm.shape}")
    finite = np.all(np.isfinite(lm.reshape(len(lm), -1)), axis=1)
    if not finite.all():
        log.warning("%s: dropping %d non-finite frames", path.name, int((~finite).sum()))
        lm, left = lm[finite], left[finite]
        if len(lm) == 0:
            raise DataError("no valid frames")
    label = str(meta.get("label") or path.parent.name)
    return StaticTake(label, lm, left, meta, path)


def load_motion_sample(path: Path) -> MotionSample:
    with np.load(path, allow_pickle=False) as z:
        hands = np.asarray(z["hands"], dtype=np.float64)
        pose = np.asarray(z["pose"], dtype=np.float64)
        t = np.asarray(z["t"], dtype=np.float64)
        meta = _read_meta(z)
    n = hands.shape[0]
    if hands.shape[1:] != (2, 21, 3) or pose.shape != (n, 33, 4) or t.shape != (n,) or n < 2:
        raise DataError(f"bad shapes {hands.shape} {pose.shape} {t.shape}")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) < 0):
        raise DataError("timestamps are not finite / increasing")
    label = str(meta.get("label") or path.parent.name)
    return MotionSample(label, hands, pose, t, meta, path)


def _load_all(root: Path, loader):
    items, problems = [], []
    if not root.exists():
        return items, problems
    for path in sorted(root.glob("*/*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        try:
            items.append(loader(path))
        except Exception as exc:      # corrupt / truncated / foreign file: skip, but report it
            problems.append(f"{path.parent.name}/{path.name}: {exc}")
            log.warning("Skipping unreadable sample %s: %s", path, exc)
    return items, problems


def load_static_dataset(root: Path = config.STATIC_SAMPLES_DIR):
    """Returns (list[StaticTake], list[str] problems)."""
    return _load_all(root, load_static_take)


def load_motion_dataset(root: Path = config.MOTION_SAMPLES_DIR):
    """Returns (list[MotionSample], list[str] problems)."""
    return _load_all(root, load_motion_sample)


def delete_sample(path: Path, root: Path = config.SAMPLES_DIR) -> None:
    """Delete one sample file (only ``.npz`` files inside the samples folder)."""
    path = Path(path).resolve()
    if path.suffix != ".npz" or Path(root).resolve() not in path.parents:
        raise DataError("refusing to delete a file outside the samples folder")
    path.unlink(missing_ok=True)


def summarize(items) -> dict[str, dict]:
    """label -> {takes, frames, sessions}"""
    out: dict[str, dict] = {}
    for it in items:
        d = out.setdefault(it.label, {"takes": 0, "frames": 0, "sessions": set()})
        d["takes"] += 1
        d["frames"] += len(it)
        d["sessions"].add(it.session)
    return out


# ------------------------------------------------------------------------------------------------
# Legacy import
# ------------------------------------------------------------------------------------------------
def read_legacy_dataset(path: Path = config.LEGACY_DATASET) -> list[StaticTake]:
    """Convert the original ``dataset.pkl`` into StaticTakes (one take per class).

    The pickle is the project's own file, created by the original ``collect_data.py``; pickle is
    only used here because that is the legacy format. Its 73 features begin with the 21 landmarks
    relative to the wrist and divided by the wrist-to-middle-knuckle distance, still in the
    normalised (x/width, y/height) proportions. Every feature of the new pipeline is invariant to
    translation and scale, so only the aspect ratio matters: the original collector ran at 640x480
    (verified on this laptop's camera 0), and every sample has right-hand chirality (see
    docs/PHASE1_REPORT.md), so they are stored as right-hand landmarks of a 640x480 frame.
    """
    with open(path, "rb") as fh:
        d = pickle.load(fh)   # trusted local legacy file (see docstring)
    if not isinstance(d, dict) or "data" not in d or "labels" not in d:
        raise DataError("legacy dataset has an unexpected structure")
    X = np.asarray(d["data"], dtype=np.float64)
    y = np.asarray(d["labels"]).astype(str)
    if X.ndim != 2 or X.shape[1] < 63 or len(X) != len(y):
        raise DataError(f"legacy dataset has unexpected shape {X.shape}")
    takes = []
    for label in dict.fromkeys(y):            # preserves recording order
        idx = np.where(y == label)[0]
        lm = X[idx, :63].reshape(-1, 21, 3)
        takes.append(StaticTake(
            label=label, landmarks=lm, is_left=np.zeros(len(idx), bool),
            meta={"session": "legacy", "signer": "original", "width": 640, "height": 480,
                  "source": "data/dataset.pkl", "handedness": "inferred-right",
                  "id": f"legacy_{label}", "note": "100 consecutive frames, original collector"}))
    return takes


def ensure_legacy_imported(root: Path = config.STATIC_SAMPLES_DIR,
                           legacy: Path = config.LEGACY_DATASET) -> int:
    """Import the legacy dataset once (a marker file prevents re-importing deleted takes)."""
    marker = root / LEGACY_MARKER
    if marker.exists() or not legacy.exists():
        return 0
    takes = read_legacy_dataset(legacy)
    for take in takes:
        save_static_take(take, root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f"imported {len(takes)} takes from {legacy.name} on {time.ctime()}\n", encoding="utf-8")
    log.info("Imported %d legacy takes", len(takes))
    return len(takes)
