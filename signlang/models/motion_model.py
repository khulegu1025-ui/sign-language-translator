"""Motion-sign model: a small temporal convolutional network (TCN) over landmark sequences.

Why a TCN: with tens of recordings per sign, a compact 1-D convolutional model trains quickly and
reliably on CPU, handles fixed-length resampled clips well and runs in ~1 ms per clip. Three
residual blocks with dilations 1/2/4 (kernel 5) see the whole 32-step clip; average + max pooling
over time feed a linear classifier. Files are loaded with ``torch.load(weights_only=True)``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .. import config
from ..sequence import N_FRAME_FEATURES, SEQ_LEN, clip_features

log = logging.getLogger(__name__)


class ModelMissing(FileNotFoundError):
    pass


def _torch():
    try:
        import torch
        return torch
    except Exception as exc:  # pragma: no cover
        raise ImportError("PyTorch is required for motion signs: pip install -r requirements.txt") from exc


def build_network(in_dim: int, n_classes: int, hidden: int = 96, dropout: float = 0.3):
    torch = _torch()
    nn = torch.nn

    class ResBlock(nn.Module):
        def __init__(self, ch: int, k: int, dilation: int, p: float):
            super().__init__()
            pad = dilation * (k - 1) // 2
            self.net = nn.Sequential(
                nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation), nn.BatchNorm1d(ch), nn.ReLU(),
                nn.Dropout(p),
                nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation), nn.BatchNorm1d(ch))
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(x + self.net(x))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Conv1d(in_dim, hidden, 1), nn.BatchNorm1d(hidden), nn.ReLU())
            self.blocks = nn.Sequential(*[ResBlock(hidden, 5, d, dropout * 0.5) for d in (1, 2, 4)])
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

        def forward(self, x):                   # x: (B, T, F)
            h = self.blocks(self.inp(x.transpose(1, 2)))
            return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))

    return TCN()


class MotionModel:
    def __init__(self, net, classes: list[str], mean: np.ndarray, std: np.ndarray, meta: dict):
        self.net, self.classes = net, list(classes)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.meta = meta
        self.seq_len = int(meta.get("seq_len", SEQ_LEN))
        self.net.eval()

    @property
    def letter_classes(self) -> set[str]:
        return {c for c in self.classes if len(c) == 1 and c.isalpha()}

    def predict_features(self, feats: np.ndarray) -> np.ndarray:
        """feats: (T, F) or (B, T, F) -> probabilities (n_classes,) or (B, n_classes)."""
        torch = _torch()
        x = np.asarray(feats, dtype=np.float32)
        single = x.ndim == 2
        if single:
            x = x[None]
        x = (x - self.mean) / self.std
        with torch.no_grad():
            p = torch.softmax(self.net(torch.from_numpy(x)), dim=1).numpy()
        return p[0] if single else p

    def predict_clip(self, hands, pose, t, width: int, height: int, dominant: str = "right") -> np.ndarray:
        return self.predict_features(clip_features(hands, pose, t, width, height, dominant, self.seq_len))

    # -------------------------------------------------------------------------------------------
    def save(self, directory: Path = config.MOTION_MODEL_DIR) -> None:
        torch = _torch()
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), directory / "model.pt")
        meta = {**self.meta, "classes": self.classes, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "seq_len": self.seq_len, "in_dim": int(self.mean.shape[-1])}
        (directory / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path = config.MOTION_MODEL_DIR) -> "MotionModel":
        torch = _torch()
        mp, jp = directory / "model.pt", directory / "meta.json"
        if not mp.exists() or not jp.exists():
            raise ModelMissing(f"No motion model in {directory}. Record motion signs and train first.")
        meta = json.loads(jp.read_text(encoding="utf-8"))
        if int(meta.get("in_dim", -1)) != N_FRAME_FEATURES:
            raise ValueError("motion model was trained with a different feature version; retrain it")
        net = build_network(meta["in_dim"], len(meta["classes"]), meta.get("hidden", 96), meta.get("dropout", 0.3))
        net.load_state_dict(torch.load(mp, map_location="cpu", weights_only=True))
        return cls(net, meta["classes"], np.array(meta["mean"]), np.array(meta["std"]), meta)
