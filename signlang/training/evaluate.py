"""Leakage-free splits, metrics, confusion matrices and report writing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def session_or_block_folds(sessions: np.ndarray, takes: np.ndarray, positions: np.ndarray,
                           take_lengths: np.ndarray, n_blocks: int = 5, purge: int = 5):
    """Folds for frame-level (static) data.

    * >= 2 recording sessions: leave-one-session-out (max 5 folds, sessions grouped round-robin).
      Nothing from a test session is ever in training.
    * only 1 session: contiguous time blocks inside each take, with ``purge`` frames removed on both
      sides of the test block (consecutive video frames are near-duplicates).

    Returns (protocol_name, list of (train_mask, test_mask)).
    """
    uniq = sorted(set(sessions.tolist()))
    if len(uniq) >= 2:
        k = min(5, len(uniq))
        groups = {s: i % k for i, s in enumerate(uniq)}
        g = np.array([groups[s] for s in sessions])
        return f"leave-session-out ({len(uniq)} sessions, {k} folds)", [(g != f, g == f) for f in range(k)]
    rel = positions / np.maximum(take_lengths, 1)
    block = np.minimum((rel * n_blocks).astype(int), n_blocks - 1)
    folds = []
    for b in range(n_blocks):
        test = block == b
        lo = np.floor(b * take_lengths / n_blocks)
        hi = np.ceil((b + 1) * take_lengths / n_blocks)
        train = (positions < lo - purge) | (positions >= hi + purge)
        folds.append((train & ~test, test))
    return f"blocked-in-time within one session ({n_blocks} blocks, {purge}-frame purge)", folds


def clip_folds(sessions: np.ndarray, labels: np.ndarray, n_splits: int = 5, seed: int = 0):
    """Folds for clip-level (motion) data: leave-session-out if possible, else stratified k-fold."""
    uniq = sorted(set(sessions.tolist()))
    if len(uniq) >= 2:
        k = min(5, len(uniq))
        groups = {s: i % k for i, s in enumerate(uniq)}
        g = np.array([groups[s] for s in sessions])
        return f"leave-session-out ({len(uniq)} sessions, {k} folds)", [(g != f, g == f) for f in range(k)]
    from sklearn.model_selection import StratifiedKFold
    counts = np.unique(labels, return_counts=True)[1]
    k = int(max(2, min(n_splits, counts.min())))
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    folds = []
    for tr, te in skf.split(np.zeros(len(labels)), labels):
        a, b = np.zeros(len(labels), bool), np.zeros(len(labels), bool)
        a[tr], b[te] = True, True
        folds.append((a, b))
    return f"stratified {k}-fold over clips (single session: clips are separate recordings)", folds


def classification_metrics(y_true, y_pred, labels: list[str]) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(str), np.asarray(y_pred).astype(str)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per = {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
           for i, lab in enumerate(labels)}
    return {"accuracy": float(np.mean(y_true == y_pred)) if len(y_true) else float("nan"),
            "macro_f1": float(np.mean(f)) if len(f) else float("nan"),
            "n": int(len(y_true)), "per_class": per,
            "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(), "labels": labels}


def format_per_class(m: dict) -> str:
    lines = [f"{'class':>10s} {'precision':>9s} {'recall':>7s} {'f1':>6s} {'n':>6s}"]
    for lab, v in m["per_class"].items():
        lines.append(f"{lab:>10s} {v['precision']:9.3f} {v['recall']:7.3f} {v['f1']:6.3f} {v['support']:6d}")
    lines.append(f"{'accuracy':>10s} {m['accuracy']:9.4f}   macro-F1 {m['macro_f1']:.4f}   n={m['n']}")
    return "\n".join(lines)


def top_confusions(m: dict, k: int = 10) -> list[tuple[str, str, int]]:
    cm, labels = np.array(m["confusion"]), m["labels"]
    off = [(labels[i], labels[j], int(cm[i, j])) for i in range(len(labels)) for j in range(len(labels))
           if i != j and cm[i, j] > 0]
    return sorted(off, key=lambda x: -x[2])[:k]


def save_confusion_png(m: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(m["confusion"], dtype=float)
    labels = m["labels"]
    row = cm.sum(1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6, 0.42 * n + 2), max(5, 0.42 * n + 1.5)))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
