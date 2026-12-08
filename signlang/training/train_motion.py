"""Train and evaluate the motion-sign TCN from recorded clips (data/samples/motion)."""
from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np

from .. import config
from ..config import MotionTrainConfig
from ..data_store import MotionSample, load_motion_dataset
from ..models.motion_model import MotionModel, build_network
from ..sequence import augment_clip, clip_features
from .evaluate import (classification_metrics, clip_folds, format_per_class, save_confusion_png,
                       top_confusions, write_json)

MIN_PER_CLASS = 3


class TrainingError(RuntimeError):
    pass


def _features(s: MotionSample, seq_len: int, rng=None) -> np.ndarray:
    hands, pose, t = (s.hands, s.pose, s.t) if rng is None else augment_clip(s.hands, s.pose, s.t, rng)
    return clip_features(hands, pose, t, s.width, s.height, s.meta.get("dominant_hand", "right"), seq_len)


def build_arrays(samples: list[MotionSample], cfg: MotionTrainConfig, copies: int, rng) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for s in samples:
        X.append(_features(s, cfg.seq_len))
        y.append(s.label)
        for _ in range(copies):
            X.append(_features(s, cfg.seq_len, rng))
            y.append(s.label)
    return np.stack(X).astype(np.float32), np.array(y)


def fit_network(X: np.ndarray, y: np.ndarray, classes: list[str], cfg: MotionTrainConfig,
                log: Callable[[str], None] = print):
    import torch
    torch.manual_seed(cfg.random_state)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    mean = X.reshape(-1, X.shape[-1]).mean(0)
    std = X.reshape(-1, X.shape[-1]).std(0) + 1e-3
    Xn = torch.from_numpy(((X - mean) / std).astype(np.float32))
    idx = {c: i for i, c in enumerate(classes)}
    yt = torch.tensor([idx[c] for c in y])
    counts = np.bincount(yt.numpy(), minlength=len(classes)).astype(np.float64)
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(classes), dtype=torch.float32)

    net = build_network(X.shape[-1], len(classes), cfg.hidden, cfg.dropout)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = max(1, int(np.ceil(len(Xn) / cfg.batch_size))) * cfg.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    g = torch.Generator().manual_seed(cfg.random_state)
    net.train()
    for epoch in range(cfg.epochs):
        perm = torch.randperm(len(Xn), generator=g)
        total = 0.0
        for i in range(0, len(Xn), cfg.batch_size):
            b = perm[i:i + cfg.batch_size]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(net(Xn[b]), yt[b])
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)
        if (epoch + 1) % max(1, cfg.epochs // 4) == 0:
            log(f"    epoch {epoch + 1}/{cfg.epochs}  loss {total / len(Xn):.3f}")
    net.eval()
    return net, mean, std


def train_motion(cfg: MotionTrainConfig | None = None, samples_root: Path = config.MOTION_SAMPLES_DIR,
                 model_dir: Path = config.MOTION_MODEL_DIR, report_dir: Path = config.REPORTS_DIR,
                 copies: int = 20, evaluate: bool = True, log: Callable[[str], None] = print) -> dict:
    cfg = cfg or MotionTrainConfig()
    rng = np.random.default_rng(cfg.random_state)
    samples, problems = load_motion_dataset(samples_root)
    for p in problems:
        log(f"  [skipped corrupt sample] {p}")
    counts = Counter(s.label for s in samples)
    usable = sorted(c for c, n in counts.items() if n >= MIN_PER_CLASS)
    dropped = sorted(c for c, n in counts.items() if n < MIN_PER_CLASS)
    if dropped:
        log(f"  [warn] classes with fewer than {MIN_PER_CLASS} clips are ignored: {dropped}")
    if len(usable) < 2:
        raise TrainingError("Need at least 2 motion signs with 3+ recordings each "
                            f"(found: {dict(counts) or 'none'}). Record more in Data Studio.")
    if config.NONE_LABEL not in usable:
        log(f"  [warn] no '{config.NONE_LABEL}' recordings: the model cannot say 'no sign' and will "
            "turn ordinary movements into words. Record some in Data Studio.")
    samples = [s for s in samples if s.label in usable]
    labels = np.array([s.label for s in samples])
    sessions = np.array([s.session for s in samples])
    log(f"  {len(samples)} clips, {len(usable)} classes, {len(set(sessions))} session(s): "
        + ", ".join(f"{c}={counts[c]}" for c in usable))

    report: dict = {"type": "motion", "trained": time.strftime("%Y-%m-%d %H:%M:%S"), "classes": usable,
                    "counts": {c: counts[c] for c in usable}, "skipped_files": problems}
    if evaluate:
        protocol, folds = clip_folds(sessions, labels)
        log(f"  evaluation: {protocol}")
        y_true, y_pred = [], []
        for k, (tr, te) in enumerate(folds):
            train_s = [s for s, m in zip(samples, tr) if m]
            test_s = [s for s, m in zip(samples, te) if m]
            known = set(s.label for s in train_s)
            test_s = [s for s in test_s if s.label in known]
            if not test_s or len(known) < 2:
                continue
            log(f"  fold {k + 1}/{len(folds)}: train {len(train_s)} clips, test {len(test_s)} clips")
            Xtr, ytr = build_arrays(train_s, cfg, copies, rng)
            net, mean, std = fit_network(Xtr, ytr, sorted(known), cfg, log)
            m = MotionModel(net, sorted(known), mean, std, {"seq_len": cfg.seq_len})
            probs = m.predict_features(np.stack([_features(s, cfg.seq_len) for s in test_s]))
            y_true += [s.label for s in test_s]
            y_pred += [m.classes[i] for i in probs.argmax(1)]
        metrics = classification_metrics(y_true, y_pred, usable)
        report.update({"protocol": protocol, "metrics": metrics,
                       "top_confusions": top_confusions(metrics)})
        log("\n" + format_per_class(metrics))

    log("  training final model on all clips...")
    X, y = build_arrays(samples, cfg, copies, rng)
    net, mean, std = fit_network(X, y, usable, cfg, log)
    model = MotionModel(net, usable, mean, std,
                        {"seq_len": cfg.seq_len, "hidden": cfg.hidden, "dropout": cfg.dropout,
                         "trained": report["trained"], "counts": report["counts"],
                         "cv_accuracy": report.get("metrics", {}).get("accuracy")})
    model.save(model_dir)
    write_json(report, report_dir / "motion_report.json")
    if "metrics" in report:
        save_confusion_png(report["metrics"], report_dir / "motion_confusion.png",
                           f"Motion signs - {report['protocol']}")
        (report_dir / "motion_report.txt").write_text(
            f"Motion model report ({report['trained']})\nProtocol: {report['protocol']}\n\n"
            + format_per_class(report["metrics"]) + "\n", encoding="utf-8")
    log(f"  saved motion model -> {model_dir}")
    return report
