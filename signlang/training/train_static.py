"""Train and evaluate the static letter model from recorded takes (data/samples/static).

Evaluation never mixes frames of the same recording moment into train and test:
leave-session-out when several sessions exist, otherwise contiguous time blocks with a purge gap.
Besides clean held-out frames, the same held-out frames are tested under simulated live
conditions (rotations, tilt, noise, camera aspect), and in-between "transition" poses are used to
measure how often the model would type a letter that is not there.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .. import config
from ..config import StaticTrainConfig
from ..data_store import ensure_legacy_imported, load_static_dataset
from ..features import augment_hand, normalize_hand, palm_scale, rot_y, rot_z, static_features, to_isotropic
from ..models.static_model import StaticModel
from .evaluate import (classification_metrics, format_per_class, save_confusion_png,
                       session_or_block_folds, top_confusions, write_json)

# ExtraTrees: same accuracy as SVC/LogReg/MLP under stress, but by far the best at NOT accepting
# in-between poses (6.9% vs 31-79% at the default gate) - see docs/RESULTS.md.
DEFAULT_CLASSIFIER = "extratrees"
GATE = (0.60, 0.20)   # confidence / margin used to report coverage (matches sensitivity 0.5)


def auto_exclude() -> set[str]:
    """J and Z are left out of the letter model once the motion model has 3+ clips of them."""
    from ..data_store import load_motion_dataset
    counts = Counter(s.label for s in load_motion_dataset()[0])
    return {c for c in config.MOTION_LETTERS if counts.get(c, 0) >= 3}


def make_classifier(name: str, random_state: int = 42):
    if name == "extratrees":
        return ExtraTreesClassifier(150, min_samples_leaf=2, n_jobs=-1, random_state=random_state)
    if name == "svc":
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=random_state))
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=3, max_iter=3000))
    if name == "et+lr":
        return VotingClassifier([
            ("et", ExtraTreesClassifier(150, min_samples_leaf=2, n_jobs=-1, random_state=random_state)),
            ("lr", make_pipeline(StandardScaler(), LogisticRegression(C=3, max_iter=3000)))], voting="soft")
    raise ValueError(f"unknown classifier {name!r}")


# ------------------------------------------------------------------------------------------------
def load_frames(root: Path, exclude: set[str], log: Callable[[str], None]):
    takes, problems = load_static_dataset(root)
    for p in problems:
        log(f"  [skipped corrupt take] {p}")
    norm, labels, sessions, take_ids, positions, lengths = [], [], [], [], [], []
    bad = 0
    for ti, take in enumerate(takes):
        if take.label in exclude:
            continue
        for i, (lm, left) in enumerate(zip(take.landmarks, take.is_left)):
            try:
                norm.append(normalize_hand(to_isotropic(lm, take.width, take.height), bool(left)))
            except ValueError:
                bad += 1
                continue
            labels.append(take.label)
            sessions.append(take.session)
            take_ids.append(ti)
            positions.append(i)
            lengths.append(len(take))
    if bad:
        log(f"  [warn] skipped {bad} degenerate frames")
    return (np.array(norm), np.array(labels), np.array(sessions), np.array(take_ids),
            np.array(positions), np.array(lengths), problems)


def featurize(norm: np.ndarray) -> np.ndarray:
    return np.stack([static_features(p) for p in norm]) if len(norm) else np.zeros((0, 0), np.float32)


def augmented(norm, labels, copies: int, cfg: StaticTrainConfig, rng):
    X, y = [featurize(norm)], [labels]
    for _ in range(copies):
        X.append(np.stack([static_features(augment_hand(p, rng, cfg.rot_inplane_deg, cfg.rot_outplane_deg,
                                                         cfg.aspect_jitter, cfg.jitter_sigma)) for p in norm]))
        y.append(labels)
    return np.concatenate(X), np.concatenate(y)


def _renorm(q: np.ndarray) -> np.ndarray:
    q = q - q[0]
    return q / max(palm_scale(q), 1e-6)


STRESS = {
    "clean": lambda p, r: p,
    "rotate +15deg": lambda p, r: _renorm(rot_z(p, np.radians(15))),
    "rotate -15deg": lambda p, r: _renorm(rot_z(p, np.radians(-15))),
    "rotate +25deg": lambda p, r: _renorm(rot_z(p, np.radians(25))),
    "rotate -25deg": lambda p, r: _renorm(rot_z(p, np.radians(-25))),
    "tilt 25deg": lambda p, r: _renorm(rot_y(p, np.radians(25))),
    "noise 3%": lambda p, r: _renorm(p + r.normal(0, 0.03, p.shape)),
    "realistic mix": lambda p, r: augment_hand(p, r, 20, 20, 0.05, 0.02),
}


def transitions(norm, labels, n: int, rng) -> np.ndarray:
    """In-between poses: interpolation (35-65%) between frames of two different letters."""
    i, j = rng.integers(0, len(norm), n * 2), rng.integers(0, len(norm), n * 2)
    keep = labels[i] != labels[j]
    i, j = i[keep][:n], j[keep][:n]
    w = rng.uniform(0.35, 0.65, len(i))[:, None, None]
    return featurize(np.array([_renorm(q) for q in (1 - w) * norm[i] + w * norm[j]]))


def _accepted(P: np.ndarray, gate=GATE) -> np.ndarray:
    s = np.sort(P, axis=1)[:, ::-1]
    return (s[:, 0] >= gate[0]) & (s[:, 0] - s[:, 1] >= gate[1])


# ------------------------------------------------------------------------------------------------
def train_static(cfg: StaticTrainConfig | None = None, classifier: str = DEFAULT_CLASSIFIER,
                 samples_root: Path = config.STATIC_SAMPLES_DIR, model_dir: Path = config.STATIC_MODEL_DIR,
                 report_dir: Path = config.REPORTS_DIR, exclude: set[str] | None = None,
                 evaluate: bool = True, import_legacy: bool = True,
                 log: Callable[[str], None] = print) -> dict:
    cfg = cfg or StaticTrainConfig()
    rng = np.random.default_rng(cfg.random_state)
    if import_legacy:
        n = ensure_legacy_imported(samples_root)
        if n:
            log(f"  imported {n} takes from the original dataset.pkl (file left unchanged)")
    exclude = set(exclude or ())
    norm, labels, sessions, take_ids, positions, lengths, problems = load_frames(samples_root, exclude, log)
    counts = Counter(labels.tolist())
    classes = sorted(c for c, k in counts.items() if k >= 10)
    if len(classes) < 2:
        raise RuntimeError(f"Need at least 2 letters with 10+ frames each (found {dict(counts) or 'none'}). "
                           "Record letters in Data Studio (python record.py), or copy the original "
                           "dataset.pkl into the data folder.")
    keep = np.isin(labels, classes)
    norm, labels, sessions, take_ids, positions, lengths = (a[keep] for a in (norm, labels, sessions, take_ids, positions, lengths))
    n_sessions = {c: len(set(sessions[labels == c])) for c in classes}
    log(f"  {len(labels)} frames, {len(classes)} classes, {len(set(sessions))} session(s), classifier={classifier}")
    if exclude:
        log(f"  excluded classes: {sorted(exclude)}")

    report: dict = {"type": "static", "trained": time.strftime("%Y-%m-%d %H:%M:%S"), "classifier": classifier,
                    "classes": classes, "frames_per_class": {c: counts[c] for c in classes},
                    "sessions_per_class": n_sessions, "skipped_files": problems,
                    "gate": {"min_confidence": GATE[0], "min_margin": GATE[1]}}
    if evaluate:
        protocol, folds = session_or_block_folds(sessions, take_ids, positions, lengths)
        log(f"  evaluation: {protocol}")
        preds = {s: ([], []) for s in STRESS}
        cover = {s: [] for s in STRESS}
        acc_when_accepted = {s: [] for s in STRESS}
        trans_fa = []
        for k, (tr, te) in enumerate(folds):
            known = set(labels[tr])
            te = te & np.isin(labels, list(known))
            if te.sum() == 0:
                continue
            Xtr, ytr = augmented(norm[tr], labels[tr], cfg.augment_copies, cfg, rng)
            model = _fit_model(Xtr, ytr, classifier, cfg)
            for name, fn in STRESS.items():
                Xs = featurize(np.array([fn(p, rng) for p in norm[te]]))
                P = model.predict_proba_batch(Xs)
                yp = np.array(model.classes)[P.argmax(1)]
                preds[name][0].extend(labels[te])
                preds[name][1].extend(yp)
                a = _accepted(P)
                cover[name].append(a.mean())
                if a.any():
                    acc_when_accepted[name].append(np.mean(yp[a] == labels[te][a]))
            Xt = transitions(norm[te], labels[te], 300, rng)
            trans_fa.append(_accepted(model.predict_proba_batch(Xt)).mean())
            log(f"  fold {k + 1}/{len(folds)}: clean acc {np.mean(np.array(preds['clean'][1][-te.sum():]) == labels[te]):.4f}")

        stress = {}
        for name in STRESS:
            m = classification_metrics(preds[name][0], preds[name][1], classes)
            stress[name] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                            "coverage_at_gate": float(np.mean(cover[name])),
                            "accuracy_when_accepted": float(np.mean(acc_when_accepted[name])) if acc_when_accepted[name] else None}
            if name in ("clean", "realistic mix"):
                report[f"metrics_{name.replace(' ', '_')}"] = m
        report.update({
            "protocol": protocol, "stress": stress,
            "transition_false_accept": float(np.mean(trans_fa)),
            "top_confusions_clean": top_confusions(report["metrics_clean"]),
            "top_confusions_realistic": top_confusions(report["metrics_realistic_mix"]),
        })
        log("\n  held-out accuracy under simulated conditions:")
        for name, v in stress.items():
            log(f"    {name:15s} acc {v['accuracy'] * 100:6.2f}%   accepted {v['coverage_at_gate'] * 100:5.1f}% of frames")
        log(f"    single frames of in-between (transition) poses accepted as a letter: "
            f"{report['transition_false_accept'] * 100:.1f}% (the decoder's hold time filters these further)")
        log("\n" + format_per_class(report["metrics_clean"]))

    log("  training final model on all data...")
    X, y = augmented(norm, labels, cfg.augment_copies, cfg, rng)
    model = _fit_model(X, y, classifier, cfg)
    model.meta.update({"trained": report["trained"], "classifier": classifier,
                       "protocol": report.get("protocol"), "frames_per_class": report["frames_per_class"],
                       "cv_accuracy_clean": report.get("stress", {}).get("clean", {}).get("accuracy"),
                       "cv_accuracy_realistic": report.get("stress", {}).get("realistic mix", {}).get("accuracy"),
                       "excluded": sorted(exclude)})
    model.save(model_dir)
    _write_reports(report, report_dir)
    log(f"  saved static model -> {model_dir}")
    return report


def _fit_model(X, y, classifier: str, cfg: StaticTrainConfig) -> StaticModel:
    est = make_classifier(classifier, cfg.random_state).fit(X, y)
    return StaticModel(est, sorted(set(y.tolist())), {})


def _write_reports(report: dict, report_dir: Path) -> None:
    write_json(report, report_dir / "static_report.json")
    if "metrics_clean" not in report:
        return
    save_confusion_png(report["metrics_clean"], report_dir / "static_confusion_clean.png",
                       f"Letters, held-out clean - {report['protocol']}")
    save_confusion_png(report["metrics_realistic_mix"], report_dir / "static_confusion_realistic.png",
                       "Letters, held-out with simulated live variation (rot/tilt +-20deg, noise)")
    lines = [f"Static letter model report ({report['trained']})", f"Classifier: {report['classifier']}",
             f"Protocol: {report['protocol']}", "", "Held-out accuracy under simulated conditions:"]
    for name, v in report["stress"].items():
        lines.append(f"  {name:15s} {v['accuracy'] * 100:6.2f}%  (frames accepted at gate: {v['coverage_at_gate'] * 100:5.1f}%)")
    lines += [f"  transition poses accepted as a letter: {report['transition_false_accept'] * 100:.1f}%", "",
              "Per-class, clean held-out:", format_per_class(report["metrics_clean"]), "",
              "Per-class, simulated live variation:", format_per_class(report["metrics_realistic_mix"]), "",
              "Most frequent confusions (realistic): " + ", ".join(f"{a}->{b} x{n}" for a, b, n in report["top_confusions_realistic"])]
    (report_dir / "static_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
