"""Before/after benchmark: original pipeline vs new pipeline on the same held-out data.

1. Frame level: blocked 5-fold CV (contiguous held-out blocks, purge gap) on the original dataset,
   clean and under simulated live conditions.
2. End-to-end typing: simulated fingerspelling streams built from *held-out* frames (letters held
   for a while, interpolated hand transitions that move the wrist, hand leaving between words),
   decoded by (a) an exact replica of the original app's decision logic with the original model
   configuration and (b) the new engine. Scored by character error rate (edit distance).

Everything here is simulation on recorded landmarks: it isolates the model and decision logic,
not MediaPipe tracking quality, lighting or a different signer. Those need a live test
(see README, "Testing with the camera").
"""
from __future__ import annotations

import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .. import config
from ..config import Settings, StaticTrainConfig
from ..data_store import read_legacy_dataset
from ..detection import FrameObservation, HandObservation
from ..features import (augment_hand, legacy_features, normalize_hand, palm_scale, rot_y, rot_z,
                        static_features, to_isotropic)
from ..recognition.engine import RecognitionEngine
from .evaluate import classification_metrics, format_per_class, save_confusion_png, write_json
from .train_static import DEFAULT_CLASSIFIER, _fit_model, augmented

W, H, FPS = 640, 480, 25.0


def legacy_classifier():
    """The original training configuration (train_model.py)."""
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
    svm = SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)
    return Pipeline([("scaler", StandardScaler()), ("clf", VotingClassifier([("rf", rf), ("svm", svm)], voting="soft"))])


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ------------------------------------------------------------------------------------------------
# Exact replica of the original app.py decision logic (MIN_CONFIDENCE 0.70, 10-frame vote,
# CONFIRM_TIME 1.5 s, COOLDOWN_TIME 1.0 s, SPACE/DEL/ENTER handling, capitalisation)
# ------------------------------------------------------------------------------------------------
def legacy_decode(probs_seq, times, classes) -> str:
    pred_buffer = deque(maxlen=10)
    sentence, last_pred, pred_start, cooldown_end, just_spoken = "", None, None, 0.0, False
    for probs, now in zip(probs_seq, times):
        prediction = None
        if probs is not None:
            idx = int(np.argmax(probs))
            pred_buffer.append(str(classes[idx]) if probs[idx] >= 0.70 else None)
            votes = [p for p in pred_buffer if p is not None]
            prediction = Counter(votes).most_common(1)[0][0] if votes else None
        if prediction is not None and now > cooldown_end:
            if prediction == last_pred:
                if now - (pred_start or now) >= 1.5:
                    if prediction == "SPACE":
                        sentence += " "
                        just_spoken = False
                    elif prediction == "DEL":
                        sentence = sentence[:-1]
                        just_spoken = False
                    elif prediction == "ENTER":
                        just_spoken = True
                    else:
                        if just_spoken:
                            sentence, just_spoken = "", False
                        sentence += prediction.upper() if (not sentence or sentence[-1] == " ") else prediction.lower()
                    cooldown_end, last_pred, pred_start = now + 1.0, None, None
            else:
                last_pred, pred_start = prediction, now
        elif prediction != last_pred:
            last_pred, pred_start = None, None
    return sentence


def new_decode(engine: RecognitionEngine, frames) -> str:
    from ..sentence import SentenceBuilder
    engine.reset()
    sb = SentenceBuilder()
    for obs in frames:
        for ev in engine.process(obs).events:
            if ev.kind == "letter":
                sb.add_letter(ev.text)
            elif ev.kind == "command":
                {"SPACE": sb.space, "DEL": sb.delete, "ENTER": sb.commit}[ev.text]()
    return sb.text


# ------------------------------------------------------------------------------------------------
def make_stream(word: str, pool: dict[str, np.ndarray], rng, hold_s: float, rot: float, tilt: float,
                left: bool, noise: float = 0.01):
    """Frames (list of (landmarks_normalised (21,3) | None, is_left, t)) for one word.

    A held letter replays consecutive held-out frames of that letter, going back and forth
    (ping-pong) so the hand never jumps; ``noise`` is per-landmark jitter in palm units."""
    frames, t = [], 0.0
    palm_px = rng.uniform(45, 65)
    shapes, positions = [], []
    for ch in word:
        cand = pool[ch]
        start = int(rng.integers(0, len(cand)))
        n = max(2, int(round(hold_s * FPS)))
        period = max(2 * len(cand) - 2, 1)
        seq_idx = [(m if m < len(cand) else period - m) for m in ((start + i) % period for i in range(n))]
        th, ph = np.radians(rng.uniform(-rot, rot)), np.radians(rng.uniform(-tilt, tilt))
        seq = []
        for i in seq_idx:
            q = rot_y(rot_z(cand[i], th), ph)
            q = q + rng.normal(0, noise, q.shape)
            seq.append(q - q[0])
        shapes.append(seq)
        positions.append(np.array([W * 0.5 + rng.uniform(-60, 60), H * 0.62 + rng.uniform(-40, 40), 0.0]))

    def emit(shape, pos):
        q = shape * palm_px
        if left:
            q[:, 0] = -q[:, 0]
        return (q + pos) / np.array([W, H, W])

    for _ in range(int(0.6 * FPS)):                            # hand not yet in view
        frames.append((None, left, t)); t += 1 / FPS
    for k, seq in enumerate(shapes):
        for q in seq:
            frames.append((emit(q, positions[k]), left, t)); t += 1 / FPS
        if k + 1 < len(shapes):                                 # move to the next letter
            n_tr = int(0.3 * FPS)
            a, b = seq[-1], shapes[k + 1][0]
            for i in range(1, n_tr + 1):
                w = i / (n_tr + 1)
                q = (1 - w) * a + w * b
                q = q + rng.normal(0, noise, q.shape)
                q = (q - q[0]) / max(palm_scale(q - q[0]), 1e-6)
                p = (1 - w) * positions[k] + w * positions[k + 1]
                frames.append((emit(q, p), left, t)); t += 1 / FPS
    for _ in range(int(0.8 * FPS)):                            # hand drops
        frames.append((None, left, t)); t += 1 / FPS
    return frames


SCENARIOS = {
    "steady (rot +-5deg, right hand, hold 2.0 s)": dict(rot=5, tilt=5, left=False, hold_s=2.0),
    "natural (rot +-20deg, tilt +-15deg, hold 2.0 s)": dict(rot=20, tilt=15, left=False, hold_s=2.0),
    "natural, left hand": dict(rot=20, tilt=15, left=True, hold_s=2.0),
    "natural, faster (hold 1.0 s)": dict(rot=20, tilt=15, left=False, hold_s=1.0),
    "natural, jittery landmarks (noise x2.5)": dict(rot=20, tilt=15, left=False, hold_s=2.0, noise=0.025),
}


def run_benchmark(words_per_fold: int = 8, report_dir: Path = config.REPORTS_DIR, log=print) -> dict:
    if not config.LEGACY_DATASET.exists():
        raise FileNotFoundError(f"The benchmark needs the original dataset {config.LEGACY_DATASET}, which is not "
                                "part of the repository. Copy dataset.pkl into the data folder to run it.")
    takes = read_legacy_dataset(config.LEGACY_DATASET)
    norm, labels, pos = [], [], []
    for take in takes:
        for i, lm in enumerate(take.landmarks):
            norm.append(normalize_hand(to_isotropic(lm, 640, 480), False))
            labels.append(take.label)
            pos.append(i)
    norm, labels, pos = np.array(norm), np.array(labels), np.array(pos)
    legacy_X = np.array([legacy_features(p / np.array([1.0, 1.0, 1.0])) for p in norm])
    letters = [c for c in sorted(set(labels)) if len(c) == 1]
    rng = np.random.default_rng(7)
    cfg = StaticTrainConfig()
    settings = Settings()

    frame_res = {"legacy": {}, "new": {}}
    typing = {s: {"legacy": [], "new": []} for s in SCENARIOS}
    for k in range(5):
        lo, hi = 20 * k, 20 * (k + 1)
        te = (pos >= lo) & (pos < hi)
        tr = (pos < lo - 5) | (pos >= hi + 5)
        t0 = time.time()
        old = legacy_classifier().fit(legacy_X[tr], labels[tr])
        for e in old.named_steps["clf"].named_estimators_.values():
            if hasattr(e, "n_jobs"):
                e.n_jobs = 1
        X, y = augmented(norm[tr], labels[tr], cfg.augment_copies, cfg, rng)
        new = _fit_model(X, y, DEFAULT_CLASSIFIER, cfg)
        log(f"  fold {k + 1}/5 models trained ({time.time() - t0:.0f}s)")

        # ---- frame level --------------------------------------------------------------------
        for cond in ("clean", "natural", "left hand"):
            q = norm[te]
            if cond != "clean":
                q = np.array([augment_hand(p, rng, 20, 15, 0.05, 0.01) for p in q])
            left_q = q.copy()
            if cond == "left hand":
                left_q[:, :, 0] *= -1
            po = np.array(old.classes_)[old.predict_proba(np.array([legacy_features(p) for p in left_q])).argmax(1)]
            pn_feats = np.array([static_features(normalize_hand(p, cond == "left hand")) for p in left_q])
            pn = np.array(new.classes)[new.predict_proba_batch(pn_feats).argmax(1)]
            for name, pr in (("legacy", po), ("new", pn)):
                yt, yp = frame_res[name].setdefault(cond, ([], []))
                yt.extend(labels[te]); yp.extend(pr)

        # ---- end-to-end typing --------------------------------------------------------------------
        pool = {c: norm[te & (labels == c)] for c in letters}
        engine = RecognitionEngine(settings, static_model=new)
        for sname, sc in SCENARIOS.items():
            for _ in range(words_per_fold):
                n = int(rng.integers(4, 7))
                word = [str(rng.choice(letters))]
                while len(word) < n:
                    c = str(rng.choice(letters))
                    if c != word[-1]:
                        word.append(c)
                word = "".join(word)
                frames = make_stream(word, pool, rng, **sc)
                # original pipeline: legacy features straight from normalised coordinates, no mirroring
                old_probs = [None if lm is None else old.predict_proba(legacy_features(lm).reshape(1, -1))[0]
                             for lm, _, _ in frames]
                old_text = legacy_decode(old_probs, [f[2] for f in frames], old.classes_)
                obs = [FrameObservation(W, H, t, [] if lm is None else [HandObservation(lm, left, 0.95)])
                       for lm, left, t in frames]
                new_text = new_decode(engine, obs)
                typing[sname]["legacy"].append((word, old_text))
                typing[sname]["new"].append((word, new_text))

    # ---- summarise ---------------------------------------------------------------------------
    out = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "frame_level": {}, "typing": {}}
    classes = sorted(set(labels))
    for name in ("legacy", "new"):
        for cond, (yt, yp) in frame_res[name].items():
            m = classification_metrics(yt, yp, classes)
            out["frame_level"].setdefault(cond, {})[name] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
            if cond == "natural":
                out.setdefault("per_class_natural", {})[name] = m
                save_confusion_png(m, report_dir / f"benchmark_confusion_{name}_natural.png",
                                   f"{'Original' if name == 'legacy' else 'New'} model - held-out frames, natural variation")
    for sname, res in typing.items():
        out["typing"][sname] = {}
        for name, pairs in res.items():
            chars = sum(len(w) for w, _ in pairs)
            errs = sum(levenshtein(w.upper(), t.upper()) for w, t in pairs)
            out["typing"][sname][name] = {
                "cer": errs / chars, "words_exact": float(np.mean([w.upper() == t.upper() for w, t in pairs])),
                "letters": chars, "examples": [f"{w} -> {t!r}" for w, t in pairs[:4]]}
    write_json(out, report_dir / "benchmark.json")
    lines = ["Benchmark: original vs new pipeline (held-out blocks of the original dataset)",
             f"generated {out['generated']}", "", "Frame-level accuracy (blocked 5-fold CV):"]
    for cond, v in out["frame_level"].items():
        lines.append(f"  {cond:10s} original {v['legacy']['accuracy'] * 100:6.2f}%   new {v['new']['accuracy'] * 100:6.2f}%")
    lines += ["", "End-to-end typing on simulated fingerspelling (character error rate, lower is better):"]
    for sname, v in out["typing"].items():
        lines.append(f"  {sname:48s} original CER {v['legacy']['cer'] * 100:5.1f}% (words exact {v['legacy']['words_exact'] * 100:5.1f}%)"
                     f"   new CER {v['new']['cer'] * 100:5.1f}% (words exact {v['new']['words_exact'] * 100:5.1f}%)")
        lines.append(f"      e.g. original: {v['legacy']['examples'][:2]}   new: {v['new']['examples'][:2]}")
    lines += ["", "Per-class (natural variation) - original:", format_per_class(out["per_class_natural"]["legacy"]),
              "", "Per-class (natural variation) - new:", format_per_class(out["per_class_natural"]["new"])]
    (report_dir / "benchmark.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines[:16]))
    return out


if __name__ == "__main__":
    run_benchmark()
