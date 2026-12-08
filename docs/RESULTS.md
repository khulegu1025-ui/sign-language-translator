# Measured results: original vs new

All numbers come from the scripts in this project. They can be reproduced with the original `data/dataset.pkl`,
which is not part of the repository:

```powershell
python train.py static
```

```powershell
python train.py benchmark
```

They write `reports/static_report.{txt,json}` and `reports/benchmark.{txt,json}`, plus the confusion-matrix PNGs.
Results below are from the runs of 2026-12-08 (static model trained 17:08, benchmark 17:23).

## 1. How it was measured (read this first)

* **Data:** the only letter data is the original `data/dataset.pkl`: one person, one session, right hand,
  one camera, 100 consecutive frames per sign (29 signs: A–Z plus SPACE, DEL, ENTER).
* **No leakage:** the frames of each sign are split into 5 contiguous time blocks of 20 frames. Each block is held out
  in turn, and the 5 frames on each side of it are dropped from training (*blocked 5-fold CV with purge*). The
  original report's 99.14% came from a random split, where neighbouring near-identical frames end up on both sides.
* **Leave-session-out** evaluation is built in and is used automatically once a second recording session exists
  (Data Studio). It could not be used here because there is only one session.
* **Simulated variation:** real variation (other people, lighting, angles) is not in the data. The held-out frames
  are therefore transformed:
  * *natural:* in-plane rotation ±20°, out-of-plane tilt ±15°, 5% aspect change, 1% landmark noise;
  * *left hand:* the natural variation plus a mirror image.
  These test robustness to angle and handedness. They do **not** replace a test with a different signer.
* **End-to-end typing:** random 4–6 letter words are "fingerspelled" with held-out frames from the held-out block.
  * Each letter is held 2.0 s (or 1.0 s), with a 0.3 s interpolated transition between letters and the hand entering and leaving.
  * Recognition runs at 25 fps with per-frame landmark noise.
  * Both pipelines see exactly the same frames. The *original* is an exact re-implementation of the decision logic in `legacy/app_original.py`
    (10-frame vote, 0.70 confidence, 1.5 s hold, 1 s cooldown). The *new* pipeline is the full `RecognitionEngine` used by the app.
  * Score: character error rate (CER = edit distance / letters; lower is better) and the share of words typed exactly.
  * 40 words per scenario (8 per fold × 5 folds), about 200 letters each.
* **Not measured:** live camera use, lighting, motion blur, other signers, and the motion signs (no motion data
  exists; see section 6).

## 2. End-to-end typing (the number that matters to a user)

| Scenario (simulated, held-out frames) | Original CER | New CER | Original words exact | New words exact |
|---|---:|---:|---:|---:|
| Steady (±5°, right hand, 2.0 s per letter) | 64.3% | **3.6%** | 0% | **82.5%** |
| Natural angles (±20° rotation, ±15° tilt) | 83.4% | **5.0%** | 0% | **77.5%** |
| Natural angles, **left hand** | 100.0% | **4.6%** | 0% | **77.5%** |
| Natural angles, **faster** (1.0 s per letter) | 99.5% | **7.1%** | 0% | **70.0%** |
| Natural angles, **2.5× landmark jitter** | 83.6% | **7.7%** | 0% | **65.0%** |

Why the original types so little even at 98% frame accuracy:
* it needs a 1.5 s hold restarted by any flickering frame;
* it ignores handedness;
* its vote keeps stale frames.

The remaining errors of the new pipeline are mostly **J dropped** (e.g. `CQGNLJ → Cqgnl`, `EJQFK → Eqfk`). J is a
motion letter, and its single-frame shape is close to I. Recording J and Z as motion clips fixes this by design
(section 6).

## 3. Frame-level accuracy (blocked 5-fold CV, held-out frames)

| Condition | Original model | New model |
|---|---:|---:|
| Clean held-out frames | 98.62% | 98.93% |
| Natural angle variation | 78.55% | **98.66%** |
| Left hand (natural variation + mirror) | 47.31% | **98.55%** |

Stress tests of the final model (`reports/static_report.txt`, same protocol). The original model's numbers are
from the Phase 1 analysis (`docs/PHASE1_REPORT.md`).

| Condition | Original | New |
|---|---:|---:|
| Clean | 98.59% | 98.97% |
| Rotated +15° / −15° | 88.5% / 84.9% | 98.97% / 98.34% |
| Rotated +25° | 65.0% | 97.59% |
| Tilted 25° out of plane | 93.4% | 98.69% |
| Landmark noise 3% of palm size | 98.2% | 98.55% |
| Realistic mix | not measured | 98.17% |
| Pure mirror image (left hand) | 72.2% | see the table above |

**"Unknown" instead of guessing:** of synthetic in-between poses (blends of two different letters), the new
pipeline accepts **7.9%** as a letter at the default gate. The rest are reported as unknown. The original had no
unknown state: any top class above 0.70 confidence counted as a vote.

## 4. Per-sign precision and recall (natural variation, held-out, n = 100 per sign)

Macro-F1: original **0.791**, new **0.986**.

| Sign | Precision before | Recall before | Precision after | Recall after |
|---|---:|---:|---:|---:|
| A | 0.84 | 0.75 | 1.00 | 1.00 |
| B | 0.67 | 0.69 | 0.93 | 1.00 |
| C | 0.78 | 0.91 | 0.91 | 0.95 |
| D | 0.79 | 0.70 | 1.00 | 1.00 |
| E | 0.99 | 0.87 | 0.99 | 1.00 |
| F | 0.64 | 0.67 | 1.00 | 0.98 |
| G | 0.92 | 0.88 | 1.00 | 1.00 |
| H | 0.99 | 0.93 | 1.00 | 1.00 |
| I | 0.66 | 0.51 | 0.89 | 0.97 |
| J | 0.60 | 0.91 | 0.98 | 0.88 |
| K | 0.77 | 0.87 | 1.00 | 1.00 |
| L | 0.95 | 0.75 | 1.00 | 1.00 |
| M | 0.39 | 0.83 | 1.00 | 0.85 |
| N | 1.00 | 0.98 | 1.00 | 1.00 |
| O | 0.99 | 0.86 | 0.96 | 1.00 |
| P | 0.97 | 0.95 | 1.00 | 1.00 |
| Q | 0.95 | 0.98 | 1.00 | 1.00 |
| R | 0.68 | 0.74 | 1.00 | 0.99 |
| S | 0.66 | 0.84 | 0.99 | 1.00 |
| T | 0.79 | 0.68 | 1.00 | 1.00 |
| U | 0.70 | 0.76 | 1.00 | 1.00 |
| V | 0.84 | 0.54 | 1.00 | 1.00 |
| W | 0.82 | 0.71 | 1.00 | 0.99 |
| X | 0.75 | 0.84 | 1.00 | 1.00 |
| Y | 1.00 | 0.69 | 1.00 | 1.00 |
| Z | 0.72 | 0.82 | 1.00 | 1.00 |
| DEL | 0.86 | 0.61 | 0.97 | 1.00 |
| ENTER | 1.00 | 0.75 | 1.00 | 1.00 |
| SPACE | 0.96 | 0.76 | 1.00 | 1.00 |

Most frequent remaining confusions (final model, realistic mix):
* J→I ×16, I→J ×7;
* M→DEL ×9, M→S ×5, M→C ×3;
* C→B ×3.

Confusion matrices:
* `reports/benchmark_confusion_legacy_natural.png` and `reports/benchmark_confusion_new_natural.png` (before / after);
* `reports/static_confusion_clean.png` and `reports/static_confusion_realistic.png` (final model).

## 5. Speed (CPU only, this laptop)

| Step | Original | New |
|---|---:|---:|
| Letter classification per frame | ~60 ms (forest with `n_jobs=-1`, thread start-up every frame) | ~0.6 ms (vectorised forest) |
| Whole recognition engine per frame | n/a | 1.08 ms mean, 1.34 ms p95 |
| Motion model per clip (TCN, synthetic test) | n/a | ~1.5 ms |

MediaPipe hand and pose tracking dominates the frame time. The recogniser itself is no longer a bottleneck.

## 6. What was found while measuring, and fixed

The first end-to-end run of the new pipeline gave **25–31% CER** (84% at 1.0 s per letter), although the
classifier was 99% confident. Tracing it frame by frame showed three causes:

* **Movement detection:** it used frame-to-frame speed, so ordinary landmark jitter on a still hand scored 0.37 on a
  0.40 "moving" threshold. Letters kept pausing, and movement segments never seemed to end.
* **Restarts:** any single jittery frame restarted the 0.6 s hold.
* **Finger wobble:** MediaPipe moves the fingertips of curled or hidden fingers (C, M, X, O) up to 0.1 palm widths
  per frame on a still hand. This counted as hand movement, and could even count as a "bounce" that repeats a letter.

Fixes:
* speed over a 0.15 s baseline (jitter energy 0.37 → 0.07);
* a 0.15 s grace period that pauses the hold instead of restarting it;
* letters pause only for whole-hand (palm-centre) movement;
* motion clips now include the 0.3 s before a movement is detected.

Regression tests cover each fix. The benchmark's replay of held frames was corrected at the same time: it used to
jump from the last frame of a block back to the first. The table in section 2 is the re-run after these changes,
with both pipelines on the same corrected simulation. The original pipeline scored about the same on the old
simulation (60–100% CER).

## 7. Motion signs

No motion data existed, and none was invented. **No motion model is shipped, and no motion accuracy is claimed.**
The full pipeline is in place and tested on synthetic trajectories:
* recording with automatic start and end in Data Studio;
* clip features (body frame, both hands, face reference);
* TCN training with per-sign precision, recall and confusion matrix (`reports/motion_report.txt`);
* live recognition alongside letters.

After you record the signs (at least 3 clips per sign, 15 or more recommended, plus 30 or more `_none_` clips) and run
`python train.py motion`, the report gives the first real motion numbers. With 2+ sessions it is leave-session-out.
