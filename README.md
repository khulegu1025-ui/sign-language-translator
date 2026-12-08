# Sign Language Translator (ASL)

A real-time **American Sign Language** translator that runs on an ordinary laptop with no GPU:

* **Fingerspelled letters** (A–Z) from a single hand. Either hand works, and the hand can be tilted or at any distance.
* **Motion signs** (HELLO, THANK-YOU, YES, NO, PLEASE, SORRY, HELP, and the moving letters J and Z),
  recognised from landmark sequences of both hands plus face and shoulder reference points.
  The included motion model is a **first demo**: HELLO, THANK-YOU and YES, 20 clips from one person.
  Record more signs in Data Studio and retrain with one click. See [Limitations](#8-limitations).
* **Two-hand tracking:** left/right labels are kept stable using the body skeleton, two hands never get the same
  label, and a hand the detector missed is searched again in an enlarged crop around the wrist.
* Letters and motion signs are recognised **together**. Movement is detected automatically, so there is no mode switch.
* "Unknown / no sign" instead of guessing; smoothing over time; hold-to-type; no accidental double letters.
* Sentence builder with space, delete, clear, copy, history and text-to-speech. The original SPACE / DEL / ENTER gestures
  and the "youtube / facebook / …" web shortcuts still work.
* **Data Studio** to record, replay, delete and retrain, with honest evaluation reports.

![Main window](docs/screenshot_main.png)

*Screenshot taken while playing a synthetic test video (no camera was available here).*

---

## 1. Setup (Windows 11, Python 3.11)

```powershell
git clone https://github.com/khulegu1025-ui/sign-language-translator.git
cd sign-language-translator
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py --check
python app.py
```

* `requirements.txt` pins every version tested here. PyTorch is the CPU build (about 200 MB).
* Your settings (`settings.json`) and sentence history (`history.txt`) are created on first use and are not
  part of the repository.
* **The repository has the code and the trained models, but no recorded data:** the `data/` folder is not
  included. The translator works straight away with the included models.
  * To retrain, record your own letters and signs in Data Studio.
  * `python train.py benchmark` and retraining on the original letters need the original `dataset.pkl`
    copied into `data/`.
* The first start downloads MediaPipe's small body-pose model (about 3 MB). Without internet, the app
  falls back to the bundled model.
* `python app.py --check` checks the packages, models, camera and MediaPipe, then exits.

Options: `--camera 1`, `--video file.mp4` (run on a video instead of the webcam), `--studio`
(open Data Studio at start), `--debug`.

## 2. Using the translator

| Area | What it shows |
|---|---|
| Live camera | Hand skeleton (green = right hand, orange = left), body outline. A ring next to the hand fills while you hold a letter; a red dot means "moving". |
| Current sign | The letter or word, confidence, hold progress, state ("Hold steady…", "Not a known sign – no guess", "Moving…"), top-3 candidates and the last motion result. |
| Sentence | The text being built, plus buttons: Space, Delete, Del word, Clear, Copy, Speak. |
| History | Every spoken or committed sentence (saved in `history.txt`): copy, speak again, clear. |
| Hint bar | "Move your hand closer", "Improve lighting", "Keep your whole hand inside the frame", and so on. |

**Signing:**

* **Letters:** hold the letter still with the palm toward the camera until the ring fills (default 0.6 s).
* **Double letters** (the LL in HELLO): make a small, clear bounce (or slide sideways) with the whole hand, or lower it
  briefly, between them. Holding a letter never types it twice.
  Holding a letter never types it twice.
* **Words, J, Z:** just sign them. Once the hand stops moving, the motion model classifies the movement.
  A letter typed in the half second before the movement started is removed, because it was the starting hand shape of the sign.

**Keyboard:** Space · Backspace · Ctrl+Backspace (delete word) · Enter (speak and save to history) · Esc (clear) · Ctrl+C (copy) · F1 (help).

**Settings:**

* camera (Find cameras), resolution, mirror;
* dominant hand;
* **sensitivity** (strict ↔ eager) and **hold time**;
* motion signs on/off, body tracking on/off, fast hand tracking (for slow laptops);
* SPACE/DEL/ENTER gestures, web shortcuts, speech rate.

## 3. Recording data and training

Open **Data Studio** (button in the main window, or `python record.py`).

![Data Studio](docs/screenshot_studio.png)

*Screenshot taken with a synthetic test video.*

1. Enter a **signer name**. Each time you open Data Studio, a new **session** starts. Record on different
   days, with different lighting, and ideally with different people. Sessions are what make honest
   evaluation possible.
2. **Letters (static) tab:**
   * Pick a label and press *Record take*. After a 3 s countdown it captures 60 frames at 10 frames/s.
   * While it records, slowly tilt, turn and move the hand closer and further away.
   * Two or three takes per letter per session, with both hands if you can.
3. **Motion signs tab:**
   * Pick a sign. Its ASL form is described on screen; check it against a trusted ASL dictionary or a fluent signer.
   * Press *Record*. Start still, sign **once**, then stop. The clip is cut automatically with the same movement
     detector the translator uses. *Clips in a row* records several clips back to back.
   * Aim for **15 or more clips per sign** across at least 2 sessions.
   * Also record **30 or more `_none_` clips**: movements that are *not* signs (scratching, adjusting glasses,
     moving between letters, holding a letter while the fingers adjust, hands entering the view). Without them,
     ordinary movements turn into words.
4. **Review / delete tab:** double-click a recording to replay its skeleton. Select bad ones and delete them.
   The original `data/dataset.pkl` is never modified.
5. **Train tab:** *Train letters* or *Train motion signs*. Training runs in the background, and when it finishes
   the translator switches to the new model.

Command line (same thing):

```powershell
python train.py static
python train.py motion
python train.py all
python train.py benchmark
```

`python train.py benchmark` compares the original pipeline with the new one on held-out data.

* J and Z are dropped from the letter model automatically once the motion model has 3 or more clips of each.
* Reports go to `reports/`: per-sign precision and recall, confusion matrices (PNG) and JSON.
* **Evaluation is never done on frames from the same moment as training.** With 2 or more sessions it is
  *leave-session-out*. With only one session (as now) it uses contiguous time blocks with a 5-frame gap, and the
  report says which protocol was used.

## 4. Testing with the camera (live check)

I could not test with a real signer, so please run this check:

1. `python app.py --check` should report `[OK]` for letters, camera and MediaPipe.
2. `python app.py`, then sit 50–80 cm from the camera with your face lit.
3. Sign **A B C D E** slowly with your **right** hand, then again with your **left** hand.
   Each should be typed once. A "?" while you move between letters is expected.
4. Tilt your hand about 20° while holding **L** and **V**. They should still be recognised.
5. Hold **A** for 5 seconds. It should be typed once (the original typed it again after 2.5 s).
6. Sign **H E L L O**, with a small clear bounce of the whole hand between the two L's.
7. Press Enter. The sentence should be spoken and appear in History.
8. Wave your hand randomly. Nothing should be typed.
9. **Two hands:** run `python app.py --hand-test` (30 s; Q stops early). Sign with both hands: bring them close,
   turn them sideways, make fists. It runs the original and the improved hand tracking on the same frames and
   prints, for each: frames with 0/1/2 hands, frames where both hands got the same left/right label, label
   flips per minute, and time per frame. In the window, green = right hand, orange = left, purple = a hand
   found by the second look.
10. To measure your own accuracy properly:
   * record one take per letter in Data Studio (this becomes a new session);
   * run `python train.py static`. With 2 sessions, the report in `reports/static_report.txt` is leave-session-out,
     which is a real measure of generalisation to a new recording session.

## 5. Results (measured; details in [docs/RESULTS.md](docs/RESULTS.md))

All numbers are on **held-out** frames of the original dataset (contiguous time blocks with a gap, never the
same moment as training), with simulated angle, handedness and jitter variation. It is one person and one session,
so these are not live accuracy for other signers. See [docs/RESULTS.md](docs/RESULTS.md) for the method,
per-sign precision and recall for all 29 signs, and confusion matrices.

**Typing whole words** (simulated fingerspelling with held-out frames; CER = character error rate, lower is better):

| Scenario | Original CER | New CER | New words exactly right |
|---|---:|---:|---:|
| Steady, right hand, 2 s per letter | 64.3% | **3.6%** | 82.5% |
| Hand rotated ±20° / tilted ±15° | 83.4% | **5.0%** | 77.5% |
| Same, **left hand** | 100.0% | **4.6%** | 77.5% |
| Same, **faster** (1 s per letter) | 99.5% | **7.1%** | 70.0% |
| Same, 2.5× landmark jitter | 83.6% | **7.7%** | 65.0% |

**Single frames** (blocked 5-fold CV):

| Condition | Original | New |
|---|---:|---:|
| Clean held-out frames | 98.6% | 98.9% |
| Rotated / tilted (natural variation) | 78.6% | **98.7%** |
| Left hand | 47.3% | **98.6%** |
| Rotated +25° | 65.0% | **97.6%** |
| Macro-F1, natural variation | 0.79 | **0.99** |

* **Speed:** letter recognition takes 1.1 ms per frame, down from about 60 ms.
* **Unknown instead of guessing:** 7.9% of in-between hand shapes are accepted as a letter.
* **Hardest letters (recall under natural variation):** M (0.85), J (0.88) and C (0.95). Most of the remaining word
  errors are a dropped J, which becomes a motion sign once you record it.
* **Motion signs:** not measured, because there is no data yet.

## 6. Project structure

```
app.py                 translator entry point          record.py   opens Data Studio
train.py               train / evaluate / benchmark    tests/      pytest suite (67 tests)
signlang/
  config.py            paths, settings (settings.json), thresholds
  capture.py           camera discovery, threaded low-latency reader, reconnect, video files
  detection.py         MediaPipe hands (2) + pose -> numpy, pose-guided second look, drawing
  hand_tracking.py     stable left/right labels, duplicate removal, crop geometry
  diagnostics.py       --hand-test: original vs improved hand tracking on your camera
  features.py          static hand features (aspect/handedness/scale/rotation handling), augmentation
  sequence.py          motion-clip features (body frame, both hands, face refs), augmentation
  data_store.py        .npz samples with metadata, legacy import, validation of corrupt files
  models/              static_model.py (ExtraTrees + fast_forest.py), motion_model.py (TCN, PyTorch)
  recognition/         smoothing.py (decoder), segmenter.py (motion start/end), engine.py, quality.py
  training/            train_static.py, train_motion.py, evaluate.py (splits/metrics), benchmark.py
  pipeline.py          worker thread: camera -> detection -> engine -> UI
  sentence.py, tts.py  sentence builder + history, text-to-speech
  ui/                  main_window.py, settings_dialog.py, studio.py (Data Studio), theme.py
data/                  recordings, not in the repository (dataset.pkl = original, samples/ = Data Studio)
model/                 original model (unchanged)     models/         new models
legacy/                original scripts (run from the project folder: python legacy/app_original.py)
backup_original_2026-12-08/   untouched copy of the project as received
docs/                  PHASE1_REPORT.md (analysis of the original), RESULTS.md
```

## 7. Important design decisions

* **Features fix the causes, augmentation covers the rest.** Landmarks are converted to square pixel units
  (4:3 and 16:9 cameras give the same shape), left hands are mirrored onto the right-hand frame, distances are
  divided by palm size, and the hand shape is rotated upright. Orientation is kept as separate
  features, because U/H, K/P and G/Q differ mainly by orientation. Training adds random tilt (±15° in-plane,
  ±25° out of plane), camera-aspect and landmark noise.
* **ExtraTrees for letters.** It is as accurate as SVM, logistic regression or MLP under stress, but it
  accepted only 6.9% of in-between "transition" poses at the default gate in the comparison run (7.9% for the
  final model), against 31–79% for the others.
  That property matters most for "don't guess". A vectorised forest evaluator makes it 0.6 ms per frame
  instead of 10 ms.
* **Decoder instead of a majority vote:** a time-based probability average, confidence + margin gate
  ("unknown"), hold timer, release rule (no repeats while holding), and letters paused while the hand moves.
  Interruptions shorter than 0.15 s (a jittery frame, a one-frame confidence dip) pause the hold timer
  instead of restarting it.
* **Movement is measured robustly.** Speeds are taken over a 0.15 s baseline, not frame to frame: with
  frame-to-frame speeds, ordinary MediaPipe jitter on a still hand scored 0.37 (the "start moving" threshold is
  0.40), so letters kept pausing. Letters pause only for *whole-hand* movement (palm centre). Fingertips wobble
  when MediaPipe is unsure of curled or hidden fingers (C, M, X, O), so they count only for cutting motion
  clips, where finger-only signs such as NO need them.
* **Motion model: small TCN** (temporal convolutional network: 3 dilated residual 1-D convolution blocks, about 0.3 M
  parameters) over 32 resampled frames. It trains in minutes on a CPU from tens of clips per sign, and inference is about 1.5 ms per clip.
  Hand positions are measured relative to the shoulders and face, because HELLO / THANK-YOU / PLEASE differ by *where* the hand is.
* **One movement detector for recording and live use,** so training clips are cut exactly like live clips.
* **Hand tracking on top of MediaPipe.** MediaPipe Hands labels left/right from each frame's appearance alone.
  On the 20 recorded motion clips the signing hand was labeled wrongly in 1.7% of frames, with 26 left/right
  switches. Hands are stored per side, so with two hands that both got the same label, one was dropped.
  * The new tracker combines MediaPipe's label, which body wrist the hand is next to (MediaPipe Pose names sides
    for a non-mirrored image, so they are swapped in the selfie view), and the hand's recent history.
    On the same clips: 0 wrong frames and 0 switches (0.2% wrong without the body skeleton).
  * When the body skeleton shows a raised wrist with no hand, a second full-quality Hands model looks at an
    enlarged crop around it. MediaPipe's palm detector sees the whole frame at 192 px, so small or far hands
    are easy to miss. In the crop they are several times larger.
  * A hand lost for less than 0.15 s no longer resets a letter you are holding.
* **No public dataset was used.** WLASL is under C-UDA (non-commercial research only) and is raw video.
  Google's Kaggle ISLR landmark data needs a Kaggle account, acceptance of the competition rules and a
  40 GB download, and I could not confirm its license. PopSign ASL v1.0 is CC BY 4.0 but is raw
  video. Any of these could be added later. The models here are trained only on your recordings.

## 8. Limitations

* **All letter data comes from one person, one session, one hand and one camera.** All accuracy numbers
  above are measured on held-out time blocks of that session plus *simulated* variation (rotation, tilt,
  noise, left hand, 16:9 camera).
  * They do **not** measure lighting changes, motion blur, MediaPipe tracking errors or other signers.
  * Expect lower live accuracy for other people until more sessions and people are recorded.
* **The motion model is only a demo.** It knows HELLO, THANK-YOU and YES from 20 clips of one person, and it
  has no `_none_` class yet. It therefore labels *every* movement as one of those three signs if it is confident
  enough. Record 30 or more `_none_` clips and 15 or more clips per sign over 2 sessions before relying on it.
  Its report (`reports/motion_report.txt`) is not meaningful yet, because only HELLO was recorded in both sessions.
* The two-hand improvements (stable labels, second look) were measured for labels only, on recorded clips.
  How many more hands the second look finds depends on your camera and lighting: measure it with
  `python app.py --hand-test`. Hands that overlap or touch are still hard for MediaPipe.
* Letters that differ by subtle thumb position (M/N/S/T/A/E) are the hardest. M has the lowest recall (0.85 under natural variation).
  More takes of these help most.
* Fingerspelling transitions can still produce a wrong letter if you pause in an in-between shape for longer
  than the hold time. Increase hold time or lower sensitivity if that happens.
* Fast fingerspelling is not supported: each letter must be held still for the hold time (default 0.6 s).
* Finger movement on a held letter can open a motion clip. Once a motion model exists, record `_none_` clips
  (holding letters, moving between letters, adjusting the hand) so those clips are rejected instead of
  becoming words.
* The SPACE, DEL and ENTER gestures are custom, not ASL. Their shapes are close to V/U, F/W and Y/L. Turn them off in
  Settings if they trigger by accident.
* The ASL forms of the word signs are given as short descriptions. Regional variants exist; record the
  form you use.

## 9. Troubleshooting

* **"Camera could not be opened":**
  * close Teams, Zoom or the browser tab using the camera;
  * check Windows Settings › Privacy & security › Camera;
  * try another camera in Settings.
* **Second hand missing, or hands swap colours:**
  * turn **off** *Fast hand tracking* in Settings (the lite model is worse with two hands);
  * keep *Body/face tracking* on (the stable labels and the second look use it);
  * step back so your shoulders and both hands are in view;
  * use light from the front and avoid a busy background;
  * compare with `python app.py --hand-test`.
* **Slow / low fps:** Settings → enable *Fast hand tracking*, disable *Body/face tracking* (letters still work),
  and keep 640×480. Both cost some two-hand quality.
* **Model errors after an update:** run `python train.py static` (the app falls back to the original model if
  the new one is missing).
* **No speech:** Windows uses the built-in SAPI voice. Check the volume and the default audio device.
* **Tests:** `pip install -r requirements-dev.txt`, then `python -m pytest`.

## 10. The original version

Everything as received is in `backup_original_2026-12-08/`, except its data folder, which is not in the
repository. The original scripts also run from `legacy/`:

```powershell
python legacy\app_original.py
```

They use the original `data/dataset.pkl` and `model/sign_model.pkl`.
The new app also uses the original model automatically if no new model has been trained.

## 11. What the data files contain (privacy)

* **No images or video are ever saved.** Recordings (`data/samples/**/*.npz`) and the original dataset
  (`data/dataset.pkl`) contain only numbers:
  * 21 hand landmark coordinates per hand;
  * 33 body landmark coordinates per frame, including a few face points (nose, eyes, ears, mouth corners) as
    positions only;
  * timestamps.
* Each recording's metadata holds the label, session id, date, camera size and the **signer name** typed in Data
  Studio (default: the Windows user name).
* `history.txt` (spoken sentences) and `settings.json` stay on your computer. They are listed in `.gitignore`.
* **No recordings are in the repository.** `data/` (your Data Studio recordings and the original
  `dataset.pkl`) is also listed in `.gitignore`. The included models contain only learned weights and totals
  such as clips per sign, with no names or landmark data.
