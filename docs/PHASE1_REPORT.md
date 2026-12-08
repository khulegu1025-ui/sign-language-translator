# Phase 1 report: the original project (as received on 2026-12-08)

The original files are preserved unchanged in `backup_original_2026-12-08/`. SHA-256 hashes of
`dataset.pkl` and `sign_model.pkl` were checked against the originals.

## Folder structure and files

| Path | Role |
|---|---|
| `utils.py` | Constants (`DATA_DIR='./data'`, `MODEL_DIR='./model'`, 29 class names) and `extract_features()`: 21 hand landmarks minus the wrist, divided by the wrist→middle-MCP distance (63 values), plus 5 tip-to-MCP distances and 5 joint-angle cosines = **73 features**. |
| `collect_data.py` | Webcam collector (OpenCV + MediaPipe Hands, mirrored frame, 640×480 requested). For each class, it saves the features of **100 consecutive frames** once you press S. Data goes to `data/dataset.pkl` (`{'data': [...], 'labels': [...]}`). |
| `train_model.py` | Loads the pickle, does a random 80/20 stratified split, and trains (a) StandardScaler → soft-voting RandomForest(300) + SVC(RBF, C=10) and (b) a lone SVC. It keeps the better one, runs 5-fold CV and writes `model/sign_model.pkl`, `training_report.txt` and `confusion_matrix.png`. |
| `app.py` | Live translator: OpenCV window, MediaPipe Hands (1 hand), per-frame `predict_proba`, a 10-frame majority vote, a 0.70 confidence gate, 1.5 s hold to confirm and 1 s cooldown. SPACE/DEL/ENTER gestures edit the sentence. ENTER speaks it (pyttsx3) or opens a website when the sentence is a keyword such as "youtube". |
| `data/dataset.pkl` | 2,900 samples × 73 features. |
| `model/*` | Trained ensemble, report (99.14% test accuracy), confusion matrix. |

**Pipeline:** camera (`cv2.VideoCapture(0)`) → `cv2.flip` (mirror) → MediaPipe Hands → `extract_features` → scaler + RF/SVM ensemble → 10-frame vote → hold timer → sentence and TTS.

**Environment (`.venv`, Python 3.11.9):** mediapipe 0.10.9 (legacy `solutions` API), opencv-python 4.13.0.92 **and** opencv-contrib-python 4.13.0.92 (both installed, so two packages provide `cv2`), numpy 2.4.6, scikit-learn 1.9.0, joblib 1.5.3, matplotlib 3.10.9, pyttsx3 2.99. `requirements.txt` only gives minimum versions (`>=`).

## Sign language

The window titles and report say **ASL** (American Sign Language), and the classes are the 26 ASL fingerspelling letters. J and Z are motion letters in ASL, but here they were recorded as still frames. There are also 3 **custom, non-ASL** command gestures: SPACE, DEL and ENTER.

## Dataset (measured)

* 29 classes × exactly 100 samples (balanced), no NaN or duplicate rows.
* Each class is **one contiguous run of 100 consecutive video frames**: one recording burst, one session, one signer.
* **One hand only.** In all 2,900 samples, the index knuckle is left of the pinky knuckle in the mirrored image (2-D palm cross-product > 0). That means the same hand and palm orientation in every sample, consistent with a right hand with the palm toward the camera.
* **Almost no pose variation.** The standard deviation of hand rotation within a class is 0.3°–10° (E: 0.3°, U: 0.5°, V: 0.4°).
* Consecutive frames are near-duplicates. For A, the average step between frames is 0.048, while the average distance to the class centre is 0.092.
* Only features were stored: no raw landmarks, image size, handedness, session or timestamps.
* The custom gestures sit close to real letters. The nearest letters by class-centroid distance are SPACE → V/U, DEL → F/W and ENTER → Y/L.
* Camera 0 on this laptop returns 640×480 for both the collector's and the app's requested sizes. Camera 1 returns only 1280×720 (16:9).

## Baseline measurements (original model configuration)

| Protocol | Accuracy |
|---|---|
| Original random 80/20 split (near-duplicate frames on both sides) | 99.14% |
| Blocked 5-fold CV (a contiguous 20-frame block held out per class, 5-frame purge) | 98.59% |
| Same held-out blocks, hand rotated +15° / −15° | 88.5% / 84.9% |
| Hand rotated +25° | 65.0% |
| Hand tilted 25° out of plane | 93.4% |
| Same data seen through a 16:9 camera | 95.8% |
| **Left hand** (mirror image) | **72.2%** |
| Landmark jitter (3% of palm size) | 98.2% |
| Classifier latency per frame | **60 ms** (RF `n_jobs=-1` starts threads on every call) |

The stress rows are simulations: geometric transforms applied to held-out real samples. No cross-session or cross-person test is possible with this data, because only one session exists.

## Bugs and weak points, ranked by impact

1. **Training data has no variation** (one burst per letter, one angle, one distance, one hand). This is the main cause of missed letters live: tilting the hand 15° costs 11–15 points of accuracy, and 25° costs 34.
2. **Handedness is not handled.** Signing with the other hand (or a camera that isn't mirrored) gives mirrored features: 72% accuracy.
3. **No orientation robustness.** Features are raw camera-frame coordinates, and there is no augmentation.
4. **Misleading evaluation.** Random splits of consecutive frames put near-copies in both train and test. The 99% figure says nothing about new sessions, angles or people.
5. **Fragile decision logic:**
   * The 0.70 gate is applied to uncalibrated soft-vote probabilities.
   * The vote takes the majority of the *accepted* frames, so 1 confident frame out of 10 still produces a letter.
   * The vote buffer is not cleared when the hand leaves.
   * Any flicker in the vote restarts the 1.5 s hold.
   * Holding a letter longer than 2.5 s types it twice.
   * There is no "unknown" state, so transition poses between letters can be typed as letters.
6. **Speed.** The 60 ms classifier plus MediaPipe gives about 10 fps: laggy, with few frames to smooth over.
7. **J and Z treated as still frames.** J ≈ I and Z ≈ D (D–Z centroid distance 0.75). The original confusion matrix already shows J → I.
8. **Aspect ratio ignored.** Normalised x and y are in different units. With camera 1 (16:9), hand shapes are squashed 25% horizontally (95.8% in simulation).
9. **Paths relative to the working directory** (`./model`). Starting the app from another folder makes it fail with "model not found".
10. **No error handling for the camera.** A failed `cap.read()` loops forever without a message, and there is no camera selection.
11. **Unicode labels in `cv2.putText`** (␣ ⌫ ↵ 🔊) render as `?`.
12. **TTS reuses one pyttsx3 engine in a thread.** On some Windows setups this stalls after the first sentence (not verified here: no audio test).
13. **Storage format:** pickled features only, with no raw landmarks or metadata, so features can't be recomputed and data can't be split by session. Pickle files also execute code on load.
14. **Unpinned dependencies,** and a cv2 package conflict (opencv-python plus opencv-contrib-python).

## Plan

1. Create a package `signlang/` (config, capture, detection, features, models, recognition, data, training, ui) and keep `app.py` as the entry point.
2. New static features:
   * aspect-correct pixel geometry;
   * left hands mirrored to the right-hand frame;
   * shape features that ignore rotation (joint angles, canonical-frame coordinates) plus explicit orientation features;
   * training with rotation, tilt, jitter and aspect augmentation.
3. Fast calibrated classifier, "unknown" rejection (confidence, margin and an out-of-distribution distance), and a probability-smoothing decoder with a hold, hysteresis and a release rule.
4. Motion signs:
   * MediaPipe Hands (2 hands) plus Pose (lite) for face and chest reference points;
   * a 1-D temporal convolutional network (TCN) in PyTorch;
   * automatic start/end detection based on motion energy;
   * static and motion recognisers running together.
5. Data Studio to record, review (skeleton replay) and delete samples and to retrain. The legacy dataset is imported, not deleted.
6. Tkinter app: live view, sign and confidence, sentence builder, history, TTS, settings, hints.
7. Tests, pinned requirements, README, and before/after metrics on blocked and grouped splits.
