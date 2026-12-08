import os
import sys
import pickle
import time

import cv2
import mediapipe as mp

sys.path.insert(0, os.path.dirname(__file__))
from utils import extract_features, CLASSES, DATA_DIR

DATASET_SIZE  = 100    
CAMERA_INDEX  = 0      
CAM_WIDTH     = 640
CAM_HEIGHT    = 480

COL_GREEN  = (60,  220,  80)
COL_RED    = (60,   60, 220)
COL_CYAN   = (220, 210,   0)
COL_WHITE  = (235, 235, 235)
COL_GRAY   = (110, 110, 110)
COL_DARK   = ( 18,  18,  22)
COL_BAR_BG = ( 50,  50,  55)


def draw_progress_bar(img, x, y, w, h, progress, fill_col):
    cv2.rectangle(img, (x, y), (x + w, y + h), COL_BAR_BG, -1)
    filled = int(w * max(0.0, min(1.0, progress)))
    if filled:
        cv2.rectangle(img, (x, y), (x + filled, y + h), fill_col, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), COL_GRAY, 1)


def overlay_dark_bar(img, y_start, height, alpha=0.65):
    h, w = img.shape[:2]
    bar = img[y_start:y_start + height, :].copy()
    cv2.rectangle(bar, (0, 0), (w, height), COL_DARK, -1)
    cv2.addWeighted(bar, alpha, img[y_start:y_start + height], 1 - alpha, 0,
                    img[y_start:y_start + height])


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    data_file = os.path.join(DATA_DIR, 'dataset.pkl')

    import mediapipe as mp
    
    mp_hands          = mp.solutions.hands
    mp_drawing        = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.70,
        min_tracking_confidence=0.50,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera (index={CAMERA_INDEX}). "
                 "Change CAMERA_INDEX at the top of this file.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    all_data, all_labels = [], []
    if os.path.exists(data_file):
        with open(data_file, 'rb') as fh:
            saved = pickle.load(fh)
        all_data, all_labels = saved['data'], saved['labels']
        print(f"[INFO] Loaded existing dataset: {len(all_data)} samples")
    else:
        print("[INFO] No existing dataset found — starting fresh.")

    try:
        for class_label in CLASSES:
            existing = all_labels.count(class_label)
            needed   = max(0, DATASET_SIZE - existing)

            if needed == 0:
                print(f"  '{class_label}'  already complete ({existing} samples). Skipping.")
                continue

            print(f"\n  Preparing for  '{class_label}'  "
                  f"(need {needed} more, have {existing})...")

            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]

                dark = frame.copy()
                cv2.rectangle(dark, (0, 0), (fw, fh), COL_DARK, -1)
                cv2.addWeighted(dark, 0.50, frame, 0.50, 0, frame)

                cx, cy = fw // 2, fh // 2
                cv2.rectangle(frame, (cx-180, cy-90), (cx+180, cy+90),
                              (35, 35, 40), -1)
                cv2.rectangle(frame, (cx-180, cy-90), (cx+180, cy+90),
                              COL_GRAY, 1)

                cv2.putText(frame, class_label,
                            (cx - 22, cy + 28),
                            cv2.FONT_HERSHEY_DUPLEX, 2.8, COL_CYAN, 3)

                cv2.putText(frame, f"Need {needed} sample(s)",
                            (cx - 100, cy + 68),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL_WHITE, 1)

                cv2.rectangle(frame, (0, fh - 44), (fw, fh), (22, 22, 26), -1)
                cv2.putText(frame,
                            "S = Start    Q = Skip    ESC = Save & Exit",
                            (20, fh - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL_GRAY, 1)

                cv2.imshow('ASL Data Collector', frame)
                k = cv2.waitKey(1) & 0xFF

                if k == ord('s') or k == ord('S'):
                    break
                if k == ord('q') or k == ord('Q'):
                    needed = 0
                    break
                if k == 27:                    
                    raise KeyboardInterrupt

            if needed == 0:
                continue

            count = 0
            while count < needed:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                fh, fw = frame.shape[:2]

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = hands_detector.process(rgb)
                rgb.flags.writeable = True

                hand_found = False
                if results.multi_hand_landmarks:
                    for hl in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, hl,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style(),
                        )
                        feats = extract_features(hl)
                        all_data.append(feats)
                        all_labels.append(class_label)
                        count += 1
                        hand_found = True
                        if count >= needed:
                            break

                overlay_dark_bar(frame, 0, 66)
                cv2.putText(frame, f"Letter:  {class_label}",
                            (14, 40), cv2.FONT_HERSHEY_DUPLEX, 1.1, COL_CYAN, 2)

                total_so_far = existing + count
                pct_str = f"{total_so_far}/{DATASET_SIZE}"
                cv2.putText(frame, pct_str,
                            (fw - 110, 40),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, COL_WHITE, 2)

                draw_progress_bar(frame, 0, 66, fw, 9,
                                  count / needed, COL_GREEN)

                overlay_dark_bar(frame, fh - 38, 38)
                if hand_found:
                    cv2.putText(frame, "[OK]  Hand detected — collecting",
                                (14, fh - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.60, COL_GREEN, 1)
                else:
                    cv2.putText(frame, "[!!]  No hand — show your hand to the camera",
                                (14, fh - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.60, COL_RED, 1)

                cv2.imshow('ASL Data Collector', frame)
                if cv2.waitKey(1) & 0xFF == 27:    
                    raise KeyboardInterrupt

            print(f"  '{class_label}'  collected {count} new samples "
                  f"(total: {existing + count}).")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted — saving collected data...")

    finally:
        with open(data_file, 'wb') as fh:
            pickle.dump({'data': all_data, 'labels': all_labels}, fh)
        print(f"[INFO] Dataset saved  →  {data_file}")
        print(f"       Total samples    :  {len(all_data)}")

        from collections import Counter
        counts = Counter(all_labels)
        complete   = [c for c in CLASSES if counts.get(c, 0) >= DATASET_SIZE]
        incomplete = [c for c in CLASSES if counts.get(c, 0) <  DATASET_SIZE]
        print(f"       Complete classes  :  {len(complete)}/26")
        if incomplete:
            print(f"       Still needed      :  {', '.join(incomplete)}")
            print("       Run this script again to finish collecting.")
        else:
            print("       All classes complete! Run  train_model.py  next.")

        cap.release()
        cv2.destroyAllWindows()
        hands_detector.close()


if __name__ == '__main__':
    main()