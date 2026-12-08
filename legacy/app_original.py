import os
import sys
import time
import queue
import threading
import webbrowser

import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyttsx3

sys.path.insert(0, os.path.dirname(__file__))
from utils import extract_features, MODEL_DIR

MODEL_FILE      = os.path.join(MODEL_DIR, 'sign_model.pkl')
CAMERA_INDEX    = 0         
CAM_WIDTH       = 720
CAM_HEIGHT      = 540
CONFIRM_TIME    = 1.5       
COOLDOWN_TIME   = 1.0       
MIN_CONFIDENCE  = 0.70      
SENTENCE_FILE   = './output_sentences.txt'

# Colors
C_BG       = ( 15,  15,  20)
C_GREEN    = ( 55, 210,  75)
C_RED      = ( 50,  50, 210)
C_CYAN     = (230, 210,   0)   
C_ORANGE   = ( 30, 145, 255)
C_WHITE    = (230, 230, 230)
C_GRAY     = (110, 110, 115)
C_DARK     = ( 18,  18,  22)
C_BAR_BG   = ( 45,  45,  50)
C_PRED     = (  0, 195, 255)   

# Permanent queue for background speech tasks
speech_queue = queue.Queue()

def tts_worker():
    """Runs in a single background thread to process text-to-speech safely."""
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150) 
        while True:
            text = speech_queue.get()
            if text is None: 
                break 
            if text.strip():
                engine.say(text)
                engine.runAndWait()
            speech_queue.task_done()
    except Exception as e:
        print(f"\n[ERROR] Text-to-Speech background worker failed: {e}")

def load_model(path: str):
    if not os.path.exists(path):
        sys.exit(
            f"[ERROR] Model not found: {path}\n"
            "        Run  train_model.py  first."
        )
    clf = joblib.load(path)
    print(f"[INFO] Model loaded  →  {path}")
    return clf

def dark_bar(img, y0: int, height: int, alpha: float = 0.70):
    h, w = img.shape[:2]
    roi  = img[y0: y0 + height, :]
    overlay = roi.copy()
    overlay[:] = C_DARK
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)

def progress_bar(img, x: int, y: int, w: int, h: int, value: float, col_fill, col_bg=C_BAR_BG):
    cv2.rectangle(img, (x, y), (x + w, y + h), col_bg, -1)
    filled = int(w * max(0.0, min(1.0, value)))
    if filled:
        cv2.rectangle(img, (x, y), (x + filled, y + h), col_fill, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), C_GRAY, 1)

def put_text(img, text: str, pos, scale: float, col, thickness: int = 1, font=cv2.FONT_HERSHEY_SIMPLEX):
    cv2.putText(img, text, pos, font, scale, col, thickness, cv2.LINE_AA)

def main():
    from collections import deque, Counter
    pred_buffer = deque(maxlen=10)
    model = load_model(MODEL_FILE)

    # Start the persistent background speech thread
    worker_thread = threading.Thread(target=tts_worker, daemon=True)
    worker_thread.start()

    mp_hands          = mp.solutions.hands
    mp_drawing        = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands_detector    = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.72,
        min_tracking_confidence=0.55,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    sentence         = ""
    last_pred        = None          
    pred_start_time  = None          
    cooldown_end     = 0.0           
    flash_until      = 0.0           
    fps_times        = []            
    just_spoken      = False  

    while True:
        ok, frame = cap.read()
        if not ok: continue

        frame = cv2.flip(frame, 1)           
        fh, fw = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = hands_detector.process(rgb)
        rgb.flags.writeable = True

        prediction  = None
        confidence  = 0.0
        hand_found  = False
        now         = time.time()

        if results.multi_hand_landmarks:
            hand_found = True
            for hl in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hl, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )
                feats   = np.array(extract_features(hl), dtype=np.float32).reshape(1, -1)
                probas  = model.predict_proba(feats)[0]
                idx     = int(np.argmax(probas))
                confidence = float(probas[idx])
                if confidence >= MIN_CONFIDENCE:
                    pred_buffer.append(str(model.classes_[idx]))
                else:
                    pred_buffer.append(None)

                votes = [p for p in pred_buffer if p is not None]
                prediction = Counter(votes).most_common(1)[0][0] if votes else None

        confirm_progress  = 0.0

        if prediction is not None and now > cooldown_end:
            if prediction == last_pred:
                elapsed          = now - (pred_start_time or now)
                confirm_progress = min(elapsed / CONFIRM_TIME, 1.0)

                if elapsed >= CONFIRM_TIME:
                    # ---- COMMAND & CAPITALIZATION LOGIC ----
                    if prediction == 'SPACE':
                        sentence += ' '
                        just_spoken = False  
                    elif prediction == 'DEL':
                        sentence = sentence[:-1]
                        just_spoken = False  
                    elif prediction == 'ENTER':
                        command_check = sentence.strip().lower()
                        
                        # SOCIAL MEDIA COMMAND DICTIONARY
                        # You can easily add more web platforms here!
                        web_commands = {
                            "play music": "https://music.youtube.com",
                            "facebook":   "https://www.facebook.com",
                            "instagram":  "https://www.instagram.com",
                            "youtube":    "https://www.youtube.com",
                            "twitter":    "https://www.x.com",
                            "x":          "https://www.x.com",
                            "tiktok":     "https://www.tiktok.com",
                            "linkedin":   "https://www.linkedin.com"
                        }
                        
                        if command_check in web_commands:
                            target_url = web_commands[command_check]
                            print(f"\n[🌐] Command Triggered! Launching {command_check.upper()}...")
                            threading.Thread(target=lambda: webbrowser.open(target_url)).start()
                            sentence = ""
                            just_spoken = False
                        else:
                            print(f"\n[🔊] Queuing speech: '{sentence}'")
                            speech_queue.put(sentence)
                            just_spoken = True  
                    else:
                        if just_spoken:
                            sentence = ""
                            just_spoken = False
                        
                        if len(sentence) == 0 or sentence[-1] == ' ':
                            sentence += prediction.upper()
                        else:
                            sentence += prediction.lower()
                    
                    flash_until        = now + 0.25
                    cooldown_end       = now + COOLDOWN_TIME
                    last_pred          = None
                    pred_start_time    = None
                    print(f"  Action '{prediction}'  →  Sentence: '{sentence}'")
            else:
                last_pred       = prediction
                pred_start_time = now
        elif prediction != last_pred:
            last_pred       = None
            pred_start_time = None

        if now < flash_until:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (fw, fh), C_GREEN, -1)
            cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

        # UI Rendering
        TOP_H, BOTTOM_H = 140, 75
        dark_bar(frame, 0, TOP_H, alpha=0.72)
        cv2.line(frame, (0, TOP_H), (fw, TOP_H), (55, 55, 62), 1)

       # --- Prediction display (auto-scale to avoid overflow) ---
        disp_pred = prediction if prediction else '--'

        # Special labels shown smaller with an icon prefix
        SPECIAL = {'SPACE': '␣ SPACE', 'DEL': '⌫ DEL', 'ENTER': '↵ ENTER'}

        if disp_pred in SPECIAL:
            # Draw a small pill badge instead of giant text
            badge_text  = SPECIAL[disp_pred]
            badge_scale = 1.1
            badge_thick = 2
            (bw, bh), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, badge_scale, badge_thick)
            bx, by = 22, 75
            pad = 10
            # Colored background pill per action
            badge_col = {
                'SPACE':  C_CYAN,
                'DEL':    C_RED,
                'ENTER':  C_GREEN,
            }[disp_pred]
            cv2.rectangle(frame,
                          (bx - pad, by - bh - pad),
                          (bx + bw + pad, by + pad),
                          badge_col, -1)
            cv2.rectangle(frame,
                          (bx - pad, by - bh - pad),
                          (bx + bw + pad, by + pad),
                          C_WHITE, 1)
            put_text(frame, badge_text, (bx, by), badge_scale, C_DARK, badge_thick, cv2.FONT_HERSHEY_DUPLEX)
            info_x = bx + bw + pad * 2 + 10   # push confidence info to the right of badge
        else:
            # Normal letter — big and bold as before
            letter_scale = 3.8 if len(disp_pred) == 1 else 3.0
            put_text(frame, disp_pred, (22, 108), letter_scale, C_PRED, 5, cv2.FONT_HERSHEY_DUPLEX)
            info_x = 160   # original position for confidence/hold bars

        # --- Confidence & Hold bars (repositioned to avoid overlap) ---
        conf_label = f"Confidence: {confidence * 100:.0f}%" if prediction else "No prediction"
        put_text(frame, conf_label, (info_x, 42), 0.58, C_WHITE)
        conf_col = C_GREEN if confidence >= 0.85 else (C_ORANGE if confidence >= MIN_CONFIDENCE else C_RED)
        progress_bar(frame, info_x, 50, min(fw - info_x - 20, 260), 10, confidence, conf_col)

        put_text(frame, "Hold:", (info_x, 84), 0.55, C_GRAY)
        hold_col = C_GREEN if confirm_progress >= 0.90 else C_ORANGE
        progress_bar(frame, info_x + 55, 73, 155, 10, confirm_progress, hold_col)

        if now < cooldown_end:
            put_text(frame, f"Cool: {cooldown_end - now:.1f}s", (info_x, 112), 0.52, C_ORANGE)

        dot_col = C_GREEN if hand_found else C_RED
        cv2.circle(frame, (fw - 22, 22), 9, dot_col, -1)
        put_text(frame, "hand" if hand_found else "no hand", (fw - 88, 27), 0.42, C_WHITE)

        fps_times.append(now)
        fps_times = [t for t in fps_times if now - t < 1.0]
        put_text(frame, f"{len(fps_times)} fps", (fw - 70, 55), 0.42, C_GRAY)

        dark_bar(frame, fh - BOTTOM_H, BOTTOM_H, alpha=0.75)
        cv2.line(frame, (0, fh - BOTTOM_H), (fw, fh - BOTTOM_H), (55, 55, 62), 1)

        put_text(frame, "Sentence:", (14, fh - BOTTOM_H + 22), 0.52, C_GRAY)
        max_chars = (fw - 30) // 14          
        disp_sent = sentence[-max_chars:] if len(sentence) > max_chars else sentence
        
        sent_color = C_GREEN if just_spoken else (C_WHITE if sentence else C_GRAY)
        disp_text = disp_sent if sentence else "(start signing...)"
        if just_spoken and sentence:
            disp_text += " [🔊 Sent]"
            
        put_text(frame, disp_text, (14, fh - BOTTOM_H + 50),
                 0.88, sent_color, 2, cv2.FONT_HERSHEY_DUPLEX)

        hints = "Try: youtube  instagram  facebook  twitter  tiktok  linkedin"
        hint_scale = 0.52
        hint_thickness = 1
        (hint_w, hint_h), _ = cv2.getTextSize(hints, cv2.FONT_HERSHEY_SIMPLEX, hint_scale, hint_thickness)
        hint_x = (fw - hint_w) // 2
        hint_y = TOP_H + 28   # just below the top dark bar


        pad = 8
        cv2.rectangle(frame,
                    (hint_x - pad, hint_y - hint_h - pad),
                    (hint_x + hint_w + pad, hint_y + pad),
                    C_DARK, -1)
        cv2.rectangle(frame,
                      (hint_x - pad, hint_y - hint_h - pad),
                    (hint_x + hint_w + pad, hint_y + pad),
                    C_GRAY, 1)   # thin border

        put_text(frame, hints, (hint_x, hint_y), hint_scale, C_CYAN, hint_thickness)

        cv2.imshow('ASL Sign Language Translator', frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')): break

    print(f"\n[INFO] Final sentence: '{sentence}'")
    speech_queue.put(None)
    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()

if __name__ == '__main__':
    main()