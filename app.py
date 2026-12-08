"""Sign Language Translator (ASL) - main application.

    python app.py                     start the translator
    python app.py --camera 1          use another camera
    python app.py --video clip.mp4    run on a video file instead of a camera (for testing)
    python app.py --studio            open Data Studio (record / review / train) at start
    python app.py --check             check installation, camera and models, then exit
    python app.py --hand-test [SEC]   compare original vs improved hand tracking on your camera

The original app is kept as legacy/app_original.py.
"""
from __future__ import annotations

import argparse
import logging
import sys

REQUIRED = [("cv2", "opencv-python"), ("mediapipe", "mediapipe"), ("numpy", "numpy"),
            ("sklearn", "scikit-learn"), ("joblib", "joblib"), ("PIL", "pillow")]


def check_imports() -> list[str]:
    missing = []
    for mod, pkg in REQUIRED:
        try:
            __import__(mod)
        except Exception as exc:
            missing.append(f"{pkg} ({exc.__class__.__name__}: {exc})")
    try:
        import tkinter  # noqa: F401
    except Exception:
        missing.append("tkinter (reinstall Python with the 'tcl/tk' option)")
    return missing


def run_check(camera: int) -> int:
    from signlang import config
    from signlang.capture import CameraError, open_source
    from signlang.models.motion_model import MotionModel
    from signlang.models.static_model import load_best_static_model
    ok = True
    model, msg = load_best_static_model()
    print(f"[{'OK' if model else '!!'}] letters: {msg}")
    ok &= model is not None
    try:
        m = MotionModel.load()
        print(f"[OK] motion signs: {m.classes}")
    except Exception as exc:
        print(f"[--] motion signs: {exc}")
    try:
        cap = open_source(camera)
        frame = cap.read()[1]
        cap.release()
        print(f"[OK] camera {camera}: {frame.shape[1]}x{frame.shape[0]}")
    except CameraError as exc:
        print(f"[!!] {exc}")
        ok = False
    from signlang.detection import LandmarkDetector
    LandmarkDetector().close()
    print("[OK] MediaPipe hands + pose")
    print(f"data folder: {config.DATA_DIR}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--studio", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--hand-test", type=float, nargs="?", const=30.0, default=None, metavar="SECONDS",
                    help="compare original vs improved hand tracking (default 30 s)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    missing = check_imports()
    if missing:
        print("Missing or broken packages:\n  " + "\n  ".join(missing) +
              "\nInstall them with:  pip install -r requirements.txt", file=sys.stderr)
        return 1

    from signlang.config import Settings
    settings = Settings.load()
    if args.camera is not None:
        settings.camera_index = args.camera
    if args.check:
        return run_check(settings.camera_index)
    if args.hand_test is not None:
        from signlang.diagnostics import run_hand_test
        run_hand_test(settings, args.hand_test, source=args.video)
        return 0

    import tkinter as tk
    from signlang.ui.main_window import MainWindow
    root = tk.Tk()
    MainWindow(root, settings, source=args.video, open_studio=args.studio)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
