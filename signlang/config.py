"""Paths, constants and user settings (persisted as JSON).

Every path is absolute and derived from this file's location, so the app works no matter which
folder it is started from (the original used ``./data`` relative to the working directory).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LEGACY_DATASET = DATA_DIR / "dataset.pkl"            # original dataset, never modified
SAMPLES_DIR = DATA_DIR / "samples"                    # new per-take storage
STATIC_SAMPLES_DIR = SAMPLES_DIR / "static"
MOTION_SAMPLES_DIR = SAMPLES_DIR / "motion"
MODELS_DIR = PROJECT_ROOT / "models"                  # new models (legacy ``model/`` is untouched)
STATIC_MODEL_DIR = MODELS_DIR / "static"
MOTION_MODEL_DIR = MODELS_DIR / "motion"
REPORTS_DIR = PROJECT_ROOT / "reports"
SETTINGS_PATH = PROJECT_ROOT / "settings.json"
HISTORY_PATH = PROJECT_ROOT / "history.txt"
LEGACY_MODEL = PROJECT_ROOT / "model" / "sign_model.pkl"

LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
COMMAND_GESTURES = ["SPACE", "DEL", "ENTER"]          # custom (non-ASL) gestures of the original app
MOTION_LETTERS = ["J", "Z"]                           # ASL letters that are performed with movement
NONE_LABEL = "_none_"                                 # "no sign" class for the motion model

# Word signs the motion recorder offers by default, with a short description of the ASL form.
DEFAULT_MOTION_SIGNS: dict[str, str] = {
    "HELLO": "Flat hand (B), fingertips near the forehead/temple, move it outward and away like a small salute.",
    "THANK-YOU": "Flat hand, fingertips touch the chin/lips, then move the hand forward and down toward the listener.",
    "YES": "Fist (S hand), nod the fist up and down at the wrist two or three times.",
    "NO": "Index and middle fingers extended with the thumb, snap them closed onto the thumb twice.",
    "PLEASE": "Flat hand on the centre of the chest, palm in, rub in a circle.",
    "SORRY": "Fist (A/S hand) on the centre of the chest, rub in a circle.",
    "HELP": "Thumbs-up (A hand) resting on the flat palm of the other hand; lift both hands up together.",
    "J": "I hand (pinky up), trace a J with the pinky: down, then curve toward you while rotating the wrist.",
    "Z": "Index finger extended, draw a Z in the air (right, diagonal down-left, right).",
    NONE_LABEL: "NOT a sign: rest, scratch your face, fix your hair, move between letters, hands entering/leaving view.",
}


@dataclass
class Settings:
    """User-adjustable settings. Unknown keys in the JSON file are ignored; invalid values fall back."""

    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    mirror: bool = True                  # selfie view; MediaPipe handedness assumes a mirrored image
    dominant_hand: str = "right"         # "right" or "left": used for two-handed motion signs
    sensitivity: float = 0.5             # 0 = strict (fewer, surer letters) ... 1 = eager
    hold_seconds: float = 0.6            # how long a static letter must be held to be typed
    enable_motion: bool = True           # run the motion (sequence) recogniser when a model exists
    enable_pose: bool = True             # body/face landmarks (needed for HELLO, THANK-YOU, PLEASE, ...)
    gesture_commands: bool = True        # SPACE / DEL / ENTER hand gestures from the original app
    web_shortcuts: bool = True           # ENTER on "youtube", "facebook", ... opens the site (original feature)
    speak_on_enter: bool = True
    tts_rate: int = 165
    show_landmarks: bool = True
    model_complexity: int = 1            # MediaPipe hands: 0 = fastest, 1 = more accurate

    # ---- derived thresholds -------------------------------------------------------------------
    @property
    def static_min_confidence(self) -> float:
        return round(0.80 - 0.35 * self.sensitivity, 3)       # 0.80 (strict) .. 0.45 (eager)

    @property
    def static_min_margin(self) -> float:
        return round(0.30 - 0.20 * self.sensitivity, 3)       # top1 - top2 of smoothed probabilities

    @property
    def motion_min_confidence(self) -> float:
        return round(0.85 - 0.35 * self.sensitivity, 3)

    @property
    def motion_start_threshold(self) -> float:
        """Motion energy (shoulder widths / s) that starts a movement segment."""
        return round(0.55 - 0.30 * self.sensitivity, 3)

    # ---- persistence ----------------------------------------------------------------------------
    def validate(self) -> "Settings":
        d = Settings()
        if not isinstance(self.camera_index, int) or self.camera_index < 0:
            self.camera_index = d.camera_index
        if self.dominant_hand not in ("right", "left"):
            self.dominant_hand = d.dominant_hand
        try:
            self.sensitivity = float(min(1.0, max(0.0, float(self.sensitivity))))
            self.hold_seconds = float(min(3.0, max(0.2, float(self.hold_seconds))))
            self.tts_rate = int(min(300, max(80, int(self.tts_rate))))
            self.camera_width = int(self.camera_width)
            self.camera_height = int(self.camera_height)
            self.model_complexity = 0 if int(self.model_complexity) == 0 else 1
        except (TypeError, ValueError):
            return Settings()
        return self

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> "Settings":
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("settings file is not a JSON object")
            known = {f.name: f.type for f in fields(cls)}
            s = cls(**{k: v for k, v in raw.items() if k in known})
            return s.validate()
        except (OSError, ValueError, TypeError) as exc:
            log.warning("Could not read settings (%s); using defaults.", exc)
            return cls()

    def save(self, path: Path = SETTINGS_PATH) -> None:
        try:
            path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        except OSError as exc:
            log.warning("Could not save settings: %s", exc)


@dataclass
class StaticTrainConfig:
    augment_copies: int = 6
    rot_inplane_deg: float = 15.0
    rot_outplane_deg: float = 25.0
    aspect_jitter: float = 0.10
    jitter_sigma: float = 0.02           # landmark noise as a fraction of palm size
    random_state: int = 42


@dataclass
class MotionTrainConfig:
    seq_len: int = 32
    epochs: int = 120
    batch_size: int = 32
    lr: float = 2e-3
    weight_decay: float = 1e-3
    hidden: int = 96
    dropout: float = 0.3
    augment: bool = True
    random_state: int = 42
    extra: dict = field(default_factory=dict)
