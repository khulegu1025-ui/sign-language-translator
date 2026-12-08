"""Helpful, actionable messages about framing and lighting."""
from __future__ import annotations

import numpy as np

from ..detection import FrameObservation
from ..features import palm_scale

DARK, BRIGHT = 55.0, 215.0


def hand_hints(obs: FrameObservation, hand_landmarks: np.ndarray | None) -> list[str]:
    hints: list[str] = []
    if obs.brightness and obs.brightness < DARK:
        hints.append("Improve lighting - the image is too dark")
    elif obs.brightness > BRIGHT:
        hints.append("Too bright or backlit - avoid a window behind you")
    if hand_landmarks is None:
        return hints
    lm = hand_landmarks
    if np.any(lm[:, 0] < 0.01) or np.any(lm[:, 0] > 0.99) or np.any(lm[:, 1] < 0.01) or np.any(lm[:, 1] > 0.99):
        hints.append("Keep your whole hand inside the frame")
    iso = lm * np.array([obs.width, obs.height, obs.width])
    size = palm_scale(iso - iso[0]) / obs.height
    if size < 0.07:
        hints.append("Move your hand closer to the camera")
    elif size > 0.30:
        hints.append("Move your hand a little further away")
    return hints
