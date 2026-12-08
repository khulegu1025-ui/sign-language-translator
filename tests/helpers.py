"""Synthetic test fixtures (hand-made geometry, not real recordings)."""
from __future__ import annotations

import numpy as np

# right hand, palm toward the camera, fingers up; pixels relative to the wrist (y down)
OPEN_HAND_PX = np.array([
    [0, 0, 0],
    [-25, -15, -5], [-45, -35, -9], [-58, -55, -12], [-68, -72, -15],      # thumb
    [-22, -80, -4], [-25, -115, -7], [-27, -138, -9], [-28, -158, -11],    # index
    [0, -85, -3], [0, -123, -6], [0, -148, -8], [0, -170, -10],            # middle
    [20, -80, -3], [22, -114, -6], [23, -136, -8], [24, -154, -10],        # ring
    [38, -70, -2], [42, -96, -5], [45, -113, -7], [47, -128, -9],          # pinky
], dtype=np.float64)

FIST_HAND_PX = OPEN_HAND_PX.copy()
for _tip, _mcp in ((8, 5), (12, 9), (16, 13), (20, 17)):
    FIST_HAND_PX[_tip - 2] = OPEN_HAND_PX[_mcp] + [0, -18, -15]
    FIST_HAND_PX[_tip - 1] = OPEN_HAND_PX[_mcp] + [0, -5, -25]
    FIST_HAND_PX[_tip] = OPEN_HAND_PX[_mcp] + [0, 8, -18]


def to_normalized(px: np.ndarray, width=640, height=480, at=(320, 330), left=False) -> np.ndarray:
    """Pixel hand (relative to wrist) placed at ``at`` -> MediaPipe-style normalised landmarks."""
    q = np.array(px, dtype=np.float64)
    if left:
        q[:, 0] = -q[:, 0]
    q = q + np.array([at[0], at[1], 0.0])
    return q / np.array([width, height, width])


def rotate_px(px: np.ndarray, deg: float) -> np.ndarray:
    t = np.radians(deg)
    r = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    return px @ r.T
