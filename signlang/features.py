"""Hand-shape features for static (single-frame) recognition.

Pipeline for one hand:
    MediaPipe normalised landmarks (21 x 3, x/width, y/height, z ~ x-scale)
      -> isotropic pixel geometry            (fixes 4:3 vs 16:9 cameras: x and y get the same unit)
      -> wrist-relative, left hand mirrored   (left and right hand produce the same features)
      -> divided by palm size                 (distance to the camera does not matter)
      -> features:
           * 20 landmarks in a hand frame rotated in-plane so the palm points up   (60)
           * 15 joint flexion angles, 4 finger spread angles                       (19)
           * 10 fingertip-to-fingertip distances, 5 thumb-tip contact distances    (15)
           * orientation: sin/cos of the in-plane palm angle, palm normal          (5)

The hand-shape part is invariant to in-plane rotation; orientation is kept as explicit features
because some ASL letters differ mainly by orientation (U/H, K/P, G/Q). Training-time augmentation
(``augment_hand``) teaches the classifier how much orientation is allowed to vary.
"""
from __future__ import annotations

import numpy as np

FEATURE_VERSION = 2
N_LANDMARKS = 21
FINGERS = (
    (0, 1, 2, 3, 4),      # thumb
    (0, 5, 6, 7, 8),      # index
    (0, 9, 10, 11, 12),   # middle
    (0, 13, 14, 15, 16),  # ring
    (0, 17, 18, 19, 20),  # pinky
)
TIPS = (4, 8, 12, 16, 20)
PROXIMAL = ((2, 3), (5, 6), (9, 10), (13, 14), (17, 18))
THUMB_CONTACTS = (6, 10, 14, 5, 17)       # index PIP, middle PIP, ring PIP, index MCP, pinky MCP
_TIP_PAIRS = [(a, b) for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]
N_FEATURES = 60 + 15 + 4 + 10 + 5 + 2 + 3


class FeatureError(ValueError):
    """Raised when landmarks are malformed or degenerate (e.g. all points on top of each other)."""


def _check(lm: np.ndarray, shape=(N_LANDMARKS, 3)) -> np.ndarray:
    arr = np.asarray(lm, dtype=np.float64)
    if arr.shape != shape:
        raise FeatureError(f"expected landmarks of shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise FeatureError("landmarks contain NaN or inf")
    return arr


def to_isotropic(landmarks, width: float, height: float) -> np.ndarray:
    """Normalised MediaPipe coordinates -> pixel units (x, y and z share one scale)."""
    pts = _check(landmarks).copy()
    if width <= 0 or height <= 0:
        raise FeatureError("image size must be positive")
    pts[:, 0] *= width
    pts[:, 1] *= height
    pts[:, 2] *= width            # MediaPipe: "z uses roughly the same scale as x"
    return pts


def palm_scale(p: np.ndarray) -> float:
    """Average palm dimension: robust to finger pose (uses only wrist and knuckles)."""
    return float(
        (np.linalg.norm(p[5] - p[0]) + np.linalg.norm(p[9] - p[0])
         + np.linalg.norm(p[17] - p[0]) + np.linalg.norm(p[5] - p[17])) / 4.0
    )


def normalize_hand(pts_iso: np.ndarray, is_left: bool) -> np.ndarray:
    """Wrist-relative, mirrored to a right hand if needed, divided by palm size."""
    p = _check(pts_iso) - pts_iso[0]
    if is_left:
        p[:, 0] = -p[:, 0]
    s = palm_scale(p)
    if s < 1e-6:
        raise FeatureError("degenerate hand (zero palm size)")
    return p / s


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _angle(v1: np.ndarray, v2: np.ndarray) -> float:
    c = float(np.dot(_unit(v1), _unit(v2)))
    return float(np.arccos(np.clip(c, -1.0, 1.0)) / np.pi)       # 0..1


def inplane_angle(p: np.ndarray) -> float:
    """Angle of wrist -> middle knuckle in the image plane. 0 = pointing up, + = tilted right."""
    v = p[9] - p[0]
    return float(np.arctan2(v[0], -v[1]))


def rot_z(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ r.T


def rot_x(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return points @ r.T


def rot_y(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    r = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return points @ r.T


def static_features(p: np.ndarray) -> np.ndarray:
    """Feature vector (N_FEATURES,) from a normalised hand (output of ``normalize_hand``)."""
    p = _check(p)
    theta = inplane_angle(p)
    q = rot_z(p, -theta)                      # canonical: wrist -> middle knuckle points up

    coords = q[1:].ravel()                                            # 60

    flex = []
    for chain in FINGERS:
        for k in range(1, 4):
            v_prev = p[chain[k]] - p[chain[k - 1]]
            v_next = p[chain[k + 1]] - p[chain[k]]
            flex.append(_angle(v_prev, v_next))                       # 15
    spread = []
    for (a1, b1), (a2, b2) in zip(PROXIMAL[:-1], PROXIMAL[1:]):
        spread.append(_angle(p[b1] - p[a1], p[b2] - p[a2]))           # 4

    tip_d = [np.linalg.norm(p[a] - p[b]) for a, b in _TIP_PAIRS]      # 10
    thumb_d = [np.linalg.norm(p[4] - p[j]) for j in THUMB_CONTACTS]   # 5

    normal = _unit(np.cross(q[5] - q[0], q[17] - q[0]))               # palm facing, canonical frame
    orient = [np.sin(theta), np.cos(theta), *normal]                  # 5

    out = np.concatenate([coords, flex, spread, tip_d, thumb_d, orient]).astype(np.float32)
    if out.shape[0] != N_FEATURES or not np.all(np.isfinite(out)):
        raise FeatureError("feature computation produced invalid values")
    return out


def hand_features(landmarks, width: float, height: float, is_left: bool) -> np.ndarray:
    """Convenience: raw MediaPipe landmarks of one hand -> feature vector."""
    return static_features(normalize_hand(to_isotropic(landmarks, width, height), is_left))


# ------------------------------------------------------------------------------------------------
# Augmentation (training only)
# ------------------------------------------------------------------------------------------------
def augment_hand(p: np.ndarray, rng: np.random.Generator, rot_inplane_deg: float = 15.0,
                 rot_outplane_deg: float = 25.0, aspect_jitter: float = 0.10,
                 jitter_sigma: float = 0.02) -> np.ndarray:
    """Random but realistic variation of a normalised hand: tilt, turn, camera aspect, noise."""
    q = np.array(p, dtype=np.float64, copy=True)
    q[:, 0] *= 1.0 + rng.uniform(-aspect_jitter, aspect_jitter)
    q = rot_x(q, np.radians(rng.uniform(-rot_outplane_deg, rot_outplane_deg)))
    q = rot_y(q, np.radians(rng.uniform(-rot_outplane_deg, rot_outplane_deg)))
    q = rot_z(q, np.radians(rng.uniform(-rot_inplane_deg, rot_inplane_deg)))
    q = q + rng.normal(0.0, jitter_sigma, q.shape) * np.array([1.0, 1.0, 1.5])
    q = q - q[0]
    return q / max(palm_scale(q), 1e-6)


# ------------------------------------------------------------------------------------------------
# Legacy (original project) feature function, kept so the old model can still be evaluated/used
# ------------------------------------------------------------------------------------------------
def legacy_features(landmarks) -> np.ndarray:
    """Exact re-implementation of the original ``utils.extract_features`` on a (21, 3) array."""
    pts = _check(landmarks)
    rel = pts - pts[0]
    norm = rel / (np.linalg.norm(rel[9]) + 1e-6)
    curls = [np.linalg.norm(norm[t] - norm[m]) for t, m in zip(TIPS, (2, 5, 9, 13, 17))]
    angles = []
    for a, b, c in ((0, 5, 8), (0, 9, 12), (0, 13, 16), (0, 17, 20), (0, 2, 4)):
        v1, v2 = norm[a] - norm[b], norm[c] - norm[b]
        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angles.append(float(np.clip(cos_a, -1, 1)))
    return np.concatenate([norm.ravel(), curls, angles])
