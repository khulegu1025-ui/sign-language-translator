"""Sequence features for motion signs (words, J, Z).

A motion sample is a short clip of frames. Each frame carries both hands (slot 0 = right, slot 1 =
left, NaN when missing) and the body pose. The clip is turned into a fixed-size array (SEQ_LEN x
N_FRAME_FEATURES):

* the whole clip is mirrored for left-handed signers so the dominant hand is always slot 0;
* positions are expressed in a body frame: origin = shoulder midpoint, unit = shoulder width
  (falls back to the image centre and a hand-size estimate when the body is not visible);
* per hand: present flag, wrist position, hand size (depth cue), 20 wrist-relative landmarks;
* face references (nose, mouth) and dominant-wrist-to-face vectors, because HELLO (forehead),
  THANK-YOU (chin) and PLEASE/SORRY (chest) differ mostly by *where* the hand is;
* short gaps in hand tracking are interpolated, then the clip is resampled in time to SEQ_LEN.
"""
from __future__ import annotations

import numpy as np

from .detection import MOUTH_L, MOUTH_R, NOSE, SHOULDER_L, SHOULDER_R
from .features import palm_scale

SEQ_LEN = 32
HAND_DIM = 1 + 2 + 1 + 60
N_FRAME_FEATURES = 2 * HAND_DIM + 1 + 4 + 4
SHOULDER_PER_PALM = 4.8          # typical shoulder width / palm_scale (fallback when no pose)
MAX_GAP = 5                      # frames of missing hand that are interpolated


def _iso(hands: np.ndarray, pose: np.ndarray, width: int, height: int):
    h = np.array(hands, dtype=np.float64, copy=True)
    p = np.array(pose, dtype=np.float64, copy=True)
    h[..., 0] *= width
    h[..., 1] *= height
    h[..., 2] *= width
    p[..., 0] *= width
    p[..., 1] *= height
    p[..., 2] *= width
    return h, p


def hand_present(hands: np.ndarray) -> np.ndarray:
    """(T, 2) bool: slot has finite landmarks."""
    return np.all(np.isfinite(hands.reshape(hands.shape[0], 2, -1)), axis=2)


def choose_mirror(hands: np.ndarray, dominant: str) -> bool:
    """Mirror the clip if the signer is left-handed, or if only the left hand ever appears."""
    pres = hand_present(hands)
    if dominant == "left":
        return True
    return bool(pres[:, 1].any() and not pres[:, 0].any())


def mirror_clip(hands: np.ndarray, pose: np.ndarray, width: int):
    """Mirror horizontally (normalised coords) and swap hand slots / pose sides."""
    h = np.array(hands, dtype=np.float64, copy=True)[:, ::-1]
    h[..., 0] = 1.0 - h[..., 0]          # z (depth) is unchanged by a horizontal mirror
    p = np.array(pose, dtype=np.float64, copy=True)
    p[..., 0] = 1.0 - p[..., 0]
    swap = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23,
            26, 25, 28, 27, 30, 29, 32, 31]
    p = p[:, swap]
    return np.ascontiguousarray(h), p


def fill_gaps(hands: np.ndarray, max_gap: int = MAX_GAP) -> np.ndarray:
    """Linearly interpolate short runs of missing frames per hand slot."""
    h = np.array(hands, dtype=np.float64, copy=True)
    pres = hand_present(h)
    for s in range(2):
        idx = np.where(pres[:, s])[0]
        if len(idx) < 2:
            continue
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= max_gap + 1:
                for k in range(a + 1, b):
                    w = (k - a) / (b - a)
                    h[k, s] = (1 - w) * h[a, s] + w * h[b, s]
    return h


def body_frame(h_iso: np.ndarray, p_iso: np.ndarray, width: int, height: int):
    """(center xy, scale, pose_ok) for the whole clip."""
    vis = p_iso[:, [SHOULDER_L, SHOULDER_R], 3]
    ok = np.all(np.isfinite(p_iso[:, [SHOULDER_L, SHOULDER_R], :2]).reshape(len(p_iso), -1), axis=1) \
        & np.all(np.nan_to_num(vis, nan=0.0) > 0.5, axis=1)
    if ok.sum() >= max(2, 0.3 * len(ok)):
        ls, rs = p_iso[ok, SHOULDER_L, :2], p_iso[ok, SHOULDER_R, :2]
        center = np.median((ls + rs) / 2, axis=0)
        scale = float(np.median(np.linalg.norm(ls - rs, axis=1)))
        if scale > 1e-3:
            return center, scale, True
    pres = hand_present(h_iso)
    palms = [palm_scale(h_iso[t, s]) for t in range(len(h_iso)) for s in range(2) if pres[t, s]]
    scale = (float(np.median(palms)) * SHOULDER_PER_PALM) if palms else float(height) * 0.4
    return np.array([width / 2.0, height * 0.75]), max(scale, 1e-3), False


def frame_features(h_iso: np.ndarray, p_iso: np.ndarray, center: np.ndarray, scale: float,
                   pose_ok: bool) -> np.ndarray:
    """(T, N_FRAME_FEATURES) features in body units."""
    T = h_iso.shape[0]
    out = np.zeros((T, N_FRAME_FEATURES), dtype=np.float32)
    pres = hand_present(h_iso)
    for t in range(T):
        col = 0
        for s in range(2):
            if pres[t, s]:
                hand = h_iso[t, s]
                ps = max(palm_scale(hand - hand[0]), 1e-6)
                out[t, col] = 1.0
                out[t, col + 1:col + 3] = (hand[0, :2] - center) / scale
                out[t, col + 3] = ps / scale
                out[t, col + 4:col + HAND_DIM] = ((hand[1:] - hand[0]) / ps).ravel()
            col += HAND_DIM
        face_ok = pose_ok and np.all(np.isfinite(p_iso[t, [NOSE, MOUTH_L, MOUTH_R], :2]))
        if face_ok:
            nose = (p_iso[t, NOSE, :2] - center) / scale
            mouth = ((p_iso[t, MOUTH_L, :2] + p_iso[t, MOUTH_R, :2]) / 2 - center) / scale
            out[t, col] = 1.0
            out[t, col + 1:col + 3] = nose
            out[t, col + 3:col + 5] = mouth
            if pres[t, 0]:
                wrist = out[t, 1:3]
                out[t, col + 5:col + 7] = wrist - nose
                out[t, col + 7:col + 9] = wrist - mouth
    return out


def resample(feats: np.ndarray, t: np.ndarray, n: int = SEQ_LEN) -> np.ndarray:
    """Resample (T, F) features onto n evenly spaced time points (linear; flags stay 0/1-ish)."""
    T = feats.shape[0]
    if T == 1:
        return np.repeat(feats, n, axis=0)
    t = np.asarray(t, dtype=np.float64)
    if not np.all(np.diff(t) > 0):
        t = np.arange(T, dtype=np.float64)
    grid = np.linspace(t[0], t[-1], n)
    out = np.empty((n, feats.shape[1]), dtype=np.float32)
    for j in range(feats.shape[1]):
        out[:, j] = np.interp(grid, t, feats[:, j])
    return out


def clip_features(hands: np.ndarray, pose: np.ndarray, t: np.ndarray, width: int, height: int,
                  dominant: str = "right", n: int = SEQ_LEN) -> np.ndarray:
    """Full pipeline: raw clip -> (n, N_FRAME_FEATURES)."""
    hands = np.asarray(hands, dtype=np.float64)
    pose = np.asarray(pose, dtype=np.float64)
    if hands.ndim != 4 or hands.shape[1:] != (2, 21, 3) or pose.shape != (hands.shape[0], 33, 4):
        raise ValueError(f"bad clip shapes {hands.shape} {pose.shape}")
    if choose_mirror(hands, dominant):
        hands, pose = mirror_clip(hands, pose, width)
    hands = fill_gaps(hands)
    h_iso, p_iso = _iso(hands, pose, width, height)
    center, scale, pose_ok = body_frame(h_iso, p_iso, width, height)
    return resample(frame_features(h_iso, p_iso, center, scale, pose_ok), t, n)


# ------------------------------------------------------------------------------------------------
# Augmentation (training only), applied to the raw clip before feature extraction
# ------------------------------------------------------------------------------------------------
def augment_clip(hands: np.ndarray, pose: np.ndarray, t: np.ndarray, rng: np.random.Generator):
    hands = np.array(hands, dtype=np.float64, copy=True)
    pose = np.array(pose, dtype=np.float64, copy=True)
    t = np.array(t, dtype=np.float64, copy=True)
    T = len(t)
    # 1. boundary jitter: the live segmenter never cuts exactly like the recorder
    if T > 8:
        a = int(rng.integers(0, max(1, int(0.12 * T)) + 1))
        b = T - int(rng.integers(0, max(1, int(0.12 * T)) + 1))
        if b - a >= 6:
            hands, pose, t = hands[a:b], pose[a:b], t[a:b]
    # 2. speed variation: monotone time warp
    gamma = float(np.exp(rng.uniform(-0.25, 0.25)))
    u = (t - t[0]) / max(t[-1] - t[0], 1e-6)
    t = t[0] + (u ** gamma) * (t[-1] - t[0]) * rng.uniform(0.8, 1.25)
    t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-6)
    # 3. small in-plane rotation + scale of the whole scene around the image centre
    ang = np.radians(rng.uniform(-8, 8))
    sc = rng.uniform(0.9, 1.1)
    c, s = np.cos(ang), np.sin(ang)
    for arr in (hands, pose):
        x, y = arr[..., 0] - 0.5, arr[..., 1] - 0.5
        arr[..., 0] = 0.5 + sc * (c * x - s * y)
        arr[..., 1] = 0.5 + sc * (s * x + c * y)
    # 4. landmark noise and occasional dropped hand frames
    hands += rng.normal(0, 0.003, hands.shape)
    pose[..., :3] += rng.normal(0, 0.004, pose[..., :3].shape)
    drop = rng.random(len(t)) < 0.05
    hands[drop] = np.nan
    return hands, pose, t
