import numpy as np

from helpers import OPEN_HAND_PX, to_normalized
from signlang.features import palm_scale
from signlang.recognition.segmenter import ClipFrame, MotionSegmenter
from signlang.sequence import N_FRAME_FEATURES, SEQ_LEN, clip_features, fill_gaps, mirror_clip

W, H = 640, 480


def pose_frame():
    p = np.full((33, 4), np.nan)
    p[:, 3] = 0.0
    for i, (x, y) in {0: (0.5, 0.25), 9: (0.48, 0.32), 10: (0.52, 0.32), 11: (0.62, 0.5), 12: (0.38, 0.5)}.items():
        p[i] = [x, y, 0.0, 0.99]
    return p


def make_clip(path_xy, fps=30.0, left=False, with_pose=True):
    T = len(path_xy)
    hands = np.full((T, 2, 21, 3), np.nan)
    pose = np.stack([pose_frame() if with_pose else np.full((33, 4), np.nan) for _ in range(T)])
    for i, (x, y) in enumerate(path_xy):
        hands[i, 1 if left else 0] = to_normalized(OPEN_HAND_PX * 0.5, W, H, at=(x, y), left=left)
    return hands, pose, np.arange(T) / fps


def circle(n=30, cx=330, cy=300, r=60):
    a = np.linspace(0, 2 * np.pi, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def test_clip_features_shape_and_finite():
    hands, pose, t = make_clip(circle())
    f = clip_features(hands, pose, t, W, H)
    assert f.shape == (SEQ_LEN, N_FRAME_FEATURES)
    assert np.all(np.isfinite(f))


def test_left_handed_clip_matches_mirrored_right_handed_clip():
    path = circle()
    hr, pr, t = make_clip(path)
    mirrored = np.stack([W - path[:, 0], path[:, 1]], 1)
    hl, pl, _ = make_clip(mirrored, left=True)
    pl = mirror_clip(np.zeros((len(t), 2, 21, 3)), pl, W)[1]     # mirrored body too
    np.testing.assert_allclose(clip_features(hr, pr, t, W, H), clip_features(hl, pl, t, W, H, "left"), atol=1e-4)


def test_works_without_pose():
    hands, pose, t = make_clip(circle(), with_pose=False)
    f = clip_features(hands, pose, t, W, H)
    assert np.all(np.isfinite(f))


def test_fill_gaps_interpolates_short_gaps_only():
    hands, _, _ = make_clip(circle(20))
    hands[5:8] = np.nan           # 3-frame gap -> filled
    hands[10:19] = np.nan         # 9-frame gap -> kept missing
    out = fill_gaps(hands)
    assert np.all(np.isfinite(out[5:8, 0]))
    assert np.all(np.isnan(out[11:18, 0]))


def feed(seg, path, fps=30.0, t0=0.0, pose=True):
    segs = []
    hands, poses, t = make_clip(path, fps, with_pose=pose)
    for i in range(len(path)):
        s = seg.update(ClipFrame(hands[i, :, :, :], poses[i], t0 + t[i]), W, H)
        if s is not None:
            segs.append(s)
    return segs


def test_segmenter_detects_one_movement_with_start_and_end():
    seg = MotionSegmenter(start_thr=0.4)
    still = np.tile([[330, 300]], (20, 1))
    path = np.concatenate([still, circle(30), np.tile(circle(30)[-1:], (30, 1))])
    segs = feed(seg, path)
    assert len(segs) == 1
    # 1.0 s of movement + up to 0.3 s pre-roll + ~0.45 s to confirm the hand is still again
    assert 1.0 <= segs[0].duration <= 1.9


def test_segmenter_ignores_still_hand_and_tiny_jitter():
    seg = MotionSegmenter(start_thr=0.4)
    rng = np.random.default_rng(0)
    path = np.tile([[330, 300]], (90, 1)) + rng.normal(0, 0.5, (90, 2))
    assert feed(seg, path) == []


def test_still_hand_energy_stays_below_stop_threshold_with_realistic_jitter():
    """MediaPipe jitter on a still hand (about 0.01 palm widths per landmark per frame) must not
    look like movement, otherwise static letters would keep pausing."""
    for noise, limit in ((0.01, 0.5), (0.02, 1.0)):     # typical jitter, and twice that
        rng = np.random.default_rng(0)
        seg = MotionSegmenter(start_thr=0.4)
        base = to_normalized(OPEN_HAND_PX)
        sigma_px = noise * palm_scale(OPEN_HAND_PX - OPEN_HAND_PX[0])
        energies = []
        for i in range(150):
            lm = base + rng.normal(0, sigma_px, base.shape) / np.array([W, H, W])
            seg.update(ClipFrame(np.stack([lm, np.full((21, 3), np.nan)]), np.full((33, 4), np.nan), i / 30), W, H)
            energies.append(seg.energy)
        assert np.percentile(energies[10:], 95) < seg.stop_thr * limit
        assert not seg.active


def test_finger_wobble_is_not_whole_hand_movement():
    """Fingertips jumping around (MediaPipe unsure of curled fingers) on a still hand may cut a
    motion clip, but must not count as the hand moving (which would pause static letters)."""
    rng = np.random.default_rng(1)
    seg = MotionSegmenter(start_thr=0.4)
    base = to_normalized(OPEN_HAND_PX)
    palm_px = palm_scale(OPEN_HAND_PX - OPEN_HAND_PX[0])
    tips = [4, 8, 12, 16, 20]
    hand_moving = []
    for i in range(90):
        lm = base.copy()
        lm[tips, :2] += rng.normal(0, 0.15 * palm_px, (5, 2)) / np.array([W, H])
        seg.update(ClipFrame(np.stack([lm, np.full((21, 3), np.nan)]), np.full((33, 4), np.nan), i / 30), W, H)
        hand_moving.append(seg.hand_moving)
    assert seg.energy > seg.stop_thr               # the full energy sees the finger movement
    assert not any(hand_moving)


def test_whole_hand_movement_sets_hand_moving():
    seg = MotionSegmenter(start_thr=0.4)
    flags = feed_flags(seg, np.concatenate([np.tile([[330, 300]], (10, 1)), circle(30)]))
    assert any(flags[12:])


def feed_flags(seg, path_xy, fps=30.0):
    hands, pose, t = make_clip(path_xy, fps)
    out = []
    for i in range(len(t)):
        seg.update(ClipFrame(hands[i], pose[i], t[i]), W, H)
        out.append(seg.hand_moving)
    return out
