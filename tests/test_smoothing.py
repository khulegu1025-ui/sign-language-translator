import numpy as np

from signlang.recognition.smoothing import StaticDecoder

CLASSES = ["A", "B", "C", "J"]


def onehot(label, p=0.9):
    v = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1))
    v[CLASSES.index(label)] = p
    return v


def run(dec, seq, fps=30.0, t0=0.0, moving=False):
    out, t = [], t0
    for item in seq:
        r = dec.update(item, t, moving=moving)
        if r.committed:
            out.append((r.committed, round(t, 2)))
        t += 1 / fps
    return out, t


def test_commits_once_after_hold_and_never_repeats_while_held():
    dec = StaticDecoder(CLASSES, min_conf=0.6, min_margin=0.2, hold_s=0.6)
    commits, _ = run(dec, [onehot("A")] * 150)            # 5 s of holding A
    assert [c for c, _ in commits] == ["A"]               # original app typed it twice after 2.5 s
    assert 0.55 <= commits[0][1] <= 0.75


def test_single_flicker_frame_does_not_reset_or_switch():
    dec = StaticDecoder(CLASSES, hold_s=0.6)
    seq = [onehot("A")] * 10 + [onehot("B")] + [onehot("A")] * 20
    commits, _ = run(dec, seq)
    assert [c for c, _ in commits] == ["A"]


def test_low_confidence_is_unknown_not_a_guess():
    dec = StaticDecoder(CLASSES, min_conf=0.6, min_margin=0.2, hold_s=0.3)
    flat = np.array([0.4, 0.35, 0.15, 0.10])
    commits, _ = run(dec, [flat] * 60)
    assert commits == []
    assert dec.update(flat, 10.0).state == "unknown"


def test_release_by_hand_leaving_allows_double_letter():
    dec = StaticDecoder(CLASSES, hold_s=0.4, release_s=0.25)
    commits, t = run(dec, [onehot("A")] * 30)
    more, t = run(dec, [None] * 12, t0=t)                  # hand away 0.4 s
    more2, _ = run(dec, [onehot("A")] * 30, t0=t)
    assert [c for c, _ in commits + more + more2] == ["A", "A"]


def test_motion_bounce_releases_for_double_letter():
    dec = StaticDecoder(CLASSES, hold_s=0.4)
    c1, t = run(dec, [onehot("A")] * 30)
    dec.notify_motion()
    c2, _ = run(dec, [onehot("A")] * 30, t0=t)
    assert len(c1 + c2) == 2


def test_no_commit_while_moving():
    dec = StaticDecoder(CLASSES, hold_s=0.3)
    commits, _ = run(dec, [onehot("A")] * 60, moving=True)
    assert commits == []


def test_suppressed_class_never_committed():
    dec = StaticDecoder(CLASSES, hold_s=0.3, suppressed={"J"})
    commits, _ = run(dec, [onehot("J", 0.95)] * 60)
    assert commits == []


def test_hold_time_independent_of_frame_rate():
    times = []
    for fps in (12, 30, 60):
        dec = StaticDecoder(CLASSES, hold_s=0.6)
        commits, _ = run(dec, [onehot("C")] * int(fps * 2), fps=fps)
        times.append(commits[0][1])
    assert max(times) - min(times) < 0.12


def test_short_movement_blip_pauses_hold_instead_of_restarting():
    dec = StaticDecoder(CLASSES, hold_s=0.6, grace_s=0.15)
    t, commits = 0.0, []
    for i in range(60):                       # 2 s at 30 fps; a 2-frame "movement" (jitter) at 0.4 s
        r = dec.update(onehot("A"), t, moving=(12 <= i < 14))
        if r.committed:
            commits.append(round(t, 2))
        t += 1 / 30
    assert len(commits) == 1
    assert commits[0] <= 0.8                  # restarting would have pushed it past 1.0 s


def test_real_movement_restarts_hold():
    dec = StaticDecoder(CLASSES, hold_s=0.6, grace_s=0.15)
    t, commit_t = 0.0, None
    for i in range(90):                       # moving 0.33 s .. 0.67 s (longer than the grace period)
        r = dec.update(onehot("A"), t, moving=(10 <= i < 20))
        if r.committed:
            commit_t = t
        t += 1 / 30
    assert commit_t is not None and commit_t >= 0.66 + 0.55
