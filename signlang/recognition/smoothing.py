"""Static-letter decoder: turns noisy per-frame probabilities into committed letters.

Replaces the original 10-frame majority vote, which (a) produced a letter from a single confident
frame among nine rejected ones, (b) kept stale votes after the hand left, (c) restarted the 1.5 s
hold on any flicker and (d) typed a held letter twice after 2.5 s.

Rules here:
* probabilities are smoothed with a time-based exponential moving average (frame-rate independent);
* a letter is *accepted* only if smoothed confidence >= min_conf, the margin to the runner-up is
  >= min_margin; otherwise the state is "unknown" (no guessing);
* an accepted letter must be held for ``hold_s`` while the hand is still (not moving). Short
  interruptions (< ``grace_s``: a jittery frame that looks like movement, a one-frame confidence
  dip, a frame where the tracker lost the hand) pause the hold instead of restarting it; a real
  movement, a different letter or a longer absence restarts it;
* the same letter is typed again only after a *release*: the hand leaves, the sign becomes
  unknown/another letter for ``release_s``, or a movement (bounce) happens. Holding never repeats.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class DecoderOutput:
    state: str                    # "no_hand" | "unknown" | "moving" | "holding" | "wait_release"
    label: str | None             # accepted candidate (None = unknown / no sign)
    confidence: float             # smoothed probability of the top class
    top_label: str | None         # top class even if rejected (for display as "maybe X")
    progress: float               # hold progress 0..1
    committed: str | None = None  # letter typed on this frame


class StaticDecoder:
    def __init__(self, classes: list[str], min_conf: float = 0.6, min_margin: float = 0.2,
                 hold_s: float = 0.6, release_s: float = 0.25, tau_s: float = 0.12,
                 suppressed: set[str] | None = None, grace_s: float = 0.15):
        self.classes = list(classes)
        self.min_conf, self.min_margin, self.hold_s = min_conf, min_margin, hold_s
        self.release_s, self.tau_s, self.grace_s = release_s, tau_s, grace_s
        self.suppressed = set(suppressed or ())
        self.reset()

    def reset(self) -> None:
        self.ema: np.ndarray | None = None
        self.last_t: float | None = None
        self.hold_label: str | None = None
        self.hold_elapsed = 0.0     # still time the current candidate has been held
        self.interrupted = 0.0      # length of the current interruption (moving / unknown)
        self.last_committed: str | None = None
        self.released = True
        self.away_time = 0.0        # time spent not showing last_committed

    def notify_motion(self) -> None:
        """A movement segment happened (e.g. the bounce of a double letter): allow repeats.

        The hold timer is not touched: a real movement already restarted it, and it has been
        counting since the hand became still again."""
        self.released = True

    def _dt(self, t: float) -> float:
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.25)
        self.last_t = t
        return dt

    def _interrupt(self, dt: float) -> float:
        """Count an interruption; drop the candidate once it lasts ``grace_s``. Returns progress."""
        self.interrupted += dt
        if self.interrupted >= self.grace_s:
            self.hold_label, self.hold_elapsed = None, 0.0
        return min(self.hold_elapsed / max(self.hold_s, 1e-6), 1.0) if self.hold_label else 0.0

    def update(self, probs: np.ndarray | None, t: float, moving: bool = False) -> DecoderOutput:
        dt = self._dt(t)
        if probs is None:                                  # no hand visible
            self.interrupted += dt
            if self.ema is not None and self.interrupted < self.grace_s:
                # brief tracking dropout: keep the smoothed state, pause the hold
                progress = min(self.hold_elapsed / max(self.hold_s, 1e-6), 1.0) if self.hold_label else 0.0
                return DecoderOutput("no_hand", None, 0.0, None, progress)
            if self.ema is not None:                       # the hand is really gone: count it all
                self._away(self.interrupted)
            else:
                self._away(dt)
            self.ema, self.hold_label, self.hold_elapsed = None, None, 0.0
            return DecoderOutput("no_hand", None, 0.0, None, 0.0)

        probs = np.asarray(probs, dtype=np.float64)
        if self.suppressed:
            probs = probs.copy()
            for i, c in enumerate(self.classes):
                if c in self.suppressed:
                    probs[i] = 0.0
            s = probs.sum()
            probs = probs / s if s > 0 else np.full_like(probs, 1.0 / len(probs))
        if self.ema is None:                               # hand just appeared: start fresh
            self.ema = probs.copy()
            self.interrupted = 0.0
        else:
            alpha = 1.0 - math.exp(-dt / self.tau_s) if dt > 0 else 0.5
            self.ema = self.ema + alpha * (probs - self.ema)

        order = np.argsort(self.ema)[::-1]
        top, second = float(self.ema[order[0]]), float(self.ema[order[1]]) if len(order) > 1 else 0.0
        top_label = self.classes[order[0]]
        accepted = top >= self.min_conf and (top - second) >= self.min_margin
        label = top_label if accepted else None

        if label != self.last_committed:
            self._away(dt)
        else:
            self.away_time = 0.0

        if moving:
            return DecoderOutput("moving", label, top, top_label, self._interrupt(dt))
        if label is None:
            return DecoderOutput("unknown", None, top, top_label, self._interrupt(dt))

        if label != self.hold_label:                       # new candidate (or the old one expired)
            self.hold_label, self.hold_elapsed = label, 0.0
        elif self.interrupted == 0.0:
            self.hold_elapsed += dt                        # time during an interruption is not counted
        self.interrupted = 0.0
        progress = min(self.hold_elapsed / max(self.hold_s, 1e-6), 1.0)
        if label == self.last_committed and not self.released:
            return DecoderOutput("wait_release", label, top, top_label, 1.0)
        if progress >= 1.0:
            self.last_committed, self.released, self.away_time = label, False, 0.0
            self.hold_elapsed = 0.0
            return DecoderOutput("holding", label, top, top_label, 1.0, committed=label)
        return DecoderOutput("holding", label, top, top_label, progress)

    def _away(self, dt: float) -> None:
        self.away_time += dt
        if self.away_time >= self.release_s:
            self.released = True
