"""Timing: the game asks for a move more often than the snake steps, and an
answer can arrive one step late. StepClock estimates where each request falls
within a step, LatencyModel learns from which point on the answer is late.
"""

from __future__ import annotations

from collections import deque

from .game import MOVE_INTERVAL

FRESH, STALE, UNSURE = "fresh", "stale", "unsure"


class StepClock:
    """Estimates the game's step clock from the arrival times of the requests."""

    NOISE_FLOOR = 0.004

    def __init__(self, window: int = 40, min_samples: int = 8) -> None:
        self.min_samples = min_samples
        self._upper: deque[float] = deque(maxlen=window)
        self._lower: deque[float] = deque(maxlen=window)

    def reset(self) -> None:
        self._upper.clear()
        self._lower.clear()

    def observe(self, now: float, steps: int) -> None:
        self._upper.append(now - MOVE_INTERVAL * steps)
        self._lower.append(now - MOVE_INTERVAL * (steps + 1))

    def estimate(self) -> tuple[float, float] | None:
        """(offset, uncertainty) of the step clock."""
        if len(self._upper) < self.min_samples:
            return None
        hi, lo = min(self._upper), max(self._lower)
        return (hi + lo) / 2, abs(hi - lo) / 2 + self.NOISE_FLOOR


class LatencyModel:
    """Learns from which point in the step an answer arrives too late."""

    LOCAL_WINDOW = 0.008
    MAX_CONTRADICTING = 0.15
    MAX_DOUBT = 0.012

    def __init__(self, window: int = 60, min_samples: int = 12, margin: float = 0.006) -> None:
        self.min_samples = min_samples
        self.margin = margin
        self._samples: deque[tuple[float, bool]] = deque(maxlen=window)
        self.threshold: float | None = None

    def clear(self) -> None:
        """Forget everything, e.g. when the game's timing changed."""
        self._samples.clear()
        self.threshold = None

    def shift(self, delta: float) -> None:
        """Move every stored sample when the clock estimate changes."""
        self._samples = deque(((p + delta, a) for p, a in self._samples), maxlen=self._samples.maxlen)
        if self.threshold is not None:
            self.threshold += delta

    def add(self, phase: float, arrived: bool) -> None:
        self._samples.append((phase, arrived))
        self.threshold = self._fit()

    def _fit(self) -> float | None:
        if len(self._samples) < self.min_samples:
            return None
        ordered = sorted(self._samples)
        if all(arrived for _, arrived in ordered):
            return None
        # the threshold with the fewest wrong samples: in time below, late above
        late_below = 0
        arrived_above = sum(1 for _, arrived in ordered if arrived)
        best_errors, best = arrived_above, ordered[0][0] - self.margin
        for i, (phase, arrived) in enumerate(ordered):
            if arrived:
                arrived_above -= 1
            else:
                late_below += 1
            errors = late_below + arrived_above
            if errors < best_errors:
                nxt = ordered[i + 1][0] if i + 1 < len(ordered) else phase + 2 * self.margin
                best_errors, best = errors, (phase + nxt) / 2
        return best

    def classify(self, phase: float | None, uncertainty: float = 0.0) -> str:
        if phase is None or len(self._samples) < self.min_samples:
            return UNSURE
        doubt = min(uncertainty, self.MAX_DOUBT)
        if self.threshold is None:
            # every command has arrived in time so far
            max_seen = max(p for p, _ in self._samples)
            return FRESH if phase + doubt <= max_seen + self.margin else UNSURE
        margin = self.margin + doubt
        if phase < self.threshold - margin:
            mode = FRESH
        elif phase > self.threshold + margin:
            mode = STALE
        else:
            return UNSURE
        # answers from around here were sometimes in time and sometimes late
        fresh = mode == FRESH
        near = [
            arrived
            for p, arrived in self._samples
            if abs(p - phase) <= self.LOCAL_WINDOW and (p < self.threshold) == fresh
        ]
        contradicting = sum(1 for arrived in near if arrived != fresh)
        if contradicting >= 2 and contradicting > self.MAX_CONTRADICTING * len(near):
            return UNSURE
        return mode
