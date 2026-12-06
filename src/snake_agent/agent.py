"""The decision loop: rebuilds the board, follows the game's timing and asks the network."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

from .features import blocked_next_step, is_safe_next
from .game import MOVE_INTERVAL, MOVES, OPPOSITE, move_between
from .policy import RLPolicy
from .safety import DecisionContext
from .timing import FRESH, STALE, UNSURE, LatencyModel, StepClock
from .tracker import BoardView, Tracker

# wrong timing guesses out of the last 10 before the timing is learnt again
_DRIFT_ERRORS = 3
# keep the learnt timing for the next game only if the clock was this accurate
_TRANSFER_MAX_UNCERTAINTY = 0.015
# longer pauses between requests are not normal polling
_MAX_SNAPSHOT_GAP = 1.0
# tolerance when deciding whether a command stays in effect for more steps
_GAP_SLACK = 0.01


def _fatal_if_executed_at(view: BoardView, held: str) -> frozenset[str]:
    """Moves that kill the snake if the game executes them at ``view``
    (a reversal is ignored by the game, which then keeps ``held``)."""
    blocked = blocked_next_step(view)
    fatal = set()
    for move in MOVES:
        effective = held if move == OPPOSITE[view.direction] else move
        if not is_safe_next(view, effective, blocked):
            fatal.add(move)
    return frozenset(fatal)


@dataclass(frozen=True)
class Decision:
    steps: int
    move: str
    in_effect: str  # the move the game had when the decision was made
    ref: float
    mode: str


class AgentCore:
    def __init__(self, policy: RLPolicy) -> None:
        self.policy = policy
        self.tracker = Tracker()
        self.clock = StepClock()
        self.latency = LatencyModel()
        self.view: BoardView | None = None
        self.decision: Decision | None = None
        self.turns_sent = 0
        self.turns_late = 0
        self.mispredicted = 0
        self.predicted = 0
        self._recent_predictions: deque[bool] = deque(maxlen=10)  # True = wrong
        self._sent: Decision | None = None
        self._offset: float | None = None
        self._uncertainty: float | None = None
        self._last_snapshot: float | None = None
        self._snapshot_gaps: deque[float] = deque(maxlen=20)

    def on_state(self, state: dict, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        prev = self.view
        view, new_game, moved = self.tracker.update(state)
        if new_game:
            self._sent = None
            self.clock.reset()
            if self._uncertainty is None or self._uncertainty > _TRANSFER_MAX_UNCERTAINTY:
                self.latency.clear()
            self._offset = self._uncertainty = None
        elif moved and prev is not None:
            self._learn_from_step(prev, view)
        if self._last_snapshot is not None and 0 < now - self._last_snapshot < _MAX_SNAPSHOT_GAP:
            self._snapshot_gaps.append(now - self._last_snapshot)
        self._last_snapshot = now
        self.clock.observe(now, view.steps)
        self._follow_clock()
        self.view = view
        self.decision = self._decide(view, now)

    def current_move(self) -> str:
        self._sent = self.decision
        return self.decision.move if self.decision else "d"

    def _follow_clock(self) -> None:
        estimate = self.clock.estimate()
        if estimate is None:
            return
        offset, self._uncertainty = estimate
        if self._offset is not None and offset != self._offset:
            self.latency.shift(self._offset - offset)
        self._offset = offset

    @property
    def hold(self) -> int:
        """Extra steps a command may stay in effect if the game asks less often than it steps."""
        if len(self._snapshot_gaps) < 5:
            return 0
        gaps = sorted(self._snapshot_gaps)
        gap = gaps[int(0.8 * (len(gaps) - 1))]
        return max(0, math.ceil((gap - _GAP_SLACK) / MOVE_INTERVAL) - 1)

    def _decide(self, view: BoardView, now: float) -> Decision:
        in_effect = self._sent.move if self._sent else view.direction
        if in_effect == OPPOSITE[view.direction]:
            in_effect = view.direction  # the game would have rejected it
        ref = now - MOVE_INTERVAL * view.steps
        phase = None if self._offset is None else ref - self._offset
        mode = self.latency.classify(phase, self._uncertainty or 0.0)
        target = view
        next_view = view.predict(in_effect)
        if mode == STALE and next_view is not None:
            # the answer will be late: decide for the next position, but avoid
            # moves that are fatal if it still arrives in time
            target = next_view
            avoid = _fatal_if_executed_at(view, in_effect)
        else:
            # avoid moves that are fatal if the answer arrives a step late
            avoid = _fatal_if_executed_at(next_view, in_effect) if next_view else frozenset()
        risk = self.lag_risk if mode == UNSURE else self.mispredict_risk
        ctx = DecisionContext(lag_risk=risk, avoid=avoid, hold=self.hold)
        move = self.policy.choose(target, ctx)
        return Decision(view.steps, move, in_effect, ref, mode)

    def _learn_from_step(self, prev: BoardView, view: BoardView) -> None:
        """Did the last move sent before this step arrive in time?"""
        sent = self._sent
        if sent is None or sent.steps != prev.steps or sent.move == sent.in_effect:
            return
        executed = move_between(prev.head, view.head)
        if executed == sent.move:
            arrived = True
        elif executed == sent.in_effect:
            arrived = False
        else:
            return
        self.turns_sent += 1
        self.turns_late += not arrived
        if self._offset is not None:
            self.latency.add(sent.ref - self._offset, arrived)
        if sent.mode != UNSURE:
            wrong = arrived != (sent.mode == FRESH)
            self.predicted += 1
            self.mispredicted += wrong
            self._recent_predictions.append(wrong)
            if sum(self._recent_predictions) >= _DRIFT_ERRORS:
                # the timing changed: learn it again
                self.latency.clear()
                self._recent_predictions.clear()

    @property
    def lag_risk(self) -> float:
        """Share of moves that arrived late."""
        return (self.turns_late + 1) / (self.turns_sent + 5)

    @property
    def mispredict_risk(self) -> float:
        return (self.mispredicted + 1) / (self.predicted + 40)
