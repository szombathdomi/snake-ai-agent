"""Safety filter on top of the network: removes moves that are fatal, that lead
into a dead end, or that are fatal if the answer arrives a step late. A rule is
only applied if at least one move remains after it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .features import N_ACTIONS, action_mask, to_move
from .game import in_bounds, step_pos
from .tracker import BoardView

# the late-answer rule is only used above this risk
AVOID_RISK = 0.05


@dataclass(frozen=True)
class DecisionContext:
    lag_risk: float = 0.0  # chance that the answer arrives a step late
    avoid: frozenset[str] = frozenset()  # moves that are fatal if the timing guess is wrong
    hold: int = 0  # extra steps the move may stay in effect


def safe_mask(view: BoardView, ctx: DecisionContext) -> np.ndarray:
    """Moves (left, straight, right) the network may choose from."""
    mask = action_mask(view)
    moves = [to_move(view.direction, a) for a in range(N_ACTIONS)]
    layers = [np.array([_holdable(view, m, ctx.hold) for m in moves]), _roomy(view, moves)]
    if ctx.avoid and ctx.lag_risk > AVOID_RISK:
        layers.append(np.array([m not in ctx.avoid for m in moves]))
    for layer in layers:
        narrower = mask & layer
        if narrower.any():
            mask = narrower
    return mask


def _vacate_times(view: BoardView) -> dict[tuple[int, int], int]:
    """Steps until each body cell becomes free."""
    n = len(view.body)
    return {p: n - i + view.pending_growth for i, p in enumerate(view.body) if p is not None}


def _holdable(view: BoardView, move: str, hold: int) -> bool:
    """Does the snake survive going ``hold`` more steps in the same direction?"""
    if hold == 0:
        return True
    vacate = _vacate_times(view)
    cell = view.head
    for t in range(1, hold + 2):
        cell = step_pos(cell, move)
        if not in_bounds(cell, view.grid) or vacate.get(cell, 0) > t:
            return False
    return True


def _area(view: BoardView, cap: int) -> int:
    """Number of cells the head can reach (flood fill), up to ``cap``."""
    vacate = _vacate_times(view)
    seen = {view.head}
    queue = deque([(view.head, 0)])
    while queue and len(seen) <= cap:
        cell, t = queue.popleft()
        for move in "wasd":
            nxt = step_pos(cell, move)
            if nxt not in seen and in_bounds(nxt, view.grid) and vacate.get(nxt, 0) <= t + 1:
                seen.add(nxt)
                queue.append((nxt, t + 1))
    return len(seen) - 1


def _roomy(view: BoardView, moves: list[str]) -> np.ndarray:
    """Moves that lead into enough free space for the whole snake (or the most space)."""
    areas = []
    for move in moves:
        after = view.predict(move)
        areas.append(-1 if after is None else _area(after, cap=after.length))
    need = min(view.length, max(areas))
    return np.array([a >= need for a in areas])
