"""Input of the network and its three possible moves (turn left, straight, turn right).
The board is rotated so that the snake always heads up.
"""

from __future__ import annotations

import numpy as np

from .game import MOVE_TO_NEIGHBOUR, Pos, in_bounds, step_pos
from .tracker import BoardView

WALL, HEAD, BODY, FOOD, LENGTH, GROWING = range(6)
N_CHANNELS = 6
N_ACTIONS = 3  # 0: turn left, 1: straight, 2: turn right

TURN_LEFT = {"w": "a", "a": "s", "s": "d", "d": "w"}
TURN_RIGHT = {"w": "d", "d": "s", "s": "a", "a": "w"}
# rotations that turn each direction to "up"
_ROTATIONS = {"w": 0, "d": 1, "s": 2, "a": 3}


def to_move(direction: str, action: int) -> str:
    return (TURN_LEFT[direction], direction, TURN_RIGHT[direction])[action]


def encode(view: BoardView) -> np.ndarray:
    """6 channels on the board with a wall border: wall, head, body, food, length, growing."""
    g = view.grid
    obs = np.zeros((N_CHANNELS, g + 2, g + 2), dtype=np.float32)
    obs[WALL, 0, :] = obs[WALL, -1, :] = obs[WALL, :, 0] = obs[WALL, :, -1] = 1.0
    n = view.length
    extra = view.pending_growth
    for i, p in enumerate(view.body[1:], start=1):
        if p is not None:
            obs[BODY, p[1] + 1, p[0] + 1] = (n - i + extra) / (n + extra)
    obs[HEAD, view.head[1] + 1, view.head[0] + 1] = 1.0
    obs[FOOD, view.food[1] + 1, view.food[0] + 1] = 1.0
    obs[LENGTH] = n / (g * g)
    obs[GROWING] = 1.0 if extra > 0 else 0.0
    return np.ascontiguousarray(np.rot90(obs, k=_ROTATIONS[view.direction], axes=(1, 2)))


def blocked_next_step(view: BoardView) -> set[Pos]:
    """Body cells that are still occupied after the next step."""
    blocked = view.occupied()
    tail = view.tail
    if tail is not None and view.length > 1 and not view.growth_possible:
        blocked.discard(tail)
    return blocked


def is_safe_next(view: BoardView, move: str, blocked: set[Pos]) -> bool:
    """True if ``move`` does not kill the snake on the very next step."""
    cell = step_pos(view.head, move)
    if not in_bounds(cell, view.grid) or cell in blocked:
        return False
    tile = view.tiles.get(MOVE_TO_NEIGHBOUR[move])
    if tile == "wall":
        return False
    # the game reports the tail as "snake" even when it is about to move away
    return not (tile == "snake" and cell != view.tail)


def action_mask(view: BoardView) -> np.ndarray:
    """Moves that do not kill the snake in the next step."""
    blocked = blocked_next_step(view)
    mask = np.array([is_safe_next(view, to_move(view.direction, a), blocked) for a in range(N_ACTIONS)])
    if not mask.any():
        mask[:] = True
    return mask
