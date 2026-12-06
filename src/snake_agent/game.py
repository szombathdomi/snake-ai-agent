"""Constants of the Snake game and small grid helpers. Coordinates are (x, y), y grows downwards."""

from __future__ import annotations

GRID = 20
MOVE_INTERVAL = 0.15
AUTO_GROW_INTERVAL = 5.0
FOOD_POINTS = 50
INITIAL_GROWTH = 2

Pos = tuple[int, int]

MOVES = ("w", "a", "s", "d")
DIRS: dict[str, Pos] = {"w": (0, -1), "a": (-1, 0), "s": (0, 1), "d": (1, 0)}
OPPOSITE = {"w": "s", "s": "w", "a": "d", "d": "a"}
# neighbour names used in the state JSON -> move letter
NEIGHBOURS = {"up": "w", "left": "a", "down": "s", "right": "d"}
MOVE_TO_NEIGHBOUR = {move: name for name, move in NEIGHBOURS.items()}


def step_pos(p: Pos, move: str) -> Pos:
    dx, dy = DIRS[move]
    return p[0] + dx, p[1] + dy


def in_bounds(p: Pos, grid: int = GRID) -> bool:
    return 0 <= p[0] < grid and 0 <= p[1] < grid


def manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def move_between(a: Pos, b: Pos) -> str | None:
    """The move that takes ``a`` to the adjacent cell ``b`` (None if not adjacent)."""
    for move, (dx, dy) in DIRS.items():
        if (a[0] + dx, a[1] + dy) == b:
            return move
    return None
