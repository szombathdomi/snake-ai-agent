"""Rebuilds the snake's body. The game only sends the head, so the body is the
last ``length`` positions of the head.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

from .game import (
    AUTO_GROW_INTERVAL,
    FOOD_POINTS,
    GRID,
    INITIAL_GROWTH,
    MOVE_INTERVAL,
    NEIGHBOURS,
    OPPOSITE,
    Pos,
    in_bounds,
    manhattan,
    step_pos,
)

# safety margin for the auto-growth timer
_TRIGGER_EPS = 0.05


def triggers_before(step: int) -> int:
    """Auto-growths that have happened before ``step``."""
    return int((MOVE_INTERVAL * step + _TRIGGER_EPS) // AUTO_GROW_INTERVAL)


def expected_tiles(head: Pos, occupied: set[Pos], food: Pos, grid: int) -> dict[str, str]:
    """The four neighbour tiles as the game would report them."""
    tiles = {}
    for name, move in NEIGHBOURS.items():
        cell = step_pos(head, move)
        if not in_bounds(cell, grid):
            tiles[name] = "wall"
        elif cell == food:
            tiles[name] = "food"
        elif cell in occupied:
            tiles[name] = "snake"
        else:
            tiles[name] = "empty"
    return tiles


@dataclass(frozen=True)
class BoardView:
    """The reconstructed board at one step; this is what the network sees."""

    grid: int
    head: Pos
    direction: str
    food: Pos
    body: list[Pos | None]  # head first; None = segment that was not observed
    tiles: dict[str, str]
    steps: int  # moves since the game started (best estimate)
    pending_growth: int  # growth expected in the next step
    synced: bool

    @property
    def length(self) -> int:
        return len(self.body)

    @property
    def tail(self) -> Pos | None:
        return self.body[-1]

    @property
    def growth_possible(self) -> bool:
        return self.pending_growth > 0 or not self.synced

    def occupied(self) -> set[Pos]:
        return {p for p in self.body if p is not None}

    def predict(self, move: str) -> BoardView | None:
        """The board after one more step with ``move`` (None if that step is fatal)."""
        if move == OPPOSITE[self.direction]:
            move = self.direction
        head = step_pos(self.head, move)
        grow = head == self.food or self.pending_growth > 0
        occupied = self.occupied()
        if not in_bounds(head, self.grid) or (head in occupied and (grow or head != self.tail)):
            return None
        body = [head, *self.body] if grow else [head, *self.body[:-1]]
        pending = self.pending_growth - (1 if grow and head != self.food else 0)
        pending += triggers_before(self.steps + 2) - triggers_before(self.steps + 1)
        return replace(
            self,
            head=head,
            direction=move,
            body=body,
            tiles={
                "center": "food" if head == self.food else "snake",
                **expected_tiles(head, {p for p in body if p is not None}, self.food, self.grid),
            },
            steps=self.steps + 1,
            pending_growth=max(pending, 0),
        )


class Tracker:
    def __init__(self, grid: int = GRID) -> None:
        self.grid = grid
        self.steps = 0
        self.foods_eaten = 0
        self._body: deque[Pos | None] = deque()
        self._last: dict | None = None
        self._initial_left = 0
        self._autogrows_seen = 0
        self._mismatch_now = False

    def update(self, state: dict) -> tuple[BoardView, bool, bool]:
        """Feed one snapshot. Returns (view, new_game, moved)."""
        head = (int(state["head"]["x"]), int(state["head"]["y"]))
        food = (int(state["food"]["x"]), int(state["food"]["y"]))
        direction = state["dir"]
        score = int(state["score"])
        length = int(state["length"])

        last = self._last
        # score and length never decrease within a game
        new_game = last is None or score < last["score"] or length < last["length"]
        moved = False
        if new_game:
            self._start_game(head, direction, length)
        elif head != self._body[0]:
            moved = True
            self._advance(head, direction, length, food != last["food"], last["length"])
        self._fit_length(length)
        self._check_tiles(head, food, state["tiles"])
        self._last = {"score": score, "length": length, "food": food}

        view = BoardView(
            grid=self.grid,
            head=head,
            direction=direction,
            food=food,
            body=list(self._body),
            tiles=dict(state["tiles"]),
            steps=self.steps,
            pending_growth=self._pending_growth(score),
            synced=self.synced,
        )
        return view, new_game, moved

    @property
    def synced(self) -> bool:
        return not self._mismatch_now and None not in self._body

    def _start_game(self, head: Pos, direction: str, length: int) -> None:
        self.foods_eaten = 0
        self._autogrows_seen = 0
        if length <= INITIAL_GROWTH + 1:
            # at the start the snake is a straight line
            body = [head]
            for _ in range(length - 1):
                body.append(step_pos(body[-1], OPPOSITE[direction]))
            self._body = deque(body)
            self.steps = length - 1
            self._initial_left = INITIAL_GROWTH - (length - 1)
        else:
            # the agent started mid-game: the body is unknown at first
            self._body = deque([head] + [None] * (length - 1))
            self.steps = 0
            self._initial_left = 0

    def _advance(
        self, head: Pos, direction: str, length: int, food_changed: bool, prev_length: int
    ) -> None:
        prev = self._body[0]
        gap = manhattan(head, prev)
        path: list[Pos | None]
        if gap == 1:
            path = [head]
        elif gap == 2 and manhattan(mid := step_pos(head, OPPOSITE[direction]), prev) == 1:
            # one request was missed
            path = [mid, head]
        else:
            path = [None] * (gap - 1) + [head]
        for p in path:
            self._body.appendleft(p)
        self.steps += len(path)

        growth = length - prev_length
        if food_changed:
            self.foods_eaten += 1
            growth -= 1
        if growth > 0:
            from_initial = min(growth, self._initial_left)
            self._initial_left -= from_initial
            self._autogrows_seen += growth - from_initial

    def _fit_length(self, length: int) -> None:
        while len(self._body) > length:
            self._body.pop()
        if len(self._body) < length:
            self._body.extend([None] * (length - len(self._body)))

    def _check_tiles(self, head: Pos, food: Pos, tiles: dict[str, str]) -> None:
        """Compare the reconstruction with the four tiles the game reports."""
        occupied = {p for p in self._body if p is not None}
        unknown = len(occupied) < len(self._body)
        mismatch = False
        for name, expected in expected_tiles(head, occupied, food, self.grid).items():
            actual = tiles.get(name)
            if actual != expected and not (unknown and expected == "empty" and actual == "snake"):
                mismatch = True
        self._mismatch_now = mismatch

    def _pending_growth(self, score: int) -> int:
        """Growth expected in the next step."""
        triggers = triggers_before(self.steps + 1)
        # the score also counts the seconds, so it shows the game time
        elapsed_s = max(score - FOOD_POINTS * self.foods_eaten, 0)
        triggers = max(triggers, elapsed_s // int(AUTO_GROW_INTERVAL))
        return max(0, self._initial_left + triggers - self._autogrows_seen)
