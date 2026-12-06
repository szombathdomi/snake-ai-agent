"""The game's rules in Python, so the network can be trained on many games quickly."""

from __future__ import annotations

import random
from collections import deque

from ..game import (
    AUTO_GROW_INTERVAL,
    DIRS,
    FOOD_POINTS,
    GRID,
    INITIAL_GROWTH,
    MOVE_INTERVAL,
    NEIGHBOURS,
    OPPOSITE,
    Pos,
    in_bounds,
    step_pos,
)


class SnakeGame:
    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        start = (GRID // 2, GRID // 2)
        self.snake: deque[Pos] = deque([start])
        self._occupied: set[Pos] = {start}
        self.dir = self.next_dir = "d"
        self.pending_growth = INITIAL_GROWTH
        self.grow_accum = 0.0
        self.elapsed = 0.0
        self.food_score = 0
        self.steps = 0
        self.alive = True
        self.food: Pos = (0, 0)
        self._spawn_food()

    @property
    def head(self) -> Pos:
        return self.snake[0]

    def apply_command(self, move: str) -> None:
        """A command only sets the next direction; reversing is ignored, like in the game."""
        if move in DIRS and move != OPPOSITE[self.dir]:
            self.next_dir = move

    def tick(self) -> bool:
        """One step of the game. Returns whether the snake ate."""
        self.elapsed += MOVE_INTERVAL
        self.grow_accum += MOVE_INTERVAL
        if self.grow_accum >= AUTO_GROW_INTERVAL:
            self.grow_accum -= AUTO_GROW_INTERVAL
            self.pending_growth += 1

        self.dir = self.next_dir
        head = step_pos(self.snake[0], self.dir)
        self.steps += 1
        if not in_bounds(head):
            self.alive = False
            return False
        eating = head == self.food
        will_grow = eating or self.pending_growth > 0
        # the tail cell is only free if the snake does not grow in this step
        if head in self._occupied and (will_grow or head != self.snake[-1]):
            self.alive = False
            return False
        if not will_grow:
            self._occupied.discard(self.snake.pop())
        elif not eating:
            self.pending_growth -= 1
        self.snake.appendleft(head)
        self._occupied.add(head)
        if eating:
            self.food_score += FOOD_POINTS
            self._spawn_food()
        return eating

    def _spawn_food(self) -> None:
        free = [(x, y) for x in range(GRID) for y in range(GRID) if (x, y) not in self._occupied]
        if free:
            self.food = free[self.rng.randrange(len(free))]

    def _tile_at(self, p: Pos) -> str:
        if not in_bounds(p):
            return "wall"
        if p == self.food:
            return "food"
        if p in self._occupied:
            return "snake"
        return "empty"

    def state(self) -> dict:
        """The same JSON the real game POSTs to the agent."""
        head = self.head
        return {
            "head": {"x": head[0], "y": head[1]},
            "food": {"x": self.food[0], "y": self.food[1]},
            "dir": self.dir,
            "score": int(self.elapsed) + self.food_score,
            "length": len(self.snake),
            "tiles": {
                "center": self._tile_at(head),
                **{name: self._tile_at(step_pos(head, move)) for name, move in NEIGHBOURS.items()},
            },
        }
