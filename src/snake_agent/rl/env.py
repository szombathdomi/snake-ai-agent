"""Training environment: one step is one step of the game.

Reward: +1 for food, -1 for death, and a small bonus for getting closer to the
food (and a small minus for moving away). A game ends after 600 steps without food.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..features import N_ACTIONS, N_CHANNELS, action_mask, encode, to_move
from ..game import GRID, manhattan
from ..tracker import Tracker
from .simulator import SnakeGame

GAMMA = 0.99
SHAPING = 0.3
HUNGER_LIMIT = 600
MAX_STEPS = 20_000


class SnakeEnv(gym.Env):
    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(0.0, 1.0, shape=(N_CHANNELS, GRID + 2, GRID + 2), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.game = SnakeGame(seed=int(self.np_random.integers(2**31)))
        self.tracker = Tracker()
        self.view, _, _ = self.tracker.update(self.game.state())
        self.hungry_steps = 0
        return encode(self.view), {}

    def _potential(self) -> float:
        return -SHAPING * manhattan(self.game.head, self.game.food) / (2 * GRID)

    def step(self, action):
        phi_before = self._potential()
        self.game.apply_command(to_move(self.view.direction, int(action)))
        ate = self.game.tick()
        reward = 1.0 if ate else 0.0
        self.hungry_steps = 0 if ate else self.hungry_steps + 1
        terminated = not self.game.alive
        if terminated:
            reward += -1.0 - phi_before
        else:
            reward += GAMMA * self._potential() - phi_before
            self.view, _, _ = self.tracker.update(self.game.state())
        truncated = not terminated and (self.game.steps >= MAX_STEPS or self.hungry_steps >= HUNGER_LIMIT)
        return encode(self.view), reward, terminated, truncated, {}

    def action_masks(self) -> np.ndarray:
        return action_mask(self.view)
