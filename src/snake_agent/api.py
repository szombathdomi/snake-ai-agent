"""REST API the game talks to.

POST /state  the game sends its state; the decision is made here
GET  /move   the game asks for the next move (w/a/s/d)
"""

from __future__ import annotations

import asyncio
import time
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from .agent import AgentCore
from .policy import RLPolicy

# a GET can arrive before its POST, so it waits a little for it
PAIR_WINDOW_S = 0.05
GET_WAIT_S = 0.03

Tile = Literal["empty", "food", "snake", "wall"]


class Point(BaseModel):
    x: int
    y: int


class Tiles(BaseModel):
    center: Tile
    up: Tile
    down: Tile
    left: Tile
    right: Tile


class GameState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    head: Point
    food: Point
    dir: Literal["w", "a", "s", "d"]
    score: int
    length: int = Field(ge=1)
    tiles: Tiles


class Controller:
    def __init__(self, agent: AgentCore) -> None:
        self.agent = agent
        self._last_post = float("-inf")
        self._post_event = asyncio.Event()

    def on_state(self, state: dict) -> None:
        now = time.monotonic()
        self.agent.on_state(state, now)
        self._last_post = now
        event, self._post_event = self._post_event, asyncio.Event()
        event.set()

    async def next_move(self) -> str:
        if time.monotonic() - self._last_post > PAIR_WINDOW_S:
            try:
                await asyncio.wait_for(self._post_event.wait(), GET_WAIT_S)
            except TimeoutError:
                pass
        return self.agent.current_move()


app = FastAPI(title="Snake AI agent")
controller = Controller(AgentCore(RLPolicy()))


@app.post("/state", response_class=PlainTextResponse)
async def post_state(state: GameState) -> str:
    controller.on_state(state.model_dump())
    return "ok"


@app.get("/move", response_class=PlainTextResponse)
async def get_move() -> str:
    return await controller.next_move()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
