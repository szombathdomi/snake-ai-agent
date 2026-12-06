"""Runs the trained network (models/policy.onnx) with onnxruntime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from .features import encode, to_move
from .safety import DecisionContext, safe_mask
from .tracker import BoardView

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "policy.onnx"


class RLPolicy:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def choose(self, view: BoardView, ctx: DecisionContext) -> str:
        logits = self.session.run(None, {"obs": encode(view)[None]})[0][0]
        mask = safe_mask(view, ctx)
        best = int(np.argmax(np.where(mask, logits, -np.inf)))
        return to_move(view.direction, best)
