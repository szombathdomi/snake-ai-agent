"""Export the trained network to ONNX, so the agent can run it without PyTorch."""

from __future__ import annotations

from pathlib import Path

import torch
from sb3_contrib import MaskablePPO
from torch import nn


class _Actor(nn.Module):
    """Observation -> scores of the three moves."""

    def __init__(self, policy) -> None:
        super().__init__()
        self.features = policy.pi_features_extractor
        self.mlp = policy.mlp_extractor
        self.head = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.mlp.forward_actor(self.features(obs)))


def export_onnx(model_path: Path, out_path: Path) -> None:
    policy = MaskablePPO.load(str(model_path), device="cpu").policy.eval()
    actor = _Actor(policy).eval()
    dummy = torch.zeros((1, *policy.observation_space.shape), dtype=torch.float32)
    torch.onnx.export(
        actor, dummy, str(out_path), input_names=["obs"], output_names=["logits"], opset_version=17, dynamo=False
    )
