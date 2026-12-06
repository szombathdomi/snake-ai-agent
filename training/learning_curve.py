"""Draws the learning curve (tanulasi_gorbe.png) from the TensorBoard logs of the training.

    pip install matplotlib tensorboard
    python training/learning_curve.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader  # noqa: E402

HERE = Path(__file__).resolve().parent
TB = HERE / "logs" / "ppo-v1" / "tb"
OUT = HERE / "tanulasi_gorbe.png"

# The training was resumed from a checkpoint at 20 M and at 22 M steps, so only
# these parts of the log files belong to the final model:
# (log file, first step kept, first step dropped)
PARTS = [
    ("MaskablePPO_1/events.out.tfevents.1794835479.4a5f7cc24c6b.1834.0", 0, 20_000_000),
    ("MaskablePPO_1/events.out.tfevents.1794847289.3060f80f98c8.2095.0", 20_000_000, 22_000_000),
    ("MaskablePPO_4/events.out.tfevents.1794850000.3060f80f98c8.17521.0", 22_000_000, 10**9),
]


def series(tag: str) -> list[tuple[int, float]]:
    points = []
    for name, first, last in PARTS:
        for event in EventFileLoader(str(TB / name)).Load():
            for value in event.summary.value:
                if value.tag == tag and first <= event.step < last:
                    number = value.simple_value if value.HasField("simple_value") else value.tensor.float_val[0]
                    points.append((event.step, number))
    return sorted(points)


def main() -> None:
    train = series("rollout/ep_rew_mean")
    evals = series("eval/mean_reward")

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    ax.plot([s / 1e6 for s, _ in train], [v for _, v in train], label="tanítás közben (az utolsó 100 játék átlaga)")
    ax.plot([s / 1e6 for s, _ in evals], [v for _, v in evals], marker="o", markersize=4, label="kiértékelés")
    ax.set_xlabel("tanítási lépések (millió)")
    ax.set_ylabel("jutalom játékonként")
    ax.set_title("A háló tanulása (MaskablePPO)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
