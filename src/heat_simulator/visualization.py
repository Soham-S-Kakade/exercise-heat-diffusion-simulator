"""Headless visualization of a simulated temperature field."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig


def save_temperature_plot(
    temperature: NDArray[np.float64],
    config: SimulationConfig,
    path: str | Path,
) -> None:
    """Save the final temperature field as a labeled PNG image."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(figsize=(8.0, 6.0), constrained_layout=True)
    image = axes.imshow(
        temperature,
        origin="lower",
        extent=(0.0, config.plate_width, 0.0, config.plate_height),
        aspect="equal",
        cmap="inferno",
    )
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    elapsed_time = config.number_of_steps * config.time_step
    axes.set_title(f"Temperature distribution at t = {elapsed_time:.6g}")
    colorbar = figure.colorbar(image, ax=axes)
    colorbar.set_label("Temperature (°C)")

    try:
        figure.savefig(output_path, dpi=160)
    finally:
        plt.close(figure)
