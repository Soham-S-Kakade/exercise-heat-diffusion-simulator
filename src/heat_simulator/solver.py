"""Numerical solver for the two-dimensional heat equation."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig


FloatArray = NDArray[np.float64]
SnapshotCallback = Callable[[int, FloatArray], None]


class StabilityError(ValueError):
    """Raised when an explicit simulation violates the stability condition."""


def apply_boundary_conditions(
    temperature: FloatArray, config: SimulationConfig
) -> None:
    """Apply fixed Dirichlet boundaries; left and right values set the corners."""
    temperature[0, :] = config.bottom_temperature
    temperature[-1, :] = config.top_temperature
    temperature[:, 0] = config.left_temperature
    temperature[:, -1] = config.right_temperature


def create_initial_temperature(config: SimulationConfig) -> FloatArray:
    """Create a float64 temperature grid with its initial and boundary values."""
    temperature = np.full(
        (config.ny, config.nx), config.initial_temperature, dtype=np.float64
    )
    apply_boundary_conditions(temperature, config)
    return temperature


def stability_number(config: SimulationConfig) -> float:
    """Return alpha*dt*(1/dx^2 + 1/dy^2) for the explicit scheme."""
    return config.thermal_diffusivity * config.time_step * (
        1.0 / config.dx**2 + 1.0 / config.dy**2
    )


def validate_stability(config: SimulationConfig) -> None:
    """Reject configurations whose stability number exceeds one half."""
    current_stability = stability_number(config)
    if current_stability > 0.5:
        maximum_time_step = 0.5 / (
            config.thermal_diffusivity
            * (1.0 / config.dx**2 + 1.0 / config.dy**2)
        )
        raise StabilityError(
            "Numerically unstable configuration: the stability number is "
            f"{current_stability:.6g}, but it must be at most 0.5. "
            f"Use time_step <= {maximum_time_step:.6g} (current value: "
            f"{config.time_step:.6g}), or adjust diffusivity or grid spacing."
        )


def ftcs_step(temperature: FloatArray, config: SimulationConfig) -> FloatArray:
    """Advance the field by one step without using partially updated neighbors."""
    center = temperature[1:-1, 1:-1]
    x_laplacian = (
        temperature[1:-1, 2:] - 2.0 * center + temperature[1:-1, :-2]
    ) / config.dx**2
    y_laplacian = (
        temperature[2:, 1:-1] - 2.0 * center + temperature[:-2, 1:-1]
    ) / config.dy**2

    new_temperature = temperature.copy()
    new_temperature[1:-1, 1:-1] = center + (
        config.thermal_diffusivity * config.time_step * (x_laplacian + y_laplacian)
    )
    apply_boundary_conditions(new_temperature, config)
    return new_temperature


def solve(
    config: SimulationConfig, on_snapshot: SnapshotCallback | None = None
) -> FloatArray:
    """Run the simulation, reporting step zero and steps at the output interval."""
    validate_stability(config)
    temperature = create_initial_temperature(config)

    if on_snapshot is not None:
        on_snapshot(0, temperature)

    for step in range(1, config.number_of_steps + 1):
        temperature = ftcs_step(temperature, config)
        if (
            on_snapshot is not None
            and step % config.output_interval_steps == 0
        ):
            on_snapshot(step, temperature)

    return temperature
