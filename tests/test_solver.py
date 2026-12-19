"""Deterministic numerical tests for the FTCS heat solver."""

from dataclasses import replace

import numpy as np
import pytest

from heat_simulator.config import SimulationConfig
from heat_simulator.solver import (
    StabilityError,
    create_initial_temperature,
    ftcs_step,
    solve,
    stability_number,
    validate_stability,
)


def make_config(**overrides: object) -> SimulationConfig:
    """Create a stable small configuration with any requested overrides."""
    parameters: dict[str, object] = {
        "plate_width": 1.0,
        "plate_height": 1.0,
        "nx": 5,
        "ny": 5,
        "thermal_diffusivity": 0.1,
        "initial_temperature": 100.0,
        "top_temperature": 0.0,
        "bottom_temperature": 0.0,
        "left_temperature": 0.0,
        "right_temperature": 0.0,
        "total_time": 0.01,
        "time_step": 0.001,
        "output_interval_steps": 2,
    }
    parameters.update(overrides)
    return SimulationConfig(**parameters)  # type: ignore[arg-type]


def test_temperature_dimensions_and_precision() -> None:
    config = make_config(nx=7, ny=4)

    temperature = create_initial_temperature(config)

    assert temperature.shape == (4, 7)
    assert temperature.dtype == np.float64


def test_boundaries_and_corners_remain_fixed() -> None:
    config = make_config(
        top_temperature=100.0,
        bottom_temperature=10.0,
        left_temperature=25.0,
        right_temperature=75.0,
    )
    temperature = create_initial_temperature(config)

    for _ in range(5):
        temperature = ftcs_step(temperature, config)

    np.testing.assert_allclose(temperature[0, 1:-1], 10.0)
    np.testing.assert_allclose(temperature[-1, 1:-1], 100.0)
    np.testing.assert_allclose(temperature[:, 0], 25.0)
    np.testing.assert_allclose(temperature[:, -1], 75.0)
    assert temperature[0, 0] == 25.0
    assert temperature[-1, 0] == 25.0
    assert temperature[0, -1] == 75.0
    assert temperature[-1, -1] == 75.0


def test_hot_interior_cools_toward_cold_boundaries() -> None:
    config = make_config()
    initial = create_initial_temperature(config)
    center_before = initial[2, 2]

    final = solve(config)

    assert center_before == 100.0
    assert 0.0 < final[2, 2] < center_before


def test_heat_moves_from_hot_boundary_into_cold_plate() -> None:
    config = make_config(
        initial_temperature=0.0,
        left_temperature=100.0,
        top_temperature=0.0,
        bottom_temperature=0.0,
        right_temperature=0.0,
        total_time=0.001,
    )

    final = solve(config)

    assert final[2, 1] > 0.0
    assert final[2, 2] == pytest.approx(0.0)


def test_one_step_matches_manual_stencil() -> None:
    config = make_config()
    initial = create_initial_temperature(config)
    center = initial[2, 2]
    expected = center + config.thermal_diffusivity * config.time_step * (
        (initial[2, 3] - 2.0 * center + initial[2, 1]) / config.dx**2
        + (initial[3, 2] - 2.0 * center + initial[1, 2]) / config.dy**2
    )

    updated = ftcs_step(initial, config)

    assert updated[2, 2] == pytest.approx(expected)
    np.testing.assert_array_equal(initial, create_initial_temperature(config))


def test_stable_configuration_is_accepted() -> None:
    config = make_config()

    validate_stability(config)

    assert stability_number(config) < 0.5


def test_stability_equality_is_accepted() -> None:
    # nx=ny=3 gives dx=dy=0.5. With alpha=1 and dt=1/16,
    # alpha*dt*(1/dx^2 + 1/dy^2) is exactly 0.5.
    config = make_config(
        nx=3,
        ny=3,
        thermal_diffusivity=1.0,
        time_step=1.0 / 16.0,
    )

    assert stability_number(config) == pytest.approx(0.5)
    validate_stability(config)


def test_unstable_configuration_is_rejected_with_maximum_time_step() -> None:
    stable_config = make_config()
    max_dt = 0.5 / (
        stable_config.thermal_diffusivity
        * (1.0 / stable_config.dx**2 + 1.0 / stable_config.dy**2)
    )
    unstable_config = replace(stable_config, time_step=max_dt * 1.01)

    with pytest.raises(StabilityError, match="time_step <=") as error:
        validate_stability(unstable_config)

    assert "0.5" in str(error.value)


def test_snapshot_steps_include_initial_and_selected_steps() -> None:
    config = make_config(total_time=0.005, output_interval_steps=2)
    observed_steps: list[int] = []

    solve(config, on_snapshot=lambda step, _field: observed_steps.append(step))

    assert observed_steps == [0, 2, 4]
