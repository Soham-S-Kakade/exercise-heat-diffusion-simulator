"""Tests for JSON configuration loading and validation."""

import json
from pathlib import Path

import pytest

from heat_simulator.config import ConfigurationError, load_config


def valid_config_data() -> dict[str, object]:
    """Return a small valid configuration that tests can modify."""
    return {
        "plate": {"width": 2.0, "height": 1.0},
        "grid": {"nx": 21, "ny": 11},
        "thermal_diffusivity": 0.01,
        "initial_temperature": 20.0,
        "boundary_temperatures": {
            "top": 100.0,
            "bottom": 0.0,
            "left": 25.0,
            "right": 50.0,
        },
        "simulation": {
            "total_time": 0.1,
            "time_step": 0.01,
            "output_interval_steps": 2,
        },
    }


def write_config(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "simulation.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_valid_configuration(tmp_path: Path) -> None:
    path = write_config(tmp_path, valid_config_data())

    config = load_config(path)

    assert config.plate_width == 2.0
    assert config.plate_height == 1.0
    assert config.nx == 21
    assert config.ny == 11
    assert config.top_temperature == 100.0
    assert config.number_of_steps == 10
    assert config.dx == pytest.approx(0.1)
    assert config.dy == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("plate", "width", 0.0, "greater than zero"),
        ("plate", "height", -1.0, "greater than zero"),
        ("grid", "nx", 2, "at least 3"),
        ("grid", "ny", 3.5, "must be an integer"),
        ("simulation", "time_step", 0.0, "greater than zero"),
        ("simulation", "total_time", "1.0", "must be a number"),
        ("simulation", "output_interval_steps", 0, "at least 1"),
    ],
)
def test_invalid_nested_values(
    tmp_path: Path,
    section: str,
    field: str,
    value: object,
    message: str,
) -> None:
    data = valid_config_data()
    section_data = data[section]
    assert isinstance(section_data, dict)
    section_data[field] = value
    path = write_config(tmp_path, data)

    with pytest.raises(ConfigurationError, match=message):
        load_config(path)


def test_invalid_diffusivity_and_nonfinite_temperature(tmp_path: Path) -> None:
    data = valid_config_data()
    data["thermal_diffusivity"] = -0.1
    data["initial_temperature"] = float("nan")
    path = write_config(tmp_path, data)

    with pytest.raises(ConfigurationError, match="thermal_diffusivity"):
        load_config(path)

    data["thermal_diffusivity"] = 0.01
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="initial_temperature.*finite"):
        load_config(path)


def test_missing_field_has_clear_error(tmp_path: Path) -> None:
    data = valid_config_data()
    grid = data["grid"]
    assert isinstance(grid, dict)
    del grid["nx"]
    path = write_config(tmp_path, data)

    with pytest.raises(ConfigurationError, match="grid.nx"):
        load_config(path)


def test_total_time_must_be_whole_number_of_steps(tmp_path: Path) -> None:
    data = valid_config_data()
    simulation = data["simulation"]
    assert isinstance(simulation, dict)
    simulation["total_time"] = 0.105
    path = write_config(tmp_path, data)

    with pytest.raises(ConfigurationError, match="integer multiple"):
        load_config(path)


def test_invalid_json_and_missing_file(tmp_path: Path) -> None:
    malformed_path = tmp_path / "malformed.json"
    malformed_path.write_text('{"plate": ', encoding="utf-8")
    with pytest.raises(ConfigurationError, match="Invalid JSON"):
        load_config(malformed_path)

    with pytest.raises(ConfigurationError, match="not found"):
        load_config(tmp_path / "missing.json")
