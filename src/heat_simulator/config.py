"""JSON configuration loading and validation."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


class ConfigurationError(ValueError):
    """Raised when the simulation configuration is missing or invalid."""


@dataclass(frozen=True)
class SimulationConfig:
    """Validated parameters for one heat diffusion simulation."""

    plate_width: float
    plate_height: float
    nx: int
    ny: int
    thermal_diffusivity: float
    initial_temperature: float
    top_temperature: float
    bottom_temperature: float
    left_temperature: float
    right_temperature: float
    total_time: float
    time_step: float
    output_interval_steps: int

    @property
    def dx(self) -> float:
        """Return the grid spacing in the x direction."""
        return self.plate_width / (self.nx - 1)

    @property
    def dy(self) -> float:
        """Return the grid spacing in the y direction."""
        return self.plate_height / (self.ny - 1)

    @property
    def number_of_steps(self) -> int:
        """Return the number of fixed time steps in the simulation."""
        return int(round(self.total_time / self.time_step))


def _section(data: dict[str, object], name: str) -> dict[str, object]:
    if name not in data:
        raise ConfigurationError(f"Missing required configuration section '{name}'.")
    section = data[name]
    if not isinstance(section, dict):
        raise ConfigurationError(f"Configuration section '{name}' must be an object.")
    return section


def _required(section: dict[str, object], key: str, section_name: str) -> object:
    if key not in section:
        path = f"{section_name}.{key}" if section_name else key
        raise ConfigurationError(f"Missing required configuration field '{path}'.")
    return section[key]


def _number(value: object, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"Configuration field '{field}' must be a number.")
    try:
        number = float(value)
    except OverflowError as error:
        raise ConfigurationError(
            f"Configuration field '{field}' must be finite."
        ) from error
    if not math.isfinite(number):
        raise ConfigurationError(f"Configuration field '{field}' must be finite.")
    if positive and number <= 0.0:
        raise ConfigurationError(
            f"Configuration field '{field}' must be greater than zero."
        )
    return number


def _integer(value: object, field: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"Configuration field '{field}' must be an integer.")
    if value < minimum:
        raise ConfigurationError(
            f"Configuration field '{field}' must be at least {minimum}."
        )
    return value


def load_config(path: str | Path) -> SimulationConfig:
    """Load a JSON file and return a fully validated simulation configuration."""
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            raw_data = json.load(config_file)
    except FileNotFoundError as error:
        raise ConfigurationError(
            f"Configuration file not found: {config_path}"
        ) from error
    except json.JSONDecodeError as error:
        raise ConfigurationError(
            f"Invalid JSON in {config_path} at line {error.lineno}, "
            f"column {error.colno}: {error.msg}"
        ) from error
    except OSError as error:
        raise ConfigurationError(
            f"Could not read configuration file {config_path}: {error}"
        ) from error

    if not isinstance(raw_data, dict):
        raise ConfigurationError("The configuration root must be a JSON object.")

    plate = _section(raw_data, "plate")
    grid = _section(raw_data, "grid")
    boundaries = _section(raw_data, "boundary_temperatures")
    simulation = _section(raw_data, "simulation")

    plate_width = _number(
        _required(plate, "width", "plate"), "plate.width", positive=True
    )
    plate_height = _number(
        _required(plate, "height", "plate"), "plate.height", positive=True
    )
    nx = _integer(_required(grid, "nx", "grid"), "grid.nx", minimum=3)
    ny = _integer(_required(grid, "ny", "grid"), "grid.ny", minimum=3)
    thermal_diffusivity = _number(
        _required(raw_data, "thermal_diffusivity", ""),
        "thermal_diffusivity",
        positive=True,
    )
    initial_temperature = _number(
        _required(raw_data, "initial_temperature", ""), "initial_temperature"
    )

    top_temperature = _number(
        _required(boundaries, "top", "boundary_temperatures"),
        "boundary_temperatures.top",
    )
    bottom_temperature = _number(
        _required(boundaries, "bottom", "boundary_temperatures"),
        "boundary_temperatures.bottom",
    )
    left_temperature = _number(
        _required(boundaries, "left", "boundary_temperatures"),
        "boundary_temperatures.left",
    )
    right_temperature = _number(
        _required(boundaries, "right", "boundary_temperatures"),
        "boundary_temperatures.right",
    )

    total_time = _number(
        _required(simulation, "total_time", "simulation"),
        "simulation.total_time",
        positive=True,
    )
    time_step = _number(
        _required(simulation, "time_step", "simulation"),
        "simulation.time_step",
        positive=True,
    )
    output_interval_steps = _integer(
        _required(simulation, "output_interval_steps", "simulation"),
        "simulation.output_interval_steps",
    )

    step_count = total_time / time_step
    if not math.isfinite(step_count):
        raise ConfigurationError(
            "The ratio 'simulation.total_time / simulation.time_step' is too large."
        )
    nearest_step_count = round(step_count)
    if not math.isclose(
        step_count, nearest_step_count, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ConfigurationError(
            "'simulation.total_time' must be an integer multiple of "
            f"'simulation.time_step'; got {total_time:g} / {time_step:g} = "
            f"{step_count:g} steps."
        )

    return SimulationConfig(
        plate_width=plate_width,
        plate_height=plate_height,
        nx=nx,
        ny=ny,
        thermal_diffusivity=thermal_diffusivity,
        initial_temperature=initial_temperature,
        top_temperature=top_temperature,
        bottom_temperature=bottom_temperature,
        left_temperature=left_temperature,
        right_temperature=right_temperature,
        total_time=total_time,
        time_step=time_step,
        output_interval_steps=output_interval_steps,
    )
