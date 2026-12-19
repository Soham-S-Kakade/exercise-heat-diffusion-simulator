"""Command-line entry point for the heat diffusion simulator."""

import argparse
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
from numpy.typing import NDArray

from .config import ConfigurationError, SimulationConfig, load_config
from .solver import StabilityError, solve
from .visualization import save_temperature_plot


CSV_FORMAT = "%.10e"


def build_argument_parser() -> argparse.ArgumentParser:
    """Construct the application's command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Simulate two-dimensional heat diffusion with explicit FTCS. "
            "Temperatures are in degrees Celsius (°C)."
        )
    )
    parser.add_argument("config", type=Path, help="path to the JSON configuration")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="parent directory for timestamped run folders (default: output)",
    )
    return parser


def _write_temperature_csv(
    path: Path, temperature: NDArray[np.float64]
) -> None:
    np.savetxt(path, temperature, delimiter=",", fmt=CSV_FORMAT)


def run_application(config_path: Path, output_directory: Path) -> None:
    """Run a simulation and write outputs to a new timestamped directory."""
    config: SimulationConfig = load_config(config_path)
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_directory = output_directory / timestamp
    suffix = 1
    while True:
        try:
            run_directory.mkdir()
        except FileExistsError:
            run_directory = output_directory / f"{timestamp}_{suffix}"
            suffix += 1
        else:
            break

    snapshots_directory = run_directory / "snapshots"
    snapshots_directory.mkdir(parents=True, exist_ok=True)

    def save_snapshot(step: int, temperature: NDArray[np.float64]) -> None:
        snapshot_path = snapshots_directory / f"temperature_{step:06d}.csv"
        _write_temperature_csv(snapshot_path, temperature)

    final_temperature = solve(config, on_snapshot=save_snapshot)

    final_csv_path = run_directory / "final_temperature.csv"
    final_plot_path = run_directory / "temperature.png"
    _write_temperature_csv(final_csv_path, final_temperature)
    save_temperature_plot(final_temperature, config, final_plot_path)

    print(f"Simulation completed in {config.number_of_steps} time steps.")
    print(f"Final CSV (temperature in °C): {final_csv_path}")
    print(f"Visualization: {final_plot_path}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line application and return a process exit code."""
    arguments = build_argument_parser().parse_args(argv)
    try:
        run_application(arguments.config, arguments.output_dir)
    except (ConfigurationError, StabilityError) as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"File output error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
