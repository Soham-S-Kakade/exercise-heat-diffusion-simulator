"""Tests for command-line application output handling."""

import json
from pathlib import Path
import re

from heat_simulator.main import run_application


def test_each_run_gets_a_unique_timestamped_output_directory(tmp_path: Path) -> None:
    config_path = tmp_path / "simulation.json"
    config_path.write_text(
        json.dumps(
            {
                "plate": {"width": 1.0, "height": 1.0},
                "grid": {"nx": 3, "ny": 3},
                "thermal_diffusivity": 0.1,
                "initial_temperature": 20.0,
                "boundary_temperatures": {
                    "top": 20.0,
                    "bottom": 20.0,
                    "left": 20.0,
                    "right": 20.0,
                },
                "simulation": {
                    "total_time": 0.01,
                    "time_step": 0.01,
                    "output_interval_steps": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    output_root = tmp_path / "output"

    run_application(config_path, output_root)
    run_application(config_path, output_root)

    run_directories = sorted(output_root.iterdir())
    assert len(run_directories) == 2
    assert all(
        re.fullmatch(r"\d{8}_\d{6}_\d{6}(?:_\d+)?", path.name)
        for path in run_directories
    )
    assert all((path / "final_temperature.csv").is_file() for path in run_directories)
    assert all((path / "temperature.png").is_file() for path in run_directories)
