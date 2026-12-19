# 2D Heat Diffusion Simulator

A small Python application that simulates heat diffusion in a rectangular metal plate. It uses NumPy for numerical array operations and Matplotlib for visualization. All simulation parameters are supplied in a JSON file.

## Physical model

The solver integrates the two-dimensional heat equation

```text
dT/dt = alpha * (d^2T/dx^2 + d^2T/dy^2)
```

where `T` is temperature, `t` is time, and `alpha` is thermal diffusivity. The plate has fixed-temperature (Dirichlet) boundaries. Temperature inputs and results are in degrees Celsius (°C). Use consistent units for plate dimensions, time, and thermal diffusivity; for example, meters, seconds, and square meters per second.

## Numerical method

The implementation uses the explicit Forward Time Central Space (FTCS) finite difference method. For each interior grid point,

```text
T[i,j]^(n+1) = T[i,j]^n + alpha*dt * (
    (T[i,j+1]^n - 2*T[i,j]^n + T[i,j-1]^n) / dx^2
  + (T[i+1,j]^n - 2*T[i,j]^n + T[i-1,j]^n) / dy^2
)
```

Arrays have shape `(ny, nx)`: rows are the `y` direction and columns are the `x` direction. Grid spacing is `width / (nx - 1)` and `height / (ny - 1)`. Calculations use `float64`. Every step computes interior values from the previous field and writes to a copy, preventing partially updated neighbor values from entering the stencil.

For this scheme, stability requires

```text
alpha*dt * (1/dx^2 + 1/dy^2) <= 1/2
```

The application rejects unstable configurations before time integration and reports the maximum stable time step.

## Project structure

```text
heat-diffusion-simulator/
├── src/
│   └── heat_simulator/
│       ├── __init__.py
│       ├── config.py          # JSON parsing, dataclass, parameter validation
│       ├── solver.py          # Initialization, stability check, FTCS updates
│       ├── visualization.py   # Headless PNG plotting
│       └── main.py            # CLI, output generation, error reporting
├── config/
│   └── simulation.json        # Example simulation
├── output/                    # Timestamped run directories (created on execution)
├── tests/
│   ├── test_config.py
│   ├── test_main.py
│   └── test_solver.py
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Local installation

Python 3.12 is the target version. From the project directory, create an isolated environment and install runtime dependencies:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Run locally

```sh
PYTHONPATH=src python -m heat_simulator.main config/simulation.json
```

The positional argument is the configuration path. Each run creates a timestamped directory under `output` by default. Use `--output-dir` to choose a different parent directory for run folders.

Windows PowerShell syntax for setting `PYTHONPATH` for one command is:

```powershell
$env:PYTHONPATH = "src"
python -m heat_simulator.main config/simulation.json
```

## Run with Docker

No local Python installation is needed. Build the Python 3.12 image:

```sh
docker build -t heat-diffusion-simulator .
```

Run the example while mounting configuration and output directories:

```sh
docker run --rm \
  -v "$(pwd)/config:/app/config:ro" \
  -v "$(pwd)/output:/app/output" \
  heat-diffusion-simulator
```

The image defaults to `config/simulation.json` and the container's `output` directory. To use another configuration in the mounted directory, override the default command arguments:

```sh
docker run --rm \
  -v "$(pwd)/config:/app/config:ro" \
  -v "$(pwd)/output:/app/output" \
  heat-diffusion-simulator \
  config/my_simulation.json
```

Each Docker run creates a timestamped subdirectory under the mounted host `output` directory.

## Configuration

Example:

```json
{
  "plate": {"width": 1.0, "height": 1.0},
  "grid": {"nx": 41, "ny": 31},
  "thermal_diffusivity": 0.01,
  "initial_temperature": 20.0,
  "boundary_temperatures": {
    "top": 80.0,
    "bottom": 20.0,
    "left": 0.0,
    "right": 100.0
  },
  "simulation": {
    "total_time": 0.2,
    "time_step": 0.001,
    "output_interval_steps": 50
  }
}
```

| Field | Meaning |
|---|---|
| `plate.width`, `plate.height` | Positive physical dimensions. |
| `grid.nx`, `grid.ny` | Grid point counts in each direction, including boundaries; integers of at least 3. |
| `thermal_diffusivity` | Positive `alpha` in the heat equation (m²/s when dimensions are in meters and time is in seconds). |
| `initial_temperature` | Finite initial temperature in °C, before boundary values are applied. |
| `boundary_temperatures.*` | Finite fixed temperatures in °C on the four sides. |
| `simulation.total_time` | Positive simulated duration; must be an integer multiple of `time_step` within numerical tolerance. |
| `simulation.time_step` | Positive fixed integration step, subject to the stability condition. |
| `simulation.output_interval_steps` | Positive integer snapshot frequency in time steps. |

Missing fields, malformed JSON, incorrect types, non-finite values, invalid dimensions, and unstable time steps produce error messages and nonzero exit codes.

Where side temperatures differ, top and bottom are applied first and left and right second. **The left and right temperatures therefore determine the corners.**

## Generated files

For an output interval of 50 steps, each run produces a timestamped directory, for example:

```text
output/
└── 20261219_113600_123456/
    ├── snapshots/
    │   ├── temperature_000000.csv  # Initial field
    │   ├── temperature_000050.csv
    │   ├── temperature_000100.csv
    │   ├── temperature_000150.csv
    │   └── temperature_000200.csv
    ├── final_temperature.csv      # Complete final grid in y/x row order (°C)
    └── temperature.png            # Final temperature heat map (°C)
```

Snapshots are written at step zero and every `output_interval_steps`. The final CSV and PNG are always generated. CSV files contain plain comma-separated numbers without headers.

## Tests

Install the development dependencies and run pytest:

```sh
python -m pip install -r requirements-dev.txt
PYTHONPATH=src python -m pytest
```

Tests create any needed configuration files in pytest temporary directories. They are deterministic and require no internet access or pre-existing data files. Coverage includes configuration loading and validation, stability checks, array dimensions and precision, corner and boundary preservation, a manual FTCS stencil, output scheduling, and basic heating/cooling behavior.

## Assumptions and limitations

- Thermal diffusivity is constant and the plate is rectangular with a uniform grid in each direction.
- Only fixed Dirichlet boundaries are supported; there are no insulated boundaries or internal heat sources.
- FTCS is first-order accurate in time and second-order accurate in space, but explicit stability can require many small steps on fine grids.
- There is no adaptive time stepping, domain decomposition, or parallel execution.
- The full time history is not retained in memory; only selected CSV snapshots are written.
- Larger grids and more frequent snapshots increase computation and disk usage. Performance is approximately proportional to `nx * ny * number_of_steps`.
