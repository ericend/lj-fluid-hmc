# Project Structure & Developer Guide

This document describes the layout of the repository after consolidating the simulation package under `lj_sim/` and post-processing under `analysis/`, along with what to update when changing code.

## 1. Repository Layout

```text
lj-fluid-hmc/
├── lj_sim/                     # Active Python package (installed editably via maturin)
│   ├── __init__.py             # Single-import facade (`import lj_sim as lj`)
│   ├── _core.*                 # Compiled Rust PyO3 extension (`.pyd`/`.so`) + `_core.pyi` stub
│   ├── experiments.py          # HDF5 storage, `Experiment`, and `run_continuation`
│   └── system/
│       ├── __init__.py         # Exports `SIInput`, `SimulationParameters`, `fcc`
│       ├── parameters.py       # SI <-> reduced LJ unit conversion & validation
│       └── lattice.py          # FCC initial lattice generator
│
├── analysis/                   # Post-processing, observables, and plotting (outside `lj_sim`)
│   ├── __init__.py             # Top-level exports for analysis & plotting
│   ├── loaders.py              # `get_latest_experiment`, `load_final_positions`
│   ├── plotting.py             # `plot_positions_3d` (uses `publication.mplstyle`)
│   ├── publication.mplstyle    # Matplotlib style sheet
│   ├── statistics.py           # `running_mean`
│   ├── structure.py            # `neighbor_counts`
│   ├── thermodynamics.py       # `compute_cv_per_atom`
│   └── trajectory_animation.py # `animate_chained_runs`
│
├── engine/                     # Rust physics kernel crate (`lj-kernel` -> `lj_sim._core`)
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs              # PyO3 module bindings (`#[pymodule] _core`)
│       ├── geometry/           # Periodic boundary conditions & distances
│       ├── integrators/        # Integrator utilities
│       ├── interactions/       # Lennard-Jones pair potential & virial
│       ├── observables/        # Kinetic energy, potential/virial, pressure
│       └── simulations/        # `SimMethod`, `ReducedParams`, `SimulationResult`, MC/HMC runners
│
├── tests/
│   ├── test_runs/              # Example end-to-end simulation scripts (`chained_run.py`, `test1.py`)
│   └── unit/                   # Unit tests
│
├── tools/
│   └── gen_stubs.py            # Generates and checks `lj_sim/_core.pyi`
│
├── analyze.py                  # Post-processing script for multi-stage HDF5 experiments
├── docs/                       # Documentation and notes
├── pyproject.toml              # Maturin, pytest, pyright, and ruff configuration
└── requirements.txt
```

## 2. Package Boundaries

- **`lj_sim`** is strictly for **configuring, running, and recording simulations** (`import lj_sim as lj`).
  - Core Rust-backed symbols (`SimMethod`, `SimulationResult`, `run_simulation`, `pressure`) are imported eagerly.
  - Setup and HDF5 persistence symbols (`SIInput`, `SimulationParameters`, `fcc`, `Experiment`, `create_experiment`, `prepare_continuation`, `save_results`, `run_continuation`, `list_runs`, `load_parameters`, `read_dataset`, plus submodules `system` and `experiments`) are loaded lazily via `__getattr__` paired with `if TYPE_CHECKING:` for IDE autocomplete and Pyright checking.
- **`analysis`** is strictly for **post-processing and visualization** (`from analysis import ...`). Keeping it outside `lj_sim` keeps plotting and analysis dependencies out of simulation runs.

## 3. Typical Usage

### Running a Simulation (`import lj_sim as lj`)

```python
import lj_sim as lj

params_30k = lj.SimulationParameters(
    lj.SIInput(n_particles=500, temperature=30.0, n_iter=7_000, n_eq=2_000, seed=42)
)
start_positions = lj.fcc(params_30k)

exp = lj.Experiment.create(
    DATA_DIR / "experiment.hdf5", params_30k, start_positions, timestamp=True
)
res_30k = lj.run_simulation(lj.SimMethod.Mc, start_positions, params_30k)
exp.save("run_000", lj.SimMethod.Mc, res_30k)

# Continuation stage (requires jiggle=0.0 and matching box/substance parameters)
params_90k = lj.SimulationParameters(
    lj.SIInput(n_particles=500, temperature=90.0, n_iter=5_000, n_eq=0, seed=43)
)
run_id, res_90k = exp.continue_with(params_90k, lj.SimMethod.Mc)
```

## 4. Maintenance Checklist (What to Update When Changing Code)

### Adding a public symbol to `lj_sim`
1. Implement it under `lj_sim/system/` or `lj_sim/experiments.py` using **relative imports** (e.g. `from .system.parameters import ...`).
2. Add the symbol in three places inside `lj_sim/__init__.py`:
   - `if TYPE_CHECKING:` (for static type checking & autocomplete)
   - `_LAZY_ATTRS` (for runtime lazy resolution)
   - `__all__`

### Adding a helper to `analysis`
1. Add it to the appropriate module in `analysis/` (or a new file inside `analysis/`).
2. Re-export it in `analysis/__init__.py` and `__all__`.

### Modifying the Rust engine (`engine/src/`)
1. Rebuild the Python extension:
   ```powershell
   python -m maturin develop --manifest-path engine/Cargo.toml
   ```
2. If you added or changed `SimulationResult` fields, `SimMethod`, or `#[pyfunction]` signatures in `engine/src/`:
   - Update `CLASS_FIELD_TYPES` or `FUNCTION_SIGNATURES` in `tools/gen_stubs.py` (it validates `FUNCTION_SIGNATURES` against the compiled extension).
   - Regenerate `lj_sim/_core.pyi`:
     ```powershell
     python tools/gen_stubs.py
     ```
   - Update `SimulationResult` / `run_simulation` in `lj_sim/__init__.py` if the Python wrapper signature or fields changed.

### Modifying `SIInput`, `SimulationParameters`, or the HDF5 layout
- In `lj_sim/system/parameters.py`: keep `UNITS`, `to_dict()`, and `from_dict()` in sync, and bump `PARAMETERS_SCHEMA_VERSION` if the change breaks compatibility with existing HDF5 files.
- In `lj_sim/experiments.py`: keep `FILE_SCHEMA_VERSION` and `_CONTINUATION_INVARIANTS` in sync.

## 5. Verification Commands

```powershell
python tools/gen_stubs.py --check
python -m ruff format --check .
python -m ruff check .
python -m pyright lj_sim tests analyze.py
cargo test --manifest-path engine/Cargo.toml
```
