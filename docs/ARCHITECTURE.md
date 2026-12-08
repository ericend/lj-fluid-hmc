# **lj-fluid-hmc Architecture, Codebase Map & Todo**
```text
                       Parts of this document was generated using AI
````

- **Active Python Package:** `lj_sim` (compiled from `engine/Cargo.toml` via Maturin as `lj_sim._core`)
- **HDF5 File Schema Version:** `4` (`FILE_SCHEMA_VERSION = 4` in `modules/experiments.py`)
- **Parameters Schema Version:** `2` (`PARAMETERS_SCHEMA_VERSION = 2` in `modules/system_init/parameters.py`)


### Legend

- `[class]` / `[struct]` / `[enum]` — Data structures and object types
- `[fn]` — Standalone function or method
- `[script]` / `[pymodule]` — Entrypoint script or PyO3 FFI module boundary
- `[stub]` — Placeholder signature awaiting implementation
- `- [ ]` / `- [x]` / `- [~]` — Actionable implementation task (incomplete / complete / in progress)

## 1. End-to-End Execution Flow

```text
SIInput ─▶ SimulationParameters ─▶ lattice.fcc() ─▶ experiments.create_experiment() [runs/run_000]
                                                           │
SimulationResult ◀─ Rust PyO3 _core::run_simulation() ◀────┘
       ├─▶ experiments.save_results() ─▶ prepare_continuation() ─▶ [runs/run_001]
       └─▶ analyze.py ─▶ load_parameters() / read_dataset() ─▶ lj_sim.pressure() ─▶ plot_positions_3d()
```

1. **Configuration (`main.py`, `modules/system_init/parameters.py`):** `main()` constructs `SIInput` in SI units and wraps it in `SimulationParameters`, which validates constraints ($N = 4n^3$, `r_cut_red < l_box_red / 2`, `max_disp_red <= l_box_red / 2`), resolves a 63-bit integer `seed` if `None`, and precomputes all dimensionless `*_red` and `*_SI` properties.
2. **Initialization (`modules/system_init/lattice.py`):** `lattice.fcc(params)` builds an $(N, 3)$ FCC coordinate array in reduced box units $[0, L^*)$ and applies optional uniform random `jiggle`.
3. **Experiment Creation (`modules/experiments.py`):** `experiments.create_experiment()` creates a timestamped HDF5 file (`schema_version = 4`), initializes `runs/run_000`, and persists `inputs/`, `derived/`, `metadata/`, `units/`, `provenance/`, and `positions/initial`.
4. **Rust Kernel Execution (`lj_sim.run_simulation` $\rightarrow$ `engine/src/simulations/`):** Calling `run_simulation(SimMethod.Mc, start_positions, params)` extracts `ReducedParams` via PyO3 and dispatches to `mc::run_mc` (whereas `SimMethod.Hmc` currently dispatches to the unimplemented `hmc::run_hmc` stub). `run_mc` validates the configuration via `particle_potential_and_virial`, seeds `ChaCha8Rng`, optionally calibrates `max_disp` on a scratch clone via `tune_max_disp`, runs `n_eq` discarded equilibration sweeps, and runs `n_iter - n_eq` production sweeps using $O(N)$ `particle_i_energy` trial evaluations (`mc_move`) while sampling $O(N^2)$ `particle_potential_and_virial` and appending flattened coordinates every `n_sample` sweeps. `lj_sim.run_simulation` unpacks the raw `trajectory_bytes` buffer into a `(M, N, 3)` NumPy array on `SimulationResult.trajectory`.
5. **HDF5 Persistence & Stage Chaining (`modules/experiments.py`):** `experiments.save_results()` writes `positions/trajectory` `(M, N, 3)`, `observables/potential_energy`, `observables/virial`, and `results` attributes (`method`, `acceptance_ratio`, `final_step_size`). For multi-stage runs, `run_continuation()` in `main.py` calls `experiments.prepare_continuation()`, which validates continuation invariants, seeds `run_001/positions/initial` from `run_000/positions/trajectory[-1]`, executes `run_simulation()`, and saves Stage 2 results.
6. **Post-Processing (`analyze.py`, `analysis/plotting.py`):** `analyze.py` reloads `SimulationParameters` via `experiments.load_parameters()`, reads `positions/initial`, `positions/trajectory`, and `observables/virial` via `experiments.read_dataset()`, plots initial and final 3D configurations (`traj[-1]`) with `plot_positions_3d()`, and computes instantaneous reduced and SI pressures on the fly using `lj_sim.pressure()` and `params.convert_pressure_to_SI()`.

## 2. Current Codebase Hierarchy

* **Root Entrypoints & Config**
  * `main.py`
    * `[fn] run_continuation` : Prepares a chained `run_XXX` stage from the prior run's `positions/final`, runs `run_simulation`, and persists results.
    * `[fn] main` : Runs a two-stage NVT MC experiment (Stage 1: 500-particle FCC at 20 K; Stage 2: continuation at 90 K) and saves the initial 3D plot.
  * `analyze.py`
    * `[script] analyze.py` : Loads `run_000` and `run_001` from a hardcoded HDF5 path, plots initial/final 3D positions, and computes/plots instantaneous SI pressure vs. production sweeps.
  * `pyproject.toml`
    * Build & tool configuration: Configures `maturin` (`engine/Cargo.toml` $\rightarrow$ `lj_sim._core`), `pytest`, `pyright`, and `ruff`.

* **`analysis/`**
  * `plotting.py`
    * `[fn] _draw_box` : Draws the 12 edges of the cubic periodic box onto a 3D Matplotlib `Axes3D`.
    * `[fn] plot_positions_3d` : Wraps coordinates into `[0, box_length)` and plots particles in 3D with `publication.mplstyle` and optional crystallographic `view` presets.
  * `publication.mplstyle` : Matplotlib style sheet applied locally inside `plot_positions_3d`.

* **`engine/`**
  * `Cargo.toml` : Rust crate manifest (`lj-kernel`) building `_core` (`cdylib`, `rlib`) with `pyo3`, `rand`, and `rand_chacha`.
  * `src/`
    * `lib.rs`
      * `[pymodule] _core` : PyO3 FFI module boundary exposing `SimMethod`, `SimulationResult`, `run_simulation`, and `py_pressure` (as `pressure`) to Python.
    * `test_helpers.rs`
      * `[fn] approx` / `[fn] lj_ref` / `[fn] close` : Test-only (`#[cfg(test)]`) tolerance and reference Lennard-Jones helpers.
    * `geometry/`
      * `mod.rs` : Re-exports `pbc::*`.
      * `pbc.rs`
        * `[fn] wrap_pbc` : Wraps a 3D coordinate vector into `[0, box_length)` (`#[pyfunction]`, currently unregistered in `lib.rs`).
        * `[fn] interatomic_distance_sq` : Computes minimum-image squared distance $r^{*2}$ in a periodic cubic box.
    * `integrators/`
      * `mod.rs` : Re-exports `leapfrog::*`.
      * `leapfrog.rs`
        * `[fn] velocity_backwards` : Computes `(r_curr - r_prev) / dt` (`#[pyfunction]`, currently unregistered in `lib.rs`; no Velocity Verlet/Leapfrog integrator implemented yet).
    * `interactions/`
      * `mod.rs` : Re-exports `lennard_jones::*`.
      * `lennard_jones.rs`
        * `[fn] check_inverse_powers` : Validates that `inv_r12` and `inv_r6` are positive and finite.
        * `[fn] lj_potential` : Evaluates dimensionless pair potential $4(r^{*-12} - r^{*-6})$.
        * `[fn] lj_virial` : Evaluates dimensionless pair virial $24(2r^{*-12} - r^{*-6})$.
        * `[fn] lj_inverse_powers` : Computes `(r*^-12, r*^-6)` from squared separation $r^{*2}$ with overflow/underflow guards.
    * `observables/`
      * `mod.rs` : Re-exports `kinetic::*`, `potential::*`, and `pressure::*`.
      * `kinetic.rs`
        * `[fn] kinetic_energy` : Computes single-particle kinetic energy $\frac{1}{2}m|\mathbf{v}|^2$ (currently unused by simulations and not exposed via PyO3).
      * `potential.rs`
        * `[struct] CutoffOptions` : Cutoff handling flags (`shifted`, `tail_correction`) with presets (`TRUNCATED`, `SHIFTED`, `TAIL_CORRECTED`, `SHIFTED_TAIL_CORRECTED`).
        * `[struct] Energetics` : Stores split `particle_energies` and total `virial`, with `[fn] potential_energy` summing particle energies.
        * `[fn] tail_energy_per_particle` : Analytical isotropic tail correction to potential energy per particle beyond $r_c$.
        * `[fn] particle_potential_and_virial` : $O(N^2)$ single-pass calculation of per-particle energies and total virial with optional shift and tail corrections.
        * `[fn] particle_i_energy` : $O(N)$ interaction energy of particle `i` at a candidate position for MC trial moves.
      * `pressure.rs`
        * `[fn] tail_pressure` : Analytical isotropic tail correction to pressure beyond $r_c$.
        * `[fn] pressure` / `[fn] py_pressure` : Computes reduced pressure $P^* = (N T^* + W^*/3)/V^*$ (exposed to Python as `pressure`).
    * `simulations/`
      * `mod.rs`
        * `[enum] SimMethod` : Sampling algorithm enum (`Mc`, `Hmc`) exposed via PyO3.
        * `[struct] ReducedParams` : `FromPyObject` adapter extracting reduced parameters from Python `SimulationParameters`.
        * `[struct] SimulationResult` : PyO3 result struct (`n_frames`, `n_particles`, `potential_energies`, `virials`, `acceptance_ratio`, `max_disp`, `step_size`) with `[fn] trajectory_bytes` getter and `[fn] __repr__`.
        * `[fn] run_simulation` : PyO3 simulation entrypoint dispatching `SimMethod::Mc` to `mc::run_mc` and `SimMethod::Hmc` to `hmc::run_hmc`.
      * `mc.rs`
        * `[fn] progress_bar` : Formats a fixed-width Unicode progress bar for `stderr`.
        * `[fn] mc_move` : Performs one single-particle NVT Metropolis displacement attempt with PBC wrapping and overlap rejection.
        * `[fn] tune_max_disp` : Calibrates `max_disp` on a scratch copy (up to 500 sweeps) to target an acceptance ratio in `[0.30, 0.50]`.
        * `[fn] run_mc` : Executes NVT MC (input validation, optional tuning, equilibration sweeps, and production sweeps with `n_sample` logging).
      * `hmc.rs`
        * `[stub] run_hmc` : Unimplemented HMC runner returning `Err("HMC simulation is not yet implemented")`.

* **`lj_hmc/`** *(legacy/stale artifact directory; active builds target `lj_sim/`)*
  * `_core.pyi` : Type stub file still targeted by `tools/gen_stubs.py` (`OUTPUT_PATH`), holding docstrings introspected from `lj_sim._core`.

* **`lj_sim/`** *(active Python package for the compiled Rust extension)*
  * `__init__.py` : Wraps `_core.run_simulation` to unpack `trajectory_bytes` into a `(M, N, 3)` NumPy `NDArray[np.float64]` on `[class] SimulationResult`, and re-exports `SimMethod` and `pressure`.
  * `_core.pyi` : Type stubs for `lj_sim._core`.

* **`modules/`**
  * `analytics/`
    * `__init__.py` : Re-exports `animate_chained_runs`, `compute_cv_per_atom`, `get_latest_experiment`, `load_final_positions`, `neighbor_counts`, and `running_mean`.
    * `loaders.py`
      * `[fn] get_latest_experiment` : Returns the most recently modified `experiment*.hdf5` file in a directory.
      * `[fn] load_final_positions` : Loads the final `(N, 3)` coordinates from `positions/trajectory[-1]` (with `positions/final` fallback).
    * `plotting.py`
      * `[fn] _draw_box_edges` : Draws the 12 edges of a cubic periodic box onto a 3D Matplotlib `Axes3D`.
      * `[fn] animate_chained_runs` : Renders a side-by-side 3D coordination animation and live potential-energy trace across chained runs.
    * `statistics.py`
      * `[fn] running_mean` : Computes the cumulative running average of a 1D series.
    * `structure.py`
      * `[fn] neighbor_counts` : Counts nearest neighbors within `r_shell` under periodic boundary conditions.
    * `thermodynamics.py`
      * `[fn] compute_cv_per_atom` : Computes $C_V / (N k_B)$ in NVT from reduced potential energy fluctuations.
  * `experiments.py`
      * `[fn] _git` / `[fn] _write_with_units` / `[fn] _read_values` / `[fn] _format_run_id` / `[fn] _resolve_run_group` / `[fn] _init_stage_group` : Internal git metadata, unit-attribute, and HDF5 stage-group helpers.
      * `[fn] _write_parameters` / `[fn] _write_provenance` / `[fn] _write_dataset` : Internal helpers that write parameter groups, runtime/git provenance, and datasets to an HDF5 group.
      * `[fn] create_experiment` : Creates a new schema-v3 HDF5 file and initializes `runs/run_000`.
      * `[fn] prepare_continuation` : Validates continuation invariants against a parent stage and initializes the next `runs/run_XXX` from `positions/final`.
      * `[fn] save_results` : Writes `positions/final`, `observables/potential_energy`, `observables/virial`, and `results` attributes.
      * `[fn] list_runs` / `[fn] load_parameters` / `[fn] read_dataset` : Read utilities for enumerating stages, rebuilding/verifying `SimulationParameters`, and loading datasets.
  * `system_init/`
    * `__init__.py` : Empty package marker.
    * `lattice.py`
      * `[fn] fcc` : Generates an $(N, 3)$ FCC lattice in `[0, l_box_red)` with optional uniform random `jiggle`.
    * `parameters.py`
      * `[fn] _fcc_cells_floor` / `[fn] _to_python` / `[fn] _close` : Private FCC cell-count and HDF5 verification helpers.
      * `[class] SIInput` : Frozen dataclass validating simulation inputs in SI units.
      * `[class] SimulationParameters` : Immutable parameter container with derived `*_red`/`*_SI` properties, `rng(stream)`, `fingerprint`, `summary`/`print_parameters`, `to_dict`/`from_dict`/`metadata`, and `convert_*_to_red` / `convert_*_to_SI` unit converters.
      * `[fn] celsius_to_kelvin` / `[fn] kelvin_to_celsius` : Temperature offset conversion helpers.

* **`tools/`**
  * `gen_stubs.py`
    * `[fn] _format_docstring` / `[fn] _emit_class` / `[fn] _emit_function` / `[fn] generate_stubs` : Introspects `lj_sim._core` via `inspect` and writes `.pyi` stubs to `lj_hmc/_core.pyi`.

## 3. Planned (Roadmap & To-Do)

- **Analysis**
  - Statistics
    - [~] `[fn] g(r)` : Pair distribution function from trajectory snapshots.
  - Thermodynamics & Structure
    - [ ] `[fn] C_v / T / p` : Ensemble averages and fluctuation heat capacities.
    - [ ] `[fn] pressure_components` : Decompose total pressure into kinetic ($p_{\text{kin}}$), pairwise virial ($p_{\text{vir}}$), and long-range tail ($p_{\text{corr}}$) contributions across production frames.
  - Plotting
    - [~] `[fn] timelapse_animation` : Synchronized 3D trajectory + observable animation.
  - Recreation of "Lab MD Argon"
    - [ ] "One Run" recreation
    - [ ] Analytics validation against Argon tables
- **Kernel**
  - Observables & Interactions
    - [x] Change from saving single positions (init / final) to saving trajectories
      - [x] Update docs
      - [x] Update `experiments.py` to accommodate trajectories
    - [x] Verify that pressure is calculated using virial, kinetic ($N T^* / V^*$), and long-distance tail correction (`pressure.rs` + `potential.rs`)
    - [ ] Move squareing of r_c and r outside of loops. 
      - [ ] Currently: Most functions that need r^2 or r_c^2 calculates them theirselves.
      - [ ] Proposed: Since we rarely need r or r_c it would pay off to remove that calculation from the funcs that gets called in the main loops.
  - Method
    - NPT Monte Carlo
      - [ ] `[fn] mc_volume_move` : Execute an isotropic trial volume move ($V \rightarrow V + \Delta V$) with coordinate rescaling and NPT Metropolis acceptance in `engine/src/simulations/mc.rs`.
    - HMC
- **Front End & Tooling**
  - Workflow & Orchestration
    - [ ] [fn] fix_step_size_units_attr : Write "sigma" for SimMethod.Mc and "tau" for SimMethod.Hmc in experiments.save_results (currently hardcoded to "tau").
    - `modules/analytics/`
      - [~] Refactor `analyze.py` into reusable functions and classes (`loaders`, `plotting`, `stats`, `thermo`)
    - `modules/system_init/parameters.py`
      - [ ] `[class] ReducedInput` : Dimensionless input dataclass analogous to `SIInput`
        - [ ] Update Section 1.1 (`SimulationParameters` initialization)
    - `modules/experiments.py`
      - [x] Rename to `experiments.py` and flatten module
      - [x] Update docs
      - [ ] Add HDF5 compression (`lzf` / `gzip`) for `positions/trajectory` datasets
  - Maintenance & Verification
