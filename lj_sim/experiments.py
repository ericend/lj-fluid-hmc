# experiments.py
"""
HDF5 storage for single- and multi-stage Lennard-Jones experiments.

Each experiment lives in one HDF5 file containing sequential, write-once run
subgroups (``runs/run_000``, ``runs/run_001``, ...).
Every stage stores its own validated parameters, units, provenance,
 initial/final coordinates, and observable time series so completed stages
  are never mutated.

File layout
-----------
::

    experiment.hdf5
    ├── attrs: schema_version, created_utc
    └── runs/
        ├── run_000/
        │   ├── attrs: summary, parent_run
        │   ├── inputs/          attrs: `SIInput` fields + `<name>_units`
        │   ├── derived/         attrs: scales & reduced values + `<name>_units`
        │   ├── metadata/        attrs: schema version, fingerprint, constants
        │   ├── units/           attrs: unit string for every parameter key
        │   ├── provenance/      attrs: timestamp, git commit, versions, argv
        │   ├── positions/
        │   │   ├── initial      (N, 3) float64  [units = "sigma"]
        │   │   └── trajectory   (M, N, 3) float64  [units = "sigma"]
        │   ├── observables/
        │   │   ├── potential_energy  (M,) float64  [units = "epsilon"]
        │   │   └── virial            (M,) float64  [units = "epsilon"]
        │   └── results/         attrs: method, acceptance_ratio, final_step_size
        └── run_001/
            └── ... (chained from run_000/positions/trajectory[-1])
"""

from __future__ import annotations

import math
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from .system.lattice import fcc
from .system.parameters import UNITS, SimulationParameters

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    from . import SimMethod, SimulationResult

# Layout version of the HDF5 file itself (not `PARAMETERS_SCHEMA_VERSION`).
# 2: added `<name>_units` attributes next to each value.
# 3: hierarchical `runs/run_XXX` experiment layout with stage continuation.
# 4: store `positions/trajectory` (M, N, 3) instead of `positions/final`.
FILE_SCHEMA_VERSION = 4

_UNITS_SUFFIX = "_units"
_METADATA_UNITS = {"K_B": "J/K", "N_A": "1/mol"}
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"

_REPO_DIR = Path(__file__).resolve().parent.parent

# Fields that must remain identical when continuing a trajectory into a new run.
_CONTINUATION_INVARIANTS: tuple[tuple[str, str], ...] = (
    ("n_particles", "n_particles"),
    ("density_SI", "mass_density"),
    ("sigma_SI", "sigma"),
    ("epsilon_SI", "epsilon"),
    ("molar_mass_SI", "molar_mass"),
)


def _git(*args: str) -> str | None:
    """Run a git command in the repository; None if git or the repo is missing."""
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=True,
            cwd=_REPO_DIR,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _write_with_units(
    group: h5py.Group, values: Mapping[str, object], units: Mapping[str, str]
) -> None:
    """Write ``values`` as attributes, each followed by ``<key>_units``."""
    group.attrs.update(values)
    for key in values:
        unit = units.get(key, "-")
        if unit != "-":
            group.attrs[f"{key}{_UNITS_SUFFIX}"] = unit


def _read_values(attrs: Mapping[str, object]) -> dict[str, object]:
    """Attributes without the ``<name>_units`` ones, as `from_dict` expects."""
    return {k: v for k, v in attrs.items() if not k.endswith(_UNITS_SUFFIX)}


def _format_run_id(index: int) -> str:
    return f"run_{index:03d}"


def _resolve_run_group(f: h5py.File, run_id: str | None) -> h5py.Group:
    """Return the requested ``runs/<run_id>`` group (defaults to the latest run)."""
    if "runs" not in f:
        if run_id is None and "inputs" in f:
            return f
        raise KeyError("File does not contain a 'runs' group.")

    runs_grp = f["runs"]
    existing = sorted(runs_grp.keys())
    if not existing:
        raise ValueError("No runs found inside 'runs/'.")

    target = existing[-1] if run_id is None else run_id
    if target not in runs_grp:
        raise KeyError(f"Run {target!r} not found (available: {existing}).")
    return runs_grp[target]


def _write_parameters(group: h5py.Group, params: SimulationParameters) -> None:
    """Write a run's parameters into ``group`` (a file or any subgroup)."""
    if "inputs" in group:
        raise ValueError(f"{group.name!r} already contains run parameters.")
    inputs, derived = params.to_dict()
    _write_with_units(group.create_group("inputs"), inputs, UNITS)
    _write_with_units(group.create_group("derived"), derived, UNITS)
    _write_with_units(
        group.create_group("metadata"), params.metadata(), _METADATA_UNITS
    )
    group.create_group("units").attrs.update(UNITS)
    group.attrs["summary"] = params.summary()


def _write_provenance(group: h5py.Group, started: datetime | None = None) -> None:
    """Record where and when a stage was executed, in a ``provenance`` subgroup."""
    started = started or datetime.now(UTC)
    commit = _git("rev-parse", "HEAD")
    porcelain = _git(
        "status", "--porcelain"
    )  # porcelain outputs an easy to parse version of status
    if commit is None or porcelain is None:
        dirty = "unknown"
    else:
        dirty = "true" if porcelain else "false"
    group.create_group("provenance").attrs.update(
        {
            "started_utc": started.astimezone(UTC).isoformat(),
            "git_commit": commit or "unknown",
            "git_dirty": dirty,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "h5py": package_version("h5py"),
            "platform": platform.platform(),
            "argv": " ".join(sys.argv),
        }
    )


def _write_dataset(
    group: h5py.Group,
    name: str,
    data: npt.ArrayLike,
    **attrs: object,
) -> h5py.Dataset:
    """Create dataset ``name`` in ``group`` with ``data`` and optional attributes."""
    if name in group:
        raise ValueError(f"{name!r} already exists in {group.name!r}.")
    dataset = group.create_dataset(name, data=data)
    for key, value in attrs.items():
        dataset.attrs[key] = value
    return dataset


def _init_stage_group(
    runs_grp: h5py.Group,
    run_id: str,
    params: SimulationParameters,
    initial_positions: npt.ArrayLike,
    *,
    parent_run: str,
    started: datetime,
) -> None:
    stage = runs_grp.create_group(run_id)
    stage.attrs["parent_run"] = parent_run
    _write_parameters(stage, params)
    _write_provenance(stage, started=started)
    _write_dataset(
        stage,
        "positions/initial",
        np.asarray(initial_positions, dtype=np.float64),
        units="sigma",
    )


def create_experiment(
    path: str | Path,
    params: SimulationParameters,
    initial_positions: npt.ArrayLike,
    *,
    timestamp: bool = False,
) -> tuple[Path, str]:
    """
    Create a new HDF5 experiment file and initialize ``run_000``.

    Returns ``(resolved_path, "run_000")``.
    """
    now = datetime.now().astimezone()
    path = Path(path)
    if timestamp:
        stamp = now.strftime(TIMESTAMP_FORMAT)
        path = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    if path.exists():
        raise FileExistsError(f"{path} already exists; refusing to overwrite.")

    run_id = _format_run_id(0)
    with h5py.File(path, "x") as f:
        f.attrs["schema_version"] = FILE_SCHEMA_VERSION
        f.attrs["created_utc"] = now.astimezone(UTC).isoformat()
        runs_grp = f.create_group("runs")
        _init_stage_group(
            runs_grp,
            run_id,
            params,
            initial_positions,
            parent_run="",
            started=now,
        )
    return path, run_id


def prepare_continuation(
    path: str | Path,
    params: SimulationParameters,
    *,
    parent_run: str | None = None,
) -> tuple[str, npt.NDArray[np.float64]]:
    """
    Create the next ``run_XXX`` stage chained from an earlier stage's final positions.

    Validates that the parent stage has completed (``positions/final`` exists),
    that box size and substance properties match, and that ``params.jiggle == 0.0``.

    Returns ``(new_run_id, initial_positions)``.
    """
    if params.jiggle != 0.0:
        raise ValueError(
            f"Continued runs must set jiggle=0.0 (got {params.jiggle}); "
            "positions come from the parent run, not a fresh lattice."
        )

    now = datetime.now().astimezone()
    with h5py.File(path, "r+") as f:
        runs_grp = f["runs"]
        existing = sorted(runs_grp.keys())
        if not existing:
            raise ValueError("Cannot continue an experiment with no existing runs.")

        source_id = existing[-1] if parent_run is None else parent_run
        if source_id not in runs_grp:
            raise KeyError(f"Parent run {source_id!r} does not exist.")

        source_grp = runs_grp[source_id]
        if "positions/trajectory" in source_grp:
            positions = np.array(
                source_grp["positions/trajectory"][-1], dtype=np.float64
            )
        elif "positions/final" in source_grp:
            positions = np.array(source_grp["positions/final"][()], dtype=np.float64)
        else:
            raise RuntimeError(
                f"Parent run {source_id!r} has no 'positions/trajectory' or "
                "'positions/final'; save its results before starting a continuation."
            )

        parent_params = SimulationParameters.from_dict(
            _read_values(source_grp["inputs"].attrs),
            _read_values(source_grp["derived"].attrs),
            _read_values(source_grp["metadata"].attrs),
        )

        for prop, label in _CONTINUATION_INVARIANTS:
            old_val = getattr(parent_params, prop)
            new_val = getattr(params, prop)
            if not math.isclose(old_val, new_val, rel_tol=1e-12):
                raise ValueError(
                    f"Continuation mismatch on {label!r}: parent {source_id} had "
                    f"{old_val!r}, new run has {new_val!r}."
                )

        next_index = max(int(name.split("_")[1]) for name in existing) + 1
        new_run_id = _format_run_id(next_index)

        _init_stage_group(
            runs_grp,
            new_run_id,
            params,
            positions,
            parent_run=source_id,
            started=now,
        )

    return new_run_id, positions


def save_results(
    path: str | Path,
    run_id: str,
    method: object,
    results: Any,  # noqa: ANN401
) -> None:
    """
    Write trajectory, observable series, and summary metrics to ``run_id``.

    Refuses to overwrite if ``positions/trajectory`` or ``results`` already exists.
    """
    method_name = getattr(method, "name", str(method))
    step_unit = "sigma" if method_name.lower() == "mc" else "tau"

    with h5py.File(path, "r+") as f:
        stage = _resolve_run_group(f, run_id)
        if (
            "results" in stage
            or "positions/trajectory" in stage
            or "positions/final" in stage
        ):
            raise ValueError(f"Results have already been saved for {run_id!r}.")

        _write_dataset(
            stage,
            "positions/trajectory",
            np.asarray(results.trajectory, dtype=np.float64),
            units="sigma",
        )
        _write_dataset(
            stage,
            "observables/potential_energy",
            np.asarray(results.potential_energies, dtype=np.float64),
            units="epsilon",
        )
        _write_dataset(
            stage,
            "observables/virial",
            np.asarray(results.virials, dtype=np.float64),
            units="epsilon",
        )

        res_grp = stage.create_group("results")
        res_grp.attrs["method"] = method_name
        res_grp.attrs["acceptance_ratio"] = float(results.acceptance_ratio)
        res_grp.attrs["final_step_size"] = float(results.step_size)
        res_grp.attrs[f"final_step_size{_UNITS_SUFFIX}"] = step_unit


def list_runs(path: str | Path) -> list[str]:
    """Return the sorted list of stage IDs (e.g. ``['run_000', 'run_001']``)."""
    with h5py.File(path, "r") as f:
        if "runs" not in f:
            return []
        return sorted(f["runs"].keys())


def load_parameters(
    path: str | Path, run_id: str | None = None
) -> SimulationParameters:
    """
    Rebuild and verify `SimulationParameters` for ``run_id`` (defaults to latest run).
    """
    with h5py.File(path, "r") as f:
        stage = _resolve_run_group(f, run_id)
        return SimulationParameters.from_dict(
            _read_values(stage["inputs"].attrs),
            _read_values(stage["derived"].attrs),
            _read_values(stage["metadata"].attrs),
        )


def read_dataset(
    path: str | Path, name: str, run_id: str | None = None
) -> npt.NDArray[np.float64]:
    """Read dataset ``name`` from ``runs/<run_id>`` (defaults to latest run) into memory.

    Available datasets inside ``runs/<run_id>/`` (``FILE_SCHEMA_VERSION = 4``):
    - ``"positions/initial"``: Initial coordinates, shape ``(N, 3)``, ``float64`` [units: ``"sigma"``]
    - ``"positions/trajectory"``: Sampled production coordinates, shape ``(M, N, 3)``, ``float64`` [units: ``"sigma"``]
    - ``"observables/potential_energy"``: Potential energy series, shape ``(M,)``, ``float64`` [units: ``"epsilon"``]
    - ``"observables/virial"``: Virial series, shape ``(M,)``, ``float64`` [units: ``"epsilon"``]

    Note:
        Parameters, units, provenance, and summary metrics (``inputs/``, ``derived/``,
        ``metadata/``, ``units/``, ``provenance/``, ``results/``) are stored as HDF5
        group attributes rather than datasets; use :func:`load_parameters` or inspect
        ``f[f"runs/{run_id}/results"].attrs`` to read them.

    Args:
        path: Path to the experiment HDF5 file.
        name: Relative dataset path within the run stage (e.g.
            ``"observables/potential_energy"`` or ``"positions/final"``).
        run_id: Stage group name inside ``runs/`` (e.g. ``"run_000"``). If ``None``,
            resolves to the latest sorted stage via :func:`_resolve_run_group`.

    Returns:
        NumPy ``float64`` array containing the dataset loaded into memory.

    Raises:
        KeyError: If ``run_id`` or ``name`` does not exist, or if ``name`` points to
            an attribute-only group rather than a dataset.
    """
    with h5py.File(path, "r") as f:
        stage = _resolve_run_group(f, run_id)
        if name not in stage or not isinstance(stage[name], h5py.Dataset):
            available: list[str] = []
            stage.visititems(
                lambda k, obj: (
                    available.append(k) if isinstance(obj, h5py.Dataset) else None
                )
            )
            raise KeyError(
                f"{name!r} is not a dataset in {stage.name!r} "
                f"(available datasets: {available})."
            )
        return np.asarray(stage[name][()], dtype=np.float64)


def run_continuation(
    path: str | Path,
    params: SimulationParameters,
    method: SimMethod | None = None,
    *,
    parent_run: str | None = None,
    shifted: bool = False,
    tail_correction: bool = True,
    progress: bool = True,
) -> tuple[str, SimulationResult]:
    """Prepare the next stage, run the simulation, and save its results."""
    from . import SimMethod as _SimMethod
    from . import run_simulation

    active_method = _SimMethod.Mc if method is None else method
    run_id, start_positions = prepare_continuation(path, params, parent_run=parent_run)
    try:
        res = run_simulation(
            active_method,
            start_positions,
            params,
            shifted=shifted,
            tail_correction=tail_correction,
            progress=progress,
        )
    except Exception:
        with h5py.File(path, "r+") as f:
            runs_grp = f.get("runs")
            if isinstance(runs_grp, h5py.Group) and run_id in runs_grp:
                stage = runs_grp[run_id]
                if isinstance(stage, h5py.Group) and "results" not in stage:
                    del runs_grp[run_id]
        raise

    save_results(path, run_id, active_method, res)
    return run_id, res


class Experiment:
    """Thin stateful handle to an HDF5 experiment file and its sequential stages."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def __repr__(self) -> str:
        return f"Experiment({self.path!s})"

    @classmethod
    def create(
        cls,
        path: str | Path,
        params: SimulationParameters,
        initial_positions: npt.ArrayLike | None = None,
        *,
        timestamp: bool = False,
    ) -> Experiment:
        """Create a new HDF5 experiment and initialize ``run_000``.

        If ``initial_positions`` is omitted, positions are generated with :func:`fcc`.
        """
        positions = fcc(params) if initial_positions is None else initial_positions
        resolved_path, _ = create_experiment(
            path, params, positions, timestamp=timestamp
        )
        return cls(resolved_path)

    @classmethod
    def open(cls, path: str | Path) -> Experiment:
        """Attach to an existing HDF5 experiment file."""
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Experiment file does not exist: {resolved}")
        return cls(resolved)

    @property
    def runs(self) -> list[str]:
        """Sorted list of stage IDs in this experiment."""
        return list_runs(self.path)

    @property
    def latest_run(self) -> str:
        """ID of the most recent stage in this experiment."""
        runs = self.runs
        if not runs:
            raise ValueError(f"No runs found in {self.path}.")
        return runs[-1]

    @property
    def initial_positions(self) -> npt.NDArray[np.float64]:
        """Initial coordinates stored on the first stage (``run_000``)."""
        return self.read_dataset("positions/initial", run_id=self.runs[0])

    def save(
        self,
        run_id: str,
        method: SimMethod,
        results: SimulationResult,
    ) -> None:
        """Save simulation results for ``run_id``."""
        save_results(self.path, run_id, method, results)

    def prepare_continuation(
        self,
        params: SimulationParameters,
        *,
        parent_run: str | None = None,
    ) -> tuple[str, npt.NDArray[np.float64]]:
        """Initialize the next ``run_XXX`` stage without running it yet."""
        return prepare_continuation(self.path, params, parent_run=parent_run)

    def continue_with(
        self,
        params: SimulationParameters,
        method: SimMethod | None = None,
        *,
        parent_run: str | None = None,
        shifted: bool = False,
        tail_correction: bool = True,
        progress: bool = True,
    ) -> tuple[str, SimulationResult]:
        """Prepare, run, and save a continuation stage."""
        return run_continuation(
            self.path,
            params,
            method=method,
            parent_run=parent_run,
            shifted=shifted,
            tail_correction=tail_correction,
            progress=progress,
        )

    def load_parameters(self, run_id: str | None = None) -> SimulationParameters:
        """Rebuild and verify ``SimulationParameters`` for ``run_id`` (defaults to latest)."""
        return load_parameters(self.path, run_id=run_id)

    def read_dataset(
        self, name: str, run_id: str | None = None
    ) -> npt.NDArray[np.float64]:
        """Read dataset ``name`` from ``run_id`` (defaults to latest)."""
        return read_dataset(self.path, name=name, run_id=run_id)
