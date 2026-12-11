# experiments.py
"""
HDF5 storage for single- and multi-stage Lennard-Jones experiments.

Each experiment lives in one HDF5 file containing sequential, write-once run
subgroups. A run is named ``run_000``, ``run_001``, ... unless a custom name
such as ``"Liquid phase"`` is given. Creation order is stored in each run's
``index`` attribute, so names do not need to sort chronologically.
Every stage stores its own validated parameters, units, provenance,
initial/final coordinates, and observable time series so completed stages
are never mutated.

File layout
-----------
::

    experiment.hdf5
    ├── attrs: schema_version, created_utc
    └── runs/
        ├── <name or run_000>/
        │   ├── attrs: summary, parent_run, index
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
        └── <name or run_001>/
            └── ... (chained from the parent run's positions/trajectory[-1])
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from .system.parameters import UNITS, SimulationParameters

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    from . import SimMethod, SimulationResult

_UNITS_SUFFIX = "_units"
_METADATA_UNITS = {"K_B": "J/K", "N_A": "1/mol"}
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"
_RUN_PATTERN = re.compile(r"run_(\d+)$")

# Fields that must remain identical when continuing a trajectory into a new run.
_CONTINUATION_INVARIANTS: tuple[tuple[str, str], ...] = (
    ("n_particles", "n_particles"),
    ("density_SI", "mass_density"),
    ("sigma_SI", "sigma"),
    ("epsilon_SI", "epsilon"),
    ("molar_mass_SI", "molar_mass"),
)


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


def _run_index(runs_grp: h5py.Group, run_id: str) -> int:
    """Creation order of a run: stored index, or parsed from 'run_NNN' (old files)."""
    attrs = runs_grp[run_id].attrs
    if "index" in attrs:
        return int(attrs["index"])
    match = _RUN_PATTERN.match(run_id)
    if match is None:
        raise ValueError(f"Run {run_id!r} has no 'index' attribute.")
    return int(match.group(1))


def _ordered_run_ids(runs_grp: h5py.Group) -> list[str]:
    """Run ids in creation order (not alphabetical)."""
    return sorted(runs_grp.keys(), key=lambda k: _run_index(runs_grp, k))


def _new_run_id(runs_grp: h5py.Group, name: str | None) -> tuple[str, int]:
    """Return ``(run_id, index)`` for the next run: ``run_NNN`` unless ``name`` is given."""
    index = max((_run_index(runs_grp, k) for k in runs_grp), default=-1) + 1
    if name is None:
        run_id = _format_run_id(index)
    else:
        run_id = name.strip()
        if not run_id or "/" in run_id or run_id in {".", ".."}:
            raise ValueError(f"Invalid run name {name!r}: must be non-empty, no '/'.")
    if run_id in runs_grp:
        raise ValueError(f"Run {run_id!r} already exists.")
    return run_id, index


def _resolve_run_group(f: h5py.File, run_id: str | None) -> h5py.Group:
    """Return the requested ``runs/<run_id>`` group (defaults to the latest run)."""
    if "runs" not in f:
        if run_id is None and "inputs" in f:
            return f
        raise KeyError("File does not contain a 'runs' group.")

    runs_grp = f["runs"]
    existing = _ordered_run_ids(runs_grp)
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
    index: int,
) -> None:
    stage = runs_grp.create_group(run_id)
    stage.attrs["parent_run"] = parent_run
    stage.attrs["index"] = index
    _write_parameters(stage, params)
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
    timestamp: bool = True,
    name: str | None = None,
) -> tuple[Path, str]:
    """
    Create a new HDF5 experiment file and initialize its first run.

    The first run is called ``run_000`` unless ``name`` is given.

    Returns ``(resolved_path, run_id)``.
    """
    now = datetime.now().astimezone()
    path = Path(path)
    if timestamp:
        stamp = now.strftime(TIMESTAMP_FORMAT)
        path = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    if path.exists():
        raise FileExistsError(f"{path} already exists; refusing to overwrite.")

    with h5py.File(path, "x") as f:
        f.attrs["created_utc"] = now.astimezone(UTC).isoformat()
        runs_grp = f.create_group("runs")
        run_id, index = _new_run_id(runs_grp, name)
        _init_stage_group(
            runs_grp, run_id, params, initial_positions, parent_run="", index=index
        )
    return path, run_id


def prepare_continuation(
    path: str | Path,
    params: SimulationParameters,
    *,
    parent_run: str | None = None,
    name: str | None = None,
) -> tuple[str, npt.NDArray[np.float64]]:
    """
    Create the next run chained from an earlier stage's final positions.

    The new run is called ``run_NNN`` (next free number) unless ``name`` is given.
    Validates that the parent stage has saved positions, that substance
    properties match, and that ``params.jiggle == 0.0``. ``parent_run``
    defaults to the most recently created run.

    Returns ``(new_run_id, initial_positions)``.
    """
    if params.jiggle != 0.0:
        raise ValueError(
            f"Continued runs must set jiggle=0.0 (got {params.jiggle}); "
            "positions come from the parent run, not a fresh lattice."
        )

    with h5py.File(path, "r+") as f:
        runs_grp = f["runs"]
        existing = _ordered_run_ids(runs_grp)
        if not existing:
            raise ValueError("Cannot continue an experiment with no existing runs.")

        source_id = existing[-1] if parent_run is None else parent_run
        if source_id not in runs_grp:
            raise KeyError(
                f"Parent run {source_id!r} does not exist (available: {existing})."
            )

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

        if parent_params.has_si != params.has_si:
            raise ValueError(
                "Continuation cannot mix SI and reduced-unit parameter inputs."
            )

        if parent_params.has_si:
            invariants = _CONTINUATION_INVARIANTS
        else:
            invariants = (
                ("n_particles", "n_particles"),
                ("density_red", "density"),
            )

        for prop, label in invariants:
            old_val = getattr(parent_params, prop)
            new_val = getattr(params, prop)
            if not math.isclose(old_val, new_val, rel_tol=1e-12):
                raise ValueError(
                    f"Continuation mismatch on {label!r}: parent {source_id} had "
                    f"{old_val!r}, new run has {new_val!r}."
                )

        new_run_id, index = _new_run_id(runs_grp, name)

        _init_stage_group(
            runs_grp,
            new_run_id,
            params,
            positions,
            parent_run=source_id,
            index=index,
        )

    return new_run_id, positions


def save_results(
    path: str | Path,
    run_id: str,
    method: object,
    results: SimulationResult,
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
    """Return run IDs in creation order (e.g. ``['run_000', 'Liquid phase']``)."""
    with h5py.File(path, "r") as f:
        if "runs" not in f:
            return []
        return _ordered_run_ids(f["runs"])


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

    Available datasets inside ``runs/<run_id>/``:
    - ``"positions/initial"``: Initial coordinates, shape ``(N, 3)``, ``float64`` [units: ``"sigma"``]
    - ``"positions/trajectory"``: Sampled production coordinates, shape ``(M, N, 3)``, ``float64`` [units: ``"sigma"``]
    - ``"observables/potential_energy"``: Potential energy series, shape ``(M,)``, ``float64`` [units: ``"epsilon"``]
    - ``"observables/virial"``: Virial series, shape ``(M,)``, ``float64`` [units: ``"epsilon"``]

    Note:
        Parameters, units, and summary metrics (``inputs/``, ``derived/``,
        ``metadata/``, ``units/``, ``results/``) are stored as HDF5
        group attributes rather than datasets; use :func:`load_parameters` or inspect
        ``f[f"runs/{run_id}/results"].attrs`` to read them.

    Args:
        path: Path to the experiment HDF5 file.
        name: Relative dataset path within the run stage (e.g.
            ``"observables/potential_energy"`` or ``"positions/final"``).
        run_id: Stage group name inside ``runs/`` (e.g. ``"run_000"`` or a custom
            name such as ``"Liquid phase"``). If ``None``, resolves to the most
            recently created stage via :func:`_resolve_run_group`.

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
    name: str | None = None,
    shifted: bool = False,
    tail_correction: bool = True,
    progress: bool = True,
) -> tuple[str, SimulationResult]:
    """Prepare the next stage, run the simulation, and save its results."""
    from . import SimMethod as _SimMethod
    from . import run_simulation

    active_method = _SimMethod.Mc if method is None else method
    run_id, start_positions = prepare_continuation(
        path, params, parent_run=parent_run, name=name
    )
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
        initial_positions: npt.ArrayLike,
        *,
        timestamp: bool = True,
        name: str | None = None,
    ) -> Experiment:
        """Create a new HDF5 experiment and initialize its first run (``run_000`` or ``name``)."""
        resolved_path, _ = create_experiment(
            path, params, initial_positions, timestamp=timestamp, name=name
        )
        return cls(resolved_path)

    @classmethod
    def open(cls, path: str | Path) -> Experiment:
        """Attach to an existing HDF5 experiment file."""
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Experiment file does not exist: {resolved}")
        return cls(resolved)

    def run_MC(
        self,
        run_parameters: SimulationParameters | None = None,
        chain: bool = False,
        parent_run: str | None = None,
        *,
        name: str | None = None,
        shifted: bool = False,
        tail_correction: bool = True,
        progress: bool = True,
    ) -> tuple[str, SimulationResult] | SimulationResult:
        """
        Run MC in the latest stage or continue from a completed (parent) stage.

        ``name`` is only used when ``chain=True`` (it names the new run).
        """
        from . import SimMethod, run_continuation, run_simulation

        run_ids = list_runs(self.path)
        if not run_ids:
            raise ValueError(
                f"No runs found in experiment: {self.path}. "
                "Did you forget to create the experiment first?"
            )

        run_id = parent_run if chain and parent_run is not None else run_ids[-1]
        params = (
            run_parameters
            if run_parameters is not None
            else load_parameters(self.path, run_id=run_id)
        )
        method = SimMethod.Mc

        if chain:
            return run_continuation(
                self.path,
                params,
                method=method,
                parent_run=run_id,
                name=name,
                shifted=shifted,
                tail_correction=tail_correction,
                progress=progress,
            )

        positions = read_dataset(self.path, "positions/initial", run_id=run_id)
        results = run_simulation(
            method=method,
            positions=positions,
            params=params,
            shifted=shifted,
            tail_correction=tail_correction,
            progress=progress,
        )
        save_results(self.path, run_id, method, results)
        return results

    def run_continuation(
        self,
        params: SimulationParameters,
        method: SimMethod | None = None,
        *,
        parent_run: str | None = None,
        name: str | None = None,
        shifted: bool = False,
        tail_correction: bool = True,
        progress: bool = True,
    ) -> tuple[str, SimulationResult]:
        """
        Run the next stage, starting from the final positions of ``parent_run``.

        ``parent_run`` defaults to the most recently created run. The new run is
        called ``run_NNN`` unless ``name`` is given.
        Returns ``(new_run_id, result)``.
        """
        # Inside a method, this name refers to the module-level function.
        return run_continuation(
            self.path,
            params,
            method=method,
            parent_run=parent_run,
            name=name,
            shifted=shifted,
            tail_correction=tail_correction,
            progress=progress,
        )

    def save(
        self,
        run_id: str,
        method: SimMethod,
        results: SimulationResult,
    ) -> None:
        """Save simulation results for ``run_id``."""
        save_results(self.path, run_id, method, results)

    def load_parameters(self, run_id: str | None = None) -> SimulationParameters:
        """Rebuild and verify ``SimulationParameters`` for ``run_id`` (defaults to latest)."""
        return load_parameters(self.path, run_id=run_id)

    def read_dataset(
        self, name: str, run_id: str | None = None
    ) -> npt.NDArray[np.float64]:
        """Read dataset ``name`` from ``run_id`` (defaults to latest)."""
        return read_dataset(self.path, name=name, run_id=run_id)

    def print_parameters(
        self,
        run_id: str | None = None,
        *,
        save_to: str | Path | None = None,
    ) -> str:
        """Print parameters for a run and optionally save the report to a text file."""
        report = self.load_parameters(run_id).summary()
        print(report)

        if save_to is not None:
            Path(save_to).write_text(report + "\n", encoding="utf-8")

        return report
