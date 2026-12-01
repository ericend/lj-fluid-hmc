# save_run.py
"""
HDF5 storage of simulation runs.

``parameters.py`` defines a run's parameters; this module stores and loads them. It
keeps all file handling (creating the file, provenance, datasets, reloading) in
one place so scripts don't repeat the same boilerplate.

File layout
-----------
::

    run.hdf5
    ├── attrs: schema_version, summary
    ├── inputs/      attrs: the `SIInput` fields (SI units, resolved seed)
    ├── derived/     attrs: unit scales and reduced values
    ├── metadata/    attrs: parameters schema version, fingerprint, constants
    ├── units/       attrs: unit of every key in inputs/ and derived/

Every value in inputs/, derived/ and metadata/ that has a unit is followed by
an attribute ``<name>_units`` (e.g. ``temperature`` = 90, ``temperature_units``
= "K"), so the unit shows next to the value in HDF5 viewers. Dimensionless
values (counts, seed, lattice) have no such attribute.

    ├── provenance/  attrs: timestamp, git commit, library versions, ...
    └── <datasets>   e.g. positions/initial

Examples
--------
>>> params = SimulationParameters(SIInput(seed=42))  # doctest: +SKIP
>>> create_run_file("run.hdf5", params,  # doctest: +SKIP
...                 datasets={"positions/initial": positions}, timestamp=True)
>>> same = load_parameters("run.hdf5")  # doctest: +SKIP
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from modules.system_init.parameters import UNITS, SimulationParameters

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

# Layout version of the HDF5 file itself (not the parameters schema, which
# lives in `parameters.PARAMETERS_SCHEMA_VERSION`). Bump when the layout changes.
# 2: added the ``<name>_units`` attributes next to each value.
FILE_SCHEMA_VERSION = 2

# Suffix of the attribute that holds the unit of a value attribute.
_UNITS_SUFFIX = "_units"

# Units of the physical constants stored in the ``metadata`` group.
_METADATA_UNITS = {"K_B": "J/K", "N_A": "1/mol"}

# Local-time format of the optional file name stamp, e.g. 20261201_143205.
TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"

_REPO_DIR = Path(__file__).resolve().parent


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
    """Write ``values`` as attributes, each followed by ``<key>_units``.

    Dimensionless values (unit ``"-"`` or unknown) get no units attribute.
    """
    group.attrs.update(values)
    for key in values:
        unit = units.get(key, "-")
        if unit != "-":
            group.attrs[f"{key}{_UNITS_SUFFIX}"] = unit


def _read_values(attrs: Mapping[str, object]) -> dict[str, object]:
    """Attributes without the ``<name>_units`` ones, as `from_dict` expects."""
    return {k: v for k, v in attrs.items() if not k.endswith(_UNITS_SUFFIX)}


def write_parameters(group: h5py.Group, params: SimulationParameters) -> None:
    """
    Write a run's parameters into ``group`` (a file or any subgroup).

    Creates the ``inputs``, ``derived``, ``metadata`` and ``units`` subgroups
    (values with a unit get a ``<name>_units`` attribute next to them) and
    stores the human-readable summary as the ``summary`` attribute.

    Raises
    ------
    ValueError
        If ``group`` already holds parameters.
    """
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


def write_provenance(group: h5py.Group, started: datetime | None = None) -> None:
    """
    Record where and when a run was made, in a ``provenance`` subgroup.

    ``started`` is the start time (a timezone-aware datetime); it defaults to
    now. Stores it as a UTC ISO string, git commit and whether the working tree had
    uncommitted changes (``"unknown"`` outside a git repository), the Python,
    numpy and h5py versions, the platform and the command line.
    """
    started = started or datetime.now(UTC)
    commit = _git("rev-parse", "HEAD")
    porcelain = _git("status", "--porcelain")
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


def write_dataset(
    group: h5py.Group,
    name: str,
    data: npt.ArrayLike,
    **attrs: object,
) -> h5py.Dataset:
    """
    Create dataset ``name`` in ``group`` with ``data`` and optional attributes.

    Example: ``write_dataset(f, "positions/initial", pos, units="sigma")``.
    Raises ``ValueError`` if the name already exists.
    """
    if name in group:
        raise ValueError(f"{name!r} already exists in {group.name!r}.")
    dataset = group.create_dataset(name, data=data)
    for key, value in attrs.items():
        dataset.attrs[key] = value
    return dataset


def create_run_file(
    path: str | Path,
    params: SimulationParameters,
    datasets: Mapping[str, npt.ArrayLike] | None = None,
    *,
    timestamp: bool = False,
) -> Path:
    """
    Create a new run file holding parameters, provenance and datasets.

    Parameters
    ----------
    path : str or Path
        File to create. An existing file is never overwritten.
    params : SimulationParameters
        The run to document.
    datasets : mapping, optional
        Dataset name -> array to store, for example
        ``{"positions/initial": positions}``.
    timestamp : bool, default: False
        If True, insert the local creation time before the file extension,
        e.g. ``run.hdf5`` -> ``run_20261201_143205.hdf5`` (format:
        `TIMESTAMP_FORMAT`). The same moment is stored in the file's
        provenance as a UTC ISO string.

    Returns
    -------
    Path
        The path of the created file, including the timestamp if one was added.

    Raises
    ------
    FileExistsError
        If ``path`` already exists.
    """
    now = datetime.now().astimezone()
    path = Path(path)
    if timestamp:
        stamp = now.strftime(TIMESTAMP_FORMAT)
        path = path.with_name(f"{path.stem}_{stamp}{path.suffix}")
    # Mode "x" refuses to overwrite; h5py reports it as a generic OSError.
    if path.exists():
        raise FileExistsError(f"{path} already exists; refusing to overwrite.")
    with h5py.File(path, "x") as f:
        f.attrs["schema_version"] = FILE_SCHEMA_VERSION
        write_parameters(f, params)
        write_provenance(f, started=now)
        for name, data in (datasets or {}).items():
            write_dataset(f, name, data)
    return path


def append_datasets(path: str | Path, datasets: Mapping[str, npt.ArrayLike]) -> None:
    """Add datasets to an existing run file. Existing datasets are never replaced."""
    with h5py.File(path, "r+") as f:
        for name, data in datasets.items():
            write_dataset(f, name, data)


def load_parameters(path: str | Path) -> SimulationParameters:
    """
    Rebuild the `SimulationParameters` stored in a run file and verify them.

    The stored derived values and metadata are checked against this code
    version, so a change to unit conversions or constants raises ``ValueError``
    instead of silently giving different numbers.
    """
    with h5py.File(path, "r") as f:
        return SimulationParameters.from_dict(
            _read_values(f["inputs"].attrs),
            _read_values(f["derived"].attrs),
            _read_values(f["metadata"].attrs),
        )


def read_dataset(path: str | Path, name: str) -> npt.NDArray[np.float64]:
    """Read dataset ``name`` from a run file into memory."""
    with h5py.File(path, "r") as f:
        return f[name][()]
