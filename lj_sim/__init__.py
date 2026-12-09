from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._core import SimMethod, pressure
from ._core import run_simulation as _run_simulation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from . import experiments, system
    from .experiments import (
        Experiment,
        create_experiment,
        list_runs,
        load_parameters,
        prepare_continuation,
        read_dataset,
        run_continuation,
        save_results,
    )
    from .system import MCInput, SimulationParameters, fcc


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Output returned for both MC and HMC simulation runs."""

    trajectory: NDArray[np.float64]
    potential_energies: list[float]
    virials: list[float]
    acceptance_ratio: float
    max_disp: float
    step_size: float

    def __repr__(self) -> str:
        n_frames, n_particles = self.trajectory.shape[:2]
        return (
            f"SimulationResult(n_particles={n_particles}, frames={n_frames}, "
            f"acceptance_ratio={self.acceptance_ratio:.4f}, step_size={self.step_size:.4f})"
        )


def run_simulation(
    method: SimMethod,
    positions: NDArray[np.float64] | Sequence[Sequence[float]],
    params: object,
    shifted: bool = False,
    tail_correction: bool = True,
    progress: bool = True,
) -> SimulationResult:
    """Run a Lennard-Jones simulation and unpack the trajectory into a `(M, N, 3)` array."""
    raw = _run_simulation(
        method,
        positions,
        params,
        shifted=shifted,
        tail_correction=tail_correction,
        progress=progress,
    )
    trajectory = (
        np.frombuffer(raw.trajectory_bytes, dtype=np.float64)
        .reshape(raw.n_frames, raw.n_particles, 3)
        .copy()
    )
    return SimulationResult(
        trajectory=trajectory,
        potential_energies=raw.potential_energies,
        virials=raw.virials,
        acceptance_ratio=raw.acceptance_ratio,
        max_disp=raw.max_disp,
        step_size=raw.step_size,
    )


_LAZY_SUBMODULES = frozenset({"experiments", "system"})

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "MCInput": (".system.parameters", "MCInput"),
    "SimulationParameters": (".system.parameters", "SimulationParameters"),
    "fcc": (".system.lattice", "fcc"),
    "Experiment": (".experiments", "Experiment"),
    "create_experiment": (".experiments", "create_experiment"),
    "list_runs": (".experiments", "list_runs"),
    "load_parameters": (".experiments", "load_parameters"),
    "prepare_continuation": (".experiments", "prepare_continuation"),
    "read_dataset": (".experiments", "read_dataset"),
    "run_continuation": (".experiments", "run_continuation"),
    "save_results": (".experiments", "save_results"),
}


def __getattr__(name: str) -> object:
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name in _LAZY_ATTRS:
        mod_path, attr_name = _LAZY_ATTRS[name]
        module = importlib.import_module(mod_path, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Experiment",
    "MCInput",
    "SimMethod",
    "SimulationParameters",
    "SimulationResult",
    "create_experiment",
    "experiments",
    "fcc",
    "list_runs",
    "load_parameters",
    "prepare_continuation",
    "pressure",
    "read_dataset",
    "run_continuation",
    "run_simulation",
    "save_results",
    "system",
]
