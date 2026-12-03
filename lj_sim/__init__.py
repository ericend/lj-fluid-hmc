from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._core import SimMethod, pressure
from ._core import run_simulation as _run_simulation

if TYPE_CHECKING:
    from collections.abc import Sequence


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


__all__ = ["SimMethod", "SimulationResult", "pressure", "run_simulation"]
