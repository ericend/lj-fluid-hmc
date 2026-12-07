from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_cv_per_atom(
    u_red: NDArray[np.float64], t_red: float, n_particles: int
) -> float:
    """Compute C_V / (N * k_B) in NVT from reduced potential energy fluctuations."""
    u_var = float(np.var(u_red, ddof=1))
    return 1.5 + u_var / (n_particles * (t_red**2))
