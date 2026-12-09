from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def neighbor_counts(
    positions: NDArray[np.float64], box_l: float, r_shell: float = 1.35
) -> NDArray[np.intp]:
    """Count nearest neighbors within ``r_shell`` under periodic boundary conditions."""
    diff = (
        positions[:, None, :] - positions[None, :, :]
    )  # change shape of pos from (N, 3) to (N, 1, 3)
    diff -= box_l * np.round(diff / box_l)
    dist_sq = np.sum(diff * diff, axis=-1)
    # Exclude self-distance (0.0)
    return np.sum((dist_sq > 0.0) & (dist_sq < r_shell**2), axis=1)
