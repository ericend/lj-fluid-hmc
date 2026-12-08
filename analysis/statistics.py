from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def running_mean(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute cumulative running average."""
    return np.cumsum(x) / np.arange(1, len(x) + 1)
