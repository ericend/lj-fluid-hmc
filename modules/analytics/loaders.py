from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def get_latest_experiment(data_dir: Path) -> Path:
    """Return the most recently modified experiment HDF5 file in ``data_dir``."""
    files = sorted(data_dir.glob("experiment*.hdf5"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(
            f"No experiment HDF5 files found in {data_dir}. Did you name it something else?"
        )
    return files[-1]


def load_final_positions(filepath: Path, run_id: str) -> NDArray[np.float64]:
    """Load final coordinates whether stored as ``positions/trajectory`` or ``positions/final``."""
    with h5py.File(filepath, "r") as h5f:
        pos_grp = h5f[f"runs/{run_id}/positions"]
        if "trajectory" in pos_grp:
            return np.asarray(pos_grp["trajectory"][-1], dtype=np.float64)
        return np.asarray(pos_grp["final"], dtype=np.float64)
