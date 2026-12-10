import numpy as np
from numpy import typing as npt


# This is replaceed with a faster funcion in Rust
def radial_distribution(
    positions: npt.NDArray[np.float64],
    box_length: float,
    dr: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the radial distribution function g(r) for one snapshot.

    Parameters
    ----------
    positions : ndarray of float64, shape (N, 3)
        x, y, z coordinates of each of the N particles.
    box_length : float
        Side length of the cubic periodic box.
    dr : float
        Bin width, in the same units as ``positions``. A common choice is
        0.02 to 0.05 of the particle diameter (sigma).
        Smaller dr: finer detail, but noisier.
        Larger dr: smoother, but peaks get smeared.

    Returns
    -------
    r : ndarray of float64, shape (nbins,)
        Centre of each distance bin.
    g : ndarray of float64, shape (nbins,)
        g(r) at each bin centre. Equals 1 for an ideal gas, above 1 where
        neighbours are favoured, below 1 where they are avoided.

    Notes
    -----
    Adapted from ``analyze_traj.f`` (mdArgon lab, Computational Physics
    SI2530 HT26, KTH).

    Only distances up to ``box_length / 2`` are used, since beyond that
    the periodic images overlap. Bin ``b`` covers ``[b * dr, (b + 1) * dr)``
    and ``nbins = floor(box_length / (2 * dr))``.

    Steps:

    1. Compute the distance r_ij for every pair i < j (each pair once,
       i.e. the upper triangle of the (i, j) grid; the diagonal and the
       lower triangle are excluded).
    2. Histogram the distances into bins of width ``dr``.
    3. Divide by the ideal-gas expectation::

           expected_b = n_pairs * V_shell_b / V_box
           g_b        = counts_b / expected_b

    To average over several snapshots, call once per snapshot and average
    the returned ``g`` arrays.

    Memory use scales as O(N^2), since all pair vectors are built at once.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {positions.shape}")

    n_atoms = positions.shape[0]
    n_bins = int(np.floor(box_length / (2.0 * dr)))
    if n_atoms < 2 or n_bins < 1:
        raise ValueError("need at least 2 particles and dr <= box_length / 2")

    # Indices of all pairs with i < j.
    i, j = np.triu_indices(n_atoms, k=1)

    # Displ. vectors r_ij = r_i - r_j
    rij = positions[i] - positions[j]

    # MIC
    rij -= box_length * np.rint(rij / box_length)

    # take euclid. norm of rij
    dist = np.sqrt(np.sum(rij**2, axis=1))

    # histogram
    bin_edges = dr * np.arange(n_bins + 1)  # 0, dr, 2*dr, ..., n_bins*dr
    counts, _ = np.histogram(dist, bins=bin_edges)

    # normalise by ideal-gas expectation.
    r_inner = bin_edges[:-1]
    r_outer = bin_edges[1:]
    shell_volume = 4.0 / 3.0 * np.pi * (r_outer**3 - r_inner**3)

    n_pairs = n_atoms * (n_atoms - 1) / 2
    box_volume = box_length**3
    expected_counts = n_pairs * shell_volume / box_volume

    g = counts / expected_counts
    r = 0.5 * (r_inner + r_outer)  # bin centres
    return r, g
