use std::f64::consts::PI;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::geometry::interatomic_distance_sq;

/// Computes the ensemble-averaged radial distribution function $g(r)$ across
/// one or more trajectory frames in reduced units.
///
/// Accumulates pairwise minimum-image distances strictly within
/// `n_bins * dr <= box_len / 2` into uniform radial shells of width `dr` and
/// normalizes against the ideal-gas expectation at the same finite density.
///
/// # Arguments
/// * `trajectory` - Sequence of `M` frames, each containing `N` particle
///   coordinates `[x, y, z]` in units of $\sigma$ (i.e. an `M × N × 3` array).
/// * `box_len` - Side length $L^*$ of the cubic periodic box in units of $\sigma$.
/// * `dr` - Radial histogram bin width $\Delta r^*$ in units of $\sigma$.
///
/// # Returns
/// `Ok((r, g))` where `r` holds the bin centers $(b + \tfrac{1}{2})\Delta r^*$
/// and `g` holds the dimensionless radial distribution $g(r)$.
///
/// # Errors
/// Returns `Err` if `trajectory` is empty, frames have mismatched or `< 2`
/// particle counts, `box_len` or `dr` is non-positive/non-finite, or
/// `dr > box_len / 2`.
///
/// # References
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From
///   Algorithms to Applications* (2nd ed.), Ch. 4, Sec. 4.4, Alg. 7, pp. 85–86.
pub fn radial_distribution(
    trajectory: &[Vec<[f64; 3]>],
    box_len: f64,
    dr: f64,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if trajectory.is_empty() {
        return Err("trajectory must contain at least one frame");
    }

    let n = trajectory[0].len();
    // g(r) is a two-body pair correlation; at least one pair (N >= 2) is required.
    if n < 2 {
        return Err("need at least 2 particles to compute g(r)");
    }
    if trajectory.iter().any(|frame| frame.len() != n) {
        return Err("all trajectory frames must have the same number of particles");
    }
    if !(box_len > 0.0 && box_len.is_finite()) {
        return Err("box_len must be positive and finite");
    }
    if !(dr > 0.0 && dr.is_finite()) {
        return Err("dr must be positive and finite");
    }

    // Restrict sampling to the inscribed sphere r <= L/2: beyond L/2, spherical
    // shells extend into the corners of the cubic periodic box, breaking spherical
    // symmetry and invalidating the 4/3 * pi * (r_out^3 - r_in^3) volume normalization
    let n_bins = (0.5 * box_len / dr).floor() as usize;
    if n_bins == 0 {
        return Err("dr must be <= box_len / 2");
    }

    let r_max = (n_bins as f64) * dr;
    let r_max2 = r_max * r_max;
    let inv_dr = 1.0 / dr;
    let mut counts = vec![0u64; n_bins];

    // pair separation histogram across all M sampled configurations.
    for frame in trajectory {
        for i in 0..n {
            let pos_i = frame[i];
            // Loop over upper triangle of (ij) pair matrix (diagonal is self-hit (ii), lower triangle is inverse (ji) )
            for pos_j in &frame[(i + 1)..n] {
                let dr2 = interatomic_distance_sq(pos_i, *pos_j, box_len);
                if dr2 >= r_max2 {
                    continue; // truncate
                }
                // Uniform bin width allows integer indexing: b = floor(r / dr). i.e. we dont need a list to keep track
                let bin = (dr2.sqrt() * inv_dr) as usize;
                if bin < n_bins {
                    counts[bin] += 2; // loop only visits half of particle pairs
                }
            }
        }
    }

    // Ideal-gas normalization prefactor:
    // For M frames, N central atoms, and number density rho = N / V, the expected
    // ideal-gas count in a shell of volume V_shell is M * N * rho * V_shell.
    // Using N * (N - 1) instead of N^2 removes self-correlation (i == j) in a finite box,
    // ensuring g(r) -> 1 identically for a finite-N ideal gas.
    let volume = box_len.powi(3);
    let n_frames = trajectory.len() as f64;
    let norm = (4.0 / 3.0) * PI * n_frames * (n * (n - 1)) as f64 / volume;

    let mut r = Vec::with_capacity(n_bins);
    let mut g = Vec::with_capacity(n_bins);

    for (b, &count) in counts.iter().enumerate() {
        let r_in = (b as f64) * dr;
        let r_out = ((b + 1) as f64) * dr;
        // Exact spherical shell volume V_shell = (4/3) * pi * (r_out^3 - r_in^3)
        // rather than the thin-shell approximation 4 * pi * r_mid^2 * dr (which has an
        // O(dr^2 / r^2) bias at small r).
        let expected = norm * (r_out.powi(3) - r_in.powi(3));

        // Report bin midpoint r_b = (b + 0.5) * dr and dimensionless g(r_b) = H[b] / expected.
        r.push(0.5 * (r_in + r_out));
        g.push((count as f64) / expected);
    }

    Ok((r, g))
}

/// Computes the ensemble-averaged radial distribution function $g(r)$ across
/// one or more trajectory frames in reduced units.
///
/// Accumulates pairwise minimum-image distances strictly within
/// `n_bins * dr <= box_len / 2` into uniform radial shells of width `dr` and
/// normalizes against the ideal-gas expectation at the same finite density.
///
/// # Arguments
/// * `trajectory` - Sequence of `M` frames, each containing `N` particle
///   coordinates `[x, y, z]` in units of $\sigma$ (i.e. an `M × N × 3` array).
/// * `box_len` - Side length $L^*$ of the cubic periodic box in units of $\sigma$.
/// * `dr` - Radial histogram bin width $\Delta r^*$ in units of $\sigma$.
///
/// # Returns
/// `Ok((r, g))` where `r` holds the bin centers $(b + \tfrac{1}{2})\Delta r^*$
/// and `g` holds the dimensionless radial distribution $g(r)$.
///
/// # Errors
/// Returns `Err` if `trajectory` is empty, frames have mismatched or `< 2`
/// particle counts, `box_len` or `dr` is non-positive/non-finite, or
/// `dr > box_len / 2`.
///
/// # References
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From
///   Algorithms to Applications* (2nd ed.), Ch. 4, Sec. 4.4, Alg. 7, pp. 85–86.
///
#[pyfunction]
#[pyo3(name = "radial_distribution")]
#[pyo3(signature = (trajectory, box_len, dr))]
pub fn py_radial_distribution(
    trajectory: Vec<Vec<[f64; 3]>>,
    box_len: f64,
    dr: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    radial_distribution(&trajectory, box_len, dr).map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::approx;

    #[test]
    fn two_particles_populate_single_expected_bin() {
        // Two particles separated by r = 1.25 in a box of L = 10.0 with dr = 0.5
        // Bin 2 covers [1.0, 1.5), center = 1.25
        let frame = vec![[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]];
        let (r, g) = radial_distribution(&[frame], 10.0, 0.5).unwrap();

        assert_eq!(r.len(), 10);
        assert!(approx(r[2], 1.25));

        let v_shell = (4.0 / 3.0) * PI * (1.5_f64.powi(3) - 1.0_f64.powi(3));
        let expected_g = 1.0 / (v_shell / 1000.0);
        assert!(approx(g[2], expected_g));
        assert_eq!(g[0], 0.0);
    }

    #[test]
    fn rejects_invalid_inputs() {
        let frame = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert!(radial_distribution(&[], 10.0, 0.1).is_err());
        assert!(radial_distribution(&[vec![[0.0, 0.0, 0.0]]], 10.0, 0.1).is_err());
        assert!(radial_distribution(std::slice::from_ref(&frame), 0.0, 0.1).is_err());
        assert!(radial_distribution(std::slice::from_ref(&frame), 10.0, 0.0).is_err());
        assert!(radial_distribution(&[frame], 10.0, 6.0).is_err());
    }
}
