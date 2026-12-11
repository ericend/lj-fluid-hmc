pub mod hmc;
pub mod mc;

use crate::{
    interactions::{lj_inverse_powers, lj_potential},
    observables::potential::CutoffOptions,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Sampling algorithm used by [`run_simulation`].
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimMethod {
    /// Metropolis Monte Carlo with single-particle displacement moves.
    Mc,
    /// Hybrid Monte Carlo (Verlet-integrated trajectories with Metropolis acceptance).
    Hmc, // Currently not implemented
}

/// Simulation parameters in reduced Lennard-Jones units.
///
/// Extracted automatically from a Python `SimulationParameters` instance.
#[derive(Debug, Clone, FromPyObject)]
pub struct ReducedParams {
    /// Cubic box edge length (σ).
    pub l_box_red: f64,
    /// Reduced temperature T* = k_B T / ε.
    pub temperature_red: f64,
    /// Interaction cutoff radius (σ).
    pub r_cut_red: f64,
    /// Total number of iterations, including equilibration.
    pub n_iter: usize,
    /// Number of equilibration iterations (observables not recorded).
    pub n_eq: usize,
    /// Sampling interval: observables are recorded every `n_sample` iterations.
    pub n_sample: usize,
    /// RNG seed.
    pub seed: u64,
    /// Initial maximum displacement per MC move (σ).
    pub max_disp_red: f64,
    /// Whether to adapt the MC step size during equilibration (MC only).
    pub tune_mc: bool,
    /// Number of tuning steps.
    pub n_tune_steps: usize,
    /// Number of particles.
    pub n_particles: f64,
}

impl ReducedParams {
    pub fn calculate_u_shift(&self) -> Result<f64, &'static str> {
        let rc2 = self.r_cut_red * self.r_cut_red;
        let (inv_rc12, inv_rc6) = lj_inverse_powers(rc2)?;
        lj_potential(inv_rc12, inv_rc6)
    } // precalculate u_shift
    /// Check every precondition the MC kernel relies on, once, before the run.
    pub fn validate(&self, positions: &[[f64; 3]]) -> Result<(), String> {
        let l = self.l_box_red;
        if !(l.is_finite() && l > 0.0) {
            return Err(format!("l_box_red must be positive and finite (got {l})"));
        }
        if !(self.temperature_red.is_finite() && self.temperature_red > 0.0) {
            return Err(format!(
                "temperature_red must be positive and finite (got {})",
                self.temperature_red
            ));
        }
        if !(self.r_cut_red > 0.0 && self.r_cut_red <= 0.5 * l) {
            return Err(format!(
                "r_cut_red must be in (0, l_box_red / 2] (got {}, L/2 = {})",
                self.r_cut_red,
                0.5 * l
            ));
        }
        if !(self.max_disp_red.is_finite() && self.max_disp_red > 0.0 && self.max_disp_red < l) {
            return Err(format!(
                "max_disp_red must be in (0, l_box_red) (got {})",
                self.max_disp_red
            ));
        }
        if self.n_sample == 0 {
            return Err("n_sample must be at least 1".into());
        }
        if self.n_iter < self.n_eq + self.n_sample {
            return Err(format!(
                "n_iter ({}) must exceed n_eq ({}) by at least n_sample ({})",
                self.n_iter, self.n_eq, self.n_sample
            ));
        }

        let n = positions.len();
        if n < 2 {
            return Err("need at least 2 particles".into());
        }
        if self.n_particles != n as f64 {
            return Err(format!(
                "n_particles ({}) does not match positions ({n})",
                self.n_particles
            ));
        }
        for (idx, p) in positions.iter().enumerate() {
            if !p.iter().all(|&x| x.is_finite() && (0.0..l).contains(&x)) {
                return Err(format!(
                    "particle {idx} at {p:?} is not finite or not inside [0, {l})"
                ));
            }
        }
        Ok(())
    }
}

/// Unified output returned from the Rust kernel for both MC and HMC runs.
#[pyclass]
#[derive(Debug, Clone)]
pub struct SimulationResult {
    /// Sampled production trajectory flattened in row-major `(M, N, 3)` order (σ).
    pub trajectory_flat: Vec<f64>,
    /// Number of sampled production frames `M`.
    #[pyo3(get)]
    pub n_frames: usize,
    /// Number of particles `N` per frame.
    #[pyo3(get)]
    pub n_particles: usize,
    /// Sampled potential energies (reduced units).
    #[pyo3(get)]
    pub potential_energies: Vec<f64>,
    /// Sampled virials (reduced units), for pressure calculation.
    #[pyo3(get)]
    pub virials: Vec<f64>,
    /// Fraction of accepted moves (MC) or trajectories (HMC).
    #[pyo3(get)]
    pub acceptance_ratio: f64,
    /// Final maximum displacement (σ) after any tuning.
    #[pyo3(get)]
    pub max_disp: f64,
    /// Final step size (σ): the MC displacement or HMC integration step.
    #[pyo3(get)]
    pub step_size: f64,
}

#[pymethods]
impl SimulationResult {
    /// Raw native-endian `float64` buffer for zero-overhead transfer to NumPy.
    #[getter]
    fn trajectory_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let mut bytes = Vec::with_capacity(self.trajectory_flat.len() * std::mem::size_of::<f64>());
        for &val in &self.trajectory_flat {
            bytes.extend_from_slice(&val.to_ne_bytes());
        }
        PyBytes::new(py, &bytes)
    }

    fn __repr__(&self) -> String {
        format!(
            "SimulationResult(n_particles={}, frames={}, acceptance_ratio={:.4}, step_size={:.4})",
            self.n_particles, self.n_frames, self.acceptance_ratio, self.step_size,
        )
    }
}

/// Run a Lennard-Jones simulation with the chosen sampling method.
///
/// Parameters
/// ----------
/// method : SimMethod
///     ``SimMethod.Mc`` (Metropolis Monte Carlo) or ``SimMethod.Hmc``
///     (Hybrid Monte Carlo).
/// positions : list[list[float]]
///     Initial positions in reduced units (σ), one ``[x, y, z]`` per
///     particle. The input is copied; the final configuration is returned
///     in ``SimulationResult.positions``.
/// params : SimulationParameters
///     Python parameter object providing the reduced-unit fields
///     (``l_box_red``, ``temperature_red``, ``r_cut_red``,
///     ``verlet_steps``, ``n_iter``, ``n_eq``, ``n_sample``, ``seed``,
///     ``max_disp_red``, ``tune_mc``, ``n_particles``).
/// shifted : bool, default=False
///     Shift the potential to zero at the cutoff radius.
/// tail_correction : bool, default=True
///     Add the analytic tail correction for interactions beyond the cutoff.
/// progress : bool, default=True
///     Show a progress indicator (MC only; ignored for HMC).
///
/// Returns
/// -------
/// SimulationResult
///     Sampled trajectory, potential energies, virials, acceptance ratio,
///     and final ``max_disp`` and ``step_size``.
///
/// Raises
/// ------
/// ValueError
///     If the MC or HMC routine rejects the inputs or fails.
///
#[pyfunction]
#[pyo3(signature = (
    method,
    positions,
    params,
    shifted = false,
    tail_correction = true,
    progress = true,
))]
pub fn run_simulation(
    method: SimMethod,
    mut positions: Vec<[f64; 3]>,
    params: ReducedParams,
    shifted: bool,
    tail_correction: bool,
    progress: bool,
) -> PyResult<SimulationResult> {
    params.validate(&positions).map_err(PyValueError::new_err)?;
    let options = CutoffOptions {
        shifted,
        tail_correction,
    };

    let u_shift = if options.shifted {
        params.calculate_u_shift().map_err(PyValueError::new_err)?
    } else {
        0.0
    };

    match method {
        SimMethod::Mc => mc::run_mc(&mut positions, &params, options, u_shift, progress)
            .map_err(PyValueError::new_err),
        SimMethod::Hmc => {
            hmc::run_hmc(&mut positions, &params, options).map_err(PyValueError::new_err)
        }
    }
}
