pub mod hmc;
pub mod mc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::observables::potential::CutoffOptions;

/// Sampling algorithm used by [`run_simulation`].
#[pyclass(eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimMethod {
    /// Metropolis Monte Carlo with single-particle displacement moves.
    Mc,
    /// Hybrid Monte Carlo (Verlet-integrated trajectories with Metropolis acceptance).
    Hmc,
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
    /// Integration time step (HMC only).
    pub dt_red: f64,
    /// Interaction cutoff radius (σ).
    pub r_cut_red: f64,
    /// Number of Verlet steps per HMC trajectory (HMC only).
    pub verlet_steps: usize,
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
    /// Number of particles.
    pub n_particles: f64,
}

/// Unified output returned to Python for both MC and HMC runs.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct SimulationResult {
    /// Final particle positions (σ), one `[x, y, z]` per particle.
    pub positions: Vec<[f64; 3]>,
    /// Sampled potential energies per particle (reduced units).
    pub potential_energies: Vec<f64>,
    /// Sampled virials (reduced units), for pressure calculation.
    pub virials: Vec<f64>,
    /// Fraction of accepted moves (MC) or trajectories (HMC).
    pub acceptance_ratio: f64,
    /// Final maximum displacement (σ) after any tuning.
    pub max_disp: f64,
    /// Final step size (σ): the MC displacement or HMC integration step.
    pub step_size: f64,
}

#[pymethods]
impl SimulationResult {
    fn __repr__(&self) -> String {
        format!(
            "SimulationResult(n_particles={}, samples={}, acceptance_ratio={:.4}, step_size={:.4})",
            self.positions.len(),
            self.potential_energies.len(),
            self.acceptance_ratio,
            self.step_size,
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
///     (``l_box_red``, ``temperature_red``, ``dt_red``, ``r_cut_red``,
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
///     Final positions, sampled potential energies and virials, acceptance
///     ratio, and the final ``max_disp`` and ``step_size``.
///
/// Raises
/// ------
/// ValueError
///     If the MC or HMC routine rejects the inputs or fails.
///
/// Examples
/// --------
/// >>> res = run_simulation(SimMethod.Mc, start_positions, params)
/// >>> res = run_simulation(SimMethod.Hmc, res.positions, params, shifted=True)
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
    let options = CutoffOptions {
        shifted,
        tail_correction,
    };

    match method {
        SimMethod::Mc => {
            mc::run_mc(&mut positions, &params, options, progress).map_err(PyValueError::new_err)
        }
        SimMethod::Hmc => {
            hmc::run_hmc(&mut positions, &params, options).map_err(PyValueError::new_err)
        }
    }
}
