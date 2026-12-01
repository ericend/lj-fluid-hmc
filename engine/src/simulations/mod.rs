pub mod hmc;
pub mod mc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::observables::potential::CutoffOptions;

#[pyclass(eq, eq_int, from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimMethod {
    Mc,
    Hmc,
}

/// Extracted automatically from a Python `SimulationParameters` instance.
#[derive(Debug, Clone, FromPyObject)]
pub struct ReducedParams {
    pub l_box_red: f64,
    pub temperature_red: f64,
    pub dt_red: f64,
    pub r_cut_red: f64,
    pub verlet_steps: usize,
    pub n_iter: usize,
    pub n_eq: usize,
    pub n_sample: usize,
    pub seed: u64,
    pub max_disp_red: f64,
    pub tune_mc: bool,
}

/// Unified output returned to Python for both MC and HMC runs.
#[pyclass(get_all)]
#[derive(Debug, Clone)]
pub struct SimulationResult {
    pub positions: Vec<[f64; 3]>,
    pub potential_energies: Vec<f64>,
    pub virials: Vec<f64>,
    pub acceptance_ratio: f64,
    /// Tuned `max_disp_red` for MC, or trajectory step size `dt_red` for HMC.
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
