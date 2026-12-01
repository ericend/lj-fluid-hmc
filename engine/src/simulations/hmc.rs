use super::{ReducedParams, SimulationResult};
use crate::observables::potential::CutoffOptions;

/// Runs a Hybrid Monte Carlo (HMC) simulation.
pub fn run_hmc(
    _positions: &mut [[f64; 3]],
    _params: &ReducedParams,
    _options: CutoffOptions,
) -> Result<SimulationResult, &'static str> {
    Err("HMC simulation is not yet implemented")
}
