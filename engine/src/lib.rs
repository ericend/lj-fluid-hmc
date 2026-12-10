//! PyO3 module bindings for the Lennard-Jones simulation physics kernel.

pub mod geometry;
pub mod integrators;
pub mod interactions;
pub mod observables;
pub mod simulations;

use pyo3::prelude::*;
use simulations::{run_simulation, SimMethod, SimulationResult};

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SimMethod>()?;
    m.add_class::<SimulationResult>()?;
    m.add_function(wrap_pyfunction!(run_simulation, m)?)?;
    m.add_function(wrap_pyfunction!(observables::py_pressure, m)?)?;
    m.add_function(wrap_pyfunction!(observables::py_radial_distribution, m)?)?;
    Ok(())
}

#[cfg(test)]
pub mod test_helpers;
