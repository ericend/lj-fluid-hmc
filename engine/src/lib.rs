//! PyO3 module bindings for the Lennard-Jones simulation physics kernel.

pub mod geometry;
pub mod integrator;
pub mod interactions;
pub mod observables;
pub mod pbc;
use pyo3::prelude::*;

#[pymodule]
fn _core(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}

#[cfg(test)]
pub mod test_helpers;
