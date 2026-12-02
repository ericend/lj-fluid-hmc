use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::f64::consts::PI;

/// Computes the long-range tail correction to the **pressure** in reduced
/// units (`ε/σ³`).
///
/// Assumes an isotropic radial distribution (`g(r) = 1`) beyond the cutoff
/// radius `r_c`:
///
/// ```text
/// P_tail = (16/3) π ρ² [ (2/3) r_c⁻⁹ − r_c⁻³ ]
/// ```
///
/// The matching correction to the total virial is `W_tail = 3 V P_tail`, since
/// `P = (N T + W/3) / V`. Like [`super::potential::tail_energy_per_particle`], it is meant for
/// the plain truncated potential. A constant energy shift has no force, so the
/// pressure correction is unaffected by it.
///
/// # References
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From Algorithms to Applications* (2nd ed.), Eq (3.2.8), p. 38. Academic Press.
pub fn tail_pressure(rho: f64, r_c: f64) -> f64 {
    let inv_r_c3 = 1.0 / r_c.powi(3);
    let inv_r_c9 = inv_r_c3.powi(3);
    (16.0 / 3.0) * PI * rho * rho * ((2.0 / 3.0) * inv_r_c9 - inv_r_c3)
}

/// Pressure in reduced units (`ε/σ³`) from the virial.
///
/// ```text
/// P = (N T + W/3) / V,    V = box_len³
/// ```
///
/// For an instantaneous pressure from kinetic energies, pass the kinetic
/// temperature `T = 2K / (3N)`. Pass the virial from [`super::potential::energy_and_virial`],
/// which already includes the tail term if it was requested.
///
/// # Errors
///
/// Returns `Err` if `box_len` is not positive and finite, or if `temperature`
/// is negative or not finite.
/// # References
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From Algorithms to Applications* (2nd ed.), Eq (3.4.1), p. 57. Academic Press.
pub fn pressure(n: u64, box_len: f64, temperature: f64, virial: f64) -> Result<f64, &'static str> {
    if !(box_len > 0.0 && box_len.is_finite()) {
        return Err("box_len must be positive and finite");
    }
    if !(temperature >= 0.0 && temperature.is_finite()) {
        return Err("temperature must be non-negative and finite");
    }
    let volume = box_len.powi(3);
    Ok((n as f64 * temperature + virial / 3.0) / volume)
}

/// Pressure in reduced units (`ε/σ³`) from the virial.
///
/// ```text
/// P = (N T + W/3) / V,    V = box_len³
/// ```
///
/// For an instantaneous pressure from kinetic energies, pass the kinetic
/// temperature `T = 2K / (3N)`. Pass the virial from [`super::potential::energy_and_virial`],
/// which already includes the tail term if it was requested.
///
/// # Errors
///
/// Returns `Err` if `box_len` is not positive and finite, or if `temperature`
/// is negative or not finite.
/// # References
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From Algorithms to Applications* (2nd ed.), Eq (3.4.1), p. 57. Academic Press.
#[pyfunction]
#[pyo3(signature = (n, box_len, temperature, virial))]
#[pyo3(name = "pressure")]
pub fn py_pressure(n: u64, box_len: f64, temperature: f64, virial: f64) -> PyResult<f64> {
    crate::observables::pressure::pressure(n, box_len, temperature, virial)
        .map_err(PyValueError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::approx;

    // ------------- Pressure tail --------------------

    #[test]
    fn tail_pressure_matches_hand_computed_value() {
        let (rho, rc) = (0.8, 2.5);
        let expected =
            (16.0 / 3.0) * PI * rho * rho * ((2.0 / 3.0) * 2.5f64.powi(-9) - 2.5f64.powi(-3));
        assert!(approx(tail_pressure(rho, rc), expected));
    }

    #[test]
    fn tail_pressure_is_negative_and_vanishes_at_zero_density() {
        assert!(tail_pressure(0.8, 2.5) < 0.0);
        assert_eq!(tail_pressure(0.0, 2.5), 0.0);
    }

    // ------------- pressure --------------------

    #[test]
    fn non_interacting_gas_obeys_the_ideal_gas_law() {
        // W = 0  =>  P = N T / V = 100 · 1.5 / 1000
        assert!(approx(pressure(100, 10.0, 1.5, 0.0).unwrap(), 0.15));
    }

    #[test]
    fn virial_adds_a_third_of_w_over_v() {
        // (10 · 1.0 + 30 / 3) / 1000 = 0.02
        assert!(approx(pressure(10, 10.0, 1.0, 30.0).unwrap(), 0.02));
    }

    #[test]
    fn pressure_rejects_bad_box_or_temperature() {
        assert!(pressure(10, 0.0, 1.0, 0.0).is_err());
        assert!(pressure(10, f64::NAN, 1.0, 0.0).is_err());
        assert!(pressure(10, 10.0, -1.0, 0.0).is_err());
        assert!(pressure(10, 10.0, f64::INFINITY, 0.0).is_err());
    }
}
