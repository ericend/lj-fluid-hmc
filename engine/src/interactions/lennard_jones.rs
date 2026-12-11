//! Potential energy and virial calculations for the Lennard-Jones pair potential.
//!
//! All quantities are in reduced Lennard-Jones units: lengths in units of `σ`
//! and energies in units of `ε`.

/// Lennard-Jones pair potential energy from precomputed inverse powers.
///
/// `U* = 4 (inv_r12 - inv_r6)`. The inputs must be consistent
/// (`inv_r12 = inv_r6^2`); this is not checked.
///
/// # Arguments
///
/// * `inv_r12` = `(1/r*)^12`.
/// * `inv_r6` = `(1/r*)^6`.
///
/// # References
///
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From
///   Algorithms to Applications* (2nd ed.), Eq. (3.2.10), p. 41. Academic Press.
///
pub fn lj_potential(inv_r12: f64, inv_r6: f64) -> Result<f64, &'static str> {
    Ok(4.0 * (inv_r12 - inv_r6))
}

/// Lennard-Jones pair virial from precomputed inverse powers.
///
/// `w* = -r* dU*/dr* = 24 (2 inv_r12 - inv_r6)`. It is positive for
/// repulsive interactions and negative for attractive ones. Summing unique
/// pair virials W gives `PV = NT + W/3` in reduced units.
///
/// # Arguments
///
/// * `inv_r12` = `(1/r*)^12`.
/// * `inv_r6` = `(1/r*)^6`.
///
/// The inputs must be consistent (`inv_r12 = inv_r6²`); this is not checked.
///
/// # References
///
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From
///   Algorithms to Applications* (2nd ed.), Eq. (3.4), p. 52. Academic Press.
///
pub fn lj_virial(inv_r12: f64, inv_r6: f64) -> Result<f64, &'static str> {
    Ok(24.0 * (2.0 * inv_r12 - inv_r6)) // Lennard-Jones pair virial defined as the derivate of the lennard jones potential multiplied with the pair particle distance.
}

/// Computes `(inv_r12, inv_r6)` from squared reduced separation `dr2`.
///
/// Uses only powers of `dr2`, avoiding a square root. The tuple order matches
/// the arguments of [`lj_potential`] and [`lj_virial`].
///
/// # Arguments
///
/// * `dr2` - Squared reduced separation, `(r/σ)²`.
///
pub fn lj_inverse_powers(dr2: f64) -> Result<(f64, f64), &'static str> {
    let inv_r6 = 1.0 / (dr2.powi(3));
    let inv_r12 = inv_r6 * inv_r6;
    Ok((inv_r12, inv_r6))
}
