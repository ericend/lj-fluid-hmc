//! Potential energy and kinetic energy calculations.
//!
//! All quantities are in reduced Lennard-Jones units: lengths in units of `σ`
//! and energies in units of `ε`.

/// Checks that both inverse powers are positive and finite.
///
/// `x > 0.0` is false for `NaN`, so `NaN` is rejected along with zero and
/// negative values.
fn check_inverse_powers(inv_r12: f64, inv_r6: f64) -> Result<(), &'static str> {
    let valid = |x: f64| x > 0.0 && x.is_finite();
    if valid(inv_r12) && valid(inv_r6) {
        Ok(())
    } else {
        Err("inv_r12 and inv_r6 must both be positive and finite")
    }
}

/// Computes the dimensionless Lennard-Jones pair energy from precomputed
/// inverse powers of the reduced separation.
///
/// Evaluates
///
/// ```text
/// U*(r*) = 4 [ (1/r*)¹² − (1/r*)⁶ ] = 4 (inv_r12 − inv_r6)
/// ```
///
/// where `r* = r/σ` is the separation in units of `σ`, and `U* = U/ε` is the
/// energy in units of `ε`.
///
/// The inverse powers are taken as arguments, rather than the separation, so
/// they can be computed once and shared with [`lj_virial`]. Use
/// [`lj_inverse_powers`] to obtain them from the squared separation.
///
/// # Arguments
///
/// * `inv_r12` - `(1/r*)¹²`, the inverse reduced separation to the 12th power.
/// * `inv_r6` - `(1/r*)⁶`, the inverse reduced separation to the 6th power.
///
/// The two values must be consistent (`inv_r12 == inv_r6²`). This is not
/// checked since it would add significant computational overhead.
///
/// # Errors
///
/// Returns `Err` if either `inv_r12` or `inv_r6` is zero, negative, infinite,
/// or `NaN`.
///
/// # Examples
///
/// The potential is zero at `r* = 1`:
///
/// ```
/// use energy::{lj_inverse_powers, lj_potential};
///
/// let (inv_r12, inv_r6) = lj_inverse_powers(1.0).unwrap();
/// assert_eq!(lj_potential(inv_r12, inv_r6).unwrap(), 0.0);
/// ```
///
/// At the minimum, `r* = 2^(1/6)`, `(1/r*)⁶ = 1/2` and the energy is `-1`:
///
/// ```
/// use energy::lj_potential;
///
/// assert_eq!(lj_potential(0.25, 0.5).unwrap(), -1.0);
/// ```
///
/// Invalid input in either argument is an error:
///
/// ```
/// use energy::lj_potential;
///
/// assert!(lj_potential(f64::NAN, 1.0).is_err());
/// assert!(lj_potential(1.0, 0.0).is_err());
/// ```
///
/// # References
///
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From
///   Algorithms to Applications* (2nd ed.), Eq. (3.2.10), p. 41. Academic Press.
pub fn lj_potential(inv_r12: f64, inv_r6: f64) -> Result<f64, &'static str> {
    check_inverse_powers(inv_r12, inv_r6)?;
    Ok(4.0 * (inv_r12 - inv_r6))
}

/// Computes the Lennard-Jones pair virial from precomputed inverse powers of
/// the reduced separation.
///
/// The pair virial is `w = r·f = −r dU/dr`, where `f` is the force along the
/// separation. Differentiating `U*(r*) = 4 (r*⁻¹² − r*⁻⁶)` and multiplying by
/// `−r*` gives
///
/// ```text
/// w(r*) = 48 (1/r*)¹² − 24 (1/r*)⁶ = 24 [ 2 (1/r*)¹² − (1/r*)⁶ ]
/// ```
///
/// in units of `ε`. It is positive when the pair repels, negative when it
/// attracts, and zero at the energy minimum `r* = 2^(1/6)`.
///
/// The total virial `W = Σ_{i<j} w_ij` (each unique pair counted once) gives
/// the pressure through `P V = N T + W/3` in reduced units.
///
/// # Arguments
///
/// * `inv_r12` - `(1/r*)¹²`, the inverse reduced separation to the 12th power.
/// * `inv_r6` - `(1/r*)⁶`, the inverse reduced separation to the 6th power.
///
/// The two values must be consistent (`inv_r12 == inv_r6²`). This is not
/// checked.
///
/// # Errors
///
/// Returns `Err` if either `inv_r12` or `inv_r6` is zero, negative, infinite,
/// or `NaN`.
///
/// # Examples
///
/// At `r* = 1` the pair is repulsive, with `w = 24`:
///
/// ```
/// use energy::lj_virial;
///
/// assert_eq!(lj_virial(1.0, 1.0).unwrap(), 24.0);
/// ```
///
/// At the minimum, `(1/r*)⁶ = 1/2`, the force vanishes and so does `w`:
///
/// ```
/// use energy::lj_virial;
///
/// assert_eq!(lj_virial(0.25, 0.5).unwrap(), 0.0);
/// ```
pub fn lj_virial(inv_r12: f64, inv_r6: f64) -> Result<f64, &'static str> {
    check_inverse_powers(inv_r12, inv_r6)?;
    Ok(24.0 * (2.0 * inv_r12 - inv_r6))
}

/// Computes `((1/r*)¹², (1/r*)⁶)` from the squared reduced separation
/// `dr2 = (r*)²`.
///
/// Only even powers of `r*` appear in the Lennard-Jones energy and virial, so
/// working from `r*²` avoids a `sqrt`. The returned tuple is in the same order
/// as the arguments of [`lj_potential`] and [`lj_virial`], so it can be passed
/// straight through.
///
/// # Arguments
///
/// * `dr2` - Squared separation in units of `σ²`, i.e. `(r/σ)²`.
///
/// # Errors
///
/// Returns `Err` if `dr2` is zero, negative, infinite, or `NaN`.
///
/// Also returns `Err` if the powers would overflow or underflow `f64`, which
/// happens only far outside any physical configuration (roughly `dr2 < 1e-51`
/// or `dr2 > 1e53`). On `Ok`, both values are positive and finite, so
/// [`lj_potential`] and [`lj_virial`] cannot fail on them.
///
/// # Examples
///
/// ```
/// use energy::lj_inverse_powers;
///
/// // r* = 2, so dr2 = 4, (1/r*)¹² = 1/4096 and (1/r*)⁶ = 1/64.
/// let (inv_r12, inv_r6) = lj_inverse_powers(4.0).unwrap();
/// assert_eq!(inv_r12, 1.0 / 4096.0);
/// assert_eq!(inv_r6, 1.0 / 64.0);
/// ```
///
/// ```
/// use energy::lj_inverse_powers;
///
/// assert!(lj_inverse_powers(0.0).is_err());
/// ```
pub fn lj_inverse_powers(dr2: f64) -> Result<(f64, f64), &'static str> {
    if !(dr2 > 0.0 && dr2.is_finite()) {
        return Err("squared separation must be positive and finite");
    }

    let inv_r6 = (1.0 / dr2).powi(3);
    let inv_r12 = inv_r6 * inv_r6;

    check_inverse_powers(inv_r12, inv_r6).map_err(|_| {
        "squared separation is out of range: its inverse powers overflow or underflow"
    })?;

    Ok((inv_r12, inv_r6))
}

/// Computes the kinetic energy `0.5 m |v|²` of a single particle.
///
/// ```text
/// K = 0.5 m (vx² + vy² + vz²)
/// ```
///
/// In reduced units, `v` is in units of `√(ε/m₀)` and `m` in units of a
/// reference mass `m₀`, so the result is in units of `ε`.
///
/// # Arguments
///
/// * `v` - Velocity vector `[vx, vy, vz]`.
/// * `m` - Particle mass.
///
/// # Errors
///
/// Returns `Err` if `m` is zero, negative, infinite, or `NaN`.
///
/// # Examples
///
/// ```
/// use energy::kinetic_energy;
///
/// // 0.5 · 2 · (1² + 2² + 2²) = 9
/// assert_eq!(kinetic_energy([1.0, 2.0, 2.0], 2.0).unwrap(), 9.0);
/// ```
///
/// ```
/// use energy::kinetic_energy;
///
/// assert!(kinetic_energy([1.0; 3], 0.0).is_err());
/// ```
pub fn kinetic_energy(v: [f64; 3], m: f64) -> Result<f64, &'static str> {
    if !(m > 0.0 && m.is_finite()) {
        return Err("mass must be positive and finite");
    }
    let v_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    Ok(0.5 * m * v_sq)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-10 * (1.0 + a.abs().max(b.abs()))
    }

    /// Reference LJ energy as a function of r (not r²).
    fn lj_ref(r: f64) -> f64 {
        let s6 = r.powi(-6);
        4.0 * (s6 * s6 - s6)
    }

    /// Energy straight from the squared separation, via the new API.
    fn lj(dr2: f64) -> Result<f64, &'static str> {
        let (inv_r12, inv_r6) = lj_inverse_powers(dr2)?;
        lj_potential(inv_r12, inv_r6)
    }

    /// Virial straight from the squared separation, via the new API.
    fn virial(dr2: f64) -> Result<f64, &'static str> {
        let (inv_r12, inv_r6) = lj_inverse_powers(dr2)?;
        lj_virial(inv_r12, inv_r6)
    }

    // ------------- Tests for lj_inverse_powers --------------------

    #[test]
    fn inverse_powers_rejects_bad_dr2() {
        for bad in [f64::NAN, 0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(lj_inverse_powers(bad).is_err(), "dr2 = {bad}");
        }
    }

    #[test]
    fn inverse_powers_rejects_overflow_and_underflow() {
        assert!(lj_inverse_powers(1e-60).is_err()); // inv_r12 overflows to inf
        assert!(lj_inverse_powers(1e300).is_err()); // inv_r6 underflows to 0
    }

    #[test]
    fn inverse_powers_are_consistent() {
        for dr2 in [0.8, 1.0, 1.44, 4.0, 25.0] {
            let (inv_r12, inv_r6) = lj_inverse_powers(dr2).unwrap();
            assert!(approx(inv_r12, inv_r6 * inv_r6));
            assert!(approx(inv_r6, dr2.powi(-3)));
        }
    }

    #[test]
    fn tuple_order_matches_argument_order() {
        // r* = 2: swapped powers would give 4(1/64 − 1/4096) ≈ 0.0615 instead.
        let (inv_r12, inv_r6) = lj_inverse_powers(4.0).unwrap();
        let u = lj_potential(inv_r12, inv_r6).unwrap();
        assert!((u - lj_ref(2.0)).abs() < 1e-15);
    }

    // ------------- Tests for lj_potential --------------------

    #[test]
    fn potential_rejects_bad_input_in_either_argument() {
        for bad in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
            assert!(lj_potential(bad, 1.0).is_err(), "inv_r12 = {bad}");
            assert!(lj_potential(1.0, bad).is_err(), "inv_r6 = {bad}");
        }
    }

    #[test]
    fn lennard_jones_matches_known_value() {
        // U at r* = 1.2, so dr2 = 1.44.
        let expected = -0.890965287583;
        assert!((lj(1.44).unwrap() - expected).abs() < 1e-6);
    }

    #[test]
    fn lennard_jones_errors_on_zero_negative_and_nan() {
        assert!(lj(0.0).is_err());
        assert!(lj(-1.0).is_err());
        assert!(lj(f64::NAN).is_err());
    }

    #[test]
    fn lennard_jones_is_zero_at_r_equal_one() {
        assert_eq!(lj(1.0).unwrap(), 0.0);
    }

    #[test]
    fn lennard_jones_minimum_is_minus_one_at_2_to_the_sixth() {
        // r* = 2^(1/6)  =>  dr2 = 2^(1/3), U = -1
        let dr2 = 2f64.powf(1.0 / 3.0);
        assert!(approx(lj(dr2).unwrap(), -1.0));
    }

    #[test]
    fn lennard_jones_is_repulsive_inside_and_attractive_outside_sigma() {
        assert!(lj(0.9 * 0.9).unwrap() > 0.0);
        assert!(lj(1.1 * 1.1).unwrap() < 0.0);
    }

    #[test]
    fn lennard_jones_matches_reference_over_a_range() {
        for r in [0.8, 0.95, 1.0, 1.12, 1.5, 2.0, 2.5, 3.0, 5.0] {
            let got = lj(r * r).unwrap();
            assert!(
                approx(got, lj_ref(r)),
                "r = {r}: got {got}, want {}",
                lj_ref(r)
            );
        }
    }

    #[test]
    fn lennard_jones_decays_to_zero_from_below_at_large_distance() {
        let u = lj(1.0e6).unwrap();
        assert!(u < 0.0 && u.abs() < 1e-15);
    }

    // ------------- Tests for lj_virial --------------------

    #[test]
    fn virial_rejects_bad_input_in_either_argument() {
        for bad in [f64::NAN, 0.0, -1.0, f64::INFINITY] {
            assert!(lj_virial(bad, 1.0).is_err(), "inv_r12 = {bad}");
            assert!(lj_virial(1.0, bad).is_err(), "inv_r6 = {bad}");
        }
    }

    #[test]
    fn virial_is_24_at_sigma_and_zero_at_the_minimum() {
        assert!(approx(virial(1.0).unwrap(), 24.0));
        assert!(approx(virial(2f64.powf(1.0 / 3.0)).unwrap(), 0.0));
    }

    #[test]
    fn virial_sign_follows_force_direction() {
        assert!(virial(0.9 * 0.9).unwrap() > 0.0); // repulsive
        assert!(virial(1.5 * 1.5).unwrap() < 0.0); // attractive
    }

    #[test]
    fn virial_is_minus_r_times_du_dr() {
        // Central finite difference of the reference energy.
        let h = 1e-6;
        for r in [0.9, 1.0, 1.3, 2.0, 2.5] {
            let du_dr = (lj_ref(r + h) - lj_ref(r - h)) / (2.0 * h);
            let w = virial(r * r).unwrap();
            assert!((w + r * du_dr).abs() < 1e-5 * (1.0 + w.abs()), "r = {r}");
        }
    }

    // ------------- Tests for kinetic_energy --------------------

    #[test]
    fn test_kinetic_energy() {
        let ke = kinetic_energy([1.0, 2.0, 2.0], 2.0).unwrap();
        // 0.5 * 2.0 * (1 + 4 + 4) = 9.0
        assert!((ke - 9.0).abs() < 1e-12);
    }

    #[test]
    fn kinetic_energy_of_rest_particle_is_zero() {
        assert_eq!(kinetic_energy([0.0; 3], 3.0).unwrap(), 0.0);
    }

    #[test]
    fn kinetic_energy_is_independent_of_velocity_sign() {
        let a = kinetic_energy([1.0, -2.0, 3.0], 1.5).unwrap();
        let b = kinetic_energy([-1.0, 2.0, -3.0], 1.5).unwrap();
        assert!(approx(a, b));
    }

    #[test]
    fn kinetic_energy_is_linear_in_mass_and_quadratic_in_speed() {
        let base = kinetic_energy([1.0, 1.0, 1.0], 1.0).unwrap();
        assert!(approx(
            kinetic_energy([1.0, 1.0, 1.0], 4.0).unwrap(),
            4.0 * base
        ));
        assert!(approx(
            kinetic_energy([2.0, 2.0, 2.0], 1.0).unwrap(),
            4.0 * base
        ));
    }

    #[test]
    fn kinetic_energy_errors_on_invalid_mass() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(kinetic_energy([1.0; 3], bad).is_err(), "m = {bad}");
        }
    }
}
