//! Potential energy and kinetic energy calculations.

/// Compute the unitless Lennard-Jones pair potential for
/// the square of some interatomic distance r*, i.e. `dr2 = (r*)²`.
///
/// Evaluates:
///
/// ```text
/// U(r*) = 4 * [ (1/r*)^12 - (1/r*)^6 ]
/// ```
///
/// where `r*` is the Euclidean norm of the displacement vector in reduced units.
/// # Arguments
///
/// * `dr2` - the squared distance between two particles.
/// # Errors
///
/// Returns `Err` if `dr2` is zero, negative or NaN.
///
/// # References
///
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From Algorithms to Applications* (2nd ed.), Eq. (3.2.10), p. 41. Academic Press.
pub fn lennard_jones(dr2: f64) -> Result<f64, &'static str> {
    if dr2.is_nan() || dr2 <= 0.0 {
        return Err("Lennard-Jones potential requires a positive squared separation");
    }

    let inv_dr2 = 1.0 / dr2;
    let inv_r6 = inv_dr2.powi(3);
    let inv_r12 = inv_r6 * inv_r6;

    Ok(4.0 * (inv_r12 - inv_r6))
}

/// Calculate the kinetic energy `0.5(mv^2)` of a particle with velocity vector `v` and mass `m`.
///
/// # Errors
///
/// Returns `Err` if `m` is zero, negative or NaN.
pub fn kinetic_energy(v: [f64; 3], m: f64) -> Result<f64, &'static str> {
    if m.is_nan() || m <= 0.0 {
        return Err("The mass must be positive");
    }
    let v_sq = v[0].mul_add(v[0], v[1].mul_add(v[1], v[2] * v[2]));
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

    // ------------- Tests for lennard_jones --------------------

    #[test]
    fn test_lennard_jones_floating_point_error() {
        // The expected value is U at r* = 1.2, so dr2 = 1.44.
        // (dr2 = 1.2 would be r* ≈ 1.095 and give ≈ -0.9752.)
        let expected: f64 = -0.890965287583;
        let res = lennard_jones(1.44).expect("r is nonzero");
        assert!((res - expected).abs() < 1e-6);
    }

    #[test]
    fn test_lennard_jones_returns_error_on_zero_r() {
        assert!(lennard_jones(0.0).is_err());
    }

    #[test]
    fn lennard_jones_errors_on_negative_dr2() {
        assert!(lennard_jones(-1.0).is_err());
    }

    #[test]
    fn lennard_jones_errors_on_nan() {
        assert!(lennard_jones(f64::NAN).is_err());
    }

    #[test]
    fn lennard_jones_is_zero_at_r_equal_one() {
        assert_eq!(lennard_jones(1.0).unwrap(), 0.0);
    }

    #[test]
    fn lennard_jones_minimum_is_minus_one_at_2_to_the_sixth() {
        // r* = 2^(1/6)  =>  dr2 = 2^(1/3), U = -1
        let dr2 = 2f64.powf(1.0 / 3.0);
        assert!(approx(lennard_jones(dr2).unwrap(), -1.0));
    }

    #[test]
    fn lennard_jones_is_repulsive_inside_and_attractive_outside_sigma() {
        assert!(lennard_jones(0.9 * 0.9).unwrap() > 0.0);
        assert!(lennard_jones(1.1 * 1.1).unwrap() < 0.0);
    }

    #[test]
    fn lennard_jones_matches_reference_over_a_range() {
        for r in [0.8, 0.95, 1.0, 1.12, 1.5, 2.0, 2.5, 3.0, 5.0] {
            let got = lennard_jones(r * r).unwrap();
            assert!(
                approx(got, lj_ref(r)),
                "r = {r}: got {got}, want {}",
                lj_ref(r)
            );
        }
    }

    #[test]
    fn lennard_jones_decays_to_zero_from_below_at_large_distance() {
        let u = lennard_jones(1.0e6).unwrap();
        assert!(u < 0.0 && u.abs() < 1e-15);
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
    fn kinetic_energy_errors_on_non_positive_or_nan_mass() {
        assert!(kinetic_energy([1.0; 3], 0.0).is_err());
        assert!(kinetic_energy([1.0; 3], -1.0).is_err());
        assert!(kinetic_energy([1.0; 3], f64::NAN).is_err());
    }
}
