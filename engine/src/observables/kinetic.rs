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
    use crate::test_helpers::approx;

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
