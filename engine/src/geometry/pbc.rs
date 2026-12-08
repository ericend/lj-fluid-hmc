//! Periodic boundary conditions and minimum image convention.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
/// Wrap a coordinate vector `r` back into the cubic simulation cell `[0, box_length)`.
#[pyfunction]
#[pyo3(signature = (r, box_length))]
pub fn wrap_pbc(r: [f64; 3], box_length: f64) -> PyResult<[f64; 3]> {
    if box_length <= 0.0 {
        return Err(PyValueError::new_err("Box length must be positive"));
    }

    Ok([
        r[0].rem_euclid(box_length),
        r[1].rem_euclid(box_length),
        r[2].rem_euclid(box_length),
    ])
}

/// Squared distance between two particles in a periodic cubic box, using the
/// minimum image convention.
///
/// **All quantities are in reduced units**: positions and `box_len` are
/// multiples of sigma, so the result is `r^2`.
///
/// Each component of the separation `delta = a - b` is wrapped to the nearest
/// periodic image:
///
/// ```text
/// delta <- delta - L · round(delta / L)
/// ```
///
/// so every component lies in `[-L/2, L/2]`. Positions may lie outside the
/// box, since wrapping handles any number of box lengths.
///
/// # Arguments
///
/// * `a`, `b` - Particle `a` and `b` positions `[x, y, z]`, in units of sigma.
/// * `box_len` - Side length of the cubic box, in units of sigma.
///
/// # Panics
///
/// Panics if `box_len` is not positive and finite.
pub fn interatomic_distance_sq(a: [f64; 3], b: [f64; 3], box_len: f64) -> f64 {
    assert!(
        box_len > 0.0 && box_len.is_finite(),
        "box_len must be positive and finite, got {box_len}"
    );

    let inv_box = 1.0 / box_len; // TODO: Move this outside the function, there is no need to recalculate this for each iter.

    let mut dx = a[0] - b[0];
    let mut dy = a[1] - b[1];
    let mut dz = a[2] - b[2];
    // Minimum Image Convention:
    dx -= box_len * (dx * inv_box).round();
    dy -= box_len * (dy * inv_box).round();
    dz -= box_len * (dz * inv_box).round();

    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::close;

    // ------------- Tests for wrap_pbc --------------------

    #[test]
    fn test_wrap_pbc_wraps_positive_and_negative_coordinates() {
        let r = [11.5, -2.5, 0.0];
        let res = wrap_pbc(r, 10.0).unwrap();
        assert!((res[0] - 1.5).abs() < 1e-12);
        assert!((res[1] - 7.5).abs() < 1e-12);
        assert!((res[2] - 0.0).abs() < 1e-12);
    }

    // ------------- Tests for interatomic_distance_sq --------------------
    #[test]
    fn identical_points_have_zero_distance() {
        let p = [1.0, 1.0, 1.0];
        assert_eq!(interatomic_distance_sq(p, p, 1.0), 0.0);
    }

    #[test]
    fn uses_direct_differences_when_components_are_within_half_box() {
        // 3-4-5 triangle: r^2 = 25
        let r2 = interatomic_distance_sq([0.0; 3], [3.0, 4.0, 0.0], 100.0);
        assert!(close(r2, 25.0));
    }

    #[test]
    fn wraps_across_boundary() {
        let r2 = interatomic_distance_sq([0.1, 0.0, 0.0], [9.9, 0.0, 0.0], 10.0);
        assert!(close(r2, 0.04)); // not 9.8^2 = 96.04
    }

    #[test]
    fn minimum_image_applies_boundary_correction_on_all_axes() {
        let r2 = interatomic_distance_sq([0.1; 3], [9.9; 3], 10.0);
        assert!(close(r2, 3.0 * 0.2 * 0.2));
    }

    #[test]
    fn handles_positions_outside_the_box() {
        // 25.1 ≡ 5.1 in a box of 10, which is 0.2 from 4.9
        let r2 = interatomic_distance_sq([25.1, 0.0, 0.0], [4.9, 0.0, 0.0], 10.0);
        assert!(close(r2, 0.04));
    }

    #[test]
    fn periodic_squared_distance_is_symmetric() {
        let a = [0.3, 7.2, 9.9];
        let b = [8.8, 1.1, 0.4];
        assert!(close(
            interatomic_distance_sq(a, b, 10.0),
            interatomic_distance_sq(b, a, 10.0),
        ));
    }

    #[test]
    fn opposite_box_corners_have_maximum_squared_distance() {
        // Max minimum-image distance is √3·L/2, so r² = 3·(L/2)² = 75
        let r2 = interatomic_distance_sq([0.0; 3], [5.0; 3], 10.0);
        assert!(close(r2, 75.0));
    }

    #[test]
    fn sampled_pairs_stay_within_half_box_diagonal() {
        let l = 10.0;
        let max = 3.0 * (l / 2.0) * (l / 2.0);
        let pts = [
            [0.3, 7.2, 9.9],
            [8.8, 1.1, 0.4],
            [-13.0, 22.5, 4.4],
            [5.0; 3],
        ];
        for a in pts {
            for b in pts {
                assert!(interatomic_distance_sq(a, b, l) <= max + 1e-12);
            }
        }
    }

    #[test]
    #[should_panic(expected = "box_len must be positive")]
    fn zero_box_panics() {
        interatomic_distance_sq([0.0; 3], [1.0; 3], 0.0);
    }

    #[test]
    #[should_panic(expected = "box_len must be positive")]
    fn negative_box_panics() {
        interatomic_distance_sq([0.0; 3], [1.0; 3], -1.0);
    }

    #[test]
    #[should_panic(expected = "box_len must be positive")]
    fn nan_box_panics() {
        interatomic_distance_sq([0.0; 3], [1.0; 3], f64::NAN);
    }
}
