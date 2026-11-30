use crate::geometry::interatomic_distance_sq;
use crate::interactions::lennard_jones;
/// Per-particle Lennard-Jones energy in reduced units (truncated, no tail
/// correction).
///
/// Each pair energy is split evenly between the two particles, so the sum of
/// the returned vector equals the total pair energy of the system.
///
/// # Arguments
///
/// * `positions` - Particle positions, in units of σ.
/// * `box_len` - Side length of the cubic box, in units of σ.
/// * `cutoff_radius` - Cutoff in units of σ. Pass `0.0` for the default of 2.5.
///
/// # Panics
///
/// Panics (via `interatomic_distance_sq`) if `box_len` is not positive and
/// finite and at least one pair is evaluated.
pub fn particle_energy(
    positions: &[[f64; 3]],
    box_len: f64,
    cutoff_radius: f64,
) -> Result<Vec<f64>, &'static str> {
    let n = positions.len();
    let mut energies = vec![0.0; n];
    // Reduced units (multiples of σ). 0.0 selects the default 2.5.
    let r_c = if cutoff_radius != 0.0 {
        cutoff_radius
    } else {
        2.5
    };
    let r_c2 = r_c * r_c;

    for i in 0..n {
        for j in (i + 1)..n {
            let dr2 = interatomic_distance_sq(positions[i], positions[j], box_len);
            if dr2 > r_c2 {
                continue; // Truncation; Do we need to add tail-correction?
            }
            let u = lennard_jones(dr2)?;
            let half = 0.5 * u; // Only count half so we don't overcount.
            energies[i] += half;
            energies[j] += half;
        }
    }
    Ok(energies)
}

/// Return the full system energy by summing over each particle's energy
/// calculated using the Lennard-Jones potential in `particle_energy`.
pub fn system_energy(energies: &[f64]) -> Result<f64, &'static str> {
    Ok(energies.iter().sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{approx, lj_ref};
    const BOX: f64 = 20.0;

    #[test]
    fn empty_input_gives_empty_energies() {
        assert!(particle_energy(&[], BOX, 0.0).unwrap().is_empty());
    }

    #[test]
    fn single_particle_has_zero_energy() {
        let e = particle_energy(&[[1.0, 2.0, 3.0]], BOX, 0.0).unwrap();
        assert_eq!(e, vec![0.0]);
    }

    #[test]
    fn pair_at_potential_minimum_splits_evenly() {
        let r = 2f64.powf(1.0 / 6.0); // u = -1
        let pos = [[0.0; 3], [r, 0.0, 0.0]];
        let e = particle_energy(&pos, BOX, 0.0).unwrap();
        assert!(approx(e[0], -0.5) && approx(e[1], -0.5));
    }

    #[test]
    fn pair_energy_matches_reference_over_a_range() {
        for r in [0.9, 1.0, 1.3, 2.0, 2.4] {
            let pos = [[0.0; 3], [0.0, r, 0.0]];
            let e = particle_energy(&pos, BOX, 0.0).unwrap();
            assert!(approx(e[0], e[1]));
            assert!(approx(e[0] + e[1], lj_ref(r)));
        }
    }

    #[test]
    fn default_cutoff_is_2_5() {
        let inside = [[0.0; 3], [2.4, 0.0, 0.0]];
        let outside = [[0.0; 3], [2.6, 0.0, 0.0]];
        let e_in = particle_energy(&inside, BOX, 0.0).unwrap();
        let e_out = particle_energy(&outside, BOX, 0.0).unwrap();
        assert!(approx(e_in[0] + e_in[1], lj_ref(2.4)));
        assert_eq!(e_out, vec![0.0, 0.0]);
    }

    #[test]
    fn zero_cutoff_equals_explicit_2_5() {
        let pos = [[0.0; 3], [2.4, 0.0, 0.0], [0.0, 2.9, 0.0]];
        let a = particle_energy(&pos, BOX, 0.0).unwrap();
        let b = particle_energy(&pos, BOX, 2.5).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn explicit_cutoff_overrides_default() {
        // Separation 1.5: cutoff 1.2 excludes it, 1.8 includes it.
        let pos = [[0.0; 3], [1.5, 0.0, 0.0]];
        assert_eq!(particle_energy(&pos, BOX, 1.2).unwrap(), vec![0.0, 0.0]);
        let e = particle_energy(&pos, BOX, 1.8).unwrap();
        assert!(approx(e[0] + e[1], lj_ref(1.5)));
    }

    #[test]
    fn pair_exactly_at_cutoff_is_included() {
        // Condition is `dr2 > r_c2`, so equality is kept.
        // 2.0 and 2.5 are exactly representable, so r² == r_c² exactly.
        for rc in [2.0, 2.5] {
            let pos = [[0.0; 3], [rc, 0.0, 0.0]];
            let e = particle_energy(&pos, BOX, rc).unwrap();
            assert!(approx(e[0] + e[1], lj_ref(rc)));
        }
        // Same for the default cutoff.
        let pos = [[0.0; 3], [2.5, 0.0, 0.0]];
        let e = particle_energy(&pos, BOX, 0.0).unwrap();
        assert!(approx(e[0] + e[1], lj_ref(2.5)));
    }

    #[test]
    fn minimum_image_is_applied() {
        let pos = [[0.4, 0.0, 0.0], [BOX - 0.8, 0.0, 0.0]]; // 1.2 apart via the boundary
        let e = particle_energy(&pos, BOX, 0.0).unwrap();
        assert!(approx(e[0] + e[1], lj_ref(1.2)));
    }

    #[test]
    fn three_particles_sum_pair_contributions() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let e = particle_energy(&pos, BOX, 0.0).unwrap();
        let (d01, d02) = (1.2, 1.5);
        let d12 = (1.2f64 * 1.2 + 1.5 * 1.5).sqrt();
        assert!(approx(e[0], 0.5 * (lj_ref(d01) + lj_ref(d02))));
        assert!(approx(e[1], 0.5 * (lj_ref(d01) + lj_ref(d12))));
        assert!(approx(e[2], 0.5 * (lj_ref(d02) + lj_ref(d12))));
    }

    #[test]
    fn energies_are_translation_invariant() {
        let pos = [[1.0, 1.0, 1.0], [2.1, 1.0, 1.0], [1.0, 2.3, 1.5]];
        let shifted: Vec<[f64; 3]> = pos
            .iter()
            .map(|p| [p[0] + 3.7, p[1] + 3.7, p[2] + 3.7])
            .collect();
        let a = particle_energy(&pos, BOX, 0.0).unwrap();
        let b = particle_energy(&shifted, BOX, 0.0).unwrap();
        assert!(a.iter().zip(&b).all(|(x, y)| approx(*x, *y)));
    }

    #[test]
    fn energies_are_order_independent() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let rev = [pos[2], pos[1], pos[0]];
        let a = particle_energy(&pos, BOX, 0.0).unwrap();
        let b = particle_energy(&rev, BOX, 0.0).unwrap();
        assert!(approx(a[0], b[2]) && approx(a[1], b[1]) && approx(a[2], b[0]));
    }

    #[test]
    fn total_of_per_particle_energies_equals_sum_of_pairs() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let e = particle_energy(&pos, BOX, 0.0).unwrap();
        let d12 = (1.2f64 * 1.2 + 1.5 * 1.5).sqrt();
        let expected = lj_ref(1.2) + lj_ref(1.5) + lj_ref(d12);
        assert!(approx(e.iter().sum::<f64>(), expected));
    }

    #[test]
    fn overlapping_particles_propagate_error() {
        // Relies on lennard_jones returning Err for dr2 = 0.
        let pos = [[1.0; 3], [1.0; 3]];
        assert!(particle_energy(&pos, BOX, 0.0).is_err());
    }

    #[test]
    #[should_panic(expected = "box_len must be positive")]
    fn invalid_box_panics_with_two_particles() {
        // Only panics when at least one pair is evaluated; with n < 2 it is never checked.
        particle_energy(&[[0.0; 3], [1.0; 3]], 0.0, 0.0).ok();
    }

    // ------------- Tests for system_energy --------------------

    #[test]
    fn system_energy_of_empty_is_zero() {
        assert_eq!(system_energy(&[]).unwrap(), 0.0);
    }

    #[test]
    fn system_energy_sums_particle_energies() {
        assert!(approx(system_energy(&[-0.5, -0.5, 0.25]).unwrap(), -0.75));
    }

    #[test]
    fn system_energy_of_pair_at_minimum_is_minus_one() {
        let r = 2f64.powf(1.0 / 6.0);
        let e = particle_energy(&[[0.0; 3], [r, 0.0, 0.0]], BOX, 0.0).unwrap();
        assert!(approx(system_energy(&e).unwrap(), -1.0));
    }
}
