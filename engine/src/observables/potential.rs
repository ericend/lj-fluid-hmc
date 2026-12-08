use std::f64::consts::PI;

use super::pressure::tail_pressure;
use crate::geometry::interatomic_distance_sq;
use crate::interactions::{lj_inverse_powers, lj_potential, lj_virial};

/// Default cutoff in units of sigma.
pub const DEFAULT_CUTOFF: f64 = 2.5;

/// Pair-potential cutoff handling options at separation `r_c`.
/// Standard practice for MC is to use `TAIL_CORRECTED` since MC does not rely upon forces whic
/// eliminates the discontinuity-problem.
///
/// The two flags are orthogonal: `shifted` modifies the potential inside
/// `r <= r_c` to eliminate energy jumps, while `tail_correction` adds the
/// analytical mean-field contribution from `r > r_c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CutoffOptions {
    /// Shift the potential so `U(r_c) = 0`, removing the energy discontinuity.
    /// Changes the pair energies inside the cutoff by `-u(r_c)`. A constant
    /// shift (du = 0) has no force, so the virial is unaffected.
    pub shifted: bool,
    /// Add the analytical long-range tail correction for the interaction
    /// *beyond* `r_c`, to the energy (see [`tail_energy_per_particle`]) and to
    /// the virial (see [`tail_pressure`]).
    pub tail_correction: bool,
}

impl CutoffOptions {
    /// Plain spherical truncation: `U(r) = 0` for `r > r_c` with no shift or tail
    /// correction. Leaves a step jump `-u(r_c)` at the cutoff (suitable for MC,
    /// not MD/HMC).
    pub const TRUNCATED: Self = Self {
        shifted: false,
        tail_correction: false,
    };

    /// Truncated and shifted so `U(r_c) = 0` (`u_tr_sh(r) = u(r) - u(r_c)` for
    /// `r <= r_c`). Removes the energy discontinuity and impulsive forces at
    /// `r_c` (standard for MD/HMC).
    pub const SHIFTED: Self = Self {
        shifted: true,
        tail_correction: false,
    };

    /// Plain truncation plus isotropic (`g(r) = 1`) long-range tail corrections
    /// for `r > r_c` added to both energy and virial (standard for MC equations
    /// of state).
    pub const TAIL_CORRECTED: Self = Self {
        shifted: false,
        tail_correction: true,
    };

    /// Truncated and shifted inside `r_c` with analytical long-range tail
    /// corrections added for `r > r_c`. Note: does not undo the `-u(r_c)` shift
    /// for pairs inside `r_c`. (Standard for HMC and MD)
    ///
    /// # References
    /// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From
    ///   Algorithms to Applications* (2nd ed.), Eq. (3.2.9), p. 39. Academic Press.
    pub const SHIFTED_TAIL_CORRECTED: Self = Self {
        shifted: true,
        tail_correction: true,
    };
}

/// Computes the long-range tail correction to the energy **per particle** in reduced units.
///
/// Assumes an isotropic radial distribution (`g(r) = 1`) beyond the cutoff radius `r_c`:
///
/// ```text
/// u_tail = (8/3) π ρ [ (1/3) r_c⁻⁹ − r_c⁻³ ]
/// ```
///
/// Multiplying by `N` gives the total system tail correction `(8/3) π N ρ [...]`.
///
/// # References
///
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation: From Algorithms to Applications* (2nd ed.), Eq. (3.2.5), p. 37. Academic Press.
pub fn tail_energy_per_particle(rho: f64, r_c: f64) -> f64 {
    let inv_r_c3 = 1.0 / r_c.powi(3);
    let inv_r_c9 = inv_r_c3.powi(3);
    (8.0 / 3.0) * PI * rho * ((1.0 / 3.0) * inv_r_c9 - inv_r_c3)
}

/// Per-particle energies and the total virial from a single pass over pairs.
#[derive(Debug, Clone, PartialEq)]
pub struct Energetics {
    /// Energy of each particle in reduced units (`ε`). Each pair energy is
    /// split evenly between its two particles.
    pub particle_energies: Vec<f64>,
    /// Total virial `W = Σ_{i<j} r_ij · f_ij` in reduced units (`ε`). Each
    /// unique pair is counted once. Positive when repulsion dominates.
    pub virial: f64,
}

impl Energetics {
    /// Sums particle potential energy to get the systems total potential energy, in units of `ε`.
    pub fn potential_energy(&self) -> f64 {
        self.particle_energies.iter().sum()
    }
}

/// Per-particle Lennard-Jones energies and the total virial in reduced units,
/// computed in one pass over all unique pairs.
///
/// Each pair is evaluated once with the minimum image convention. The same
/// pairs and cutoff feed both results.
///
/// * **Energy:** each pair energy is split evenly between the two particles,
///   so the sum of `particle_energies` is the total pair energy.
/// * **Virial:** the pair virial `w = −r dU/dr` is summed once per pair, with
///   no split. Together with the kinetic temperature it gives the system pressure
///   (see [`super::pressure::pressure`]).
///
/// # Arguments
///
/// * `positions` - Particle positions [x, y, z], in units of σ.
/// * `box_len` - Side length of the cubic box, in units of σ.
/// * `cutoff_radius` - Cutoff in units of σ. `None` selects [`DEFAULT_CUTOFF`] (2.5).
/// * `options` - How the potential is handled at the cutoff, see [`CutoffOptions`].
///   With `tail_correction`, both the energies and the virial receive their
///   tail terms.
///
/// # Errors
///
/// Returns `Err` if `box_len` is not positive and finite, if the cutoff is not
/// in `(0, box_len / 2]` (minimum image breaks down beyond that), or if a pair
/// separation is zero, `NaN`, or so small that its inverse powers overflow
/// (propagated from `lj_inverse_powers`).
pub fn lj_particle_potential_and_virial(
    positions: &[[f64; 3]],
    box_len: f64,
    cutoff_radius: Option<f64>,
    options: CutoffOptions,
) -> Result<Energetics, &'static str> {
    if !(box_len > 0.0 && box_len.is_finite()) {
        return Err("box_len must be positive and finite");
    }
    let r_c = cutoff_radius.unwrap_or(DEFAULT_CUTOFF);
    if !(r_c > 0.0 && r_c <= 0.5 * box_len) {
        return Err("cutoff_radius must be in (0, box_len / 2]");
    }

    // Energy shift U(r_c), computed once. It does not enter the virial.
    let r_c2 = r_c * r_c;
    let (inv_rc12, inv_rc6) = lj_inverse_powers(r_c2)?;
    let u_shift = if options.shifted {
        lj_potential(inv_rc12, inv_rc6)?
    } else {
        0.0
    };

    let n = positions.len();
    let mut energies = vec![0.0; n];
    let mut virial = 0.0;

    for i in 0..n {
        // Hold particle i fixed
        for j in (i + 1)..n {
            // iterate over all other particles
            let dr2 = interatomic_distance_sq(positions[i], positions[j], box_len); // calc. distance to current particle pair ij
            if dr2 > r_c2 {
                continue; // simple truncation
            }

            let (inv_r12, inv_r6) = lj_inverse_powers(dr2)?;
            let u = lj_potential(inv_r12, inv_r6)? - u_shift; // shift so that U(r_c*) = 0 to avoid energy discontinuity
            let w = lj_virial(inv_r12, inv_r6)?;

            let half = 0.5 * u; // split the pair energy so the sum is the total
            energies[i] += half;
            energies[j] += half;
            virial += w;
        }
    }

    if options.tail_correction && n > 0 {
        // apply tail corrections for both energy and pressure.
        let volume = box_len.powi(3);
        let rho = (n as f64) / volume; // number density

        let u_tail = tail_energy_per_particle(rho, r_c);
        for e in &mut energies {
            *e += u_tail;
        }

        // P = (N T + W/3) / V  =>  W_tail = 3 V P_tail
        virial += 3.0 * volume * tail_pressure(rho, r_c);
    }

    Ok(Energetics {
        particle_energies: energies,
        virial,
    })
}

/// Interaction energy of particle i at candidate position pos_i with all other particles held at their current positions.
///
/// Evaluates `u_i = Σ_{j ≠ i} u(r_ij)` under the minimum image convention,
/// ignoring `positions[i]` in favor of `pos_i` so trial displacements in Monte
/// Carlo moves can be scored without mutating the configuration.
///
/// * **No pair split:** returns the full interaction energy of particle `i`
///   (`2 × particle_energies[i]` from [`lj_particle_potential_and_virial`]), so
///   `u_i(pos_new) − u_i(pos_old)` gives the exact change in total system
///   potential energy.
/// * **Tail corrections:** `options.tail_correction` is ignored
///   because the tail energy depends only on density and cancels out
///   of constant-`N`,-`V` single-particle energy differences.
///
/// # Arguments
///
/// * `positions` - Current particle positions `[x, y, z]`, in units of σ.
/// * `i` - Index of the target particle in `positions` (excluded from the pair sum).
/// * `pos_i` - Position `[x, y, z]` at which to evaluate particle `i`, in units of σ.
/// * `box_len` - Side length of the simulation box, in units of σ.
/// * `cutoff_radius` - Cutoff in units of σ. `None` selects [`DEFAULT_CUTOFF`] (2.5).
/// * `options` - Cutoff handling flags, see [`CutoffOptions`] (`shifted` is applied;
///   `tail_correction` is ignored).
///
/// # Errors
///
/// Returns `Err` if `box_len` is not positive and finite, if `cutoff_radius` is
/// not in `(0, box_len / 2]`, if `i >= positions.len()`, or if a pair separation
/// with `pos_i` is zero, `NaN`, or so small that its inverse powers overflow
/// (propagated from `lj_inverse_powers`).
///
pub fn particle_i_energy(
    positions: &[[f64; 3]],
    i: usize,
    pos_i: [f64; 3],
    box_len: f64,
    cutoff_radius: Option<f64>,
    options: CutoffOptions,
) -> Result<f64, &'static str> {
    if !(box_len > 0.0 && box_len.is_finite()) {
        return Err("box_len must be positive and finite");
    }
    let r_c = cutoff_radius.unwrap_or(DEFAULT_CUTOFF);
    if !(r_c > 0.0 && r_c <= 0.5 * box_len) {
        return Err("cutoff_radius must be in (0, box_len / 2]");
    }
    if i >= positions.len() {
        return Err("particle index out of range");
    }
    let r_c2 = r_c * r_c;
    // TODO: move the squaring outside of the functions (all functions),
    // we are using r_c^2 and r^2 far more often than sqrt(r_c^2) so it would pay off to do the squaring ONCE outside loops.

    let u_shift = if options.shifted {
        let (inv_rc12, inv_rc6) = lj_inverse_powers(r_c2)?;
        lj_potential(inv_rc12, inv_rc6)?
    } else {
        0.0
    };

    let mut u = 0.0;
    for (j, pos_j) in positions.iter().enumerate() {
        if j == i {
            continue;
        }
        let dr2 = interatomic_distance_sq(pos_i, *pos_j, box_len);
        if dr2 > r_c2 {
            continue; // simple truncation
        }
        let (inv_r12, inv_r6) = lj_inverse_powers(dr2)?;
        u += lj_potential(inv_r12, inv_r6)? - u_shift;
    }
    Ok(u)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{approx, lj_ref};

    const BOX: f64 = 20.0;

    /// Pair virial as a function of r (not r²): w = −r dU/dr.
    fn w_ref(r: f64) -> f64 {
        24.0 * (2.0 * r.powi(-12) - r.powi(-6))
    }

    /// Truncated per-particle energies in the standard test box.
    fn trunc_energies(pos: &[[f64; 3]], rc: Option<f64>) -> Vec<f64> {
        lj_particle_potential_and_virial(pos, BOX, rc, CutoffOptions::TRUNCATED)
            .unwrap()
            .particle_energies
    }

    /// Full Energetics result in the standard test box.
    fn full(pos: &[[f64; 3]], rc: Option<f64>, o: CutoffOptions) -> Energetics {
        lj_particle_potential_and_virial(pos, BOX, rc, o).unwrap()
    }

    // ------------- Basic behaviour (truncated) --------------------

    #[test]
    fn empty_input_gives_empty_energies() {
        assert!(trunc_energies(&[], None).is_empty());
    }

    #[test]
    fn single_particle_has_zero_energy() {
        assert_eq!(trunc_energies(&[[1.0, 2.0, 3.0]], None), vec![0.0]);
    }

    #[test]
    fn pair_at_potential_minimum_splits_evenly() {
        let r = 2f64.powf(1.0 / 6.0); // u = -1
        let e = trunc_energies(&[[0.0; 3], [r, 0.0, 0.0]], None);
        assert!(approx(e[0], -0.5) && approx(e[1], -0.5));
    }

    #[test]
    fn pair_energy_matches_reference_over_a_range() {
        for r in [0.9, 1.0, 1.3, 2.0, 2.4] {
            let e = trunc_energies(&[[0.0; 3], [0.0, r, 0.0]], None);
            assert!(approx(e[0], e[1]));
            assert!(approx(e[0] + e[1], lj_ref(r)));
        }
    }

    #[test]
    fn minimum_image_is_applied() {
        let pos = [[0.4, 0.0, 0.0], [BOX - 0.8, 0.0, 0.0]]; // 1.2 apart via the boundary
        let e = trunc_energies(&pos, None);
        assert!(approx(e[0] + e[1], lj_ref(1.2)));
    }

    #[test]
    fn three_particles_sum_pair_contributions() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let e = trunc_energies(&pos, None);
        let (d01, d02) = (1.2, 1.5);
        let d12 = (1.2f64 * 1.2 + 1.5 * 1.5).sqrt();
        assert!(approx(e[0], 0.5 * (lj_ref(d01) + lj_ref(d02))));
        assert!(approx(e[1], 0.5 * (lj_ref(d01) + lj_ref(d12))));
        assert!(approx(e[2], 0.5 * (lj_ref(d02) + lj_ref(d12))));
    }

    #[test]
    fn total_of_per_particle_energies_equals_sum_of_pairs() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let out = full(&pos, None, CutoffOptions::TRUNCATED);
        let d12 = (1.2f64 * 1.2 + 1.5 * 1.5).sqrt();
        let expected = lj_ref(1.2) + lj_ref(1.5) + lj_ref(d12);
        assert!(approx(out.potential_energy(), expected));
    }

    #[test]
    fn energies_are_translation_invariant() {
        let pos = [[1.0, 1.0, 1.0], [2.1, 1.0, 1.0], [1.0, 2.3, 1.5]];
        let shifted: Vec<[f64; 3]> = pos
            .iter()
            .map(|p| [p[0] + 3.7, p[1] + 3.7, p[2] + 3.7])
            .collect();
        let a = trunc_energies(&pos, None);
        let b = trunc_energies(&shifted, None);
        assert!(a.iter().zip(&b).all(|(x, y)| approx(*x, *y)));
    }

    #[test]
    fn energies_are_order_independent() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let rev = [pos[2], pos[1], pos[0]];
        let a = trunc_energies(&pos, None);
        let b = trunc_energies(&rev, None);
        assert!(approx(a[0], b[2]) && approx(a[1], b[1]) && approx(a[2], b[0]));
    }

    // ------------- Cutoff --------------------

    #[test]
    fn default_cutoff_is_2_5() {
        let e_in = trunc_energies(&[[0.0; 3], [2.4, 0.0, 0.0]], None);
        let e_out = trunc_energies(&[[0.0; 3], [2.6, 0.0, 0.0]], None);
        assert!(approx(e_in[0] + e_in[1], lj_ref(2.4)));
        assert_eq!(e_out, vec![0.0, 0.0]);
    }

    #[test]
    fn none_cutoff_equals_explicit_default() {
        let pos = [[0.0; 3], [2.4, 0.0, 0.0], [0.0, 2.9, 0.0]];
        assert_eq!(
            trunc_energies(&pos, None),
            trunc_energies(&pos, Some(DEFAULT_CUTOFF))
        );
    }

    #[test]
    fn explicit_cutoff_overrides_default() {
        // Separation 1.5: cutoff 1.2 excludes it, 1.8 includes it.
        let pos = [[0.0; 3], [1.5, 0.0, 0.0]];
        assert_eq!(trunc_energies(&pos, Some(1.2)), vec![0.0, 0.0]);
        let e = trunc_energies(&pos, Some(1.8));
        assert!(approx(e[0] + e[1], lj_ref(1.5)));
    }

    #[test]
    fn pair_exactly_at_cutoff_is_included() {
        // Condition is `dr2 > r_c2`, so equality is kept.
        for rc in [2.0, 2.5] {
            let e = trunc_energies(&[[0.0; 3], [rc, 0.0, 0.0]], Some(rc));
            assert!(approx(e[0] + e[1], lj_ref(rc)));
        }
        let e = trunc_energies(&[[0.0; 3], [2.5, 0.0, 0.0]], None);
        assert!(approx(e[0] + e[1], lj_ref(2.5)));
    }

    // ------------- Input validation --------------------

    #[test]
    fn invalid_cutoff_is_rejected() {
        let pos = [[0.0; 3], [1.5, 0.0, 0.0]];
        for rc in [0.0, -1.0, f64::NAN, f64::INFINITY, 10.0001] {
            let r = lj_particle_potential_and_virial(&pos, BOX, Some(rc), CutoffOptions::TRUNCATED);
            assert!(r.is_err(), "cutoff {rc} should be rejected");
        }
    }

    #[test]
    fn cutoff_of_exactly_half_box_is_accepted() {
        let pos = [[0.0; 3], [1.5, 0.0, 0.0]];
        assert!(
            lj_particle_potential_and_virial(&pos, BOX, Some(10.0), CutoffOptions::TRUNCATED)
                .is_ok()
        );
    }

    #[test]
    fn default_cutoff_larger_than_half_box_is_rejected() {
        // Half box = 2.0 < 2.5
        let pos = [[0.0; 3], [1.0, 0.0, 0.0]];
        assert!(
            lj_particle_potential_and_virial(&pos, 4.0, None, CutoffOptions::TRUNCATED).is_err()
        );
    }

    #[test]
    fn invalid_box_is_rejected_for_any_particle_count() {
        let configs: [&[[f64; 3]]; 3] = [&[], &[[0.0; 3]], &[[0.0; 3], [1.0; 3]]];
        for box_len in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for pos in configs {
                let r = lj_particle_potential_and_virial(
                    pos,
                    box_len,
                    Some(1.0),
                    CutoffOptions::TRUNCATED,
                );
                assert!(r.is_err(), "box {box_len}, n = {}", pos.len());
            }
        }
    }

    #[test]
    fn overlapping_particles_propagate_error_for_every_option_combination() {
        let pos = [[1.0; 3], [1.0; 3]];
        for t in [
            CutoffOptions::TRUNCATED,
            CutoffOptions::TAIL_CORRECTED,
            CutoffOptions::SHIFTED,
            CutoffOptions::SHIFTED_TAIL_CORRECTED,
        ] {
            assert!(lj_particle_potential_and_virial(&pos, BOX, None, t).is_err());
        }
    }

    #[test]
    fn nan_coordinate_is_an_error_not_a_skipped_pair() {
        let pos = [[0.0; 3], [f64::NAN, 0.0, 0.0]];
        assert!(
            lj_particle_potential_and_virial(&pos, BOX, None, CutoffOptions::TRUNCATED).is_err()
        );
    }

    // ------------- Shifted potential --------------------

    #[test]
    fn shifted_pair_energy_is_reference_minus_value_at_cutoff() {
        let (rc, r) = (2.5, 1.3);
        let pos = [[0.0; 3], [r, 0.0, 0.0]];
        let out = full(&pos, Some(rc), CutoffOptions::SHIFTED);
        assert!(approx(out.potential_energy(), lj_ref(r) - lj_ref(rc)));
    }

    #[test]
    fn shifted_energy_is_zero_at_the_cutoff() {
        let pos = [[0.0; 3], [2.0, 0.0, 0.0]];
        let out = full(&pos, Some(2.0), CutoffOptions::SHIFTED);
        assert_eq!(out.particle_energies, vec![0.0, 0.0]);
    }

    #[test]
    fn shifted_energy_is_continuous_across_the_cutoff() {
        let rc = 2.5;
        let just_inside = [[0.0; 3], [rc - 1e-9, 0.0, 0.0]];
        let just_outside = [[0.0; 3], [rc + 1e-9, 0.0, 0.0]];
        let a = full(&just_inside, Some(rc), CutoffOptions::SHIFTED);
        let b = full(&just_outside, Some(rc), CutoffOptions::SHIFTED);
        assert!(a.potential_energy().abs() < 1e-8);
        assert_eq!(b.particle_energies, vec![0.0, 0.0]);
    }

    #[test]
    fn shifted_differs_from_truncated_by_one_constant_per_pair() {
        // All three pairs lie inside the cutoff, so total shifts by 3 * u(r_c).
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let rc = 2.5;
        let t = full(&pos, Some(rc), CutoffOptions::TRUNCATED).potential_energy();
        let s = full(&pos, Some(rc), CutoffOptions::SHIFTED).potential_energy();
        assert!(approx(s, t - 3.0 * lj_ref(rc)));
    }

    // ------------- Tail correction --------------------

    #[test]
    fn tail_formula_matches_hand_computed_value() {
        let (rho, rc) = (0.8, 2.5);
        let expected = (8.0 / 3.0) * PI * rho * ((1.0 / 3.0) * 2.5f64.powi(-9) - 2.5f64.powi(-3));
        assert!(approx(tail_energy_per_particle(rho, rc), expected));
    }

    #[test]
    fn tail_is_negative_for_typical_cutoff_and_vanishes_at_zero_density() {
        assert!(tail_energy_per_particle(0.8, 2.5) < 0.0);
        assert_eq!(tail_energy_per_particle(0.0, 2.5), 0.0);
    }

    #[test]
    fn tail_corrected_adds_n_times_the_per_particle_tail() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let n = pos.len() as f64;
        let rc = 2.5;
        let t = full(&pos, Some(rc), CutoffOptions::TRUNCATED).potential_energy();
        let tc = full(&pos, Some(rc), CutoffOptions::TAIL_CORRECTED).potential_energy();
        let rho = n / BOX.powi(3);
        assert!(approx(tc, t + n * tail_energy_per_particle(rho, rc)));
    }

    #[test]
    fn tail_scales_linearly_with_density() {
        let pos = [[0.0; 3], [3.0, 0.0, 0.0]];
        let small =
            lj_particle_potential_and_virial(&pos, 20.0, Some(2.5), CutoffOptions::TAIL_CORRECTED)
                .unwrap()
                .particle_energies;
        let large =
            lj_particle_potential_and_virial(&pos, 40.0, Some(2.5), CutoffOptions::TAIL_CORRECTED)
                .unwrap()
                .particle_energies;
        assert!(approx(small[0], 8.0 * large[0]));
    }

    #[test]
    fn tail_corrected_empty_input_is_ok() {
        let out = full(&[], None, CutoffOptions::TAIL_CORRECTED);
        assert!(out.particle_energies.is_empty());
        assert_eq!(out.potential_energy(), 0.0);
    }

    // ------------- Shifted + tail combined --------------------

    #[test]
    fn default_options_are_plain_truncation() {
        assert_eq!(CutoffOptions::default(), CutoffOptions::TRUNCATED);
    }

    #[test]
    fn shift_and_tail_are_independent_and_additive() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let n = pos.len() as f64;
        let rc = 2.5;
        let total = |o: CutoffOptions| -> f64 { full(&pos, Some(rc), o).potential_energy() };

        let base = total(CutoffOptions::TRUNCATED);
        let shift = total(CutoffOptions::SHIFTED) - base;
        let tail = total(CutoffOptions::TAIL_CORRECTED) - base;
        let both = total(CutoffOptions::SHIFTED_TAIL_CORRECTED) - base;
        assert!(approx(both, shift + tail));
        assert!(approx(shift, -3.0 * lj_ref(rc)));
        assert!(approx(
            tail,
            n * tail_energy_per_particle(n / BOX.powi(3), rc)
        ));
    }

    // ------------- Energetics::potential_energy --------------------

    #[test]
    fn potential_energy_of_empty_is_zero() {
        let out = Energetics {
            particle_energies: vec![],
            virial: 0.0,
        };
        assert_eq!(out.potential_energy(), 0.0);
    }

    #[test]
    fn potential_energy_sums_particle_energies() {
        let out = Energetics {
            particle_energies: vec![-0.5, -0.5, 0.25],
            virial: 0.0,
        };
        assert!(approx(out.potential_energy(), -0.75));
    }

    #[test]
    fn potential_energy_of_pair_at_minimum_is_minus_one() {
        let r = 2f64.powf(1.0 / 6.0);
        let out = full(&[[0.0; 3], [r, 0.0, 0.0]], None, CutoffOptions::TRUNCATED);
        assert!(approx(out.potential_energy(), -1.0));
    }

    // ------------- Virial --------------------

    #[test]
    fn pair_virial_matches_reference_over_a_range() {
        for r in [0.9, 1.0, 1.3, 2.0, 2.4] {
            let out = full(&[[0.0; 3], [0.0, r, 0.0]], None, CutoffOptions::TRUNCATED);
            assert!(approx(out.virial, w_ref(r)), "r = {r}");
        }
    }

    #[test]
    fn virial_is_24_at_sigma_and_zero_at_the_minimum() {
        let at_sigma = full(&[[0.0; 3], [1.0, 0.0, 0.0]], None, CutoffOptions::TRUNCATED);
        assert!(approx(at_sigma.virial, 24.0));

        let r = 2f64.powf(1.0 / 6.0);
        let at_min = full(&[[0.0; 3], [r, 0.0, 0.0]], None, CutoffOptions::TRUNCATED);
        assert!(approx(at_min.virial, 0.0));
    }

    #[test]
    fn virial_sums_over_unique_pairs_without_a_half() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let d12 = (1.2f64 * 1.2 + 1.5 * 1.5).sqrt();
        let expected = w_ref(1.2) + w_ref(1.5) + w_ref(d12);
        let out = full(&pos, None, CutoffOptions::TRUNCATED);
        assert!(approx(out.virial, expected));
    }

    #[test]
    fn pair_beyond_cutoff_has_no_virial() {
        let out = full(&[[0.0; 3], [3.0, 0.0, 0.0]], None, CutoffOptions::TRUNCATED);
        assert_eq!(out.virial, 0.0);
    }

    #[test]
    fn virial_uses_the_minimum_image() {
        let pos = [[0.4, 0.0, 0.0], [BOX - 0.8, 0.0, 0.0]]; // 1.2 apart via the boundary
        let out = full(&pos, None, CutoffOptions::TRUNCATED);
        assert!(approx(out.virial, w_ref(1.2)));
    }

    #[test]
    fn shift_does_not_change_the_virial() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let a = full(&pos, Some(2.5), CutoffOptions::TRUNCATED);
        let b = full(&pos, Some(2.5), CutoffOptions::SHIFTED);
        assert!(approx(a.virial, b.virial));
    }

    #[test]
    fn virial_equals_minus_energy_derivative_under_uniform_scaling() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let energy_at = |s: f64| -> f64 {
            let scaled: Vec<[f64; 3]> =
                pos.iter().map(|p| [p[0] * s, p[1] * s, p[2] * s]).collect();
            lj_particle_potential_and_virial(&scaled, BOX * s, Some(2.5), CutoffOptions::TRUNCATED)
                .unwrap()
                .potential_energy()
        };
        let h = 1e-6;
        let du_ds = (energy_at(1.0 + h) - energy_at(1.0 - h)) / (2.0 * h);
        let w = full(&pos, Some(2.5), CutoffOptions::TRUNCATED).virial;
        assert!((w + du_ds).abs() < 1e-5 * (1.0 + w.abs()));
    }

    #[test]
    fn empty_and_single_particle_have_zero_virial() {
        assert_eq!(full(&[], None, CutoffOptions::TRUNCATED).virial, 0.0);
        assert_eq!(
            full(&[[1.0; 3]], None, CutoffOptions::TRUNCATED).virial,
            0.0
        );
    }

    #[test]
    fn tail_corrected_virial_adds_three_v_times_tail_pressure() {
        let rc = 2.5;
        let out = full(
            &[[0.0; 3], [3.0, 0.0, 0.0]],
            Some(rc),
            CutoffOptions::TAIL_CORRECTED,
        );
        let volume = BOX.powi(3);
        let rho = 2.0 / volume;
        assert!(approx(out.virial, 3.0 * volume * tail_pressure(rho, rc)));
    }

    #[test]
    fn shifted_tail_corrected_virial_equals_tail_corrected_virial() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let a = full(&pos, Some(2.5), CutoffOptions::TAIL_CORRECTED);
        let b = full(&pos, Some(2.5), CutoffOptions::SHIFTED_TAIL_CORRECTED);
        assert!(approx(a.virial, b.virial));
    }

    // ------------- particle_i_energy --------------------

    #[test]
    fn particle_i_energy_is_twice_half_split_particle_energy() {
        let pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0], [4.0, 0.0, 0.0]];
        for opts in [CutoffOptions::TRUNCATED, CutoffOptions::SHIFTED] {
            let full_e = full(&pos, Some(2.5), opts).particle_energies;
            for (i, &p) in pos.iter().enumerate() {
                let ui = particle_i_energy(&pos, i, p, BOX, Some(2.5), opts).unwrap();
                assert!(approx(ui, 2.0 * full_e[i]), "mismatch at i = {i}");
            }
        }
    }

    #[test]
    fn particle_i_trial_move_matches_delta_system_energy() {
        let mut pos = [[0.0; 3], [1.2, 0.0, 0.0], [0.0, 1.5, 0.0]];
        let new_pos_1 = [1.1, 0.2, -0.1];

        for opts in [
            CutoffOptions::TRUNCATED,
            CutoffOptions::SHIFTED,
            CutoffOptions::TAIL_CORRECTED,
        ] {
            let u_old = particle_i_energy(&pos, 1, pos[1], BOX, Some(2.5), opts).unwrap();
            let u_new = particle_i_energy(&pos, 1, new_pos_1, BOX, Some(2.5), opts).unwrap();
            let e_before = full(&pos, Some(2.5), opts).potential_energy();

            pos[1] = new_pos_1;
            let e_after = full(&pos, Some(2.5), opts).potential_energy();
            pos[1] = [1.2, 0.0, 0.0]; // reset

            assert!(approx(u_new - u_old, e_after - e_before));
        }
    }

    #[test]
    fn particle_i_energy_validates_inputs() {
        let pos = [[0.0; 3], [1.5, 0.0, 0.0]];
        // Out-of-bounds index (including empty positions)
        assert!(particle_i_energy(&pos, 2, [0.0; 3], BOX, None, CutoffOptions::TRUNCATED).is_err());
        assert!(particle_i_energy(&[], 0, [0.0; 3], BOX, None, CutoffOptions::TRUNCATED).is_err());
        // Invalid box and cutoff
        assert!(particle_i_energy(&pos, 0, [0.0; 3], 0.0, None, CutoffOptions::TRUNCATED).is_err());
        assert!(
            particle_i_energy(&pos, 0, [0.0; 3], BOX, Some(10.1), CutoffOptions::TRUNCATED)
                .is_err()
        );
        // Overlap with another particle
        assert!(particle_i_energy(
            &pos,
            0,
            [1.5, 0.0, 0.0],
            BOX,
            None,
            CutoffOptions::TRUNCATED
        )
        .is_err());
    }
}
