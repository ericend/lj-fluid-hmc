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
pub fn tail_energy_per_particle(rho: f64, r_c2: f64) -> f64 {
    let inv_r_c3 = 1.0 / (r_c2 * r_c2.sqrt());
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
    u_shift: f64,
    squared_cutoff_radius: f64,
    options: CutoffOptions,
) -> Result<Energetics, &'static str> {
    let n = positions.len();
    let mut energies = vec![0.0; n];
    let mut virial = 0.0;

    for i in 0..n {
        // Hold particle i fixed j < i
        for j in (i + 1)..n {
            // iterate over all other particles
            let dr2 = interatomic_distance_sq(positions[i], positions[j], box_len); // calc. distance to current particle pair ij
            if dr2 > squared_cutoff_radius {
                continue; // simple truncation
            }

            let (inv_r12, inv_r6) = lj_inverse_powers(dr2)?;
            let u = lj_potential(inv_r12, inv_r6)? - u_shift; // shift so that U(r_c*) = 0 to avoid energy discontinuity
            let w = lj_virial(inv_r12, inv_r6)?;

            let half = 0.5 * u; // split the pair energy between the particles so the sum is the total
            energies[i] += half;
            energies[j] += half;
            virial += w;
        }
    }

    if options.tail_correction && n > 0 {
        // apply tail corrections for both energy and pressure.
        let volume = box_len.powi(3);
        let rho = (n as f64) / volume; // number density

        let u_tail = tail_energy_per_particle(rho, squared_cutoff_radius);
        for e in &mut energies {
            *e += u_tail;
        }

        // P = (N T + W/3) / V  =>  W_tail = 3 V P_tail
        virial += 3.0 * volume * tail_pressure(rho, squared_cutoff_radius);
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
    u_shift: f64,
    squared_cutoff_radius: f64,
    options: CutoffOptions,
) -> Result<f64, &'static str> {
    let u_shift = if options.shifted { u_shift } else { 0.0 };

    let mut u = 0.0;
    for (j, pos_j) in positions.iter().enumerate() {
        if j == i {
            continue;
        }
        let dr2 = interatomic_distance_sq(pos_i, *pos_j, box_len);
        if dr2 > squared_cutoff_radius {
            continue; // simple truncation
        }
        let (inv_r12, inv_r6) = lj_inverse_powers(dr2)?;
        u += lj_potential(inv_r12, inv_r6)? - u_shift;
    }
    Ok(u)
}
