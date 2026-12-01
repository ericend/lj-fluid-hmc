use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::{ReducedParams, SimulationResult};
use crate::observables::potential::{
    particle_i_energy, particle_potential_and_virial, CutoffOptions,
};

/// Attempts one single-particle Metropolis displacement in the NVT ensemble.
pub fn mc_move<R: Rng + ?Sized>(
    positions: &mut [[f64; 3]],
    box_len: f64,
    max_disp: f64,
    beta: f64,
    cutoff_radius: Option<f64>,
    options: CutoffOptions,
    rng: &mut R,
) -> Result<bool, &'static str> {
    let n = positions.len();
    if n == 0 {
        return Err("positions must not be empty");
    }

    let i = rng.random_range(0..n);
    let old_pos = positions[i];
    let u_old = particle_i_energy(positions, i, old_pos, box_len, cutoff_radius, options)?;

    let trial_pos = [
        (old_pos[0] + rng.random_range(-max_disp..=max_disp)).rem_euclid(box_len),
        (old_pos[1] + rng.random_range(-max_disp..=max_disp)).rem_euclid(box_len),
        (old_pos[2] + rng.random_range(-max_disp..=max_disp)).rem_euclid(box_len),
    ];

    let u_new = match particle_i_energy(positions, i, trial_pos, box_len, cutoff_radius, options) {
        Ok(u) => u,
        Err(_) => return Ok(false), // exact overlap => U = +inf => reject
    };

    let delta_u = u_new - u_old;
    if delta_u <= 0.0 || rng.random::<f64>() < (-beta * delta_u).exp() {
        positions[i] = trial_pos;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Tunes `max_disp` on a scratch copy so the per-sweep acceptance rate lands in `[0.30, 0.50]`.
fn tune_max_disp<R: Rng + ?Sized>(
    initial_positions: &[[f64; 3]],
    box_len: f64,
    beta: f64,
    initial_max_disp: f64,
    cutoff_radius: Option<f64>,
    options: CutoffOptions,
    rng: &mut R,
) -> Result<f64, &'static str> {
    let n = initial_positions.len();
    let mut scratch = initial_positions.to_vec();
    let mut max_disp = initial_max_disp.clamp(1e-4, 0.5 * box_len);

    for sweep in 1..=500 {
        let mut accepted = 0usize;
        for _ in 0..n {
            if mc_move(
                &mut scratch,
                box_len,
                max_disp,
                beta,
                cutoff_radius,
                options,
                rng,
            )? {
                accepted += 1;
            }
        }

        let acc_rate = accepted as f64 / n as f64;
        if sweep >= 20 && (0.30..=0.50).contains(&acc_rate) {
            break;
        }
        if acc_rate > 0.50 {
            max_disp = (max_disp * 1.05).min(0.5 * box_len);
        } else if acc_rate < 0.30 {
            max_disp = (max_disp * 0.95).max(1e-4);
        }
    }

    Ok(max_disp)
}

/// Runs an NVT Metropolis Monte Carlo simulation (each iteration = 1 sweep of `N` trial moves).
pub fn run_mc(
    positions: &mut [[f64; 3]],
    params: &ReducedParams,
    options: CutoffOptions,
) -> Result<SimulationResult, &'static str> {
    let n = positions.len();
    if n == 0 {
        return Err("positions must not be empty");
    }
    if !(params.temperature_red > 0.0 && params.temperature_red.is_finite()) {
        return Err("temperature_red must be positive and finite");
    }
    if !(params.max_disp_red > 0.0 && params.max_disp_red <= 0.5 * params.l_box_red) {
        return Err("max_disp_red must be in (0, l_box_red / 2]");
    }
    if params.n_eq >= params.n_iter {
        return Err("n_eq must be strictly less than n_iter");
    }
    if params.n_sample == 0 {
        return Err("n_sample must be >= 1");
    }

    let cutoff = Some(params.r_cut_red);
    // Validate box, cutoff, and initial configuration upfront
    particle_potential_and_virial(positions, params.l_box_red, cutoff, options)?;

    let mut rng = ChaCha8Rng::seed_from_u64(params.seed);
    let beta = 1.0 / params.temperature_red;

    let max_disp = if params.tune_mc {
        tune_max_disp(
            positions,
            params.l_box_red,
            beta,
            params.max_disp_red,
            cutoff,
            options,
            &mut rng,
        )?
    } else {
        params.max_disp_red
    };

    // 1. Equilibration phase (discarded)
    for _ in 0..params.n_eq {
        for _ in 0..n {
            mc_move(
                positions,
                params.l_box_red,
                max_disp,
                beta,
                cutoff,
                options,
                &mut rng,
            )?;
        }
    }

    // 2. Production phase
    let n_prod = params.n_iter - params.n_eq;
    let n_samples = n_prod / params.n_sample;
    let mut potential_energies = Vec::with_capacity(n_samples);
    let mut virials = Vec::with_capacity(n_samples);
    let mut accepted_moves = 0usize;

    for sweep in 1..=n_prod {
        for _ in 0..n {
            if mc_move(
                positions,
                params.l_box_red,
                max_disp,
                beta,
                cutoff,
                options,
                &mut rng,
            )? {
                accepted_moves += 1;
            }
        }

        if sweep % params.n_sample == 0 {
            let energetics =
                particle_potential_and_virial(positions, params.l_box_red, cutoff, options)?;
            potential_energies.push(energetics.potential_energy());
            virials.push(energetics.virial);
        }
    }

    let acceptance_ratio = accepted_moves as f64 / (n_prod * n) as f64;

    Ok(SimulationResult {
        positions: positions.to_vec(),
        potential_energies,
        virials,
        acceptance_ratio,
        step_size: max_disp,
    })
}
