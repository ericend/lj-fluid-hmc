use std::io::{self, Write};
use std::time::{Duration, Instant};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::{ReducedParams, SimulationResult};
use crate::observables::potential::{
    lj_particle_potential_and_virial, particle_i_energy, CutoffOptions,
};

const UPDATE_INTERVAL: Duration = Duration::from_millis(250);
const BAR_WIDTH: usize = 24;

/// Formats a fixed-width ASCII/Unicode progress bar `[████████░░░░░░░░]`.
fn progress_bar(current: usize, total: usize) -> String {
    let filled = (current.min(total) * BAR_WIDTH)
        .checked_div(total)
        .unwrap_or(BAR_WIDTH);
    format!("[{}{}]", "█".repeat(filled), "░".repeat(BAR_WIDTH - filled))
}

/// Attempts one single-particle Metropolis move at constant `N`, `V`, `T` in reduced units.
///
/// Picks a random particle, nudges it within `[-max_disp, +max_disp]^3` (wrapped
/// into `[0, box_len)`), and accepts with probability `min(1, exp(-beta * ΔU*))`.
/// Overlaps (`ΔU* = +∞`) are immediately rejected.
///
/// # Arguments
/// * `positions` - Reduced particle coordinates `[x*, y*, z*]` (`r* = r / σ`).
/// * `box_len` - Reduced simulation box side length `L*` (`L / σ`).
/// * `max_disp` - Reduced maximum step size `Δ_max*` along each axis (`Δ_max / σ`).
/// * `beta` - Reduced inverse temperature `β* = 1 / T*` (`ε / (k_B T)`).
/// * `cutoff_radius` - Reduced interaction cutoff `r_c*` (`r_c / σ`, `None` uses [`DEFAULT_CUTOFF`]).
/// * `options` - Cutoff flags (`shifted` applies; `tail_correction` cancels out at fixed `N, V`).
/// * `rng` - Random number generator.
///
/// # Returns
/// `Ok(true)` if accepted (`positions[i]` updated), `Ok(false)` if rejected,
/// or `Err` if `positions` is empty or `box_len`/`cutoff_radius` are invalid.
///
/// # References
/// * Frenkel & Smit (2002), *Understanding Molecular Simulation*, Ch. 3, Sec. 3.2.1 (Alg. 2, p. 33) & Sec. 3.2.2 (p. 41).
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
        // Metropolis condition
        positions[i] = trial_pos;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Calibrates the maximum trial displacement (`max_disp`) on a scratch copy so
/// the per-sweep Metropolis acceptance rate lands in `[0.30, 0.50]`.
///
/// Tuning runs on a throwaway clone of `initial_positions` before equilibration
/// and production begin.
///
/// # Method
///
/// 1. Clamps `params.max_disp_red` to `[1e-4, 0.5 * l_box_red]` in recued units (the upper
///    bound enforces the minimum image convention).
/// 2. Runs up to `MAX_TUNE_SWEEPS` (`500`) sweeps of `N` single-particle
///    [`mc_move`] attempts on `scratch`.
/// 3. After 20 warm-up sweeps, exits early once the sweep acceptance rate lies
///    in `[0.30, 0.50]`; otherwise scales `max_disp` by `1.05` (if `> 0.50`) or
///    `0.95` (if `< 0.30`).
///
/// # Arguments
///
/// * `initial_positions` - Starting coordinates `[x, y, z]` in units of $\sigma$
///   (left unmodified).
/// * `params` - Reduced simulation parameters (`l_box_red`, `temperature_red`,
///   `r_cut_red`, and initial `max_disp_red`).
/// * `options` - Potential truncation/shift flags forwarded to [`mc_move`].
/// * `progress` - If `true`, prints live tuning progress to `stderr`.
/// * `rng` - Random number generator advanced during tuning.
///
/// # Errors
///
/// Propagates any `Err(&'static str)` from [`mc_move`] (e.g., empty positions
/// or invalid `l_box_red` / `r_cut_red`).
///
/// # References
///
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation* (2nd ed.),
///   Ch. 3, Sec. 3.3.1, pp. 43–46 & p. 55. Academic Press.
fn tune_max_disp<R: Rng + ?Sized>(
    initial_positions: &[[f64; 3]],
    params: &ReducedParams,
    options: CutoffOptions,
    progress: bool,
    rng: &mut R,
) -> Result<f64, &'static str> {
    const MAX_TUNE_SWEEPS: usize = 500;

    let n = initial_positions.len();
    let box_len = params.l_box_red;
    let beta = 1.0 / params.temperature_red;
    let cutoff = Some(params.r_cut_red);

    let mut scratch = initial_positions.to_vec(); // disposable pos.
    let mut max_disp = params.max_disp_red.clamp(1e-4, 0.5 * box_len);
    //Larger steps can still be valid, but they wrap around and can amount to redundant moves.

    let mut last_print = Instant::now();
    let mut final_sweep = 0usize;
    let mut last_acc = 0.0;

    for sweep in 1..=MAX_TUNE_SWEEPS {
        final_sweep = sweep;
        let mut accepted = 0usize;
        for _ in 0..n {
            // do n=number of particles trials
            if mc_move(&mut scratch, box_len, max_disp, beta, cutoff, options, rng)? {
                accepted += 1;
            }
        }

        last_acc = accepted as f64 / n as f64; // last acceptance rate
        if progress && last_print.elapsed() >= UPDATE_INTERVAL {
            let bar = progress_bar(sweep, MAX_TUNE_SWEEPS);
            eprint!(
                "\r[MC Tune] {bar} {sweep:>3}/{MAX_TUNE_SWEEPS} | dr_max = {max_disp:.4} | acc = {:>4.1}%   ",
                100.0 * last_acc // print last acceptance ratio
            );
            let _ = io::stderr().flush();
            last_print = Instant::now();
        }
        // tune the sweep:
        if sweep >= 20 && (0.30..=0.50).contains(&last_acc) {
            break;
        }
        if last_acc > 0.50 {
            // too high
            max_disp = (max_disp * 1.05).min(0.5 * box_len);
        } else if last_acc < 0.30 {
            // too low
            max_disp = (max_disp * 0.95).max(1e-4);
        }
    }

    if progress {
        let bar = progress_bar(final_sweep, final_sweep);
        eprintln!(
            "\r[MC Tune] {bar} {final_sweep}/{final_sweep} sweeps | dr_max = {max_disp:.4} | acc = {:>4.1}%   ",
            100.0 * last_acc
        );
    }

    Ok(max_disp)
}

/// Runs an $NVT$ Metropolis Monte Carlo simulation of a Lennard-Jones fluid in
/// reduced units ($\sigma = 1, \epsilon = 1, k_B = 1$).
///
/// * **Ensemble:** Samples the canonical configurational distribution
///   $\mathcal{N}(\mathbf{r}^N) \propto \exp[-\beta^* U^*(\mathbf{r}^N)]$ with
///   $\beta^* = 1 / T^*$ via random single-particle displacements (`N` moves = 1 sweep).
///
/// # Execution Phases
///
/// * **Validation:**
///   * Checks parameter bounds (`n > 0`, `temperature_red > 0`,
///     `0 < max_disp_red <= l_box_red / 2`, `n_eq < n_iter`, `n_sample >= 1`).
///   * Calls [`lj_particle_potential_and_virial`] upfront to reject invalid
///     cutoff geometry (`r_cut_red > l_box_red / 2`) or overlapping initial
///     particles before entering the simulation loops.
/// * **Step-Size Calibration (optional):**
///   * When `params.tune_mc` is `true`, runs [`tune_max_disp`] on a scratch copy
///     of `positions` to target a `30%–50%` acceptance rate before freezing
///     `max_disp` for the Markov chain.
/// * **Equilibration (`n_eq` sweeps):**
///   * Evolves the Markov chain via [`mc_move`] without recording observables so
///     initial lattice correlations decay.
/// * **Production (`n_iter` sweeps):**
///   * Evolves the Markov chain and tracks the single-move acceptance ratio.
///   * Every `n_sample` sweeps, records a flattened coordinate frame (trajectories) into
///     `trajectory_flat` and evaluates total potential energy and virial via
///     [`lj_particle_potential_and_virial`].
///
/// # Arguments
///
/// * `positions` - Mutable coordinates `[x, y, z]` in reduced units ($\sigma$);
///   updated in place to the final configuration.
/// * `params` - Reduced simulation parameters (`temperature_red`, `l_box_red`,
///   `r_cut_red`, `max_disp_red`, `tune_mc`, `n_eq`, `n_iter`, `n_sample`,
///   `seed`).
/// * `options` - Potential truncation, energy-shift, and long-range tail
///   correction flags.
/// * `progress` - Prints live progress bars to `stderr` when `true`.
///
/// # Returns
///
/// * `Ok(SimulationResult)` containing:
///   * `trajectory_flat`: Row-major flattened coordinates (`n_frames * n * 3`, $\sigma$).
///   * `n_frames`: Number of recorded production frames (`n_iter / n_sample`).
///   * `n_particles`: Particle count `N`.
///   * `potential_energies`: Sampled total potential energies ($\epsilon$).
///   * `virials`: Sampled total virials ($\epsilon$), including tail corrections
///     if enabled in `options`.
///   * `max_disp` / `step_size`: Final maximum displacement ($\sigma$).
///   * `acceptance_ratio`: Fraction of accepted production moves.
///
/// # Errors
///
/// * Returns `Err(&'static str)` if any parameter is out of range, initial
///   geometry/coordinates fail validation, or step-size tuning fails to converge.
///
/// # References
///
/// * Frenkel, D., & Smit, B. (2002). *Understanding Molecular Simulation* (2nd ed.),
///   Ch. 3, Sec. 3.2.1–3.3.1, pp. 31–46 (Algorithms 1–2) & Ch. 5, Sec. 5.2.1,
///   pp. 113–114. Academic Press.
pub fn run_mc(
    positions: &mut [[f64; 3]],
    params: &ReducedParams,
    options: CutoffOptions,
    progress: bool,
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
    lj_particle_potential_and_virial(positions, params.l_box_red, cutoff, options)?; // Validation step.
                                                                                     // If we have errors this will catch it before loops start running

    let mut rng = ChaCha8Rng::seed_from_u64(params.seed); // build rng obj.
    let beta = 1.0 / params.temperature_red; // kb effectively = 1 in reduced units

    // tune max displacement to [30%, 50%]
    let max_disp = if params.tune_mc {
        tune_max_disp(positions, params, options, progress, &mut rng)?
    } else {
        params.max_disp_red
    };

    // 1. Equilibration phase (discarded)
    if params.n_eq > 0 {
        let mut last_print = Instant::now();
        for sweep in 1..=params.n_eq {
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
            if progress && last_print.elapsed() >= UPDATE_INTERVAL {
                let bar = progress_bar(sweep, params.n_eq);
                let pct = 100.0 * sweep as f64 / params.n_eq as f64;
                eprint!("\r[MC Eq]   {bar} {sweep}/{0} ({pct:5.1}%)   ", params.n_eq);
                let _ = io::stderr().flush();
                last_print = Instant::now();
            }
        }
        if progress {
            let bar = progress_bar(params.n_eq, params.n_eq);
            eprintln!("\r[MC Eq]   {bar} {0}/{0} (100.0%)          ", params.n_eq);
        }
    }

    // 2. Production phase
    let mut last_print = Instant::now();
    let n_prod = params.n_iter;
    let n_samples = n_prod / params.n_sample;
    let mut trajectory_flat = Vec::with_capacity(n_samples * n * 3);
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
            // record one frame every n_sample prod sweep
            let energetics =
                lj_particle_potential_and_virial(positions, params.l_box_red, cutoff, options)?;
            for pos in positions.iter() {
                trajectory_flat.extend_from_slice(pos);
            }
            potential_energies.push(energetics.potential_energy());
            virials.push(energetics.virial);
        }

        if progress && last_print.elapsed() >= UPDATE_INTERVAL {
            let bar = progress_bar(sweep, n_prod);
            let pct = 100.0 * sweep as f64 / n_prod as f64;
            let acc = 100.0 * accepted_moves as f64 / (sweep * n) as f64;
            eprint!("\r[MC Prod] {bar} {sweep}/{n_prod} ({pct:5.1}%) | acc = {acc:4.1}%   ");
            let _ = io::stderr().flush();
            last_print = Instant::now();
        }
    }

    let acceptance_ratio = accepted_moves as f64 / (n_prod * n) as f64;
    if progress {
        let bar = progress_bar(n_prod, n_prod);
        eprintln!(
            "\r[MC Prod] {bar} {n_prod}/{n_prod} (100.0%) | acc = {:4.1}%   ",
            100.0 * acceptance_ratio
        );
    }

    Ok(SimulationResult {
        trajectory_flat,
        n_frames: potential_energies.len(),
        n_particles: n,
        potential_energies,
        virials,
        max_disp,
        acceptance_ratio,
        step_size: max_disp,
    })
}
