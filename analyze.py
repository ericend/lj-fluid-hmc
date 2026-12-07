from datetime import datetime
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from analysis.plotting import plot_positions_3d
from lj_sim import pressure
from modules import experiments
from modules.analytics import (
    animate_chained_runs,
    compute_cv_per_atom,
    get_latest_experiment,
    load_final_positions,
    running_mean,
)

ROOT = Path(__file__).resolve().parent
STAMP = datetime.now().strftime("%Y%m%d")
DATA_DIR = ROOT / "results" / "data" / STAMP
PLOTS_DIR = ROOT / "results" / "plots" / STAMP
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # Point to a specific file or automatically pick the newest run in today's DATA_DIR
    filepath = get_latest_experiment(DATA_DIR)
    print(f"Analyzing: {filepath}")

    with h5py.File(filepath, "r") as h5f:
        runs = sorted(h5f["runs"].keys())

    stage_records: list[dict] = []

    # 2x2 grid for comparing final 3D structures across all 4 temperature stages
    n_runs = len(runs)
    ncols = 2
    nrows = int(np.ceil(n_runs / ncols))
    grid_fig = plt.figure(figsize=(11, 5 * nrows))

    for idx, run in enumerate(runs):
        print(f"\n{'=' * 50}\n=== {run} ===\n{'=' * 50}")
        params = experiments.load_parameters(filepath, run)
        params.print_parameters()

        with h5py.File(filepath, "r") as h5f:
            res_grp = h5f[f"runs/{run}/results"]
            acc_ratio = float(res_grp.attrs.get("acceptance_ratio", np.nan))
            step_size = float(res_grp.attrs.get("final_step_size", np.nan))
            print("Results attributes:")
            for key, val in res_grp.attrs.items():
                print(f"  {key}: {val}")

        # 1. Load observables and compute pressures
        u_red = experiments.read_dataset(
            filepath, name="observables/potential_energy", run_id=run
        )
        virials = experiments.read_dataset(
            filepath, name="observables/virial", run_id=run
        )
        p_red = np.array(
            [
                pressure(
                    params.n_particles,
                    params.l_box_red,
                    params.temperature_red,
                    float(w),
                )
                for w in virials
            ]
        )

        p_mpa = params.convert_pressure_to_SI(p_red) / 1e6
        sweeps = np.arange(1, len(p_mpa) + 1) * params.n_sample

        # 2. Steady-state summary over the second half of the stage
        # (critical because Stages 2-4 run with n_eq=0 right after T jumps)
        half = len(u_red) // 2
        u_mean_red = float(np.mean(u_red[half:]))
        p_mean_mpa = float(np.mean(p_mpa[half:]))
        p_std_mpa = float(np.std(p_mpa[half:], ddof=1))
        cv_kb = compute_cv_per_atom(
            u_red[half:], params.temperature_red, params.n_particles
        )

        print(f"\nTail Summary (last {len(u_red) - half} samples):")
        print(
            f"  T target         : {params.temperature_SI:.1f} K (T* = {params.temperature_red:.4f})"
        )
        print(f"  <U*> / N         : {u_mean_red / params.n_particles:.4f}")
        print(f"  <P>              : {p_mean_mpa:.2f} ± {p_std_mpa:.2f} MPa")
        print(f"  C_V / (N k_B)    : {cv_kb:.3f}")

        # 3. Render final 3D configuration into the multi-stage comparison grid
        final_pos = load_final_positions(filepath, run)
        ax_3d = grid_fig.add_subplot(nrows, ncols, idx + 1, projection="3d")
        plot_positions_3d(
            final_pos,
            box_length=params.l_box_red,
            title=f"{run} | T = {params.temperature_SI:.0f} K (acc={acc_ratio:.1%})",
            axis_label=r"$\sigma$",
            ax=ax_3d,
            view="111",
        )

        stage_records.append(
            {
                "run": run,
                "temp_k": params.temperature_SI,
                "sweeps": sweeps,
                "u_per_atom_red": u_red / params.n_particles,
                "p_mpa": p_mpa,
                "acc_ratio": acc_ratio,
                "step_size": step_size,
            }
        )

    grid_fig.suptitle("Final 3D Configurations Across Thermal Cycle", fontsize=13)
    grid_fig.tight_layout()
    grid_fig.savefig(PLOTS_DIR / "all_stages_3d_grid.png", dpi=150, bbox_inches="tight")
    plt.close(grid_fig)

    # 4. Stitched multi-stage time-series plot (Energy & Pressure across thermal cycle)
    fig, (ax_u, ax_p) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    sweep_offset = 0

    for rec in stage_records:
        x = rec["sweeps"] + sweep_offset
        label = f"{rec['run']} ({rec['temp_k']:.0f} K)"

        # Potential energy per atom (reduced) + stage running mean
        line_u = ax_u.plot(x, rec["u_per_atom_red"], lw=0.8, alpha=0.65, label=label)[0]
        ax_u.plot(
            x, running_mean(rec["u_per_atom_red"]), color=line_u.get_color(), lw=1.8
        )

        # Instantaneous pressure (MPa) + stage running mean
        line_p = ax_p.plot(x, rec["p_mpa"], lw=0.8, alpha=0.65)[0]
        ax_p.plot(x, running_mean(rec["p_mpa"]), color=line_p.get_color(), lw=1.8)

        if sweep_offset > 0:
            ax_u.axvline(sweep_offset, color="k", ls="--", lw=0.8, alpha=0.5)
            ax_p.axvline(sweep_offset, color="k", ls="--", lw=0.8, alpha=0.5)

        sweep_offset = int(x[-1])

    ax_u.set_ylabel(r"Potential Energy $U^*/N$")
    ax_u.set_title("Thermal Cycle Evolution (30 K → 90 K → 200 K → 20 K)")
    ax_u.legend(loc="best", frameon=True)

    ax_p.set_ylabel("Pressure (MPa)")
    ax_p.set_xlabel("Cumulative Production Sweeps")

    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / "thermal_cycle_observables.png", dpi=150, bbox_inches="tight"
    )
    plt.show()
    plt.close(fig)

    # 5. Animate the chained trajectories across all runs
    animate_chained_runs(filepath, PLOTS_DIR, stride=15, fps=20)


if __name__ == "__main__":
    main()
