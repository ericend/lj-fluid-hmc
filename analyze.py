import shutil
from datetime import datetime
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from analysis.plotting import plot_positions_3d
from lj_sim import pressure
from modules import experiments

ROOT = Path(__file__).resolve().parent
STAMP = datetime.now().strftime("%Y%m%d")
DATA_DIR = ROOT / "results" / "data" / STAMP
PLOTS_DIR = ROOT / "results" / "plots" / STAMP
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def get_latest_experiment(data_dir: Path) -> Path:
    """Return the most recently modified experiment HDF5 file in data_dir."""
    files = sorted(data_dir.glob("experiment*.hdf5"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No experiment HDF5 files found in {data_dir}")
    return files[-1]


def load_final_positions(filepath: Path, run_id: str) -> np.ndarray:
    """Load final coordinates whether stored as positions/trajectory or positions/final."""
    with h5py.File(filepath, "r") as h5f:
        pos_grp = h5f[f"runs/{run_id}/positions"]
        if "trajectory" in pos_grp:
            return np.asarray(pos_grp["trajectory"][-1], dtype=np.float64)
        return np.asarray(pos_grp["final"], dtype=np.float64)


def running_mean(x: np.ndarray) -> np.ndarray:
    """Compute cumulative running average."""
    return np.cumsum(x) / np.arange(1, len(x) + 1)


def compute_cv_per_atom(u_red: np.ndarray, t_red: float, n_particles: int) -> float:
    """Compute C_V / (N * k_B) in NVT from reduced potential energy fluctuations."""
    u_var = float(np.var(u_red, ddof=1))
    return 1.5 + u_var / (n_particles * (t_red**2))


def _draw_box_edges(ax: plt.Axes, box_length: float) -> None:
    """Draw the 12 edges of a cubic periodic box [0, L]^3."""
    corners = np.array(
        [
            [x, y, z]
            for x in (0.0, box_length)
            for y in (0.0, box_length)
            for z in (0.0, box_length)
        ]
    )
    for i in range(len(corners)):
        for j in range(i + 1, len(corners)):
            if np.sum(np.abs(corners[i] - corners[j]) > 0) == 1:
                ax.plot3D(*zip(corners[i], corners[j]), color="k", lw=0.7, alpha=0.45)


def _neighbor_counts(
    positions: np.ndarray, box_l: float, r_shell: float = 1.35
) -> np.ndarray:
    """Count nearest neighbors within r_shell under periodic boundary conditions."""
    diff = positions[:, None, :] - positions[None, :, :]
    diff -= box_l * np.round(diff / box_l)
    dist_sq = np.sum(diff * diff, axis=-1)
    # Exclude self-distance (0.0)
    return np.sum((dist_sq > 0.0) & (dist_sq < r_shell**2), axis=1)


def animate_chained_runs(
    filepath: Path,
    out_dir: Path,
    stride: int = 50,
    fps: int = 24,
) -> Path | None:
    """Side-by-side 3D coordination animation + live potential energy tracker."""
    frames_list: list[np.ndarray] = []
    colors_list: list[np.ndarray] = []
    u_series_list: list[np.ndarray] = []
    labels: list[str] = []
    stage_colors: list[str] = []
    palette = ["#1f77b4", "#ff7f0e", "#d62728", "#17becf"]
    box_l: float | None = None

    with h5py.File(filepath, "r") as h5f:
        for idx, run_id in enumerate(sorted(h5f["runs"].keys())):
            pos_grp = h5f[f"runs/{run_id}/positions"]
            if "trajectory" not in pos_grp:
                continue

            params = experiments.load_parameters(filepath, run_id)
            if box_l is None:
                box_l = params.l_box_red

            traj = np.asarray(pos_grp["trajectory"][::stride], dtype=np.float64)
            u_red = (
                experiments.read_dataset(
                    filepath, name="observables/potential_energy", run_id=run_id
                )[::stride]
                / params.n_particles
            )

            wrapped = np.mod(traj, params.l_box_red)
            frames_list.append(wrapped)
            u_series_list.append(u_red)
            colors_list.extend(
                [_neighbor_counts(frame, params.l_box_red) for frame in wrapped]
            )

            c = palette[idx % len(palette)]
            for f_i in range(len(wrapped)):
                sweep_num = (f_i * stride + 1) * params.n_sample
                labels.append(
                    f"{run_id} | T = {params.temperature_SI:.0f} K | sweep {sweep_num}"
                )
                stage_colors.append(c)

    if not frames_list or box_l is None:
        return None

    all_frames = np.concatenate(frames_list, axis=0)
    all_u = np.concatenate(u_series_list, axis=0)
    frame_indices = np.arange(len(all_frames))

    fig = plt.figure(figsize=(11.5, 5.2))
    ax3d = fig.add_subplot(121, projection="3d")
    ax_u = fig.add_subplot(122)

    # Clean 3D box styling (off-axis [100] view)
    ax3d.set_xlim(0.0, box_l)
    ax3d.set_ylim(0.0, box_l)
    ax3d.set_zlim(0.0, box_l)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.view_init(elev=12.0, azim=18.0)
    ax3d.grid(False)
    for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("none")
    ax3d.set_xlabel(r"$x\ (\sigma)$")
    ax3d.set_ylabel(r"$y\ (\sigma)$")
    ax3d.set_zlabel(r"$z\ (\sigma)$")
    _draw_box_edges(ax3d, box_l)

    scat = ax3d.scatter(
        all_frames[0, :, 0],
        all_frames[0, :, 1],
        all_frames[0, :, 2],
        c=colors_list[0],
        cmap="plasma",
        vmin=4,
        vmax=13,
        s=55,
        edgecolors="k",
        linewidths=0.3,
        alpha=0.9,
        depthshade=False,
    )
    cbar = fig.colorbar(scat, ax=ax3d, shrink=0.68, pad=0.08)
    cbar.set_label(r"Nearest Neighbors ($r < 1.35\,\sigma$)")

    # Right panel: Potential Energy trace + moving vertical cursor
    ax_u.plot(frame_indices, all_u, color="0.35", lw=1.0)
    cursor = ax_u.axvline(0, color=stage_colors[0], lw=2.0)
    dot = ax_u.scatter([0], [all_u[0]], color=stage_colors[0], s=45, zorder=5)
    ax_u.set_xlim(0, len(all_frames) - 1)
    ax_u.set_ylabel(r"Potential Energy $U^*/N$")
    ax_u.set_xlabel(f"Animation Frame (stride = {stride} sweeps)")
    ax_u.set_title("Thermodynamic State Tracker")
    ax_u.grid(True, alpha=0.25)

    title = fig.suptitle(
        labels[0], fontsize=12, fontweight="bold", color=stage_colors[0]
    )
    fig.tight_layout()

    def update(i: int):
        pos = all_frames[i]
        scat._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        scat.set_array(colors_list[i])
        cursor.set_xdata([i, i])
        cursor.set_color(stage_colors[i])
        dot.set_offsets([[i, all_u[i]]])
        dot.set_color(stage_colors[i])
        title.set_text(labels[i])
        title.set_color(stage_colors[i])
        return scat, cursor, dot, title

    anim = FuncAnimation(
        fig, update, frames=len(all_frames), interval=1000 / fps, blit=False
    )

    if shutil.which("ffmpeg") is not None:
        out_path = out_dir / "thermal_cycle_animation.mp4"
        anim.save(out_path, writer=FFMpegWriter(fps=fps, bitrate=2500), dpi=130)
    else:
        out_path = out_dir / "thermal_cycle_animation.gif"
        anim.save(out_path, writer=PillowWriter(fps=fps), dpi=110)

    plt.close(fig)
    return out_path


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
