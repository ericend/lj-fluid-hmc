from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, cast

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D

from modules import experiments
from modules.analytics.structure import neighbor_counts

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def _draw_box_edges(ax: Axes3D, box_length: float) -> None:
    """Draw the 12 edges of a cubic periodic box ``[0, L]^3``."""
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


def animate_chained_runs(
    filepath: Path,
    out_dir: Path,
    stride: int = 50,
    fps: int = 24,
) -> Path | None:
    """Side-by-side 3D coordination animation + live potential energy tracker."""
    frames_list: list[NDArray[np.float64]] = []
    colors_list: list[NDArray[np.intp]] = []
    u_series_list: list[NDArray[np.float64]] = []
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
                [neighbor_counts(frame, params.l_box_red) for frame in wrapped]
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
    ax3d = cast(Axes3D, fig.add_subplot(121, projection="3d"))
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

    def update(i: int) -> tuple[object, ...]:
        pos = all_frames[i]
        scat._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])  # type: ignore[attr-defined]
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
