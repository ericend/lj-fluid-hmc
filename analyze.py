from datetime import datetime
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from analysis.plotting import plot_positions_3d
from lj_sim import pressure
from modules import experiments

ROOT = Path(__file__).resolve().parent
STAMP = datetime.now().strftime("%Y%m%d")
DATA_DIR = ROOT / "results" / "data" / STAMP
PLOTS_DIR = ROOT / "results" / "plots" / STAMP
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

filepath = Path(
    r"C:\Users\erice\Projects\lj-fluid-hmc\results\data\20261202\experiment_20261202_075036.hdf5"
)
runs = ["run_000", "run_001"]

for run in runs:
    print(f"\n=== {run} ===")
    params = experiments.load_parameters(filepath, run)
    params.print_parameters()

    # Print scalar attributes saved under runs/<run>/results
    with h5py.File(filepath, "r") as h5f:
        res_grp = h5f[f"runs/{run}/results"]
        print("Results attributes:")
        for key, val in res_grp.attrs.items():
            print(f"  {key}: {val}")

    # 1. Plot both initial and final 3D configurations
    initial_pos = experiments.read_dataset(
        filepath, name="positions/initial", run_id=run
    )
    traj = experiments.read_dataset(filepath, name="positions/trajectory", run_id=run)
    for stage, pos in (("initial", initial_pos), ("final", traj[-1])):
        fig, _ = plot_positions_3d(pos, box_length=params.l_box_red, view="111")
        fig.savefig(PLOTS_DIR / f"{stage}_pos_{run}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 2. Compute reduced and SI pressure time series from stored virials
    virials = experiments.read_dataset(filepath, name="observables/virial", run_id=run)
    p_red = np.array(
        [
            pressure(
                params.n_particles, params.l_box_red, params.temperature_red, float(w)
            )
            for w in virials
        ]
    )
    p_si = params.convert_pressure_to_SI(p_red)

    # Scale x-axis by n_sample so ticks reflect actual production sweeps
    sweeps = np.arange(1, len(p_si) + 1) * params.n_sample

    fig2, ax = plt.subplots()
    ax.plot(sweeps, p_si / 1e6, lw=1.0)
    ax.set_title(f"Instantaneous Pressure Evolution ({run})")
    ax.set_xlabel("Production Sweeps")
    ax.set_ylabel("Pressure (MPa)")
    fig2.savefig(PLOTS_DIR / f"pressure_{run}.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig2)
