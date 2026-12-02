# region: imports
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis.plotting import plot_positions_3d
from lj_sim import SimMethod, run_simulation
from modules.hdf5_io import save_run
from modules.system_init import lattice
from modules.system_init.parameters import SIInput, SimulationParameters

# endregion

# region: paths
ROOT = Path(__file__).resolve().parent
STAMP = datetime.now().strftime("%Y%m%d")
DATA_DIR = ROOT / "results" / "data" / STAMP
PLOTS_DIR = ROOT / "results" / "plots" / STAMP
for folder in (DATA_DIR, PLOTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# endregion


def main() -> None:
    print(f"Stamp: {STAMP}")

    # ------------------------------------------------------------------
    # Stage 1: Melt and equilibrate from FCC lattice at T = 20 K
    # ------------------------------------------------------------------
    params_20k = SimulationParameters(
        SIInput(temperature=20.0, n_iter=5_000, n_eq=1_000, jiggle=0.000, seed=42)
    )
    params_20k.print_parameters()
    start_positions = lattice.fcc(params_20k)
    exp_path, run_0 = save_run.create_experiment(
        DATA_DIR / "experiment.hdf5",
        params_20k,
        start_positions,
        timestamp=True,
    )

    fig, _ = plot_positions_3d(
        start_positions, params_20k.l_box_red, axis_label=r"$\sigma$", view="111"
    )
    fig.savefig(PLOTS_DIR / "Starting_pos.png")
    plt.close(fig)

    res_20k = run_simulation(SimMethod.Mc, start_positions, params_20k)
    save_run.save_stage_results(exp_path, run_0, SimMethod.Mc, res_20k)
    print(f"[{run_0}] {res_20k}")

    # ------------------------------------------------------------------
    # Stage 2: Continue from run_000/positions/final at T = 90 K
    # ------------------------------------------------------------------
    params_90k = SimulationParameters(
        SIInput(
            temperature=90.0,
            n_iter=4_000,
            n_eq=0,
            max_disp=params_20k.convert_length_to_SI(res_20k.step_size),
            jiggle=0.0,
            seed=43,
        )
    )
    run_1, cont_positions = save_run.prepare_continuation(exp_path, params_90k)

    res_90k = run_simulation(SimMethod.Mc, cont_positions, params_90k)
    save_run.save_stage_results(exp_path, run_1, SimMethod.Mc, res_90k)
    print(f"[{run_1}] {res_90k}")

    # ------------------------------------------------------------------
    # Inspect stored runs and plot final configurations
    # ------------------------------------------------------------------
    for run_id in save_run.list_runs(exp_path):
        p = save_run.load_parameters(exp_path, run_id)
        u_red = save_run.read_dataset(exp_path, "observables/potential_energy", run_id)
        final_positions = save_run.read_dataset(exp_path, "positions/final", run_id)
        print(f"{run_id}: T = {p.temperature_SI:.1f} K | <U*> = {np.mean(u_red):.2f}")

        fig, _ = plot_positions_3d(
            final_positions, p.l_box_red, axis_label=r"$\sigma$", view="010"
        )
        fig.savefig(PLOTS_DIR / f"Final_pos_{run_id}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
