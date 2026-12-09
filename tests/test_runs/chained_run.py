# region: imports
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

import lj_sim as lj
from analysis.plotting import plot_positions_3d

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
    # Stage 1: Melt and equilibrate from FCC lattice at T = 30 K
    # ------------------------------------------------------------------
    params_30k = lj.SimulationParameters(
        lj.SIInput(
            n_particles=500,
            temperature=30.0,
            n_iter=7_000,
            n_eq=2_000,  # equilibriation steps to discard from n_iter
            jiggle=0.000,
            seed=42,
        )
    )
    params_30k.print_parameters()
    start_positions = lj.fcc(params_30k)
    exp = lj.Experiment.create(
        DATA_DIR / "experiment.hdf5",
        params_30k,
        start_positions,
        timestamp=True,
    )

    fig, _ = plot_positions_3d(
        start_positions, params_30k.l_box_red, axis_label=r"$\sigma$", view="111"
    )
    fig.savefig(PLOTS_DIR / "Starting_pos.png")
    plt.close(fig)

    res_30k = lj.run_simulation(lj.SimMethod.Mc, start_positions, params_30k)
    exp.save("run_000", lj.SimMethod.Mc, res_30k)
    print(f"[run_000] {res_30k}")

    # ------------------------------------------------------------------
    # Stage 2: Continue from run_000/positions/final at T = 90 K
    # ------------------------------------------------------------------
    params_90k = lj.SimulationParameters(
        lj.SIInput(n_particles=500, temperature=90.0, n_iter=5_000, seed=43, n_eq=0)
    )
    run_id, res = exp.continue_with(params_90k, lj.SimMethod.Mc)
    print(f"[{run_id}] {res}")

    # ------------------------------------------------------------------
    # Stage 3: Continue from run_001/positions/final at T = 200 K
    # ------------------------------------------------------------------
    params_200k = lj.SimulationParameters(
        lj.SIInput(n_particles=500, temperature=200.0, n_iter=5_000, seed=44, n_eq=0)
    )
    run_id, res = exp.continue_with(params_200k, lj.SimMethod.Mc)
    print(f"[{run_id}] {res}")

    # ------------------------------------------------------------------
    # Stage 4: Continue from run_002/positions/final at T = 20 K
    # ------------------------------------------------------------------
    params_20k = lj.SimulationParameters(
        lj.SIInput(n_particles=500, temperature=20.0, n_iter=5_000, seed=45, n_eq=0)
    )
    run_id, res = exp.continue_with(params_20k, lj.SimMethod.Mc)
    print(f"[{run_id}] {res}")


if __name__ == "__main__":
    main()
