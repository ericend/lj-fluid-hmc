# region: imports
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

from analysis.plotting import plot_positions_3d
from lj_sim import SimMethod, SimulationResult, run_simulation
from modules import experiments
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


# helper
def run_continuation(
    exp_path: Path,
    params: SimulationParameters,
    method: SimMethod = SimMethod.Mc,
) -> tuple[str, SimulationResult]:
    """Continue from the last stored run's final positions with new parameters."""
    run_id, start_positions = experiments.prepare_continuation(exp_path, params)
    res = run_simulation(method, start_positions, params)
    experiments.save_stage_results(exp_path, run_id, method, res)
    print(f"[{run_id}] {res}")
    return run_id, res


def main() -> None:
    print(f"Stamp: {STAMP}")

    # ------------------------------------------------------------------
    # Stage 1: Melt and equilibrate from FCC lattice at T = 30 K
    # ------------------------------------------------------------------
    params_30k = SimulationParameters(
        SIInput(
            n_particles=500,
            temperature=30.0,
            n_iter=5_000,
            n_eq=1_000,  # equilibriation steps
            jiggle=0.000,
            seed=42,
        )
    )
    params_30k.print_parameters()
    start_positions = lattice.fcc(params_30k)
    exp_path, run_0 = experiments.create_experiment(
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

    res_30k = run_simulation(SimMethod.Mc, start_positions, params_30k)
    experiments.save_stage_results(exp_path, run_0, SimMethod.Mc, res_30k)
    print(f"[{run_0}] {res_30k}")

    # ------------------------------------------------------------------
    # Stage 2: Continue from run_000/positions/final at T = 90 K
    # ------------------------------------------------------------------
    params_90K = SimulationParameters(SIInput(temperature=90.0, n_iter=5_000, seed=43))
    run_001, _res_90K = run_continuation(exp_path, params_90K, SimMethod.Mc)
    print(run_001)


if __name__ == "__main__":
    main()
