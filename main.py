# region: imports
from datetime import datetime
from pathlib import Path

from analysis.plotting import plot_positions_3d
from lj_hmc._core import SimMethod, run_simulation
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
    # user input in SI units
    parameters = SimulationParameters(SIInput(seed=42, jiggle=0.050))
    start_positions = lattice.fcc(parameters)

    save_run.create_run_file(
        DATA_DIR / "run.hdf5",
        parameters,
        datasets={"positions/initial": start_positions},
        timestamp=True,
    )

    print(f"Stamp: {STAMP}")
    parameters.print_parameters()

    fig, _ = plot_positions_3d(
        start_positions, parameters.l_box_red, axis_label=r"$\sigma$", view="010"
    )
    fig.savefig(PLOTS_DIR / "Starting_pos.png")

    method = SimMethod.Mc
    results = run_simulation(
        method=method, positions=start_positions, params=parameters
    )
    print(results)


if __name__ == "__main__":
    main()
