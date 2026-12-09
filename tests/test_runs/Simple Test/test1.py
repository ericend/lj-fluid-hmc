from datetime import datetime
from pathlib import Path

import lj_sim as lj

# region: paths
ROOT = Path(__file__).resolve().parent
STAMP = datetime.now().strftime("%Y%m%d")
DATA_DIR = ROOT / "results" / "data" / STAMP
PLOTS_DIR = ROOT / "results" / "plots" / STAMP
for folder in (DATA_DIR, PLOTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# endregion
MC = lj.SimMethod.Mc  # Regular Monte Carlo method
input = lj.MCInput(
    n_particles=500,
    sigma=3.40e-10,
    r_cut=8.5e-10,  # 2.5 * sigma
    epsilon=1.654e-21,
    molar_mass=0.039948,
    tune_mc=True,
    n_sample=1,
    n_iter=1000,
    n_eq=100,
    jiggle=0.0,
    seed=42,
)
params = lj.SimulationParameters(input)
init_pos = lj.fcc(parameters=params)
exp = lj.Experiment.create(
    DATA_DIR / "experiment.hdf5",
    params=params,
    initial_positions=init_pos,
    timestamp=True,
)
exp.run_MC(run_parameters=params)
