from datetime import datetime
from pathlib import Path

import lj_sim as lj

# region: paths
ROOT = Path(__file__).resolve().parents[2]
STAMP = datetime.now().strftime("%Y%m%d")
DATA_DIR = ROOT / "results" / "data" / STAMP
PLOTS_DIR = ROOT / "results" / "plots" / STAMP
for folder in (DATA_DIR, PLOTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# endregion
method = lj.SimMethod.Mc  # Regular Monte Carlo method
inputs = lj.SIInput(
    temperature=30,
    tune_mc=True,
    n_particles=500,
    n_iter=1000,
    n_eq=500,
    seed=42,
    n_sample=1,
)
params = lj.SimulationParameters(inputs)
start_pos = lj.fcc(params)

exp = lj.Experiment.create(
    DATA_DIR / "experiment.hdf5",
    params,
    start_pos,
    timestamp=True,
)

results = lj.run_simulation(
    method=method,
    positions=start_pos,
    params=params,
    shifted=True,
    tail_correction=True,
    progress=True,
)
exp.save(
    run_id="run_000",
    method=method,
    results=results,
)
