from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import lj_sim.experiments as exp

filepath = (
    Path(__file__).resolve().parent
    / "results"
    / "data"
    / "20261209"
    / "experiment_20261209_194208.hdf5"
)
params = exp.load_parameters(filepath, "run_000")
params.print_parameters()
data = exp.read_dataset(filepath, "observables/potential_energy", "run_000")
n = np.arange(data.size)
plt.plot(n, data)
plt.show()
