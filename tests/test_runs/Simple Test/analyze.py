from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import analysis.mechanics as mec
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

trajectories = exp.read_dataset(filepath, "positions/trajectory")
box_length = params.l_box_red
dr = 0.02
g_all = []
for frame in trajectories:
    r, g = mec.radial_distribution(frame, box_length, dr)
    g_all.append(g)

g_avg = np.mean(g_all, axis=0)
plt.plot(r, g_avg)
plt.xlabel("r")
plt.ylabel("g(r)")
plt.axhline(1.0, color="gray", linestyle="--")  # ideal-gas level
plt.show()
