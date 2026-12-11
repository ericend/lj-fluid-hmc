"""
Attempt to recreate results from https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm to verify
accuracy of program.

T*          rho*        U* (per atom)   +/-         p*          +/-
8.50E-01    1.00E-03    -1.0317E-02     2.34E-05    8.4402E-04  4.66E-08
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import lj_sim as lj
from analysis import compute_cv_per_atom, pressure
from analysis import radial_distribution as rg
from lj_sim.experiments import Experiment as exp
from lj_sim.system import MCInput_reduced

# region: paths
ROOT = Path(__file__).resolve().parent
STAMP = "vapor_dilute"
DATA_DIR = ROOT / "results" / "data" / STAMP
PLOTS_DIR = ROOT / "results" / "plots" / STAMP
for folder in (DATA_DIR, PLOTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)
FILE_DIR = DATA_DIR / "dilute_vapor.hdf5"
# endregion

# NIST benchmark targets (T* = 0.85, rho* = 1.00e-3, r_cut* = 3.0 + LRC(tail))
TARGET_U_PER_ATOM = -1.0317e-2
TARGET_U_ERR = 2.34e-5
TARGET_P_RED = 8.4402e-4
TARGET_P_ERR = 4.66e-8
# Canonical NVT heat capacity: Cv/(N*k_B) = (3/2) + Var(U*)/(N*T*^2) (Frenkel & Smit Eq. 3.5.1).
# Dilute-vapor limit (rho*=1e-3 -> ideal gas): interactions vanish so Var(U*) ≈ 0 -> Cv/(N*k_B) ≈ 1.50.
EXPECTED_CV_NK = 1.50


# ============= Experiment Setup =============

# Basic run parameters
run_input = MCInput_reduced(
    temperature=0.85,
    density=1.0e-3,
    r_cut=3.0,
    tune_mc=True,
    n_tune_steps=1000,
    max_disp=0.15,
    n_particles=500,
    lattice="FCC",
    jiggle=0,
    n_iter=4000,
    n_eq=1000,
    n_sample=1,
    seed=42,
)


params = lj.SimulationParameters(
    run_input
)  # init a parameters object to reuse and pass
params.print_parameters()


init_pos = lj.fcc(
    params
)  # create a FCC lattice with the initial positions based on parameters

# ============= Create and run an experiment =============

myexp = exp.create(
    FILE_DIR, params, init_pos, name="dilute_vapor"
)  # Create an experiment HDF5 file, an experiment file can contain several runs, parameters and also chain runs
myexp.run_MC()  # Run your experiment, this calls the Rust computational kernel and saves the results to your experiment file

# ============= Analyze the results =============
# Reload and compute reduced observables
params = myexp.load_parameters()

# Read the produced datasets from the experiment file
u_red = myexp.read_dataset("observables/potential_energy")
virial = myexp.read_dataset("observables/virial")
traj = myexp.read_dataset("positions/trajectory")

# Calculate values
steps = np.arange(1, u_red.size + 1) * params.n_sample
u_per_atom = u_red / params.n_particles
u_mean = float(np.mean(u_per_atom))


# ------------- Utilize modules to do calculations -------------

# Call on pressure from the analytics module to calculate the pressure based on the virial.
p_red = np.array(
    [
        pressure(params.n_particles, params.l_box_red, params.temperature_red, float(w))
        for w in virial
    ]
)
p_mean = float(np.mean(p_red))

# Call on compute_cv_per_atom from the analytics module to calculate heat capacity
cv_nk = compute_cv_per_atom(
    u_red=u_red, t_red=params.temperature_red, n_particles=params.n_particles
)

# Call on radial_distribution from the analytics module to calculate the radial distribution function.
r, g = rg(traj, params.l_box_red, dr=0.02)
r = np.asarray(r, dtype=np.float64)
g = np.asarray(g, dtype=np.float64)


# ============= Print and Plot results =============
print(
    f"\nResult -> u* = {u_mean:+.5e} (NIST {TARGET_U_PER_ATOM:+.5e} +/- {TARGET_U_ERR:.2e}) | "
    f"p* = {p_mean:+.5e} (NIST {TARGET_P_RED:+.5e} +/- {TARGET_P_ERR:.2e}) | "
    f"Cv/(N k_B) = {cv_nk:.3f}"
)

# 3-panel diagnostic figure matching verification layout
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
fig.suptitle(
    rf"NIST Benchmark: Dilute Vapor ($T^* = {params.temperature_red:.2f}$, $\rho^* = {params.density_red:.1e}$, $r_c^* = {params.r_cut_red:.1f}$)"
)

# Panel 1: Potential energy per particle u* + Cv comparison badge
axes[0].plot(steps, u_per_atom, lw=0.9)
axes[0].axhline(
    u_mean, color="black", ls="--", lw=1.0, label=f"Sim Mean ({u_mean:.4e})"
)
axes[0].axhline(
    TARGET_U_PER_ATOM,
    color="crimson",
    ls=":",
    lw=1.3,
    label=f"NIST ({TARGET_U_PER_ATOM:.4e})",
)
axes[0].axhspan(
    TARGET_U_PER_ATOM - TARGET_U_ERR,
    TARGET_U_PER_ATOM + TARGET_U_ERR,
    color="crimson",
    alpha=0.15,
)
axes[0].text(
    0.04,
    0.06,
    f"$C_V / (N k_B)$:\n  Sim: {cv_nk:.3f}\n  Ideal: {EXPECTED_CV_NK:.2f}",
    transform=axes[0].transAxes,
    fontsize=8.5,
    verticalalignment="bottom",
    bbox={
        "boxstyle": "round,pad=0.3",
        "facecolor": "white",
        "alpha": 0.85,
        "edgecolor": "gray",
    },
)
axes[0].set_xlabel("Production Sweep")
axes[0].set_ylabel(r"Potential Energy per Atom $u^* = U^* / N$")
axes[0].legend(loc="upper right", fontsize=8)

# Panel 2: Instantaneous reduced pressure p* vs. NIST target
axes[1].plot(steps, p_red, lw=0.9)
axes[1].axhline(
    p_mean, color="black", ls="--", lw=1.0, label=f"Sim Mean ({p_mean:.4e})"
)
axes[1].axhline(
    TARGET_P_RED,
    color="crimson",
    ls=":",
    lw=1.3,
    label=f"NIST ({TARGET_P_RED:.4e})",
)
axes[1].axhspan(
    TARGET_P_RED - TARGET_P_ERR,
    TARGET_P_RED + TARGET_P_ERR,
    color="crimson",
    alpha=0.15,
)
axes[1].set_xlabel("Production Sweep")
axes[1].set_ylabel(r"Reduced Pressure $p^*$")
axes[1].legend(loc="upper right", fontsize=8)

# Panel 3: Radial distribution function g(r) + low-density Boltzmann limit exp(-u*(r)/T*)
axes[2].plot(r, g, lw=1.1, label=r"Sim $g(r)$")
axes[2].axhline(1.0, color="gray", ls="--", lw=0.9, label="Ideal gas ($g=1$)")
u_pair = 4.0 * (r**-12 - r**-6)
axes[2].plot(
    r,
    np.exp(-u_pair / params.temperature_red),
    color="crimson",
    ls=":",
    lw=1.2,
    label=r"Low-$\rho$ limit $e^{-u^*(r)/T^*}$",
)
axes[2].set_xlim(0.8, 4.0)
axes[2].set_xlabel(r"$r / \sigma$")
axes[2].set_ylabel(r"$g(r)$")
axes[2].legend(loc="upper right", fontsize=8)

fig.tight_layout()
fig.savefig(PLOTS_DIR / "verify_nist_dilute_vapor.png", dpi=200, bbox_inches="tight")
plt.close(fig)
