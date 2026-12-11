"""
Attempt to recreate results from https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm to verify
accuracy of program (Case 3 of 4: Near-Coexistence Liquid).

T*          rho*        U* (per atom)   +/-         p*          +/-
8.50E-01    7.76E-01    -5.5121E+00     4.55E-04    6.7714E-03  1.77E-03
"""

from dataclasses import replace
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
STAMP = "liquid_coex"
DATA_DIR = ROOT / "results" / "data" / STAMP
PLOTS_DIR = ROOT / "results" / "plots" / STAMP
for folder in (DATA_DIR, PLOTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)
FILE_DIR = DATA_DIR / "liquid_coex.hdf5"
# endregion

# NIST benchmark targets (T* = 0.85, rho* = 0.776, r_cut* = 3.0 + LRC)
TARGET_U_PER_ATOM = -5.5121
TARGET_U_ERR = 4.55e-4
TARGET_P_RED = 6.7714e-3
TARGET_P_ERR = 1.77e-3
# Liquid first coordination shell peak position (r* ~ 1.09)
EXPECTED_R_PEAK = 1.09

melt_input = MCInput_reduced(  # attempt to melt for 3000 steps
    temperature=2.0,
    density=0.776,
    r_cut=3.0,
    tune_mc=True,
    n_tune_steps=1000,
    max_disp=0.15,
    n_particles=500,
    lattice="FCC",
    jiggle=0.0,
    n_iter=3000,
    n_eq=0,
    n_sample=1,
    seed=42,
)
melt_params = lj.SimulationParameters(melt_input)
init_pos = lj.fcc(melt_params)
myexp = exp.create(FILE_DIR, melt_params, init_pos, name="melt_T2")
myexp.run_MC(run_parameters=melt_params)

prod_params = lj.SimulationParameters(
    replace(melt_input, temperature=0.85, n_eq=2000, n_iter=8000, seed=43)
)
prod_params.print_parameters()
myexp.run_continuation(prod_params, name="liquid_coex")

# Reload production stage and compute reduced observables
params = myexp.load_parameters(run_id="liquid_coex")
u_red = myexp.read_dataset("observables/potential_energy", run_id="liquid_coex")
virial = myexp.read_dataset("observables/virial", run_id="liquid_coex")
traj = myexp.read_dataset("positions/trajectory", run_id="liquid_coex")

steps = np.arange(1, u_red.size + 1) * params.n_sample
u_per_atom = u_red / params.n_particles
u_mean = float(np.mean(u_per_atom))

p_red = np.array(
    [
        pressure(params.n_particles, params.l_box_red, params.temperature_red, float(w))
        for w in virial
    ]
)
p_mean = float(np.mean(p_red))

cv_nk = compute_cv_per_atom(
    u_red=u_red, t_red=params.temperature_red, n_particles=params.n_particles
)
r, g = rg(traj, params.l_box_red, dr=0.02)

print(
    f"\nResult -> u* = {u_mean:+.5f} (NIST {TARGET_U_PER_ATOM:+.5f} +/- {TARGET_U_ERR:.2e}) | "
    f"p* = {p_mean:+.5e} (NIST {TARGET_P_RED:+.5e} +/- {TARGET_P_ERR:.2e}) | "
    f"Cv/(N k_B) = {cv_nk:.3f}"
)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
fig.suptitle(
    rf"NIST Benchmark: Coexistence Liquid ($T^* = {params.temperature_red:.2f}$, $\rho^* = {params.density_red:.3f}$, $r_c^* = {params.r_cut_red:.1f}$)"
)

# Panel 1: Potential energy per particle u* + Cv badge
axes[0].plot(steps, u_per_atom, lw=0.9)
axes[0].axhline(
    u_mean, color="black", ls="--", lw=1.0, label=f"Sim Mean ({u_mean:.4f})"
)
axes[0].axhline(
    TARGET_U_PER_ATOM,
    color="crimson",
    ls=":",
    lw=1.3,
    label=f"NIST ({TARGET_U_PER_ATOM:.4f})",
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
    f"$C_V / (N k_B)$:\n  Sim: {cv_nk:.3f}",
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
    p_mean, color="black", ls="--", lw=1.0, label=f"Sim Mean ({p_mean:+.4f})"
)
axes[1].axhline(
    TARGET_P_RED,
    color="crimson",
    ls=":",
    lw=1.3,
    label=f"NIST ({TARGET_P_RED:+.4f})",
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

# Panel 3: Radial distribution function g(r) + first-shell liquid marker
axes[2].plot(r, g, lw=1.1, label=r"Sim $g(r)$")
axes[2].axhline(1.0, color="gray", ls="--", lw=0.9, label="Ideal gas ($g=1$)")
axes[2].axvline(
    EXPECTED_R_PEAK,
    color="crimson",
    ls=":",
    lw=1.2,
    label=rf"1st shell ($r^* \approx {EXPECTED_R_PEAK:.2f}$)",
)
axes[2].set_xlabel(r"$r / \sigma$")
axes[2].set_ylabel(r"$g(r)$")
axes[2].legend(loc="upper right", fontsize=8)

fig.tight_layout()
fig.savefig(PLOTS_DIR / "verify_nist_liquid_coex.png", dpi=200, bbox_inches="tight")
plt.close(fig)
