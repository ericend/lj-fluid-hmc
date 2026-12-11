
---

#  Monte Carlo simulation for a Lennard-Jones fluid
**SI2530 / FSI3080 HT26 Computational Physics** | KTH | Eric Enderborg | November 2026

## AI Statement
AI tools (primarily Gemini) were used during the development of this project as a Socratic partner and supporting tool for:

Code debugging, syntax assistance, and troubleshooting.
Discussing software architecture and implementation strategies.
Improving documentation, comments, and README formatting.
Clarifying theoretical concepts and numerical methods.
All simulation code, physical models, implementation decisions, and numerical results were reviewed and evaluated by the author. Responsibility for the correctness of the implementation and the presented results remains with the author.

## Project Description

This project implements a standard Metropolis Monte Carlo program to simulate a Lennard-Jones fluid (argon) in the canonical ($NVT$) ensemble. HMC and more will be implemented in the future.

<details>
<summary>Original Assignment</summary>

### 1. Write a Monte Carlo program to simulate a Lennard-Jones fluid (e.g., argon) *.
In the computer labs you have used molecular dynamics simulations to simulate argon.
Write a program that implements Monte Carlo simulations instead. Use periodic boundary
conditions and make the simulations at fixed N, V and T. Calculate energy and pressure.
Depending on your ambition you can make use of cutoffs in the interaction and Verlet
neighbor lists, or you can include interactions with all particles. Use the similar parameters,
densities, and temperatures as you used in the MD lab on argon. Check that you get similar
energy and pressure as in the MD-simulations. Don’t forget the kinetic part of energy and
pressure. Experiment with different ways of sampling obeying detailed balance (different
maximum step lengths in the moves and moving one or several particles at the same time)
and monitor how this affects the acceptance ratio. Start from a system equilibrated at
wrong temperature and see how the choice of the moves affect convergence. Is there some
correlation between acceptance ratio and rate of convergence? (See also the following
project ideas for further things to study.)

### 3. Hybrid (Hamiltonian) Monte Carlo simulation for a Lennard-Jones fluid**.
Implement HMC updates in a Lennard-Jones particle simulation and compare its
efficiency with ordinary Metropolis Monte Carlo moves. HMC stands for Hybrid Monte
Carlo or Hamiltonian Monte Carlo and uses an ordinary velocity Verlet integrator to
propose MCMC moves, which are then accepted or rejected based on a Metropolis
criterion. (See e.g., Frenkel-Smit). Make sure you can reproduce the results of the Argon
lab and, in addition, compute the autocorrelation time to quantitatively compare with
Metropolis MC

</details>

---

## Getting Started

Once you are up and running we recommend looking at `verification tests\NIST benchmarks\verify_nist_vapor_dilute.py` to get an idea of how the modules work and the capabilites of the software.

### Prerequisites
* **Python** $\ge 3.12$
* **Rust toolchain** (`rustc` and `cargo`, install via [rustup.rs](https://rustup.rs/))
* **Maturin** ($\ge 1.7, < 2.0$) for building the PyO3 extension (`lj_hmc._core`)

### 1. Clone the Repository

```bash
git clone https://github.com/ericend/lj-fluid-hmc.git
cd lj-fluid-hmc
```
### 2. Create and Activate a Virtual Environment
```bash
python -m venv .venv
````

#### Linux / macOS
```bash
source .venv/bin/activate
```
#### Windows (Git Bash / MINGW64)
```bash
source .venv/Scripts/activate
```
### 3. Install Dependencies & Build the Rust Physics Kernel
Install the Python dependencies and compile the native Rust extension in release mode (--release is recommended for full simulation speed):
```bash
pip install -r requirements.txt
maturin develop --release
```
### 4.Run Your First Script
The repo contains 4 verification script that are designed to test the software based on NIST (https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm) data.

The scripts are also excellent examples of the basic usage of the software as well as of the experiment building and chaining capabilities that are built in.
```bash
python "verification tests\NIST benchmarks\verify_nist_vapor_dilute.py"
```

Outputs are saved under results/:
* Trajectory & observables (HDF5): results/data/dilute_vapor/dilute_vapor.hdf5

* Diagnostic plot: results/plots/dilute_vapor/verify_nist_dilute_vapor.png
---

## Physical Model

### Lennard-Jones Potential
The macroscopic $N$-particle system interacts via pairwise Lennard-Jones interactions:

$$
U(\mathbf{r}^N) = \sum_{i<j}^N u(r_{ij})
$$

where $r_{ij} = |\mathbf{r}_j - \mathbf{r}_i|$ subject to periodic boundary conditions (minimum image convention). The pair potential is:

$$
u(r) = 4\epsilon \left[ \left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6 \right]
$$

- **Short-range repulsion:** $\propto r^{-12}$ models Pauli exclusion when electron clouds overlap.
- **Long-range attraction:** $\propto r^{-6}$ models attractive London dispersion (induced dipole-dipole fluctuations).
- **Energy scale ($\epsilon$):** Well depth / interaction strength.
- **Length scale ($\sigma$):** Effective atomic collision diameter where $u(\sigma) = 0$.

### Reduced Units
All internal simulation kernels operate in dimensionless reduced Lennard-Jones units:

| Quantity | Reduced Unit | Definition |
| :--- | :---: | :--- |
| **Length** | $r^*$ | $r / \sigma$ |
| **Energy** | $E^*$ | $E / \epsilon$ |
| **Temperature** | $T^*$ | $k_B T / \epsilon$ |
| **Time** | $t^*$ | $t / (\sigma\sqrt{m/\epsilon})$ |
| **Density** | $\rho^*$ | $N \sigma^3 / V$ |
| **Pressure** | $P^*$ | $P \sigma^3 / \epsilon$ |
| **Force** | $F^*$ | $F \sigma / \epsilon$ |

---

## Repo structure
lj-fluid-hmc/
│
├── analysis/                 # Data analysis and visualization
├── docs/                     # Project documentation
├── engine/                   # Rust computational engine
├── lj_sim/                   # Python simulation package
├── tools/                    # Development and utility tools
├── typings/                  # Python type definitions
│
├── verification tests/       # NIST benchmarks and verification
│   └── NIST benchmarks/
│
├── pyproject.toml            # Python package configuration
├── requirements.txt          # Python dependencies
├── README.md
└── .gitignore

## Software Architecture

The project follows a modular architecture combining a high-performance Rust computational engine with a Python simulation framework.

### Computational Engine (`engine/`)

Rust implementation of the computationally intensive physics operations, exposed to Python through PyO3.

### Simulation Package (`lj_sim/`)

Python package providing the simulation interface, parameter management, system initialization, and experiment orchestration.

### Analysis (`analysis/`)

Reusable Python tools for processing simulation results, calculating observables, and generating plots.
(currently quite thin)

### Simulation Runs (`runs/`)

Scripts defining and executing individual simulations and experiments.
(this is gitignored as to not flood the repo)

### Verification (`verification tests/`)

Verification scripts and NIST benchmark comparisons used to validate the physical results.

### Documentation (`docs/`)

Additional project documentation. (also quite thin at the moment)

### Supporting Tools (`tools/`, `typings/`)

Development utilities and Python type definitions.



## Software Architecture

The project follows a modular architecture combining a high-performance Rust computational engine with a Python simulation framework.

### Computational Engine (`engine/`)

Rust implementation of the computationally intensive physics operations, exposed to Python through PyO3.

### Simulation Package (`lj_sim/`)

Python package providing the simulation interface, parameter management, system initialization, and experiment orchestration.

### Analysis (`analysis/`)

Reusable Python tools for processing simulation results, calculating observables, and generating plots.
(currently quite thin)

### Simulation Runs (`runs/`)

Scripts defining and executing individual simulations and experiments.
(this is gitignored as to not flood the repo)

### Verification (`verification tests/`)

Verification scripts and NIST benchmark comparisons used to validate the physical results.

### Documentation (`docs/`)

Additional project documentation. (also quite thin at the moment)

### Supporting Tools (`tools/`, `typings/`)

Development utilities and Python type definitions.

## Preliminary Results & Verification

The implementation is validated against reference data from the
[NIST Lennard-Jones Fluid Database](https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm).

The following figure shows results from a dilute vapor benchmark,
comparing simulated thermodynamic properties against NIST reference
values and examining the radial distribution function.

### NIST Benchmark: Dilute Vapor

Simulation parameters:

- Reduced temperature: $T^* = 0.85$
- Reduced density: $\rho^* = 1.0 \times 10^{-3}$
- Reduced cutoff radius: $r_c^* = 3.0$

![NIST Dilute Vapor Benchmark](docs/images/nist_dilute_vapor.png)

The figure shows:

1. **Potential Energy:** Simulated mean potential energy per atom
   compared with the NIST reference value.
2. **Pressure:** Simulated reduced pressure compared with the
   NIST reference value.
3. **Radial Distribution Function:** The simulated $g(r)$ compared
   with ideal-gas and low-density reference behaviour.
