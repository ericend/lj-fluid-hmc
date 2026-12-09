# system.py
"""
Simulation parameters and SI <-> reduced Lennard-Jones unit conversion.

The simulation engine runs entirely in dimensionless reduced units. The user
specifies everything in SI units through `SIInput`; `SimulationParameters`
validates the input, converts it once, and exposes the results as ``*_red``
properties. The original SI values stay available as ``*_SI`` properties.

Workflow
--------
1. Define the run in an `SIInput` (K, kg/m^3, m, J, kg/mol, s).
2. Build ``params = SimulationParameters(inputs)``.
3. Read reduced values (``params.density_red``, ``params.dt_red``, ...) in the
   simulation loop.
4. Convert results back with the ``convert_*_to_SI`` methods.
5. Store ``to_dict()`` and ``metadata()`` with the results; rebuild and verify
   the run later with ``SimulationParameters.from_dict``.

Examples
--------
>>> from system import SIInput, SimulationParameters
>>> params = SimulationParameters(SIInput(temperature=90.0, seed=42))
>>> round(params.density_red, 3)
0.814
>>> round(params.l_box_red, 2)
6.8
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Final, TypeVar

import numpy as np
import numpy.typing as npt

K_B: Final[float] = 1.380649e-23  # J/K
N_A: Final[float] = 6.02214076e23  # 1/mol
ZERO_CELSIUS_K: Final[float] = 273.15  # K
SUPPORTED_LATTICES: Final[tuple[str, ...]] = ("FCC",)

# Bump when the meaning or set of stored parameters changes incompatibly.
# Not the same as the schema version of the output file itself.
PARAMETERS_SCHEMA_VERSION: Final[int] = 2

# Physical constants the results depend on; recorded by `metadata()` so a later
# change to them is detected when a stored run is reloaded.
CONSTANTS: Final[dict[str, float]] = {"K_B": K_B, "N_A": N_A}

# Units of every key in `to_dict()`, for documenting stored attributes.
# "sigma", "tau" and "epsilon/k_B" are the reduced Lennard-Jones units.
UNITS: Final[dict[str, str]] = {
    # inputs
    "temperature": "K",
    "mass_density": "kg/m^3",
    "sigma": "m",
    "epsilon": "J",
    "molar_mass": "kg/mol",
    "dt": "s",
    "r_cut": "m",
    "max_disp": "m",
    "tune_mc": "-",
    "n_particles": "-",
    "lattice": "-",
    "jiggle": "cell edge",
    "verlet_steps": "-",
    "n_iter": "-",
    "n_eq": "-",
    "n_sample": "-",
    "seed": "-",
    # derived
    "mass_SI": "kg",
    "tau_SI": "s",
    "velocity_unit_SI": "m/s",
    "l_box_SI": "m",
    "volume_SI": "m^3",
    "trajectory_length_SI": "s",
    "total_trajectory_time_SI": "s",
    "n_cells": "-",
    "temperature_red": "epsilon/k_B",
    "density_red": "sigma^-3",
    "l_box_red": "sigma",
    "volume_red": "sigma^3",
    "dt_red": "tau",
    "r_cut_red": "sigma",
    "max_disp_red": "sigma",
    "trajectory_length_red": "tau",
    "total_trajectory_time_red": "tau",
}

# Scalar or array input; the output has the same type as the input
Num = TypeVar("Num", float, npt.NDArray[np.float64])


def _fcc_cells_floor(n_particles: int) -> int:
    """
    Largest integer n with 4 * n**3 <= n_particles (0 if n_particles < 4).

    Uses integer arithmetic after a float estimate, so it is exact for any
    particle count. ``4 * n**3 == n_particles`` means the count is a valid
    cubic FCC lattice with n unit cells per side.
    """
    n = int((n_particles / 4) ** (1 / 3))
    while 4 * (n + 1) ** 3 <= n_particles:
        n += 1
    while n > 0 and 4 * n**3 > n_particles:
        n -= 1
    return n


def _to_python(value: object) -> object:
    """Convert numpy scalars/bytes (as returned by HDF5) to plain Python."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (np.generic, np.ndarray)) and np.ndim(value) == 0:
        return value.item()
    return value


def _close(stored: object, current: float, rel_tol: float) -> bool:
    """True if ``stored`` is a number equal to ``current`` within ``rel_tol``."""
    return isinstance(stored, (int, float)) and math.isclose(
        stored, current, rel_tol=rel_tol
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class SIInput:
    """
    User-editable simulation input. All physical quantities are in SI units.

    Parameters
    ----------
    temperature : float, default: 90.0
        Target temperature of the canonical ensemble, in K.
    mass_density : float, default: 1374.0
        Mass density of the fluid, in kg/m^3.
    sigma : float, default: 3.40e-10
        Lennard-Jones length parameter, in m.
    epsilon : float, default: 1.654e-21
        Lennard-Jones well depth, in J.
    molar_mass : float, default: 39.948e-3
        Molar mass of the substance, in kg/mol.
    dt : float, default: 8.6e-15
        Velocity Verlet time step, in s (about 0.004 tau for argon).
    r_cut : float, default: 8.5e-10
        Force and energy cutoff radius, in m (2.5 sigma for argon).
    max_disp : float, default: 5.1e-11
        Initial maximum Monte Carlo trial displacement per coordinate, in m
        (0.15 sigma for argon).
    tune_mc : bool, default: True
        If True, automatically tune ``max_disp`` prior to the production MC
        run to target an acceptance ratio in [0.30, 0.50], then reset to the
        starting configuration before equilibration.
    n_particles : int, default: 256
        Total number of atoms. The lattice is cubic FCC, so it must be of the
        form 4 * n**3 for an integer n >= 1 (4, 32, 108, 256, 500, ...). The
        number of unit cells per box side, n, is derived from it.
    lattice : str, default: "FCC"
        Initial lattice type. Currently only "FCC".
    jiggle : float, default: 0.0
        Maximum random initial displacement per coordinate, as a fraction
        of the cubic cell edge. 0.0 gives a perfect lattice.
        A value >= 1 / (2 * sqrt(2)) is rejected because it allows
        nearest-neighbor atoms to overlap.
    verlet_steps : int, default: 20
        Velocity Verlet steps per HMC trajectory.
    n_iter : int, default: 10000
        Total number of simulation iterations (HMC trajectories or MC cycles).
        Note: this includes n_eq, i.e. the number of steps discarded as equilibriation steps.
    n_eq : int, default: 1000
        Initial iterations discarded as equilibration.
    n_sample : int, default: 1
        Interval (in production iterations) between observable samples.
        The default, 1, samples each stage.
    seed : int or None, default: None
        Non-negative seed for the random number generator. If None, a random
        seed is drawn once when `SimulationParameters` is built and recorded
        there, so the run can always be reproduced from its saved parameters.
    """

    temperature: float = 90.0  # K
    mass_density: float = 1374.0  # kg/m^3
    sigma: float = 3.40e-10  # m
    epsilon: float = 1.654e-21  # J
    molar_mass: float = 39.948e-3  # kg/mol
    dt: float = 8.6e-15  # s
    r_cut: float = 8.5e-10  # m
    max_disp: float = 5.1e-11  # m (0.15 sigma for argon)
    tune_mc: bool = True
    n_particles: int = 256
    lattice: str = "FCC"
    jiggle: float = 0.0
    verlet_steps: int = 20
    n_iter: int = 10_000
    n_eq: int = 1_000
    n_sample: int = 1
    seed: int | None = None

    def __post_init__(self) -> None:
        positive = (
            self.temperature,
            self.mass_density,
            self.sigma,
            self.epsilon,
            self.molar_mass,
            self.dt,
            self.r_cut,
            self.max_disp,
        )
        if not all(math.isfinite(x) for x in (*positive, self.jiggle)):
            raise ValueError("All float parameters must be finite (no nan or inf).")
        if min(positive) <= 0:
            raise ValueError(
                "All physical parameters, dt, r_cut, and max_disp must be positive."
            )
        if not isinstance(self.tune_mc, bool):
            raise TypeError(f"tune_mc must be a bool, got {self.tune_mc!r}.")
        if min(self.n_particles, self.verlet_steps, self.n_iter, self.n_sample) < 1:
            raise ValueError(
                "n_particles, verlet_steps, n_iter, and n_sample must be >= 1."
            )
        n_lo = _fcc_cells_floor(self.n_particles)
        if 4 * n_lo**3 != self.n_particles:
            nearest = [4 * n**3 for n in (n_lo, n_lo + 1) if n >= 1]
            raise ValueError(
                f"n_particles={self.n_particles} is not 4n³; nearest valid: "
                f"{', '.join(map(str, nearest))}"
            )
        if not 0 <= self.n_eq < self.n_iter:
            raise ValueError("n_eq must satisfy 0 <= n_eq < n_iter.")
        if self.n_sample > (self.n_iter - self.n_eq):
            raise ValueError(
                f"n_sample={self.n_sample} cannot exceed production iterations "
                f"(n_iter - n_eq = {self.n_iter - self.n_eq})."
            )
        if self.jiggle < 0 or self.jiggle >= 1 / (2 * np.sqrt(2)):
            raise ValueError(
                f"jiggle must be in [0, {1 / (2 * np.sqrt(2)):.4f}) "
                f"to avoid initial overlap"
            )
        if self.lattice not in SUPPORTED_LATTICES:
            raise ValueError(
                f"lattice must be one of {SUPPORTED_LATTICES}, got {self.lattice!r}."
            )
        if self.seed is not None and self.seed < 0:
            raise ValueError(f"seed must be >= 0 or None, got {self.seed}.")


class SimulationParameters:
    """
    Holds the SI inputs, the derived reduced quantities, and unit converters.

    Naming convention: a property ending in ``_SI`` is in SI units, one ending
    in ``_red`` is dimensionless (reduced LJ units).

    Instances are immutable once constructed: assigning to or deleting any
    attribute raises `AttributeError`, and ``__slots__`` removes ``__dict__``
    so no new attributes can be added. This is a guard against accidents, not
    a security boundary (``object.__setattr__`` can still bypass it).

    Parameters
    ----------
    inputs : SIInput
        Validated user input in SI units.
    """

    # "_frozen" must stay last: pickle/copy restore slots in this order via
    # setattr, and the object must only lock after every other slot is set.
    __slots__ = (
        "_density_red",
        "_dt_red",
        "_frozen",
        "_inputs",
        "_l_box_red",
        "_mass_SI",
        "_max_disp_red",
        "_n_cells",
        "_n_particles",
        "_r_cut_red",
        "_seed",
        "_tau_SI",
        "_temperature_red",
        "_velocity_unit_SI",
    )

    def __init__(self, inputs: SIInput) -> None:
        object.__setattr__(self, "_frozen", False)
        self._inputs = inputs

        # Unit scales
        self._mass_SI = inputs.molar_mass / N_A
        self._tau_SI = inputs.sigma * math.sqrt(self._mass_SI / inputs.epsilon)
        self._velocity_unit_SI = math.sqrt(inputs.epsilon / self._mass_SI)

        # Reduced state
        self._n_particles = inputs.n_particles
        self._n_cells = _fcc_cells_floor(inputs.n_particles)  # exact: validated 4n³
        self._density_red = self.convert_density_to_red(inputs.mass_density)
        self._temperature_red = self.convert_temp_to_red(inputs.temperature)
        self._l_box_red = (self._n_particles / self._density_red) ** (1 / 3)
        self._dt_red = self.convert_time_to_red(inputs.dt)
        self._r_cut_red = self.convert_length_to_red(inputs.r_cut)
        self._max_disp_red = self.convert_length_to_red(inputs.max_disp)

        # Resolve the seed once so every run is reproducible. 63 bits keeps it
        # storable as a signed 64-bit integer (e.g. an HDF5 attribute).
        self._seed = inputs.seed if inputs.seed is not None else secrets.randbits(63)

        if self._r_cut_red >= self._l_box_red / 2:
            raise ValueError(
                f"r_cut={self._r_cut_red:.3f} sigma must be < L_box/2="
                f"{self._l_box_red / 2:.3f} sigma; increase n_particles or reduce r_cut."
            )
        if self._max_disp_red > self._l_box_red / 2:
            raise ValueError(
                f"max_disp={self._max_disp_red:.3f} sigma must be <= L_box/2="
                f"{self._l_box_red / 2:.3f} sigma."
            )
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("SimulationParameters is immutable")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("SimulationParameters is immutable")

    @classmethod
    def from_dict(
        cls,
        inputs: Mapping[str, object],
        derived: Mapping[str, object] | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> SimulationParameters:
        """
        Rebuild a run from stored dicts and verify it against this code.

        Parameters
        ----------
        inputs : mapping
            The ``inputs`` dict from `to_dict` (for example ``f["inputs"].attrs``).
            numpy scalars and ``bytes`` are converted to plain Python first.
        derived : mapping, optional
            The stored ``derived`` dict. If given, every stored value must match
            the value recomputed here.
        metadata : mapping, optional
            The stored `metadata` dict. If given, its schema version, constants
            and fingerprint must match this code.

        Raises
        ------
        ValueError
            If a stored value disagrees with the recomputed one, which means
            the unit conversions, constants or schema changed since the run.
        """
        cleaned: dict[str, Any] = {k: _to_python(v) for k, v in inputs.items()}
        params = cls(SIInput(**cleaned))
        problems: list[str] = []

        if derived is not None:
            current = params.to_dict()[1]
            for key, raw in derived.items():
                stored = _to_python(raw)
                if key not in current:
                    problems.append(f"derived {key!r} is unknown to this code version")
                elif not _close(stored, current[key], rel_tol=1e-9):
                    problems.append(
                        f"derived {key!r}: stored {stored!r}, recomputed {current[key]!r}"
                    )

        if metadata is not None:
            for key, expected in params.metadata().items():
                if key not in metadata:
                    continue
                stored = _to_python(metadata[key])
                if isinstance(expected, str):
                    matches = stored == expected
                else:
                    matches = _close(stored, expected, rel_tol=1e-12)
                if not matches:
                    problems.append(
                        f"metadata {key!r}: stored {stored!r}, current {expected!r}"
                    )

        if problems:
            raise ValueError(
                "Stored run does not match this code version:\n  "
                + "\n  ".join(problems)
            )
        return params

    def metadata(self) -> dict[str, float | int | str]:
        """
        Run identity and constants, to store next to `to_dict`.

        Returns the parameters schema version, the physical constants used
        (``K_B``, ``N_A``) and the `fingerprint`, as a flat dict of values HDF5
        can store as attributes.
        """
        return {
            "parameters_schema_version": PARAMETERS_SCHEMA_VERSION,
            "fingerprint": self.fingerprint,
            **CONSTANTS,
        }

    def rng(self, stream: str) -> np.random.Generator:
        """
        Return an independent random generator for a named stream.

        All streams derive from the single master `seed`, and each name gives
        a statistically independent sequence (for example ``"lattice"``,
        ``"momenta"``, ``"accept"``). Streams are keyed by name, not by call
        order, so adding a new stream never changes the existing ones.

        Each call returns a *new* generator at the start of its stream: call it
        once per run and keep the generator.
        """
        if not stream:
            raise ValueError("stream must be a non-empty string.")
        key = zlib.crc32(stream.encode("utf-8"))
        return np.random.default_rng(
            np.random.SeedSequence(self._seed, spawn_key=(key,))
        )

    def _resolved_inputs(self) -> SIInput:
        """The input with the seed replaced by the resolved (never None) seed."""
        return replace(self._inputs, seed=self._seed)

    def __repr__(self) -> str:
        return f"SimulationParameters({self._resolved_inputs()!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SimulationParameters):
            return NotImplemented
        return self._resolved_inputs() == other._resolved_inputs()

    def __hash__(self) -> int:
        return hash(self._resolved_inputs())

    @property
    def fingerprint(self) -> str:
        """
        SHA-256 hex digest of the inputs, including the resolved seed.

        Identical inputs always give the same fingerprint, so it identifies a
        run. Use ``fingerprint[:12]`` for folder names. Physical constants are
        not part of it; `metadata` records those separately.
        """
        canonical = json.dumps(self.to_dict()[0], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def summary(self) -> str:
        """Return all simulation parameters, derived scales, and settings as text."""
        summary = f"""
====================================================================
                    SIMULATION PARAMETERS
====================================================================
[1] SI State & Scales
--------------------------------------------------------------------
Temperature         : {self.temperature_SI:>12.4e}  [K]
Mass Density        : {self.density_SI:>12.4e}  [kg/m^3]
Sigma               : {self.sigma_SI:>12.4e}  [m]
Epsilon             : {self.epsilon_SI:>12.4e}  [J]
Molar Mass          : {self.molar_mass_SI:>12.4e}  [kg/mol]
Mass (single atom)  : {self.mass_SI:>12.4e}  [kg]
Time Unit (Tau)     : {self.tau_SI:>12.4e}  [s]
Velocity Unit       : {self.velocity_unit_SI:>12.4e}  [m/s]
Time Step           : {self.dt_SI:>12.4e}  [s]
Cutoff              : {self.r_cut_SI:>12.4e}  [m]
MC Max Disp.        : {self.max_disp_SI:>12.4e}  [m]
Box Length          : {self.l_box_SI:>12.4e}  [m]
Trajectory Length   : {self.trajectory_length_SI:>12.4e}  [s]
Total Traj. Time    : {self.total_trajectory_time_SI:>12.4e}  [s]

[2] Reduced State Properties (Dimensionless)
--------------------------------------------------------------------
Temperature (T*)    : {self.temperature_red:>12.4f}  [-]
Density (rho*)      : {self.density_red:>12.4f}  [-]
Box Length (L*)     : {self.l_box_red:>12.4f}  [-]
Time Step (dt*)     : {self.dt_red:>12.4f}  [-]
Cutoff (r_cut*)     : {self.r_cut_red:>12.4f}  [-]
MC Max Disp. (dr*)  : {self.max_disp_red:>12.4f}  [-]
Box Volume (V*)     : {self.volume_red:>12.4f}  [-]
Traj. Length (tau)  : {self.trajectory_length_red:>12.4f}  [-]
Total Time (tau)    : {self.total_trajectory_time_red:>12.2f}  [-]

[3] Simulation Settings
--------------------------------------------------------------------
Lattice             : {self.lattice:>12}
Lattice Jiggle      : {self.jiggle:>12.4f}
Total Particles     : {self.n_particles:>12}
Unit Cells (1D)     : {self.n_cells:>12}  (derived: N = 4n^3)
Verlet Steps/Traj   : {self.verlet_steps:>12}
Tune MC Step Size   : {self.tune_mc!s:>12}
Total Iterations    : {self.n_iter:>12}
Eq. Iterations      : {self.n_eq:>12}
Sample Interval     : {self.n_sample:>12}
RNG Seed            : {self.seed!s:>12}
Fingerprint         : {self.fingerprint[:12]:>12}
====================================================================
"""
        return summary.strip()

    def print_parameters(self) -> None:
        """Print `summary`."""
        print(self.summary())

    def to_dict(self) -> tuple[dict[str, Any], dict[str, float | int]]:
        """
        Collect all parameters as flat dicts.

        Returns
        -------
        inputs : dict
            Exactly the `SIInput` fields, so ``SIInput(**inputs)`` recreates
            the run. ``seed`` is always the resolved integer seed (never
            ``None``), so the recreated run is reproducible.
        derived : dict
            Unit scales, the derived cell count ``n_cells``, box volume,
            trajectory lengths and reduced values computed from the inputs.
            For reference only; they can be recomputed from ``inputs``
            (`from_dict` checks that they still match). Units of every key
            are in the module-level `UNITS`.
        """
        inputs = asdict(self._inputs)
        inputs["seed"] = self._seed
        derived: dict[str, float | int] = {
            "mass_SI": self.mass_SI,
            "tau_SI": self.tau_SI,
            "velocity_unit_SI": self.velocity_unit_SI,
            "l_box_SI": self.l_box_SI,
            "n_cells": self.n_cells,
            "temperature_red": self.temperature_red,
            "density_red": self.density_red,
            "l_box_red": self.l_box_red,
            "dt_red": self.dt_red,
            "r_cut_red": self.r_cut_red,
            "max_disp_red": self.max_disp_red,
            "volume_red": self.volume_red,
            "volume_SI": self.volume_SI,
            "trajectory_length_red": self.trajectory_length_red,
            "trajectory_length_SI": self.trajectory_length_SI,
            "total_trajectory_time_red": self.total_trajectory_time_red,
            "total_trajectory_time_SI": self.total_trajectory_time_SI,
        }
        return inputs, derived

    # ==========================================
    # 1. SI PROPERTIES
    # ==========================================
    @property
    def temperature_SI(self) -> float:
        return self._inputs.temperature

    @property
    def density_SI(self) -> float:
        return self._inputs.mass_density

    @property
    def sigma_SI(self) -> float:
        return self._inputs.sigma

    @property
    def epsilon_SI(self) -> float:
        return self._inputs.epsilon

    @property
    def molar_mass_SI(self) -> float:
        return self._inputs.molar_mass

    @property
    def dt_SI(self) -> float:
        return self._inputs.dt

    @property
    def r_cut_SI(self) -> float:
        return self._inputs.r_cut

    @property
    def max_disp_SI(self) -> float:
        return self._inputs.max_disp

    @property
    def mass_SI(self) -> float:
        return self._mass_SI

    @property
    def tau_SI(self) -> float:
        return self._tau_SI

    @property
    def velocity_unit_SI(self) -> float:
        return self._velocity_unit_SI

    @property
    def l_box_SI(self) -> float:
        return self.convert_length_to_SI(self._l_box_red)

    # ==========================================
    # 2. REDUCED PROPERTIES
    # ==========================================
    @property
    def temperature_red(self) -> float:
        return self._temperature_red

    @property
    def density_red(self) -> float:
        return self._density_red

    @property
    def l_box_red(self) -> float:
        return self._l_box_red

    @property
    def dt_red(self) -> float:
        return self._dt_red

    @property
    def r_cut_red(self) -> float:
        return self._r_cut_red

    @property
    def max_disp_red(self) -> float:
        return self._max_disp_red

    # ==========================================
    # 3. COUNTS AND NUMERICAL SETTINGS
    # ==========================================
    @property
    def n_particles(self) -> int:
        return self._n_particles

    @property
    def n_cells(self) -> int:
        """Unit cells per box side, derived from ``n_particles`` (N = 4n³)."""
        return self._n_cells

    @property
    def lattice(self) -> str:
        return self._inputs.lattice

    @property
    def jiggle(self) -> float:
        return self._inputs.jiggle

    @property
    def verlet_steps(self) -> int:
        return self._inputs.verlet_steps

    @property
    def tune_mc(self) -> bool:
        return self._inputs.tune_mc

    @property
    def n_iter(self) -> int:
        return self._inputs.n_iter

    @property
    def n_eq(self) -> int:
        return self._inputs.n_eq

    @property
    def n_sample(self) -> int:
        return self._inputs.n_sample

    @property
    def seed(self) -> int:
        """RNG seed: the input seed, or the random one drawn if it was None."""
        return self._seed

    # ==========================================
    # 4. CONVERTERS: SI -> Reduced
    # ==========================================
    def convert_length_to_red(self, r: Num) -> Num:
        return r / self.sigma_SI

    def convert_energy_to_red(self, energy: Num) -> Num:
        return energy / self.epsilon_SI

    def convert_temp_to_red(self, temp: Num) -> Num:
        return K_B * temp / self.epsilon_SI

    def convert_time_to_red(self, t: Num) -> Num:
        return t / self.tau_SI

    def convert_mass_to_red(self, m: Num) -> Num:
        return m / self.mass_SI

    def convert_force_to_red(self, force: Num) -> Num:
        return force * self.sigma_SI / self.epsilon_SI

    def convert_density_to_red(self, rho_m: Num) -> Num:
        return rho_m * N_A * self.sigma_SI**3 / self.molar_mass_SI

    def convert_pressure_to_red(self, p: Num) -> Num:
        return p * self.sigma_SI**3 / self.epsilon_SI

    def convert_velocity_to_red(self, v: Num) -> Num:
        return v / self.velocity_unit_SI

    # ==========================================
    # 5. CONVERTERS: Reduced -> SI
    # ==========================================
    def convert_length_to_SI(self, r: Num) -> Num:
        return r * self.sigma_SI

    def convert_energy_to_SI(self, energy: Num) -> Num:
        return energy * self.epsilon_SI

    def convert_temp_to_SI(self, temp: Num) -> Num:
        return temp * self.epsilon_SI / K_B

    def convert_time_to_SI(self, t: Num) -> Num:
        return t * self.tau_SI

    def convert_mass_to_SI(self, m: Num) -> Num:
        return m * self.mass_SI

    def convert_force_to_SI(self, force: Num) -> Num:
        return force * self.epsilon_SI / self.sigma_SI

    def convert_density_to_SI(self, rho: Num) -> Num:
        return rho * self.molar_mass_SI / (N_A * self.sigma_SI**3)

    def convert_pressure_to_SI(self, p: Num) -> Num:
        return p * self.epsilon_SI / self.sigma_SI**3

    def convert_velocity_to_SI(self, v: Num) -> Num:
        return v * self.velocity_unit_SI

    # ==========================================
    # 6. DERIVED RUN QUANTITIES
    # ==========================================
    # HMC trajectories are proposals, not a physical time series, so the
    # "total trajectory time" is the total integrated time, not simulated time.
    @property
    def volume_red(self) -> float:
        return self._l_box_red**3

    @property
    def volume_SI(self) -> float:
        return self.l_box_SI**3

    @property
    def trajectory_length_red(self) -> float:
        """Duration of one HMC trajectory: ``verlet_steps * dt``."""
        return self.verlet_steps * self._dt_red

    @property
    def trajectory_length_SI(self) -> float:
        return self.convert_time_to_SI(self.trajectory_length_red)

    @property
    def total_trajectory_time_red(self) -> float:
        """Total integrated time over all iterations: ``n_iter`` trajectories."""
        return self.n_iter * self.trajectory_length_red

    @property
    def total_trajectory_time_SI(self) -> float:
        return self.convert_time_to_SI(self.total_trajectory_time_red)


def celsius_to_kelvin(temp_c: Num) -> Num:  # noqa: UP047
    return temp_c + ZERO_CELSIUS_K


def kelvin_to_celsius(temp_k: Num) -> Num:  # noqa: UP047
    return temp_k - ZERO_CELSIUS_K
