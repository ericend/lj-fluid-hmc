# system.py
"""
Simulation parameters and SI <-> reduced Lennard-Jones unit conversion.

The simulation engine runs entirely in dimensionless reduced units. Users can
specify inputs either in SI units (`MCInput_SI`) or directly in dimensionless
reduced Lennard-Jones units (`MCInput_reduced`).`SimulationParameters`
validates the input, converts to reduced units if needed, and exposes the
uniform ``*_red`` interface to the simulation engine.

Workflow
--------
1. Define the run in `MCInput_SI` (K, kg/m^3, m, J, kg/mol) or
   `MCInput_reduced` (dimensionless LJ units).
2. Build ``params = SimulationParameters(inputs)``.
3. Pass params to simulation engine.
4. Read reduced values (``params.density_red``, ``params.temperature_red``, ...)
   in the simulation loop—identical regardless of input unit system.
5. Store ``to_dict()`` and ``metadata()`` with the results; rebuild and verify
   the run later with ``SimulationParameters.from_dict``.

Examples
--------
>>> from system import MCInput_SI, MCInput_reduced, SimulationParameters
>>> p_si = SimulationParameters(MCInput_SI(temperature=90.0, seed=42))
>>> p_red = SimulationParameters(MCInput_reduced(temperature=0.7519, density=0.814, seed=42))
>>> round(p_si.density_red, 3) == round(p_red.density_red, 3)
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
SUPPORTED_LATTICES: Final[tuple[str, ...]] = ("FCC",)  # Intended to be expanded.

# Bump when the meaning or set of stored parameters changes incompatibly.
# Not the same as the schema version of the output file itself.
PARAMETERS_SCHEMA_VERSION: Final[int] = 3

# Physical constants the results depend on; recorded by `metadata()` so a later
# change to them is detected when a stored run is reloaded.
CONSTANTS: Final[dict[str, float]] = {"K_B": K_B, "N_A": N_A}

# Units of every key in `to_dict()`, for documenting stored attributes.
# "sigma" and "epsilon/k_B" are the reduced Lennard-Jones units.
UNITS: Final[dict[str, str]] = {
    # SI inputs
    "temperature": "K",
    "mass_density": "kg/m^3",
    "sigma": "m",
    "epsilon": "J",
    "molar_mass": "kg/mol",
    "r_cut": "m",
    "max_disp": "m",
    # reduced inputs
    "density": "sigma^-3",
    # shared settings
    "tune_mc": "-",
    "n_particles": "-",
    "lattice": "-",
    "jiggle": "cell edge",
    "n_iter": "-",
    "n_eq": "-",
    "n_sample": "-",
    "seed": "-",
    # derived
    "mass_SI": "kg",
    "l_box_SI": "m",
    "volume_SI": "m^3",
    "n_cells": "-",
    "temperature_red": "epsilon/k_B",
    "l_box_red": "sigma",
    "r_cut_red": "sigma",
    "max_disp_red": "sigma",
    "density_red": "sigma^-3",
    "volume_red": "sigma^3",
}

UNITS_REDUCED_INPUT: Final[dict[str, str]] = {
    **UNITS,
    "temperature": "epsilon/k_B",
    "density": "sigma^-3",
    "r_cut": "sigma",
    "max_disp": "sigma",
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


def _validate_common_mc(
    *,
    tune_mc: bool,
    n_tune_steps: int,
    n_particles: int,
    lattice: str,
    jiggle: float,
    n_iter: int,
    n_eq: int,
    n_sample: int,
    seed: int | None,
) -> None:
    """Validate MC settings shared between `MCInput_SI` and `MCInput_reduced`."""
    if not math.isfinite(jiggle):
        raise ValueError("jiggle must be finite (no nan or inf).")
    if not isinstance(tune_mc, bool):
        raise TypeError(f"tune_mc must be a bool, got {tune_mc!r}.")
    if not isinstance(n_tune_steps, int) and n_tune_steps > 0:
        raise TypeError(f"tunen_tune_steps_mc must be a positive int, got {tune_mc!r}.")
    if min(n_particles, n_iter, n_sample) < 1:
        raise ValueError("n_particles, n_iter, and n_sample must be >= 1.")
    n_lo = _fcc_cells_floor(n_particles)
    if 4 * n_lo**3 != n_particles:
        nearest = [4 * n**3 for n in (n_lo, n_lo + 1) if n >= 1]
        raise ValueError(
            f"n_particles={n_particles} is not 4n³; nearest valid: "
            f"{', '.join(map(str, nearest))}"
        )
    if not 0 <= n_eq < n_iter:
        raise ValueError("n_eq must satisfy 0 <= n_eq < n_iter.")
    if n_sample > (n_iter - n_eq):
        raise ValueError(
            f"n_sample={n_sample} cannot exceed production sweeps "
            f"(n_iter - n_eq = {n_iter - n_eq})."
        )
    if jiggle < 0 or jiggle >= 1 / (2 * np.sqrt(2)):
        raise ValueError(
            f"jiggle must be in [0, {1 / (2 * np.sqrt(2)):.4f}) "
            f"to avoid initial overlap."
        )
    if lattice not in SUPPORTED_LATTICES:
        raise ValueError(
            f"lattice must be one of {SUPPORTED_LATTICES}, got {lattice!r}."
        )
    if seed is not None and seed < 0:
        raise ValueError(f"seed must be >= 0 or None, got {seed}.")


@dataclass(frozen=True, slots=True, kw_only=True)
class MCInput_SI:
    """
    User-editable simulation input for Metropolis Monte Carlo in SI units.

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
    r_cut : float, default: 8.5e-10
        Energy cutoff radius, in m (2.5 sigma for argon).
    max_disp : float, default: 5.1e-11
        Initial maximum Monte Carlo trial displacement per coordinate, in m
        (0.15 sigma for argon).
    tune_mc : bool, default: True
        If True, automatically tune ``max_disp`` prior to the production MC
        run to target an acceptance ratio in [0.30, 0.50], then reset to the
        starting configuration before equilibration.
    n_tune_steps: int, default: 500
        If tune_mc is True then this lets you select the max amount of steps
        the displacement tuning engine takes. If an acceptance rate in [0.30, 0.50]
        is found before that the tuning engine exits.
    n_particles : int, default: 256
        Total number of atoms (4 * n**3 for cubic FCC lattice, n >= 1).
    lattice : str, default: "FCC"
        Initial lattice type. Currently only "FCC".
    jiggle : float, default: 0.0
        Maximum random initial displacement per coordinate, as a fraction
        of the cubic cell edge.
    n_iter : int, default: 10000
        Total number of MC sweeps (equilibration + production).
    n_eq : int, default: 1000
        Initial sweeps discarded as equilibration.
    n_sample : int, default: 1
        Interval (in production sweeps) between observable samples.
    seed : int or None, default: None
        Non-negative RNG seed. If None, a random seed is drawn once when
        `SimulationParameters` is built.
    """

    temperature: float = 90.0  # K
    mass_density: float = 1374.0  # kg/m^3
    sigma: float = 3.40e-10  # m
    epsilon: float = 1.654e-21  # J
    molar_mass: float = 39.948e-3  # kg/mol
    r_cut: float = 8.5e-10  # m
    max_disp: float = 5.1e-11  # m (0.15 sigma for argon)
    tune_mc: bool = True
    n_tune_steps: int = 500
    n_particles: int = 256
    lattice: str = "FCC"
    jiggle: float = 0.0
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
            self.r_cut,
            self.max_disp,
        )
        if not all(math.isfinite(x) for x in positive):
            raise ValueError("All physical parameters must be finite (no nan or inf).")
        if min(positive) <= 0:
            raise ValueError(
                "All physical parameters, r_cut, and max_disp must be positive."
            )
        _validate_common_mc(
            tune_mc=self.tune_mc,
            n_tune_steps=self.n_tune_steps,
            n_particles=self.n_particles,
            lattice=self.lattice,
            jiggle=self.jiggle,
            n_iter=self.n_iter,
            n_eq=self.n_eq,
            n_sample=self.n_sample,
            seed=self.seed,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MCInput_reduced:
    """
    User-editable simulation input for Metropolis Monte Carlo in reduced LJ units.

    Parameters
    ----------
    temperature : float, default: 0.75
        Reduced temperature T* = k_B T / epsilon.
    density : float, default: 0.814
        Reduced number density rho* = N sigma^3 / V.
    r_cut : float, default: 2.5
        Reduced energy cutoff radius r_c* = r_c / sigma.
    max_disp : float, default: 0.15
        Initial reduced maximum trial displacement delta_max* = delta_max / sigma.
    tune_mc : bool, default: True
        If True, automatically tune ``max_disp`` prior to the production MC
        run to target an acceptance ratio in [0.30, 0.50], then reset to the
        starting configuration before equilibration.
    n_tune_steps: int, default: 500
        If tune_mc is True then this lets you select the max amount of steps
        the displacement tuning engine takes. If an acceptance rate in [0.30, 0.50]
        is found before that the tuning engine exits.
    n_particles : int, default: 256
        Total number of atoms (4 * n**3 for cubic FCC lattice, n >= 1).
    lattice : str, default: "FCC"
        Initial lattice type. Currently only "FCC".
    jiggle : float, default: 0.0
        Maximum random initial displacement per coordinate, as a fraction
        of the cubic cell edge.
    n_iter : int, default: 10000
        Total number of MC sweeps (equilibration + production).
    n_eq : int, default: 1000
        Initial sweeps discarded as equilibration.
    n_sample : int, default: 1
        Interval (in production sweeps) between observable samples.
    seed : int or None, default: None
        Non-negative RNG seed. If None, a random seed is drawn once when
        `SimulationParameters` is built.
    """

    temperature: float = 0.75  # epsilon / k_B
    density: float = 0.814  # sigma^-3
    r_cut: float = 2.5  # sigma
    max_disp: float = 0.15  # sigma
    tune_mc: bool = True
    n_tune_steps: int = 500
    n_particles: int = 256
    lattice: str = "FCC"
    jiggle: float = 0.0
    n_iter: int = 10_000
    n_eq: int = 1_000
    n_sample: int = 1
    seed: int | None = None

    def __post_init__(self) -> None:
        positive = (self.temperature, self.density, self.r_cut, self.max_disp)
        if not all(math.isfinite(x) for x in positive):
            raise ValueError("All reduced parameters must be finite (no nan or inf).")
        if min(positive) <= 0:
            raise ValueError(
                "temperature, density, r_cut, and max_disp must be positive."
            )
        _validate_common_mc(
            tune_mc=self.tune_mc,
            n_tune_steps=self.n_tune_steps,
            n_particles=self.n_particles,
            lattice=self.lattice,
            jiggle=self.jiggle,
            n_iter=self.n_iter,
            n_eq=self.n_eq,
            n_sample=self.n_sample,
            seed=self.seed,
        )


# Backward-compatible alias
MCInput = MCInput_SI


class SimulationParameters:
    """
    Unit-agnostic parameter container exposing dimensionless ``*_red`` values.

    Accepts either `MCInput_SI` or `MCInput_reduced`. Downstream simulation code
    reads only the ``*_red`` properties and numerical settings, so it behaves
    identically regardless of which input unit system was chosen.

    When initialized from `MCInput_SI`, original SI values remain accessible via
    ``*_SI`` properties and ``convert_*`` helpers. When initialized from
    `MCInput_reduced`, SI unit scales are undefined and accessing ``*_SI``
    properties raises `ValueError`.
    """

    __slots__ = (
        "_density_red",
        "_frozen",
        "_has_si",
        "_inputs",
        "_l_box_red",
        "_mass_SI",
        "_max_disp_red",
        "_n_cells",
        "_n_particles",
        "_r_cut_red",
        "_seed",
        "_temperature_red",
    )

    def __init__(self, inputs: MCInput_SI | MCInput_reduced) -> None:
        object.__setattr__(self, "_frozen", False)
        self._inputs = inputs
        self._n_particles = inputs.n_particles
        self._n_cells = _fcc_cells_floor(inputs.n_particles)

        if isinstance(inputs, MCInput_SI):
            self._has_si = True
            self._mass_SI: float | None = inputs.molar_mass / N_A
            self._density_red = self.convert_density_to_red(inputs.mass_density)
            self._temperature_red = self.convert_temp_to_red(inputs.temperature)
            self._r_cut_red = self.convert_length_to_red(inputs.r_cut)
            self._max_disp_red = self.convert_length_to_red(inputs.max_disp)
        elif isinstance(inputs, MCInput_reduced):
            self._has_si = False
            self._mass_SI = None
            self._density_red = inputs.density
            self._temperature_red = inputs.temperature
            self._r_cut_red = inputs.r_cut
            self._max_disp_red = inputs.max_disp
        else:
            raise TypeError(
                f"inputs must be MCInput_SI or MCInput_reduced, got {type(inputs)!r}."
            )

        self._l_box_red = (self._n_particles / self._density_red) ** (1 / 3)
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

    def __delattr__(self, name: str) -> None:  # dunder hook
        raise AttributeError("SimulationParameters is immutable")

    @property
    def has_si(self) -> bool:
        """True if constructed from `MCInput_SI`, False if from `MCInput_reduced`."""
        return self._has_si

    def _require_si(self) -> MCInput_SI:
        if not isinstance(self._inputs, MCInput_SI):
            raise TypeError(
                "SI properties and unit converters are unavailable when initialized "
                "from MCInput_reduced."
            )
        return self._inputs

    @classmethod
    def from_dict(
        cls,
        inputs: Mapping[str, object],
        derived: Mapping[str, object] | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> SimulationParameters:
        """
        Rebuild a run from stored dicts and verify it against this code.
        """
        cleaned: dict[str, Any] = {k: _to_python(v) for k, v in inputs.items()}
        if "mass_density" in cleaned:
            parsed: MCInput_SI | MCInput_reduced = MCInput_SI(**cleaned)
        elif "density" in cleaned:
            parsed = MCInput_reduced(**cleaned)
        else:
            raise ValueError(
                "Cannot determine input unit system: expected 'mass_density' (SI) "
                "or 'density' (reduced) in inputs."
            )

        params = cls(parsed)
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
        """Run identity and constants, to store next to `to_dict`."""
        meta: dict[str, float | int | str] = {
            "parameters_schema_version": PARAMETERS_SCHEMA_VERSION,
            "input_units": "SI" if self._has_si else "reduced",
            "fingerprint": self.fingerprint,
        }
        if self._has_si:
            meta.update(CONSTANTS)
        return meta

    def rng(self, stream: str) -> np.random.Generator:
        """Return an independent random generator for a named stream."""
        if not stream:
            raise ValueError("stream must be a non-empty string.")
        key = zlib.crc32(stream.encode("utf-8"))
        return np.random.default_rng(
            np.random.SeedSequence(self._seed, spawn_key=(key,))
        )

    def _resolved_inputs(self) -> MCInput_SI | MCInput_reduced:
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
        """SHA-256 hex digest of the inputs, including the resolved seed."""
        canonical = json.dumps(self.to_dict()[0], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def summary(self) -> str:
        """Return all simulation parameters, derived scales, and settings as text."""
        si_block = ""
        if self._has_si:
            si_block = f"""
[1] SI State & Scales
--------------------------------------------------------------------
Temperature         : {self.temperature_SI:>12.4e}  [K]
Mass Density        : {self.density_SI:>12.4e}  [kg/m^3]
Sigma               : {self.sigma_SI:>12.4e}  [m]
Epsilon             : {self.epsilon_SI:>12.4e}  [J]
Molar Mass          : {self.molar_mass_SI:>12.4e}  [kg/mol]
Mass (single atom)  : {self.mass_SI:>12.4e}  [kg]
Cutoff              : {self.r_cut_SI:>12.4e}  [m]
MC Max Disp.        : {self.max_disp_SI:>12.4e}  [m]
Box Length          : {self.l_box_SI:>12.4e}  [m]
Box Volume          : {self.volume_SI:>12.4e}  [m^3]
"""
        header_idx_red = "[2]" if self._has_si else "[1]"
        header_idx_set = "[3]" if self._has_si else "[2]"

        summary = f"""
====================================================================
                    SIMULATION PARAMETERS
===================================================================={si_block}
{header_idx_red} Reduced State Properties (Dimensionless)
--------------------------------------------------------------------
Temperature (T*)    : {self.temperature_red:>12.4f}  [-]
Density (rho*)      : {self.density_red:>12.4f}  [-]
Box Length (L*)     : {self.l_box_red:>12.4f}  [-]
Cutoff (r_cut*)     : {self.r_cut_red:>12.4f}  [-]
MC Max Disp. (dr*)  : {self.max_disp_red:>12.4f}  [-]
Box Volume (V*)     : {self.volume_red:>12.4f}  [-]

{header_idx_set} Simulation Settings
--------------------------------------------------------------------
Input Unit System   : {"SI" if self._has_si else "Reduced":>12}
Lattice             : {self.lattice:>12}
Lattice Jiggle      : {self.jiggle:>12.4f}
Total Particles     : {self.n_particles:>12}
Unit Cells (1D)     : {self.n_cells:>12}  (derived: N = 4n^3)
Tune MC Step Size   : {self.tune_mc!s:>12}
Tuning Steps        : {self.n_tune_steps!s:>12}
Total Sweeps        : {self.n_iter:>12}
Eq. Sweeps          : {self.n_eq:>12}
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
        Collect all parameters as flat dicts for HDF5 serialization.
        """
        inputs = asdict(self._inputs)
        inputs["seed"] = self._seed
        derived: dict[str, float | int] = {
            "n_cells": self.n_cells,
            "temperature_red": self.temperature_red,
            "density_red": self.density_red,
            "l_box_red": self.l_box_red,
            "r_cut_red": self.r_cut_red,
            "max_disp_red": self.max_disp_red,
            "volume_red": self.volume_red,
        }
        if self._has_si:
            derived.update(
                {
                    "mass_SI": self.mass_SI,
                    "l_box_SI": self.l_box_SI,
                    "volume_SI": self.volume_SI,
                }
            )
        return inputs, derived

    # ==========================================
    # 1. SI PROPERTIES (available when initialized from MCInput_SI)
    # ==========================================
    @property
    def temperature_SI(self) -> float:
        return self._require_si().temperature

    @property
    def density_SI(self) -> float:
        return self._require_si().mass_density

    @property
    def sigma_SI(self) -> float:
        return self._require_si().sigma

    @property
    def epsilon_SI(self) -> float:
        return self._require_si().epsilon

    @property
    def molar_mass_SI(self) -> float:
        return self._require_si().molar_mass

    @property
    def r_cut_SI(self) -> float:
        return self._require_si().r_cut

    @property
    def max_disp_SI(self) -> float:
        return self._require_si().max_disp

    @property
    def mass_SI(self) -> float:
        self._require_si()
        assert self._mass_SI is not None
        return self._mass_SI

    @property
    def l_box_SI(self) -> float:
        return self.convert_length_to_SI(self._l_box_red)

    @property
    def volume_SI(self) -> float:
        return self.l_box_SI**3

    # ==========================================
    # 2. REDUCED PROPERTIES (always available)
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
    def r_cut_red(self) -> float:
        return self._r_cut_red

    @property
    def max_disp_red(self) -> float:
        return self._max_disp_red

    @property
    def volume_red(self) -> float:
        return self._l_box_red**3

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
    def tune_mc(self) -> bool:
        return self._inputs.tune_mc

    @property
    def n_tune_steps(self) -> int:
        return self._inputs.n_tune_steps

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
    # 4. CONVERTERS: SI <-> Reduced
    # ==========================================
    def convert_length_to_red(self, r: Num) -> Num:
        return r / self.sigma_SI

    def convert_temp_to_red(self, temp: Num) -> Num:
        return K_B * temp / self.epsilon_SI

    def convert_density_to_red(self, rho_m: Num) -> Num:
        return rho_m * N_A * self.sigma_SI**3 / self.molar_mass_SI

    def convert_pressure_to_red(self, p: Num) -> Num:
        return p * self.sigma_SI**3 / self.epsilon_SI

    def convert_length_to_SI(self, r: Num) -> Num:
        return r * self.sigma_SI

    def convert_temp_to_SI(self, temp: Num) -> Num:
        return temp * self.epsilon_SI / K_B

    def convert_density_to_SI(self, rho: Num) -> Num:
        return rho * self.molar_mass_SI / (N_A * self.sigma_SI**3)

    def convert_pressure_to_SI(self, p: Num) -> Num:
        return p * self.epsilon_SI / self.sigma_SI**3


def celsius_to_kelvin[Num: (float, npt.NDArray[np.float64])](temp_c: Num) -> Num:
    return temp_c + ZERO_CELSIUS_K


def kelvin_to_celsius[Num: (float, npt.NDArray[np.float64])](temp_k: Num) -> Num:
    return temp_k - ZERO_CELSIUS_K
