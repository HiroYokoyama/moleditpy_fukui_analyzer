"""Real-space Fukui functions, dual descriptor, Becke condensation, and 3D isosurfaces.

All numerical grids and integrals are in atomic units (bohr, electrons / bohr^3).
3D isosurface meshes are returned in Angstrom for the MoleditPy 3D view.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import ntpath
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .results import Results
from .wavefunction import (
    _ELEMENTS,
    BOHR_TO_ANGSTROM,
    Wavefunction,
    WfnError,
    evaluate_blocks,
)

_LOG = logging.getLogger(__name__)


_SYMBOL_TO_ATOMIC_NUMBER = {sym: idx for idx, sym in enumerate(_ELEMENTS) if sym} | {
    "D": 1,
    "T": 1,
}

#: Maximum allowed coordinate difference between N, N+1, and N-1 wavefunctions (bohr).
#: The three states must share one geometry, so files from one calculation
#: agree to print precision. 0.02 bohr was far too loose: shifting N+1 by
#: that much puts a spurious -0.84 minimum into f+ (density-difference
#: artifact), and even 0.01 bohr gives -0.21. 0.005 bohr still leaves ample
#: room for coordinate rounding in .wfn/.wfx files.
GEOMETRY_TOLERANCE = 0.005

#: Upper bound on grid points, rejected before any allocation. The worst
#: case (N, N+1 and N-1 all given) holds three density grids plus four
#: Fukui fields = seven float64 arrays = 56 bytes/point, so 16M points
#: peak at ~900 MB before isosurface copies. Without a cap, the GUI's
#: finest spacing (0.05) and largest margin (12.0) on benzene ask for
#: 207M points (~10.8 GiB retained).
MAX_GRID_POINTS = 16_000_000

#: Bragg-Slater covalent radii (Angstrom) used for Becke heteroatomic partitioning
#: (Slater 1964, J. Chem. Phys. 41, 3199, with standard noble-gas and heavy-element
#: extensions). Converted to bohr on use; fallback 1.0 Angstrom for unlisted symbols.
_BRAGG_SLATER_ANGSTROM = {
    "H": 0.35, "D": 0.35, "T": 0.35, "He": 0.35,
    "Li": 1.45, "Be": 1.05, "B": 0.85, "C": 0.70, "N": 0.65, "O": 0.60, "F": 0.50, "Ne": 0.38,
    "Na": 1.80, "Mg": 1.50, "Al": 1.25, "Si": 1.10, "P": 1.00, "S": 1.00, "Cl": 1.00, "Ar": 0.71,
    "K": 2.20, "Ca": 1.80, "Sc": 1.60, "Ti": 1.40, "V": 1.35, "Cr": 1.40, "Mn": 1.40, "Fe": 1.40,
    "Co": 1.35, "Ni": 1.35, "Cu": 1.35, "Zn": 1.35, "Ga": 1.30, "Ge": 1.25, "As": 1.15, "Se": 1.15,
    "Br": 1.15, "Kr": 0.88,
    "Rb": 2.35, "Sr": 2.00, "Y": 1.80, "Zr": 1.55, "Nb": 1.45, "Mo": 1.45, "Tc": 1.35, "Ru": 1.30,
    "Rh": 1.35, "Pd": 1.40, "Ag": 1.60, "Cd": 1.55, "In": 1.55, "Sn": 1.45, "Sb": 1.45, "Te": 1.40,
    "I": 1.40, "Xe": 1.08,
    "Cs": 2.60, "Ba": 2.15, "La": 1.95,
    "Ce": 1.85, "Pr": 1.85, "Nd": 1.85, "Pm": 1.85, "Sm": 1.85, "Eu": 1.85, "Gd": 1.80,
    "Tb": 1.75, "Dy": 1.75, "Ho": 1.75, "Er": 1.75, "Tm": 1.75, "Yb": 1.75, "Lu": 1.75,
    "Hf": 1.55, "Ta": 1.45, "W": 1.35, "Re": 1.35, "Os": 1.30, "Ir": 1.35, "Pt": 1.35, "Au": 1.35,
    "Hg": 1.50, "Tl": 1.90, "Pb": 1.80, "Bi": 1.60, "Po": 1.90, "At": 1.45, "Rn": 1.20,
    "Fr": 2.60, "Ra": 2.15, "Ac": 1.95,
    "Th": 1.80, "Pa": 1.80, "U": 1.75, "Np": 1.75, "Pu": 1.75, "Am": 1.75, "Cm": 1.75,
    "Bk": 1.75, "Cf": 1.75, "Es": 1.75, "Fm": 1.75, "Md": 1.75, "No": 1.75, "Lr": 1.75,
    "Rf": 1.55, "Db": 1.45, "Sg": 1.35, "Bh": 1.35, "Hs": 1.30, "Mt": 1.35, "Ds": 1.35, "Rg": 1.35,
    "Cn": 1.50, "Nh": 1.70, "Fl": 1.70, "Mc": 1.60, "Lv": 1.75, "Ts": 1.65, "Og": 1.57,
}  # fmt: skip

_GHOST_SYMBOLS = frozenset({"", "BQ", "GH", "GHOST", "X"})

#: Atom-centered Becke quadrature grid defaults (Gauss-Legendre radial mapped to
#: (0, inf) via r = r_m * (1+t)/(1-t) and Gauss-Legendre polar x uniform azimuthal).
_QUAD_RADIAL = 50
_QUAD_POLAR = 16
_QUAD_AZIMUTHAL = 32
_QUAD_CORE_POLAR = 6
_QUAD_CORE_AZIMUTHAL = 12
_QUAD_FAR_POLAR = 12
_QUAD_FAR_AZIMUTHAL = 24
_BECKE_WEIGHT_CUTOFF = 1e-14

#: The sum over the atoms is known: the difference of the electron counts. Where the
#: default grid misses it by more than this, finer (polar, azimuthal) grids follow.
#: Narrow cells need them, such as that of a metal between two rings.
_SUM_TOLERANCE = 2e-4
_QUAD_REFINED = ((24, 48), (40, 80))
_ATOM_TOLERANCE = 2e-5  # atoms that change less keep the value of the last grid

#: Deviation of a sum of condensed values that is reported to the user.
SUM_WARNING = 0.002
_QUAD_CHUNK_SIZE = 4096

#: Lowest accepted orbital occupation. Natural orbitals of a relaxed MP2 (or
#: other non-variational) density have small negative occupations; they belong
#: to the density and are used as they are.
#: Spin-contaminated UMP2 densities reach about -0.25; far below, the file is wrong.
MIN_OCCUPATION = -0.5
#: A lower occupation than this one gets a note; it is still used unchanged.
_UNUSUAL_OCCUPATION = -0.1

QUANTITY_ORDER = ("f_plus", "f_minus", "f_zero", "dual")

#: Largest distance of an electron count from a whole or the stated number.
_WHOLE_ELECTRONS = 0.05

#: Relative tolerance for equal primitive exponents: .wfn files print 8 digits.
_EXPONENT_RTOL = 1e-5

#: Method field of the title that ORCA's orca_2aim writes ("HFGTO", "DFGTO", ...).
_ORCA_METHOD = re.compile(r"Run Type\s+\S+\s+Method\s+(\S+)\s+Basis Set")


class GeometryMismatchError(ValueError):
    """Raised when N, N+1, or N-1 wavefunctions do not share the same geometry."""


class CalculationCancelled(Exception):
    """Raised when a running grid evaluation is cancelled."""


@dataclass
class FukuiGrid:
    """3D Cartesian grid of Fukui functions and Becke-condensed atomic indices."""

    symbols: list[str]
    coords: np.ndarray  # (n_atoms, 3) in bohr
    origin: np.ndarray  # (3,) in bohr
    spacing: np.ndarray  # (3,) in bohr
    shape: tuple[int, int, int]
    fields: dict[str, np.ndarray]  # quantity -> (nx, ny, nz) float64
    integrals: dict[str, float]  # quantity -> total integral over grid
    condensed: dict[str, np.ndarray]  # quantity -> (n_atoms,) float64
    electrons_n: float
    electrons_plus: float | None = None
    electrons_minus: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def available_quantities(self) -> list[str]:
        return [q for q in QUANTITY_ORDER if q in self.fields]

    @property
    def voxel_volume(self) -> float:
        return float(np.prod(self.spacing))

    def to_summary_dict(self) -> dict[str, object]:
        """Serialize compact results (without 3D arrays) for project files."""
        return {
            "symbols": list(self.symbols),
            "coords": self.coords.tolist(),
            "origin": self.origin.tolist(),
            "spacing": self.spacing.tolist(),
            "shape": list(self.shape),
            "integrals": {k: float(v) for k, v in self.integrals.items()},
            "condensed": {k: v.tolist() for k, v in self.condensed.items()},
            "electrons_n": float(self.electrons_n),
            "electrons_plus": (
                None if self.electrons_plus is None else float(self.electrons_plus)
            ),
            "electrons_minus": (
                None if self.electrons_minus is None else float(self.electrons_minus)
            ),
        }


def validate_wavefunction(wfn: Wavefunction, label: str = "Wavefunction") -> None:
    """Reject unphysical values in one loaded wavefunction.

    Kept outside the canonical wavefunction.py, which is shared verbatim
    across plugins. Without this, NaN coordinates/occupations/coefficients
    and negative primitive or EDF core exponents pass silently; a negative
    core exponent even makes ``all_electrons`` NaN, which disables the
    electron-count check below (``abs(nan - 1) > 0.1`` is False).
    """
    for name, values in (
        ("coordinates", wfn.coords),
        ("charges", wfn.charges),
        ("exponents", wfn.exponents),
        ("coefficients", wfn.coefficients),
        ("occupations", wfn.occupations),
        ("core exponents", wfn.core_exponents),
        ("core coefficients", wfn.core_coefficients),
    ):
        if not np.isfinite(values).all():
            raise ValueError(f"{label} wavefunction {name} are not finite numbers.")
    if (wfn.exponents <= 0).any():
        raise ValueError(f"{label} wavefunction has a non-positive Gaussian exponent.")
    if (wfn.core_exponents <= 0).any():
        raise ValueError(
            f"{label} wavefunction has a non-positive core-density exponent."
        )
    if (wfn.occupations < MIN_OCCUPATION).any():
        raise ValueError(f"{label} wavefunction has a negative orbital occupation.")
    n_atoms = len(wfn.symbols)
    for name, centers in (("function", wfn.centers), ("core", wfn.core_centers)):
        if len(centers) and (centers.min() < 0 or centers.max() >= n_atoms):
            raise ValueError(f"{label} wavefunction has a {name} center out of range.")


def _occupation_note(wfn: Wavefunction, label: str) -> str:
    """Say that the file holds an unusually negative occupation, or return ""."""
    lowest = float(wfn.occupations.min(initial=0.0))
    if lowest >= _UNUSUAL_OCCUPATION:
        return ""
    return (
        f"The {label} file has a natural occupation of {lowest:.2f}. That is typical "
        "of a relaxed density of a spin-contaminated reference such as UHF, so the "
        "density may be poor."
    )


def missing_electrons_note(wfn: Wavefunction, label: str) -> str:
    """Say why the density of the file is doubtful, or return "".

    ORCA's orca_2aim, for one, leaves out natural orbitals of a CASSCF density.
    """
    total = wfn.electrons
    if wfn.alpha_electrons is not None and wfn.beta_electrons is not None:
        stated = wfn.alpha_electrons + wfn.beta_electrons
        if abs(total - stated) > _WHOLE_ELECTRONS:
            return (
                f"The orbitals of the {label} file hold {total:.2f} electrons, but "
                f"the file states {stated:g}: occupied orbitals are missing."
            )
    if abs(total - round(total)) > _WHOLE_ELECTRONS:
        return (
            f"The orbitals of the {label} file hold {total:.2f} electrons, not a "
            "whole number: occupied orbitals may be missing."
        )
    return _occupation_note(wfn, label)


def validate_wavefunctions(
    wfn_n: Wavefunction,
    wfn_plus: Wavefunction | None = None,
    wfn_minus: Wavefunction | None = None,
    tolerance: float = GEOMETRY_TOLERANCE,
) -> None:
    """Verify that at least one charged state is given and all geometries match."""
    if wfn_n is None:
        raise ValueError("A neutral (N) wavefunction is required.")
    if len(wfn_n.symbols) == 0:
        raise ValueError("Wavefunction has no atoms.")
    validate_wavefunction(wfn_n, "N")
    if wfn_plus is not None:
        validate_wavefunction(wfn_plus, "N+1")
    if wfn_minus is not None:
        validate_wavefunction(wfn_minus, "N-1")
    if wfn_plus is None and wfn_minus is None:
        raise ValueError(
            "At least one of the N+1 (anion) or N-1 (cation) wavefunctions is required."
        )
    for label, other in (("N+1", wfn_plus), ("N-1", wfn_minus)):
        if other is None:
            continue
        if len(other.symbols) != len(wfn_n.symbols):
            raise GeometryMismatchError(
                f"{label} wavefunction has {len(other.symbols)} atoms, "
                f"expected {len(wfn_n.symbols)} to match N."
            )
        if list(other.symbols) != list(wfn_n.symbols):
            raise GeometryMismatchError(
                f"{label} wavefunction atom symbols do not match N."
            )
        if not np.allclose(other.charges, wfn_n.charges, atol=1e-3):
            raise GeometryMismatchError(
                f"{label} wavefunction nuclear charges do not match N."
            )
        expected = 1.0 if label == "N+1" else -1.0
        electron_diff = other.all_electrons - wfn_n.all_electrons
        # Occupations sum to the exact electron count even under Fermi
        # smearing, and EDF core densities integrate to the core count
        # (checked to ~1e-10 on Gaussian ECP .wfx files), so 0.1 electron
        # of slack is ample for file rounding while still catching a
        # wrong charge state.
        if abs(electron_diff - expected) > 0.1:
            notes = (
                missing_electrons_note(wfn_n, "N"),
                missing_electrons_note(other, label),
            )
            valence_diff = other.electrons - wfn_n.electrons
            if (
                bool(len(other.core_exponents)) != bool(len(wfn_n.core_exponents))
                and abs(valence_diff - expected) <= 0.1
            ):
                having = label if len(other.core_exponents) else "N"
                raise ValueError(
                    f"Only the {having} file has the density of the core electrons "
                    "that the effective core potential replaces. Use the same kind of "
                    "file for N and "
                    f"{label}: .wfx with the core density for both, or .wfn for both."
                )
            message = (
                f"{label} wavefunction has {electron_diff:+.2f} electrons "
                f"relative to N, expected {expected:+.0f}."
            )
            raise ValueError(" ".join((message, *filter(None, notes))))
        diff = np.linalg.norm(other.coords - wfn_n.coords, axis=1)
        max_diff = float(diff.max(initial=0.0))
        if max_diff > tolerance:
            raise GeometryMismatchError(
                f"{label} wavefunction geometry differs from N by {max_diff:.4f} bohr "
                f"(tolerance {tolerance:.4f} bohr)."
            )


def _basis_shells(wfn: Wavefunction) -> np.ndarray:
    """Return the distinct (center, angular momentum, exponent) rows, sorted."""
    rows = np.column_stack([wfn.centers, wfn.powers.sum(axis=1), wfn.exponents])
    return np.unique(rows.astype(float), axis=0)


def _same_basis(first: Wavefunction, second: Wavefunction) -> bool:
    a, b = _basis_shells(first), _basis_shells(second)
    return (
        a.shape == b.shape
        and np.array_equal(a[:, :2], b[:, :2])
        and np.allclose(a[:, 2], b[:, 2], rtol=_EXPONENT_RTOL, atol=0.0)
    )


def _multiplicity(wfn: Wavefunction) -> int | None:
    """Return 2 M_S + 1 of the occupations, or None if the file does not tell."""
    parts = wfn.spin_occupations()
    if parts is None:
        return None
    unpaired = abs(float(parts[0].sum() - parts[1].sum()))
    if abs(unpaired - round(unpaired)) > 0.01:
        return None
    return round(unpaired) + 1


def consistency_warnings(
    wfn_n: Wavefunction,
    wfn_plus: Wavefunction | None = None,
    wfn_minus: Wavefunction | None = None,
) -> list[str]:
    """Describe differences between the states that make the results doubtful.

    A Fukui function is a difference of densities at one level of theory, and one
    electron changes the number of unpaired electrons by one. The files name neither
    the functional nor the program settings, so equal files here do not prove that
    the levels are the same. Nothing is refused: the results stay those of the files.
    """
    messages = [missing_electrons_note(wfn_n, "N")]
    mult_n = _multiplicity(wfn_n)
    method_n = _ORCA_METHOD.search(wfn_n.title or "")
    for label, other in (("N+1", wfn_plus), ("N\N{MINUS SIGN}1", wfn_minus)):
        if other is None:
            continue
        messages.append(missing_electrons_note(other, label))
        if not _same_basis(wfn_n, other):
            messages.append(
                f"The {label} file has another basis set than the N file; the "
                "results contain the difference between the basis sets."
            )
        method = _ORCA_METHOD.search(other.title or "")
        if method_n and method and method_n[1] != method[1]:
            messages.append(
                f"The {label} file comes from another method ({method[1]}) than "
                f"the N file ({method_n[1]})."
            )
        mult = _multiplicity(other)
        if None not in (mult_n, mult) and abs(mult - mult_n) != 1:
            messages.append(
                f"Spin multiplicity {mult_n} for N but {mult} for {label}: "
                "the states differ by more than the one electron added or removed."
            )
    return [message for message in messages if message]


def _becke_a_matrix(symbols: list[str]) -> np.ndarray:
    """Compute Becke heteroatomic size-adjustment matrix a_AB (n_atoms, n_atoms)."""
    radii = np.array(
        [_BRAGG_SLATER_ANGSTROM.get(sym, 1.0) / BOHR_TO_ANGSTROM for sym in symbols],
        dtype=float,
    )
    chi = radii[:, None] / radii[None, :]
    u = (chi - 1.0) / (chi + 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(np.abs(u) < 1e-12, 0.0, u / (u * u - 1.0))
    a = np.clip(a, -0.5, 0.5)
    np.fill_diagonal(a, 0.0)
    return a


def becke_weights(
    points: np.ndarray,
    coords: np.ndarray,
    symbols: list[str],
    *,
    charges: np.ndarray | None = None,
    a_matrix: np.ndarray | None = None,
    r_ab: np.ndarray | None = None,
    check_cancel=None,
) -> np.ndarray:
    """Compute Becke fuzzy atomic partitioning weights w_A(r) of shape (M, n_atoms).

    Ghost atoms (``charges <= 0``, or ``Bq``/empty symbols when *charges* is
    omitted) are excluded from partitioning and always receive weight ``0.0``;
    for all real atoms, ``sum_A w_A(r) == 1`` at every point ``r``.
    """
    n_points = len(points)
    n_atoms = len(coords)
    if n_atoms == 0:
        return np.zeros((n_points, 0), dtype=float)

    if charges is not None:
        active_mask = np.asarray(charges, dtype=float) > 0.0
    else:
        active_mask = np.array(
            [str(sym).strip().upper() not in _GHOST_SYMBOLS for sym in symbols],
            dtype=bool,
        )
    active_idx = np.flatnonzero(active_mask)
    n_active = len(active_idx)
    if n_active == 0:
        return np.zeros((n_points, n_atoms), dtype=float)
    if n_active == 1:
        out = np.zeros((n_points, n_atoms), dtype=float)
        out[:, active_idx[0]] = 1.0
        return out

    if n_active < n_atoms:
        act_coords = coords[active_idx]
        act_symbols = [symbols[i] for i in active_idx]
        act_charges = (
            None if charges is None else np.asarray(charges, dtype=float)[active_idx]
        )
        act_a = None if a_matrix is None else a_matrix[np.ix_(active_idx, active_idx)]
        act_r = None if r_ab is None else r_ab[np.ix_(active_idx, active_idx)]
        act_weights = becke_weights(
            points,
            act_coords,
            act_symbols,
            charges=act_charges,
            a_matrix=act_a,
            r_ab=act_r,
            check_cancel=check_cancel,
        )
        out = np.zeros((n_points, n_atoms), dtype=float)
        out[:, active_idx] = act_weights
        return out

    if a_matrix is None:
        a_matrix = _becke_a_matrix(symbols)
    if r_ab is None:
        diff = coords[:, None, :] - coords[None, :, :]
        r_ab = np.linalg.norm(diff, axis=2)

    # Distances from each grid point to each nucleus: (M, n_atoms)
    r_a = np.linalg.norm(points[:, None, :] - coords[None, :, :], axis=2)
    cell = np.ones((n_points, n_atoms), dtype=float)

    for i in range(n_atoms):
        if check_cancel is not None:
            check_cancel()  # the pairs of a large molecule take seconds
        for j in range(i + 1, n_atoms):
            dist = r_ab[i, j]
            if dist <= 1e-12:
                continue
            mu = (r_a[:, i] - r_a[:, j]) / dist
            mu = np.clip(mu, -1.0, 1.0)
            a_ij = a_matrix[i, j]
            if a_ij != 0.0:
                nu = mu + a_ij * (1.0 - mu * mu)
                nu = np.clip(nu, -1.0, 1.0)
            else:
                nu = mu
            # Three iterations of Becke's switching polynomial p(x) = 1.5 x - 0.5 x^3
            for _ in range(3):
                nu = 0.5 * nu * (3.0 - nu * nu)
            s_ij = 0.5 * (1.0 - nu)
            s_ji = 1.0 - s_ij
            cell[:, i] *= s_ij
            cell[:, j] *= s_ji

    total = cell.sum(axis=1, keepdims=True)
    # Guard against underflow far from all nuclei by assigning to the nearest atom
    zero_mask = total[:, 0] <= 1e-300
    if np.any(zero_mask):
        nearest = np.argmin(r_a[zero_mask], axis=1)
        cell[zero_mask] = 0.0
        cell[zero_mask, nearest] = 1.0
        total[zero_mask, 0] = 1.0
    return cell / total


def _spherical_product_grid(
    polar: int, azimuthal: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-sphere points ``(P, 3)`` and solid-angle weights ``(P,)``."""
    u, wu = np.polynomial.legendre.leggauss(polar)
    phi = 2.0 * np.pi * np.arange(azimuthal, dtype=float) / azimuthal
    sin_theta = np.sqrt(1.0 - u * u)
    sphere = np.stack(
        [
            np.outer(sin_theta, np.cos(phi)),
            np.outer(sin_theta, np.sin(phi)),
            np.outer(u, np.ones(azimuthal, dtype=float)),
        ],
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(wu, azimuthal) * (2.0 * np.pi / azimuthal)
    return sphere, weights


def _integrate_becke_condensed(
    wfn_n: Wavefunction,
    wfn_plus: Wavefunction | None,
    wfn_minus: Wavefunction | None,
    *,
    radial: int = _QUAD_RADIAL,
    polar: int = _QUAD_POLAR,
    azimuthal: int = _QUAD_AZIMUTHAL,
    progress=None,
    check_cancel=None,
    max_workers: int | None = None,
    box: tuple[np.ndarray, np.ndarray] | None = None,
    outside: dict[str, np.ndarray] | None = None,
    atoms: list[int] | None = None,
    stage: str = "Integrating condensed atomic Fukui indices",
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Integrate condensed atomic Fukui indices and sum rules via Becke quadrature.

    Uses atom-centered Gauss-Legendre radial shells mapped via
    ``r = r_m * (1 + t) / (1 - t)`` (Becke 1988) paired with Gauss-Legendre
    polar x uniform azimuthal angular grids. Ghost atoms (``charge <= 0``)
    are excluded from quadrature centers and partitioning, receiving ``0.0``.

    With *box* (lowest and highest corner in bohr), *outside* receives the integral
    of each quantity over the space outside that box, for each atom. With *atoms*,
    only these are integrated and the others are left at zero.
    """
    keys: list[str] = []
    if wfn_plus is not None:
        keys.append("f_plus")
    if wfn_minus is not None:
        keys.append("f_minus")
    if wfn_plus is not None and wfn_minus is not None:
        keys.extend(("f_zero", "dual"))

    n_atoms = len(wfn_n.symbols)
    condensed = {key: np.zeros(n_atoms, dtype=float) for key in keys}
    active_indices = [i for i, q in enumerate(wfn_n.charges) if float(q) > 0.0]
    if not active_indices:
        return condensed, {key: 0.0 for key in keys}

    active_coords = wfn_n.coords[active_indices]
    active_symbols = [wfn_n.symbols[i] for i in active_indices]
    active_charges = np.asarray(wfn_n.charges, dtype=float)[active_indices]
    a_matrix = _becke_a_matrix(active_symbols)
    r_ab = np.linalg.norm(active_coords[:, None, :] - active_coords[None, :, :], axis=2)

    exps = [
        float(w.exponents.min())
        for w in (wfn_n, wfn_plus, wfn_minus)
        if w is not None and len(w.exponents)
    ]
    min_alpha = min(exps) if exps else 0.1
    mol_span = float(
        np.linalg.norm(wfn_n.coords[:, None, :] - wfn_n.coords[None, :, :], axis=2).max(
            initial=0.0
        )
    )
    r_max = max(25.0, math.sqrt(20.0 / min_alpha)) + mol_span

    t, wt = np.polynomial.legendre.leggauss(radial)
    r0 = (1.0 + t) / (1.0 - t)
    wr0 = wt * 2.0 / (1.0 - t) ** 2

    sph_hi, ws_hi = _spherical_product_grid(polar, azimuthal)
    sph_core, ws_core = _spherical_product_grid(
        min(polar, _QUAD_CORE_POLAR), min(azimuthal, _QUAD_CORE_AZIMUTHAL)
    )
    sph_far, ws_far = _spherical_product_grid(
        min(polar, _QUAD_FAR_POLAR), min(azimuthal, _QUAD_FAR_AZIMUTHAL)
    )

    def eval_atom(
        local_idx: int,
    ) -> tuple[int, dict[str, float], dict[str, float]]:
        if check_cancel is not None:
            check_cancel()
        atom_idx = active_indices[local_idx]
        sym = active_symbols[local_idx]
        center = active_coords[local_idx]
        bs_bohr = _BRAGG_SLATER_ANGSTROM.get(sym, 1.0) / BOHR_TO_ANGSTROM
        rm = bs_bohr if sym in ("H", "D", "T") else 0.5 * bs_bohr
        r_nodes = rm * r0
        wr_nodes = rm * wr0

        pts_list = []
        vol_list = []
        for ri, wri in zip(r_nodes, wr_nodes):
            if ri > r_max:
                continue
            if ri < 0.25 * bs_bohr:
                sph, ws = sph_core, ws_core
            elif ri <= 12.0:
                sph, ws = sph_hi, ws_hi
            else:
                sph, ws = sph_far, ws_far
            pts_list.append(center + ri * sph)
            vol_list.append((wri * ri * ri) * ws)

        totals = {key: 0.0 for key in keys}
        beyond = {key: 0.0 for key in keys}
        if not pts_list:
            return atom_idx, totals, beyond

        pts = np.concatenate(pts_list)
        vol = np.concatenate(vol_list)
        n_pts = len(pts)

        for start in range(0, n_pts, _QUAD_CHUNK_SIZE):
            if check_cancel is not None:
                check_cancel()
            stop = min(start + _QUAD_CHUNK_SIZE, n_pts)
            chunk_pts = pts[start:stop]
            w_becke = becke_weights(
                chunk_pts,
                active_coords,
                active_symbols,
                charges=active_charges,
                a_matrix=a_matrix,
                r_ab=r_ab,
                check_cancel=check_cancel,
            )[:, local_idx]
            mask = w_becke > _BECKE_WEIGHT_CUTOFF
            if not np.any(mask):
                continue
            pts_m = chunk_pts[mask]
            w_m = vol[start:stop][mask] * w_becke[mask]

            rho_n = wfn_n.density(pts_m)
            rho_p = wfn_plus.density(pts_m) if wfn_plus is not None else None
            rho_m = wfn_minus.density(pts_m) if wfn_minus is not None else None

            values = {}
            if rho_p is not None:
                values["f_plus"] = rho_p - rho_n
            if rho_m is not None:
                values["f_minus"] = rho_n - rho_m
            if rho_p is not None and rho_m is not None:
                values["f_zero"] = 0.5 * (rho_p - rho_m)
            for key, val in values.items():
                totals[key] += float(w_m @ val)
            if box is not None:
                far = ((pts_m < box[0]) | (pts_m > box[1])).any(axis=1)
                for key, val in values.items():
                    beyond[key] += float(w_m[far] @ val[far])

        for part in (totals, beyond):
            if "dual" in part:
                part["dual"] = part["f_plus"] - part["f_minus"]
        return atom_idx, totals, beyond

    def store(atom_idx, totals, beyond):
        for key, val in totals.items():
            condensed[key][atom_idx] = val
        if outside is not None and box is not None:
            for key, val in beyond.items():
                outside.setdefault(key, np.zeros(n_atoms))[atom_idx] = val

    wanted = [
        k for k, idx in enumerate(active_indices) if atoms is None or idx in atoms
    ]
    n_active = len(wanted)
    workers = max_workers or max(1, min(os.cpu_count() or 1, 8, n_active))
    completed = 0

    if workers == 1:
        for local_idx in wanted:
            store(*eval_atom(local_idx))
            completed += 1
            if progress is not None:
                progress(
                    stage,
                    completed / n_active,
                )
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(eval_atom, i) for i in wanted]
            try:
                for fut in futures:
                    if check_cancel is not None:
                        check_cancel()
                    store(*fut.result())
                    completed += 1
                    if progress is not None:
                        progress(
                            stage,
                            completed / n_active,
                        )
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise

    integrals = {key: float(arr.sum()) for key, arr in condensed.items()}
    return condensed, integrals


def _integrate_to_sum_rule(
    wfn_n: Wavefunction,
    wfn_plus: Wavefunction | None,
    wfn_minus: Wavefunction | None,
    first: tuple[int, int] = (_QUAD_POLAR, _QUAD_AZIMUTHAL),
    **options,
) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, np.ndarray]]:
    """Integrate, with finer angular grids where the sum over the atoms is off.

    Returns the condensed values, their sums and the parts outside ``options["box"]``.
    """
    wfns = (wfn_n, wfn_plus, wfn_minus)
    expected = {}
    if wfn_plus is not None:
        expected["f_plus"] = wfn_plus.all_electrons - wfn_n.all_electrons
    if wfn_minus is not None:
        expected["f_minus"] = wfn_n.all_electrons - wfn_minus.all_electrons
    outside: dict[str, np.ndarray] = {}
    condensed, integrals = _integrate_becke_condensed(
        *wfns, polar=first[0], azimuthal=first[1], outside=outside, **options
    )
    atoms = [i for i, charge in enumerate(wfn_n.charges) if float(charge) > 0.0]
    for polar, azimuthal in _QUAD_REFINED:
        if not atoms or all(
            abs(integrals[key] - value) <= _SUM_TOLERANCE
            for key, value in expected.items()
        ):
            break
        finer_outside: dict[str, np.ndarray] = {}
        finer, _ = _integrate_becke_condensed(
            *wfns,
            polar=polar,
            azimuthal=azimuthal,
            outside=finer_outside,
            atoms=atoms,
            stage="Refining condensed atomic Fukui indices",
            **options,
        )
        change = np.max([abs(finer[key] - condensed[key]) for key in expected], axis=0)
        for key in condensed:
            condensed[key][atoms] = finer[key][atoms]
            if key in finer_outside:
                outside[key][atoms] = finer_outside[key][atoms]
        integrals = {key: float(arr.sum()) for key, arr in condensed.items()}
        atoms = [i for i in atoms if change[i] > _ATOM_TOLERANCE]
    return condensed, integrals, outside


def build_grid_axes(
    coords: np.ndarray,
    spacing: float = 0.25,
    margin: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 1D Cartesian axes (xs, ys, zs), origin (3,), and spacing (3,) in bohr."""
    if len(coords) == 0:
        raise ValueError("Coordinates must contain at least one atom.")
    if not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Grid spacing must be positive.")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Grid margin must be non-negative.")
    lo = coords.min(axis=0) - margin
    hi = coords.max(axis=0) + margin
    counts = np.maximum(2, np.ceil((hi - lo) / spacing).astype(int) + 1)
    xs = lo[0] + np.arange(counts[0], dtype=float) * spacing
    ys = lo[1] + np.arange(counts[1], dtype=float) * spacing
    zs = lo[2] + np.arange(counts[2], dtype=float) * spacing
    origin = np.array([xs[0], ys[0], zs[0]], dtype=float)
    step = np.array([spacing, spacing, spacing], dtype=float)
    return xs, ys, zs, origin, step


def _evaluate_density_grid(
    wfn: Wavefunction,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    stage: str,
    progress=None,
    check_cancel=None,
    max_workers: int | None = None,
) -> np.ndarray:
    """Evaluate *wfn.density* on the 3D Cartesian grid using a thread pool over blocks."""
    shape = (len(xs), len(ys), len(zs))
    result = np.empty(shape, dtype=float)

    def eval_block(block):
        axes = [axis[part] for axis, part in zip((xs, ys, zs), block)]
        result[block] = wfn.block_density(*axes).reshape([len(axis) for axis in axes])

    def report(fraction):
        if progress is not None:
            progress(stage, fraction)

    evaluate_blocks(shape, eval_block, report, check_cancel, max_workers)
    return result


def compute_grid(
    wfn_n: Wavefunction,
    wfn_plus: Wavefunction | None = None,
    wfn_minus: Wavefunction | None = None,
    *,
    spacing: float = 0.25,
    margin: float = 4.0,
    progress=None,
    check_cancel=None,
    max_workers: int | None = None,
) -> FukuiGrid:
    """Evaluate Fukui functions and Becke-condensed atomic indices on a 3D grid.

    Parameters
    ----------
    wfn_n : Wavefunction
        Neutral (N-electron) wavefunction.
    wfn_plus : Wavefunction, optional
        Anion (N+1) wavefunction. Enables f+ (and f0, dual if wfn_minus is also given).
    wfn_minus : Wavefunction, optional
        Cation (N-1) wavefunction. Enables f- (and f0, dual if wfn_plus is also given).
    spacing : float
        Cartesian grid spacing in bohr.
    margin : float
        Padding around the molecular bounding box in bohr.
    progress : callable, optional
        ``progress(stage: str, fraction: float)`` with fraction in [0, 1].
    check_cancel : callable, optional
        Called periodically; may raise an exception to abort.
    max_workers : int, optional
        Number of worker threads for grid evaluation.
    """
    validate_wavefunctions(wfn_n, wfn_plus, wfn_minus)
    if check_cancel is not None:
        check_cancel()

    xs, ys, zs, origin, step = build_grid_axes(
        wfn_n.coords, spacing=spacing, margin=margin
    )
    nx, ny, nz = len(xs), len(ys), len(zs)
    if nx * ny * nz > MAX_GRID_POINTS:
        raise ValueError(
            f"Grid would have {nx * ny * nz:,} points "
            f"(limit {MAX_GRID_POINTS:,}); increase the spacing or "
            "reduce the margin."
        )
    dv = float(np.prod(step))

    rho_n = _evaluate_density_grid(
        wfn_n,
        xs,
        ys,
        zs,
        "Evaluating neutral (N) density",
        progress=progress,
        check_cancel=check_cancel,
        max_workers=max_workers,
    )
    rho_plus = None
    if wfn_plus is not None:
        rho_plus = _evaluate_density_grid(
            wfn_plus,
            xs,
            ys,
            zs,
            "Evaluating anion (N+1) density",
            progress=progress,
            check_cancel=check_cancel,
            max_workers=max_workers,
        )
    rho_minus = None
    if wfn_minus is not None:
        rho_minus = _evaluate_density_grid(
            wfn_minus,
            xs,
            ys,
            zs,
            "Evaluating cation (N-1) density",
            progress=progress,
            check_cancel=check_cancel,
            max_workers=max_workers,
        )

    fields: dict[str, np.ndarray] = {}
    if rho_plus is not None:
        fields["f_plus"] = rho_plus - rho_n
    if rho_minus is not None:
        fields["f_minus"] = rho_n - rho_minus
    if rho_plus is not None and rho_minus is not None:
        fields["f_zero"] = 0.5 * (rho_plus - rho_minus)
        fields["dual"] = fields["f_plus"] - fields["f_minus"]

    # Atom-centered Becke molecular quadrature for accurate condensed atomic
    # Fukui indices and sum-rule integrals (resolves nuclear cusps and diffuse
    # anion tails without Cartesian grid truncation error).
    condensed, integrals, outside = _integrate_to_sum_rule(
        wfn_n,
        wfn_plus,
        wfn_minus,
        progress=progress,
        check_cancel=check_cancel,
        max_workers=max_workers,
        box=(origin, np.array([xs[-1], ys[-1], zs[-1]])),
    )

    return FukuiGrid(
        symbols=list(wfn_n.symbols),
        coords=wfn_n.coords.copy(),
        origin=origin,
        spacing=step,
        shape=(nx, ny, nz),
        fields=fields,
        integrals=integrals,
        condensed=condensed,
        electrons_n=wfn_n.all_electrons,
        electrons_plus=None if wfn_plus is None else wfn_plus.all_electrons,
        electrons_minus=None if wfn_minus is None else wfn_minus.all_electrons,
        metadata={
            "cartesian_integrals": {
                key: float(arr.sum() * dv) for key, arr in fields.items()
            },
            # Parts of the integrals that lie outside the Cartesian grid.
            "outside": {key: float(arr.sum()) for key, arr in outside.items()},
        },
    )


def sum_rule_warnings(integrals: dict[str, float]) -> list[str]:
    """Report sums over the atoms that miss the exact value of 1."""
    return [
        f"The condensed {label} values add up to {integrals[key]:.4f} instead of 1: "
        "the integration or the electron counts of the files are not accurate."
        for key, label in (("f_plus", "f⁺"), ("f_minus", "f⁻"))
        if key in integrals and abs(integrals[key] - 1.0) > SUM_WARNING
    ]


def reaches_grid_edge(grid: FukuiGrid, quantity: str, isovalue: float) -> bool:
    """Whether the isosurfaces of *quantity* are cut open at the edge of the grid."""
    values, iso = grid.fields[quantity], abs(float(isovalue))
    return any(
        float(np.abs(values.take(end, axis=axis)).max()) >= iso
        for axis in range(3)
        for end in (0, -1)
    )


def no_surface_note(grid: FukuiGrid, quantity: str, isovalue: float) -> str:
    """Say that *quantity* reaches the isovalue nowhere on the grid, or return ""."""
    largest = float(np.abs(grid.fields[quantity]).max(initial=0.0))
    iso = abs(float(isovalue))
    if largest >= iso:
        return ""
    return f"No surface at ±{iso:g}: the largest value on the grid is {largest:.2g}."


def isosurface_meshes(
    grid: FukuiGrid,
    quantity: str,
    isovalue: float = 0.005,
    smooth: bool = True,
):
    """Build positive and negative PyVista isosurface meshes in Angstrom.

    Returns ``(pos_mesh, neg_mesh)``, where either element is ``None`` if the
    field does not reach ``+isovalue`` or ``-isovalue``.
    """
    if quantity not in grid.fields:
        raise KeyError(f"Quantity {quantity!r} is not available in this FukuiGrid.")
    iso = abs(float(isovalue))
    if not math.isfinite(iso) or iso <= 0:
        raise ValueError("Isovalue must be positive.")

    import pyvista as pv

    values = grid.fields[quantity]
    image = pv.ImageData(
        dimensions=grid.shape,
        spacing=tuple(grid.spacing * BOHR_TO_ANGSTROM),
        origin=tuple(grid.origin * BOHR_TO_ANGSTROM),
    )
    image.point_data["values"] = values.ravel(order="F")

    def extract(level: float):
        mesh = image.contour(isosurfaces=[level], scalars="values")
        if mesh.n_points == 0 or mesh.n_cells == 0:
            return None
        if smooth:
            try:
                mesh = mesh.smooth_taubin(n_iter=20, pass_band=0.1)
            except Exception:  # noqa: BLE001
                try:
                    mesh = mesh.smooth(n_iter=20)
                except Exception as exc:  # noqa: BLE001
                    _LOG.debug(
                        "Fukui Function Analyzer: mesh smoothing skipped: %s", exc
                    )
        if mesh.n_points == 0 or mesh.n_cells == 0:
            return None
        return mesh

    pos_mesh = extract(iso) if float(values.max()) >= iso else None
    neg_mesh = extract(-iso) if float(values.min()) <= -iso else None
    return pos_mesh, neg_mesh


def format_condensed_csv(
    symbols: list[str],
    condensed: dict[str, np.ndarray | list[float]],
    integrals: dict[str, float] | None = None,
    *,
    plugin_version: str = "",
    paths: dict[str, str] | None = None,
    warnings: list[str] | None = None,
) -> str:
    """Format condensed atomic Fukui indices as CSV with `#` header comments."""
    buf = io.StringIO()
    if plugin_version:
        buf.write(f"# Fukui Function Analyzer v{plugin_version}\n")
    if paths:
        for label, key in (("N", "wfn_n"), ("N+1", "wfn_plus"), ("N-1", "wfn_minus")):
            if paths.get(key):
                buf.write(f"# {label}: {ntpath.basename(paths[key])}\n")
    buf.write(
        "# Becke partition with Bragg-Slater radii, integrated on atom-centered grids\n"
    )
    for message in warnings or ():
        buf.write(f"# Warning: {message}\n")
    if integrals:
        for q in QUANTITY_ORDER:
            if q in integrals:
                buf.write(f"# Integral {q}: {float(integrals[q]):.6f}\n")
    cols = [q for q in QUANTITY_ORDER if q in condensed]
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Index", "Atom", *cols])
    for idx, sym in enumerate(symbols):
        row = [idx + 1, f"{sym}{idx + 1}"]
        for q in cols:
            row.append(f"{float(condensed[q][idx]):.6f}")
        writer.writerow(row)
    if cols:
        sum_row = ["", "Sum"]
        for q in cols:
            sum_row.append(f"{float(sum(condensed[q])):.6f}")
        writer.writerow(sum_row)
    return buf.getvalue()


def write_cube(
    path: str | os.PathLike[str],
    wfn: Wavefunction | None,
    grid: FukuiGrid,
    quantity: str,
    *,
    plugin_version: str = "",
) -> None:
    """Write *quantity* from *grid* in standard Gaussian ``.cube`` format (Bohr)."""
    if quantity not in grid.fields:
        raise KeyError(f"Quantity {quantity!r} is not available in this FukuiGrid.")

    values = grid.fields[quantity]
    nx, ny, nz = grid.shape
    origin = grid.origin
    dx, dy, dz = grid.spacing
    n_atoms = len(grid.symbols)

    version_tag = f" v{plugin_version}" if plugin_version else ""
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"Fukui Function Analyzer{version_tag} - {quantity}\n")
        handle.write(
            f"Atomic units; integral on this grid {values.sum() * dx * dy * dz:.4f}"
            f", over all space {grid.integrals[quantity]:.4f}\n"
        )
        handle.write(
            f"{n_atoms:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n"
        )
        handle.write(f"{nx:5d}{dx:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        handle.write(f"{ny:5d}{0.0:12.6f}{dy:12.6f}{0.0:12.6f}\n")
        handle.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{dz:12.6f}\n")

        for idx, (sym, xyz) in enumerate(zip(grid.symbols, grid.coords)):
            if wfn is not None and idx < len(wfn.charges):
                charge = float(wfn.charges[idx])
                atomic_num = (
                    0 if charge <= 0.0 else _SYMBOL_TO_ATOMIC_NUMBER.get(sym, 0)
                )
            else:
                atomic_num = _SYMBOL_TO_ATOMIC_NUMBER.get(sym, 0)
                charge = float(atomic_num)
            if atomic_num == 0 and charge > 0.0:
                atomic_num = round(charge)
            handle.write(
                f"{atomic_num:5d}{charge:12.6f}"
                f"{float(xyz[0]):12.6f}{float(xyz[1]):12.6f}{float(xyz[2]):12.6f}\n"
            )

        for ix in range(nx):
            for iy in range(ny):
                row = values[ix, iy, :]
                for start in range(0, nz, 6):
                    chunk = row[start : start + 6]
                    handle.write("".join(f"{float(v):14.5E}" for v in chunk) + "\n")


def to_results(
    wfns: dict[str, Wavefunction], grid: FukuiGrid, version: str, data: dict
) -> Results:
    """The Results that hold *grid* and what JSON knows of the window, *data*."""
    data = {
        **data,
        "integrals": {key: float(val) for key, val in grid.integrals.items()},
        "metadata": grid.metadata,
    }
    results = Results(wfns, data=data, version=version)
    results.set_box(grid.origin, grid.spacing)
    for key, values in grid.fields.items():
        results.arrays[key] = values
    for key, values in grid.condensed.items():
        results.arrays[f"condensed_{key}"] = values
    return results


def _numbers(values: object) -> dict[str, float]:
    """The finite numbers of a dictionary read from a file."""
    if not isinstance(values, dict):
        return {}
    return {
        str(key): float(val)
        for key, val in values.items()
        if isinstance(val, (int, float)) and math.isfinite(val)
    }


def from_results(results: Results) -> FukuiGrid:
    """The FukuiGrid of a result file; WfnError if it is damaged."""
    wfn_n = results.wfns.get("wfn_n")
    keys = [key for key in QUANTITY_ORDER if key in results.arrays]
    integrals = _numbers(results.data.get("integrals"))
    if wfn_n is None or not keys or any(key not in integrals for key in keys):
        raise WfnError("The result file is incomplete.")
    others = [results.wfns.get(slot) for slot in ("wfn_plus", "wfn_minus")]
    try:
        validate_wavefunctions(wfn_n, *others)
    except ValueError as exc:
        raise WfnError(str(exc)) from exc
    origin, spacing = results.box()
    shape = results.array(keys[0], None, None, None).shape
    metadata = results.data.get("metadata")
    electrons = [None if wfn is None else wfn.all_electrons for wfn in others]
    return FukuiGrid(
        symbols=list(wfn_n.symbols),
        coords=wfn_n.coords.copy(),
        origin=origin,
        spacing=np.array(np.broadcast_to(spacing, 3)),
        shape=shape,
        fields={key: results.array(key, *shape) for key in keys},
        integrals=integrals,
        condensed={
            key: results.array(f"condensed_{key}", len(wfn_n.symbols)) for key in keys
        },
        electrons_n=wfn_n.all_electrons,
        electrons_plus=electrons[0],
        electrons_minus=electrons[1],
        metadata={
            key: _numbers(metadata.get(key))
            for key in ("cartesian_integrals", "outside")
        }
        if isinstance(metadata, dict)
        else {},
    )
