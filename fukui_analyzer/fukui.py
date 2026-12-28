"""Real-space Fukui functions, dual descriptor, Becke condensation, and 3D isosurfaces.

All numerical grids and integrals are in atomic units (bohr, electrons / bohr^3).
3D isosurface meshes are returned in Angstrom for the MoleditPy 3D view.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import ntpath
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .wavefunction import _ELEMENTS, BOHR_TO_ANGSTROM, Wavefunction

_LOG = logging.getLogger(__name__)

#: Default on-disk cache directory for computed FukuiGrid results.
CACHE_DIR = os.path.join(
    os.path.expanduser("~"), ".moleditpy", "fukui_analyzer", "cache"
)

_SYMBOL_TO_ATOMIC_NUMBER = {sym: idx for idx, sym in enumerate(_ELEMENTS) if sym} | {
    "D": 1,
    "T": 1,
}

#: Maximum allowed coordinate difference between N, N+1, and N-1 wavefunctions (bohr).
GEOMETRY_TOLERANCE = 0.02

#: Bragg-Slater covalent radii (Angstrom) used for Becke heteroatomic partitioning.
#: Converted to bohr on use; fallback 1.0 Angstrom for unlisted elements.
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
    "Cs": 2.60, "Ba": 2.15, "La": 1.95, "Hf": 1.55, "Ta": 1.45, "W": 1.35, "Re": 1.35, "Os": 1.30,
    "Ir": 1.35, "Pt": 1.35, "Au": 1.35, "Hg": 1.50, "Tl": 1.90, "Pb": 1.80, "Bi": 1.60,
}  # fmt: skip

QUANTITY_ORDER = ("f_plus", "f_minus", "f_zero", "dual")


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
        diff = np.linalg.norm(other.coords - wfn_n.coords, axis=1)
        max_diff = float(diff.max(initial=0.0))
        if max_diff > tolerance:
            raise GeometryMismatchError(
                f"{label} wavefunction geometry differs from N by {max_diff:.4f} bohr "
                f"(tolerance {tolerance:.4f} bohr)."
            )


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
    a_matrix: np.ndarray | None = None,
    r_ab: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Becke fuzzy atomic partitioning weights w_A(r) of shape (M, n_atoms).

    At every point r, sum_A w_A(r) == 1.
    """
    n_points = len(points)
    n_atoms = len(coords)
    if n_atoms == 0:
        return np.zeros((n_points, 0), dtype=float)
    if n_atoms == 1:
        return np.ones((n_points, 1), dtype=float)

    if a_matrix is None:
        a_matrix = _becke_a_matrix(symbols)
    if r_ab is None:
        diff = coords[:, None, :] - coords[None, :, :]
        r_ab = np.linalg.norm(diff, axis=2)

    # Distances from each grid point to each nucleus: (M, n_atoms)
    r_a = np.linalg.norm(points[:, None, :] - coords[None, :, :], axis=2)
    cell = np.ones((n_points, n_atoms), dtype=float)

    for i in range(n_atoms):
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
    """Evaluate *wfn.density* on the 3D Cartesian grid using a thread pool over z-slices."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    xy_flat = np.column_stack([xx.ravel(), yy.ravel()])
    n_xy = len(xy_flat)

    def eval_slice(iz: int) -> tuple[int, np.ndarray]:
        if check_cancel is not None:
            check_cancel()
        pts = np.empty((n_xy, 3), dtype=float)
        pts[:, :2] = xy_flat
        pts[:, 2] = zs[iz]
        rho_slice = wfn.density(pts).reshape(nx, ny)
        return iz, rho_slice

    result = np.empty((nx, ny, nz), dtype=float)
    workers = max_workers or max(1, min(os.cpu_count() or 1, 8, nz))
    completed = 0

    if workers == 1:
        for iz in range(nz):
            _, rho_slice = eval_slice(iz)
            result[:, :, iz] = rho_slice
            completed += 1
            if progress is not None:
                progress(stage, completed / nz)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(eval_slice, iz) for iz in range(nz)]
            try:
                for fut in futures:
                    if check_cancel is not None:
                        check_cancel()
                    iz, rho_slice = fut.result()
                    result[:, :, iz] = rho_slice
                    completed += 1
                    if progress is not None:
                        progress(stage, completed / nz)
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise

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

    integrals = {key: float(arr.sum() * dv) for key, arr in fields.items()}

    # Becke fuzzy atomic partitioning, integrated slice by slice along z
    n_atoms = len(wfn_n.symbols)
    condensed = {key: np.zeros(n_atoms, dtype=float) for key in fields}
    a_matrix = _becke_a_matrix(wfn_n.symbols)
    r_ab = np.linalg.norm(wfn_n.coords[:, None, :] - wfn_n.coords[None, :, :], axis=2)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    xy_flat = np.column_stack([xx.ravel(), yy.ravel()])
    n_xy = len(xy_flat)
    pts = np.empty((n_xy, 3), dtype=float)
    pts[:, :2] = xy_flat

    for iz in range(nz):
        if check_cancel is not None:
            check_cancel()
        pts[:, 2] = zs[iz]
        weights = becke_weights(
            pts, wfn_n.coords, wfn_n.symbols, a_matrix=a_matrix, r_ab=r_ab
        )
        for key, arr in fields.items():
            vals = arr[:, :, iz].ravel()
            condensed[key] += (vals @ weights) * dv
        if progress is not None:
            progress("Integrating condensed atomic Fukui indices", (iz + 1) / nz)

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
    )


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
) -> str:
    """Format condensed atomic Fukui indices as CSV with `#` header comments."""
    buf = io.StringIO()
    if plugin_version:
        buf.write(f"# Fukui Function Analyzer v{plugin_version}\n")
    if paths:
        for label, key in (("N", "wfn_n"), ("N+1", "wfn_plus"), ("N-1", "wfn_minus")):
            if paths.get(key):
                buf.write(f"# {label}: {ntpath.basename(paths[key])}\n")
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


def cache_key(
    paths: dict[str, str],
    spacing: float,
    margin: float,
    plugin_version: str = "",
) -> str:
    """Compute a SHA-256 cache key from wavefunction file contents and grid settings."""
    digest = hashlib.sha256()
    digest.update(f"v:{plugin_version}\0".encode())
    digest.update(f"spacing:{float(spacing):.10g}\0".encode())
    digest.update(f"margin:{float(margin):.10g}\0".encode())
    for slot in ("wfn_n", "wfn_plus", "wfn_minus"):
        digest.update(f"slot:{slot}\0".encode())
        path = paths.get(slot) or ""
        if path:
            digest.update(b"present\0")
            with open(path, "rb") as handle:
                while True:
                    chunk = handle.read(65536)
                    if not chunk:
                        break
                    digest.update(chunk)
        else:
            digest.update(b"absent\0")
    return digest.hexdigest()


def save_cached_grid(
    grid: FukuiGrid,
    key: str,
    cache_dir: str | None = None,
) -> str | None:
    """Save *grid* to ``<cache_dir>/<key>.npz`` atomically. Returns path or None."""
    target_dir = cache_dir or CACHE_DIR
    final_path = os.path.join(target_dir, f"{key}.npz")
    tmp_path = os.path.join(target_dir, f"{key}.{os.getpid()}.tmp")
    quantities = grid.available_quantities
    meta = {
        "symbols": list(grid.symbols),
        "shape": list(grid.shape),
        "quantities": quantities,
        "integrals": {k: float(grid.integrals[k]) for k in quantities},
        "electrons_n": float(grid.electrons_n),
        "electrons_plus": (
            None if grid.electrons_plus is None else float(grid.electrons_plus)
        ),
        "electrons_minus": (
            None if grid.electrons_minus is None else float(grid.electrons_minus)
        ),
    }
    arrays: dict[str, np.ndarray] = {
        "meta": np.array(json.dumps(meta)),
        "coords": np.asarray(grid.coords, dtype=float),
        "origin": np.asarray(grid.origin, dtype=float),
        "spacing": np.asarray(grid.spacing, dtype=float),
    }
    for q in quantities:
        arrays[f"field_{q}"] = np.asarray(grid.fields[q], dtype=float)
        arrays[f"condensed_{q}"] = np.asarray(grid.condensed[q], dtype=float)

    try:
        os.makedirs(target_dir, exist_ok=True)
        with open(tmp_path, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp_path, final_path)
    except OSError as exc:
        _LOG.warning("Fukui Function Analyzer: caching grid failed: %s", exc)
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return None
    return final_path


def load_cached_grid(
    key: str,
    cache_dir: str | None = None,
) -> FukuiGrid | None:
    """Load a cached ``FukuiGrid`` for *key*, or return None if absent/invalid."""
    path = os.path.join(cache_dir or CACHE_DIR, f"{key}.npz")
    if not os.path.isfile(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"].item()))
            symbols = [str(s) for s in meta["symbols"]]
            shape = tuple(int(v) for v in meta["shape"])
            if len(shape) != 3:
                return None
            coords = np.array(data["coords"], dtype=float)
            origin = np.array(data["origin"], dtype=float)
            spacing = np.array(data["spacing"], dtype=float)
            quantities = [q for q in meta["quantities"] if q in QUANTITY_ORDER]
            if not quantities:
                return None
            fields: dict[str, np.ndarray] = {}
            condensed: dict[str, np.ndarray] = {}
            integrals: dict[str, float] = {}
            for q in quantities:
                field_arr = np.array(data[f"field_{q}"], dtype=float)
                cond_arr = np.array(data[f"condensed_{q}"], dtype=float)
                if field_arr.shape != shape or cond_arr.shape != (len(symbols),):
                    return None
                fields[q] = field_arr
                condensed[q] = cond_arr
                integrals[q] = float(meta["integrals"][q])
            return FukuiGrid(
                symbols=symbols,
                coords=coords,
                origin=origin,
                spacing=spacing,
                shape=shape,
                fields=fields,
                integrals=integrals,
                condensed=condensed,
                electrons_n=float(meta["electrons_n"]),
                electrons_plus=(
                    None
                    if meta.get("electrons_plus") is None
                    else float(meta["electrons_plus"])
                ),
                electrons_minus=(
                    None
                    if meta.get("electrons_minus") is None
                    else float(meta["electrons_minus"])
                ),
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        _LOG.warning(
            "Fukui Function Analyzer: ignoring unreadable cache %s: %s", path, exc
        )
        return None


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
        handle.write("Real-space Fukui descriptor in atomic units (bohr, e/bohr^3)\n")
        handle.write(
            f"{n_atoms:5d}{origin[0]:12.6f}{origin[1]:12.6f}{origin[2]:12.6f}\n"
        )
        handle.write(f"{nx:5d}{dx:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        handle.write(f"{ny:5d}{0.0:12.6f}{dy:12.6f}{0.0:12.6f}\n")
        handle.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{dz:12.6f}\n")

        for idx, (sym, xyz) in enumerate(zip(grid.symbols, grid.coords)):
            if wfn is not None and idx < len(wfn.charges):
                charge = float(wfn.charges[idx])
            else:
                charge = float(_SYMBOL_TO_ATOMIC_NUMBER.get(sym, 0))
            atomic_num = _SYMBOL_TO_ATOMIC_NUMBER.get(sym, 0)
            if atomic_num == 0 and charge > 0:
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
                    handle.write("".join(f"{float(v):13.5E}" for v in chunk) + "\n")
