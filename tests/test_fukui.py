"""Unit tests for real-space Fukui functions, Becke condensation, and 3D isosurfaces."""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest

from fukui_analyzer.fukui import (
    CalculationCancelled,
    GeometryMismatchError,
    becke_weights,
    build_grid_axes,
    cache_key,
    compute_grid,
    format_condensed_csv,
    isosurface_meshes,
    load_cached_grid,
    save_cached_grid,
    validate_wavefunctions,
    write_cube,
)
from fukui_analyzer.wavefunction import BOHR_TO_ANGSTROM, read_wfn

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


def _clone_with_occ(wfn, occ):
    cloned = copy.deepcopy(wfn)
    cloned.occupations = np.asarray(occ, dtype=float)
    return cloned


def _synthetic_h2o_triplet():
    """Build exact N, N+1, N-1 wavefunctions from h2o_631gd.wfn (5 orbitals).

    - N+1: occ = [2, 2, 2, 2, 2] (10 e-)
    - N:   occ = [2, 2, 2, 2, 1] (9 e-)
    - N-1: occ = [2, 2, 2, 1, 1] (8 e-)

    Thus:
    - f+(r) = |phi_4(r)|^2          -> exact integral = 1
    - f-(r) = |phi_3(r)|^2          -> exact integral = 1
    - f0(r) = 0.5*(|phi_4|^2+|phi_3|^2) -> exact integral = 1
    - dual(r) = |phi_4|^2 - |phi_3|^2   -> exact integral = 0, both + and - lobes
    """
    base = read_wfn(os.path.join(FOLDER, "h2o_631gd.wfn"))
    assert len(base.occupations) == 5
    wfn_plus = _clone_with_occ(base, [2.0, 2.0, 2.0, 2.0, 2.0])
    wfn_n = _clone_with_occ(base, [2.0, 2.0, 2.0, 2.0, 1.0])
    wfn_minus = _clone_with_occ(base, [2.0, 2.0, 2.0, 1.0, 1.0])
    return wfn_n, wfn_plus, wfn_minus


def test_exact_integral_and_condensed_sum_rules():
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()
    grid = compute_grid(wfn_n, wfn_plus, wfn_minus, spacing=0.25, margin=5.0)

    assert grid.available_quantities == ["f_plus", "f_minus", "f_zero", "dual"]

    # Real-space integral sum rules
    assert grid.integrals["f_plus"] == pytest.approx(1.0, abs=0.005)
    assert grid.integrals["f_minus"] == pytest.approx(1.0, abs=0.005)
    assert grid.integrals["f_zero"] == pytest.approx(1.0, abs=0.005)
    assert grid.integrals["dual"] == pytest.approx(0.0, abs=0.005)

    # Becke condensed atomic sum rules (partition of unity -> exact match to grid integral)
    for key in ("f_plus", "f_minus", "f_zero", "dual"):
        assert float(grid.condensed[key].sum()) == pytest.approx(
            grid.integrals[key], abs=1e-12
        )

    assert float(grid.condensed["f_plus"].sum()) == pytest.approx(1.0, abs=0.005)
    assert float(grid.condensed["f_minus"].sum()) == pytest.approx(1.0, abs=0.005)
    assert float(grid.condensed["f_zero"].sum()) == pytest.approx(1.0, abs=0.005)
    assert float(grid.condensed["dual"].sum()) == pytest.approx(0.0, abs=0.005)

    # Water symmetry: the two H atoms should have matching condensed Fukui indices
    h_indices = [i for i, sym in enumerate(grid.symbols) if sym == "H"]
    assert len(h_indices) == 2
    for key in ("f_plus", "f_minus", "f_zero", "dual"):
        assert grid.condensed[key][h_indices[0]] == pytest.approx(
            grid.condensed[key][h_indices[1]], abs=0.005
        )


def test_single_sided_f_plus_and_f_minus():
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()

    grid_plus = compute_grid(wfn_n, wfn_plus=wfn_plus, spacing=0.4, margin=4.0)
    assert grid_plus.available_quantities == ["f_plus"]
    assert grid_plus.integrals["f_plus"] == pytest.approx(1.0, abs=0.02)

    grid_minus = compute_grid(wfn_n, wfn_minus=wfn_minus, spacing=0.4, margin=4.0)
    assert grid_minus.available_quantities == ["f_minus"]
    assert grid_minus.integrals["f_minus"] == pytest.approx(1.0, abs=0.02)


def test_geometry_validation():
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()

    # Missing both N+1 and N-1
    with pytest.raises(ValueError, match="At least one"):
        validate_wavefunctions(wfn_n, None, None)

    # Small perturbation within tolerance (0.01 bohr < 0.02 bohr) is accepted
    slightly_shifted = copy.deepcopy(wfn_plus)
    slightly_shifted.coords[0, 0] += 0.01
    validate_wavefunctions(wfn_n, slightly_shifted, None)

    # Perturbation beyond tolerance (0.05 bohr > 0.02 bohr) is rejected
    shifted = copy.deepcopy(wfn_plus)
    shifted.coords[0, 0] += 0.05
    with pytest.raises(GeometryMismatchError, match="geometry differs"):
        validate_wavefunctions(wfn_n, shifted, None)

    # Symbol mismatch is rejected
    wrong_sym = copy.deepcopy(wfn_minus)
    wrong_sym.symbols[0] = "S"
    with pytest.raises(GeometryMismatchError, match="symbols"):
        validate_wavefunctions(wfn_n, None, wrong_sym)

    # Atom count mismatch is rejected
    benzene = read_wfn(os.path.join(FOLDER, "benzene.wfn"))
    with pytest.raises(GeometryMismatchError, match="atoms"):
        validate_wavefunctions(wfn_n, benzene, None)


def test_becke_partition_of_unity():
    coords = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [-0.4, 1.3, 0.0]])
    symbols = ["O", "H", "H"]
    rng = np.random.default_rng(42)
    pts = rng.uniform(-5.0, 5.0, size=(500, 3))
    weights = becke_weights(pts, coords, symbols)
    assert weights.shape == (500, 3)
    assert np.all(weights >= 0.0)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-12)


def test_dual_sign_isosurfaces():
    pytest.importorskip("pyvista")
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()
    grid = compute_grid(wfn_n, wfn_plus, wfn_minus, spacing=0.3, margin=4.0)

    # Dual descriptor has both positive and negative lobes
    pos_mesh, neg_mesh = isosurface_meshes(grid, "dual", isovalue=0.005, smooth=True)
    assert pos_mesh is not None and pos_mesh.n_points > 0 and pos_mesh.n_cells > 0
    assert neg_mesh is not None and neg_mesh.n_points > 0 and neg_mesh.n_cells > 0

    # Coordinates should be in Angstrom inside the grid bounding box
    lo_ang = grid.origin * BOHR_TO_ANGSTROM - 1e-6
    hi_ang = (
        grid.origin + (np.array(grid.shape) - 1) * grid.spacing
    ) * BOHR_TO_ANGSTROM + 1e-6
    assert np.all(pos_mesh.points >= lo_ang)
    assert np.all(pos_mesh.points <= hi_ang)

    # f+ is strictly non-negative here -> positive mesh only
    pos_only, neg_none = isosurface_meshes(grid, "f_plus", isovalue=0.005, smooth=False)
    assert pos_only is not None and pos_only.n_points > 0
    assert neg_none is None

    # Huge isovalue -> neither lobe exists
    p_none, n_none = isosurface_meshes(grid, "dual", isovalue=100.0, smooth=False)
    assert p_none is None and n_none is None


def test_cancellation_and_progress():
    wfn_n, wfn_plus, _ = _synthetic_h2o_triplet()
    stages = []

    def on_progress(stage, frac):
        stages.append((stage, frac))

    compute_grid(
        wfn_n, wfn_plus, spacing=0.6, margin=2.0, progress=on_progress, max_workers=1
    )
    assert len(stages) > 0
    assert stages[-1][1] == pytest.approx(1.0)

    calls = 0

    def cancel_soon():
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise CalculationCancelled

    with pytest.raises(CalculationCancelled):
        compute_grid(
            wfn_n,
            wfn_plus,
            spacing=0.5,
            margin=2.0,
            check_cancel=cancel_soon,
            max_workers=1,
        )


def test_format_condensed_csv():
    csv_text = format_condensed_csv(
        ["O", "H", "H"],
        {"f_plus": np.array([0.8, 0.1, 0.1]), "dual": np.array([0.2, -0.1, -0.1])},
        {"f_plus": 1.0, "dual": 0.0},
        plugin_version="0.0.1",
        paths={"wfn_n": "/tmp/h2o_n.wfn", "wfn_plus": "/tmp/h2o_anion.wfn"},
    )
    lines = csv_text.strip().splitlines()
    assert lines[0] == "# Fukui Function Analyzer v0.0.1"
    assert "# N: h2o_n.wfn" in lines
    assert "Index,Atom,f_plus,dual" in lines
    assert "1,O1,0.800000,0.200000" in lines
    assert ",Sum,1.000000,0.000000" in lines


def test_zero_atom_and_nonfinite_validation():
    wfn_n, wfn_plus, _ = _synthetic_h2o_triplet()
    empty = copy.deepcopy(wfn_n)
    empty.symbols = []
    empty.coords = np.zeros((0, 3), dtype=float)
    with pytest.raises(ValueError, match="no atoms"):
        validate_wavefunctions(empty, wfn_plus, None)
    with pytest.raises(ValueError, match="at least one atom"):
        build_grid_axes(np.zeros((0, 3), dtype=float))
    with pytest.raises(ValueError, match="positive"):
        build_grid_axes(wfn_n.coords, spacing=float("nan"))
    with pytest.raises(ValueError, match="non-negative"):
        build_grid_axes(wfn_n.coords, margin=float("inf"))

    grid = compute_grid(wfn_n, wfn_plus, spacing=0.6, margin=2.0, max_workers=1)
    with pytest.raises(ValueError, match="positive"):
        isosurface_meshes(grid, "f_plus", isovalue=float("nan"))
    with pytest.raises(ValueError, match="positive"):
        isosurface_meshes(grid, "f_plus", isovalue=float("inf"))


def test_becke_single_atom_and_ghost_atoms():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-2.0, 0.5, 1.0]])

    w_zero = becke_weights(pts, np.zeros((0, 3)), [])
    assert w_zero.shape == (3, 0)

    w_one = becke_weights(pts, np.array([[0.0, 0.0, 0.0]]), ["He"])
    assert w_one.shape == (3, 1)
    assert np.allclose(w_one, 1.0)

    # Ghost atom and coincident atom should not produce NaN or break partition of unity
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    w_ghost = becke_weights(pts, coords, ["O", "Bq", ""])
    assert w_ghost.shape == (3, 3)
    assert np.all(np.isfinite(w_ghost))
    assert np.allclose(w_ghost.sum(axis=1), 1.0, atol=1e-12)


def test_multithreaded_cancellation():
    wfn_n, wfn_plus, _ = _synthetic_h2o_triplet()
    calls = 0

    def cancel_soon():
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise CalculationCancelled

    with pytest.raises(CalculationCancelled):
        compute_grid(
            wfn_n,
            wfn_plus,
            spacing=0.5,
            margin=2.0,
            check_cancel=cancel_soon,
            max_workers=4,
        )


def test_csv_sum_row_without_integrals_and_windows_paths():
    csv_text = format_condensed_csv(
        ["O", "H", "H"],
        {"f_plus": [0.7, 0.15, 0.15]},
        integrals=None,
        paths={"wfn_n": r"C:\Users\demo\h2o_n.wfn"},
    )
    lines = csv_text.strip().splitlines()
    assert "# N: h2o_n.wfn" in lines
    assert lines[-1] == ",Sum,1.000000"


def test_disk_cache_roundtrip_and_invalidation(tmp_path):
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()
    grid = compute_grid(wfn_n, wfn_plus, wfn_minus, spacing=0.5, margin=2.5)

    p_n = tmp_path / "n.wfn"
    p_plus = tmp_path / "plus.wfn"
    p_minus = tmp_path / "minus.wfn"
    p_n.write_text("neutral-v1", encoding="utf-8")
    p_plus.write_text("anion-v1", encoding="utf-8")
    p_minus.write_text("cation-v1", encoding="utf-8")
    paths = {"wfn_n": str(p_n), "wfn_plus": str(p_plus), "wfn_minus": str(p_minus)}

    k1 = cache_key(paths, spacing=0.5, margin=2.5, plugin_version="0.0.3")
    k_same = cache_key(paths, spacing=0.5, margin=2.5, plugin_version="0.0.3")
    assert k1 == k_same

    # Invalidation on spacing, margin, version, slot swap, and file content change
    assert cache_key(paths, spacing=0.25, margin=2.5, plugin_version="0.0.3") != k1
    assert cache_key(paths, spacing=0.5, margin=4.0, plugin_version="0.0.3") != k1
    assert cache_key(paths, spacing=0.5, margin=2.5, plugin_version="0.0.4") != k1
    assert cache_key(
        {"wfn_n": str(p_n), "wfn_plus": str(p_plus), "wfn_minus": ""},
        spacing=0.5,
        margin=2.5,
        plugin_version="0.0.3",
    ) != cache_key(
        {"wfn_n": str(p_n), "wfn_plus": "", "wfn_minus": str(p_plus)},
        spacing=0.5,
        margin=2.5,
        plugin_version="0.0.3",
    )

    cache_dir = str(tmp_path / "cache")
    assert load_cached_grid(k1, cache_dir=cache_dir) is None
    saved_path = save_cached_grid(grid, k1, cache_dir=cache_dir)
    assert saved_path is not None and os.path.isfile(saved_path)

    loaded = load_cached_grid(k1, cache_dir=cache_dir)
    assert loaded is not None
    assert loaded.symbols == grid.symbols
    assert loaded.shape == grid.shape
    assert loaded.available_quantities == grid.available_quantities
    assert np.allclose(loaded.coords, grid.coords)
    assert np.allclose(loaded.origin, grid.origin)
    assert np.allclose(loaded.spacing, grid.spacing)
    for q in grid.available_quantities:
        assert np.allclose(loaded.fields[q], grid.fields[q])
        assert np.allclose(loaded.condensed[q], grid.condensed[q])
        assert loaded.integrals[q] == pytest.approx(grid.integrals[q])

    # Content change invalidates cache key
    p_plus.write_text("anion-v2", encoding="utf-8")
    k_changed = cache_key(paths, spacing=0.5, margin=2.5, plugin_version="0.0.3")
    assert k_changed != k1
    assert load_cached_grid(k_changed, cache_dir=cache_dir) is None

    # Corrupted cache file returns None cleanly
    corrupt_path = tmp_path / "cache" / f"{k_changed}.npz"
    corrupt_path.write_bytes(b"not a valid npz archive")
    assert load_cached_grid(k_changed, cache_dir=cache_dir) is None


def test_write_cube_format_and_values(tmp_path):
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()
    grid = compute_grid(wfn_n, wfn_plus, wfn_minus, spacing=0.6, margin=2.0)

    cube_path = tmp_path / "h2o_dual.cube"
    write_cube(cube_path, wfn_n, grid, "dual", plugin_version="0.0.3")

    lines = cube_path.read_text(encoding="utf-8").splitlines()
    assert "Fukui Function Analyzer v0.0.3 - dual" in lines[0]

    # Line 3: n_atoms and origin (Bohr)
    parts = lines[2].split()
    assert int(parts[0]) == 3
    assert np.allclose([float(x) for x in parts[1:4]], grid.origin, atol=1e-5)

    # Lines 4-6: grid dimensions and voxel vectors (Bohr)
    nx, ny, nz = grid.shape
    for axis, (n_expected, sp_expected) in enumerate(zip((nx, ny, nz), grid.spacing)):
        row = lines[3 + axis].split()
        assert int(row[0]) == n_expected
        vec = [float(x) for x in row[1:4]]
        expected_vec = [0.0, 0.0, 0.0]
        expected_vec[axis] = float(sp_expected)
        assert np.allclose(vec, expected_vec, atol=1e-5)

    # Atom lines (lines 6..8): atomic number, charge, coordinates (Bohr)
    atom_lines = lines[6 : 6 + 3]
    atomic_nums = [int(ln.split()[0]) for ln in atom_lines]
    assert sorted(atomic_nums) == [1, 1, 8]
    for idx, ln in enumerate(atom_lines):
        toks = ln.split()
        assert float(toks[1]) == pytest.approx(float(wfn_n.charges[idx]), abs=1e-5)
        assert np.allclose([float(x) for x in toks[2:5]], grid.coords[idx], atol=1e-5)

    # Volumetric data: 6 values per line, C-order (x outer, y middle, z inner)
    data_lines = lines[6 + 3 :]
    assert all(1 <= len(ln.split()) <= 6 for ln in data_lines)
    parsed = np.array([float(v) for ln in data_lines for v in ln.split()], dtype=float)
    assert parsed.size == nx * ny * nz
    assert np.allclose(
        parsed.reshape(grid.shape), grid.fields["dual"], rtol=1e-4, atol=1e-7
    )

    with pytest.raises(KeyError):
        write_cube(tmp_path / "missing.cube", wfn_n, grid, "nonexistent")
