"""Unit tests for real-space Fukui functions, Becke condensation, and 3D isosurfaces."""

from __future__ import annotations

import copy
import gzip
import os
import re

import numpy as np
import pytest

from fukui_analyzer import fukui
from fukui_analyzer.fukui import (
    MAX_GRID_POINTS,
    CalculationCancelled,
    GeometryMismatchError,
    becke_weights,
    build_grid_axes,
    compute_grid,
    consistency_warnings,
    format_condensed_csv,
    isosurface_meshes,
    missing_electrons_note,
    reaches_grid_edge,
    sum_rule_warnings,
    validate_wavefunctions,
    write_cube,
)
from fukui_analyzer.wavefunction import (
    BOHR_TO_ANGSTROM,
    Wavefunction,
    parse_wfn,
    read_wfn,
)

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


def test_capital_label_of_an_ecp_atom_from_gamess():
    """GAMESS, BiH3, RHF/SBKJC: "BI" with charge 5 is bismuth, not boron."""
    wfn = read_wfn(os.path.join(FOLDER, "gamess_bih3_sbkjc.wfn"))
    assert wfn.symbols == ["Bi", "H", "H", "H"]
    assert wfn.missing_cores() == [0]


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

    # Small perturbation within tolerance (0.004 bohr < 0.005 bohr) is accepted
    slightly_shifted = copy.deepcopy(wfn_plus)
    slightly_shifted.coords[0, 0] += 0.004
    validate_wavefunctions(wfn_n, slightly_shifted, None)

    # 0.01 bohr already puts a -0.21 artifact minimum into f+; rejected
    artifact = copy.deepcopy(wfn_plus)
    artifact.coords[0, 0] += 0.01
    with pytest.raises(GeometryMismatchError, match="geometry differs"):
        validate_wavefunctions(wfn_n, artifact, None)

    # Perturbation beyond tolerance is rejected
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


def test_write_cube_format_and_values(tmp_path):
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()
    grid = compute_grid(wfn_n, wfn_plus, wfn_minus, spacing=0.6, margin=2.0)

    cube_path = tmp_path / "h2o_dual.cube"
    write_cube(cube_path, wfn_n, grid, "dual", plugin_version="0.0.4")

    lines = cube_path.read_text(encoding="utf-8").splitlines()
    assert "Fukui Function Analyzer v0.0.4 - dual" in lines[0]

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


def test_electron_count_and_charge_validation():
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()
    # Swapped anion/cation files must not silently give integrals near -1.
    with pytest.raises(ValueError, match="electrons relative to N"):
        validate_wavefunctions(wfn_n, wfn_minus, wfn_plus)
    with pytest.raises(ValueError, match="electrons relative to N"):
        validate_wavefunctions(wfn_n, wfn_n, None)
    wrong_charge = copy.deepcopy(wfn_plus)
    wrong_charge.charges[0] = 7.0
    with pytest.raises(GeometryMismatchError, match="nuclear charges"):
        validate_wavefunctions(wfn_n, wrong_charge, None)

    # Boundary of the 0.1-electron tolerance: rounding-level deviations
    # pass, a clearly wrong electron count does not.
    near = copy.deepcopy(wfn_plus)
    near.occupations[0] += 0.09
    validate_wavefunctions(wfn_n, near, None)
    far = copy.deepcopy(wfn_plus)
    far.occupations[0] += 0.11
    with pytest.raises(ValueError, match="electrons relative to N"):
        validate_wavefunctions(wfn_n, far, None)
    far_minus = copy.deepcopy(wfn_minus)
    far_minus.occupations[0] -= 0.11
    with pytest.raises(ValueError, match="electrons relative to N"):
        validate_wavefunctions(wfn_n, None, far_minus)


def test_grid_cap_rejects_before_allocation():
    benzene = read_wfn(os.path.join(FOLDER, "benzene.wfn"))
    plus = _clone_with_occ(benzene, benzene.occupations.copy())
    plus.occupations[0] += 1.0
    # GUI extremes: 207M points / ~10.8 GiB retained without the cap.
    with pytest.raises(ValueError, match="points.*limit"):
        compute_grid(benzene, plus, spacing=0.05, margin=12.0)
    assert MAX_GRID_POINTS == 16_000_000


def test_wavefunction_validation_outside_canonical():
    wfn_n, wfn_plus, _ = _synthetic_h2o_triplet()
    cases = []
    bad = copy.deepcopy(wfn_plus)
    bad.coords[0, 0] = float("nan")
    cases.append(bad)
    bad = copy.deepcopy(wfn_plus)
    bad.occupations[0] = float("nan")
    cases.append(bad)
    bad = copy.deepcopy(wfn_plus)
    bad.coefficients[0, 0] = float("inf")
    cases.append(bad)
    bad = copy.deepcopy(wfn_plus)
    bad.exponents[0] = -1.0
    cases.append(bad)
    bad = copy.deepcopy(wfn_plus)
    bad.occupations[0] = -0.5
    cases.append(bad)
    # Negative EDF core exponent: all_electrons becomes NaN, which used
    # to disable the electron-count check entirely.
    bad = copy.deepcopy(wfn_plus)
    bad.core_centers = np.array([0])
    bad.core_exponents = np.array([-5.0])
    bad.core_coefficients = np.array([1.0])
    cases.append(bad)
    for bad_wfn in cases:
        with pytest.raises(ValueError):
            validate_wavefunctions(wfn_n, bad_wfn, None)
    # Valid EDF core passes.
    good = copy.deepcopy(wfn_plus)
    good.core_centers = np.array([0])
    good.core_exponents = np.array([5.0])
    good.core_coefficients = np.array([0.0])
    validate_wavefunctions(wfn_n, good, None)


def test_csv_names_the_integrals_and_the_partition():
    text = format_condensed_csv(["O"], {"f_plus": [1.0]}, {"f_plus": 0.99})
    # The condensed values do not depend on the 3D grid.
    assert "Grid spacing" not in text
    assert "Bragg-Slater" in text
    assert "# Integral f_plus: 0.990000" in text


def test_numerical_regression_full_grid():
    """Pinned full-3D-grid extrema and Becke-quadrature integrals/condensed indices."""
    w_h2o = read_wfn(os.path.join(FOLDER, "h2o_631gd.wfn"))
    wp = _clone_with_occ(w_h2o, w_h2o.occupations.copy())
    wp.occupations[3] += 1.0
    wm = _clone_with_occ(w_h2o, w_h2o.occupations.copy())
    wm.occupations[4] -= 1.0
    fg = compute_grid(w_h2o, wp, wm, spacing=0.45, margin=1.5)
    assert fg.shape == (8, 15, 11)
    assert fg.integrals["f_plus"] == pytest.approx(0.99999940, rel=1e-5)
    assert fg.integrals["f_minus"] == pytest.approx(1.00000002, rel=1e-5)
    assert fg.integrals["f_zero"] == pytest.approx(0.99999971, rel=1e-5)
    assert fg.integrals["dual"] == pytest.approx(-6.2e-7, abs=1e-5)
    assert float(fg.fields["f_plus"].max()) == pytest.approx(0.34714130, rel=1e-6)
    assert float(fg.fields["dual"].min()) == pytest.approx(-0.26094958, rel=1e-6)
    assert np.allclose(
        fg.condensed["f_plus"], [0.81494093, 0.09252923, 0.09252923], rtol=1e-5
    )
    assert np.allclose(
        fg.condensed["f_minus"], [0.92800704, 0.03599649, 0.03599649], rtol=1e-5
    )
    assert np.allclose(
        fg.condensed["dual"], [-0.11306611, 0.05653275, 0.05653275], rtol=1e-5
    )

    w_bz = read_wfn(os.path.join(FOLDER, "benzene.wfn"))
    bp = _clone_with_occ(w_bz, w_bz.occupations.copy())
    bp.occupations[19] += 1.0
    bm = _clone_with_occ(w_bz, w_bz.occupations.copy())
    bm.occupations[20] -= 1.0
    bfg = compute_grid(w_bz, bp, bm, spacing=0.50, margin=1.5)
    assert bfg.shape == (26, 24, 7)
    assert bfg.integrals["f_plus"] == pytest.approx(1.00000266, rel=1e-5)
    assert bfg.integrals["f_minus"] == pytest.approx(0.99999653, rel=1e-5)
    assert bfg.integrals["dual"] == pytest.approx(6.14e-6, abs=2e-5)
    assert float(bfg.fields["f_plus"].max()) == pytest.approx(0.04712432, rel=1e-6)
    assert float(bfg.fields["dual"].min()) == pytest.approx(-0.02295919, rel=1e-6)


def test_core_relaxed_homonuclear_diatomic_symmetry():
    """Tight nuclear-core relaxation between N and N±1 still integrates to 1 and 50/50."""
    from fukui_analyzer.wavefunction import Wavefunction

    def _make_diatomic(alpha_core: float, valence_occ: float) -> Wavefunction:
        # Normalized s-type Gaussians centered on two off-grid symmetric Cl atoms.
        alpha_val = 0.35
        norm_core = (2.0 * alpha_core / np.pi) ** 0.75
        norm_val = (2.0 * alpha_val / np.pi) ** 0.75
        # Symmetric bonding/antibonding combinations for two distant-enough nuclei
        coords = [[0.13, -0.07, -1.88], [0.13, -0.07, 1.88]]
        # Two tight 1s cores (1 per atom) + one shared valence orbital on each atom
        # Normalize the symmetric valence MO: phi = c * (g1 + g2), S12 = exp(-0.5*a*R^2)
        r_sq = (2.0 * 1.88) ** 2
        s12 = float(np.exp(-0.5 * alpha_val * r_sq))
        c_sym = norm_val / np.sqrt(2.0 * (1.0 + s12))
        c_anti = norm_val / np.sqrt(2.0 * (1.0 - s12))
        return Wavefunction(
            symbols=["Cl", "Cl"],
            coords=coords,
            charges=[17.0, 17.0],
            centers=[0, 1, 0, 1],
            types=[1, 1, 1, 1],
            exponents=[alpha_core, alpha_core, alpha_val, alpha_val],
            coefficients=[
                [norm_core, 0.0, 0.0, 0.0],
                [0.0, norm_core, 0.0, 0.0],
                [0.0, 0.0, c_sym, c_sym],
                [0.0, 0.0, c_anti, -c_anti],
            ],
            occ=[2.0, 2.0, 2.0, valence_occ],
        )

    # Slightly different 1s core exponents (500 vs 495 vs 505) mimic real SCF core
    # relaxation, which produces huge sharp spikes at the nuclei that break Cartesian
    # Riemann sums.
    wfn_n = _make_diatomic(500.0, 1.0)
    wfn_plus = _make_diatomic(495.0, 2.0)
    wfn_minus = _make_diatomic(505.0, 0.0)

    fg = compute_grid(wfn_n, wfn_plus, wfn_minus, spacing=0.4, margin=2.0)
    assert fg.integrals["f_plus"] == pytest.approx(1.0, abs=5e-4)
    assert fg.integrals["f_minus"] == pytest.approx(1.0, abs=5e-4)
    assert fg.integrals["f_zero"] == pytest.approx(1.0, abs=5e-4)
    assert fg.integrals["dual"] == pytest.approx(0.0, abs=5e-4)
    for key in ("f_plus", "f_minus", "f_zero"):
        assert fg.condensed[key][0] == pytest.approx(0.5, abs=5e-4)
        assert fg.condensed[key][1] == pytest.approx(0.5, abs=5e-4)
        assert fg.condensed[key][0] == pytest.approx(fg.condensed[key][1], abs=1e-5)
    assert fg.condensed["dual"][0] == pytest.approx(0.0, abs=5e-4)
    assert fg.condensed["dual"][1] == pytest.approx(0.0, abs=5e-4)


def test_diffuse_anion_tail_captured_by_becke_quadrature():
    """A diffuse anion orbital extending beyond the 3D box still integrates to 1.0."""
    from fukui_analyzer.wavefunction import Wavefunction

    alpha_tight = 1.2
    alpha_diffuse = 0.025  # radial extent ~10+ bohr, truncated by margin=2.0
    n_tight = (2.0 * alpha_tight / np.pi) ** 0.75
    n_diff = (2.0 * alpha_diffuse / np.pi) ** 0.75

    def _make(occ_diff: float) -> Wavefunction:
        return Wavefunction(
            symbols=["C"],
            coords=[[0.0, 0.0, 0.0]],
            charges=[6.0],
            centers=[0, 0],
            types=[1, 1],
            exponents=[alpha_tight, alpha_diffuse],
            coefficients=[[n_tight, 0.0], [0.0, n_diff]],
            occ=[2.0, occ_diff],
        )

    fg = compute_grid(_make(0.0), wfn_plus=_make(1.0), spacing=0.5, margin=2.0)
    # Cartesian box loses >50% of the diffuse anion, but Becke quadrature recovers 1.0.
    assert fg.metadata["cartesian_integrals"]["f_plus"] < 0.6
    assert fg.integrals["f_plus"] == pytest.approx(1.0, abs=1e-4)
    assert fg.condensed["f_plus"][0] == pytest.approx(1.0, abs=1e-4)


def test_ghost_atom_excluded_from_becke_weights_and_condensed():
    """Ghost atoms (Bq / charge <= 0) get 0 weight and never steal density."""
    coords_real = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    coords_with_bq = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.75, 0.2, 0.0]])
    rng = np.random.default_rng(7)
    pts = rng.uniform(-3.0, 3.0, size=(200, 3))

    w_real = becke_weights(pts, coords_real, ["O", "H"])
    w_bq_sym = becke_weights(pts, coords_with_bq, ["O", "H", "Bq"])
    w_bq_chg = becke_weights(
        pts, coords_with_bq, ["O", "H", "Dummy"], charges=np.array([8.0, 1.0, 0.0])
    )
    for w_bq in (w_bq_sym, w_bq_chg):
        assert np.all(w_bq[:, 2] == 0.0)
        assert np.allclose(w_bq[:, :2], w_real, atol=1e-14)
        assert np.allclose(w_bq.sum(axis=1), 1.0, atol=1e-12)

    # Full compute_grid with a ghost atom placed beside H2O must leave real
    # atoms' condensed Fukui unchanged and give the ghost atom 0.0.
    wfn_n, wfn_plus, wfn_minus = _synthetic_h2o_triplet()
    fg_ref = compute_grid(wfn_n, wfn_plus, wfn_minus, spacing=0.5, margin=2.0)

    def _add_ghost(wfn):
        g = copy.deepcopy(wfn)
        g.symbols = [*g.symbols, "Bq"]
        g.coords = np.vstack([g.coords, [[0.5, 0.5, 0.0]]])
        g.charges = np.append(g.charges, 0.0)
        return g

    fg_bq = compute_grid(
        _add_ghost(wfn_n),
        _add_ghost(wfn_plus),
        _add_ghost(wfn_minus),
        spacing=0.5,
        margin=2.0,
    )
    for key in ("f_plus", "f_minus", "f_zero", "dual"):
        assert fg_bq.condensed[key][3] == 0.0
        assert np.allclose(fg_bq.condensed[key][:3], fg_ref.condensed[key], atol=1e-12)
        assert fg_bq.integrals[key] == pytest.approx(fg_ref.integrals[key], abs=1e-12)


def test_write_cube_negative_three_digit_exponent_tokens(tmp_path):
    """Values like -9.01918E-115 and -1.00000E-120 never glue onto adjacent tokens."""
    from fukui_analyzer.fukui import FukuiGrid

    vals = np.array(
        [
            [
                [
                    -1.0e-120,
                    -9.01918e-115,
                    -1.23456e-100,
                    2.5e-105,
                    -3.45678e-200,
                    -1.0e-120,
                ]
            ]
        ]
    )
    grid = FukuiGrid(
        symbols=["H"],
        coords=np.array([[0.0, 0.0, 0.0]]),
        origin=np.array([0.0, 0.0, 0.0]),
        spacing=np.array([0.5, 0.5, 0.5]),
        shape=vals.shape,
        fields={"f_plus": vals},
        integrals={"f_plus": 0.0},
        condensed={"f_plus": np.array([0.0])},
        electrons_n=1.0,
    )
    cube_path = tmp_path / "tiny_neg.cube"
    write_cube(cube_path, None, grid, "f_plus")
    data_line = cube_path.read_text(encoding="utf-8").splitlines()[-1]
    tokens = data_line.split()
    assert len(tokens) == 6
    parsed = np.array([float(t) for t in tokens], dtype=float)
    assert np.allclose(parsed, vals.ravel(), rtol=1e-5, atol=0.0)


def test_bragg_slater_radii_cover_all_elements_and_f_block_condensation():
    """All Z=1..118 elements have Bragg-Slater radii and match Slater (1964) f-block partitioning."""
    from fukui_analyzer.fukui import (
        _BRAGG_SLATER_ANGSTROM,
        _integrate_becke_condensed,
    )
    from fukui_analyzer.wavefunction import _ELEMENTS, Wavefunction

    for sym in _ELEMENTS[1:]:
        assert sym in _BRAGG_SLATER_ANGSTROM, f"Missing Bragg-Slater radius for {sym}"
        assert _BRAGG_SLATER_ANGSTROM[sym] > 0.0

    # Key Slater (1964) J. Chem. Phys. 41, 3199 values
    assert _BRAGG_SLATER_ANGSTROM["Ce"] == 1.85
    assert _BRAGG_SLATER_ANGSTROM["Eu"] == 1.85
    assert _BRAGG_SLATER_ANGSTROM["Gd"] == 1.80
    assert _BRAGG_SLATER_ANGSTROM["Lu"] == 1.75
    assert _BRAGG_SLATER_ANGSTROM["Po"] == 1.90
    assert _BRAGG_SLATER_ANGSTROM["Ra"] == 2.15
    assert _BRAGG_SLATER_ANGSTROM["Ac"] == 1.95
    assert _BRAGG_SLATER_ANGSTROM["Th"] == 1.80
    assert _BRAGG_SLATER_ANGSTROM["U"] == 1.75

    # Verify condensed f+ on shared symmetric s-bonding MO matches Slater (1964) radii
    cases = [
        ("U", "Cl", 4.7, 92.0, 17.0, 0.5508),
        ("U", "O", 3.3, 92.0, 8.0, 0.6572),
        ("Gd", "O", 4.3, 64.0, 8.0, 0.6063),
        ("Eu", "N", 4.5, 63.0, 7.0, 0.5967),
    ]
    alpha = 0.25
    norm = (2.0 * alpha / np.pi) ** 0.75
    for m_sym, l_sym, r_bohr, z_m, z_l, expected_metal_fp in cases:
        s12 = float(np.exp(-0.5 * alpha * r_bohr**2))
        c_sym = norm / np.sqrt(2.0 * (1.0 + s12))
        coords = [[0.0, 0.0, 0.0], [r_bohr, 0.0, 0.0]]
        w_n = Wavefunction(
            symbols=[m_sym, l_sym],
            coords=coords,
            charges=[z_m, z_l],
            centers=[0, 1],
            types=[1, 1],
            exponents=[alpha, alpha],
            coefficients=[[c_sym, c_sym]],
            occ=[1.0],
        )
        w_p = Wavefunction(
            symbols=[m_sym, l_sym],
            coords=coords,
            charges=[z_m, z_l],
            centers=[0, 1],
            types=[1, 1],
            exponents=[alpha, alpha],
            coefficients=[[c_sym, c_sym]],
            occ=[2.0],
        )
        cond, ints = _integrate_becke_condensed(w_n, w_p, None, max_workers=1)
        assert ints["f_plus"] == pytest.approx(1.0, abs=1e-4)
        assert cond["f_plus"][0] == pytest.approx(expected_metal_fp, abs=1e-3)


def test_becke_active_atoms_with_ghost_symbols_preserved():
    """Active atoms (charge > 0) with symbols in _GHOST_SYMBOLS keep valid Becke weights."""
    from fukui_analyzer.fukui import _integrate_becke_condensed
    from fukui_analyzer.wavefunction import Wavefunction

    pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    coords = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]])

    w_ox = becke_weights(
        pts, coords, ["O", "X", "Bq"], charges=np.array([8.0, 1.0, 0.0])
    )
    assert np.allclose(w_ox[:, 2], 0.0)
    assert w_ox[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert w_ox[1, 1] == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(w_ox.sum(axis=1), 1.0, atol=1e-12)

    w_xgh = becke_weights(
        pts, coords, ["X", "Gh", "Bq"], charges=np.array([1.0, 1.0, 0.0])
    )
    assert np.allclose(w_xgh[:, 2], 0.0)
    assert w_xgh[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert w_xgh[1, 1] == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(w_xgh.sum(axis=1), 1.0, atol=1e-12)

    # Single active atom with symbol "X" (CHARGE = 1.0) or "" (CHARGE = 1.5)
    alpha = 0.5
    norm = (2.0 * alpha / np.pi) ** 0.75
    for sym, chg in (("X", 1.0), ("", 1.5)):
        w_n = Wavefunction(
            symbols=[sym],
            coords=[[0.0, 0.0, 0.0]],
            charges=[chg],
            centers=[0],
            types=[1],
            exponents=[alpha],
            coefficients=[[norm]],
            occ=[0.0],
        )
        w_p = copy.deepcopy(w_n)
        w_p.occupations = np.array([1.0])
        cond, ints = _integrate_becke_condensed(w_n, w_p, None, max_workers=1)
        assert ints["f_plus"] == pytest.approx(1.0, abs=1e-4)
        assert cond["f_plus"][0] == pytest.approx(1.0, abs=1e-4)

    # Two atoms ["O", "X"] with orbital centered tightly on X (charge = 1.0)
    alpha_tight = 2.0
    norm_tight = (2.0 * alpha_tight / np.pi) ** 0.75
    w2_n = Wavefunction(
        symbols=["O", "X"],
        coords=[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        charges=[8.0, 1.0],
        centers=[1],
        types=[1],
        exponents=[alpha_tight],
        coefficients=[[norm_tight]],
        occ=[0.0],
    )
    w2_p = copy.deepcopy(w2_n)
    w2_p.occupations = np.array([1.0])
    cond2, ints2 = _integrate_becke_condensed(w2_n, w2_p, None, max_workers=1)
    assert ints2["f_plus"] == pytest.approx(1.0, abs=1e-4)
    assert cond2["f_plus"][1] > 0.99
    assert cond2["f_plus"][0] < 0.01


def test_write_cube_element_labeled_ghost_atom_vs_ecp(tmp_path):
    """BSSE ghost atoms (charge <= 0) write Z=0; ECP atoms (charge > 0) keep true Z."""
    from fukui_analyzer.fukui import FukuiGrid
    from fukui_analyzer.wavefunction import Wavefunction

    wfn = Wavefunction(
        symbols=["O", "C", "I"],
        coords=[[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
        charges=[8.0, 0.0, 7.0],  # C is BSSE ghost (0.0); I is ECP (7.0)
        centers=[0],
        types=[1],
        exponents=[1.0],
        coefficients=[[1.0]],
        occ=[2.0],
    )
    vals = np.zeros((2, 2, 2), dtype=float)
    grid = FukuiGrid(
        symbols=list(wfn.symbols),
        coords=wfn.coords.copy(),
        origin=np.array([0.0, 0.0, 0.0]),
        spacing=np.array([0.5, 0.5, 0.5]),
        shape=vals.shape,
        fields={"f_plus": vals},
        integrals={"f_plus": 0.0},
        condensed={"f_plus": np.zeros(3)},
        electrons_n=2.0,
    )
    cube_path = tmp_path / "bsse_ecp.cube"
    write_cube(cube_path, wfn, grid, "f_plus")
    atom_lines = cube_path.read_text(encoding="utf-8").splitlines()[6:9]
    parsed = [(int(ln.split()[0]), float(ln.split()[1])) for ln in atom_lines]
    assert parsed == [(8, 8.0), (0, 0.0), (53, 7.0)]


def test_small_negative_natural_occupations_are_accepted():
    """Gaussian 16 MP2(Full)/6-311++G(d,p) relaxed density of water."""
    wfn_n = read_wfn(os.path.join(FOLDER, "h2o_mp2.wfn"))
    occupations = wfn_n.occupations.copy()
    assert occupations.min() == pytest.approx(-0.0004511)
    wfn_plus, wfn_minus = copy.deepcopy(wfn_n), copy.deepcopy(wfn_n)
    homo = int(np.flatnonzero(occupations > 1.0)[-1])
    wfn_plus.occupations[homo + 1] += 1.0
    wfn_minus.occupations[homo] -= 1.0
    validate_wavefunctions(wfn_n, wfn_plus, wfn_minus)
    grid = compute_grid(wfn_n, wfn_plus, wfn_minus, spacing=0.8, margin=2.0)
    assert grid.electrons_n == pytest.approx(10.0, abs=1e-5)
    assert grid.integrals["f_plus"] == pytest.approx(1.0, abs=1e-3)
    assert grid.integrals["f_minus"] == pytest.approx(1.0, abs=1e-3)
    assert np.array_equal(wfn_n.occupations, occupations)  # nothing is clipped

    with pytest.raises(ValueError, match=r"expected \+1"):
        validate_wavefunctions(wfn_n, wfn_plus=wfn_minus)
    assert consistency_warnings(wfn_n, wfn_plus, wfn_minus) == []

    # UMP2 of the pyridine cation reaches -0.25 with a whole number of electrons.
    wfn_minus.occupations[[0, -1]] += (0.25, -0.25)
    validate_wavefunctions(wfn_n, wfn_plus, wfn_minus)
    (note,) = consistency_warnings(wfn_n, wfn_plus, wfn_minus)
    assert "N\N{MINUS SIGN}1 file has a natural occupation of -0.25" in note

    wfn_n.occupations[-1] = -0.51
    with pytest.raises(ValueError, match="negative orbital occupation"):
        validate_wavefunctions(wfn_n, wfn_plus)


def _formaldehyde():
    """Formaldehyde, B3LYP/6-31+G(d) from PySCF: neutral, anion and cation."""
    return [
        read_wfn(os.path.join(FOLDER, f"h2co_{state}.wfn"))
        for state in ("n", "plus", "minus")
    ]


def test_formaldehyde_agrees_with_multiwfn():
    """Numbers from Multiwfn 3.8(dev), 8 December 2024.

    Its Becke integration ran with the radii of this plugin and without a radial
    cut-off (radcut = 0); the density differences come from its conceptual DFT module.
    """
    grid = compute_grid(*_formaldehyde(), spacing=0.4, margin=4.0)
    reference = {
        "f_plus": [0.41406, 0.27524, 0.15535, 0.15535],
        "f_minus": [0.17883, 0.4675, 0.17683, 0.17683],
    }
    for key, values in reference.items():
        assert grid.condensed[key] == pytest.approx(values, abs=2e-5)
    points = {
        (10, 15, 15): (-0.00539204, -0.000918081),
        (12, 15, 9): (0.00304563, 0.00173285),
        (8, 12, 20): (0.00530419, 0.017528),
        (10, 18, 24): (0.00107612, 0.00205803),
    }
    for index, (plus, minus) in points.items():
        assert grid.fields["f_plus"][index] == pytest.approx(plus, abs=1e-7)
        assert grid.fields["f_minus"][index] == pytest.approx(minus, abs=1e-7)


def test_mp2_densities_agree_with_multiwfn():
    """Formaldehyde, relaxed MP2/6-31+G(d) densities from Gaussian; Multiwfn as above."""
    wfns = []
    for state in ("n", "plus", "minus"):
        path = os.path.join(FOLDER, f"h2co_mp2_{state}.wfn.gz")
        with gzip.open(path, "rt") as handle:
            wfns.append(parse_wfn(handle.read()))
    assert min(wfn.occupations.min() for wfn in wfns) < 0  # natural orbitals
    grid = compute_grid(*wfns, spacing=0.4, margin=4.0)
    reference = {
        "f_plus": [0.39320, 0.30974, 0.14853, 0.14853],
        "f_minus": [0.17347, 0.48236, 0.17208, 0.17208],
    }
    for key, values in reference.items():
        assert grid.condensed[key] == pytest.approx(values, abs=2e-5)
    points = {
        (10, 15, 15): (-0.00455019, -0.00151711),
        (12, 15, 9): (0.00319093, 0.00159046),
        (8, 12, 20): (0.00597239, 0.0182624),
        (10, 18, 24): (0.00119218, 0.00222876),
    }
    for index, (plus, minus) in points.items():
        assert grid.fields["f_plus"][index] == pytest.approx(plus, abs=1e-7)
        assert grid.fields["f_minus"][index] == pytest.approx(minus, abs=1e-7)


def test_part_outside_the_grid_and_open_isosurfaces():
    """The diffuse anion of formaldehyde reaches beyond the default margin."""
    grid = compute_grid(*_formaldehyde(), spacing=0.4, margin=4.0)
    assert grid.integrals["f_plus"] == pytest.approx(1.0, abs=1e-4)
    outside = grid.metadata["outside"]
    assert outside["f_plus"] == pytest.approx(0.23, abs=0.02)
    assert outside["f_minus"] < 0.01
    assert not reaches_grid_edge(grid, "f_plus", 0.005)
    assert reaches_grid_edge(grid, "f_plus", 0.001)


def test_finer_angular_grid_where_the_sum_is_off():
    wfns = _formaldehyde()
    _, coarse = fukui._integrate_becke_condensed(*wfns, polar=6, azimuthal=12)
    assert abs(coarse["f_plus"] - 1) > 4e-4
    condensed, sums, _ = fukui._integrate_to_sum_rule(*wfns, first=(6, 12))
    assert sums["f_plus"] == pytest.approx(1.0, abs=2e-5)
    assert condensed["f_plus"] == pytest.approx(
        [0.41407, 0.27524, 0.15534, 0.15534], abs=2e-5
    )


def test_sum_rule_warnings():
    assert sum_rule_warnings({"f_plus": 0.9999, "f_minus": 1.0, "dual": -1e-4}) == []
    (message,) = sum_rule_warnings({"f_plus": 0.99, "f_minus": 1.0})
    assert "f⁺" in message and "0.9900" in message
    assert f"# Warning: {message}" in format_condensed_csv(
        ["H"], {"f_plus": [0.99]}, warnings=[message]
    )


def test_consistent_files_give_no_warning():
    wfn_n, wfn_plus, wfn_minus = _formaldehyde()
    assert consistency_warnings(wfn_n, wfn_plus, wfn_minus) == []
    # Print precision and the order of the primitives do not matter.
    rng = np.random.default_rng(0)
    order = rng.permutation(len(wfn_plus.exponents))
    for name in ("exponents", "centers", "powers"):
        setattr(wfn_plus, name, getattr(wfn_plus, name)[order])
    wfn_plus.coefficients = wfn_plus.coefficients[:, order]
    wfn_plus.exponents = wfn_plus.exponents * (1 + 1e-7)
    assert consistency_warnings(wfn_n, wfn_plus, wfn_minus) == []


def test_other_basis_set_is_reported():
    wfn_n, wfn_plus, wfn_minus = _formaldehyde()
    diffuse = wfn_minus.exponents > 0.1
    for name in ("exponents", "centers", "powers"):
        setattr(wfn_minus, name, getattr(wfn_minus, name)[diffuse])
    wfn_minus.coefficients = wfn_minus.coefficients[:, diffuse]
    (message,) = consistency_warnings(wfn_n, wfn_plus, wfn_minus)
    assert "N\N{MINUS SIGN}1" in message and "basis set" in message


def test_other_orca_method_is_reported():
    wfn_n, wfn_plus, _ = _formaldehyde()
    title = "Name  x    Run Type  SinglePoint    Method  {}    Basis Set  Gauss"
    wfn_n.title, wfn_plus.title = title.format("DFGTO"), title.format("HFGTO")
    (message,) = consistency_warnings(wfn_n, wfn_plus)
    assert "HFGTO" in message and "DFGTO" in message
    wfn_plus.title = title.format("DFGTO")
    assert consistency_warnings(wfn_n, wfn_plus) == []


def test_impossible_spin_change_is_reported():
    """A quartet cation of a singlet molecule: two beta electrons fewer, one alpha more."""
    wfn_n, wfn_plus, _ = _formaldehyde()
    quartet = _clone_with_occ(wfn_plus, wfn_plus.occupations)
    quartet.occupations[-2:] = 0.0
    validate_wavefunctions(wfn_n, wfn_minus=quartet)
    (message,) = consistency_warnings(wfn_n, None, quartet)
    assert "multiplicity 1 for N but 4" in message


def test_missing_orbitals_are_reported():
    """Occupations as in a file without the weakly occupied natural orbitals."""
    wfn_n, wfn_plus, wfn_minus = _formaldehyde()
    assert missing_electrons_note(wfn_n, "N") == ""
    for wfn in (wfn_n, wfn_plus, wfn_minus):
        wfn.occupations = wfn.occupations.copy()
        wfn.occupations[7] -= 0.37
    messages = consistency_warnings(wfn_n, wfn_plus, wfn_minus)
    assert len(messages) == 3
    assert "15.63 electrons, not a whole number" in messages[0]

    # Only one incomplete file: the count is refused, and the reason is given.
    with pytest.raises(ValueError, match=r"\+0\.63 electrons.*orbitals may be missing"):
        validate_wavefunctions(_formaldehyde()[0], wfn_plus)

    # A .wfx file states the number of electrons, so a whole orbital is noticed too.
    wfn_n.occupations[7] = 0.0
    wfn_n.alpha_electrons = wfn_n.beta_electrons = 8
    note = missing_electrons_note(wfn_n, "N")
    assert "15.00 electrons" in note and "states 16" in note


def _formaldehyde():
    return [
        read_wfn(os.path.join(FOLDER, f"h2co_{state}.wfn"))
        for state in ("n", "plus", "minus")
    ]


def test_cube_comment_gives_both_integrals(tmp_path):
    wfns = _formaldehyde()
    grid = compute_grid(*wfns, spacing=0.6, margin=4.0)
    write_cube(tmp_path / "f.cube", wfns[0], grid, "f_plus")
    comment = (tmp_path / "f.cube").read_text("utf-8").splitlines()[1]
    on_grid, everywhere = re.search(
        r"on this grid (\S+), over all space (\S+)$", comment
    ).groups()
    assert float(on_grid) == pytest.approx(0.83, abs=0.02)
    assert float(everywhere) == pytest.approx(1.0, abs=2e-3)


def test_core_density_in_only_one_file_is_explained():
    """HI with LANL2DZ: the .wfx file may hold the 46 core electrons, .wfn does not."""

    def hydrogen_iodide(iodine_core, occupations):
        wfn = Wavefunction(
            symbols=["I", "H"],
            coords=[[0.0, 0.0, 0.0], [0.0, 0.0, 3.04]],
            charges=[7.0, 1.0],
            centers=[0, 0, 0, 0, 1],
            types=[1, 2, 3, 4, 1],
            exponents=[0.3, 0.2, 0.2, 0.2, 0.4],
            coefficients=np.eye(5),
            occ=occupations,
        )
        if iodine_core:
            wfn.core_centers = np.array([0])
            wfn.core_exponents = np.array([5.0])
            wfn.core_coefficients = np.array([46.0 * (5.0 / np.pi) ** 1.5])
        return wfn

    neutral = [2.0, 2.0, 2.0, 2.0, 0.0]
    anion = [2.0, 2.0, 2.0, 2.0, 1.0]
    validate_wavefunctions(
        hydrogen_iodide(True, neutral), hydrogen_iodide(True, anion), None
    )
    for core in (True, False):
        with pytest.raises(ValueError, match="core electrons") as error:
            validate_wavefunctions(
                hydrogen_iodide(core, neutral), hydrogen_iodide(not core, anion), None
            )
        assert f"Only the {'N' if core else 'N+1'} file" in str(error.value)


def test_atom_pairs_can_be_cancelled():
    """The loop over the pairs of a large molecule must notice Cancel."""

    class Cancelled(Exception):
        pass

    def cancel():
        raise Cancelled

    wfn = read_wfn(os.path.join(FOLDER, "benzene.wfn"))
    with pytest.raises(Cancelled):
        becke_weights(np.zeros((5, 3)), wfn.coords, wfn.symbols, check_cancel=cancel)
