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
    compute_grid,
    format_condensed_csv,
    isosurface_meshes,
    validate_wavefunctions,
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
