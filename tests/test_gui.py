"""GUI, 3D overlay, host-redraw tracking, and project roundtrip tests."""

from __future__ import annotations

import json
import os
import re
from unittest.mock import MagicMock

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("rdkit")
pv = pytest.importorskip("pyvista")

import fukui_analyzer as plugin
from fukui_analyzer import gui, settings

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


class FakePlotter:
    def __init__(self):
        self.actors = {}
        self.render_calls = 0

    def add_mesh(self, mesh, name, **_kwargs):
        assert mesh.n_points > 0
        self.actors[name] = mesh
        return MagicMock()

    def remove_actor(self, name, render=True):
        self.actors.pop(name, None)

    def render(self):
        self.render_calls += 1


class FakeContext:
    def __init__(self):
        self.plotter = FakePlotter()
        self._current_molecule = None
        self.draw_calls = 0
        self.windows, self.menus, self.resets = {}, {}, []
        self.project, self.messages, self.modified = None, [], 0
        self.save = None
        self.load = None

    @property
    def current_molecule(self):
        return self._current_molecule

    @current_molecule.setter
    def current_molecule(self, mol):
        self._current_molecule = mol
        if mol is not None:
            self.draw_molecule_3d(mol)

    def register_document_reset_handler(self, callback):
        self.resets.append(callback)

    def register_save_handler(self, callback):
        self.save = callback

    def register_load_handler(self, callback):
        self.load = callback

    def get_current_file(self):
        return self.project

    def show_status_message(self, message, timeout=3000):
        self.messages.append(message)

    def mark_project_modified(self):
        self.modified += 1

    def add_menu_action(self, path, callback):
        self.menus[path] = callback

    def get_window(self, key):
        return self.windows.get(key)

    def register_window(self, key, window):
        self.windows[key] = window

    def get_main_window(self):
        return None

    def draw_molecule_3d(self, mol):
        self.draw_calls += 1
        self.plotter.actors.clear()
        self.plotter.actors["atoms"] = pv.Actor()

    def enter_3d_viewer_mode(self):
        pass

    def reset_3d_camera(self):
        pass


def _write_modified_occ_wfn(src_path, dst_path, occ_replacements):
    """Copy a .wfn file replacing OCC NO values for testing N/N+1/N-1."""
    with open(src_path, encoding="utf-8") as handle:
        lines = handle.readlines()
    mo_idx = 0
    out = []
    for line in lines:
        if line.lstrip().startswith("MO "):
            if mo_idx in occ_replacements:
                new_occ = f"{occ_replacements[mo_idx]:12.7f}"
                line = re.sub(
                    r"(OCC\s+NO\s*=\s*)(\S+)",
                    rf"\g<1>{new_occ}",
                    line,
                )
            mo_idx += 1
        out.append(line)
    with open(dst_path, "w", encoding="utf-8") as handle:
        handle.writelines(out)
    return str(dst_path)


@pytest.fixture
def context(qapp):
    ctx = FakeContext()
    plugin.initialize(ctx)
    yield ctx
    for reset in ctx.resets:
        reset()


@pytest.fixture
def h2o_triplet_files(tmp_path):
    src = os.path.join(FOLDER, "h2o_631gd.wfn")
    p_plus = _write_modified_occ_wfn(src, tmp_path / "h2o_plus.wfn", {})
    p_n = _write_modified_occ_wfn(src, tmp_path / "h2o_n.wfn", {4: 1.0})
    p_minus = _write_modified_occ_wfn(src, tmp_path / "h2o_minus.wfn", {3: 1.0, 4: 1.0})
    return p_n, p_plus, p_minus


def test_metadata_and_registration(context):
    assert re.fullmatch(r"\d+\.\d+\.\d+", plugin.PLUGIN_VERSION)
    assert plugin.PLUGIN_NAME == "Fukui Function Analyzer"
    assert plugin.PLUGIN_LICENSE == "LGPL-3.0-or-later"
    assert not hasattr(plugin, "run")
    assert list(context.menus) == ["Analysis/Wavefunction/Fukui Function Analyzer..."]
    assert len(context.resets) == 1


def test_full_gui_workflow_and_host_redraw(context, qapp, h2o_triplet_files):
    p_n, p_plus, p_minus = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.windowTitle() == f"Fukui Function Analyzer (v{plugin.PLUGIN_VERSION})"
    assert not window.calculate_button.isEnabled()

    assert window.load_file("wfn_n", p_n)
    assert context.current_molecule.GetNumAtoms() == 3
    assert not window.calculate_button.isEnabled()

    assert window.load_file("wfn_plus", p_plus)
    assert window.calculate_button.isEnabled()
    assert window.load_file("wfn_minus", p_minus)

    # Use coarse spacing for fast GUI test
    window.spacing_spin.setValue(0.35)
    window.margin_spin.setValue(3.5)
    window.calculate_button.click()
    assert window._worker is not None
    assert window._worker.wait(60000)
    qapp.processEvents()

    assert window.grid is not None
    assert window.table.rowCount() == 4  # O, H, H + Sum row
    assert window.table.item(3, 0).text() == "Sum"
    assert "fukui_pos" in context.plotter.actors
    assert "fukui_neg" in context.plotter.actors

    # Switch quantity to f+ (positive only for this synthetic triplet)
    idx_fp = window.quantity_combo.findData("f_plus")
    window.quantity_combo.setCurrentIndex(idx_fp)
    assert "fukui_pos" in context.plotter.actors
    assert "fukui_neg" not in context.plotter.actors

    # Switch back to dual descriptor
    idx_dual = window.quantity_combo.findData("dual")
    window.quantity_combo.setCurrentIndex(idx_dual)
    assert "fukui_pos" in context.plotter.actors
    assert "fukui_neg" in context.plotter.actors

    # Host redraws molecule (clears all plugin actors); follow_host restores overlay
    context.draw_molecule_3d(context.current_molecule)
    assert "fukui_pos" not in context.plotter.actors
    window.follow_host()
    assert "fukui_pos" in context.plotter.actors
    assert "fukui_neg" in context.plotter.actors

    # Project save & restore roundtrip
    saved = context.save()
    assert saved["wfn_n"] == p_n
    assert saved["wfn_plus"] == p_plus
    assert saved["wfn_minus"] == p_minus
    assert "condensed" in saved and "dual" in saved["condensed"]

    window.close()
    assert "fukui_pos" not in context.plotter.actors
    assert "fukui_neg" not in context.plotter.actors

    # Reopen via load handler
    context.load(saved)
    qapp.processEvents()
    reopened = context.windows[plugin.WINDOW_ID]
    assert reopened.table.rowCount() == 4
    assert reopened.paths["wfn_n"] == p_n
    assert reopened.export_button.isEnabled()
    reopened.close()


def test_geometry_mismatch_reported_in_gui(context, qapp, monkeypatch):
    shown = []
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: shown.append(a[-1]))
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    assert window.load_file("wfn_n", os.path.join(FOLDER, "h2o_631gd.wfn"))
    assert not window.load_file("wfn_plus", os.path.join(FOLDER, "benzene.wfn"))
    assert shown and "atoms" in shown[0]
    window.close()


def test_settings_roundtrip():
    clean = settings.sanitize(
        {
            "spacing": 0.001,  # clamped to 0.05
            "margin": 99.0,  # clamped to 12.0
            "quantity": "f_minus",
            "color_positive": "#ABCDEF",
            "color_negative": "not-a-color",
            "opacity": 0.5,
            "smooth": False,
        }
    )
    assert clean["spacing"] == 0.05
    assert clean["margin"] == 12.0
    assert clean["quantity"] == "f_minus"
    assert clean["color_positive"] == "#abcdef"
    assert clean["color_negative"] == settings.DEFAULTS["color_negative"]
    assert clean["opacity"] == 0.5
    assert clean["smooth"] is False

    # Stored values match spin-box display precision.
    precise = settings.sanitize({"spacing": 0.051, "margin": 4.04})
    assert precise["spacing"] == 0.05
    assert precise["margin"] == 4.0

    # The isovalue lower limit is finer than the spin-box decimals;
    # rounding must not turn it into 0.0.
    assert settings.sanitize({"isovalue": 1e-5})["isovalue"] == 1e-5
    assert settings.sanitize({"isovalue": 0.0})["isovalue"] == 1e-5

    assert settings.save_settings(clean)
    assert settings.load_settings() == clean

    # Non-finite values fall back to defaults
    nonfinite = settings.sanitize(
        {
            "spacing": float("nan"),
            "margin": float("inf"),
            "isovalue": float("-inf"),
            "opacity": float("nan"),
        }
    )
    assert nonfinite == settings.DEFAULTS


def test_clear_and_reload_invalidate_stale_results(context, qapp, h2o_triplet_files):
    p_n, p_plus, p_minus = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    assert window.load_file("wfn_minus", p_minus)
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(2.5)
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()
    assert window.grid is not None
    assert window.export_cube_button.isEnabled()

    # Clearing wfn_plus must invalidate stale grid, table, and 3D overlay
    window.clear_file("wfn_plus")
    assert window.grid is None
    assert window.table.rowCount() == 0
    assert not window.redraw_button.isEnabled()
    assert not window.export_button.isEnabled()
    assert not window.export_cube_button.isEnabled()
    assert "fukui_pos" not in context.plotter.actors
    assert "fukui_neg" not in context.plotter.actors

    # Recalculating with only N and N-1 selects f_minus
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()
    assert window.grid is not None
    assert window.grid.available_quantities == ["f_minus"]
    assert window.settings["quantity"] == "f_minus"

    # Reloading wfn_plus invalidates stale single-sided grid
    assert window.load_file("wfn_plus", p_plus)
    assert window.grid is None
    assert window.table.rowCount() == 0
    window.close()


def test_zero_actor_host_redraw_restores_overlay(context, qapp, h2o_triplet_files):
    p_n, p_plus, p_minus = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    assert window.load_file("wfn_minus", p_minus)

    # Simulate a host with 0 non-overlay actors in plotter
    context.plotter.actors.clear()
    window.spacing_spin.setValue(0.45)
    window.margin_spin.setValue(3.0)
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()
    assert "fukui_pos" in context.plotter.actors

    # Host wipes plotter actors (still 0 host actors) -> must be detected & redrawn
    context.plotter.actors.clear()
    assert window.host_has_redrawn()
    window.follow_host()
    assert "fukui_pos" in context.plotter.actors
    window.close()


def test_stale_worker_signals_ignored_after_stop(
    context, qapp, h2o_triplet_files, monkeypatch
):
    shown = []
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: shown.append(a[-1]))
    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)

    stale_worker = MagicMock()
    stale_worker.isInterruptionRequested.return_value = False
    window._worker = None

    window._on_succeeded(MagicMock(), worker=stale_worker)
    window._on_failed("stale error", worker=stale_worker)
    assert window.grid is None
    assert shown == []
    window.close()


def test_restore_stops_worker_and_clears_stale_slots(context, qapp, h2o_triplet_files):
    p_n, p_plus, p_minus = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    assert window.load_file("wfn_minus", p_minus)

    # Restore a project with only N and N+1 and malformed condensed data
    window.restore(
        {"wfn_n": p_n, "wfn_plus": p_plus},
        {
            "settings": {"spacing": 0.4, "quantity": "f_plus"},
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1]},  # wrong length -> safely ignored
        },
    )
    assert window.wfns["wfn_minus"] is None
    assert window.paths["wfn_minus"] == ""
    assert window.table.rowCount() == 0
    window.close()


def test_gui_recalculate_and_cube_export(
    context, qapp, h2o_triplet_files, tmp_path, monkeypatch
):
    p_n, p_plus, p_minus = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    assert window.load_file("wfn_minus", p_minus)
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(2.5)

    # First run computes
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()
    assert window.grid is not None

    # No disk cache: a second run recomputes in a worker
    window.grid = None
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()
    assert window.grid is not None

    # Export Cube button writes valid .cube file
    cube_out = tmp_path / "exported_dual.cube"
    monkeypatch.setattr(
        gui.QFileDialog,
        "getSaveFileName",
        lambda *a, **kw: (str(cube_out), "Gaussian Cube Files (*.cube *.cub)"),
    )
    window.export_cube_button.click()
    assert cube_out.is_file()
    header = cube_out.read_text(encoding="utf-8").splitlines()[0]
    assert "dual" in header
    window.close()


def test_build_molecule_isotopes_and_ghost_atoms():
    from fukui_analyzer.wavefunction import Wavefunction

    # D2O with a ghost atom
    wfn = Wavefunction(
        symbols=["O", "D", "T", "Bq"],
        coords=[[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.5, 1.7, 0.0], [3.0, 0.0, 0.0]],
        charges=[8.0, 1.0, 1.0, 0.0],
        centers=[0],
        types=[1],
        exponents=[1.0],
        coefficients=[[1.0]],
        occ=[2.0],
    )
    mol = gui.build_molecule(wfn)
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [8, 1, 1, 0]
    assert [a.GetIsotope() for a in mol.GetAtoms()] == [0, 2, 3, 0]

    # Single-atom molecule should not fail DetermineConnectivity
    he = Wavefunction(
        symbols=["He"],
        coords=[[0.0, 0.0, 0.0]],
        charges=[2.0],
        centers=[0],
        types=[1],
        exponents=[1.0],
        coefficients=[[1.0]],
        occ=[2.0],
    )
    mol_he = gui.build_molecule(he)
    assert mol_he.GetNumAtoms() == 1


def test_restore_condensed_symbol_mismatch_not_shown(context, qapp, h2o_triplet_files):
    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    # Saved condensed table whose symbols do not match the loaded N
    # wavefunction must not be restored or exportable.
    window.restore(
        {"wfn_n": p_n, "wfn_plus": p_plus},
        {
            "symbols": ["C", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1, 0.1]},
            "integrals": {"f_plus": 1.0},
        },
    )
    assert window._restored_condensed is None
    assert window.table.rowCount() == 0
    assert not window.export_button.isEnabled()

    # Matching symbols restore as before.
    window.restore(
        {"wfn_n": p_n, "wfn_plus": p_plus},
        {
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1, 0.1]},
            "integrals": {"f_plus": 1.0},
        },
    )
    assert window._restored_condensed == {"f_plus": [0.8, 0.1, 0.1]}
    assert window.table.rowCount() == 4
    assert window.export_button.isEnabled()
    window.close()


def test_host_other_molecule_keeps_table_but_blocks_export(
    context, qapp, h2o_triplet_files
):
    from rdkit import Chem

    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    window.restore(
        {"wfn_n": p_n, "wfn_plus": p_plus},
        {
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1, 0.1]},
            "integrals": {"f_plus": 1.0},
        },
    )
    assert window.table.rowCount() == 4
    assert window.export_button.isEnabled()

    # Host loads a different molecule: the restored table may be the
    # only copy, so it is kept (and still saved to the project) but
    # export is blocked while another molecule is shown.
    context.current_molecule = Chem.MolFromSmiles("CC")
    window.follow_host()
    assert window._restored_condensed == {"f_plus": [0.8, 0.1, 0.1]}
    assert window.table.rowCount() == 4
    assert not window.export_button.isEnabled()
    assert "another molecule" in window.status.text()
    assert window.state_for_project()["condensed"] == {"f_plus": [0.8, 0.1, 0.1]}
    window.close()


def test_spacing_change_blocks_only_the_cube(context, qapp, h2o_triplet_files):
    p_n, p_plus, p_minus = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    assert window.load_file("wfn_minus", p_minus)
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(2.5)
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()
    assert window.export_button.isEnabled()
    assert window.export_cube_button.isEnabled()

    window.spacing_spin.setValue(0.25)
    assert window.export_button.isEnabled()  # the table is independent of the grid
    assert not window.export_cube_button.isEnabled()
    assert "stale" in window.status.text()
    window.export_cube()  # direct call also refused
    assert "blocked" in window.status.text()

    window.spacing_spin.setValue(0.5)
    assert window.export_cube_button.isEnabled()
    assert "stale" not in window.status.text().lower()
    window.margin_spin.setValue(3.0)
    assert not window.export_cube_button.isEnabled()
    window.close()


def test_restore_invalid_data_dropped_gracefully(
    context, qapp, h2o_triplet_files, tmp_path, monkeypatch
):
    shown = []
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: shown.append(a[-1]))
    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    # Bad integral value used to raise an uncaught ValueError.
    window.restore(
        {"wfn_n": p_n, "wfn_plus": p_plus},
        {
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1, 0.1]},
            "integrals": {"f_plus": "bad"},
        },
    )
    assert window._restored_condensed == {"f_plus": [0.8, 0.1, 0.1]}
    assert window._restored_integrals == {}
    # NaN condensed values are dropped, not displayed/exported.
    window.restore(
        {"wfn_n": p_n, "wfn_plus": p_plus},
        {
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [float("nan"), 0.1, 0.1]},
            "integrals": {"f_plus": float("inf")},
        },
    )
    assert window._restored_condensed is None
    assert window.table.rowCount() == 0
    assert not window.export_button.isEnabled()
    # Missing wavefunction files on disk still restore the saved condensed table.
    window.restore(
        {
            "wfn_n": "/nonexistent/h2o_n.wfn",
            "wfn_plus": "/nonexistent/h2o_plus.wfn",
        },
        {
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1, 0.1]},
            "integrals": {"f_plus": 1.0},
        },
    )
    assert window._restored_condensed == {"f_plus": [0.8, 0.1, 0.1]}
    assert window.table.rowCount() == 4
    assert window.export_button.isEnabled()
    assert "(not found)" in window.file_labels["wfn_n"].text()
    # An existing wavefunction file that fails to parse/validate drops the table.
    corrupt = tmp_path / "corrupt.wfn"
    corrupt.write_text("not a valid wavefunction", encoding="utf-8")
    window.restore(
        {"wfn_n": p_n, "wfn_plus": str(corrupt)},
        {
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1, 0.1]},
            "integrals": {"f_plus": 1.0},
        },
    )
    assert window._restored_condensed is None
    assert not window.export_button.isEnabled()
    assert shown
    window.close()


def test_stale_results_stay_stale_across_project_save_restore(
    context, qapp, h2o_triplet_files, tmp_path, monkeypatch
):
    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    window.restore(
        {"wfn_n": p_n, "wfn_plus": p_plus},
        {
            "settings": {"spacing": 0.5, "margin": 2.5},
            "result_params": {"spacing": 0.5, "margin": 2.5},
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1, 0.1]},
            "integrals": {"f_plus": 1.0},
        },
    )
    assert window.export_button.isEnabled()

    # Another spacing leaves the condensed table valid; the state must still carry
    # the parameters that the results were computed with, not just the settings.
    window.spacing_spin.setValue(0.25)
    assert window.export_button.isEnabled()
    window._result_digests = {"wfn_n": "0" * 64}  # the N file was rewritten
    saved = window.state_for_project()
    assert saved["settings"]["spacing"] == 0.25
    assert saved["result_params"] == {"spacing": 0.5, "margin": 2.5}

    # Restoring that state must not make the stale table fresh again.
    window.restore({"wfn_n": saved["wfn_n"], "wfn_plus": saved["wfn_plus"]}, saved)
    assert window._result_params == (0.5, 2.5)
    assert window._results_stale()
    assert not window.export_button.isEnabled()
    assert "stale" in window.status.text()
    window.export_csv()  # direct call also refused
    assert "blocked" in window.status.text()

    window._result_digests = {}
    window._update_buttons()
    assert window.export_button.isEnabled()
    csv_out = tmp_path / "fukui_condensed.csv"
    monkeypatch.setattr(
        gui.QFileDialog,
        "getSaveFileName",
        lambda *a, **kw: (str(csv_out), "CSV Files (*.csv)"),
    )
    window.export_csv()
    header = csv_out.read_text(encoding="utf-8")
    assert "Grid spacing" not in header
    assert "Bragg-Slater" in header

    # A direct export call while a calculation runs is refused too.
    csv_out.unlink()
    window._worker = MagicMock()
    window.export_csv()
    assert "calculation is running" in window.status.text()
    assert not csv_out.exists()
    window.export_cube()
    assert "calculation is running" in window.status.text()
    window._worker = None
    window.close()


def test_inplace_atom_edit_detected_and_moved_status_clears_without_grid(
    context, qapp, h2o_triplet_files
):
    from rdkit.Geometry import Point3D

    p_n, _, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file("wfn_n", p_n)
    assert window._molecule is not None
    assert context.current_molecule is not window._molecule

    # In-place conformer edit in host must NOT mutate window._molecule.
    conf = context.current_molecule.GetConformer()
    orig = conf.GetAtomPosition(0)
    conf.SetAtomPosition(0, Point3D(orig.x + 1.5, orig.y, orig.z))
    assert not gui.same_geometry(window._molecule, context.current_molecule)

    prev_status = window.status.text()
    window.follow_host()
    assert window._moved is True
    assert "atoms moved" in window.status.text()

    # Reverting atom position while self.grid is None must clear _moved and
    # restore the previous status without getting stuck.
    conf.SetAtomPosition(0, Point3D(orig.x, orig.y, orig.z))
    window.follow_host()
    assert window._moved is False
    assert window.status.text() == prev_status
    assert not window.host_has_redrawn()
    window.close()


def test_isovalue_spin_supports_1e_minus_5(context, qapp):
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.isovalue_spin.decimals() == 5
    assert window.isovalue_spin.minimum() == pytest.approx(1e-5)
    window.isovalue_spin.setValue(1e-5)
    assert window.isovalue_spin.value() == pytest.approx(1e-5)
    assert window.settings["isovalue"] == pytest.approx(1e-5)
    window.close()


def test_switching_neutral_molecule_clears_incompatible_charged_slots(
    context, qapp, h2o_triplet_files, monkeypatch
):
    shown = []
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: shown.append(a[-1]))
    p_n, p_plus, p_minus = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    assert window.load_file("wfn_minus", p_minus)

    # Loading a different molecule into Neutral (N) clears stale N+1/N-1 cleanly.
    benzene_path = os.path.join(FOLDER, "benzene.wfn")
    assert window.load_file("wfn_n", benzene_path)
    assert shown == []
    assert window.paths["wfn_n"] == benzene_path
    assert window.wfns["wfn_plus"] is None
    assert window.wfns["wfn_minus"] is None
    assert window.paths["wfn_plus"] == ""
    assert window.paths["wfn_minus"] == ""
    assert "cleared incompatible" in window.status.text().lower()
    assert context.current_molecule.GetNumAtoms() == 12
    window.close()


def test_apply_grid_keeps_host_other_when_host_shows_another_molecule(
    context, qapp, h2o_triplet_files
):
    from rdkit import Chem

    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)

    # Host switches to another molecule before results arrive.
    context.current_molecule = Chem.MolFromSmiles("CC")
    window.follow_host()
    assert window._host_other

    window.spacing_spin.setValue(0.6)
    window.margin_spin.setValue(2.0)
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()

    assert window.grid is not None
    assert window._host_other
    assert not window.export_button.isEnabled()
    assert not window.export_cube_button.isEnabled()
    assert "another molecule" in window.status.text()
    window.close()


def test_closed_dialog_does_not_save_zombie_project_state(
    context, qapp, h2o_triplet_files
):
    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    assert window.isVisible()
    assert context.save()["wfn_n"] == p_n

    window.close()
    assert not window.isVisible()
    assert window.state_for_project() == {}
    assert context.save() == {}


def test_clear_overlay_guards_torn_down_plotter(context, qapp):
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    window._overlay_actors = {"fukui_pos": object()}

    class DeadPlotter:
        def remove_actor(self, name, render=True):
            raise RuntimeError("wrapped C/C++ object has been deleted")

        def render(self):
            raise RuntimeError("wrapped C/C++ object has been deleted")

    context.plotter = DeadPlotter()
    window.clear_overlay()
    assert window._overlay_actors == {}
    window.close()


def test_host_knows_that_bond_orders_are_unknown(context, monkeypatch):
    """Bonds come from the distances: the host must not offer to optimize them."""
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    host = MagicMock(is_xyz_derived=False)
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    window.load_file("wfn_n", os.path.join(FOLDER, "benzene.wfn"))
    assert host.is_xyz_derived is True
    mol = context.current_molecule
    assert mol.GetIntProp("_xyz_skip_checks") == 1
    assert sum(atom.GetTotalNumHs() for atom in mol.GetAtoms()) == 0
    assert mol.GetRingInfo().NumRings() == 1


def test_build_molecule_element_labeled_ghost_atom_and_ecp():
    """BSSE ghost atoms (charge <= 0) become atomic number 0; ECP atoms keep element Z."""
    from fukui_analyzer.wavefunction import Wavefunction

    wfn = Wavefunction(
        symbols=["O", "C", "I"],
        coords=[[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [0.0, 3.8, 0.0]],
        charges=[8.0, 0.0, 7.0],
        centers=[0],
        types=[1],
        exponents=[1.0],
        coefficients=[[1.0]],
        occ=[2.0],
    )
    mol = gui.build_molecule(wfn)
    assert [a.GetAtomicNum() for a in mol.GetAtoms()] == [8, 0, 53]
    # Real O-I bond (3.8 bohr = 2.01 A) is preserved while ghost C (2.2 bohr) gets no bonds.
    assert mol.GetAtomWithIdx(1).GetDegree() == 0
    assert {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
    } == {(0, 2)}


def test_loading_new_neutral_clears_stale_not_found_optional_slots(
    context, qapp, h2o_triplet_files, tmp_path, monkeypatch
):
    """Loading a new neutral wfn clears stale '(not found)' N+1/N-1 paths and labels."""
    p_n, _, p_minus = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]

    window.restore(
        {
            "wfn_n": "/missing/h2o_n.wfn",
            "wfn_plus": "/missing/h2o_plus.wfn",
            "wfn_minus": "/missing/h2o_minus.wfn",
        },
        {
            "symbols": ["O", "H", "H"],
            "condensed": {"f_plus": [0.8, 0.1, 0.1]},
            "integrals": {"f_plus": 1.0},
        },
    )
    assert "(not found)" in window.file_labels["wfn_plus"].text()
    assert window.paths["wfn_plus"] == "/missing/h2o_plus.wfn"

    # Loading a new neutral wavefunction must clear stale unloaded paths/labels.
    assert window.load_file("wfn_n", p_n)
    assert window.paths["wfn_plus"] == ""
    assert window.paths["wfn_minus"] == ""
    assert window.file_labels["wfn_plus"].text() == "Not loaded (optional)"
    assert window.file_labels["wfn_minus"].text() == "Not loaded (optional)"
    assert not window.clear_buttons["wfn_plus"].isEnabled()
    assert not window.clear_buttons["wfn_minus"].isEnabled()
    assert window.state_for_project()["wfn_plus"] == ""

    # After loading a matching N-1 and calculating, CSV header must not leak h2o_plus.wfn.
    assert window.load_file("wfn_minus", p_minus)
    window.spacing_spin.setValue(0.6)
    window.margin_spin.setValue(2.0)
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()

    csv_out = tmp_path / "clean_header.csv"
    monkeypatch.setattr(
        gui.QFileDialog,
        "getSaveFileName",
        lambda *a, **kw: (str(csv_out), "CSV Files (*.csv)"),
    )
    window.export_csv()
    content = csv_out.read_text(encoding="utf-8")
    assert "h2o_plus.wfn" not in content
    window.close()


def test_follow_host_and_apply_grid_state_machine(context, qapp, h2o_triplet_files):
    """Verify _host_other/_moved transitions across 0-actor, other->moved->orig, stale, and None."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    window.spacing_spin.setValue(0.5)
    window.margin_spin.setValue(2.5)
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()
    assert window.grid is not None
    assert window.export_button.isEnabled()

    orig_mol = Chem.Mol(window._molecule)

    # 1. 0-actor plotter switching back from another molecule must clear _host_other & redraw.
    context._current_molecule = Chem.MolFromSmiles("CC")
    context.plotter.actors.clear()
    window.follow_host()
    assert window._host_other is True
    assert not window.export_button.isEnabled()

    context._current_molecule = Chem.Mol(orig_mol)
    context.plotter.actors.clear()
    window.follow_host()
    assert window._host_other is False
    assert window._moved is False
    assert window.export_button.isEnabled()
    assert "fukui_pos" in context.plotter.actors
    assert "another molecule" not in window.status.text()

    # 2. other molecule -> moved same-atoms -> original geometry must not corrupt status.
    context.current_molecule = Chem.MolFromSmiles("CC")
    window.follow_host()
    assert window._host_other is True

    moved_mol = Chem.Mol(orig_mol)
    conf = moved_mol.GetConformer()
    p0 = conf.GetAtomPosition(0)
    conf.SetAtomPosition(0, Point3D(p0.x + 1.0, p0.y, p0.z))
    context.current_molecule = moved_mol
    window.follow_host()
    assert window._host_other is False
    assert window._moved is True
    assert "atoms moved" in window.status.text()

    context.current_molecule = Chem.Mol(orig_mol)
    window.follow_host()
    assert window._host_other is False
    assert window._moved is False
    assert window.export_button.isEnabled()
    assert "another molecule" not in window.status.text()
    assert "Grid " in window.status.text()

    # 3. atoms moved -> spacing changed (stale) -> atoms moved back must keep stale warning.
    context.current_molecule = Chem.Mol(moved_mol)
    window.follow_host()
    assert window._moved is True

    window.spacing_spin.setValue(0.3)
    assert window._results_stale()
    assert not window.export_cube_button.isEnabled()
    assert "stale" in window.status.text()

    context.current_molecule = Chem.Mol(orig_mol)
    window.follow_host()
    assert window._moved is False
    assert not window.export_cube_button.isEnabled()
    assert "stale" in window.status.text()

    # Revert spacing so results are fresh again.
    window.spacing_spin.setValue(0.5)
    assert window.export_button.isEnabled()

    # 4. _apply_grid when context.current_molecule is None must keep _host_other = True.
    context.current_molecule = None
    window._apply_grid(window.grid)
    assert window._host_other is True
    assert not window.export_button.isEnabled()
    assert not window.export_cube_button.isEnabled()
    assert "another molecule" in window.status.text()
    window.close()


def test_export_cancelled_when_state_changes_during_file_dialog(
    context, qapp, h2o_triplet_files, tmp_path, monkeypatch
):
    """If host state invalidates export while QFileDialog is open, export must abort."""
    from rdkit import Chem

    p_n, p_plus, _ = h2o_triplet_files
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    assert window.load_file("wfn_n", p_n)
    assert window.load_file("wfn_plus", p_plus)
    window.spacing_spin.setValue(0.6)
    window.margin_spin.setValue(2.0)
    window.calculate_button.click()
    assert window._worker is not None and window._worker.wait(60000)
    qapp.processEvents()

    cube_out = tmp_path / "should_not_exist.cube"
    csv_out = tmp_path / "should_not_exist.csv"

    def switch_host_during_cube_dialog(*_a, **_kw):
        context.current_molecule = Chem.MolFromSmiles("CC")
        window.follow_host()
        return (str(cube_out), "Gaussian Cube Files (*.cube *.cub)")

    monkeypatch.setattr(
        gui.QFileDialog, "getSaveFileName", switch_host_during_cube_dialog
    )
    window.export_cube()
    assert not cube_out.exists()
    assert "Export cancelled" in window.status.text()

    # Restore host molecule, then invalidate grid during CSV file dialog.
    context.current_molecule = Chem.Mol(window._molecule)
    window.follow_host()
    assert window.export_button.isEnabled()

    def clear_grid_during_csv_dialog(*_a, **_kw):
        window._invalidate_results()
        return (str(csv_out), "CSV Files (*.csv)")

    monkeypatch.setattr(
        gui.QFileDialog, "getSaveFileName", clear_grid_during_csv_dialog
    )
    window.export_csv()
    assert not csv_out.exists()
    assert "Export cancelled" in window.status.text()
    window.close()


def _open_with(context, files, spacing=0.8):
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    window.spacing_spin.setValue(spacing)
    window.margin_spin.setValue(2.0)
    for slot, path in zip(("wfn_n", "wfn_plus", "wfn_minus"), files):
        assert window.load_file(slot, path)
    return window


def _calculate(window, qapp):
    """Run a calculation through the worker thread."""
    window.calculate()
    worker = window._worker
    assert worker is not None
    assert worker.wait(60000)
    for _ in range(100):
        qapp.processEvents()
        if window._worker is None:
            break
    assert window.grid is not None


def _rewrite_files(files):
    """Replace the files by those of another calculation of the same molecule."""
    src = os.path.join(FOLDER, "h2o_631gd.wfn")
    p_n, _p_plus, p_minus = files
    _write_modified_occ_wfn(src, p_n, {3: 1.0})
    _write_modified_occ_wfn(src, p_minus, {2: 1.0, 3: 1.0})


def _other_molecule():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    return mol


def test_project_open_keeps_the_molecule_of_the_project(
    context, qapp, h2o_triplet_files
):
    window = _open_with(context, h2o_triplet_files)
    _calculate(window, qapp)
    state = context.save()
    window.close()

    ethanol = _other_molecule()
    context.current_molecule = ethanol
    context.load(state)
    qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert context.current_molecule is ethanol
    # The saved results are kept, but marked as those of another molecule.
    assert window.table.rowCount() == 4
    assert "another molecule" in window.status.text()
    assert not window.export_button.isEnabled()
    assert context.save()["condensed"] == state["condensed"]

    # Moved atoms of the same molecule are not put back either.
    window.close()
    moved = gui.build_molecule(gui.read_wfn(h2o_triplet_files[0]))
    moved.GetConformer().SetAtomPosition(0, (0.0, 0.0, 1.0))
    context.current_molecule = moved
    context.load(state)
    qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert context.current_molecule is moved
    assert "moved" in window.status.text()


def test_loading_neutral_starts_a_new_host_document(
    context, qapp, h2o_triplet_files, monkeypatch
):
    host = MagicMock()
    window = _open_with(context, ())
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    ethanol = _other_molecule()
    context.current_molecule = ethanol

    host.state_manager.check_unsaved_changes.return_value = False
    assert not window.load_file("wfn_n", h2o_triplet_files[0])
    assert context.current_molecule is ethanol
    assert window.wfns["wfn_n"] is None
    host.edit_actions_manager.clear_all.assert_not_called()

    host.state_manager.check_unsaved_changes.return_value = True
    assert window.load_file("wfn_n", h2o_triplet_files[0])
    host.edit_actions_manager.clear_all.assert_called_once_with(skip_check=True)
    assert context.current_molecule.GetNumAtoms() == 3

    # The molecule is already shown: the document stays.
    assert window.load_file("wfn_n", h2o_triplet_files[0])
    host.edit_actions_manager.clear_all.assert_called_once()


def test_restored_table_of_rewritten_files_is_stale(context, qapp, h2o_triplet_files):
    window = _open_with(context, h2o_triplet_files)
    _calculate(window, qapp)
    state = context.save()
    window.close()
    context.load(state)
    qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert window.export_button.isEnabled()  # unchanged files: still current
    window.close()

    _rewrite_files(h2o_triplet_files)
    for _ in range(2):  # saving the stale table must not make it current
        context.load(state)
        qapp.processEvents()
        window = context.windows[plugin.WINDOW_ID]
        assert "files changed" in window.status.text()
        assert not window.export_button.isEnabled()
        state = context.save()
    _calculate(window, qapp)
    assert window.export_button.isEnabled()


def test_calculate_reads_rewritten_files_again(context, qapp, h2o_triplet_files):
    from fukui_analyzer.fukui import compute_grid

    window = _open_with(context, h2o_triplet_files)
    _calculate(window, qapp)
    before = window.grid.condensed["f_plus"]
    _rewrite_files(h2o_triplet_files)
    _calculate(window, qapp)
    expected = compute_grid(
        *map(gui.read_wfn, h2o_triplet_files), spacing=0.8, margin=2.0
    ).condensed["f_plus"]
    assert abs(expected - before).max() > 0.05
    assert window.grid.condensed["f_plus"] == pytest.approx(expected, abs=1e-9)

    # Only N rewritten, now with one electron less: N-1 no longer fits.
    src = os.path.join(FOLDER, "h2o_631gd.wfn")
    p_n, p_plus, _p_minus = h2o_triplet_files
    _write_modified_occ_wfn(src, p_n, {2: 1.0, 3: 1.0})
    _write_modified_occ_wfn(src, p_plus, {3: 1.0})
    window.calculate()
    assert window._worker is None
    assert "N−1" in window.status.text()


def test_unavailable_quantity_message_goes_away(context, qapp, h2o_triplet_files):
    window = _open_with(context, h2o_triplet_files[:2])
    _calculate(window, qapp)
    combo = window.quantity_combo
    combo.setCurrentIndex(combo.findData("f_minus"))
    assert "not available" in window.status.text()
    combo.setCurrentIndex(combo.findData("f_plus"))
    assert "∫f⁺" in window.status.text()


def _load_formaldehyde(context, changed=None):
    context.menus["Analysis/Wavefunction/Fukui Function Analyzer..."]()
    window = context.windows[plugin.WINDOW_ID]
    for state in ("n", "plus", "minus"):
        path = os.path.join(FOLDER, f"h2co_{state}.wfn")
        if state == changed:
            wfn = gui.read_wfn(path)
            wfn.exponents = wfn.exponents * 1.1
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(gui, "read_wfn", lambda _path, wfn=wfn: wfn)
                assert window.load_file(f"wfn_{state}", path)
        else:
            assert window.load_file(f"wfn_{state}", path)
    return window


def test_basis_set_warning_follows_the_files(context):
    window = _load_formaldehyde(context, changed="plus")
    assert "N+1 file has another basis set" in window.warning_label.text()
    assert not window.warning_label.isHidden()
    window.clear_file("wfn_plus")
    assert window.warning_label.text() == ""
    assert window.warning_label.isHidden()
    window.close()


def test_grid_cut_off_is_shown(context, tmp_path, monkeypatch):
    window = _load_formaldehyde(context)
    window._store_setting("quantity", "f_plus")
    grid = gui.compute_grid(*window.wfns.values(), spacing=0.6, margin=4.0)
    window._apply_grid(grid)
    assert re.search(r"Outside the grid: 2\d % of f⁺; enlarge", window.status.text())
    assert re.search(r"Sums over the 3D grid.*f⁺ 0\.8\d", window.status.text())
    assert "atomic grids" in window.status.text()
    assert window.warning_label.text() == ""
    window.isovalue_spin.setValue(0.001)
    assert "edge of the grid" in window.warning_label.text()
    window.isovalue_spin.setValue(0.005)
    assert window.warning_label.text() == ""

    grid.integrals["f_plus"] = 0.98
    window._update_warnings()
    assert "add up to 0.9800" in window.warning_label.text()
    out = tmp_path / "fukui.csv"
    monkeypatch.setattr(
        gui.QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(out), "")
    )
    window.export_csv()
    assert "# Warning: The condensed f⁺ values add up" in out.read_text("utf-8")
    window.close()


# -- together with the host and with other analyzers -------------------------

MENU = "Analysis/Wavefunction/Fukui Function Analyzer..."


def _host_module(name):
    """Import a module of MoleditPy from the checkout beside this repository."""
    here = os.path.dirname(os.path.dirname(__file__))
    source = os.path.join(
        os.path.dirname(here), "python_molecular_editor", "moleditpy", "src"
    )
    if not os.path.isdir(source):
        pytest.skip("MoleditPy checkout not found")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(source)
        return pytest.importorskip(name)


@pytest.fixture
def host(context, monkeypatch):
    """A host whose undo history is the one of MoleditPy."""
    logic = _host_module("moleditpy.ui.edit_actions_logic")
    host = MagicMock(is_restoring_state=False, is_xyz_derived=False)
    state = host.state_manager
    state.data.atoms, state.data.bonds, state.data.next_atom_id = {}, {}, 0
    state.has_unsaved_changes = False
    state.check_unsaved_changes.return_value = True
    state.get_current_state = lambda: {"mol": context.current_molecule}
    state.set_state_from_data = lambda data: setattr(
        context, "_current_molecule", data["mol"]
    )
    host.edit_3d_manager.constraints_3d = []
    host.compute_manager.last_successful_optimization_method = None
    type(host.view_3d_manager).current_mol = property(
        lambda _self: context.current_molecule
    )
    host.set_has_unsaved_changes = lambda value: setattr(
        state, "has_unsaved_changes", value
    )
    actions = logic.EditActionsManager(host)
    monkeypatch.setattr(actions, "update_undo_redo_actions", lambda: None)

    def clear_all(skip_check=False):
        context._current_molecule = None
        context.project = None
        for reset in context.resets:
            reset()
        actions.reset_history()
        host.set_has_unsaved_changes(False)

    monkeypatch.setattr(actions, "clear_all", clear_all)
    host.edit_actions_manager = actions
    monkeypatch.setattr(context, "get_main_window", lambda: host)
    # A MagicMock is no parent of a Qt window.
    init = gui.FukuiDialog.__init__
    monkeypatch.setattr(
        gui.FukuiDialog, "__init__", lambda self, ctx, _parent=None: init(self, ctx)
    )
    actions.reset_history()
    host.set_has_unsaved_changes(False)
    return host


def _move_an_atom(context, host):
    from rdkit import Chem

    moved = Chem.Mol(context.current_molecule)
    moved.GetConformer().SetAtomPosition(0, (0.0, 0.0, 1.0))
    context.current_molecule = moved
    host.edit_actions_manager.push_undo_state()
    return moved


@pytest.mark.parametrize("opened_by_host", [False, True])
def test_undo_returns_to_the_loaded_molecule(context, host, opened_by_host):
    path = os.path.join(FOLDER, "benzene.wfn")
    if opened_by_host:  # as the WFN/WFX Opener does
        context.current_molecule = gui.build_molecule(gui.read_wfn(path))
        context.project = path
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    if not opened_by_host:
        assert window.load_file("wfn_n", path)
    assert window.paths["wfn_n"] == path
    assert not host.state_manager.has_unsaved_changes
    loaded = context.current_molecule
    _move_an_atom(context, host)
    host.edit_actions_manager.undo()
    assert context.current_molecule is not None
    assert gui.same_geometry(context.current_molecule, loaded)


def test_undo_steps_of_the_user_are_kept(context, host):
    path = os.path.join(FOLDER, "benzene.wfn")
    original = gui.build_molecule(gui.read_wfn(path))
    context.current_molecule = original
    context.project = path
    host.edit_actions_manager.reset_history()
    _move_an_atom(context, host)
    context.current_molecule = original
    host.edit_actions_manager.push_undo_state()
    steps = len(host.edit_actions_manager.undo_stack)
    context.menus[MENU]()
    assert context.windows[plugin.WINDOW_ID].paths["wfn_n"] == path
    assert len(host.edit_actions_manager.undo_stack) == steps == 3


def test_two_analyzers_do_not_redraw_each_other(context):
    context.menus[MENU]()
    context.plotter.actors["esp_surface"] = object()
    window = _load_formaldehyde(context)
    window._apply_grid(gui.compute_grid(*window.wfns.values(), spacing=0.8, margin=3.0))
    own = dict(window._overlay_actors)
    assert own
    # Another analyzer adds its surface and replaces it, as after each redraw.
    for _ in range(3):
        context.plotter.actors["esp_surface"] = object()
        window.follow_host()
        assert all(context.plotter.actors[n] is actor for n, actor in own.items())
    # Its own surface is still restored after a redraw by the host.
    context.draw_molecule_3d(context.current_molecule)
    window.follow_host()
    assert set(own) <= set(context.plotter.actors)
    window.close()


def test_other_file_of_the_host_hides_the_result(context, monkeypatch, tmp_path):
    window = _load_formaldehyde(context)
    window._apply_grid(gui.compute_grid(*window.wfns.values(), spacing=0.8, margin=3.0))
    assert "fukui_pos" in context.plotter.actors

    # A project saved under a name is no other wavefunction file, nor is a file here.
    for path in (str(tmp_path / "h2co.pmeprj"), window.paths["wfn_plus"]):
        context.project = path
        window.follow_host()
        assert "fukui_pos" in context.plotter.actors

    # The same geometry, but another file, for example of another functional.
    other = tmp_path / "h2co_pbe.wfn"
    with open(window.paths["wfn_n"], "rb") as handle:
        other.write_bytes(handle.read())
    context.project = str(other)
    window.follow_host()
    assert "fukui_pos" not in context.plotter.actors
    assert "h2co_pbe.wfn" in window.status.text()
    assert "belong to h2co_n.wfn" in window.status.text()
    assert not window.export_button.isEnabled()
    window.isovalue_spin.setValue(0.004)
    assert "fukui_pos" not in context.plotter.actors
    assert window.grid is not None

    # The menu offers the file; it may be the anion, so it is never loaded silently.
    answers = [gui.QMessageBox.StandardButton.No, gui.QMessageBox.StandardButton.Yes]
    asked = []
    monkeypatch.setattr(
        gui.QMessageBox, "question", lambda *a: asked.append(a[2]) or answers.pop(0)
    )
    context.menus[MENU]()
    assert window.paths["wfn_n"].endswith("h2co_n.wfn")
    assert window.grid is not None
    context.menus[MENU]()
    assert window.paths["wfn_n"] == str(other)
    assert len(asked) == 2
    assert "h2co_pbe.wfn" in asked[0]
    context.menus[MENU]()  # now it is one of the files
    assert len(asked) == 2
    window.close()


def test_result_returns_with_its_file(context, tmp_path):
    window = _load_formaldehyde(context)
    context.project = window.paths["wfn_n"]
    window._apply_grid(gui.compute_grid(*window.wfns.values(), spacing=0.8, margin=3.0))
    context.project = str(tmp_path / "other.wfx")
    window.follow_host()
    assert "fukui_pos" not in context.plotter.actors
    context.project = window.paths["wfn_n"]
    window.follow_host()
    assert "fukui_pos" in context.plotter.actors
    assert window.export_button.isEnabled()
    window.close()


def test_closing_does_not_wait_for_a_busy_worker(context, qapp, monkeypatch):
    import threading
    import time

    monkeypatch.setattr(gui, "_STOP_WAIT_MS", 50, raising=False)
    started, release = threading.Event(), threading.Event()

    def busy(*_args, **_kwargs):
        started.set()
        release.wait(5)
        raise ValueError("late")

    shown = []
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: shown.append(a[-1]))
    monkeypatch.setattr(gui, "compute_grid", busy)
    window = _load_formaldehyde(context)
    window.calculate()
    worker = window._worker
    assert started.wait(10)
    begin = time.monotonic()
    window.close()
    assert time.monotonic() - begin < 2.0
    assert worker.isRunning()
    release.set()
    assert worker.wait(10000)
    for _ in range(5):
        qapp.processEvents()
    assert shown == []


def test_isovalue_above_every_value_is_explained(context):
    window = _load_formaldehyde(context)
    window._apply_grid(gui.compute_grid(*window.wfns.values(), spacing=0.8, margin=3.0))
    assert "No surface" not in window.warning_label.text()
    window.isovalue_spin.setValue(window.isovalue_spin.maximum())
    assert "No surface at ±" in window.warning_label.text()
    assert "largest value on the grid is" in window.warning_label.text()
    window.close()


def test_enter_in_a_number_field_presses_no_button(context, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    opened = []
    monkeypatch.setattr(
        gui.QFileDialog,
        "getOpenFileName",
        lambda *_a, **_k: opened.append(1) or ("", ""),
    )
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    QTest.keyClick(window.spacing_spin, Qt.Key.Key_Return)
    assert opened == []
    window.close()


def test_project_settings_do_not_become_the_defaults(context, monkeypatch):
    saved = []
    monkeypatch.setattr(
        settings, "save_settings", lambda values: saved.append(dict(values)) or True
    )
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    default = window.settings["spacing"]
    path = os.path.join(FOLDER, "h2co_n.wfn")
    project = {"settings": {**window.settings, "spacing": 0.45, "opacity": 0.35}}
    window.restore({"wfn_n": path}, project)
    window.save_settings()
    assert saved == []
    assert context.modified == 0  # opening a project does not change it

    window.isovalue_spin.setValue(0.008)
    assert context.modified == 1
    window.close()
    assert len(saved) == 1
    assert saved[0]["isovalue"] == 0.008
    assert saved[0]["spacing"] == default
    assert saved[0]["opacity"] == settings.DEFAULTS["opacity"]


def _formaldehyde_project(context):
    """Return the saved state of a calculation, with the window closed again."""
    window = _load_formaldehyde(context)
    window._apply_grid(gui.compute_grid(*window.wfns.values(), spacing=0.8, margin=3.0))
    state = context.save()
    window.close()
    return state


def test_choosing_the_missing_file_keeps_the_table(context, qapp):
    state = _formaldehyde_project(context)
    path = state["wfn_n"]
    for slot in ("wfn_n", "wfn_plus", "wfn_minus"):
        state[slot] = "D:\\gone\\" + os.path.basename(state[slot])
    context.load(state)
    qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert window.file_labels["wfn_n"].text() == "h2co_n.wfn (not found)"
    rows = window.table.rowCount()
    assert rows == 5
    assert window.load_file("wfn_n", path)
    assert window.table.rowCount() == rows
    assert window.export_button.isEnabled()
    assert window.paths["wfn_plus"] == state["wfn_plus"]
    assert window.state_for_project()["condensed"] == state["condensed"]

    # Another neutral molecule does remove it.
    assert window.load_file("wfn_n", os.path.join(FOLDER, "benzene.wfn"))
    assert window.table.rowCount() == 0
    window.close()


def test_entry_without_its_files_survives_saving(context, qapp, tmp_path, monkeypatch):
    missing = {"wfn_n": "D:\\gone\\h2co_n.wfn", "settings": {"spacing": 0.3}}
    context.load(missing)
    qapp.processEvents()
    assert context.messages[-1].endswith(": h2co_n.wfn was not found.")
    assert context.save() == missing
    for reset in context.resets:  # a new document
        reset()
    assert context.save() == {}

    # The same for a file that is there but cannot be read.
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *_a: None)
    state = _formaldehyde_project(context)
    broken = tmp_path / "h2co_n.wfn"
    broken.write_text("broken", encoding="utf-8")
    state["wfn_n"] = str(broken)
    context.load(state)
    qapp.processEvents()
    assert context.save() == state


def test_copied_project_uses_the_files_beside_it(context, qapp, tmp_path):
    import shutil

    original = os.path.join(FOLDER, "h2co_n.wfn")
    copy = tmp_path / "h2co_n.wfn"
    shutil.copy(original, copy)
    context.project = str(tmp_path / "h2co.pmeprj")
    context.load({"wfn_n": original, "settings": {}})
    qapp.processEvents()
    assert context.windows[plugin.WINDOW_ID].paths["wfn_n"] == str(copy)


# -- result files and cube files ---------------------------------------------


def _through_dialogs(monkeypatch, save=None, load=None):
    """Answer the file dialogs of the Results button."""
    from fukui_analyzer import results_button

    dialog = results_button.QFileDialog
    several = isinstance(load, list)
    monkeypatch.setattr(dialog, "getSaveFileName", lambda *_a: (save or "", ""))
    monkeypatch.setattr(
        dialog, "getOpenFileName", lambda *_a: ("" if several else load, "")
    )
    monkeypatch.setattr(dialog, "getOpenFileNames", lambda *_a: (load, ""))


def _saved(window, monkeypatch, path):
    """Save the results of *window* with its button."""
    button = window.results_button
    button.update_actions()
    assert button.save_action.isEnabled() and button.load_action.isEnabled()
    # The ending is added; the system has asked before a name that exists comes back.
    name = str(path) if path.exists() else str(path)[: -len(".npz")]
    _through_dialogs(monkeypatch, save=name)
    button.save_action.trigger()
    assert path.is_file()
    return str(path)


def test_results_come_back_without_the_wavefunction_files(
    context, qapp, tmp_path, monkeypatch
):
    window = _load_formaldehyde(context)
    window.results_button.update_actions()
    assert not window.results_button.save_action.isEnabled()
    window.spacing_spin.setValue(0.6)
    window.margin_spin.setValue(3.0)
    window.isovalue_spin.setValue(0.004)
    _calculate(window, qapp)
    grid, text = window.grid, window.status.text()

    def cells():
        table = window.table
        return [
            [table.item(r, c).text() for c in range(table.columnCount())]
            for r in range(table.rowCount())
        ]

    rows = cells()
    path = _saved(window, monkeypatch, tmp_path / "saved.npz")
    window.close()

    context.current_molecule = None
    context.menus[MENU]()
    window = context.windows[plugin.WINDOW_ID]
    modified = context.modified
    _through_dialogs(monkeypatch, load=path)
    window.results_button.load_action.trigger()
    for key, values in grid.fields.items():
        assert np.allclose(window.grid.fields[key], values, rtol=1e-6)
    assert cells() == rows and window.status.text() == text
    assert window.isovalue_spin.value() == 0.004
    assert window.export_cube_button.isEnabled() and window.export_button.isEnabled()
    assert context.modified == modified and context.plotter.actors
    assert set(window.paths.values()) == {path}
    state = json.loads(json.dumps(context.save()))

    # Saving over the open file is no change by somebody else.
    _saved(window, monkeypatch, tmp_path / "saved.npz")
    window.spacing_spin.setValue(0.7)
    _calculate(window, qapp)
    assert window.grid.spacing[0] == 0.7
    window.close()

    context.load(state)
    qapp.processEvents()
    window = context.windows[plugin.WINDOW_ID]
    assert window.grid.spacing[0] == 0.6 and cells() == rows
    assert window.export_cube_button.isEnabled()

    # One of the wavefunctions can be replaced.
    assert window.load_file("wfn_minus", os.path.join(FOLDER, "h2co_minus.wfn"))
    assert window.grid is None and window.calculate_button.isEnabled()
    window.close()


def test_foreign_result_files_are_refused(context, tmp_path, monkeypatch):
    from fukui_analyzer.results import Results, save_results

    window = _load_formaldehyde(context)
    wfn, shown = window.wfns["wfn_n"], []
    monkeypatch.setattr(gui.QMessageBox, "critical", lambda *a: shown.append(a[2]))
    for name, plugin_name, match in (
        ("a.npz", "Another Analyzer", "results of the Another"),
        ("b.npz", gui._RESULTS, "incomplete"),
    ):
        path = str(tmp_path / name)
        save_results(path, plugin_name, Results({"wfn_n": wfn}))
        assert not window.load_saved(path)
        assert match in shown.pop()
    assert window.wfns["wfn_n"] is wfn
    window.close()


def _calculated(context, qapp, files):
    window = _open_with(context, files)
    _calculate(window, qapp)
    return window


OWN_MATERIAL = {"ambient": 0.1, "diffuse": 0.9, "specular": 0.2}
SOFT_MATERIAL = {"ambient": 0.65, "diffuse": 0.25, "specular": 0.0}


class MaterialPlotter(FakePlotter):
    """Gives each actor a real material, and remembers the actors it removed."""

    def __init__(self):
        super().__init__()
        self.removed = []

    @staticmethod
    def actor():
        actor = pv.Actor()
        for key, value in OWN_MATERIAL.items():
            setattr(actor.prop, key, value)
        return actor

    def add_mesh(self, mesh, name, **kwargs):
        assert not set(kwargs) & set(OWN_MATERIAL)
        super().add_mesh(mesh, name, **kwargs)
        self.actors[name] = self.actor()

    def remove_actor(self, name, render=True):
        if name in self.actors:
            self.removed.append(self.actors[name])
        super().remove_actor(name, render=render)


def _material(actor):
    return {key: getattr(actor.prop, key) for key in OWN_MATERIAL}


def _surfaces(context):
    shown = [context.plotter.actors[name] for name in ("fukui_pos", "fukui_neg")]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())
    return shown


def test_soft_shading_changes_only_the_surface_and_survives_a_redraw(
    context, qapp, h2o_triplet_files
):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp, h2o_triplet_files)
    assert window.soft_check.text() == "Soft shading"
    assert not window.soft_check.isChecked()
    first = _surfaces(context)
    assert all(_material(actor) == OWN_MATERIAL for actor in first)

    for _ in range(2):  # applied to the surface that is shown, without drawing it anew
        window.soft_check.setChecked(True)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == SOFT_MATERIAL for actor in first)
        window.soft_check.setChecked(False)
        assert all(a is b for a, b in zip(_surfaces(context), first))
        assert all(_material(actor) == OWN_MATERIAL for actor in first)

    window.soft_check.setChecked(True)
    window.opacity_spin.setValue(0.5)
    window.draw() if hasattr(window, "draw") else window._redraw()
    again = _surfaces(context)
    assert all(a is not b for a, b in zip(again, first))
    assert all(_material(actor) == SOFT_MATERIAL for actor in again)
    window.soft_check.setChecked(
        False
    )  # also right for a surface drawn while it was on
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_values_can_be_changed(context, qapp, h2o_triplet_files):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp, h2o_triplet_files)
    check = window.soft_check
    values = {key: spin.value() for key, spin in check.spins.items()}
    assert values == SOFT_MATERIAL
    assert not any(spin.isEnabled() for spin in check.spins.values())
    first = _surfaces(context)
    check.setChecked(True)
    assert all(spin.isEnabled() for spin in check.spins.values())
    chosen = {"ambient": 0.4, "diffuse": 0.5, "specular": 0.3}
    for key, value in chosen.items():
        check.spins[key].setValue(value)
    assert all(a is b for a, b in zip(_surfaces(context), first))
    assert all(_material(actor) == chosen for actor in first)
    window.opacity_spin.setValue(0.5)
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    check.setChecked(False)
    assert not any(spin.isEnabled() for spin in check.spins.values())
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    check.setChecked(True)  # the values stay until the window is closed
    assert all(_material(actor) == chosen for actor in _surfaces(context))
    window.close()
    assert {key: spin.value() for key, spin in check.spins.items()} == SOFT_MATERIAL
    window = _calculated(context, qapp, h2o_triplet_files)
    values = {key: spin.value() for key, spin in window.soft_check.spins.items()}
    assert values == SOFT_MATERIAL
    window.close()


@pytest.mark.parametrize("leave", ["close", "reject", "new document"])
def test_soft_shading_ends_with_the_window(context, qapp, h2o_triplet_files, leave):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp, h2o_triplet_files)
    window.soft_check.setChecked(True)
    shown = _surfaces(context)
    context.plotter.removed.clear()
    if leave == "new document":
        for reset in context.resets:
            reset()
    else:
        getattr(window, leave)()
    assert not window.isVisible() and not window.soft_check.isChecked()
    assert set(shown) <= set(context.plotter.removed)
    assert all(_material(actor) == OWN_MATERIAL for actor in shown)
    assert list(context.plotter.actors) == ["atoms"]
    assert _material(context.plotter.actors["atoms"]) == _material(pv.Actor())

    window = _calculated(context, qapp, h2o_triplet_files)
    assert not window.soft_check.isChecked()
    assert all(_material(actor) == OWN_MATERIAL for actor in _surfaces(context))
    window.close()


def test_soft_shading_is_not_stored(
    context, qapp, h2o_triplet_files, tmp_path, monkeypatch
):
    context.plotter = MaterialPlotter()
    window = _calculated(context, qapp, h2o_triplet_files)
    project, modified = context.save(), context.modified
    plain = _saved(window, monkeypatch, tmp_path / "plain.npz")
    window.soft_check.setChecked(True)
    assert context.save() == project and context.modified == modified
    assert not any("soft" in key for key in window.settings)
    path = _saved(window, monkeypatch, tmp_path / "soft.npz")
    with np.load(plain) as one, np.load(path) as other:
        assert set(one.files) == set(other.files)
        assert all(np.array_equal(one[key], other[key]) for key in one.files)

    assert window.load_saved(path) is not False  # the option stays as it is
    assert window.soft_check.isChecked()
    assert all(_material(actor) == SOFT_MATERIAL for actor in _surfaces(context))
    window.close()
    assert not list(tmp_path.glob("settings.json")) or "soft" not in (
        tmp_path / "settings.json"
    ).read_text(encoding="utf-8")
