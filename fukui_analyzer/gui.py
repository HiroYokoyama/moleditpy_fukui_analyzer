"""The Fukui Function Analyzer window and its 3D isosurface overlay."""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import ntpath
import os
import threading

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from . import PLUGIN_NAME, PLUGIN_VERSION, settings
from .fukui import (
    QUANTITY_ORDER,
    CalculationCancelled,
    FukuiGrid,
    GeometryMismatchError,
    compute_grid,
    consistency_warnings,
    format_condensed_csv,
    from_results,
    isosurface_meshes,
    no_surface_note,
    reaches_grid_edge,
    sum_rule_warnings,
    to_results,
    validate_wavefunction,
    validate_wavefunctions,
    write_cube,
)
from .results import (
    is_result_file,
    load_results,
    save_results,
)
from .results_button import ResultsButton
from .soft_shading import SoftShadingCheck
from .wavefunction import BOHR_TO_ANGSTROM, WfnError, read_wfn

_LOG = logging.getLogger(__name__)
_RESULTS = "Fukui Function Analyzer"
_ACTORS = ("fukui_pos", "fukui_neg")
_POLL_MS = 250
#: How long the window waits for a cancelled calculation (ms) before it leaves it
#: to end on its own.
_STOP_WAIT_MS = 2000
_abandoned_workers = []  # still running; a QThread must not be deleted then
_WFN_FILTER = "Wavefunction Files (*.wfn *.wfx);;All Files (*)"
#: Part of a quantity outside the grid from which the status line mentions it.
_OUTSIDE_SHOWN = 0.01
#: Difference between the sum over the 3D grid and the integral over all space
#: from which the status line gives both.
_GRID_SUM_SHOWN = 0.02
_SHORT_LABELS = {"f_plus": "f⁺", "f_minus": "f⁻", "f_zero": "f⁰", "dual": "Δf"}
_TABLE_HEADERS = ("Atom", "f⁺", "f⁻", "f⁰", "Δf")


def discard(window):
    """Delete a closed window, unless a modal dialog may still be running in it."""
    if QApplication.activeModalWidget() is None:
        window.deleteLater()


def shortened(name, length=42):
    """Shorten a long filename in the middle so it does not widen the dialog."""
    if len(name) <= length:
        return name
    return f"{name[: length // 2]}…{name[-(length // 2 - 1) :]}"


def is_wfn_path(path):
    """Return whether *path* names a .wfn or .wfx file."""
    return isinstance(path, str) and path.lower().endswith((".wfn", ".wfx"))


def same_path(first, second):
    """Return whether two paths name the same file."""
    return os.path.normcase(os.path.abspath(first)) == os.path.normcase(
        os.path.abspath(second)
    )


def file_digest(path):
    """Return the SHA-256 of a file's content, or None if it cannot be read."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def build_molecule(wfn):
    """Build an RDKit molecule with the geometry of *wfn*, connected by distance."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Geometry import Point3D

    mol = Chem.RWMol()
    conformer = Chem.Conformer(len(wfn.symbols))
    table = Chem.GetPeriodicTable()
    isotopes = {"D": 2, "T": 3}
    charges = getattr(wfn, "charges", ())
    coords_ang = wfn.coords * BOHR_TO_ANGSTROM
    real_indices = []
    for index, (symbol, xyz) in enumerate(zip(wfn.symbols, coords_ang)):
        if index < len(charges) and float(charges[index]) <= 0.0:
            number = 0
            iso = None
        else:
            sym = str(symbol).strip()
            iso = isotopes.get(sym.upper())
            lookup = "H" if iso is not None else sym
            try:
                number = table.GetAtomicNumber(lookup)
            except RuntimeError:
                number = 0
        if number > 0:
            real_indices.append(index)
        atom = Chem.Atom(number)
        if iso is not None:
            atom.SetIsotope(iso)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
        conformer.SetAtomPosition(index, Point3D(*map(float, xyz)))
    mol.AddConformer(conformer)
    if len(real_indices) == mol.GetNumAtoms():
        if mol.GetNumAtoms() > 1:
            try:
                rdDetermineBonds.DetermineConnectivity(mol)
            except (ValueError, RuntimeError):
                pass
    elif len(real_indices) > 1:
        sub = Chem.RWMol()
        sub_conf = Chem.Conformer(len(real_indices))
        for sub_i, orig_i in enumerate(real_indices):
            src = mol.GetAtomWithIdx(orig_i)
            atom = Chem.Atom(src.GetAtomicNum())
            atom.SetNoImplicit(True)
            sub.AddAtom(atom)
            sub_conf.SetAtomPosition(sub_i, Point3D(*map(float, coords_ang[orig_i])))
        sub.AddConformer(sub_conf)
        sub_mol = sub.GetMol()
        try:
            rdDetermineBonds.DetermineConnectivity(sub_mol)
        except (ValueError, RuntimeError):
            pass
        for bond in sub_mol.GetBonds():
            mol.AddBond(
                real_indices[bond.GetBeginAtomIdx()],
                real_indices[bond.GetEndAtomIdx()],
                bond.GetBondType(),
            )
    result = mol.GetMol()
    result.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(result)
    return result


def share_molecule(context, mol):
    """Make *mol*, whose bonds come from the distances alone, the host's molecule.

    MoleditPy then offers no 3D optimization and takes the properties from the atoms,
    as for an XYZ file read without bond orders.
    """
    mol.SetIntProp("_xyz_skip_checks", 1)
    host = context.get_main_window()
    if host is not None:
        host.is_xyz_derived = True
    context.current_molecule = mol


def same_atoms(first, second):
    """Return whether two RDKit molecules have the same elements in the same order."""
    return [a.GetAtomicNum() for a in first.GetAtoms()] == [
        a.GetAtomicNum() for a in second.GetAtoms()
    ]


def parse_result_params(value):
    """Return a saved ``(spacing, margin)`` result-parameter pair, or None."""
    if isinstance(value, dict):
        pair = (value.get("spacing"), value.get("margin"))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        pair = tuple(value)
    else:
        return None
    if any(
        not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
        for v in pair
    ):
        return None
    clean = settings.sanitize({"spacing": pair[0], "margin": pair[1]})
    return (clean["spacing"], clean["margin"])


def same_geometry(first, second, tolerance=0.01):
    """Return whether two molecules have the same atoms in the same places (Angstrom)."""
    if not same_atoms(first, second) or not second.GetNumConformers():
        return False
    shift = first.GetConformer().GetPositions() - second.GetConformer().GetPositions()
    return bool(abs(shift).max(initial=0.0) < tolerance)


def _finished(worker):
    """Return whether a thread has ended or was already deleted by Qt."""
    try:
        return worker.isFinished()
    except RuntimeError:
        return True


class FukuiWorker(QThread):
    """Runs ``compute_grid`` off the UI thread; ``requestInterruption`` cancels it."""

    progress = Signal(str, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        wfn_n,
        wfn_plus,
        wfn_minus,
        spacing,
        margin,
        parent=None,
    ):
        super().__init__(parent)
        # Own copies: an abandoned calculation keeps its cancel hook to itself.
        self._wfn_n = copy.copy(wfn_n)
        self._wfn_plus = copy.copy(wfn_plus)
        self._wfn_minus = copy.copy(wfn_minus)
        self._spacing = spacing
        self._margin = margin
        self.spacing = spacing
        self.margin = margin
        self._cancelled = threading.Event()

    def requestInterruption(self):
        self._cancelled.set()
        super().requestInterruption()

    def run(self):
        wfns = [w for w in (self._wfn_n, self._wfn_plus, self._wfn_minus) if w]
        try:
            for wfn in wfns:
                wfn.before_chunk = self._check
            grid = compute_grid(
                self._wfn_n,
                self._wfn_plus,
                self._wfn_minus,
                spacing=self._spacing,
                margin=self._margin,
                progress=self._report,
                check_cancel=self._check,
            )
            self._check()
        except CalculationCancelled:
            return
        except Exception as exc:  # noqa: BLE001 - thread must not die silently
            _LOG.exception("Fukui Function Analyzer: grid calculation failed")
            self.failed.emit(str(exc))
            return
        finally:
            for wfn in wfns:
                wfn.before_chunk = None
        self.succeeded.emit(grid)

    def _check(self):
        if self._cancelled.is_set():
            raise CalculationCancelled
        try:
            if self.isInterruptionRequested():
                self._cancelled.set()
                raise CalculationCancelled
        except RuntimeError as exc:
            raise CalculationCancelled from exc

    def _report(self, stage, fraction):
        self.progress.emit(stage, int(100 * fraction))


class FukuiDialog(QDialog):
    """Loads N, N+1, and N-1 wavefunctions, computes Fukui grids, and draws 3D lobes."""

    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.opening = False
        self.wfns = {"wfn_n": None, "wfn_plus": None, "wfn_minus": None}
        self.paths = {"wfn_n": "", "wfn_plus": "", "wfn_minus": ""}
        self._file_warnings: list[str] = []  # differences between the loaded files
        self._digests = {}  # slot -> content digest of the file it was read from
        self.grid: FukuiGrid | None = None
        self._restored_condensed: dict[str, list[float]] | None = None
        self._restored_integrals: dict[str, float] | None = None
        self._restored_symbols: list[str] | None = None
        self._worker: FukuiWorker | None = None
        self._progress: QProgressDialog | None = None
        self._molecule = None
        self._overlay_actors = {}
        self._moved = False
        self._known_file = None  # the host's file when the user last chose files here
        self.results_for = None  # the file that the host had open with these results
        self._other_file = None  # another wavefunction file opened in the host since
        self._unread_state = None  # project entry whose files could not be read
        self._restoring = False
        self._last_dir = ""
        self._result_version = PLUGIN_VERSION  # that calculated the grid
        self._result_params = None  # (spacing, margin) the shown results used
        self._result_digests = {}  # slot -> digest of the file the results used
        self._host_other = False  # host shows another molecule; export blocked
        self._exporting = False

        self.settings = settings.load_settings()
        # What becomes the default: changes by the user, not those of a project.
        self._user_settings = dict(self.settings)
        self._saved_settings = dict(self.settings)

        self.setWindowTitle(f"{PLUGIN_NAME} (v{PLUGIN_VERSION})")
        self.resize(760, 560)

        layout = QVBoxLayout(self)

        # --- Wavefunction file pickers ---
        files_box = QGroupBox("Wavefunction Files (.wfn / .wfx, same geometry)")
        files_grid = QGridLayout(files_box)
        self.file_labels = {}
        self.browse_buttons = {}
        self.clear_buttons = {}

        rows = [
            ("wfn_n", "Neutral (N):", False),
            ("wfn_plus", "Anion (N+1):", True),
            ("wfn_minus", "Cation (N−1):", True),
        ]
        for row_idx, (key, title, optional) in enumerate(rows):
            files_grid.addWidget(QLabel(title), row_idx, 0)
            lbl = QLabel("Not loaded" + (" (optional)" if optional else ""))
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            files_grid.addWidget(lbl, row_idx, 1)
            self.file_labels[key] = lbl

            btn = QPushButton("Browse...")
            btn.clicked.connect(lambda _=False, k=key: self.choose_file(k))
            files_grid.addWidget(btn, row_idx, 2)
            self.browse_buttons[key] = btn

            if optional:
                clr = QPushButton("Clear")
                clr.setEnabled(False)
                clr.clicked.connect(lambda _=False, k=key: self.clear_file(k))
                files_grid.addWidget(clr, row_idx, 3)
                self.clear_buttons[key] = clr
        files_grid.setColumnStretch(1, 1)
        layout.addWidget(files_box)

        # --- Grid parameters + Calculate ---
        grid_row = QHBoxLayout()
        grid_row.addWidget(QLabel("Grid spacing (bohr):"))
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setDecimals(settings.DECIMALS["spacing"])
        self.spacing_spin.setRange(*settings.LIMITS["spacing"])
        self.spacing_spin.setSingleStep(0.05)
        self.spacing_spin.setValue(self.settings["spacing"])
        self.spacing_spin.valueChanged.connect(
            lambda v: self._on_grid_param_changed("spacing", float(v))
        )
        grid_row.addWidget(self.spacing_spin)

        grid_row.addSpacing(12)
        grid_row.addWidget(QLabel("Margin (bohr):"))
        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setDecimals(settings.DECIMALS["margin"])
        self.margin_spin.setRange(*settings.LIMITS["margin"])
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setValue(self.settings["margin"])
        self.margin_spin.valueChanged.connect(
            lambda v: self._on_grid_param_changed("margin", float(v))
        )
        grid_row.addWidget(self.margin_spin)

        grid_row.addStretch(1)
        self.calculate_button = QPushButton("Calculate")
        self.calculate_button.setEnabled(False)
        self.calculate_button.clicked.connect(self.calculate)
        grid_row.addWidget(self.calculate_button)
        layout.addLayout(grid_row)

        # --- 3D isosurface display controls ---
        display_box = QGroupBox("3D Isosurface Display")
        display_grid = QGridLayout(display_box)

        display_grid.addWidget(QLabel("Quantity:"), 0, 0)
        self.quantity_combo = QComboBox()
        for key in QUANTITY_ORDER:
            self.quantity_combo.addItem(settings.QUANTITIES[key], key)
        idx = self.quantity_combo.findData(self.settings["quantity"])
        if idx >= 0:
            self.quantity_combo.setCurrentIndex(idx)
        self.quantity_combo.currentIndexChanged.connect(self._on_quantity_changed)
        display_grid.addWidget(self.quantity_combo, 0, 1)

        display_grid.addWidget(QLabel("Isovalue (a.u.):"), 0, 2)
        self.isovalue_spin = QDoubleSpinBox()
        self.isovalue_spin.setDecimals(settings.DECIMALS["isovalue"])
        self.isovalue_spin.setRange(*settings.LIMITS["isovalue"])
        self.isovalue_spin.setSingleStep(0.001)
        self.isovalue_spin.setValue(self.settings["isovalue"])
        self.isovalue_spin.valueChanged.connect(self._on_display_changed)
        display_grid.addWidget(self.isovalue_spin, 0, 3)

        display_grid.addWidget(QLabel("Opacity:"), 0, 4)
        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setDecimals(settings.DECIMALS["opacity"])
        self.opacity_spin.setRange(*settings.LIMITS["opacity"])
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(self.settings["opacity"])
        self.opacity_spin.valueChanged.connect(self._on_display_changed)
        display_grid.addWidget(self.opacity_spin, 0, 5)

        self.soft_check = SoftShadingCheck(self.context, _ACTORS)
        display_grid.addLayout(self.soft_check.row, 1, 0, 1, 6)

        self.pos_color_button = QPushButton("Positive Color")
        self.pos_color_button.clicked.connect(
            lambda: self._pick_color("color_positive")
        )
        display_grid.addWidget(self.pos_color_button, 2, 0, 1, 2)

        self.neg_color_button = QPushButton("Negative Color")
        self.neg_color_button.clicked.connect(
            lambda: self._pick_color("color_negative")
        )
        display_grid.addWidget(self.neg_color_button, 2, 2, 1, 2)

        self.smooth_check = QCheckBox("Smooth")
        self.smooth_check.setChecked(self.settings["smooth"])
        self.smooth_check.toggled.connect(self._on_display_changed)
        display_grid.addWidget(self.smooth_check, 2, 4)

        self.redraw_button = QPushButton("Redraw")
        self.redraw_button.setEnabled(False)
        self.redraw_button.clicked.connect(self.draw)
        display_grid.addWidget(self.redraw_button, 2, 5)

        self._refresh_color_buttons()
        layout.addWidget(display_box)

        # --- Condensed atomic Fukui table ---
        self.table = QTableWidget(0, len(_TABLE_HEADERS))
        self.table.setHorizontalHeaderLabels(list(_TABLE_HEADERS))
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table, 1)

        # --- Status & Export ---
        self.status = QLabel(
            "Load N and at least one of N+1 or N−1 wavefunction files."
        )
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #b26a00;")
        self.warning_label.hide()
        layout.addWidget(self.warning_label)

        bottom = QHBoxLayout()
        self.results_button = ResultsButton(
            self, PLUGIN_NAME, "fukui", self.load_saved, self._say
        )
        bottom.addWidget(self.results_button)
        bottom.addStretch(1)
        self.export_cube_button = QPushButton("Export Cube...")
        self.export_cube_button.setEnabled(False)
        self.export_cube_button.clicked.connect(self.export_cube)
        bottom.addWidget(self.export_cube_button)
        self.export_button = QPushButton("Export CSV...")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_csv)
        bottom.addWidget(self.export_button)
        layout.addLayout(bottom)

        # Enter in a number field must not press a button.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        # Host 3D view watcher
        self.timer = QTimer(self)
        self.timer.setInterval(_POLL_MS)
        self.timer.timeout.connect(self.follow_host)

    # -- settings helpers -------------------------------------------------

    def _store_setting(self, key, value, by_user=True):
        previous = self.settings[key]
        self.settings = settings.sanitize({**self.settings, key: value})
        if by_user and not self._restoring and self.settings[key] != previous:
            self._user_settings[key] = self.settings[key]
            self._mark_modified()

    def _mark_modified(self):
        """Mark the project as changed if it holds an entry of this window."""
        if self.paths["wfn_n"] and not self._restoring:
            self.context.mark_project_modified()

    def _other_message(self):
        """Say why the results are not shown on the molecule in the 3D view."""
        if self._other_file:
            return (
                f"MoleditPy shows {ntpath.basename(self._other_file)} now; these "
                f"results belong to {ntpath.basename(self.paths['wfn_n'])} and are "
                "hidden, and export is disabled. Choose Fukui Function Analyzer in "
                "the Analysis menu to load the new file as N, or Browse... to load it "
                "as N+1 or N−1."
            )
        return (
            "The 3D view shows another molecule now; overlay hidden "
            "and export disabled. Results are kept: show the "
            "wavefunction molecule again or recalculate to export."
        )

    def _restore_current_status(self):
        """Restore the status label matching the current dialog state."""
        if self._host_other:
            self.status.setText(self._other_message())
        elif self._results_stale():
            self.status.setText(self._stale_message())
        elif self._moved:
            self.status.setText(
                "The atoms moved from the wavefunction geometry; overlay hidden."
            )
        elif self.grid is not None:
            self._update_status_summary(self.grid.integrals, self.grid.shape)
        elif self._restored_condensed is not None:
            if self._restored_integrals:
                self._update_status_summary(self._restored_integrals)
            else:
                self.status.setText("Restored condensed Fukui table.")
        else:
            ready = self.wfns["wfn_n"] is not None and (
                self.wfns["wfn_plus"] is not None or self.wfns["wfn_minus"] is not None
            )
            self.status.setText(
                "Wavefunctions loaded. Click Calculate to compute Fukui functions."
                if ready
                else "Load N and at least one of N+1 or N−1 wavefunction files."
            )

    def _check_consistency(self):
        """Note differences in basis set, method or spin between the loaded files."""
        self._file_warnings = (
            []
            if self.wfns["wfn_n"] is None
            else consistency_warnings(
                self.wfns["wfn_n"], self.wfns["wfn_plus"], self.wfns["wfn_minus"]
            )
        )
        self._update_warnings()

    def _result_warnings(self):
        """Return the warnings that also belong to the exported table."""
        integrals = (
            self._restored_integrals if self.grid is None else self.grid.integrals
        )
        return [*self._file_warnings, *sum_rule_warnings(integrals or {})]

    def _update_warnings(self):
        """Show what makes the results or the drawn isosurface doubtful."""
        messages = self._result_warnings()
        qty = self.settings["quantity"]
        if (
            self.grid is not None
            and qty in self.grid.fields
            and reaches_grid_edge(self.grid, qty, self.settings["isovalue"])
        ):
            messages.append(
                "The isosurface reaches the edge of the grid and is cut there. "
                "Increase the margin or the isovalue."
            )
        if self.grid is not None and qty in self.grid.fields:
            note = no_surface_note(self.grid, qty, self.settings["isovalue"])
            if note:
                messages.append(note)
        self.warning_label.setText("\n".join(messages))
        self.warning_label.setVisible(bool(messages))

    def _on_grid_param_changed(self, key, value):
        was_stale = self._results_stale()
        self._store_setting(key, value)
        if self._results_stale():
            self.status.setText(self._stale_message())
        elif was_stale:
            self._restore_current_status()
        self._update_buttons()

    def _results_stale(self):
        """Whether shown results came from other files or another spacing/margin."""
        if self.grid is None and self._restored_condensed is None:
            return False
        return self._files_differ() or self._grid_outdated()

    def _grid_outdated(self):
        """Whether the surfaces and cubes belong to another spacing or margin.

        The condensed values do not depend on them.
        """
        return (
            self.grid is not None
            and self._result_params is not None
            and self._result_params
            != (
                self.settings["spacing"],
                self.settings["margin"],
            )
        )

    def _files_differ(self):
        """Whether a loaded file is not the one the shown results were made from."""
        return any(
            self._digests.get(slot) not in (None, digest)
            for slot, digest in self._result_digests.items()
        )

    def _stale_message(self):
        if self._files_differ():
            return (
                "The wavefunction files changed since the calculation; shown results "
                "are stale. Recalculate to export."
            )
        return (
            "Grid spacing/margin changed; the surfaces are stale. Recalculate to "
            "export a cube. The table does not depend on the grid."
        )

    def _table_blocked(self):
        return self._files_differ() or self._host_other

    def _cube_blocked(self):
        return self._table_blocked() or self._grid_outdated()

    def _refresh_color_buttons(self):
        for key, btn in (
            ("color_positive", self.pos_color_button),
            ("color_negative", self.neg_color_button),
        ):
            hex_color = self.settings[key]
            qcol = QColor(hex_color)
            lum = 0.299 * qcol.red() + 0.587 * qcol.green() + 0.114 * qcol.blue()
            fg = "#000000" if lum > 140 else "#ffffff"
            btn.setStyleSheet(
                f"background-color: {hex_color}; color: {fg}; padding: 4px 8px;"
            )

    def _pick_color(self, key):
        initial = QColor(self.settings[key])
        chosen = QColorDialog.getColor(initial, self, "Choose Isosurface Color")
        if chosen.isValid():
            self._store_setting(key, chosen.name())
            self._refresh_color_buttons()
            self.draw()

    def _on_quantity_changed(self):
        qty = self.quantity_combo.currentData()
        if qty:
            self._store_setting("quantity", qty)
            self._update_buttons()
            if self.grid is not None and self._worker is None:
                self._restore_current_status()
            self.draw()

    def _on_display_changed(self, *_args):
        for key, value in (
            ("isovalue", float(self.isovalue_spin.value())),
            ("opacity", float(self.opacity_spin.value())),
            ("smooth", bool(self.smooth_check.isChecked())),
        ):
            self._store_setting(key, value)
        self.draw()

    def save_settings(self):
        if self._user_settings != self._saved_settings:
            if settings.save_settings(self._user_settings):
                self._saved_settings = dict(self._user_settings)
            else:
                self.context.show_status_message(
                    "Fukui Function Analyzer: settings could not be saved."
                )

    # -- loading wavefunctions --------------------------------------------

    def choose_file(self, slot):
        start_dir = self._last_dir or os.path.dirname(self.paths.get(slot) or "")
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Wavefunction File", start_dir, _WFN_FILTER
        )
        if path:
            self.load_file(slot, path)

    def _invalidate_results(self):
        """Clear any computed or restored results and remove the 3D overlay."""
        if self.grid is not None or self._restored_condensed is not None:
            self._mark_modified()
        self.grid = None
        self._restored_condensed = None
        self._restored_integrals = None
        self._restored_symbols = None
        self._result_params = None
        self._result_digests = {}
        self._moved = False
        self._check_consistency()
        self.table.setRowCount(0)
        try:
            self.clear_overlay()
        except (RuntimeError, AttributeError):
            self._overlay_actors = {}
        ready = self.wfns["wfn_n"] is not None and (
            self.wfns["wfn_plus"] is not None or self.wfns["wfn_minus"] is not None
        )
        self.status.setText(
            "Wavefunctions loaded. Click Calculate to compute Fukui functions."
            if ready
            else "Load N and at least one of N+1 or N−1 wavefunction files."
        )

    def has_file(self, path):
        """Return whether *path* is one of the three files of this window."""
        known = (*self.paths.values(), self.results_for)
        return any(p and same_path(p, path) for p in known)

    @property
    def path(self):
        """The neutral file, whose folder and name the file dialogs start with."""
        return self.paths["wfn_n"]

    def _say(self, text):
        self.status.setText(text)

    def is_busy(self):
        return self._worker is not None

    def results_writer(self):
        """A function that saves the present results to a path, or None."""
        grid = self.grid
        wfns = {slot: wfn for slot, wfn in self.wfns.items() if wfn is not None}
        if grid is None or "wfn_n" not in wfns or self._files_differ():
            return None
        spacing, margin = self._result_params
        options = {**self.settings, "spacing": spacing, "margin": margin}
        results = to_results(
            wfns, grid, self._result_version, {"settings": options, "margin": margin}
        )

        def write(path):
            save_results(path, _RESULTS, results)
            for slot, old in self.paths.items():
                if self.grid is grid and old and same_path(old, path):
                    digest = file_digest(path)
                    self._digests[slot] = self._result_digests[slot] = digest

        return write

    def load_saved(self, path, *, show_molecule=True, use_settings=True):
        """Show a result file with its wavefunctions; returns whether that worked.

        Without *show_molecule* the host keeps the molecule that it has.
        """
        if self._worker is not None:
            return False
        digest = file_digest(path)
        try:
            saved = load_results(path, _RESULTS)
            grid = from_results(saved)
        except (OSError, WfnError, MemoryError) as exc:
            QMessageBox.critical(self, PLUGIN_NAME, str(exc))
            return False
        wfn = saved.wfns["wfn_n"]
        new_document = False
        if show_molecule:
            new_document = self._prepare_host_for_new_molecule(wfn)
            if new_document is None:
                return False
        self._invalidate_results()
        for slot in self.paths:
            self._set_slot(slot, saved.wfns.get(slot), path, digest)
        self._last_dir = os.path.dirname(path)
        self._unread_state = None
        if use_settings and saved.options():
            self._take_settings(saved.options())
        self.results_for = self.context.get_current_file()
        self._check_consistency()
        self._load_molecule_into_host(wfn, replace=show_molecule)
        if new_document and self._molecule is not None:
            self._start_history()
        self._accept_host_file()
        margin = saved.data.get("margin")
        if not isinstance(margin, (int, float)):
            margin = self.settings["margin"]
        self._apply_grid(grid, (float(grid.spacing[0]), float(margin)), saved.version)
        return True

    def _set_slot(self, slot, wfn, path, digest):
        """Note *wfn* as the content of *slot*, or that there is none."""
        self.wfns[slot] = wfn
        self.paths[slot] = path if wfn is not None else ""
        self._digests[slot] = digest if wfn is not None else None
        optional = slot in self.clear_buttons
        if wfn is None:
            text = "Not loaded" + (" (optional)" if optional else "")
        else:
            name = shortened(os.path.basename(path))
            text = f"{name} ({wfn.all_electrons:.1f} e⁻)"
        self.file_labels[slot].setText(text)
        if optional:
            self.clear_buttons[slot].setEnabled(wfn is not None)

    def offer_file(self, path):
        """Offer to load *path*, which MoleditPy shows, as the N file."""
        if self._worker is not None:
            self.status.setText("A calculation is still running.")
            return
        answer = QMessageBox.question(
            self,
            PLUGIN_NAME,
            f"MoleditPy shows {ntpath.basename(path)}, which is none of the files of "
            "this window. Load it as the neutral (N) file?\n\n"
            "If it is the N+1 or N−1 file of the set, choose No and load it with "
            "Browse...",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.load_file("wfn_n", path)

    def _note_host_file(self):
        """Note whether another wavefunction file was opened in the host meanwhile.

        A project saved under a new name is no other wavefunction file.
        """
        current = self.context.get_current_file()
        if not is_wfn_path(current):
            return
        known = self._known_file and same_path(self._known_file, current)
        self._other_file = None if known or self.has_file(current) else current

    def _accept_host_file(self):
        """Take the host's present file as known: the user goes on with this window."""
        self._known_file = self.context.get_current_file()
        self._other_file = None

    def _start_history(self):
        """Make the loaded molecule the state that Undo returns to."""
        host = self.context.get_main_window()
        if host is None:
            return
        host.edit_actions_manager.reset_history()
        host.set_has_unsaved_changes(False)
        host.state_manager.update_window_title()

    def _history_is_empty(self, path):
        """Whether *path* is open in the host and the user has changed nothing yet."""
        host = self.context.get_main_window()
        current = self.context.get_current_file()
        if host is None or not is_wfn_path(current) or not same_path(current, path):
            return False
        actions = host.edit_actions_manager
        return (
            len(actions.undo_stack) <= 1
            and not actions.redo_stack
            and not host.state_manager.has_unsaved_changes
        )

    def _prepare_host_for_new_molecule(self, wfn):
        """Start a new host document unless it already shows the molecule of *wfn*.

        Returns None if the user keeps the document, else whether a new one began.
        Replacing only the 3D molecule would leave the 2D structure and the file
        name of the old document, and the next save would mix the two.
        """
        host = self.context.get_main_window()
        if host is None:
            return False
        current = self.context.current_molecule
        if current is not None and same_geometry(build_molecule(wfn), current):
            return False
        if not host.state_manager.check_unsaved_changes():
            return None
        self.clear_overlay()
        self.opening = True
        try:
            host.edit_actions_manager.clear_all(skip_check=True)
        finally:
            self.opening = False
        return True

    def load_file(self, slot, path, *, show_molecule=True):
        """Load a .wfn/.wfx file into *slot* ('wfn_n', 'wfn_plus', or 'wfn_minus').

        Without *show_molecule* the host keeps the molecule that it has, if any.
        """
        if self._worker is not None:
            return False
        digest = file_digest(path)
        try:
            if is_result_file(path):
                wfn = load_results(path, _RESULTS).wfns.get(slot)
                if wfn is None:
                    raise WfnError("The result file holds no such wavefunction.")
            else:
                wfn = read_wfn(path)
            validate_wavefunction(wfn)
        except (OSError, WfnError, ValueError) as exc:
            QMessageBox.critical(self, PLUGIN_NAME, str(exc))
            return False

        new_document = False
        if slot == "wfn_n" and show_molecule:
            new_document = self._prepare_host_for_new_molecule(wfn)
            if new_document is None:
                return False
            new_document = new_document or self._history_is_empty(path)

        # The very file the shown results came from, for example chosen again after
        # a project did not find it: the results and the other names stay.
        unchanged = digest is not None and self._result_digests.get(slot) == digest
        cleared_slots = []
        if slot == "wfn_n" and not unchanged:
            # Switching to a new neutral molecule clears any previously loaded
            # N+1 / N-1 slots whose geometry or electron count no longer match.
            for opt, label in (("wfn_plus", "N+1"), ("wfn_minus", "N−1")):
                other = self.wfns[opt]
                if other is None:
                    if self.paths[opt]:
                        self.paths[opt] = ""
                        self.file_labels[opt].setText("Not loaded (optional)")
                        self.clear_buttons[opt].setEnabled(False)
                    continue
                try:
                    validate_wavefunctions(
                        wfn,
                        wfn_plus=other if opt == "wfn_plus" else None,
                        wfn_minus=other if opt == "wfn_minus" else None,
                    )
                except (GeometryMismatchError, ValueError):
                    self.wfns[opt] = None
                    self.paths[opt] = ""
                    self.file_labels[opt].setText("Not loaded (optional)")
                    self.clear_buttons[opt].setEnabled(False)
                    cleared_slots.append(label)
        elif slot != "wfn_n":
            # Validate charged states against N if N is already loaded
            candidate = {**self.wfns, slot: wfn}
            if candidate["wfn_n"] is not None:
                try:
                    validate_wavefunctions(
                        candidate["wfn_n"],
                        candidate["wfn_plus"],
                        candidate["wfn_minus"],
                    )
                except (GeometryMismatchError, ValueError) as exc:
                    QMessageBox.critical(self, PLUGIN_NAME, str(exc))
                    return False

        self._set_slot(slot, wfn, path, digest)
        self._last_dir = os.path.dirname(path)
        self.results_for = None

        self._unread_state = None
        if unchanged:
            self._check_consistency()
        else:
            self._invalidate_results()
        if cleared_slots:
            joined = " and ".join(cleared_slots)
            self.status.setText(
                f"Loaded new neutral wavefunction and cleared incompatible {joined} "
                "file(s). Load matching N+1 or N−1 wavefunction file(s)."
            )
        if slot == "wfn_n":
            self._load_molecule_into_host(
                wfn, replace=show_molecule or self.context.current_molecule is None
            )
            if new_document and self._molecule is not None:
                self._start_history()
        self._accept_host_file()
        self._compare_with_host()
        if unchanged:
            self._restore_current_status()
            self.draw()

        self._update_buttons()
        return True

    def clear_file(self, slot):
        if slot not in self.clear_buttons or self._worker is not None:
            return
        self.wfns[slot] = None
        self.paths[slot] = ""
        self.file_labels[slot].setText("Not loaded (optional)")
        self.clear_buttons[slot].setEnabled(False)
        self._unread_state = None
        self._invalidate_results()
        self._update_buttons()

    def _load_molecule_into_host(self, wfn, replace=True):
        from rdkit import Chem

        try:
            mol = build_molecule(wfn)
            current = self.context.current_molecule
            if replace and (current is None or not same_geometry(mol, current)):
                self.opening = True
                try:
                    share_molecule(self.context, Chem.Mol(mol))
                    self.context.enter_3d_viewer_mode()
                    self.context.reset_3d_camera()
                finally:
                    self.opening = False
            self._molecule = mol
            self._compare_with_host()
            self.timer.start()
        except Exception as exc:  # noqa: BLE001
            self._molecule = None
            self._moved = False
            self._host_other = False
            self.timer.stop()
            _LOG.warning(
                "Fukui Function Analyzer: loading molecule into 3D view failed: %s", exc
            )

    def _compare_with_host(self):
        """Note whether the host shows another molecule, or this one with moved atoms."""
        current = self.context.current_molecule
        self._note_host_file()
        self._host_other = self._molecule is not None and (
            self._other_file is not None
            or current is None
            or not same_atoms(self._molecule, current)
        )
        self._moved = (
            self._molecule is not None and not self._host_other and not self.is_shown()
        )

    def _update_buttons(self):
        ready = self.wfns["wfn_n"] is not None and (
            self.wfns["wfn_plus"] is not None or self.wfns["wfn_minus"] is not None
        )
        busy = self._worker is not None
        for btn in self.browse_buttons.values():
            btn.setEnabled(not busy)
        for slot, btn in self.clear_buttons.items():
            btn.setEnabled(not busy and bool(self.paths[slot]))
        self.spacing_spin.setEnabled(not busy)
        self.margin_spin.setEnabled(not busy)
        self.calculate_button.setEnabled(ready and not busy)
        self.calculate_button.setText(
            "Recalculate" if self.grid is not None else "Calculate"
        )
        self.redraw_button.setEnabled(self.grid is not None and not busy)
        has_table = self.grid is not None or self._restored_condensed is not None
        self.export_button.setEnabled(
            has_table and not busy and not self._table_blocked()
        )
        can_export_cube = (
            self.grid is not None
            and not busy
            and not self._cube_blocked()
            and self.settings["quantity"] in self.grid.fields
        )
        self.export_cube_button.setEnabled(can_export_cube)

    # -- calculation ------------------------------------------------------

    def _reload_changed_files(self):
        """Read files again that were rewritten since they were loaded.

        Returns whether all wavefunctions that were loaded still are.
        """
        loaded = [slot for slot, wfn in self.wfns.items() if wfn is not None]
        changed = {
            slot: self.paths[slot]
            for slot in loaded
            if file_digest(self.paths[slot]) not in (None, self._digests.get(slot))
        }
        for slot, path in changed.items():
            if (
                is_result_file(path)
                and len(set(filter(None, self.paths.values()))) == 1
            ):
                return self.load_saved(path, show_molecule=not self._host_other)
            if not self.load_file(slot, path, show_molecule=not self._host_other):
                return False
        lost = [slot for slot in loaded if self.wfns[slot] is None]
        if lost:
            names = " and ".join(
                {"wfn_plus": "N+1", "wfn_minus": "N−1"}[slot] for slot in lost
            )
            self.status.setText(
                f"The wavefunction files changed on disk and the {names} file no "
                "longer matches N. Load a matching file, or press Calculate to go on "
                "without it."
            )
        return not lost

    def calculate(self):
        if self._worker is not None or not self._reload_changed_files():
            return
        try:
            validate_wavefunctions(
                self.wfns["wfn_n"], self.wfns["wfn_plus"], self.wfns["wfn_minus"]
            )
        except ValueError as exc:
            QMessageBox.critical(self, PLUGIN_NAME, str(exc))
            return

        self._accept_host_file()
        self._unread_state = None
        worker = FukuiWorker(
            self.wfns["wfn_n"],
            self.wfns["wfn_plus"],
            self.wfns["wfn_minus"],
            self.settings["spacing"],
            self.settings["margin"],
            self,
        )
        self._worker = worker
        worker.progress.connect(
            lambda stage, pct, w=worker: self._on_progress(stage, pct, w)
        )
        worker.succeeded.connect(lambda g, w=worker: self._on_succeeded(g, w))
        worker.failed.connect(lambda msg, w=worker: self._on_failed(msg, w))
        worker.finished.connect(lambda w=worker: self._on_worker_finished(w))

        self._progress = QProgressDialog(
            "Calculating Fukui grid...", "Cancel", 0, 100, self
        )
        self._progress.setWindowTitle(PLUGIN_NAME)
        self._progress.setWindowModality(Qt.WindowModal)
        self._progress.setMinimumDuration(400)
        self._progress.setAutoClose(False)
        self._progress.setAutoReset(False)
        self._progress.canceled.connect(self._cancel_calculation)

        self._update_buttons()
        self.status.setText("Calculating Fukui grid...")
        worker.start()

    def _cancel_calculation(self):
        if self._worker is not None:
            self._worker.requestInterruption()
            self.status.setText("Calculation cancelled.")

    def _on_progress(self, stage, percent, worker=None):
        if worker is not None and (
            worker is not self._worker or worker.isInterruptionRequested()
        ):
            return
        if self._progress is not None:
            self._progress.setLabelText(stage)
            self._progress.setValue(percent)

    def _apply_grid(self, grid: FukuiGrid, params=None, version=PLUGIN_VERSION):
        self.grid = grid
        self._result_version = version
        self._compare_with_host()
        self._result_digests = {
            slot: self._digests[slot]
            for slot, wfn in self.wfns.items()
            if wfn is not None and self._digests.get(slot)
        }
        self._result_params = params or (
            self.settings["spacing"],
            self.settings["margin"],
        )
        self._restored_condensed = None
        self._restored_integrals = None
        self._restored_symbols = None

        # Ensure selected quantity is available
        avail = grid.available_quantities
        if self.settings["quantity"] not in avail and avail:
            self._store_setting("quantity", avail[-1], by_user=False)
            idx = self.quantity_combo.findData(avail[-1])
            if idx >= 0:
                self.quantity_combo.blockSignals(True)
                self.quantity_combo.setCurrentIndex(idx)
                self.quantity_combo.blockSignals(False)

        self._populate_table(grid.symbols, grid.condensed)
        self._restore_current_status()
        self.draw()
        self._update_buttons()

    def _on_succeeded(self, grid: FukuiGrid, worker=None):
        if worker is not None and (
            worker is not self._worker or worker.isInterruptionRequested()
        ):
            return
        params = None
        if worker is not None:
            params = (worker.spacing, worker.margin)
            if params != (self.settings["spacing"], self.settings["margin"]):
                # Settings changed mid-calculation (programmatically; the
                # spins are disabled while busy): do not install results
                # computed with the old spacing/margin as current.
                self.status.setText(
                    "Grid spacing/margin changed during calculation; "
                    "results discarded. Recalculate."
                )
                self._update_buttons()
                return
        self._apply_grid(grid, params)
        self.context.mark_project_modified()

    def _on_failed(self, message, worker=None):
        if worker is not None and (
            worker is not self._worker or worker.isInterruptionRequested()
        ):
            return
        self.status.setText(f"Calculation failed: {message}")
        QMessageBox.critical(self, PLUGIN_NAME, message)

    def _on_worker_finished(self, worker=None):
        if worker is not None and worker is not self._worker:
            return
        finished_worker, self._worker = self._worker, None
        if finished_worker is not None:
            finished_worker.deleteLater()
        self._close_progress()
        self._update_buttons()

    def _close_progress(self):
        progress, self._progress = self._progress, None
        if progress is not None:
            try:
                progress.canceled.disconnect(self._cancel_calculation)
            except RuntimeError:
                pass
            try:
                progress.close()
                progress.deleteLater()
            except RuntimeError:
                pass

    # -- table & CSV export -----------------------------------------------

    def _populate_table(self, symbols, condensed):
        n_atoms = len(symbols)
        self.table.setRowCount(n_atoms + 1)
        for row, sym in enumerate(symbols):
            self.table.setItem(row, 0, QTableWidgetItem(f"{sym}{row + 1}"))
            for col_idx, key in enumerate(QUANTITY_ORDER, start=1):
                if key in condensed:
                    val = float(condensed[key][row])
                    item = QTableWidgetItem(f"{val:.4f}")
                else:
                    item = QTableWidgetItem("—")
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(row, col_idx, item)

        # Sum row
        sum_label = QTableWidgetItem("Sum")
        font = sum_label.font()
        font.setBold(True)
        sum_label.setFont(font)
        self.table.setItem(n_atoms, 0, sum_label)
        for col_idx, key in enumerate(QUANTITY_ORDER, start=1):
            if key in condensed:
                total = float(sum(condensed[key]))
                item = QTableWidgetItem(f"{total:.4f}")
            else:
                item = QTableWidgetItem("—")
            item.setFont(font)
            item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(n_atoms, col_idx, item)

    def _update_status_summary(self, integrals, shape=None):
        parts = []
        if shape is not None:
            parts.append(f"Grid {shape[0]}×{shape[1]}×{shape[2]}")
        parts.append("Integrals over all space (atomic grids)")
        labels = {"f_plus": "∫f⁺", "f_minus": "∫f⁻", "f_zero": "∫f⁰", "dual": "∫Δf"}
        for key in QUANTITY_ORDER:
            if key in integrals:
                parts.append(f"{labels[key]} = {integrals[key]:.4f}")
        metadata = {} if self.grid is None else self.grid.metadata
        sums = metadata.get("cartesian_integrals", {})
        off = [
            f"{_SHORT_LABELS[key]} {sums[key]:.2f}"
            for key in QUANTITY_ORDER
            if key in sums
            and key in integrals
            and abs(sums[key] - integrals[key]) > _GRID_SUM_SHOWN
        ]
        if off:
            parts.append(f"Sums over the 3D grid and in its cubes: {', '.join(off)}")
        outside = metadata.get("outside", {})
        cut = [
            f"{100 * outside[key]:.0f} % of {_SHORT_LABELS[key]}"
            for key in ("f_plus", "f_minus")
            if outside.get(key, 0.0) >= _OUTSIDE_SHOWN
        ]
        if cut:
            parts.append(
                f"Outside the grid: {', '.join(cut)}; enlarge the margin to include it"
            )
        elif off:
            parts.append("Use a smaller grid spacing for better sums")
        self.status.setText(" | ".join(parts))

    def export_cube(self):
        if self._exporting:
            return
        if self._worker is not None:
            self.status.setText(
                "Export blocked: a calculation is running. "
                "Wait for it to finish to export."
            )
            return
        if self.grid is None or self._cube_blocked():
            if self._cube_blocked():
                self.status.setText(
                    "Export blocked: shown results are stale or belong to "
                    "another molecule. Recalculate to export."
                )
            return
        qty = self.settings["quantity"]
        if qty not in self.grid.fields:
            return
        grid = self.grid
        wfn_n = self.wfns["wfn_n"]
        self._exporting = True
        try:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export Gaussian Cube File",
                os.path.join(self._last_dir, f"fukui_{qty}.cube"),
                "Gaussian Cube Files (*.cube *.cub);;All Files (*)",
            )
            if not path:
                return
            if (
                self._worker is not None
                or self._cube_blocked()
                or self.grid is not grid
                or qty not in grid.fields
            ):
                self.status.setText(
                    "Export cancelled: results changed while the file dialog was open."
                )
                return
            try:
                write_cube(
                    path,
                    wfn_n,
                    grid,
                    qty,
                    plugin_version=PLUGIN_VERSION,
                )
            except OSError as exc:
                QMessageBox.critical(
                    self, PLUGIN_NAME, f"Could not write cube file: {exc}"
                )
        finally:
            self._exporting = False

    def export_csv(self):
        if self._exporting:
            return
        if self._worker is not None:
            self.status.setText(
                "Export blocked: a calculation is running. "
                "Wait for it to finish to export."
            )
            return
        if self._table_blocked():
            self.status.setText(
                "Export blocked: shown results are stale or belong to "
                "another molecule. Recalculate to export."
            )
            return
        if self.grid is not None:
            symbols = self.grid.symbols
            condensed = self.grid.condensed
            integrals = self.grid.integrals
        elif (
            self._restored_condensed is not None and self._restored_symbols is not None
        ):
            symbols = self._restored_symbols
            condensed = self._restored_condensed
            integrals = self._restored_integrals
        else:
            return

        grid = self.grid
        restored = self._restored_condensed
        paths_snapshot = dict(self.paths)
        self._exporting = True
        try:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export Condensed Fukui Indices",
                os.path.join(self._last_dir, "fukui_condensed.csv"),
                "CSV Files (*.csv);;All Files (*)",
            )
            if not path:
                return
            if (
                self._worker is not None
                or self._table_blocked()
                or self.grid is not grid
                or self._restored_condensed is not restored
            ):
                self.status.setText(
                    "Export cancelled: results changed while the file dialog was open."
                )
                return
            text = format_condensed_csv(
                symbols,
                condensed,
                integrals,
                plugin_version=PLUGIN_VERSION,
                paths=paths_snapshot,
                warnings=self._result_warnings(),
            )
            try:
                with open(path, "w", encoding="utf-8", newline="") as handle:
                    handle.write(text)
            except OSError as exc:
                QMessageBox.critical(self, PLUGIN_NAME, f"Could not write CSV: {exc}")
        finally:
            self._exporting = False

    # -- 3D view & host redraw tracking -----------------------------------

    def host_has_redrawn(self):
        """Whether a surface of this window is missing or was replaced.

        The actors of others do not count: two analyzers would redraw each other.
        """
        plotter = self.context.plotter
        if plotter is None:
            return False
        return any(
            plotter.actors.get(name) is not actor
            for name, actor in self._overlay_actors.items()
        )

    def is_shown(self):
        current = self.context.current_molecule
        return (
            self._molecule is not None
            and self._other_file is None
            and current is not None
            and same_geometry(self._molecule, current)
        )

    def clear_overlay(self):
        self._overlay_actors = {}
        try:
            plotter = self.context.plotter
            if plotter is None:
                return
            for name in _ACTORS:
                plotter.remove_actor(name, render=False)
            plotter.render()
        except (RuntimeError, AttributeError) as exc:
            _LOG.debug("Fukui Function Analyzer: clearing 3D overlay skipped: %s", exc)

    def draw(self, *_args):
        """Draw the positive and negative isosurface lobes for the selected quantity."""
        self._note_host_file()
        self._update_warnings()
        plotter = self.context.plotter
        if self.grid is None or plotter is None:
            return
        self.clear_overlay()
        if not self.is_shown():
            return
        if self._moved or self._host_other:
            was_other = self._host_other
            self._moved = False
            self._host_other = False
            if was_other:
                self._update_buttons()
            self._restore_current_status()

        qty = self.settings["quantity"]
        if qty not in self.grid.fields:
            label = settings.QUANTITIES.get(qty, qty)
            self.status.setText(
                f"{label} is not available for the currently loaded wavefunctions."
            )
            return
        pos_mesh, neg_mesh = isosurface_meshes(
            self.grid,
            qty,
            isovalue=self.settings["isovalue"],
            smooth=self.settings["smooth"],
        )
        opacity = self.settings["opacity"]
        if pos_mesh is not None:
            plotter.add_mesh(
                pos_mesh,
                name="fukui_pos",
                color=self.settings["color_positive"],
                opacity=opacity,
                smooth_shading=True,
                pickable=False,
                reset_camera=False,
                render=False,
            )
            if "fukui_pos" in plotter.actors:
                self._overlay_actors["fukui_pos"] = plotter.actors["fukui_pos"]
        if neg_mesh is not None:
            plotter.add_mesh(
                neg_mesh,
                name="fukui_neg",
                color=self.settings["color_negative"],
                opacity=opacity,
                smooth_shading=True,
                pickable=False,
                reset_camera=False,
                render=False,
            )
            if "fukui_neg" in plotter.actors:
                self._overlay_actors["fukui_neg"] = plotter.actors["fukui_neg"]
        self.soft_check.apply()
        plotter.render()

    def follow_host(self):
        """Restore the 3D isosurface overlay if the host redrew the molecule."""
        try:
            if self.context.plotter is None or self._molecule is None:
                return
            redrawn = self.host_has_redrawn()
            before = self._other_file
            self._note_host_file()
            shown = self.is_shown()
            if shown:
                if not redrawn and not self._moved and not self._host_other:
                    return
                was_other = self._host_other
                was_moved = self._moved
                self._host_other = False
                self._moved = False
                if was_other:
                    self._update_buttons()
                if was_other or was_moved:
                    self._restore_current_status()
                if self.grid is not None:
                    self.draw()
                return
            current = self.context.current_molecule
            if (
                self._other_file is None
                and current is not None
                and same_atoms(self._molecule, current)
            ):
                if not redrawn and self._moved and not self._host_other:
                    return
                was_other = self._host_other
                self._host_other = False
                self._moved = True
                if was_other:
                    self._update_buttons()
                self.status.setText(
                    "The atoms moved from the wavefunction geometry; overlay hidden."
                )
                self.clear_overlay()
                return
            # Different molecule loaded in host. Keep the results (a
            # restored table may be the only copy) but block export until
            # the wavefunction molecule is shown again or recalculated;
            # deleting them here would also erase them from the project
            # on the next save.
            if not self._host_other or self._other_file != before:
                self._host_other = True
                self._moved = False
                self.clear_overlay()
                self._update_buttons()
                self.status.setText(self._other_message())
        except (RuntimeError, AttributeError) as exc:
            self.timer.stop()
            _LOG.warning("Fukui Function Analyzer: following 3D view failed: %s", exc)

    # -- project save / restore -------------------------------------------

    def state_for_project(self):
        """Return a JSON-serializable dict for MoleditPy project save."""
        if not self.isVisible() or not self.paths["wfn_n"]:
            return {}
        if self._unread_state is not None:
            return copy.deepcopy(self._unread_state)
        state = {
            "version": PLUGIN_VERSION,
            "wfn_n": self.paths["wfn_n"],
            "wfn_plus": self.paths["wfn_plus"],
            "wfn_minus": self.paths["wfn_minus"],
            "settings": dict(self.settings),
        }
        if self.grid is not None:
            summary = self.grid.to_summary_dict()
            state["symbols"] = summary["symbols"]
            state["condensed"] = summary["condensed"]
            state["integrals"] = summary["integrals"]
        elif self._restored_condensed is not None:
            state["symbols"] = self._restored_symbols
            state["condensed"] = self._restored_condensed
            state["integrals"] = self._restored_integrals
        if "condensed" in state and self._result_params is not None:
            # The parameters the saved results were computed with, which
            # may differ from the current settings when they are stale;
            # saving only the settings would make them look fresh again
            # after a restore.
            state["result_params"] = {
                "spacing": self._result_params[0],
                "margin": self._result_params[1],
            }
        if "condensed" in state and self._result_digests:
            state["result_files"] = dict(self._result_digests)
        return state

    def restore(self, paths, state):
        """Restore saved paths, settings, and condensed Fukui table from a project."""
        self._restoring = True
        try:
            self._restore(paths, state)
        finally:
            self._restoring = False

    def _take_settings(self, values):
        """Use the settings of a project or result file, but not as new defaults."""
        self.settings = settings.sanitize(values)
        controls = (
            self.spacing_spin,
            self.margin_spin,
            self.isovalue_spin,
            self.opacity_spin,
            self.smooth_check,
            self.quantity_combo,
        )
        for widget in controls:
            widget.blockSignals(True)
        try:
            self.spacing_spin.setValue(self.settings["spacing"])
            self.margin_spin.setValue(self.settings["margin"])
            self.isovalue_spin.setValue(self.settings["isovalue"])
            self.opacity_spin.setValue(self.settings["opacity"])
            self.smooth_check.setChecked(self.settings["smooth"])
            idx = self.quantity_combo.findData(self.settings["quantity"])
            if idx >= 0:
                self.quantity_combo.setCurrentIndex(idx)
        finally:
            for widget in controls:
                widget.blockSignals(False)
        self._refresh_color_buttons()

    def _restore(self, paths, state):
        self._stop_worker()
        self.timer.stop()
        self._molecule = None
        self._host_other = False
        self._unread_state = None
        for slot in ("wfn_n", "wfn_plus", "wfn_minus"):
            self.wfns[slot] = None
            self.paths[slot] = ""
            self._digests.pop(slot, None)
            optional = slot in self.clear_buttons
            self.file_labels[slot].setText(
                "Not loaded" + (" (optional)" if optional else "")
            )
            if optional:
                self.clear_buttons[slot].setEnabled(False)
        self._invalidate_results()

        if isinstance(state.get("settings"), dict):
            self._take_settings(state["settings"])

        load_failed = False
        names = {path for path in paths.values() if path}
        if (
            len(names) == 1
            and is_result_file(min(names))
            and os.path.isfile(min(names))
        ):
            load_failed = not self.load_saved(
                min(names), show_molecule=False, use_settings=False
            )
            paths = {}
        for slot in ("wfn_n", "wfn_plus", "wfn_minus"):
            p = paths.get(slot)
            if p and os.path.isfile(p):
                if not self.load_file(slot, p, show_molecule=False):
                    load_failed = True
            elif p:
                self.paths[slot] = p
                self.file_labels[slot].setText(
                    f"{shortened(ntpath.basename(p))} (not found)"
                )

        if (
            self.grid is None
            and isinstance(state.get("condensed"), dict)
            and isinstance(state.get("symbols"), list)
        ):
            symbols = [str(s) for s in state["symbols"]]
            n_atoms = len(symbols)
            valid_condensed = {}
            for key in QUANTITY_ORDER:
                vals = state["condensed"].get(key)
                if isinstance(vals, list) and len(vals) == n_atoms:
                    try:
                        numbers = [float(v) for v in vals]
                    except (TypeError, ValueError):
                        continue
                    if all(math.isfinite(v) for v in numbers):
                        valid_condensed[key] = numbers
            loaded_symbols = (
                list(self.wfns["wfn_n"].symbols)
                if self.wfns["wfn_n"] is not None
                else None
            )
            # Projects saved before result_params existed carry no key;
            # their results are taken to match the saved settings.  A
            # present but malformed value drops the table instead of
            # silently treating possibly stale results as fresh.
            if "result_params" in state:
                result_params = parse_result_params(state["result_params"])
            else:
                result_params = (
                    self.settings["spacing"],
                    self.settings["margin"],
                )
            # Projects saved before result_files existed carry no key either.
            result_files = state.get("result_files", {})
            files_ok = isinstance(result_files, dict) and all(
                isinstance(digest, str) for digest in result_files.values()
            )
            if (
                valid_condensed
                and result_params is not None
                and files_ok
                and not load_failed
                and loaded_symbols in (None, symbols)
            ):
                self._restored_symbols = symbols
                self._restored_condensed = valid_condensed
                raw_integrals = state.get("integrals")
                self._restored_integrals = {}
                if isinstance(raw_integrals, dict):
                    for k, v in raw_integrals.items():
                        if k not in valid_condensed:
                            continue
                        try:
                            number = float(v)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(number):
                            self._restored_integrals[k] = number
                self._result_params = result_params
                self._result_digests = {
                    slot: result_files[slot]
                    for slot in self.paths
                    if slot in result_files
                }
                self._populate_table(
                    self._restored_symbols,
                    self._restored_condensed,
                )
                self._restore_current_status()
                self._update_warnings()

        if load_failed:
            # Saving the project again must not lose the entry.
            for slot, path in paths.items():
                self.paths[slot] = self.paths[slot] or path
            self._unread_state = copy.deepcopy(state)
        self._accept_host_file()

        # The project keeps its own molecule; the files may hold another one.
        if self._molecule is not None:
            self._compare_with_host()
            if self._host_other or self._moved:
                self._restore_current_status()
        self._update_buttons()

    # -- lifecycle --------------------------------------------------------

    def closeEvent(self, event):
        self._leave()
        super().closeEvent(event)

    def reject(self):
        self._leave()
        super().reject()

    def _stop_worker(self):
        worker, self._worker = self._worker, None
        if worker is not None:
            for sig in (
                worker.progress,
                worker.succeeded,
                worker.failed,
                worker.finished,
            ):
                try:
                    sig.disconnect()
                except RuntimeError:
                    pass
            worker.requestInterruption()
            if worker.wait(_STOP_WAIT_MS):
                worker.deleteLater()
            else:
                # Its result is ignored; Qt deletes it in this thread at the end.
                worker.setParent(None)
                _abandoned_workers[:] = [
                    w for w in _abandoned_workers if not _finished(w)
                ]
                _abandoned_workers.append(worker)
                worker.finished.connect(worker.deleteLater)
                if worker.isFinished():
                    worker.deleteLater()
        self._close_progress()

    def _leave(self):
        self.timer.stop()
        self.save_settings()
        self._stop_worker()
        self.soft_check.reset()
        try:
            self.clear_overlay()
        except (RuntimeError, AttributeError) as exc:
            _LOG.warning("Fukui Function Analyzer: removing 3D overlay failed: %s", exc)
