"""Plugin entry points and metadata for the Fukui Function Analyzer plugin."""

import logging
import ntpath
import os

PLUGIN_NAME = "Fukui Function Analyzer"
PLUGIN_VERSION = "0.1.8"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Fukui function (f+, f-, f0) and dual descriptor (Delta f) analysis from "
    "wavefunction files (.wfn, .wfx): evaluates real-space finite-difference "
    "reactivity descriptors on a 3D grid, renders dual-sign isosurfaces in the "
    "3D view, and computes Becke-condensed atomic Fukui indices."
)
PLUGIN_CATEGORY = "Analysis"
PLUGIN_TAGS = ["Analysis", "DFT", "Wavefunction"]
PLUGIN_DEPENDENCIES = []
PLUGIN_OPTIONAL_DEPENDENCIES = []
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_SUPPORTED_PYTHON_VERSION = ">=3.9"
PLUGIN_LICENSE = "LGPL-3.0-or-later"

WINDOW_ID = "fukui_analyzer"
_LOG = logging.getLogger(__name__)


def _current_wfn_file(context):
    """Return the host's current file path if it is an existing .wfn/.wfx file."""
    get_file = getattr(context, "get_current_file", None)
    path = get_file() if callable(get_file) else None
    if (
        isinstance(path, str)
        and os.path.splitext(path)[1].lower() in (".wfn", ".wfx")
        and os.path.isfile(path)
    ):
        return path
    return None


def _open_window(context, auto_load=False):
    """Show the window, reusing an open one.

    With *auto_load*, the file that MoleditPy shows is loaded as N into an empty
    window. Into a window with files it is only offered, as it may be the anion or
    the cation of the set.
    """
    from .gui import FukuiDialog, discard

    window = context.get_window(WINDOW_ID)
    try:
        visible = window is not None and window.isVisible()
    except RuntimeError:
        window = None
        visible = False
    if not visible:
        old, window = window, FukuiDialog(context, context.get_main_window())
        context.register_window(WINDOW_ID, window)
        if old is not None:
            discard(old)
    window.show()
    window.raise_()
    window.activateWindow()
    current = _current_wfn_file(context) if auto_load else None
    if current and not window.has_file(current):
        if any(window.paths.values()):
            window.offer_file(current)
        else:
            window.load_file("wfn_n", current)
    return window


def _find_file(path, project):
    """Return a file of the name of *path* beside *project*, else *path*, or None.

    The one beside the project comes first, so that a copied project uses its copies.
    """
    if not isinstance(path, str) or not path:
        return None
    beside = os.path.join(os.path.dirname(project or ""), ntpath.basename(path))
    for candidate in (beside if project else "", path):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def initialize(context):
    """Register the menu entry, project save/load handlers, and reset handler."""

    unread = {}  # entry of the open project whose N file was not found

    def handle_reset():
        window = context.get_window(WINDOW_ID)
        try:
            unread.clear()
            if window is not None and not window.opening:
                window.close()
        except RuntimeError as exc:
            _LOG.warning(
                "Fukui Function Analyzer: closing the window on reset failed: %s", exc
            )

    def save_state():
        window = context.get_window(WINDOW_ID)
        try:
            state = window.state_for_project() if window is not None else {}
        except RuntimeError:
            state = {}
        return state or dict(unread)

    def load_state(state):
        if not isinstance(state, dict) or not state.get("wfn_n"):
            return
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, lambda: reopen(state))

    def reopen(state):
        project_file = context.get_current_file()
        paths = {}
        for key in ("wfn_n", "wfn_plus", "wfn_minus"):
            raw = state.get(key)
            if isinstance(raw, str) and raw:
                paths[key] = _find_file(raw, project_file) or raw
        if not paths.get("wfn_n"):
            return
        if state.get("condensed") is None and not os.path.isfile(paths["wfn_n"]):
            unread.update(state)  # saving the project again must not lose it
            context.show_status_message(
                "Fukui Function Analyzer: "
                f"{ntpath.basename(paths['wfn_n'])} was not found."
            )
            return
        _open_window(context).restore(paths, state)

    context.register_save_handler(save_state)
    context.register_load_handler(load_state)
    context.register_document_reset_handler(handle_reset)
    context.add_menu_action(
        "Analysis/Wavefunction/Fukui Function Analyzer...",
        lambda: _open_window(context, auto_load=True),
    )
