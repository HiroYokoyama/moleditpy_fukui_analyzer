"""Persistent settings for the Fukui Function Analyzer plugin, kept in settings.json.

Folder plugins must use exactly ``settings.json``: the Plugin Installer keeps only
that name when it replaces the folder on an update.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re

_LOG = logging.getLogger(__name__)
SETTINGS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "settings.json"
)

QUANTITIES = {
    "f_plus": "f⁺ (nucleophilic attack)",
    "f_minus": "f⁻ (electrophilic attack)",
    "f_zero": "f⁰ (radical attack)",
    "dual": "Δf (dual descriptor)",
}

DEFAULTS = {
    "spacing": 0.25,
    "margin": 4.0,
    "quantity": "dual",
    "isovalue": 0.005,
    "smooth": True,
    "color_positive": "#2166ac",
    "color_negative": "#b2182b",
    "opacity": 0.70,
}

LIMITS = {
    "spacing": (0.05, 1.0),
    "margin": (1.0, 12.0),
    "isovalue": (1e-5, 0.5),
    "opacity": (0.05, 1.0),
}

#: Decimal places shown by the GUI spin boxes; sanitize rounds to these so
#: the stored value never differs from the displayed one.
DECIMALS = {"spacing": 2, "margin": 1, "isovalue": 4, "opacity": 2}

CHOICES = {
    "quantity": QUANTITIES,
}


def sanitize(data):
    """Return defaults updated with valid entries from *data*; numbers are clamped."""
    out = dict(DEFAULTS)
    if not isinstance(data, dict):
        return out
    for key, default in DEFAULTS.items():
        value = data.get(key)
        if isinstance(default, bool):
            if isinstance(value, bool):
                out[key] = value
        elif key in CHOICES:
            if isinstance(value, str) and value in CHOICES[key]:
                out[key] = value
        elif isinstance(default, str):
            if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                out[key] = value.lower()
        elif (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        ):
            low, high = LIMITS[key]
            clamped = min(max(value, low), high)
            # Rounding can push a limit back out of range (the isovalue
            # lower limit 1e-5 rounds to 0.0 at 4 decimals), so clamp again.
            rounded = round(clamped, DECIMALS[key])
            out[key] = type(default)(min(max(rounded, low), high))
    return out


def load_settings():
    """Read settings.json and return a sanitized dict."""
    try:
        with open(SETTINGS_FILE, encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return dict(DEFAULTS)
    except (OSError, ValueError, RecursionError) as exc:
        _LOG.warning(
            "Fukui Function Analyzer: ignoring unreadable %s: %s", SETTINGS_FILE, exc
        )
        return dict(DEFAULTS)
    return sanitize(data)


def save_settings(values):
    """Write *values* atomically to settings.json. Returns whether writing succeeded."""
    temporary = SETTINGS_FILE + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(sanitize(values), handle, indent=2)
        os.replace(temporary, SETTINGS_FILE)
    except OSError as exc:
        _LOG.warning(
            "Fukui Function Analyzer: saving %s failed: %s", SETTINGS_FILE, exc
        )
        try:
            os.remove(temporary)
        except OSError:
            pass
        return False
    return True
