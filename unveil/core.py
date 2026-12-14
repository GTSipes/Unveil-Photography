"""Shared, GUI-free parts of Unveil.

The image engines are the modules next to this package (ir_hotpixel_fix.py,
ir_color.py, ir_focus.py); the cleaning job logic (settings, queue, Runner) is
in cleaner_logic.py. Settings, queue, looks and models live in the shared data
folder (%APPDATA%\\IR Hotpixel Cleaner). Nothing here imports a GUI toolkit.
"""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

APP_NAME = "Unveil"
VERSION = "1.6.1"
HERE = Path(__file__).resolve().parent.parent          # the program folder
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ir_hotpixel_fix as H  # noqa: E402
import ir_color as C  # noqa: E402
import ir_focus as F  # noqa: E402,F401
import ir_retouch as R  # noqa: E402,F401


from . import cleaner_logic as L  # noqa: E402

# re-exported names used by the tabs
DEFAULTS = L.DEFAULTS
RAW_FORMATS = L.RAW_FORMATS
RAW_WB_CHOICES = L.RAW_WB_CHOICES
LAYOUT_CHOICES = L.LAYOUT_CHOICES
NOISE_PRESETS = L.NOISE_PRESETS
Runner = L.Runner
load_settings = L.load_settings
save_settings = L.save_settings
make_job = L.make_job
job_summary = L.job_summary
check_settings = L.check_settings
alog = L.alog
FRAME_COUNTER = L.FRAME_COUNTER
focus_service = L.focus_service

PHOTO_EXTS = set(C.IMAGE_EXTS) | set(H.RAW_EXTS)
CLEANABLE_EXTS = H.RGB_EXTS | H.RAW_EXTS | H.VIDEO_EXTS


def data_dir():
    """Where settings, queue, looks and models live (shared with the old program)."""
    return H.app_data_dir()


def setup_logging():
    path = L.setup_app_log()
    L.alog(f"{APP_NAME} {VERSION} starting")
    try:
        L.log_environment(load_settings())
    except Exception:
        pass
    return path


# ------------------------------------------------------------------ app state
def state_path():
    return data_dir() / "unveil_state.json"


_STATE = {"data": None, "timer": None}
_STATE_LOCK = threading.Lock()


def load_state():
    """Unveil's window state (sizes, open sections, tool paths). Read from disk
    once, then kept in memory; callers may read but should change it only
    through save_state."""
    with _STATE_LOCK:
        if _STATE["data"] is None:
            try:
                _STATE["data"] = json.loads(state_path().read_text(encoding="utf-8"))
            except Exception:
                _STATE["data"] = {}
        return _STATE["data"]


def save_state(d):
    """Merge d into the state and write it to disk half a second after the last change."""
    load_state()
    with _STATE_LOCK:
        _STATE["data"].update(d)
        if _STATE["timer"] is not None:
            _STATE["timer"].cancel()
        _STATE["timer"] = threading.Timer(0.5, flush_state)
        _STATE["timer"].daemon = True
        _STATE["timer"].start()


def flush_state():
    """Write the state now (also called when the window closes)."""
    with _STATE_LOCK:
        if _STATE["timer"] is not None:
            _STATE["timer"].cancel()
            _STATE["timer"] = None
        data = dict(_STATE["data"] or {})
    if not data:
        return
    try:
        p = state_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(p)
    except Exception:
        pass
