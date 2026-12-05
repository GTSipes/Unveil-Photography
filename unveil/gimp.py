"""GIMP hand-off (no GUI): send photos to GIMP, install the "Send back to Unveil"
GIMP 3 plugin, and pick up the photos it sends back.

Round trip:
  1. Unveil saves the photo with its look as a 16-bit TIFF in <output>/GIMP
     (or sends a cleaned TIFF as it is) and opens it in GIMP.
  2. In GIMP: File > Send back to Unveil. The plugin saves a flattened copy
     next to the file as <name>_gimp.tif (never over the file Unveil sent) and
     adds a line to Unveil's inbox (gimp_inbox.jsonl in the data folder).
  3. Unveil (if it's running - it keeps a heartbeat file) opens the returned
     photo in Develop; if it isn't running the plugin starts it with the photo.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from . import core

INBOX = "gimp_inbox.jsonl"
HEARTBEAT = "unveil_running.json"
PLUGIN_NAME = "unveil_return"


def inbox_path():
    return core.data_dir() / INBOX


def heartbeat():
    """Tell the GIMP plugin Unveil is running (called every few seconds)."""
    try:
        p = core.data_dir() / HEARTBEAT
        p.write_text(json.dumps({"pid": os.getpid(), "time": time.time()}), encoding="utf-8")
    except OSError:
        pass


def clear_heartbeat():
    try:
        (core.data_dir() / HEARTBEAT).unlink()
    except OSError:
        pass


def version(exe):
    """'3.2.8' (or '' if GIMP doesn't answer)."""
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=90,
                             creationflags=0x08000000 if os.name == "nt" else 0).stdout
        m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", out)
        return m.group(0) if m else ""
    except Exception:
        return ""


def config_dirs(ver):
    """GIMP's user folders for this version, most likely first."""
    mm = ".".join(ver.split(".")[:2]) or "3.0"
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "GIMP"
        return [base / mm]
    home = Path.home()
    return [home / ".config" / "GIMP" / mm, home / ".var" / "app" / "org.gimp.GIMP" / "config" / "GIMP" / mm]


def plugin_file(ver):
    return config_dirs(ver)[0] / "plug-ins" / PLUGIN_NAME / f"{PLUGIN_NAME}.py"


def plugin_installed(ver):
    return any((d / "plug-ins" / PLUGIN_NAME / f"{PLUGIN_NAME}.py").is_file() for d in config_dirs(ver))


def launch_command():
    """How the plugin starts Unveil when it isn't running."""
    prog = core.HERE / "Unveil.pyw"
    if os.name == "nt":
        exe = Path(sys.executable)
        pyw = exe.with_name("pythonw.exe")
        return [str(pyw if pyw.exists() else exe), str(prog)]
    from shutil import which
    w = which("unveil")
    return [w] if w else [sys.executable, str(prog)]


def install_plugin(ver):
    """Write the plugin into GIMP's plug-ins folder (GIMP 3 needs it in a folder
    of the same name). Returns its path."""
    code = install_plugin_text()
    f = plugin_file(ver)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(code, encoding="utf-8")
    if os.name != "nt":
        f.chmod(0o755)
    core.alog(f"GIMP: plugin installed at {f}")
    return f


def send(exe, files):
    """Open the files in GIMP (one GIMP window; GIMP reuses a running GIMP)."""
    files = [str(f) for f in files]
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200          # detached, own process group
    else:
        kw["start_new_session"] = True
    subprocess.Popen([exe] + files, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, **kw)
    core.alog(f"GIMP: sent {len(files)} file(s): {', '.join(Path(f).name for f in files[:5])}")


class Inbox:
    """Reads new lines the plugin appended to the inbox."""

    def __init__(self):
        self.path = inbox_path()
        try:
            self.pos = self.path.stat().st_size          # only what arrives from now on
        except OSError:
            self.pos = 0

    def poll(self):
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self.pos:
            self.pos = 0
        if size == self.pos:
            return []
        out = []
        with open(self.path, encoding="utf-8") as fh:
            fh.seek(self.pos)
            for line in fh:
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
            self.pos = fh.tell()
        return out


def refresh_plugin():
    """If the plugin is installed for some GIMP version, rewrite it with this
    Unveil's template and paths (keeps it up to date after Unveil updates)."""
    for f in installed_plugins():
        ver = f.parent.parent.parent.name
        try:
            tpl_ver = install_plugin_text()
            if f.read_text(encoding="utf-8") != tpl_ver:
                f.write_text(tpl_ver, encoding="utf-8")
                core.alog(f"GIMP: plugin for GIMP {ver} updated")
        except OSError:
            continue


def installed_plugins():
    out = []
    for base in config_dirs("3.0")[0].parent, *[d.parent for d in config_dirs("3.0")[1:]]:
        try:
            out += list(base.glob(f"*/plug-ins/{PLUGIN_NAME}/{PLUGIN_NAME}.py"))
        except OSError:
            continue
    return out


def install_plugin_text():
    tpl = (Path(__file__).with_name("gimp_plugin_template.txt")).read_text(encoding="utf-8")
    return (tpl.replace("@@INBOX@@", repr(str(inbox_path())))
               .replace("@@HEARTBEAT@@", repr(str(core.data_dir() / HEARTBEAT)))
               .replace("@@LAUNCH@@", repr(launch_command())))
