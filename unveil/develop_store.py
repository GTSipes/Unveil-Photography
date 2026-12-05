"""Each photo's Develop settings (look, sliders, Photoshop-action steps, RAW
white balance, RAW engine, highlight method), kept in the data folder
(develop/<hash>.json), so a photo opens again the way you left it. Nothing is
written next to the photos. No GUI here."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from . import core


def folder():
    d = core.data_dir() / "develop"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _file(path):
    key = os.path.normcase(os.path.abspath(str(path)))
    return folder() / (hashlib.md5(key.encode("utf-8")).hexdigest()[:20] + ".json")


def exists(path):
    try:
        return _file(path).is_file()
    except OSError:
        return False


def get(path):
    try:
        d = json.loads(_file(path).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and "params" in d else None
    except Exception:
        return None


def put(path, settings):
    d = dict(settings, path=str(path), when=time.strftime("%Y-%m-%d %H:%M:%S"))
    f = _file(path)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    tmp.replace(f)


def forget(path):
    try:
        _file(path).unlink()
    except OSError:
        pass


def same(a, b):
    """Whether two settings snapshots are the same edit."""
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def all_paths():
    """{normalised photo path: settings file} for every remembered photo."""
    out = {}
    for f in folder().glob("*.json"):
        try:
            p = json.loads(f.read_text(encoding="utf-8")).get("path")
        except Exception:
            continue
        if p:
            out[os.path.normcase(os.path.abspath(p))] = f
    return out


def describe(settings):
    """One line: 'Aerochrome film map - Super Color 590nm, RAW: Darktable, saved 2026-12-03 10:12'."""
    if not settings:
        return ""
    bits = [settings.get("look") or settings.get("action_label") or "custom"]
    if settings.get("engine", "").startswith("Darktable"):
        bits.append("RAW: Darktable")
    return ", ".join(bits) + (f" (saved {settings['when'][:16]})" if settings.get("when") else "")


__all__ = ["exists", "get", "put", "forget", "same", "all_paths", "describe", "Path"]
