"""Camera profiles for Develop (no GUI): where the lens database and noise profiles
are, which lens a photo was taken with, its flat field, and its noise model.

  * lensfun database: Unveil's own folder (<data>/lensfun, for added or updated XML
    files), darktable's copy (found from Settings > darktable-cli, e.g.
    C:/Program Files/darktable/share/lensfun/version_1), $LENSFUN_DB, and the usual
    Linux places. Covers 600+ lenses and 240+ cameras, e.g. Nikon D90 + 18-200 VR,
    Canon EOS R6 Mark II + RF lenses.
  * noise profiles: darktable's noiseprofiles.json (400+ cameras, every ISO).
  * flat fields: <data>/flatfields/<name>.npz, made from your own photos.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np

from . import core
from .core import C, H

_DB = None
_DB_KEY = None
_META = {}


def darktable_share():
    """darktable's 'share' folder (next to its bin folder), or None."""
    try:
        from .settings_tab import find_tool
        cli = find_tool("darktable_cli")
    except Exception:
        cli = ""
    cands = []
    if cli:
        cands.append(Path(cli).resolve().parent.parent / "share")
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", "")):
        if base:
            cands.append(Path(base) / "darktable" / "share")
    cands += [Path("/usr/share"), Path("/usr/local/share"), Path("/app/share"),
              Path("/opt/darktable/share")]
    for c in cands:
        if (c / "darktable" / "noiseprofiles.json").is_file() or (c / "lensfun").is_dir():
            return c
    return None


def lensfun_dirs():
    out = [core.data_dir() / "lensfun"]
    sh = darktable_share()
    if sh:
        out += [sh / "lensfun" / "version_1", sh / "lensfun" / "version_2"]
    env = os.environ.get("LENSFUN_DB")
    if env:
        out.append(Path(env))
    out += [Path("/usr/share/lensfun/version_1"), Path("/usr/local/share/lensfun/version_1"),
            Path.home() / ".local" / "share" / "lensfun" / "updates" / "version_1"]
    seen, res = set(), []
    for d in out:
        k = str(d).lower()
        if k not in seen and d.is_dir():
            seen.add(k)
            res.append(d)
    # Unveil's own folder last, so files put there override darktable's
    res.sort(key=lambda d: str(d).lower() == str(core.data_dir() / "lensfun").lower())
    return res


def db():
    """The lens database (cached; reloaded when the folders change)."""
    global _DB, _DB_KEY
    import ir_lens as L
    dirs = lensfun_dirs()
    key = tuple(str(d) for d in dirs)
    if _DB is None or key != _DB_KEY:
        _DB = L.LensDB(dirs)
        _DB_KEY = key
    return _DB


def noise_profiles():
    import ir_noise as N
    sh = darktable_share()
    for f in ([core.data_dir() / "noiseprofiles.json"] + ([sh / "darktable" / "noiseprofiles.json"] if sh else [])):
        if f.is_file():
            p = N.load_profiles(f)
            if p:
                return p
    return {}


def status():
    """One line for Settings / Develop: what's available on this computer."""
    d = db()
    np_ = noise_profiles()
    bits = [f"lens database: {len(d.lenses)} lenses, {len(d.cameras)} cameras" if d else "no lens database found"]
    bits.append(f"noise profiles: {len(np_)} cameras" if np_ else "no darktable noise profiles found")
    return "; ".join(bits)


# ================================================================ photo metadata
def meta_for(path):
    """Camera, ISO, lens... of a photo (cached). A cleaned copy without EXIF (TIFF from
    the Clean tab) borrows it from its cleaned DNG twin."""
    import ir_meta as M
    path = Path(path)
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        key = (str(path), 0)
    if key in _META:
        return _META[key]
    m = M.read(path)
    if not m.get("camera"):
        for sib in (path.with_suffix(".dng"), path.with_suffix(".DNG")):
            if sib.is_file() and sib != path:
                m2 = M.read(sib)
                if m2.get("camera"):
                    m = m2
                    break
    _META[key] = m
    return m


# ================================================================ lens
def lens_choices(meta):
    """(camera entry or None, [lens entries that fit, best guess first])."""
    d = db()
    if not d:
        return None, []
    cam = d.find_camera(meta.get("make"), meta.get("model"))
    return cam, d.find_lenses(meta, cam)


def correction(params, meta, flat_on=False):
    """The ir_lens.Correction for a photo with these settings, or None (with a reason)."""
    import ir_lens as L
    p = params or {}
    if not p.get("lens_on"):
        return None, ""
    d = db()
    if not d:
        return None, "no lens database (install darktable, or put lensfun XML files in the data folder's lensfun folder)"
    cam, cands = lens_choices(meta)
    name = p.get("lens_name") or ""
    lens = d.lens(name) if name else (cands[0] if cands else None)
    if lens is None:
        return None, f"lens not found ({meta.get('lens') or 'not recorded'}) - pick it from the list"
    crop = cam["crop"] if cam else None
    if not crop and meta.get("focal") and meta.get("focal35"):
        crop = float(meta["focal35"]) / float(meta["focal"])
    corr = L.Correction(lens, crop, meta.get("focal"), meta.get("fnumber"), meta.get("focus_distance"),
                        distortion=bool(p.get("lens_dist", True)), tca=bool(p.get("lens_tca", False)),
                        vignetting=bool(p.get("lens_vig", True)) and not flat_on)
    return corr, f"{lens['model']} at {meta.get('focal') or '?'} mm f/{meta.get('fnumber') or '?'}: {corr.describe()}"


# ================================================================ flat fields
def flat_dir():
    d = core.data_dir() / "flatfields"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _slug(name):
    return re.sub(r"[^A-Za-z0-9 _.-]+", "_", name).strip() or "flat"


def flats():
    """[(name, info)] of the saved flat fields."""
    out = []
    for f in sorted(flat_dir().glob("*.npz")):
        try:
            with np.load(f, allow_pickle=False) as z:
                info = json.loads(str(z["info"]))
            out.append((info.get("name", f.stem), info))
        except Exception:
            continue
    return out


def load_flat(name):
    if not name:
        return None
    f = flat_dir() / (_slug(name) + ".npz")
    try:
        with np.load(f, allow_pickle=False) as z:
            return np.array(z["map"], np.float32)
    except Exception:
        return None


def make_flat(name, paths, hotpixel_map=None, progress=None):
    """Make a flat field from photos of an evenly lit target (same lens, filter, focal
    length and aperture as the photos it's for). Returns its info."""
    import ir_lens as L
    imgs, metas = [], []
    for i, p in enumerate(paths):
        if progress:
            progress(i, len(paths), Path(p).name)
        img, _ = C.load_photo(p, hotpixel_map)
        imgs.append(img)
        metas.append(meta_for(p))
    fmap = L.flat_from(imgs)
    if fmap is None:
        raise ValueError("no photos could be read")
    m = metas[0] if metas else {}
    corner = float(np.mean([fmap[0, 0].mean(), fmap[0, -1].mean(), fmap[-1, 0].mean(), fmap[-1, -1].mean()]))
    info = {"name": name, "camera": m.get("camera"), "lens": m.get("lens") or "", "focal": m.get("focal"),
            "fnumber": m.get("fnumber"), "photos": len(imgs), "made": time.strftime("%Y-%m-%d %H:%M"),
            "corner": round(corner, 3), "size": [int(imgs[0].shape[1]), int(imgs[0].shape[0])]}
    f = flat_dir() / (_slug(name) + ".npz")
    tmp = f.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, map=fmap, info=json.dumps(info))
    os.replace(tmp, f)
    core.alog(f"Flat field '{name}' from {len(imgs)} photos: corners at {corner:.2f} of the centre")
    return info


def delete_flat(name):
    try:
        (flat_dir() / (_slug(name) + ".npz")).unlink()
    except OSError:
        pass


# ================================================================ noise
def noise_model(work, meta):
    """The noise model for a prepared photo: measured on it, shaped by the camera's
    darktable profile at its ISO when there is one."""
    import ir_noise as N
    prior = None
    if meta and meta.get("iso"):
        prior = N.profile_for(noise_profiles(), meta.get("make"), meta.get("model"), meta.get("iso"))
    try:
        meas = N.measure(work)
    except Exception:
        meas = None
    return N.fit(meas, prior)


def prepare_extras(params, meta, base_shape=None):
    """What C.prepare needs beyond the settings: lens correction, flat field, focal length."""
    flat = load_flat(params.get("flat")) if params.get("flat") else None
    corr, note = correction(params, meta, flat_on=flat is not None)
    return {"lens": corr, "flat": flat, "focal35": focal35(meta), "lens_note": note}


def focal35(meta):
    """35 mm equivalent focal length: from the EXIF, or focal length x the camera's crop factor."""
    meta = meta or {}
    if meta.get("focal35"):
        return float(meta["focal35"])
    if meta.get("focal"):
        d = db()
        cam = d.find_camera(meta.get("make"), meta.get("model")) if d else None
        if cam and cam.get("crop"):
            return float(meta["focal"]) * float(cam["crop"])
    return None
