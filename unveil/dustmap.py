"""Dust maps (no GUI): one per camera and photo size, kept in the data folder
(dust_maps.json). A map lists where sensor dust sits; Develop and Batch Develop
lift those shadows in every photo from that camera when "Remove sensor dust"
is on. Build a map from photos with plenty of plain sky or a white wall, shot
at small apertures (f/11 and smaller), where dust shows best; the more photos
and the more different the scenes, the better (scene detail averages away,
dust stays put)."""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np

from . import core
from .core import C, F, H

FILE = "dust_maps.json"
MIN_PHOTOS = 3


def _path():
    return core.data_dir() / FILE


def load():
    try:
        d = json.loads(_path().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and isinstance(d.get("maps"), list) else {"maps": []}
    except Exception:
        return {"maps": []}


def save(d):
    p = _path()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
    tmp.replace(p)


def camera_model(path):
    """'NIKON D90' (EXIF Make + Model) or '' - TIFF-based RAW/TIFF files and JPEGs."""
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
            if head[:2] in (b"II", b"MM"):
                bo = "<" if head[:2] == b"II" else ">"
                fh.seek(struct.unpack(bo + "I", head[4:8])[0])
                n = struct.unpack(bo + "H", fh.read(2))[0]
                ents = fh.read(12 * min(n, 500))
                vals = {}
                for k in range(min(n, 500)):
                    tag, typ, cnt = struct.unpack(bo + "HHI", ents[12 * k:12 * k + 8])
                    if tag in (0x010F, 0x0110) and typ == 2:
                        if cnt <= 4:
                            s = ents[12 * k + 8:12 * k + 8 + cnt]
                        else:
                            off = struct.unpack(bo + "I", ents[12 * k + 8:12 * k + 12])[0]
                            pos = fh.tell()
                            fh.seek(off)
                            s = fh.read(min(cnt, 64))
                            fh.seek(pos)
                        vals[tag] = s.split(b"\0")[0].decode("ascii", "ignore").strip()
                return _join(vals.get(0x010F, ""), vals.get(0x0110, ""))
        from PIL import Image
        with Image.open(path) as im:
            ex = im.getexif()
            return _join(str(ex.get(0x010F, "") or ""), str(ex.get(0x0110, "") or ""))
    except Exception:
        return ""


def _join(make, model):
    make, model = make.strip(), model.strip()
    if make and model.upper().startswith(make.split()[0].upper()):
        return model
    return f"{make} {model}".strip()


def orientation(path):
    """EXIF orientation of a photo file (RAW or not), 1 if unknown."""
    p = Path(path)
    return F.raw_orientation(p) if H.is_raw(p) else C.exif_orientation(p)


def _sensor_size(w, h, o):
    return (h, w) if int(o or 1) in (5, 6, 7, 8) else (w, h)


def find_map(w, h, o=1, model="", maps=None):
    """The best map for a photo of this size: same size (a few pixels' difference
    allowed) and, if known, the same camera. None if there isn't one."""
    import ir_retouch as R
    maps = load()["maps"] if maps is None else maps
    sw, sh = _sensor_size(w, h, o)
    best = None
    for m in maps:
        if not m.get("size") or not m.get("spots"):
            continue
        W, H_ = m["size"]
        p = R.place(0, 0, (W, H_), sw, sh)
        if p is None:
            continue
        score = abs(sw - W) + abs(sh - H_) + (0 if not model or not m.get("camera") or m["camera"] == model else 10 ** 6)
        if best is None or score < best[0]:
            best = (score, m)
    return best[1] if best and best[0] < 10 ** 6 else None


def spots_for(img, path=None, o=None, model=None):
    """Dust spots to remove from this upright developed photo: [(x, y, r, strength)]."""
    import ir_retouch as R
    h, w = img.shape[:2]
    if o is None:
        o = orientation(path) if path else 1
    if model is None:
        model = camera_model(path) if path else ""
    maps = load()["maps"]
    m = find_map(w, h, o, model, maps)
    if m is not None:
        return R.dust_spots_for(m, w, h, o)
    if h > w and int(o or 1) == 1:
        # an upright portrait photo that lost its orientation tag (e.g. a cleaned
        # TIFF): the sensor was turned one way or the other - see which way the
        # map's dust actually shows
        m = find_map(w, h, 6, model, maps)
        if m is None:
            return []
        best = None
        f = C.to_float(img) if img.dtype != np.float32 else img
        for oo in (6, 8):
            sp = R.dust_spots_for(m, w, h, oo)
            tot = 0.0
            for x, y, r, a in sp[:12]:
                tot += R.dust(np.array(f[max(0, int(y - 3 * r)):int(y + 3 * r) + 1,
                                         max(0, int(x - 3 * r)):int(x + 3 * r) + 1]),
                              min(x, 3 * r), min(y, 3 * r), r)
            if best is None or tot > best[0]:
                best = (tot, sp)
        return best[1] if best and best[0] > 0.01 else []
    return []


def describe(m):
    if not m:
        return ""
    W, H_ = m["size"]
    return (f"{m.get('camera') or 'camera'} {W} x {H_}: {len(m['spots'])} dust spots from "
            f"{m['photos']} photos ({m.get('made', '')[:10]})")


def build(paths, hotpixel_map=None, progress=None, stop=None):
    """Make (or replace) maps from these photos, grouped by camera and size.
    progress(i, n, name). Returns [(map or None, note)] per group."""
    import ir_retouch as R
    groups = {}
    n = len(paths)
    for i, path in enumerate(paths):
        if stop is not None and stop.is_set():
            break
        path = Path(path)
        if progress:
            progress(i, n, path.name)
        try:
            img, _ = C.load_photo(path, hotpixel_map)
        except Exception as e:
            core.alog(f"Dust map: couldn't load {path}: {e}", "warning")
            continue
        o = orientation(path)
        h, w = img.shape[:2]
        sw, sh = _sensor_size(w, h, o)
        model = camera_model(path)
        key = None
        for k, g in groups.items():
            if k[0] == model and R.place(0, 0, g["b"].size, sw, sh) is not None and abs(sw / g["b"].size[0] - 1) < 0.04:
                key = k
                break
        if key is None:
            key = (model, sw, sh)
            groups[key] = {"b": R.DustMapBuilder(), "files": []}
        if groups[key]["b"].add(img, o):
            groups[key]["files"].append(path.name)
    if progress:
        progress(n, n, "")
    out = []
    d = load()
    for (model, sw, sh), g in groups.items():
        b = g["b"]
        if b.photos < MIN_PHOTOS:
            out.append((None, f"{model or 'camera'} {sw} x {sh}: only {b.photos} photo(s) - "
                              f"a dust map needs at least {MIN_PHOTOS}"))
            continue
        res = b.result()
        m = {"camera": model, "size": res["size"], "photos": res["photos"], "spots": res["spots"],
             "made": time.strftime("%Y-%m-%d %H:%M"), "files": g["files"][:500]}
        d["maps"] = [x for x in d["maps"] if not (x.get("camera", "") == model and x.get("size") == res["size"])]
        d["maps"].append(m)
        out.append((m, describe(m)))
        core.alog(f"Dust map: {describe(m)}")
    save(d)
    return out


def remove(m):
    d = load()
    d["maps"] = [x for x in d["maps"] if not (x.get("camera") == m.get("camera") and x.get("size") == m.get("size"))]
    save(d)
