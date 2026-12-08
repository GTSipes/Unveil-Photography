"""Lens correction for Unveil (no GUI): the lensfun database (as shipped with
darktable, or any lensfun 'version_1' folder) read directly from its XML files,
plus flat-field maps for infrared hotspots.

  * distortion (ptlens / poly3 / poly5), transverse chromatic aberration (linear /
    poly3) and vignetting (pa), interpolated over focal length, aperture and distance
    the way lensfun does, for any camera and crop factor
  * flat field: a smooth brightness map measured from photos of an evenly lit target
    with the same lens / filter - removes IR hotspots and vignetting together

Coordinates follow lensfun: distortion and TCA radius 1 = half the short side of the
calibration sensor (3:2 unless the lens says otherwise); vignetting radius 1 = the
calibration sensor's corner. Profiles describe visible light: in infrared, distortion
holds, colour fringing (TCA) usually doesn't, and vignetting is close but a flat
field from your own IR shots is better.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

FULL_FRAME_HALF_DIAG = 21.6333       # mm


# ================================================================ database
def _num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _norm(s):
    """Lower-case words and numbers for name matching ('F4L' == 'F4 L' == 'f/4 l')."""
    s = (s or "").lower().replace("f/", "f ").replace("ƒ", "f")
    return re.findall(r"\d+(?:\.\d+)?|[a-z]+", s)


_MAKER_WORDS = {"nikon", "corporation", "canon", "inc", "sony", "fujifilm", "olympus", "imaging", "corp",
                "panasonic", "pentax", "ricoh", "company", "ltd", "co", "leica", "camera", "ag"}


def _cam_key(make, model):
    return "".join(t for t in _norm(f"{make} {model}") if t not in _MAKER_WORDS)


class LensDB:
    """Every camera and lens in the lensfun XML files of the given folders (later folders
    override earlier ones with the same names, like lensfun's own updates)."""

    def __init__(self, folders=()):
        self.cameras, self.lenses, self.mounts = [], [], {}
        self.folders = []
        for d in folders:
            d = Path(d)
            if d.is_dir() and any(d.glob("*.xml")):
                self.folders.append(str(d))
                for f in sorted(d.glob("*.xml")):
                    try:
                        self._load(f)
                    except ET.ParseError:
                        continue
        seen = {}
        for ln in self.lenses:                       # later definitions win
            seen[(ln["maker"].lower(), ln["model"].lower())] = ln
        self.lenses = list(seen.values())

    def __bool__(self):
        return bool(self.lenses)

    def _load(self, f):
        root = ET.parse(f).getroot()
        for m in root.findall("mount"):
            name = m.findtext("name")
            if name:
                self.mounts.setdefault(name, set()).update(c.text for c in m.findall("compat") if c.text)
        for c in root.findall("camera"):
            models = [x.text for x in c.findall("model") if x.text]
            self.cameras.append({"maker": c.findtext("maker") or "", "models": models,
                                 "mount": c.findtext("mount") or "", "crop": _num(c.findtext("cropfactor"), 1.0)})
        for ln in root.findall("lens"):
            models = [x.text for x in ln.findall("model") if x.text]
            if not models:
                continue
            calib = ln.find("calibration")
            entry = {"maker": ln.findtext("maker") or "", "model": models[0], "names": models,
                     "mounts": [x.text for x in ln.findall("mount") if x.text],
                     "crop": _num(ln.findtext("cropfactor"), 1.0),
                     "aspect": _num(ln.findtext("aspect-ratio"), 1.5) or 1.5,
                     "dist": [], "tca": [], "vig": []}
            ar = ln.findtext("aspect-ratio")
            if ar and ":" in ar:
                a, b = ar.split(":")
                entry["aspect"] = _num(a, 3) / max(_num(b, 2), 1e-6)
            if calib is not None:
                for d in calib.findall("distortion"):
                    entry["dist"].append({k: _num(v, v) for k, v in d.attrib.items()})
                for d in calib.findall("tca"):
                    entry["tca"].append({k: _num(v, v) for k, v in d.attrib.items()})
                for d in calib.findall("vignetting"):
                    entry["vig"].append({k: _num(v, v) for k, v in d.attrib.items()})
            self.lenses.append(entry)

    # ---- cameras
    def find_camera(self, make, model):
        key = _cam_key(make, model)
        if not key:
            return None
        for c in self.cameras:
            for m in c["models"]:
                if _cam_key(c["maker"], m) == key:
                    return c
        return None

    def compatible_mounts(self, mount):
        out = {mount} if mount else set()
        out |= self.mounts.get(mount, set())
        return out

    # ---- lenses
    def find_lenses(self, meta, camera=None, limit=12):
        """Lenses that fit the photo, best first: by the lens name in the EXIF, otherwise by
        its focal length and aperture range (older Nikons only record that)."""
        mounts = self.compatible_mounts(camera["mount"]) if camera else set()
        cands = [ln for ln in self.lenses if ln["dist"] or ln["vig"] or ln["tca"]]
        if mounts:
            fit = [ln for ln in cands if set(ln["mounts"]) & mounts]
            if fit:
                cands = fit
        name = (meta or {}).get("lens") or ""
        rng = (meta or {}).get("lens_range")
        focal = (meta or {}).get("focal")
        scored = []
        nt = _norm(name)
        nums_n = {t for t in nt if t[0].isdigit()}
        for ln in cands:
            best = 0.0
            for nm in ln["names"]:
                lt = _norm(nm)
                nums_l = {t for t in lt if t[0].isdigit()}
                s = 0.0
                if nt:
                    if nums_n and nums_n <= nums_l | {"0"}:
                        s = 2.0 + len(set(nt) & set(lt)) / max(len(set(nt) | set(lt)), 1)
                    elif nums_n & nums_l:
                        s = 0.5 * len(set(nt) & set(lt)) / max(len(set(nt) | set(lt)), 1)
                if rng and len(rng) == 4:
                    want = {_fmt(rng[0]), _fmt(rng[1]), _fmt(rng[2]), _fmt(rng[3])}
                    if want <= nums_l | {"0"}:
                        s = max(s, 1.5 + (0.2 if "vr" in lt else 0))
                    elif {_fmt(rng[0]), _fmt(rng[1])} <= nums_l:
                        s = max(s, 1.0)
                best = max(best, s)
            if best <= 0 and not nt and not rng and focal:
                fr = _focal_range(ln)
                if fr and fr[0] - 0.5 <= focal <= fr[1] + 0.5:
                    best = 0.1
            if best > 0:
                scored.append((best, ln))
        scored.sort(key=lambda t: -t[0])
        return [ln for _, ln in scored[:limit]]

    def lens(self, model):
        m = (model or "").lower()
        for ln in self.lenses:
            if ln["model"].lower() == m or any(n.lower() == m for n in ln["names"]):
                return ln
        return None

    def lenses_for(self, camera=None):
        """Every lens with corrections that fits this camera's mount (or all), by name."""
        mounts = self.compatible_mounts(camera["mount"]) if camera else set()
        out = [ln for ln in self.lenses if (ln["dist"] or ln["vig"] or ln["tca"]) and
               (not mounts or set(ln["mounts"]) & mounts)]
        return sorted(out, key=lambda ln: (ln["maker"].lower(), ln["model"].lower()))


def _fmt(x):
    x = float(x)
    return str(int(x)) if abs(x - round(x)) < 1e-6 else ("%g" % x)


def _focal_range(ln):
    fs = [e.get("focal") for e in ln["dist"] + ln["tca"] + ln["vig"] if isinstance(e.get("focal"), float)]
    return (min(fs), max(fs)) if fs else None


# ================================================================ interpolation
def _interp_focal(entries, focal, keys):
    """Coefficients at `focal`, interpolated between the nearest calibrated focal lengths
    (same model), or None."""
    es = [e for e in entries if isinstance(e.get("focal"), float)]
    if not es:
        return None
    model = es[0].get("model")
    es = sorted([e for e in es if e.get("model") == model], key=lambda e: e["focal"])
    if focal is None:
        focal = es[0]["focal"]
    lo = [e for e in es if e["focal"] <= focal]
    hi = [e for e in es if e["focal"] >= focal]
    a = lo[-1] if lo else es[0]
    b = hi[0] if hi else es[-1]
    if a is b or b["focal"] == a["focal"]:
        t = 0.0
    else:
        t = (focal - a["focal"]) / (b["focal"] - a["focal"])
    out = {"model": model}
    for k in keys:
        va, vb = _num(a.get(k), None), _num(b.get(k), None)
        if va is None and vb is None:
            continue
        va = va if va is not None else vb
        vb = vb if vb is not None else va
        out[k] = va + (vb - va) * t
    return out


def _vignetting(entries, focal, fnumber, distance):
    """k1, k2, k3 at (focal, f-number, distance): nearest calibrated distance, then
    interpolated over aperture (in stops) and focal length."""
    es = [e for e in entries if e.get("model") == "pa" and isinstance(e.get("focal"), float)]
    if not es:
        return None
    dists = sorted({e.get("distance", 1000.0) for e in es})
    d = distance if distance else 1000.0
    dd = min(dists, key=lambda x: abs(math.log(max(x, 0.01)) - math.log(max(d, 0.01))))
    es = [e for e in es if e.get("distance", 1000.0) == dd]
    focals = sorted({e["focal"] for e in es})
    f = focal if focal else focals[0]

    def at_focal(fl):
        rows = sorted([e for e in es if e["focal"] == fl], key=lambda e: e.get("aperture", 0))
        n = fnumber if fnumber else rows[0].get("aperture", 4)
        lo = [e for e in rows if e.get("aperture", 0) <= n]
        hi = [e for e in rows if e.get("aperture", 0) >= n]
        a = lo[-1] if lo else rows[0]
        b = hi[0] if hi else rows[-1]
        if a is b or a.get("aperture") == b.get("aperture"):
            t = 0.0
        else:
            la, lb = math.log2(a["aperture"]), math.log2(b["aperture"])
            t = (math.log2(n) - la) / (lb - la)
        return [a[k] + (b[k] - a[k]) * t for k in ("k1", "k2", "k3")]
    lo = [x for x in focals if x <= f]
    hi = [x for x in focals if x >= f]
    fa = lo[-1] if lo else focals[0]
    fb = hi[0] if hi else focals[-1]
    ka, kb = at_focal(fa), at_focal(fb)
    t = 0.0 if fb == fa else (f - fa) / (fb - fa)
    return [x + (y - x) * t for x, y in zip(ka, kb)]


# ================================================================ correction
class Correction:
    """Lens corrections for one photo (lens, camera crop factor, focal length, aperture,
    distance), applied to images of any size."""

    def __init__(self, lens, cam_crop=None, focal=None, fnumber=None, distance=None,
                 distortion=True, tca=False, vignetting=True, autoscale=True):
        self.lens = lens
        self.cal_crop = lens.get("crop") or 1.0
        self.cam_crop = cam_crop or self.cal_crop
        self.aspect = lens.get("aspect") or 1.5
        self.focal, self.fnumber = focal, fnumber
        self.dist = _interp_focal(lens["dist"], focal, ("a", "b", "c", "k1", "k2")) if distortion else None
        self.tca = _interp_focal(lens["tca"], focal, ("kr", "kb", "vr", "vb", "cr", "cb", "br", "bb")) if tca else None
        self.vig = _vignetting(lens["vig"], focal, fnumber, distance) if vignetting else None
        self.autoscale = autoscale

    def describe(self):
        bits = []
        if self.dist:
            bits.append("distortion")
        if self.tca:
            bits.append("colour fringing")
        if self.vig:
            bits.append("vignetting")
        return ", ".join(bits) or "nothing to correct"

    def key(self):
        return (self.lens["model"], self.cam_crop, self.focal, self.fnumber, bool(self.dist), bool(self.tca),
                bool(self.vig), self.autoscale)

    # --- radii (lensfun units) for pixel distances on a w x h photo
    def _units(self, w, h):
        half_diag_px = 0.5 * math.hypot(w, h)
        mm_per_px = FULL_FRAME_HALF_DIAG / self.cam_crop / half_diag_px
        cal_half_diag = FULL_FRAME_HALF_DIAG / self.cal_crop
        unit_d = cal_half_diag / math.sqrt(1 + self.aspect ** 2)     # half short side of the calibration sensor
        return mm_per_px / unit_d, mm_per_px / cal_half_diag          # px -> distortion units, vignetting units

    def _rd(self, ru):
        d = self.dist
        if not d:
            return ru
        m = d["model"]
        if m == "ptlens":
            a, b, c = d.get("a", 0), d.get("b", 0), d.get("c", 0)
            return ru * (a * ru ** 3 + b * ru ** 2 + c * ru + 1 - a - b - c)
        if m == "poly3":
            k1 = d.get("k1", 0)
            return ru * (1 - k1 + k1 * ru ** 2)
        if m == "poly5":
            k1, k2 = d.get("k1", 0), d.get("k2", 0)
            return ru * (1 + k1 * ru ** 2 + k2 * ru ** 4)
        return ru

    def _tca(self, r, ch):
        t = self.tca
        if not t or ch == 1:
            return r
        if t["model"] == "linear":
            k = t.get("kr" if ch == 0 else "kb", 1.0)
            return r * k
        if t["model"] == "poly3":
            v = t.get("vr" if ch == 0 else "vb", 1.0)
            c = t.get("cr" if ch == 0 else "cb", 0.0)
            b = t.get("br" if ch == 0 else "bb", 0.0)
            return r * (b * r * r + c * r + v)
        return r

    def has_geometry(self):
        return bool(self.dist or self.tca)

    def scale_for(self, w, h):
        """Zoom so the corrected photo has no empty edges (1 = none needed)."""
        if not self.has_geometry() or not self.autoscale:
            return 1.0
        ud, _ = self._units(w, h)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        t = np.linspace(0, 1, 64)
        border = np.concatenate([np.stack([t * (w - 1), np.zeros_like(t)], 1),
                                 np.stack([t * (w - 1), np.full_like(t, h - 1)], 1),
                                 np.stack([np.zeros_like(t), t * (h - 1)], 1),
                                 np.stack([np.full_like(t, w - 1), t * (h - 1)], 1)])
        dx, dy = border[:, 0] - cx, border[:, 1] - cy
        ru = np.hypot(dx, dy) * ud

        def inside(k):
            r = ru * k
            for ch in ((0, 1, 2) if self.tca else (1,)):
                rd = self._tca(self._rd(r), ch)
                f = np.where(ru > 0, rd / np.maximum(ru, 1e-12), k)
                sx, sy = cx + dx * f, cy + dy * f
                if np.any(sx < -0.5) or np.any(sy < -0.5) or np.any(sx > w - 0.5) or np.any(sy > h - 0.5):
                    return False
            return True
        lo, hi = 0.5, 1.0
        if inside(1.0):
            return 1.0
        for _ in range(30):
            mid = (lo + hi) / 2
            if inside(mid):
                lo = mid
            else:
                hi = mid
        return lo

    def maps(self, w, h, band=512):
        """Per channel (x, y) source positions (float32) for every corrected pixel,
        computed in row bands to keep memory low on big photos."""
        ud, _ = self._units(w, h)
        k = self.scale_for(w, h)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        chans = (0, 1, 2) if self.tca else (None,)
        out = [(np.empty((h, w), np.float32), np.empty((h, w), np.float32)) for _ in chans]
        dx = ((np.arange(w, dtype=np.float32) - cx) * k)[None, :]
        for y0 in range(0, h, band):
            y1 = min(h, y0 + band)
            dy = ((np.arange(y0, y1, dtype=np.float32) - cy) * k)[:, None]
            ru = np.sqrt(dx * dx + dy * dy) * ud
            safe = np.maximum(ru, 1e-12)
            rd0 = self._rd(ru)
            for (mx, my), ch in zip(out, chans):
                rd = rd0 if ch is None else self._tca(rd0, ch)
                f = np.where(ru > 0, rd / safe, 1.0)
                mx[y0:y1] = cx + dx * f
                my[y0:y1] = cy + dy * f
        return out

    def vignetting_gain(self, w, h):
        """Brightness the lens lost at each pixel (multiply in linear light to undo), or None."""
        if not self.vig:
            return None
        _, uv = self._units(w, h)
        s = 4
        gw, gh = max(2, w // s), max(2, h // s)
        yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
        r = np.hypot((xx + 0.5) * w / gw - 0.5 - (w - 1) / 2, (yy + 0.5) * h / gh - 0.5 - (h - 1) / 2) * uv
        k1, k2, k3 = self.vig
        r2 = r * r
        c = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        g = 1.0 / np.clip(c, 0.05, None)
        return cv2.resize(g.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    def apply(self, img):
        """Corrected copy of an RGB image (uint8 / uint16 / float, gamma-encoded)."""
        h, w = img.shape[:2]
        out = img
        g = self.vignetting_gain(w, h)
        if g is not None:
            out = _gain_linear(out, g)
        if self.has_geometry():
            maps = self.maps(w, h)
            if len(maps) == 1:
                mx, my = maps[0]
                out = cv2.remap(out, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            else:
                chans = [cv2.remap(np.ascontiguousarray(out[..., c]), mx, my, cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE) for c, (mx, my) in enumerate(maps)]
                out = np.dstack(chans)
        return out

    def map_point(self, x, y, w, h):
        """Where a point of the original photo lands on the corrected one (for dust/spots)."""
        if not self.has_geometry():
            return x, y
        ud, _ = self._units(w, h)
        k = self.scale_for(w, h)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        rd_target = math.hypot(x - cx, y - cy) * ud
        if rd_target < 1e-9:
            return x, y
        lo, hi = 0.0, rd_target * 2 + 1          # ru such that rd(ru) == rd_target (monotone)
        for _ in range(50):
            mid = (lo + hi) / 2
            if self._rd(mid) < rd_target:
                lo = mid
            else:
                hi = mid
        ru = (lo + hi) / 2
        f = ru / rd_target / k
        return cx + (x - cx) * f, cy + (y - cy) * f


def _gain_linear(img, g):
    """Multiply an image by a per-pixel gain in linear light (it is stored gamma-encoded)."""
    import ir_color as C
    dt = img.dtype
    f = C.to_float(img)
    lin = C.to_linear(np.clip(f, 0, 1)) * g[..., None]
    out = C.to_gamma(np.clip(lin, 0, 1))
    if dt == np.uint16:
        return (out * 65535 + 0.5).astype(np.uint16)
    if dt == np.uint8:
        return (out * 255 + 0.5).astype(np.uint8)
    return out.astype(np.float32)


# ================================================================ flat field (IR hotspots)
FLAT_SIZE = 96          # long side of the stored map


def flat_from(images):
    """A flat-field map (small, per channel, 1.0 in the middle) from photos of an
    evenly lit target: each is blurred heavily and normalised, then the median taken."""
    import ir_color as C
    maps = []
    for img in images:
        f = C.to_linear(np.clip(C.to_float(img), 0, 1))
        h, w = f.shape[:2]
        s = FLAT_SIZE / max(h, w)
        small = cv2.resize(f, (max(2, int(round(w * s))), max(2, int(round(h * s)))), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), max(1.0, 0.04 * FLAT_SIZE))
        hh, ww = small.shape[:2]
        c = small[hh // 2 - max(1, hh // 10):hh // 2 + max(1, hh // 10) + 1,
                  ww // 2 - max(1, ww // 10):ww // 2 + max(1, ww // 10) + 1].reshape(-1, 3).mean(0)
        maps.append(small / np.maximum(c, 1e-6))
    if not maps:
        return None
    shape = maps[0].shape
    maps = [m if m.shape == shape else cv2.resize(m, shape[1::-1], interpolation=cv2.INTER_LINEAR) for m in maps]
    return np.median(np.stack(maps), axis=0).astype(np.float32)


def apply_flat(img, flat, strength=1.0):
    """Divide out a flat-field map (any image size of the same shape; strength 0..1)."""
    if flat is None:
        return img
    h, w = img.shape[:2]
    fh, fw = flat.shape[:2]
    if (fw >= fh) != (w >= h):                         # map made the other way round
        flat = np.ascontiguousarray(np.rot90(flat))
    g = 1.0 / np.clip(cv2.resize(flat, (w, h), interpolation=cv2.INTER_CUBIC), 0.05, None)
    if strength < 1:
        g = 1 + (g - 1) * float(strength)
    import ir_color as C
    dt = img.dtype
    f = C.to_float(img)
    lin = C.to_linear(np.clip(f, 0, 1)) * g
    res = C.to_gamma(np.clip(lin, 0, 1))
    if dt == np.uint16:
        return (res * 65535 + 0.5).astype(np.uint16)
    if dt == np.uint8:
        return (res * 255 + 0.5).astype(np.uint8)
    return res.astype(np.float32)
