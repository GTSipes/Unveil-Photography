"""Noise profiles for Unveil (no GUI).

How noisy a photo is depends on the camera, the ISO and the brightness (bright
areas have more noise in absolute terms - photon noise - but less relative to the
signal). Unveil describes this per colour channel with the standard sensor model,
in linear light:   variance(x) = A * x + B.

  * measure(img): the photo's own noise, measured where it is smooth (sky, walls,
    out-of-focus areas) at every brightness level - works for any camera, also
    JPEGs, TIFFs and videos
  * darktable's noise profiles (noiseprofiles.json: 300+ cameras, every ISO; e.g.
    Nikon D90, Canon EOS R6 Mark II) give the shape of that curve for the photo's
    camera and ISO; the measurement sets its scale (white balance, colour matrix and
    exposure change it), and fills in brightness levels the photo has no smooth
    areas for
  * sigma(model, y): the expected noise (gamma-encoded units) at brightness y, which
    noise reduction uses so its strength means "this many times the noise", the same
    for every camera and ISO
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

BINS = 24
_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
_SIG_FROM_MEDIAN = 1.0 / (0.6745 * 6.0)          # Immerkaer: |conv| of Gaussian noise ~ 6 sigma


def _gamma_tools():
    import ir_color as C
    return C


def measure(img, tiles=96, tile=96, seed=0):
    """Noise of a photo at each brightness: {"x": linear bin centres, "var": [3][BINS]
    linear variances (nan where unknown), "n": [3][BINS] sample counts}."""
    C = _gamma_tools()
    f = C.to_float(img)
    h, w = f.shape[:2]
    rng = np.random.default_rng(seed)
    t = min(tile, h // 2, w // 2)
    if t < 16:
        return None
    ys = rng.integers(0, h - t, tiles)
    xs = rng.integers(0, w - t, tiles)
    edges = np.linspace(0, 1, BINS + 1)
    per = [[[] for _ in range(BINS)] for _ in range(3)]
    for y, x in zip(ys, xs):
        patch = f[y:y + t, x:x + t]
        for c in range(3):
            p = np.ascontiguousarray(patch[..., c])
            r = np.abs(cv2.filter2D(p, -1, _K, borderType=cv2.BORDER_REFLECT))[2:-2, 2:-2]
            m = cv2.blur(p, (5, 5))[2:-2, 2:-2]
            gx = cv2.Sobel(cv2.GaussianBlur(p, (0, 0), 1.5), cv2.CV_32F, 1, 0)[2:-2, 2:-2]
            gy = cv2.Sobel(cv2.GaussianBlur(p, (0, 0), 1.5), cv2.CV_32F, 0, 1)[2:-2, 2:-2]
            g = np.hypot(gx, gy)
            idx = np.clip(np.digitize(m, edges) - 1, 0, BINS - 1)
            for b in np.unique(idx):
                sel = idx == b
                if sel.sum() < 64:
                    continue
                gs, rs = g[sel], r[sel]
                keep = gs <= np.percentile(gs, 50)            # the smoothest half: noise, not detail
                if keep.sum() < 32:
                    continue
                s = float(np.median(rs[keep])) * _SIG_FROM_MEDIAN
                if 0.0 < float(np.mean(m[sel])) < 0.985:
                    per[c][b].append(s)
    centres = (edges[:-1] + edges[1:]) / 2
    lin = C.to_linear(centres.astype(np.float32)).astype(np.float64)
    dg = _dgamma(lin)
    var = np.full((3, BINS), np.nan)
    n = np.zeros((3, BINS), int)
    for c in range(3):
        for b in range(BINS):
            v = per[c][b]
            if len(v) >= 3:
                sg = float(np.percentile(v, 30))                # textured tiles only add, so take a low value
                var[c, b] = (sg / max(dg[b], 1e-6)) ** 2         # gamma -> linear
                n[c, b] = len(v)
    return {"x": lin.tolist(), "var": var.tolist(), "n": n.tolist()}


def _dgamma(x):
    """Slope of the BT.709 curve (d gamma / d linear) at linear x."""
    x = np.asarray(x, np.float64)
    return np.where(x < 0.018, 4.5, 1.099 * 0.45 * np.power(np.maximum(x, 0.018), -0.55))


def fit(meas, prior=None):
    """The model {"A": [3], "B": [3], "source": ...} from a measurement, using a
    camera profile's shape (prior = (a[3], b[3])) where the measurement is thin."""
    if meas is None:
        if prior is None:
            return None
        a, b = prior
        return {"A": list(map(float, a)), "B": [max(float(v), 0.0) for v in b], "source": "profile (unscaled)"}
    x = np.asarray(meas["x"])
    var = np.asarray(meas["var"])
    n = np.asarray(meas["n"])
    A, B, src = [], [], "measured"
    for c in range(3):
        ok = np.isfinite(var[c]) & (n[c] >= 3)
        if prior is not None and ok.sum() >= 1:
            # profile shape, scaled to this photo: var = s*(a x + g b) - one scale + the profile's ratio
            a, b = float(prior[0][c]), max(float(prior[1][c]), 0.0)
            model = a * x[ok] + b
            s = float(np.median(var[c][ok] / np.maximum(model, 1e-12)))
            if ok.sum() >= 4:                                   # enough levels: free fit, profile as a tie-breaker
                Ac, Bc = _wls(x[ok], var[c][ok], n[c][ok])
                if Ac > 0:
                    A.append(Ac)
                    B.append(Bc)
                    src = "measured + camera profile"
                    continue
            A.append(s * a)
            B.append(s * b)
            src = "camera profile, scaled to this photo"
        elif ok.sum() >= 2:
            Ac, Bc = _wls(x[ok], var[c][ok], n[c][ok])
            A.append(max(Ac, 0.0))
            B.append(max(Bc, 0.0))
        elif ok.sum() == 1:
            A.append(0.0)
            B.append(float(var[c][ok][0]))
        else:
            return None if prior is None else fit(None, prior)
    return {"A": A, "B": B, "source": src}


def _wls(x, v, n):
    """Least squares v = A x + B, weighted by sample count, B >= 0, A >= 0."""
    wgt = np.sqrt(np.maximum(n, 1)) / np.maximum(v, 1e-12)
    M = np.stack([x, np.ones_like(x)], 1) * wgt[:, None]
    sol, *_ = np.linalg.lstsq(M, v * wgt, rcond=None)
    A, B = float(sol[0]), float(sol[1])
    if B < 0:
        A = float(np.sum(wgt ** 2 * x * v) / max(np.sum(wgt ** 2 * x * x), 1e-12))
        B = 0.0
    if A < 0:
        A, B = 0.0, float(np.average(v, weights=wgt ** 2))
    return A, B


def sigma(model, y, channel):
    """Noise (standard deviation, gamma-encoded units) at gamma-encoded brightness y."""
    C = _gamma_tools()
    x = C.to_linear(np.clip(y, 0, 1)).astype(np.float32)
    var = model["A"][channel] * x + model["B"][channel]
    return (np.sqrt(np.maximum(var, 0)) * _dgamma(x)).astype(np.float32)


def sigma_table(model, n=256):
    """sigma(y) per channel on a table (fast lookups while rendering)."""
    y = np.linspace(0, 1, n, dtype=np.float32)
    return np.stack([sigma(model, y, c) for c in range(3)])


# ================================================================ darktable's profiles
_CACHE = {}


def load_profiles(path):
    """darktable's noiseprofiles.json -> {camera key: [(iso, a[3], b[3])...]}."""
    path = Path(path)
    if str(path) in _CACHE:
        return _CACHE[str(path)]
    out = {}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        for mk in d.get("noiseprofiles", []):
            for m in mk.get("models", []):
                key = camera_key(mk.get("maker", ""), m.get("model", ""))
                rows = [(float(p["iso"]), p["a"], p["b"]) for p in m.get("profiles", []) if "iso" in p]
                if rows:
                    out[key] = sorted(rows, key=lambda r: r[0])
    except Exception:
        out = {}
    _CACHE[str(path)] = out
    return out


_MAKERS = {"nikon", "corporation", "canon", "inc", "sony", "fujifilm", "olympus", "imaging", "corp", "panasonic",
           "pentax", "ricoh", "company", "ltd", "co", "leica", "camera", "ag", "eos"}


def camera_key(make, model):
    import re
    s = f"{make} {model}".lower().replace("mark ii", "m2").replace("mark iii", "m3").replace("mark iv", "m4")
    s = s.replace("mkii", "m2").replace("mark2", "m2")
    return "".join(t for t in re.findall(r"[a-z]+|\d+", s) if t not in _MAKERS)


def profile_for(profiles, make, model, iso):
    """(a[3], b[3]) for this camera at this ISO (interpolated in log ISO), or None."""
    rows = profiles.get(camera_key(make, model)) if profiles else None
    if not rows or not iso:
        return None
    iso = float(iso)
    lo = [r for r in rows if r[0] <= iso]
    hi = [r for r in rows if r[0] >= iso]
    a = lo[-1] if lo else rows[0]
    b = hi[0] if hi else rows[-1]
    if a[0] == b[0]:
        return list(a[1]), list(a[2])
    t = (math.log(iso) - math.log(a[0])) / (math.log(b[0]) - math.log(a[0]))
    return ([x + (y - x) * t for x, y in zip(a[1], b[1])], [x + (y - x) * t for x, y in zip(a[2], b[2])])
