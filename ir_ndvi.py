"""NDVI plant-health maps (no GUI).

NDVI = (NIR - visible) / (NIR + visible), per pixel. Healthy leaves reflect most
near-infrared and absorb the visible light they use for photosynthesis, so they
score high (0.3-0.9); soil, rock, wood, dry grass score near 0; water below 0.

One photo is enough with a two-band filter on a full-spectrum camera:
  - Blue + IR filter (Kolari "NDVI Blue IR", LifePixel "Super Blue", Public Lab
    Infragram blue): the red pixels record NIR, the blue pixels visible blue.
  - Red + IR dual-band filter (e.g. 660 / 850nm): the blue pixels record NIR only,
    the red pixels red + NIR (so red - blue is the visible red).
White balance on a grey card or white paper first (in camera or Pick neutral), so the
two bands are weighed alike. Camera NDVI isn't calibrated reflectance: compare
plants within one photo, or between photos shot with the same settings.
"""
from __future__ import annotations

import numpy as np

import ir_color as C

# colour scales: (value 0-1 along the scale, (r, g, b))
SCALES = {
    # the usual agriculture scale: water blue-grey, bare ground brown, sparse yellow, dense dark green
    "classic": [(0.00, (0.20, 0.25, 0.45)), (0.40, (0.55, 0.45, 0.35)), (0.50, (0.75, 0.62, 0.40)),
                (0.60, (0.93, 0.85, 0.35)), (0.72, (0.55, 0.80, 0.30)), (0.85, (0.15, 0.60, 0.15)),
                (1.00, (0.02, 0.32, 0.06))],
    # Public Lab's Infragram "Fastie" scale: low grey to white, then blue, green, yellow, red for high
    "fastie": [(0.00, (0.0, 0.0, 0.0)), (0.40, (1.0, 1.0, 1.0)), (0.50, (0.0, 0.0, 1.0)),
               (0.62, (0.0, 1.0, 1.0)), (0.72, (0.0, 1.0, 0.0)), (0.82, (1.0, 1.0, 0.0)),
               (0.92, (1.0, 0.0, 0.0)), (1.00, (1.0, 0.0, 1.0))],
    # heat: black, purple, red, orange, yellow, white
    "heat": [(0.00, (0.0, 0.0, 0.02)), (0.25, (0.25, 0.04, 0.45)), (0.50, (0.75, 0.15, 0.35)),
             (0.75, (0.98, 0.55, 0.08)), (0.90, (0.98, 0.88, 0.25)), (1.00, (1.0, 1.0, 0.9))],
    "grey": [(0.0, (0.0, 0.0, 0.0)), (1.0, (1.0, 1.0, 1.0))],
}
SCALE_NAMES = {"classic": "brown to green (agriculture)", "fastie": "Fastie (Public Lab Infragram)",
               "heat": "heat (black to white)", "grey": "black and white"}


def _lut(scale, n=1024):
    pts = SCALES.get(scale, SCALES["classic"])
    xs = np.array([p[0] for p in pts], np.float32)
    cs = np.array([p[1] for p in pts], np.float32)
    t = np.linspace(0, 1, n, dtype=np.float32)
    return np.stack([np.interp(t, xs, cs[:, c]) for c in range(3)], 1).astype(np.float32)


def ndvi(img, mode="blue", ir_in_blue=0.0):
    """NDVI from a display-gamma RGB photo (0-1), worked in linear light: -1..1."""
    x = C.to_linear(np.clip(np.asarray(img, np.float32), 0, 1)).astype(np.float32)
    r, b = x[..., 0], x[..., 2]
    if mode == "red":                                  # red + IR dual band: blue = NIR, red = red + NIR
        nir = b
        vis = np.maximum(r - b, 0)
    else:                                              # blue + IR: red = NIR, blue = blue (+ some NIR)
        nir = r
        vis = np.maximum(b - float(ir_in_blue) * r, 0)
    s = nir + vis
    v = np.where(s > 1e-4, (nir - vis) / np.maximum(s, 1e-4), 0.0)
    return np.clip(v, -1, 1).astype(np.float32)


def stats(img, mode="blue", ir_in_blue=0.0, auto=True, lo=-0.2, hi=0.9):
    """The NDVI range shown across the colour scale: fixed, or (auto) the photo's own
    2nd-99th percentile so the differences inside this photo show best."""
    if not auto:
        return {"lo": float(lo), "hi": float(hi)}
    x = C.to_linear(np.clip(np.asarray(img, np.float32), 0, 1))
    v = ndvi(img, mode, ir_in_blue)
    lit = x.max(2) > 0.01                             # ignore black shadows (no information)
    vals = v[lit] if lit.sum() > 100 else v.ravel()
    a, b = np.percentile(vals, (2, 99))
    if b - a < 0.1:
        a, b = a - 0.05, b + 0.05
    return {"lo": float(a), "hi": float(b)}


def op_ndvi(img, st, mode="blue", ir_in_blue=0.0, scale="classic", overlay=0.0):
    """The NDVI map in colour. overlay > 0 keeps that much of the photo's light and
    shade (detail) under the colours."""
    v = ndvi(img, mode, ir_in_blue)
    t = np.clip((v - st["lo"]) / max(st["hi"] - st["lo"], 1e-3), 0, 1)
    lut = _lut(scale)
    out = lut[(t * (len(lut) - 1) + 0.5).astype(np.int32)]
    if overlay:
        lum = np.clip(np.asarray(img, np.float32), 0, 1).mean(2, keepdims=True)
        shade = 0.35 + 0.9 * lum                      # mid grey photo keeps the colours as they are
        out = out * (1 - float(overlay)) + np.clip(out * shade, 0, 1) * float(overlay)
    return np.clip(out, 0, 1).astype(np.float32)


def legend(scale, lo, hi, width=600, height=60):
    """A colour scale bar with the NDVI values at its ends and middle (float RGB)."""
    import cv2
    lut = _lut(scale, width)
    bar = np.repeat(lut[None], height // 2, 0)
    img = np.full((height, width, 3), 255, np.uint8)
    img[: height // 2] = (bar * 255 + 0.5).astype(np.uint8)
    for frac in (0.0, 0.5, 1.0):
        val = lo + (hi - lo) * frac
        txt = f"{val:+.2f}"
        x = int(frac * (width - 1))
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(img, txt, (min(max(0, x - tw // 2), width - tw), height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (25, 25, 25), 1, cv2.LINE_AA)
    return img.astype(np.float32) / 255


def legends_for(steps, ctx):
    """[(scale, lo, hi)] of the NDVI steps in a recipe, with the range they used."""
    out = []
    stats = (ctx or {}).get("stats") or {}
    for i, st in enumerate(steps or []):
        if st.get("op") == "ndvi" and i in stats:
            out.append((st.get("scale", "classic"), stats[i]["lo"], stats[i]["hi"]))
    return out
