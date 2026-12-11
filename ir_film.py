"""Film looks (no GUI): steps for the colour shifts, grain and halation of film
stocks, used by the "Film -" looks in ir_color.

hue_map   every colour moved to another hue (and its saturation / brightness
          scaled) by a smooth wheel of control points - how LomoChrome Purple and
          Turquoise swap colours. Greys stay grey.
grain     film grain tied to the photo's own pixels (the same grain in the
          preview, a crop and the full-size save), strongest in the midtones.
halation  the red-orange glow film without an anti-halation layer (CineStill)
          gets around bright lights.
"""
from __future__ import annotations

import cv2
import numpy as np


# ------------------------------------------------------------------ hue map
def _wheel(points, idx, default):
    """Smooth periodic table (360 entries, one per input hue) through the control
    points: idx 1 = output hue (interpolated as a shift, the short way round),
    idx 2 / 3 = saturation / brightness factors."""
    if not points:
        return np.full(360, default, np.float32)
    pts = sorted((float(p[0]) % 360, float(p[idx])) for p in points)
    xs = np.array([p[0] for p in pts])
    off = 0.0
    if idx == 1:
        ys = np.array([((v - x + 180) % 360) - 180 for x, v in pts], np.float64)
        # between neighbouring points the OUTPUT hue moves the short way round
        for i in range(1, len(ys)):
            step = (xs[i] - xs[i - 1]) + (ys[i] - ys[i - 1])
            ys[i] -= 360.0 * round(step / 360.0)
        # closing the circle (last point to the first one, a turn on): also the short way
        gap = xs[0] + 360 - xs[-1]
        off = 360.0 * round((ys[-1] - ys[0]) / 360.0)
        while (gap + (ys[0] + off) - ys[-1]) > 180:
            off -= 360.0
        while (gap + (ys[0] + off) - ys[-1]) < -180:
            off += 360.0
    else:
        ys = np.array([v for _, v in pts])
    h = np.arange(360, dtype=np.float64)
    vals = np.interp(h, np.concatenate([xs - 360, xs, xs + 360]), np.concatenate([ys - off, ys, ys + off]))
    k = 15                                              # soften the corners (periodic)
    pad = np.concatenate([vals[-k:] - off, vals, vals[:k] + off])
    sm = np.convolve(pad, np.ones(k) / k, mode="same")[k:-k]
    if idx == 1:
        return ((h + sm) % 360).astype(np.float32)
    return sm.astype(np.float32)


def op_hue_map(img, points, strength=1.0):
    """points: [(hue_in, hue_out, saturation x, brightness x)] in degrees (0 red,
    60 yellow, 120 green, 180 cyan, 240 blue, 300 magenta)."""
    img = np.clip(np.asarray(img, np.float32), 0, 1)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)          # H 0-360, S 0-1, V 0-1
    hue_t = _wheel(points, 1, 0.0)
    sat_t = _wheel(points, 2, 1.0)
    val_t = _wheel(points, 3, 1.0)
    # tables on a 0.25 degree grid: one lookup each instead of per-pixel hue arithmetic
    grid = np.arange(1440, dtype=np.float32) / 4
    gi = (grid.astype(np.int32)) % 360
    shift_t = ((hue_t[gi] - grid + 180) % 360 - 180).astype(np.float32)
    h = hsv[..., 0]
    hi = np.minimum((h * 4).astype(np.int32), 1439)
    s = hsv[..., 1]
    w = np.clip((s - 0.02) * (1 / 0.13), 0, 1)
    if strength != 1.0:
        w *= float(strength)
    out = np.empty_like(hsv)
    hue = h + w * shift_t[hi]
    hue[hue >= 360] -= 360
    hue[hue < 0] += 360
    out[..., 0] = hue
    out[..., 1] = np.minimum(s * (1 + w * (sat_t[gi][hi] - 1)), 1)
    out[..., 2] = np.minimum(hsv[..., 2] * (1 + w * (val_t[gi][hi] - 1)), 1)
    return np.clip(cv2.cvtColor(out, cv2.COLOR_HSV2RGB), 0, 1).astype(np.float32)


# ------------------------------------------------------------------ grain
def _hash(ix, iy, seed):
    """Repeatable noise -1..1 for integer cell coordinates."""
    h = (ix.astype(np.uint32) * np.uint32(73856093)) ^ (iy.astype(np.uint32) * np.uint32(19349663)) ^ \
        np.uint32(seed * 83492791 & 0xFFFFFFFF)
    h ^= h >> np.uint32(13)
    h *= np.uint32(1274126177)
    h ^= h >> np.uint32(16)
    return (h & np.uint32(0xFFFF)).astype(np.float32) / 32767.5 - 1.0


def _noise(shape, ctx, cell, seed):
    """Smooth value noise fixed to full-size photo coordinates (so it doesn't move with
    the preview, a crop or the bands a photo is saved in)."""
    h, w = shape
    sc = float(ctx.get("scale", 1.0))
    ox, oy = ctx.get("origin", (0, 0))
    if cell * sc < 1.0 and sc < 1.0:
        # a zoomed-out preview: several grain cells per pixel, so their smooth shape can't
        # show - one random value per pixel (with the same spread) is 4x quicker
        X, Y = np.meshgrid(np.arange(w, dtype=np.int64) + int(ox), np.arange(h, dtype=np.int64) + int(oy))
        return _hash(X, Y, seed + 101) * np.float32(0.742)
    # full-size photo coordinates of each pixel centre, in grain cells
    xs = ((np.arange(w, dtype=np.float64) + ox + 0.5) / sc) / cell
    ys = ((np.arange(h, dtype=np.float64) + oy + 0.5) / sc) / cell
    x0, y0 = np.floor(xs), np.floor(ys)
    fx, fy = (xs - x0).astype(np.float32), (ys - y0).astype(np.float32)
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    gx0, gy0 = int(x0[0]), int(y0[0])
    nx, ny = int(x0[-1]) - gx0 + 2, int(y0[-1]) - gy0 + 2
    if nx * ny < 0.6 * w * h:
        # fewer grain cells than pixels: hash each cell corner once, then blend rows and columns
        GX, GY = np.meshgrid(np.arange(gx0, gx0 + nx, dtype=np.int64), np.arange(gy0, gy0 + ny, dtype=np.int64))
        lat = _hash(GX, GY, seed)
        iy, ix = y0 - gy0, x0 - gx0
        rows = lat[iy] * (1 - fy)[:, None] + lat[iy + 1] * fy[:, None]          # (h, nx)
        return rows[:, ix] * (1 - fx) + rows[:, ix + 1] * fx
    X0, Y0 = np.meshgrid(x0, y0)
    FX, FY = np.meshgrid(fx, fy)
    a = _hash(X0, Y0, seed)
    b = _hash(X0 + 1, Y0, seed)
    c = _hash(X0, Y0 + 1, seed)
    d = _hash(X0 + 1, Y0 + 1, seed)
    return (a * (1 - FX) + b * FX) * (1 - FY) + (c * (1 - FX) + d * FX) * FY


def op_grain(img, ctx, amount=0.25, size=1.0, color=0.25):
    """Film grain: amount 0-1 (about 0.25 = ISO 400 colour film), size 1 = fine
    35 mm grain on a 12 MP photo. color: share of colour (dye cloud) grain."""
    img = np.clip(np.asarray(img, np.float32), 0, 1)
    fw = float(ctx.get("full_width", img.shape[1]))
    cell = max(1.0, 0.00045 * fw * float(size))        # grain clump size in full-size pixels
    sc = float(ctx.get("scale", 1.0))
    # a preview pixel covering several clumps averages them out
    vis = min(1.0, cell * sc)
    n = _noise(img.shape[:2], ctx, cell, 1) + 0.5 * _noise(img.shape[:2], ctx, cell * 0.5, 2)
    lum = img.mean(2)
    weight = (0.25 + 3.0 * lum * (1 - lum)) * 0.06 * float(amount) * vis
    out = img + (n * weight)[..., None]
    if color:
        for c in range(3):
            out[..., c] += _noise(img.shape[:2], ctx, cell, 10 + c) * weight * 0.6 * float(color)
    return np.clip(out, 0, 1).astype(np.float32)


# ------------------------------------------------------------------ halation
def halation_sigma(full_width, scale, radius=1.0):
    return max(0.8, 0.004 * full_width * scale * float(radius))


def op_halation(img, full_width, scale, amount=0.5, radius=1.0, threshold=0.75, tint=(1.0, 0.32, 0.12)):
    """Red-orange glow spreading from bright highlights (light scattered back
    through the film base; CineStill has no anti-halation layer)."""
    img = np.clip(np.asarray(img, np.float32), 0, 1)
    lum = img.max(2)
    hi = np.clip((lum - float(threshold)) / max(1 - float(threshold), 1e-3), 0, 1)
    sig = halation_sigma(full_width, scale, radius)
    glow = cv2.GaussianBlur(hi, (0, 0), sig) * 0.7 + cv2.GaussianBlur(hi, (0, 0), sig * 0.4) * 0.3
    g = (glow * float(amount))[..., None] * np.asarray(tint, np.float32)
    return np.clip(1 - (1 - img) * (1 - g), 0, 1).astype(np.float32)        # screen


def halation_margin(full_width, scale, radius=1.0):
    return int(3 * halation_sigma(full_width, scale, radius)) + 4
