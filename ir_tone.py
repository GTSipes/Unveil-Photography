"""Tone and local adjustments for Unveil (no GUI):

  * scene step: white balance / exposure in linear light with highlight headroom
    (RAW photos are developed with room above white), an optional tone equalizer
    (darktable-style: brighten / darken by brightness zone through an edge-aware
    mask, so local contrast and edges are kept) and a tone mapper that rolls the
    highlights off instead of clipping them:
      clip     - as before (hard clip at white)
      sigmoid  - darktable's sigmoid idea: a smooth S curve fixed so mid-grey and its
                 contrast stay as they were, with highlights compressed up to a white
                 point; 'preserve hue' keeps colours from shifting as they brighten
      soft     - unchanged up to 80% then a gentle shoulder (closest to the old look)
  * local adjustments: exposure, contrast, highlights, shadows, saturation, hue,
    temperature, tint, clarity, dehaze and sharpness inside a mask made of drawn
    shapes (ellipse, linear gradient) and/or a range (brightness, a channel, hue,
    saturation), feathered, optionally inverted.

All images are float32 RGB, gamma-encoded 0..1 (BT.709), as in ir_color.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

MID = 0.18


def _C():
    import ir_color as C
    return C


def _R():
    import ir_retouch as R
    return R


# ================================================================ tone mapper
def sigmoid_params(contrast=1.0, white=4.0):
    """(c, k, W) for f(x) = W x^c / (x^c + k^c) with f(MID) = MID, log-log slope at MID =
    contrast (1 = as before), f(white) = 1 (white = linear value shown as pure white)."""
    white = max(float(white), MID * 1.5)
    target = max(0.3, float(contrast))
    best = None
    for _ in range(1):
        lo, hi = target, 6.0                     # slope = c * k^c / (MID^c + k^c) < c, so c >= target
        for _ in range(60):
            c = (lo + hi) / 2
            # with slope fixed: k^c / (MID^c + k^c) = target / c  ->  k^c = MID^c * q / (1 - q)
            q = target / c
            if q >= 1:
                lo = c
                continue
            kc = MID ** c * q / (1 - q)
            W = MID * (MID ** c + kc) / MID ** c
            fw = W * white ** c / (white ** c + kc)
            if fw > 1:
                lo = c                            # too bright at white: steeper (bigger c) bends sooner
            else:
                hi = c
        c = (lo + hi) / 2
        q = min(target / c, 0.999)
        kc = MID ** c * q / (1 - q)
        W = MID * (MID ** c + kc) / MID ** c
        best = (c, kc, W)
    return best


def _sigmoid(x, prm):
    c, kc, W = prm
    xc = np.power(np.maximum(x, 0), c)
    return W * xc / (xc + kc)


def _soft(x, knee=0.8, white=4.0):
    """Linear up to the knee, then a smooth shoulder reaching 1 at `white`."""
    x = np.maximum(x, 0)
    span = max(white - knee, 1e-3)
    t = np.clip((x - knee) / span, 0, None)
    shoulder = knee + (1 - knee) * (1 - np.exp(-3 * t)) / (1 - math.exp(-3))
    return np.where(x <= knee, x, np.minimum(shoulder, 1.0))


def tone_curve(lin, curve, contrast=1.0, white=4.0, preserve=100.0):
    """Linear RGB (can exceed 1) -> linear RGB in 0..1."""
    if curve == "clip":
        return np.clip(lin, 0, 1)
    if curve == "sigmoid":
        prm = sigmoid_params(contrast, white)
        f = lambda v: _sigmoid(v, prm)
    else:
        knee = min(0.8, 0.8 * white)
        f = lambda v: _soft(v, knee, white)
    per = f(lin)
    if preserve <= 0:
        return np.clip(per, 0, 1)
    # hue kept: the curve applied to the brightest channel, colour ratios kept
    n = np.max(lin, axis=2, keepdims=True)
    ratio = f(n) / np.maximum(n, 1e-9)
    kept = lin * ratio
    k = float(preserve) / 100.0
    out = per * (1 - k) + kept * k
    return np.clip(out, 0, 1)


# ================================================================ tone equalizer
TEQ_ZONES = [("Blacks", -8.0), ("Deep shadows", -6.0), ("Shadows", -4.0), ("Midtones", -2.5),
             ("Lights", -1.2), ("Highlights", 0.0), ("Above white", 1.5)]


def teq_gain(ev_mask, zones):
    """EV change for each mask value: the zone sliders blended smoothly (Gaussian, 1 EV wide)."""
    num = np.zeros_like(ev_mask)
    den = np.zeros_like(ev_mask) + 1e-6
    for (_, centre), adj in zip(TEQ_ZONES, zones):
        wgt = np.exp(-0.5 * ((ev_mask - centre) / 1.0) ** 2)
        num += wgt * float(adj)
        den += wgt
    return num / den


_TEQ_X = np.linspace(-16.0, 8.0, 8193, dtype=np.float32)   # EV, same for every region


def tone_equalizer(lin, zones, smoothing=50.0, detail=50.0, full_width=1000, scale=1.0):
    """Brighten / darken by brightness zone. The zone of each pixel comes from an
    edge-aware blurred copy (guided filter in log space), so an area's local contrast
    is kept and edges don't halo. smoothing: mask blur size; detail: edge respect."""
    if not any(abs(float(z)) > 1e-4 for z in zones):
        return lin
    R = _R()
    y = (lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722).astype(np.float32)
    L = np.log2(np.maximum(y, 2 ** -14)).astype(np.float32)
    r = max(1.0, (0.002 + 0.03 * smoothing / 100.0) * full_width * scale)
    eps = (0.05 + 2.0 * (1 - detail / 100.0)) ** 2
    mask = R.guided_filter(L, L, r, eps)
    g = np.interp(mask, _TEQ_X, teq_gain(_TEQ_X, zones)).astype(np.float32)   # the gain is smooth: a table is exact
    return (lin * np.exp2(g)[..., None]).astype(np.float32)


def teq_margin(full_width, scale, smoothing):
    r = max(1.0, (0.002 + 0.03 * smoothing / 100.0) * full_width * scale)
    return int(2.5 * r) + 3 * _R().guided_step(r) + 4


def op_scene(img, gains=(1, 1, 1), ev=0.0, curve="clip", contrast=1.0, white=4.0, preserve=100.0,
             zones=None, smoothing=50.0, detail=50.0, full_width=1000, scale=1.0):
    """Gamma image -> linear, gains and exposure (no clipping), tone equalizer, tone curve
    -> gamma image."""
    C = _C()
    lin = C.to_linear(np.clip(img, 0, 1)) * (np.asarray(gains, np.float32) * float(2.0 ** float(ev)))
    if zones:
        lin = tone_equalizer(lin, zones, smoothing, detail, full_width, scale)
    out = tone_curve(lin, curve, contrast, white, preserve)
    return C.to_gamma(out).astype(np.float32)


# ================================================================ masks
def _place(p, ref, bw, bh):
    R = _R()
    q = R.place(p[0], p[1], ref, bw, bh)
    return (q[0], q[1], q[2]) if q else None


def shape_mask(shapes, X, Y, ref, bw, bh):
    """Union of drawn shapes, evaluated at photo coordinates (X, Y) (base pixels).
    ellipse: x, y (centre, from the photo centre), rx, ry, angle (deg), feather (0..1)
    gradient: x1, y1 (full effect) -> x2, y2 (none)
    brush: strokes [{"pts": [[x, y], ...], "r", "feather", "strength", "erase"}]."""
    m = None
    for s in shapes or []:
        if s.get("type") == "ellipse":
            c = _place((s.get("x", 0), s.get("y", 0)), ref, bw, bh)
            if c is None:
                continue
            cx, cy, k = c
            rx, ry = max(1.0, float(s.get("rx", 100)) * k), max(1.0, float(s.get("ry", 100)) * k)
            a = math.radians(float(s.get("angle", 0)))
            dx, dy = X - cx, Y - cy
            u = (dx * math.cos(a) + dy * math.sin(a)) / rx
            v = (-dx * math.sin(a) + dy * math.cos(a)) / ry
            d = np.sqrt(u * u + v * v)
            fe = min(max(float(s.get("feather", 0.3)), 0.0), 0.99)
            t = np.clip((1 - d) / max(fe, 1e-3), 0, 1) if fe > 0 else (d <= 1).astype(np.float32)
            v_ = (t * t * (3 - 2 * t)).astype(np.float32)
        elif s.get("type") == "gradient":
            p1 = _place((s.get("x1", 0), s.get("y1", 0)), ref, bw, bh)
            p2 = _place((s.get("x2", 0), s.get("y2", 100)), ref, bw, bh)
            if p1 is None or p2 is None:
                continue
            vx, vy = p2[0] - p1[0], p2[1] - p1[1]
            L2 = max(vx * vx + vy * vy, 1e-6)
            t = np.clip(((X - p1[0]) * vx + (Y - p1[1]) * vy) / L2, 0, 1)
            v_ = (1 - t * t * (3 - 2 * t)).astype(np.float32)
        elif s.get("type") == "brush":
            v_ = brush_sample(s.get("strokes") or [], X, Y, ref, bw, bh)
            if v_ is None:
                continue
        else:
            continue
        if s.get("invert"):
            v_ = 1 - v_
        m = v_ if m is None else np.maximum(m, v_)
    return m


# ---------------------------------------------------------------- brush masks
# Strokes are stored like spots: points in pixels from the photo centre, on a photo
# of size ref, with a radius in the same pixels, a soft edge (feather 0..1 of the
# radius), a strength (0..1) and add / erase. The strokes are drawn once into a
# layer covering the whole photo (at most ~4 MP) and every region samples that same
# layer at its pixels' photo positions, so preview, crops and the full-size save agree.
_BRUSH_CACHE = {}
BRUSH_LAYER_PIXELS = 4_000_000


def brush_layer(strokes, ref, bw, bh):
    """(layer, step): the painted mask over the photo, one layer pixel per `step` photo pixels."""
    import json
    key = json.dumps([strokes, list(ref), bw, bh], sort_keys=True, default=float)
    hit = _BRUSH_CACHE.get(key)
    if hit is not None:
        return hit
    step = max(1.0, math.sqrt(bw * bh / BRUSH_LAYER_PIXELS))
    W, H = int(math.ceil(bw / step)), int(math.ceil(bh / step))
    layer = np.zeros((H, W), np.float32)
    for st in strokes:
        pts = []
        k = None
        for x, y in st.get("pts") or []:
            q = _place((x, y), ref, bw, bh)
            if q is None:
                continue
            pts.append(((q[0] + 0.5) / step - 0.5, (q[1] + 0.5) / step - 0.5))
            k = q[2]
        if not pts or k is None:
            continue
        r = max(0.5, float(st.get("r", 20)) * k / step)
        fe = min(max(float(st.get("feather", 0.5)), 0.0), 1.0)
        sig = max(0.5, r * fe * 0.5)
        core = max(0.5, r - 1.2 * sig)                   # so the soft edge ends about at the radius
        pad = int(core + 3 * sig + 3)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, y0 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
        x1, y1 = min(W, int(max(xs)) + pad + 2), min(H, int(max(ys)) + pad + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        tmp = np.zeros((y1 - y0, x1 - x0), np.uint8)
        sh = 4                                            # sub-pixel drawing (1/16 px)
        f = 1 << sh
        P = np.array([[(px - x0) * f, (py - y0) * f] for px, py in pts], np.int32)
        th = max(1, int(round(2 * core)))
        if len(P) > 1:
            cv2.polylines(tmp, [P.reshape(-1, 1, 2)], False, 255, th, cv2.LINE_AA, sh)
        for px, py in P:
            cv2.circle(tmp, (int(px), int(py)), int(round(core * f)), 255, -1, cv2.LINE_AA, sh)
        t = tmp.astype(np.float32) / 255.0
        if sig > 0.5:
            t = cv2.GaussianBlur(t, (0, 0), sig)
        t *= min(max(float(st.get("strength", 1.0)), 0.0), 1.0)
        reg = layer[y0:y1, x0:x1]
        if st.get("erase"):
            reg *= (1 - t)
        else:
            np.maximum(reg, t, out=reg)
    np.clip(layer, 0, 1, out=layer)
    if len(_BRUSH_CACHE) > 6:
        _BRUSH_CACHE.pop(next(iter(_BRUSH_CACHE)))
    _BRUSH_CACHE[key] = (layer, step)
    return layer, step


def brush_sample(strokes, X, Y, ref, bw, bh):
    if not strokes:
        return None
    layer, step = brush_layer(strokes, ref, bw, bh)
    mx = ((np.asarray(X, np.float32) + 0.5) / step - 0.5).astype(np.float32)
    my = ((np.asarray(Y, np.float32) + 0.5) / step - 0.5).astype(np.float32)
    return cv2.remap(layer, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def range_mask(img, rng):
    """Where the image (gamma RGB) falls inside a range: channel lum / r / g / b / hue /
    sat, lo..hi (0..1, hue 0..360) with a soft edge of `feather`."""
    ch = (rng or {}).get("channel", "none")
    if ch in (None, "none"):
        return None
    if ch == "hue":
        hsv = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
        v = hsv[..., 0]
        lo, hi = float(rng.get("lo", 0)), float(rng.get("hi", 60))
        fe = max(float(rng.get("feather", 20)), 1e-3)
        if lo <= hi:
            centre, half = (lo + hi) / 2, (hi - lo) / 2
        else:                                       # a range across red (e.g. 330..30)
            centre, half = ((lo + hi + 360) / 2) % 360, (hi + 360 - lo) / 2
        dist = np.abs(((v - centre + 180) % 360) - 180)
        inside = half - dist
        m = np.clip(inside / fe + 0.5, 0, 1)
        sat = hsv[..., 1]
        return (m * np.clip(sat / 0.08, 0, 1)).astype(np.float32)     # greys have no hue
    if ch == "sat":
        mx, mn = img.max(2), img.min(2)
        v = (mx - mn) / np.maximum(mx, 1e-4)
    elif ch in ("r", "g", "b"):
        v = img[..., "rgb".index(ch)]
    else:
        v = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
    lo, hi = float(rng.get("lo", 0.0)), float(rng.get("hi", 1.0))
    fe = max(float(rng.get("feather", 0.1)), 1e-3)
    m = np.clip(np.minimum(v - lo, hi - v) / fe + 0.5, 0, 1)
    return m.astype(np.float32)


def region_coords(ctx, h, w):
    """Photo (base) coordinates of the pixels of the region being rendered."""
    s = float(ctx.get("scale", 1.0))
    x0, y0 = ctx.get("origin", (0, 0))
    xs = (np.arange(w, dtype=np.float64) + x0 + 0.5) / s - 0.5
    ys = (np.arange(h, dtype=np.float64) + y0 + 0.5) / s - 0.5
    X, Y = np.meshgrid(xs, ys)
    Hi = ctx.get("geom_inv")
    if Hi is not None:
        Hi = np.asarray(Hi, np.float64)
        den = Hi[2, 0] * X + Hi[2, 1] * Y + Hi[2, 2]
        X, Y = (Hi[0, 0] * X + Hi[0, 1] * Y + Hi[0, 2]) / den, (Hi[1, 0] * X + Hi[1, 1] * Y + Hi[1, 2]) / den
    return X.astype(np.float32), Y.astype(np.float32)


def adjustment_mask(adj, img, ctx):
    h, w = img.shape[:2]
    m = None
    if adj.get("shapes"):
        X, Y = region_coords(ctx, h, w)
        bw, bh = ctx.get("base_wh") or (w, h)
        m = shape_mask(adj["shapes"], X, Y, ctx.get("ref") or (bw, bh), bw, bh)
        if m is None:
            m = np.zeros((h, w), np.float32)
    r = range_mask(img, adj.get("range"))
    if r is not None:
        m = r if m is None else m * r
    if m is None:
        m = np.ones((h, w), np.float32)
    if adj.get("invert"):
        m = 1 - m
    blur = float(adj.get("mask_blur", 0)) * float(ctx.get("scale", 1.0))
    if blur > 0.3:
        m = cv2.GaussianBlur(m, (0, 0), blur)
    return np.clip(m * float(adj.get("opacity", 100)) / 100.0, 0, 1).astype(np.float32)


ADJ_KEYS = ("exposure", "contrast", "highlights", "shadows", "saturation", "hue", "temp", "tint",
            "clarity", "dehaze", "sharpness")


def apply_adjust(img, a, ctx):
    """One local adjustment's changes over the whole region (the mask decides where)."""
    C, R = _C(), _R()
    out = img
    sc, fw = float(ctx.get("scale", 1.0)), ctx.get("full_width", img.shape[1])
    if a.get("temp") or a.get("tint") or a.get("exposure"):
        t, ti = float(a.get("temp", 0)) / 100, float(a.get("tint", 0)) / 100
        g = np.array([2 ** (0.6 * t), 2 ** (-0.6 * ti), 2 ** (-0.6 * t)], np.float32) * 2 ** float(a.get("exposure", 0))
        out = C.to_gamma(np.clip(C.to_linear(np.clip(out, 0, 1)) * g, 0, 1))
    if a.get("highlights") or a.get("shadows"):
        y = out[..., 0] * 0.299 + out[..., 1] * 0.587 + out[..., 2] * 0.114
        hs = float(a.get("highlights", 0)) / 100 * 0.35
        ss = float(a.get("shadows", 0)) / 100 * 0.35
        wh = np.clip((y - 0.5) * 2, 0, 1) ** 1.5
        ws = np.clip((0.5 - y) * 2, 0, 1) ** 1.5
        ny = y + hs * wh * (1 - y if hs > 0 else y) + ss * ws * (1 - y if ss > 0 else y)
        out = np.clip(out + (ny - y)[..., None], 0, 1)
    if a.get("contrast"):
        k = 1 + float(a["contrast"]) / 100
        out = np.clip(0.5 + (out - 0.5) * k, 0, 1)
    if a.get("saturation") or a.get("hue"):
        ycc = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
        cr, cb = ycc[..., 1] - 0.5, ycc[..., 2] - 0.5
        s = 1 + float(a.get("saturation", 0)) / 100
        th = math.radians(float(a.get("hue", 0)))
        ycc[..., 1] = 0.5 + s * (cr * math.cos(th) - cb * math.sin(th))
        ycc[..., 2] = 0.5 + s * (cr * math.sin(th) + cb * math.cos(th))
        out = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1)
    if a.get("clarity"):
        out = R.op_local_contrast(out, float(a["clarity"]), 0, fw, sc)
    if a.get("dehaze"):
        A = ctx.get("airlight") or [0.8, 0.8, 0.8]
        out = R.op_dehaze(out, float(a["dehaze"]), A, fw, sc)
    if a.get("sharpness"):
        out = R.op_sharpen(out, float(a["sharpness"]), 1.0, 20, sc)
    return out.astype(np.float32)


def op_local(img, adjustments, ctx):
    out = img
    for a in adjustments or []:
        if not a.get("on", True) or not any(a.get(k) for k in ADJ_KEYS):
            continue
        m = adjustment_mask(a, out, ctx)
        if not m.any():
            continue
        adj = apply_adjust(out, a, ctx)
        out = (out + (adj - out) * m[..., None]).astype(np.float32)
    return out


def local_margin(adjustments, full_width, scale):
    m = 0
    for a in adjustments or []:
        r = 0
        R = _R()
        if a.get("clarity"):
            rc = 0.012 * full_width * scale
            r = max(r, 3 * rc + 3 * R.guided_step(rc))
        if a.get("dehaze"):
            p = max(1, round(0.01 * full_width * scale))
            r = max(r, 10 * p + 3 * R.guided_step(4 * p))
        if a.get("sharpness"):
            r = max(r, 9 * scale + 6)
        r += 3 * float(a.get("mask_blur", 0)) * scale
        m = max(m, int(r) + 4)
    return m


def mask_preview(adj, img, ctx):
    """The mask alone (0..1) for showing it on the photo."""
    return adjustment_mask(dict(adj, opacity=100), img, ctx)
