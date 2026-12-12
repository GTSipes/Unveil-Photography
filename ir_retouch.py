"""Retouching and detail for Unveil's Develop tab (no GUI here):

  * spot removal: heal (copy texture from nearby, match its tone to the
    surroundings), clone (copy as it is) and dust (lift the darkening a sensor
    dust spot causes, keeping the detail underneath)
  * dust maps: find the dust spots that sit in the same place in many photos
    from one camera, and remove them from every photo automatically
  * straighten and crop
  * detail steps used by ir_color's recipes: noise reduction, sharpening,
    clarity / texture (local contrast) and dehaze

Works for any camera and any photo size: spot positions are stored relative to
the photo's centre together with the size they were made on, crop as fractions
of the photo, and radii of the detail steps scale with the photo's width.
Nothing here touches the original files.
"""
from __future__ import annotations

import math
import threading
from contextlib import contextmanager

import cv2
import numpy as np

SPOT_KINDS = ("heal", "clone", "dust")


# ================================================================ helpers
def _f32(img):
    if img.dtype == np.uint8:
        return img.astype(np.float32) * (1 / 255)
    if img.dtype == np.uint16:
        return img.astype(np.float32) * (1 / 65535)
    return img.astype(np.float32)


def _back(f, dtype):
    if dtype == np.uint8:
        return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)
    if dtype == np.uint16:
        return (np.clip(f, 0, 1) * 65535 + 0.5).astype(np.uint16)
    return f.astype(dtype)


def luma(img):
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def box_mean(x, r):
    k = 2 * int(r) + 1
    try:
        import ir_gpu                               # the graphics card, if the user turned it on
        out = ir_gpu.box_mean(x, k, cv2.BORDER_REFLECT)
        if out is not None:
            return out
    except ImportError:
        pass
    return cv2.boxFilter(x, -1, (k, k), borderType=cv2.BORDER_REFLECT)


_GRID = threading.local()


@contextmanager
def grid_origin(xy):
    """Where the region being worked on sits in the photo (x, y), for this thread:
    the fast guided filter's coarse grid is anchored to the photo, so strips and
    preview crops get the same result as the whole photo."""
    prev = getattr(_GRID, "o", (0, 0))
    _GRID.o = (int(xy[0]), int(xy[1])) if xy else (0, 0)
    try:
        yield
    finally:
        _GRID.o = prev


def guided_step(r):
    """Coarse-grid step for a guided filter of radius r (1 = exact). The averages a
    guided filter takes are smooth at large radii, so they're worked out on a copy
    1/step the size (He & Sun's fast guided filter, step <= r/16): on photos no further from
    exact than a 3% change of radius; 3-6x faster."""
    if r < 32:
        return 1
    return int(min(8, 2 ** math.floor(math.log2(r / 16.0))))


def _down(x, s, top, left, H, W):
    h, w = x.shape
    if top or left or H != h + top or W != w + left:
        x = cv2.copyMakeBorder(x, top, H - h - top, left, W - w - left, cv2.BORDER_REFLECT)
    return cv2.resize(x, (W // s, H // s), interpolation=cv2.INTER_AREA)


def guided_filter(guide, src, r, eps, exact=False):
    """He et al.'s guided filter (grey guide): edge-preserving smoothing. src may be
    one image or a list (same guide: its averages are worked out once)."""
    many = isinstance(src, (list, tuple))
    srcs = list(src) if many else [src]
    s = 1 if exact else guided_step(r)
    if s == 1:
        r = max(1, int(round(r)))
        try:
            import ir_gpu                           # the graphics card, if the user turned it on
            outs = ir_gpu.guided_exact(guide, srcs, r, eps)
            if outs is not None:
                return outs if many else outs[0]
        except ImportError:
            pass
        mi = box_mean(guide, r)
        var = box_mean(guide * guide, r) - mi * mi
        outs = []
        for p in srcs:
            mp = mi if p is guide else box_mean(p, r)
            cov = var if p is guide else box_mean(guide * p, r) - mi * mp
            a = cov / (var + eps)
            b = mp - a * mi
            outs.append(box_mean(a, r) * guide + box_mean(b, r))
        return outs if many else outs[0]
    h, w = guide.shape
    ox, oy = getattr(_GRID, "o", (0, 0))
    top, left = oy % s, ox % s
    H, W = -(-(h + top) // s) * s, -(-(w + left) // s) * s
    I = _down(guide, s, top, left, H, W)
    rs = max(1, int(round(r / s)))
    mi = box_mean(I, rs)
    var = box_mean(I * I, rs) - mi * mi
    outs = []
    for p in srcs:
        q = I if p is guide else _down(p, s, top, left, H, W)
        mp = mi if p is guide else box_mean(q, rs)
        cov = var if p is guide else box_mean(I * q, rs) - mi * mp
        a = cov / (var + eps)
        b = mp - a * mi
        A = cv2.resize(box_mean(a, rs), (W, H), interpolation=cv2.INTER_LINEAR)[top:top + h, left:left + w]
        B = cv2.resize(box_mean(b, rs), (W, H), interpolation=cv2.INTER_LINEAR)[top:top + h, left:left + w]
        outs.append(A * guide + B)
    return outs if many else outs[0]


def _disk(h, w, cx, cy):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)


# ================================================================ positions
def to_center(x, y, w, h):
    """Image pixel -> position relative to the photo's centre (what's stored)."""
    return float(x - w / 2.0), float(y - h / 2.0)


def place(dx, dy, ref, w, h):
    """A stored position (relative to the centre of a ref=(W, H) photo) on a
    photo of size w x h. Same photo developed a little differently (a few
    pixels more or less border): same pixels. A resized copy: scaled. A photo
    the other way round (portrait vs landscape) or another shape: None."""
    rw, rh = float(ref[0]), float(ref[1])
    if rw <= 0 or rh <= 0:
        return None
    if (rw >= rh) != (w >= h) and abs(rw - rh) > 2:
        return None
    if abs(rw / rh - w / h) > 0.02 * (w / h):
        return None
    s = 1.0 if abs(w / rw - 1) < 0.04 and abs(h / rh - 1) < 0.04 else w / rw
    return w / 2.0 + dx * s, h / 2.0 + dy * s, s


def orient_point(u, v, o):
    """Where a point (fractions of the stored, sensor-way-round image) ends up
    after turning the image upright for EXIF orientation o."""
    return {1: (u, v), 2: (1 - u, v), 3: (1 - u, 1 - v), 4: (u, 1 - v), 5: (v, u),
            6: (1 - v, u), 7: (1 - v, 1 - u), 8: (v, 1 - u)}.get(int(o or 1), (u, v))


def unorient(img, o):
    """Undo ir_color.orient: an upright image back to the way the sensor stored it."""
    o = int(o or 1)
    if o == 2:
        return cv2.flip(img, 1)
    if o == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if o == 4:
        return cv2.flip(img, 0)
    if o == 5:
        return cv2.transpose(img)
    if o == 6:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if o == 7:
        return cv2.rotate(cv2.transpose(img), cv2.ROTATE_180)
    if o == 8:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


# ================================================================ spot removal
def _window(h, w, cx, cy, R):
    x0, y0 = max(0, int(math.floor(cx - R))), max(0, int(math.floor(cy - R)))
    x1, y1 = min(w, int(math.ceil(cx + R)) + 1), min(h, int(math.ceil(cy + R)) + 1)
    return x0, y0, x1, y1


def _feather(dist, r, R):
    """1 inside r, smooth fall to 0 at R."""
    t = np.clip((R - dist) / max(R - r, 1e-3), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def find_source(img, cx, cy, r, avoid=()):
    """A good place to copy from for healing the spot at (cx, cy): nearby, fully
    inside the photo, not over another spot, and whose surroundings look like
    the spot's surroundings. Returns (sx, sy) in pixels."""
    h, w = img.shape[:2]
    R = r * 1.6
    x0, y0, x1, y1 = _window(h, w, cx, cy, R)
    tgt = luma(_f32(img[y0:y1, x0:x1]))
    d = _disk(*tgt.shape, cx - x0, cy - y0)
    ring = (d > r) & (d <= R)
    if ring.sum() < 8:
        ring = d <= R
    tv = tgt[ring]
    tv = tv - tv.mean()
    best, bxy = None, None
    for dist in (2.3, 3.0, 4.0, 5.5):
        for k in range(16):
            a = k * math.pi / 8 + (dist * 0.37)
            sx, sy = cx + math.cos(a) * dist * r, cy + math.sin(a) * dist * r
            if sx - R < 0 or sy - R < 0 or sx + R >= w - 1 or sy + R >= h - 1:
                continue
            if any(math.hypot(sx - ax, sy - ay) < (ar + r) * 1.3 for ax, ay, ar in avoid):
                continue
            ox, oy = int(round(sx - cx)), int(round(sy - cy))
            src = luma(_f32(img[y0 + oy:y1 + oy, x0 + ox:x1 + ox]))
            if src.shape != tgt.shape:
                continue
            sv = src[ring]
            sv = sv - sv.mean()
            full = src[d <= r]
            # surroundings alike, and nothing much (another spot, an edge) inside
            score = float(np.abs(sv - tv).mean()) + 0.5 * float(full.std()) + 0.002 * dist
            if best is None or score < best:
                best, bxy = score, (float(cx + ox), float(cy + oy))
    if bxy is None:                                     # tiny photo: straight across
        bxy = (float(min(w - 1, max(0, cx + 2.5 * r))), float(cy))
    return bxy


def heal(img_f, cx, cy, r, sx, sy, clone=False, feather=0.5):
    """Heal / clone one spot in a float image (changed in place)."""
    h, w = img_f.shape[:2]
    R = r * (1 + feather)
    x0, y0, x1, y1 = _window(h, w, cx, cy, R + 2)
    ox, oy = int(round(sx - cx)), int(round(sy - cy))
    a0, b0, a1, b1 = x0 + ox, y0 + oy, x1 + ox, y1 + oy
    if a0 < 0 or b0 < 0 or a1 > w or b1 > h:          # source window must be inside: shift it in
        dx = -a0 if a0 < 0 else (w - a1 if a1 > w else 0)
        dy = -b0 if b0 < 0 else (h - b1 if b1 > h else 0)
        a0, a1, b0, b1 = a0 + dx, a1 + dx, b0 + dy, b1 + dy
        if a0 < 0 or b0 < 0 or a1 > w or b1 > h:
            return
    dst = img_f[y0:y1, x0:x1]
    src = img_f[b0:b1, a0:a1].copy()
    d = _disk(y1 - y0, x1 - x0, cx - x0, cy - y0)
    wt = _feather(d, r, R)[..., None]
    if clone:
        res = src
    else:
        # tone matching: the difference between the spot's surroundings and the
        # source's surroundings, smoothly filled in across the spot (membrane)
        hole = (d <= R).astype(np.uint8)
        res = src.copy()
        for c in range(img_f.shape[2]):
            diff = np.ascontiguousarray(dst[..., c] - src[..., c], np.float32)
            mem = cv2.inpaint(diff, hole, 3, cv2.INPAINT_NS)
            res[..., c] += mem
    img_f[y0:y1, x0:x1] = dst * (1 - wt) + res * wt


def dust(img_f, cx, cy, r, min_strength=0.0, max_strength=0.85):
    """Lift a sensor dust shadow at (cx, cy): measure how much darker the spot
    is than its surroundings, fitted to a soft round shape, and brighten only
    that - the detail underneath stays. Returns the strength removed (0..1)."""
    h, w = img_f.shape[:2]
    R = r * 1.5
    x0, y0, x1, y1 = _window(h, w, cx, cy, R * 1.6 + 3)
    win = img_f[y0:y1, x0:x1]
    if win.shape[0] < 5 or win.shape[1] < 5:
        return 0.0
    low = cv2.GaussianBlur(win, (0, 0), max(0.8, r / 5))
    d = _disk(*win.shape[:2], cx - x0, cy - y0)
    hole = (d <= R).astype(np.uint8)
    eps = 1e-4
    best = None
    defs = []
    for c in range(win.shape[2]):
        bg = cv2.inpaint(np.ascontiguousarray(low[..., c], np.float32), hole, 3, cv2.INPAINT_NS)
        defs.append(1 - low[..., c] / np.maximum(bg, eps))
    defs = np.stack(defs, -1)
    inside = d <= R
    mean_def = defs[inside].mean(1)
    for sig_k in (0.5, 0.35, 0.7, 1.0):                      # dust shadows grow softer at wider apertures
        g = np.exp(-(d / max(r * sig_k * 1.0 + 0.5, 0.5)) ** 2 * 0.5).astype(np.float32)
        gi = g[inside]
        a = float((mean_def * gi).sum() / max((gi * gi).sum(), eps))
        res = float(((mean_def - a * gi) ** 2).mean())
        if best is None or res < best[0]:
            best = (res, a, g)
    res, a, g = best
    # busy detail under the spot makes the fit uncertain: trust it less there
    # (sky: the fit is near perfect and the whole shadow is lifted)
    a_eff = a * a * a / (a * a + 4.0 * res) if a > 0 else 0.0
    if a_eff < max(min_strength, 1e-3):
        return 0.0
    gi = g[inside]
    amp = (defs[inside] * gi[:, None]).sum(0) / max((gi * gi).sum(), eps)    # per channel
    amp = np.clip(amp * (a_eff / a), 0, None)
    if amp.max() > max_strength:
        amp = amp * (max_strength / amp.max())
    amp = amp.astype(np.float32)
    a = a_eff
    att = 1 - g[..., None] * amp
    img_f[y0:y1, x0:x1] = win / np.maximum(att, 0.1)
    return a


def _heal_box(h, w, cx, cy, r, sx, sy, feather=0.5):
    """The part of the photo heal() reads and writes (spot and source windows), or None."""
    R = r * (1 + feather)
    x0, y0, x1, y1 = _window(h, w, cx, cy, R + 2)
    ox, oy = int(round(sx - cx)), int(round(sy - cy))
    a0, b0, a1, b1 = x0 + ox, y0 + oy, x1 + ox, y1 + oy
    if a0 < 0 or b0 < 0 or a1 > w or b1 > h:
        dx = -a0 if a0 < 0 else (w - a1 if a1 > w else 0)
        dy = -b0 if b0 < 0 else (h - b1 if b1 > h else 0)
        a0, a1, b0, b1 = a0 + dx, a1 + dx, b0 + dy, b1 + dy
        if a0 < 0 or b0 < 0 or a1 > w or b1 > h:
            return None
    return min(x0, a0), min(y0, b0), max(x1, a1), max(y1, b1)


def apply_spots(img, spots, ref, dust_spots=(), dust_min=0.004):
    """Return a copy of img (uint8/uint16/float RGB) with the spots removed.
    spots: [{"x","y" (pixels from the centre), "r" (pixels), "kind",
    "sx","sy" (source, from the centre)}] made on a photo of size ref=(W, H).
    dust_spots: [(x, y, r[, strength])] in this image's own pixels (from a dust map).
    Only the windows around the spots are worked on (in floating point)."""
    if not spots and not dust_spots:
        return img
    h, w = img.shape[:2]
    dtype = img.dtype
    out = img.copy()

    def on(box, fn):
        x0, y0, x1, y1 = box
        if x1 - x0 < 1 or y1 - y0 < 1:
            return
        if dtype == np.float32:
            fn(out[y0:y1, x0:x1], x0, y0)                # a view: changed in place
        else:
            sub = _f32(out[y0:y1, x0:x1])
            fn(sub, x0, y0)
            out[y0:y1, x0:x1] = _back(sub, dtype)

    for sp in dust_spots:
        x, y, r = sp[:3]
        # a dust map spot: no stronger than about twice as dark as the map measured it
        cap = min(0.85, 2.0 * float(sp[3]) + 0.01) if len(sp) > 3 and sp[3] else 0.85
        if 0 <= x < w and 0 <= y < h:
            x, y, r = float(x), float(y), max(1.0, float(r))
            on(_window(h, w, x, y, r * 1.5 * 1.6 + 3),
               lambda f, x0, y0, x=x, y=y, r=r, cap=cap: dust(f, x - x0, y - y0, r, min_strength=dust_min,
                                                               max_strength=cap))
    for s in spots or []:
        p = place(s.get("x", 0), s.get("y", 0), ref or (w, h), w, h)
        if p is None:
            continue
        cx, cy, k = p
        r = max(1.0, float(s.get("r", 10)) * k)
        kind = s.get("kind", "heal")
        if kind == "dust":
            on(_window(h, w, cx, cy, r * 1.5 * 1.6 + 3),
               lambda f, x0, y0, cx=cx, cy=cy, r=r: dust(f, cx - x0, cy - y0, r))
            continue
        q = place(s.get("sx", s.get("x", 0) + 3 * s.get("r", 10)), s.get("sy", s.get("y", 0)), ref or (w, h), w, h)
        if q is None:
            continue
        box = _heal_box(h, w, cx, cy, r, q[0], q[1])
        if box is None:
            continue
        on(box, lambda f, x0, y0, cx=cx, cy=cy, r=r, q=q: heal(f, cx - x0, cy - y0, r, q[0] - x0, q[1] - y0,
                                                               clone=(kind == "clone")))
    return out


# ================================================================ dust maps
def dust_response(img, long_side=2200):
    """For building a dust map from one photo: how much darker each spot is
    than its surroundings (relative), and how much each pixel can be trusted
    (smooth, well exposed areas like sky count most; busy detail hardly).
    Works on a copy scaled so its long side is about `long_side` pixels.
    Returns (deficit, weight, scale)."""
    f = _f32(img)
    h, w = f.shape[:2]
    s = min(1.0, long_side / max(h, w))
    if s < 1:
        f = cv2.resize(f, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    lum = f.mean(2)
    big = max(4.0, 0.006 * max(f.shape[:2]))
    sm = cv2.GaussianBlur(lum, (0, 0), 1.0)
    bg = cv2.GaussianBlur(lum, (0, 0), big)
    eps = 1e-3
    deficit = 1 - sm / np.maximum(bg, eps)
    var = cv2.GaussianBlur((sm - bg) ** 2, (0, 0), big) / np.maximum(bg, eps) ** 2
    ok = (f.max(2) < 0.97) & (lum > 0.05)
    ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    # weight = 1 / expected variance of the deficit here, so the averaged map's
    # own noise is known everywhere (1 / sqrt(sum of weights))
    weight = ok.astype(np.float32) / (var + 0.003 ** 2)
    return deficit.astype(np.float32), weight.astype(np.float32), s


def find_dust(deficit, weight_sum, photos, min_depth=0.004, max_radius_frac=0.03, z=5.0):
    """Dust spots in an averaged deficit map: clearly deeper than the map's
    own noise there (from the summed weights) and than min_depth. Returns
    [(x, y, r, strength)] in the map's pixels, darkest first."""
    if photos < 1:
        return []
    h, w = deficit.shape
    noise = 1.0 / np.sqrt(np.maximum(weight_sum, 1e-6))
    sm = cv2.GaussianBlur(deficit, (0, 0), 1.0)
    mask = ((sm > min_depth) & (sm > z * noise) & (weight_sum > 0)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    rmax = max_radius_frac * max(h, w)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 3:
            continue
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if max(bw, bh) > 2.5 * min(bw, bh) + 2:          # long and thin: an edge, not dust
            continue
        x0, y0 = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        sub = np.where(lab[y0:y0 + bh, x0:x0 + bw] == i, sm[y0:y0 + bh, x0:x0 + bw], 0)
        peak = float(sub.max())
        # the spot's extent: where it is at least 15% as deep as its middle
        ext = (sub > peak * 0.15).sum()
        r = max(1.5, math.sqrt(max(ext, area) / math.pi) * 1.25)
        if r > rmax:
            continue
        yy, xx = np.nonzero(sub > 0)
        wts = sub[yy, xx]
        cx, cy = float((xx * wts).sum() / wts.sum() + x0), float((yy * wts).sum() / wts.sum() + y0)
        out.append((cx, cy, r, peak))
    out.sort(key=lambda t: -t[3])
    return out


class DustMapBuilder:
    """Collects photos from one camera (sensor way round) and finds the dust
    that sits in the same place in all of them."""

    def __init__(self):
        self.size = None          # (W, H) of the developed photos, sensor way round
        self.acc = self.wsum = None
        self.scale = None
        self.photos = 0

    def add(self, img, orientation=1):
        """img: an upright developed photo (as Develop shows it)."""
        img = unorient(img, orientation)
        h, w = img.shape[:2]
        if self.size is None:
            self.size = (w, h)
        elif place(0, 0, self.size, w, h) is None or abs(w / self.size[0] - 1) > 0.04:
            return False                                # another camera or size: not this map
        dfc, wt, s = dust_response(img)
        if self.acc is None:
            self.acc, self.wsum, self.scale = np.zeros_like(dfc), np.zeros_like(wt), s
        if dfc.shape != self.acc.shape:
            dfc = cv2.resize(dfc, self.acc.shape[::-1], interpolation=cv2.INTER_AREA)
            wt = cv2.resize(wt, self.acc.shape[::-1], interpolation=cv2.INTER_AREA)
        self.acc += dfc * wt
        self.wsum += wt
        self.photos += 1
        return True

    def result(self):
        """{"size": [W, H], "photos": n, "spots": [{"x","y" (from centre, full-size
        pixels, sensor way round), "r", "a" (how dark, 0..1)}]}"""
        if self.acc is None:
            return {"size": None, "photos": 0, "spots": []}
        mean = self.acc / np.maximum(self.wsum, 1e-6)
        W, H = self.size
        s = self.scale
        spots = []
        for x, y, r, a in find_dust(mean, self.wsum, self.photos):
            fx, fy = (x + 0.5) / s - 0.5, (y + 0.5) / s - 0.5
            spots.append({"x": round(fx - W / 2, 1), "y": round(fy - H / 2, 1), "r": round(r / s, 1),
                          "a": round(float(a), 4)})
        return {"size": [W, H], "photos": self.photos, "spots": spots}


def dust_spots_for(dmap, w, h, orientation=1):
    """A dust map's spots placed on an upright photo of size w x h:
    [(x, y, r, strength)] in its pixels (empty if the map is for another size)."""
    if not dmap or not dmap.get("spots") or not dmap.get("size"):
        return []
    o = int(orientation or 1)
    sw, sh = (h, w) if o in (5, 6, 7, 8) else (w, h)         # the photo the sensor way round
    out = []
    for sp in dmap["spots"]:
        p = place(sp["x"], sp["y"], dmap["size"], sw, sh)
        if p is None:
            return []
        x, y, k = p
        u, v = orient_point((x + 0.5) / sw, (y + 0.5) / sh, o)
        out.append((u * w - 0.5, v * h - 0.5, sp["r"] * k, float(sp.get("a", 0))))
    return out


# ================================================================ straighten & crop
def inscribed_scale(w, h, angle):
    """How much a w x h frame must shrink (same shape, centred) to stay inside
    the photo once it's turned by `angle` degrees."""
    t = math.radians(abs(angle))
    c, s = math.cos(t), math.sin(t)
    return min(1.0, w / (w * c + h * s), h / (w * s + h * c))


def focal_px(w, h, focal35=None):
    """Focal length in pixels from the 35 mm equivalent (28 mm if unknown)."""
    f35 = float(focal35) if focal35 else 28.0
    return f35 / 43.2666 * math.hypot(w, h)


def _persp_matrix(w, h, persp):
    """3x3 matrix for tilting the photo: persp = (vertical deg, horizontal deg, focal35)."""
    if not persp:
        return np.eye(3)
    pv, ph = float(persp[0] or 0), float(persp[1] or 0)
    if abs(pv) < 1e-4 and abs(ph) < 1e-4:
        return np.eye(3)
    f = focal_px(w, h, persp[2] if len(persp) > 2 else None)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)
    a, b = math.radians(pv), math.radians(ph)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    P = K @ Rx @ Ry @ np.linalg.inv(K)
    c = P @ np.array([cx, cy, 1.0])
    T = np.array([[1, 0, cx - c[0] / c[2]], [0, 1, cy - c[1] / c[2]], [0, 0, 1]])      # keep the centre
    return T @ P


def _frame_matrix(w, h, angle=0.0, persp=None):
    """Photo -> turned / tilted frame (same w x h), before cropping."""
    R2 = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), -float(angle or 0), 1.0)
    Rm = np.vstack([R2, [0, 0, 1]])
    return Rm @ _persp_matrix(w, h, persp)


def _has_persp(persp):
    return bool(persp) and (abs(float(persp[0] or 0)) > 1e-4 or abs(float(persp[1] or 0)) > 1e-4)


def auto_crop(w, h, angle, aspect=None, persp=None):
    """The largest centred crop (fractions x0, y0, x1, y1) of the given aspect
    (w/h; None = the photo's own) that has no empty corners after turning / tilting."""
    aspect = aspect or (w / h)
    if aspect >= w / h:
        cw, ch = w, w / aspect
    else:
        cw, ch = h * aspect, h
    if not _has_persp(persp):
        t = math.radians(abs(angle))
        c, s = math.cos(t), math.sin(t)
        k = min(1.0, w / (cw * c + ch * s), h / (cw * s + ch * c))
        cw, ch = cw * k, ch * k
        return [(w - cw) / 2 / w, (h - ch) / 2 / h, (w + cw) / 2 / w, (h + ch) / 2 / h]
    lo, hi = 0.02, 1.0
    for _ in range(30):
        k = (lo + hi) / 2
        c = [(w - cw * k) / 2 / w, (h - ch * k) / 2 / h, (w + cw * k) / 2 / w, (h + ch * k) / 2 / h]
        if crop_inside(w, h, angle, c, persp=persp):
            lo = k
        else:
            hi = k
    k = lo
    return [(w - cw * k) / 2 / w, (h - ch * k) / 2 / h, (w + cw * k) / 2 / w, (h + ch * k) / 2 / h]


def geometry(w, h, angle=0.0, crop=None, persp=None):
    """The transform from the photo to the straightened, tilted and cropped result:
    (3x3 matrix photo pixels -> result pixels, result width, result height).
    crop: fractions (x0, y0, x1, y1) of the turned w x h frame, or None (no crop, or
    when turned / tilted: the largest crop without empty corners).
    persp: (vertical tilt, horizontal tilt in degrees, 35 mm equivalent focal length)."""
    turned = abs(float(angle or 0)) > 1e-3 or _has_persp(persp)
    if crop is None:
        crop = auto_crop(w, h, angle, persp=persp) if turned else [0, 0, 1, 1]
    x0, y0, x1, y1 = [float(v) for v in crop]
    x0, x1 = sorted((min(max(x0, 0), 1), min(max(x1, 0), 1)))
    y0, y1 = sorted((min(max(y0, 0), 1), min(max(y1, 0), 1)))
    ow, oh = max(1, int(round((x1 - x0) * w))), max(1, int(round((y1 - y0) * h)))
    M = _frame_matrix(w, h, angle, persp)
    M = np.array([[1, 0, -x0 * w], [0, 1, -y0 * h], [0, 0, 1]], np.float64) @ M
    return M, ow, oh


def is_identity(w, h, angle, crop, persp=None):
    return (abs(float(angle or 0)) < 1e-3 and not _has_persp(persp) and
            (not crop or [round(float(v), 6) for v in crop] == [0, 0, 1, 1]))


def apply_geometry(img, angle=0.0, crop=None, persp=None):
    h, w = img.shape[:2]
    if is_identity(w, h, angle, crop, persp):
        return img
    M, ow, oh = geometry(w, h, angle, crop, persp)
    if abs(float(angle or 0)) < 1e-3 and not _has_persp(persp):          # crop only: exact pixels
        x0, y0 = int(round(-M[0, 2])), int(round(-M[1, 2]))
        return np.ascontiguousarray(img[y0:y0 + oh, x0:x0 + ow])
    if not _has_persp(persp):
        return cv2.warpAffine(img, M[:2], (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def map_points(M, pts, inverse=False):
    """Photo <-> result positions for the matrix from geometry() (3x3, or an older 2x3)."""
    M = np.asarray(M, np.float64)
    if M.shape == (2, 3):
        M = np.vstack([M, [0, 0, 1]])
    A = np.linalg.inv(M) if inverse else M
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = p @ A[:2, :2].T + A[:2, 2]
    d = p @ A[2, :2] + A[2, 2]
    return q / d[:, None]


def crop_inside(w, h, angle, crop, tol=0.5, persp=None):
    """Whether the crop's corners (and edge midpoints) are all inside the turned photo."""
    M, ow, oh = geometry(w, h, angle, crop, persp)
    pts = [(0, 0), (ow - 1, 0), (0, oh - 1), (ow - 1, oh - 1),
           ((ow - 1) / 2, 0), ((ow - 1) / 2, oh - 1), (0, (oh - 1) / 2), (ow - 1, (oh - 1) / 2)]
    corners = map_points(M, pts, inverse=True)
    return bool(np.all(corners >= -tol) and np.all(corners[:, 0] <= w - 1 + tol) and
                np.all(corners[:, 1] <= h - 1 + tol))


def fit_crop(w, h, angle, crop, persp=None):
    """Shrink a crop towards its centre until it has no empty corners."""
    if crop_inside(w, h, angle, crop, persp=persp):
        return list(crop)
    x0, y0, x1, y1 = crop
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    lo, hi = 0.0, 1.0
    for _ in range(30):
        k = (lo + hi) / 2
        c = [cx + (x0 - cx) * k, cy + (y0 - cy) * k, cx + (x1 - cx) * k, cy + (y1 - cy) * k]
        if crop_inside(w, h, angle, c, persp=persp):
            lo = k
        else:
            hi = k
    k = lo
    c = [cx + (x0 - cx) * k, cy + (y0 - cy) * k, cx + (x1 - cx) * k, cy + (y1 - cy) * k]
    if k < 0.05:                                          # centre itself outside: fall back
        return auto_crop(w, h, angle, (x1 - x0) * w / max((y1 - y0) * h, 1e-6), persp)
    return c


def _segments(img, max_dim=1200):
    """Long straight edges in the photo: [(x1, y1, x2, y2)] in photo pixels."""
    f = _f32(img)
    h, w = f.shape[:2]
    s = min(1.0, max_dim / max(h, w))
    g = cv2.resize(f.mean(2), (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    g8 = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    g8 = cv2.GaussianBlur(g8, (0, 0), 1.2)
    v = float(np.median(g8))
    edges = cv2.Canny(g8, max(10, int(0.5 * v)), max(30, int(1.2 * v)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=50, minLineLength=int(0.08 * max(g.shape)),
                            maxLineGap=6)
    if lines is None:
        return np.zeros((0, 4))
    return np.asarray(lines, np.float64).reshape(-1, 4) / s


def auto_perspective(img, mode="vertical", focal35=None, max_tilt=25.0):
    """Tilt (vertical, horizontal) and turn (degrees) that make upright lines upright
    (mode 'vertical') and also level lines level (mode 'full'). None if the photo has
    too few straight lines. Returns (angle, vertical, horizontal)."""
    h, w = img.shape[:2]
    seg = _segments(img)
    if len(seg) < 2:
        return None
    dx, dy = seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]
    L = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx)) % 180
    vert = np.abs(ang - 90) < 30
    horiz = (ang < 20) | (ang > 160)
    if vert.sum() < 2 and mode == "vertical":
        return None

    def cost(a, pv, ph):
        M = _frame_matrix(w, h, a, (pv, ph, focal35))
        p = map_points(M, seg[:, :2])
        q = map_points(M, seg[:, 2:])
        d = q - p
        an = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180
        e = 0.0
        if vert.any():
            e += float(np.sum(L[vert] * np.minimum(np.abs(an[vert] - 90), 10) ** 2))
        if mode == "full" and horiz.any():
            dv = np.minimum(np.abs(an[horiz]), np.abs(180 - an[horiz]))
            e += float(np.sum(L[horiz] * np.minimum(dv, 10) ** 2))
        return e

    best = (cost(0, 0, 0), 0.0, 0.0, 0.0)
    for step in (4.0, 1.0, 0.25, 0.06):
        _, a0, v0, h0 = best
        rng_h = (-2, -1, 0, 1, 2) if mode == "full" else (0,)
        for da in (-2, -1, 0, 1, 2):
            for dv in (-3, -2, -1, 0, 1, 2, 3):
                for dh in rng_h:
                    a, pv, ph = a0 + da * step / 2, v0 + dv * step, h0 + dh * step
                    if abs(pv) > max_tilt or abs(ph) > max_tilt or abs(a) > 15:
                        continue
                    c = cost(a, pv, ph)
                    if c < best[0]:
                        best = (c, a, pv, ph)
    _, a, pv, ph = best
    return round(a, 2), round(pv, 2), round(ph, 2)


def auto_straighten(img, max_angle=12.0):
    """The angle (degrees, + = turn clockwise) that makes the photo's long
    straight lines (horizon, buildings) level or upright, or None."""
    f = _f32(img)
    h, w = f.shape[:2]
    s = min(1.0, 1200 / max(h, w))
    g = cv2.resize(f.mean(2), (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    g8 = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    g8 = cv2.GaussianBlur(g8, (0, 0), 1.2)
    v = float(np.median(g8))
    edges = cv2.Canny(g8, max(10, int(0.5 * v)), max(30, int(1.2 * v)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=60, minLineLength=int(0.12 * max(g.shape)),
                            maxLineGap=6)
    if lines is None:
        return None
    angs, wts = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        a = math.degrees(math.atan2(dy, dx))
        a = (a + 90) % 180 - 90                              # -90..90
        if abs(a) <= max_angle:                               # nearly level
            angs.append(-a)
        elif abs(abs(a) - 90) <= max_angle:                   # nearly upright
            angs.append(-(a - 90 if a > 0 else a + 90))
        else:
            continue
        wts.append(L)
    if not angs:
        return None
    angs, wts = np.array(angs), np.array(wts)
    order = np.argsort(angs)
    cum = np.cumsum(wts[order])
    med = float(angs[order][np.searchsorted(cum, cum[-1] / 2)])
    near = np.abs(angs - med) < 1.0                          # lines that agree with the main direction
    if wts[near].sum() < 0.3 * wts.sum():
        return None
    return round(float((angs[near] * wts[near]).sum() / wts[near].sum()), 2)


# ================================================================ detail steps
def _delta_lum(img, new_y, y):
    return np.clip(img + (new_y - y)[..., None], 0, 1).astype(np.float32)


_BAND_GAIN = {}


def _band_gains(sigmas):
    """How much of pure noise (std 1) each detail band of op_noise_reduction holds."""
    key = tuple(round(x, 3) for x in sigmas)
    if key not in _BAND_GAIN:
        rng = np.random.default_rng(1)
        z = rng.normal(0, 1, (256, 256)).astype(np.float32)
        prev, out = z, []
        for sg in sigmas:
            g = cv2.GaussianBlur(z, (0, 0), sg, borderType=cv2.BORDER_REFLECT)
            out.append(float((prev - g)[16:-16, 16:-16].std()))
            prev = g
        _BAND_GAIN[key] = out
    return _BAND_GAIN[key]


def op_noise_reduction(img, luminance=0.0, color=0.0, scale=1.0, model=None):
    """Brightness noise: soften the finest detail bands where they are no stronger
    than noise. Colour noise: smooth the colour, guided by the edges of the
    brightness. Amounts 0..100. With a noise model (ir_noise: measured on this photo,
    shaped by the camera's profile) the strength follows how noisy each brightness
    level really is - 50 = about the noise level; without one, fixed thresholds.
    Radii are full-size pixels x scale (zoomed out, the preview shows what's left
    at that size)."""
    if luminance <= 0 and color <= 0:
        return img
    ycc = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    y = np.ascontiguousarray(ycc[..., 0])
    sig_y = sig_c = None
    if model:
        import ir_noise as N
        tab = N.sigma_table(model)                                # (3, 256) per channel, gamma units
        wy = np.array([0.299, 0.587, 0.114], np.float32)
        ty = np.sqrt(np.sum((wy[:, None] * tab) ** 2, 0))         # luma noise by brightness
        # colour (Cr, Cb) noise: the same channels mixed with the YCrCb weights
        wcr = np.array([0.5, -0.4187, -0.0813], np.float32)
        wcb = np.array([-0.1687, -0.3313, 0.5], np.float32)
        tc = 0.5 * (np.sqrt(np.sum((wcr[:, None] * tab) ** 2, 0)) + np.sqrt(np.sum((wcb[:, None] * tab) ** 2, 0)))
        idx = np.clip(y * 255 + 0.5, 0, 255).astype(np.int32)
        down = min(1.0, float(scale))                              # zoomed out: averaged pixels, less noise
        sig_y = ty[idx] * down
        sig_c = float(np.median(tc)) * down
    if luminance > 0:
        sigmas = [(2.0 ** k) * 0.7 * scale for k in range(5)]
        use = [sg for sg in sigmas if sg >= 0.35]
        gains = _band_gains(use) if sig_y is not None else None
        prev = y
        out = np.zeros_like(y)
        sig2 = sig_y * sig_y if sig_y is not None else None
        b2, tmp = np.empty_like(y), np.empty_like(y)
        n = 0
        for k, sg in enumerate(sigmas):
            if sg < 0.35:
                continue
            g = cv2.GaussianBlur(y, (0, 0), sg)
            band = prev - g
            # out += band * band^2 / (band^2 + t^2): kept to bands no stronger than the noise
            np.multiply(band, band, out=b2)
            if sig2 is not None:
                np.multiply(sig2, float(((5.0 * luminance / 100.0) * gains[n]) ** 2), out=tmp)
                np.add(tmp, b2, out=tmp)
            else:
                t = 0.045 * (luminance / 100.0) ** 1.3 * (0.55 ** k)
                np.add(b2, float(t * t), out=tmp)
            tmp += 1e-12
            np.divide(b2, tmp, out=tmp)
            tmp *= band
            out += tmp
            prev = g
            n += 1
        y = out + prev
        ycc[..., 0] = y
    if color > 0:
        r = max(1.0, (1.0 + 6.0 * color / 100.0) * scale)
        eps = 1e-4 if sig_c is None else max(1e-6, (3.0 * color / 100.0 * sig_c) ** 2)
        cr, cb = guided_filter(y, [np.ascontiguousarray(ycc[..., 1]), np.ascontiguousarray(ycc[..., 2])], r, eps)
        ycc[..., 1], ycc[..., 2] = cr, cb
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0, 1).astype(np.float32)


def op_sharpen(img, amount=0.0, radius=1.0, masking=0.0, scale=1.0):
    """Unsharp mask on brightness only (no colour fringes). masking 0..100
    keeps it to edges (smooth sky and skin are left alone)."""
    sig = float(radius) * scale
    if amount <= 0 or sig < 0.25:
        return img
    y = luma(img)
    det = y - cv2.GaussianBlur(y, (0, 0), sig)
    k = amount / 100.0
    if masking > 0:
        gy = cv2.GaussianBlur(y, (0, 0), max(1.0, sig))
        gx_, gy_ = cv2.Sobel(gy, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx_ * gx_ + gy_ * gy_) / max(sig, 1.0)
        t = 0.004 + 0.06 * (masking / 100.0) ** 1.5
        m = np.clip((mag - t * 0.5) / t, 0, 1)
        det = det * m
    return _delta_lum(img, y + k * det, y)


def op_local_contrast(img, clarity=0.0, texture=0.0, full_width=1000, scale=1.0):
    """Clarity: mid-size local contrast (edge-aware, mostly midtones).
    Texture: fine detail only. Both -100..100 (negative softens)."""
    if not clarity and not texture:
        return img
    y = luma(img)
    ny = y.copy()
    if clarity:
        r = max(1.0, 0.012 * full_width * scale)
        base = guided_filter(y, y, r, 0.008)
        mid = 1 - np.abs(2 * y - 1) ** 3
        ny = ny + (clarity / 100.0) * 1.2 * (y - base) * mid
    if texture:
        r = max(1.0, 0.0018 * full_width * scale)
        base = guided_filter(y, y, r, 0.0012)
        ny = ny + (texture / 100.0) * 1.0 * (y - base)
    return _delta_lum(img, ny, y)


def dehaze_stats(img):
    """The haze colour (airlight) from the brightest part of the dark channel
    (measured on the small analysis copy, in linear light)."""
    import ir_color as C
    lin = C.to_linear(np.clip(img, 0, 1))
    h, w = lin.shape[:2]
    p = max(1, int(0.01 * max(h, w)))
    dark = cv2.erode(lin.min(2), np.ones((2 * p + 1, 2 * p + 1), np.uint8))
    n = max(10, int(dark.size * 0.001))
    idx = np.argpartition(dark.reshape(-1), -n)[-n:]
    A = lin.reshape(-1, 3)[idx].mean(0)
    return [float(x) for x in np.clip(A, 0.15, 1.0)]


def op_dehaze(img, amount, A, full_width=1000, scale=1.0):
    """Dark-channel dehaze (He et al.): + removes haze, - adds it."""
    if not amount:
        return img
    import ir_color as C
    A = np.asarray(A, np.float32)
    lin = C.to_linear(np.clip(img, 0, 1))
    k = amount / 100.0
    if k < 0:
        out = lin + (-k) * 0.45 * (A - lin)
        return C.to_gamma(np.clip(out, 0, 1)).astype(np.float32)
    p = max(1, int(round(0.01 * full_width * scale)))
    norm = lin / A
    dark = cv2.erode(norm.min(2), np.ones((2 * p + 1, 2 * p + 1), np.uint8), borderType=cv2.BORDER_REFLECT)
    t = 1 - 0.95 * dark
    t = guided_filter(luma(lin), t.astype(np.float32), 4 * p, 1e-3)
    t = np.clip(t, 0.12, 1)[..., None]
    J = (lin - A) / t + A
    out = lin + k * (J - lin)
    return C.to_gamma(np.clip(out, 0, 1)).astype(np.float32)


def detail_margin(s, full_width, scale):
    """Pixels of context a strip needs around it for one detail step."""
    op = s.get("op")
    if op == "noise_reduction":
        r = (16 * 0.7 * 4.5 + (1 + 6 * float(s.get("color", 0)) / 100) * 2.5) * scale
        return int(r) + 4
    if op == "sharpen":
        return int(9 * max(1.0, float(s.get("radius", 1))) * scale) + 6
    if op == "local_contrast":
        r = 0.012 * full_width * scale if s.get("clarity") else 0.0018 * full_width * scale
        return int(3 * r) + 3 * guided_step(r) + 4
    if op == "dehaze":
        p = max(1, int(round(0.01 * full_width * scale)))
        return 10 * p + 3 * guided_step(4 * p) + 4
    return 0


# ================================================================ layered file for GIMP / Krita
def save_ora(path, layers, merged=None):
    """OpenRaster (.ora): a layered file GIMP and Krita open with the layers
    named and stacked. layers: [(name, float RGB or RGBA image 0..1, visible)],
    top first. 16-bit PNG layers."""
    import zipfile
    from xml.sax.saxutils import quoteattr
    h, w = layers[0][1].shape[:2]

    def png(img, bits=16):
        a = np.clip(img, 0, 1)
        if a.shape[2] == 4:
            data = cv2.cvtColor((a * (65535 if bits == 16 else 255) + 0.5).astype(
                np.uint16 if bits == 16 else np.uint8), cv2.COLOR_RGBA2BGRA)
        else:
            data = cv2.cvtColor((a * (65535 if bits == 16 else 255) + 0.5).astype(
                np.uint16 if bits == 16 else np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", data)
        if not ok:
            raise IOError("PNG encoding failed")
        return buf.tobytes()

    stack = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<image version="0.0.5" w="{w}" h="{h}" xres="300" yres="300">', '<stack>']
    files = []
    for i, (name, img, visible) in enumerate(layers):
        fn = f"data/layer{i}.png"
        files.append((fn, png(img)))
        stack.append(f'<layer name={quoteattr(name)} src="{fn}" x="0" y="0" opacity="1.0" '
                     f'visibility="{"visible" if visible else "hidden"}" composite-op="svg:src-over"/>')
    stack += ["</stack>", "</image>"]
    top = merged if merged is not None else layers[0][1]
    s = min(1.0, 256 / max(h, w))
    thumb = cv2.resize(np.clip(top[..., :3], 0, 1), (max(1, int(w * s)), max(1, int(h * s))),
                       interpolation=cv2.INTER_AREA)
    tmp = str(path) + ".part"
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr(zipfile.ZipInfo("mimetype"), "image/openraster", compress_type=zipfile.ZIP_STORED)
        z.writestr("stack.xml", "\n".join(stack), compress_type=zipfile.ZIP_DEFLATED)
        for fn, data in files:
            z.writestr(fn, data, compress_type=zipfile.ZIP_STORED)       # PNG is already compressed
        z.writestr("mergedimage.png", png(top[..., :3]), compress_type=zipfile.ZIP_STORED)
        z.writestr("Thumbnails/thumbnail.png", png(thumb, 8), compress_type=zipfile.ZIP_STORED)
    import os
    os.replace(tmp, path)
    return path


def spot_mask(w, h, spots_px):
    """RGBA layer: white, opaque discs where spots were removed (GIMP: Alpha
    to Selection selects them all)."""
    m = np.zeros((h, w), np.uint8)
    for x, y, r in spots_px:
        cv2.circle(m, (int(round(x)), int(round(y))), max(1, int(round(r * 1.3))), 255, -1, cv2.LINE_AA)
    a = m.astype(np.float32) / 255
    return np.dstack([np.ones((h, w, 3), np.float32), a])
