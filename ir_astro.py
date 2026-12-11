"""Night-sky engine (no GUI): find stars, line frames up by their star patterns,
stack them, and the measurements the Develop tab's astro steps use.

Stacking: many short exposures of the same patch of sky averaged together, so
noise drops (about sqrt(N)) while stars and nebulae stay. Frames are lined up on
the reference frame by matching triangles of stars (shift, turn and scale; works
when the camera was re-pointed or the sky turned between frames), brought to the
same sky brightness, and combined with outliers rejected (satellite and plane
trails, cosmic-ray hits, hot pixels that moved with the sky).

Everything is worked in linear light; the result is saved like any photo
(16-bit, display gamma) so the Develop tab's astro looks can stretch it.
"""
from __future__ import annotations

import os
import shutil
import tempfile

import cv2
import numpy as np

import ir_color as C

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
METHODS = {
    "Average, outliers removed (satellites, planes)": "sigma",
    "Median": "median",
    "Average": "mean",
}


# ------------------------------------------------------------------ measuring
def luminance(img):
    img = np.asarray(img, np.float32)
    return img if img.ndim == 2 else cv2.transform(img, LUMA.reshape(1, 3)).reshape(img.shape[:2])


def sky_level(values, kappa=3.0, iters=4):
    """Sigma-clipped median and noise (robust: from the median absolute deviation)
    of a sample - the sky background, ignoring stars and nebulae."""
    v = np.asarray(values, np.float32).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0, 1e-3
    if v.size > 400000:
        v = v[:: v.size // 400000 + 1]
    med, sd = float(np.median(v)), 0.0
    for _ in range(iters):
        sd = 1.4826 * float(np.median(np.abs(v - med))) + 1e-7
        keep = np.abs(v - med) < kappa * sd
        if keep.sum() < 50:
            break
        v = v[keep]
        med = float(np.median(v))
    return med, max(sd, 1e-6)


def find_stars(img, max_stars=400, snr=6.0):
    """Stars as an array of (x, y, flux), brightest first. A difference of two blurs
    keeps point sources and drops smooth things (sky gradient, nebulae)."""
    lum = luminance(img)
    g1 = cv2.GaussianBlur(lum, (0, 0), 1.0)
    g2 = cv2.GaussianBlur(lum, (0, 0), 4.0)
    dog = g1 - g2
    _, sd = sky_level(dog[::3, ::3])
    thr = snr * sd
    peak = (dog == cv2.dilate(dog, np.ones((7, 7), np.uint8))) & (dog > thr)
    ys, xs = np.nonzero(peak)
    if xs.size == 0:
        return np.zeros((0, 3), np.float32)
    h, w = lum.shape
    keep = (xs > 4) & (ys > 4) & (xs < w - 5) & (ys < h - 5)
    xs, ys = xs[keep], ys[keep]
    flux = dog[ys, xs]
    order = np.argsort(-flux)[: max_stars * 2]
    xs, ys, flux = xs[order], ys[order], flux[order]
    out = []
    gy, gx = np.mgrid[-2:3, -2:3]
    gy7, gx7 = np.mgrid[-3:4, -3:4]
    for x, y, f in zip(xs, ys, flux):                 # centroid in a 5x5 window (sub-pixel)
        win = np.clip(dog[y - 2:y + 3, x - 2:x + 3], 0, None)
        s = float(win.sum())
        if s <= 0:
            continue
        # round, not streaky: satellite / plane trails and edges are long in one direction
        w7 = np.clip(dog[y - 3:y + 4, x - 3:x + 4], 0, None)
        s7 = float(w7.sum())
        cxx, cyy, cxy = (w7 * gx7 * gx7).sum() / s7, (w7 * gy7 * gy7).sum() / s7, (w7 * gx7 * gy7).sum() / s7
        tr, det = cxx + cyy, cxx * cyy - cxy * cxy
        disc = max(tr * tr / 4 - det, 0.0) ** 0.5
        if tr / 2 - disc <= 1e-6 or (tr / 2 + disc) / (tr / 2 - disc) > 2.5:
            continue
        out.append((x + float((win * gx).sum()) / s, y + float((win * gy).sum()) / s, s))
        if len(out) >= max_stars:
            break
    return np.asarray(out, np.float32).reshape(-1, 3)


# ------------------------------------------------------------------ lining up
def _triangles(pts, n=30, k=5):
    """Triangles of each bright star with its nearest neighbours: shape invariants
    (side ratios, which survive a shift, turn and zoom) and their corners in a fixed order."""
    p = pts[:n, :2].astype(np.float64)
    m = len(p)
    if m < 4:
        return np.zeros((0, 2)), np.zeros((0, 3), int)
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    inv, verts = [], []
    seen = set()
    for i in range(m):
        nb = np.argsort(d[i])[1:k + 1]
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                tri = tuple(sorted((i, int(nb[a]), int(nb[b]))))
                if tri in seen:
                    continue
                seen.add(tri)
                t = list(tri)
                # side opposite each corner; order corners by that side's length
                sides = [d[t[1], t[2]], d[t[0], t[2]], d[t[0], t[1]]]
                o = np.argsort(sides)
                s = np.asarray(sides)[o]
                if s[2] < 1e-6 or s[0] / s[2] < 0.1:        # too flat to trust
                    continue
                inv.append((s[0] / s[2], s[1] / s[2]))
                verts.append([t[j] for j in o])
    return np.asarray(inv, np.float64).reshape(-1, 2), np.asarray(verts, int).reshape(-1, 3)


def match_stars(ref_stars, mov_stars, tol=3.0):
    """2x3 matrix taking the moving frame's pixels onto the reference frame (a shift,
    turn and zoom), and how many stars agree; (None, 0) when no fit is found."""
    if len(ref_stars) < 4 or len(mov_stars) < 4:
        return None, 0
    best = (None, 0)
    for n in (30, 50):                                # more stars if the brightest don't overlap
        ir, vr = _triangles(ref_stars, n)
        im, vm = _triangles(mov_stars, n)
        if len(ir) == 0 or len(im) == 0:
            continue
        dist = np.linalg.norm(ir[:, None] - im[None], axis=2)
        j = dist.argmin(1)
        ok = dist[np.arange(len(ir)), j] < 0.008
        votes = {}
        for a, b in zip(vr[ok], vm[j[ok]]):
            for r_, m_ in zip(a, b):
                votes[(r_, m_)] = votes.get((r_, m_), 0) + 1
        pairs = sorted(((v, r_, m_) for (r_, m_), v in votes.items()), reverse=True)
        used_r, used_m, sel = set(), set(), []
        for v, r_, m_ in pairs:
            if r_ in used_r or m_ in used_m:
                continue
            used_r.add(r_)
            used_m.add(m_)
            sel.append((r_, m_))
        if len(sel) < 3:
            continue
        src = np.float32([mov_stars[m_, :2] for _, m_ in sel])
        dst = np.float32([ref_stars[r_, :2] for r_, _ in sel])
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=tol)
        if M is None or inl is None or int(inl.sum()) < 3:
            continue
        M, count = _refine(ref_stars, mov_stars, M, tol)
        if count > best[1]:
            best = (M, count)
        if count >= 12:
            break
    return best


def _refine(ref_stars, mov_stars, M, tol):
    """Re-fit on every star that lands on a reference star."""
    for _ in range(3):
        p = mov_stars[:, :2] @ M[:, :2].T + M[:, 2]
        d = np.linalg.norm(p[:, None] - ref_stars[None, :, :2], axis=2)
        j = d.argmin(1)
        ok = d[np.arange(len(p)), j] < tol
        if ok.sum() < 3:
            break
        M2, _ = cv2.estimateAffinePartial2D(mov_stars[ok, :2].astype(np.float32),
                                            ref_stars[j[ok], :2].astype(np.float32), method=cv2.LMEDS)
        if M2 is None:
            break
        M = M2
    p = mov_stars[:, :2] @ M[:, :2].T + M[:, 2]
    d = np.linalg.norm(p[:, None] - ref_stars[None, :, :2], axis=2)
    return M.astype(np.float32), int((d.min(1) < tol).sum())


def describe(M):
    turn = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    return f"moved {M[0, 2]:+.1f}, {M[1, 2]:+.1f} px, turned {turn:+.2f}°" + \
        (f", zoom {scale:.3f}" if abs(scale - 1) > 0.002 else "")


# ------------------------------------------------------------------ calibration
def master_frame(paths, load, tmp, band=128, stop=None):
    """Median of calibration frames (linear light), worked out in bands so many frames
    fit in memory. Returns float32 RGB or None."""
    files = []
    shape = None
    for i, p in enumerate(paths):
        if stop is not None and stop():
            raise RuntimeError("stopped")
        img = C.to_linear(np.clip(load(p), 0, 1)).astype(np.float32)
        if shape is None:
            shape = img.shape
        elif img.shape != shape:
            continue
        f = os.path.join(tmp, f"cal{i:04d}.npy")
        np.save(f, img.astype(np.float16))
        files.append(f)
    if not files:
        return None
    frames = [np.load(f, mmap_mode="r") for f in files]
    out = np.empty(shape, np.float32)
    for y0 in range(0, shape[0], band):
        y1 = min(shape[0], y0 + band)
        out[y0:y1] = np.median(np.stack([fr[y0:y1].astype(np.float32) for fr in frames]), 0)
    del frames
    for f in files:
        try:
            os.remove(f)
        except OSError:
            pass
    return out


def flat_field(master_flat):
    """Master flat -> a smooth gain map, 1.0 in the middle (vignetting and dust shadows
    < 1). Flats are short exposures, so their own dark is just the black level the raw
    developer already removes. Noise smoothed away; nearly black corners limited."""
    f = cv2.GaussianBlur(master_flat, (0, 0), 2.0)
    h, w = f.shape[:2]
    mid = f[h // 3: 2 * h // 3, w // 3: 2 * w // 3].reshape(-1, 3)
    ref = np.maximum(np.median(mid, 0), 1e-6)
    return np.clip(f / ref, 0.05, 2.0).astype(np.float32)


# ------------------------------------------------------------------ stacking
def stack(paths, load, method="sigma", kappa=3.0, align=True, progress=None, stop=None, log=None, band=96,
          darks=(), flats=()):
    """Stack photos of the sky. load(path) -> float RGB (display gamma, 0-1).
    darks: frames shot with the lens cap on at the same exposure, ISO and temperature
    (removes warm pixels and amp glow); flats: frames of an evenly lit white surface
    with the same lens, focus and aperture (removes vignetting and dust shadows).
    Returns (float RGB display gamma, notes). Frames that can't be lined up are left out."""
    paths = list(paths)
    if len(paths) < 2:
        raise ValueError("choose at least two frames to stack")
    notes = []
    tmp = tempfile.mkdtemp(prefix="unveil_stack_")
    files = []
    try:
        dark = master_frame(list(darks), load, tmp, stop=stop) if darks else None
        flat = master_frame(list(flats), load, tmp, stop=stop) if flats else None
        gain = flat_field(flat) if flat is not None else None
        cal_notes, cal_skip = [], set()
        if dark is not None:
            cal_notes.append(f"{len(darks)} dark frame{'s' if len(darks) != 1 else ''} subtracted")
        if gain is not None:
            cal_notes.append(f"{len(flats)} flat{'s' if len(flats) != 1 else ''}: vignetting down to "
                             f"{float(np.percentile(gain.mean(2), 1)) * 100:.0f}% corrected")
        ref = None
        ref_stars = None
        ref_bg = None
        h = w = 0
        for k, p in enumerate(paths):
            if stop is not None and stop():
                raise RuntimeError("stopped")
            img = C.to_linear(np.clip(load(p), 0, 1)).astype(np.float32)
            name = os.path.basename(str(p))
            if dark is not None:
                if dark.shape == img.shape:
                    img = img - dark
                else:
                    cal_skip.add("dark frames are a different size from the photos - not used")
            if gain is not None:
                if gain.shape == img.shape:
                    img = img / gain
                else:
                    cal_skip.add("flats are a different size from the photos - not used")
            if ref is None:
                ref = True
                h, w = img.shape[:2]
                ref_stars = find_stars(img)
                ref_bg = np.array([sky_level(img[::4, ::4, c])[0] for c in range(3)], np.float32)
                notes.append(f"{name}: reference ({len(ref_stars)} stars found)")
                warped = img
            else:
                if img.shape[:2] != (h, w):
                    notes.append(f"{name}: left out - a different size from the first frame")
                    continue
                if align:
                    st = find_stars(img)
                    M, n = match_stars(ref_stars, st)
                    if M is None or n < 6:
                        notes.append(f"{name}: left out - its stars couldn't be matched to the first frame's")
                        continue
                    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                            borderValue=(np.nan, np.nan, np.nan))
                    notes.append(f"{name}: {describe(M)} ({n} stars matched)")
                else:
                    warped = img
                    notes.append(f"{name}: used as shot")
                # the same sky brightness as the reference (thin cloud, moon, twilight change it)
                bg = np.array([sky_level(warped[::4, ::4, c])[0] for c in range(3)], np.float32)
                warped = warped - (bg - ref_bg)
            f = os.path.join(tmp, f"f{len(files):04d}.npy")
            np.save(f, warped.astype(np.float16))
            files.append(f)
            if progress:
                progress(0.7 * (k + 1) / len(paths))
        if len(files) < 2:
            raise ValueError("fewer than two frames could be lined up - are they of the same patch of sky?")
        frames = [np.load(f, mmap_mode="r") for f in files]
        out = np.empty((h, w, 3), np.float32)
        rejected = 0
        for y0 in range(0, h, band):
            if stop is not None and stop():
                raise RuntimeError("stopped")
            y1 = min(h, y0 + band)
            cube = np.stack([fr[y0:y1].astype(np.float32) for fr in frames])     # (N, rows, w, 3)
            if method == "median":
                res = np.nanmedian(cube, 0)
            elif method == "mean":
                res = np.nanmean(cube, 0)
            else:
                med = np.nanmedian(cube, 0)
                sd = 1.4826 * np.nanmedian(np.abs(cube - med), 0)
                # with few frames one pixel's spread is a shaky guess: never below most of the band's typical noise
                floor = 0.8 * np.nanmedian(sd.reshape(-1, 3), 0)
                sd = np.maximum(sd, np.maximum(floor, 1e-5))
                bad = np.abs(cube - med) > kappa * sd
                if len(files) < 5:                     # too few frames for statistics: only reject big outliers
                    bad &= np.abs(cube - med) > 0.02
                rejected += int((bad & np.isfinite(cube)).sum())
                cube[bad] = np.nan
                res = np.nanmean(cube, 0)
            out[y0:y1] = np.nan_to_num(res, nan=0.0)
            if progress:
                progress(0.7 + 0.3 * y1 / h)
        del frames
        n = len(files)
        cal_notes = [c for c in cal_notes if not any(c.split()[1].startswith(k.split()[0][:4]) for k in cal_skip)]
        notes.insert(0, f"Stacked {n} of {len(paths)} frames ({method_name(method)})" +
                     (f"; {rejected / (h * w * 3 * n) * 100:.2f}% of values rejected as outliers"
                      if method == "sigma" else "") + ("; " + ", ".join(cal_notes) if cal_notes else ""))
        notes += sorted(cal_skip)
        return C.to_gamma(np.clip(out, 0, 1)).astype(np.float32), notes
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def method_name(m):
    return next((k for k, v in METHODS.items() if v == m), m)


# ------------------------------------------------------------------ test pictures
def synthetic_sky(w=1200, h=800, seed=0, stars=600, nebula=True, gradient=True, noise=0.006,
                  shift=(0.0, 0.0), turn=0.0, trail=False):
    """A fake night-sky frame (linear light): stars, a red H-alpha nebula with a teal
    OIII core, a light-pollution gradient and noise. The same seed gives the same sky;
    shift / turn move the camera (for alignment tests)."""
    rng = np.random.default_rng(seed)
    big = 1.6
    W, H = int(w * big), int(h * big)
    sx, sy = rng.uniform(0, W, stars), rng.uniform(0, H, stars)
    flux = (rng.pareto(1.6, stars) + 1) * 0.02
    col = np.clip(rng.normal([1.0, 0.95, 0.85], 0.12, (stars, 3)), 0.4, 1.4)
    rng2 = np.random.default_rng(seed * 7919 + 1 + int(shift[0] * 13) + int(shift[1] * 17) + int(turn * 101))
    img = np.zeros((h, w, 3), np.float32)
    # camera pointing: frame pixel (x, y) shows sky point R(turn) @ (x - w/2, y - h/2) + centre + shift
    a = np.radians(turn)
    ca, sa = np.cos(a), np.sin(a)
    fx = ca * (sx - W / 2 - shift[0]) + sa * (sy - H / 2 - shift[1]) + w / 2
    fy = -sa * (sx - W / 2 - shift[0]) + ca * (sy - H / 2 - shift[1]) + h / 2
    sig = 1.3
    for x, y, f, c in zip(fx, fy, flux, col):
        if -10 < x < w + 10 and -10 < y < h + 10:
            x0, x1, y0, y1 = int(max(0, x - 6)), int(min(w, x + 7)), int(max(0, y - 6)), int(min(h, y + 7))
            if x1 <= x0 or y1 <= y0:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1]
            g = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * sig * sig)).astype(np.float32)
            img[y0:y1, x0:x1] += (f * g)[..., None] * c
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if nebula:
        # nebula fixed on the sky: its centre moves with the camera like the stars
        cx = ca * (0.1 * W - shift[0]) + sa * (0.05 * H - shift[1]) + w / 2
        cy = -sa * (0.1 * W - shift[0]) + ca * (0.05 * H - shift[1]) + h / 2
        r2 = ((xx - cx) ** 2 + ((yy - cy) * 1.4) ** 2) / (0.18 * w) ** 2
        ha = 0.05 * np.exp(-r2)
        o3 = 0.02 * np.exp(-r2 * 4)
        img[..., 0] += ha
        img[..., 1] += 0.08 * ha + 0.7 * o3
        img[..., 2] += 0.02 * ha + 0.9 * o3
    sky = np.array([0.045, 0.040, 0.030], np.float32)
    img += sky
    if gradient:
        g = (0.04 * (1 - yy / h) + 0.015 * xx / w)[..., None] * np.array([1.0, 0.75, 0.45], np.float32)
        img += g
    if trail:
        cv2.line(img, (0, int(0.3 * h)), (w - 1, int(0.7 * h)), (0.5, 0.5, 0.5), 2, cv2.LINE_AA)
    img += rng2.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


# ================================================================== Develop steps
# Each step measures what it needs on the small analysis copy of the whole photo
# (so the preview, a crop and the full-size save agree) and is then applied to any
# part of the photo. Input and output are display values (0-1); the work is in
# linear light.

def _norm_xy(shape, ctx, aspect):
    h, w = shape[:2]
    fw = float(ctx.get("full_width", w)) * float(ctx.get("scale", 1.0))
    fh = fw * aspect
    ox, oy = ctx.get("origin", (0, 0))
    xs = ((np.arange(w, dtype=np.float32) + ox + 0.5) / fw) * 2 - 1
    ys = ((np.arange(h, dtype=np.float32) + oy + 0.5) / fh) * 2 - 1
    return xs, ys


def _poly_terms(deg):
    return [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]


def _poly_eval(coef, deg, xs, ys):
    out = np.zeros((len(ys), len(xs)), np.float32)
    for c, (i, j) in zip(coef, _poly_terms(deg)):
        if c:
            out += np.float32(c) * np.outer(ys ** j, xs ** i).astype(np.float32)
    return out


def bg_stats(img, degree=2, grid=24, gradient=True, neutral=True, star_color=True):
    """Light pollution / moonlight gradient: the sky measured in a grid of boxes away
    from stars and nebulae, a smooth surface (polynomial) fitted through them per
    channel, boxes that don't fit (nebula, Milky Way core) dropped and refitted.
    Star colour: the median colour of medium-bright stars after that, made neutral."""
    x = C.to_linear(np.clip(np.asarray(img, np.float32), 0, 1)).astype(np.float32)
    h, w = x.shape[:2]
    aspect = h / w
    lum = luminance(x)
    med, sd = sky_level(lum)
    obj = cv2.GaussianBlur(lum, (0, 0), 2) > med + 3 * sd
    obj = cv2.dilate(obj.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    nx = int(grid)
    ny = max(2, int(round(grid * aspect)))
    pts, vals = [], []
    for by in range(ny):
        for bx in range(nx):
            y0, y1 = by * h // ny, (by + 1) * h // ny
            x0, x1 = bx * w // nx, (bx + 1) * w // nx
            free = ~obj[y0:y1, x0:x1]
            if free.size == 0 or free.mean() < 0.3:
                continue
            v = x[y0:y1, x0:x1][free]
            pts.append((((x0 + x1) / 2) / w * 2 - 1, ((y0 + y1) / 2) / h * 2 - 1))
            vals.append(np.median(v, 0))
    deg = int(degree) if gradient else 0
    terms = _poly_terms(deg)
    if len(pts) < len(terms) + 3:
        deg, terms = 0, _poly_terms(0)
    P = np.asarray(pts, np.float64)
    V = np.asarray(vals, np.float64)
    if len(P) == 0:
        P, V = np.zeros((1, 2)), np.array([[med, med, med]], np.float64)
    A = np.stack([P[:, 0] ** i * P[:, 1] ** j for i, j in terms], 1)
    keep = np.ones(len(P), bool)
    coef = np.zeros((3, len(terms)))
    for _ in range(8):                                  # drop boxes the surface doesn't explain
        for c in range(3):
            coef[c] = np.linalg.lstsq(A[keep], V[keep, c], rcond=None)[0]
        res = (V - A @ coef.T) @ np.array([0.2126, 0.7152, 0.0722])   # brighter than the sky: +
        mad = 1.4826 * np.median(np.abs(res[keep])) + 1e-7
        # nebulae and the Milky Way only ever add light: reject boxes above the surface much sooner
        nk = (res < max(1.5 * mad, 2e-5)) & (res > -max(4 * mad, 2e-5))
        if nk.sum() < max(len(terms) + 2, 0.25 * len(P)) or (nk == keep).all():
            break
        keep = nk
    level = A[keep] @ coef.T
    ped = float(np.median(level)) if neutral else 0.0
    peds = [ped] * 3 if neutral else [float(np.median(level[:, c])) for c in range(3)]
    st = {"deg": deg, "coef": coef.tolist(), "ped": peds, "aspect": aspect, "gains": [1.0, 1.0, 1.0],
          "boxes": int(keep.sum())}
    if star_color:
        xs, ys = _norm_xy(x.shape, {"full_width": w, "scale": 1.0, "origin": (0, 0)}, aspect)
        flat = np.stack([x[..., c] - _poly_eval(coef[c], deg, xs, ys) for c in range(3)], -1)
        stars = find_stars(flat, max_stars=300)
        if len(stars) >= 8:
            sel = stars[len(stars) // 10:]               # not the brightest (often clipped)
            cols = []
            for sx, sy, _ in sel:
                xi, yi = int(round(sx)), int(round(sy))
                patch = flat[max(0, yi - 2):yi + 3, max(0, xi - 2):xi + 3].reshape(-1, 3)
                if patch.size and x[max(0, yi - 2):yi + 3, max(0, xi - 2):xi + 3].max() < 0.95:
                    cols.append(np.clip(patch, 0, None).sum(0))
            if len(cols) >= 8:
                cols = np.asarray(cols)
                cols = cols[cols.min(1) > 0]
                if len(cols) >= 8:
                    ratio = np.median(cols / cols[:, 1:2], 0)
                    g = np.clip(1.0 / np.maximum(ratio, 1e-3), 0.5, 2.0)
                    st["gains"] = [float(v) for v in g / g[1]]
    return st


def op_bg(img, st, ctx):
    x = C.to_linear(np.clip(np.asarray(img, np.float32), 0, 1)).astype(np.float32)
    xs, ys = _norm_xy(x.shape, ctx, float(st["aspect"]))
    out = np.empty_like(x)
    for c in range(3):
        model = _poly_eval(st["coef"][c], int(st["deg"]), xs, ys)
        p = np.float32(st["ped"][c])
        out[..., c] = (x[..., c] - model) * np.float32(st["gains"][c]) + p
    return C.to_gamma(np.clip(out, 0, 1)).astype(np.float32)


def stretch_stats(img, target=0.12, black=2.8):
    """Black point a little under the sky, and the strength of an arcsinh stretch that
    lifts the sky to `target` (faint nebulae come up, bright stars aren't blown)."""
    x = C.to_linear(np.clip(np.asarray(img, np.float32), 0, 1)).astype(np.float32)
    lum = luminance(x)
    bg, sd = sky_level(lum)
    bp = max(0.0, bg - float(black) * sd)
    lb = max((bg - bp) / max(1 - bp, 1e-6), 1e-6)
    lo, hi = np.log(1e-2), np.log(1e6)
    t = float(np.clip(target, 0.02, 0.6))
    for _ in range(60):
        mid = (lo + hi) / 2
        b = np.exp(mid)
        if np.arcsinh(b * lb) / np.arcsinh(b) < t:
            lo = mid
        else:
            hi = mid
    return {"black": bp, "beta": float(np.exp((lo + hi) / 2)), "sky": bg, "noise": sd}


def op_stretch(img, st):
    x = C.to_linear(np.clip(np.asarray(img, np.float32), 0, 1)).astype(np.float32)
    bp = np.float32(st["black"])
    x = np.clip((x - bp) / max(1 - bp, 1e-6), 0, None)
    lum = luminance(x)
    b = np.float32(st["beta"])
    f = np.arcsinh(b * lum) / (np.float32(np.arcsinh(b)) * np.maximum(lum, 1e-7))
    f = np.where(lum > 1e-7, f, b / np.float32(np.arcsinh(b)))
    out = x * f[..., None]
    m = out.max(2, keepdims=True)
    out = np.where(m > 1, out / np.maximum(m, 1e-7), out)       # keep the colour where it would clip
    return np.clip(out, 0, 1).astype(np.float32)


SCNR_MARGIN = 6


def op_scnr(img, amount=1.0):
    """Remove green (Average Neutral): no area greener than the mean of red and blue.
    Decided on a slightly smoothed copy - on single noisy pixels the minimum would
    pull green down everywhere and tint the sky magenta."""
    img = np.asarray(img, np.float32)
    sm = cv2.GaussianBlur(img, (0, 0), 1.5)
    excess = np.maximum(sm[..., 1] - 0.5 * (sm[..., 0] + sm[..., 2]), 0)
    out = img.copy()
    out[..., 1] = np.maximum(img[..., 1] - float(amount) * excess, 0)
    return out


def star_radius(full_width, scale):
    return max(1, int(round(0.0006 * full_width * scale)))


def stars_stats(img, full_width, scale):
    lum = luminance(np.asarray(img, np.float32))
    r = star_radius(full_width, scale)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    th = lum - cv2.morphologyEx(lum, cv2.MORPH_OPEN, k)
    _, sd = sky_level(th)
    return {"thr": float(4 * sd)}


def op_stars(img, st, full_width, scale, amount=0.6):
    """Make stars smaller and dimmer so the nebula stands out (a gentle
    morphological reduction, only where a star was found)."""
    img = np.asarray(img, np.float32)
    lum = luminance(img)
    r = star_radius(full_width, scale)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    opened = cv2.morphologyEx(lum, cv2.MORPH_OPEN, k)
    th = lum - opened
    t = np.float32(max(st["thr"], 1e-4))
    mask = np.clip((th - t) / t, 0, 1)
    mask = cv2.GaussianBlur(cv2.dilate(mask, k), (0, 0), max(0.6, r / 2))
    small = cv2.erode(img, k)
    a = (np.clip(mask, 0, 1) * float(amount))[..., None]
    return (img * (1 - a) + small * a).astype(np.float32)


def star_margin(full_width, scale):
    return 4 * star_radius(full_width, scale) + 4


def nb_stats(img, mode="hoo"):
    """Dual-band filter on a colour camera: H-alpha lands in red, OIII in green and
    blue. OIII is usually much fainter: measure how much to lift it."""
    x = C.to_linear(np.clip(np.asarray(img, np.float32), 0, 1)).astype(np.float32)
    ha = x[..., 0]
    o3 = 0.5 * (x[..., 1] + x[..., 2])
    hb, _ = sky_level(ha)
    ob, _ = sky_level(o3)
    hs = float(np.percentile(ha, 99.5)) - hb
    os_ = float(np.percentile(o3, 99.5)) - ob
    gain = float(np.clip(hs / max(os_, 1e-5), 0.5, 8.0)) if mode == "hoo" else 1.0
    return {"o_gain": gain, "o_bg": ob, "h_bg": hb}


def op_nb(img, st, mode="hoo"):
    x = C.to_linear(np.clip(np.asarray(img, np.float32), 0, 1)).astype(np.float32)
    ha = x[..., 0]
    if mode == "ha":
        out = np.stack([ha, ha, ha], -1)
    else:
        o3 = 0.5 * (x[..., 1] + x[..., 2])
        o3 = (o3 - np.float32(st["o_bg"])) * np.float32(st["o_gain"]) + np.float32(st["h_bg"])
        out = np.stack([ha, o3, o3], -1)
    return C.to_gamma(np.clip(out, 0, 1)).astype(np.float32)


PALETTES = ("foraxx", "goldblue")


def op_palette(img, palette="foraxx"):
    """Colour a stretched bicolour image (H-alpha in red, OIII in blue).
    Foraxx: the green comes from H-alpha where both are strong, from OIII elsewhere
    (Paul Hancock's dynamic palette). Gold-blue: H-alpha gold, OIII blue."""
    img = np.clip(np.asarray(img, np.float32), 0, 1)
    h, o = img[..., 0], img[..., 2]
    if palette == "foraxx":
        ho = h * o
        wgt = np.power(np.maximum(ho, 1e-6), 1 - ho)
        g = wgt * h + (1 - wgt) * o
        return np.stack([h, g, o], -1).astype(np.float32)
    return np.stack([h, 0.6 * h + 0.4 * o, o], -1).astype(np.float32)
