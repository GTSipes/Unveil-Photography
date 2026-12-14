"""Night burst merge: several hand-held shots of one scene -> one cleaner photo,
optionally at a larger size with real detail (no AI, nothing invented).

Pipeline (all classical, after the night-photo research of Dec 2026):
  1. Every RAW frame is cleaned (hot-pixel map, impulse clamp) but NOT noise-reduced.
  2. Frames are lined up on the sharpest one: feature match (ORB) -> homography,
     refined by ECC on a half-size, noise-softened copy.
  3. Robustness: where a frame disagrees with the reference by more than its noise
     explains (people, cars, leaves, a bad alignment), that frame is given less
     weight there, so moving things don't ghost. A second pass also drops single
     values far outside the noise (missed hot pixels, cosmic-ray-like specks).
  4. Merge:
     - same size: the demosaiced frames, lined up and averaged with those weights;
     - 1.5x / 2x: Bayer drizzle (Fruchter & Hook; the same idea as the "handheld
       multi-frame super-resolution" behind phone night modes): every red, green and
       blue photosite of every frame is dropped onto a finer grid where the hand
       shake put it. No demosaicing, no interpolation where samples exist; where a
       colour has no sample nearby, the same-size merge (enlarged) fills in.
  5. White balance, camera colour matrix, BT.709 curve, orientation (as the Clean tab).
  6. Light noise reduction of what is left (or 'High quality': non-local means), and
     for the larger sizes a gentle sharpening of the drizzle's slight softness.

Noise falls about as the square root of the number of frames; detail beyond a
single frame needs small random shifts between frames (hand-held is ideal) and a
static scene.
"""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import ir_hotpixel_fix as H

SIZES = {"Same size": 1.0, "1.5 x larger (more detail)": 1.5, "2 x larger (most detail, big files)": 2.0}
NOISE = {"Off": None, "Light": ("pyr", 0.6, 0.8), "Normal": ("pyr", 1.0, 1.0),
         "High quality (slower)": ("nlm", 1.0, 1.0)}
DZ_G, DZ_RB, DZ_PRIOR = 0.4, 0.5, 0.2   # drizzle footprints (x size, output pixels) and fill-in weight
MIN_MATCH = 0.5               # ECC correlation below this: the frame isn't of the same scene / too blurred


class _RawInfo:
    """The colour fields finish_camera_rgb needs, kept after the RAW file is closed."""

    def __init__(self, raw):
        self.camera_whitebalance = np.asarray(raw.camera_whitebalance, np.float64).copy()
        self.daylight_whitebalance = np.asarray(raw.daylight_whitebalance, np.float64).copy()
        self.rgb_xyz_matrix = np.asarray(raw.rgb_xyz_matrix, np.float64).copy()

        class _S:
            flip = int(getattr(raw.sizes, "flip", 0) or 0)
        self.sizes = _S()


class Frame:
    """One RAW frame: the cleaned 16-bit mosaic (black level off), its colour layout
    and a half-size grey copy for lining up."""

    def __init__(self, path, hotpixel_map=None, raw_wb="as-shot"):
        from ir_color import clean_raw_frame
        self.path = str(path)
        self.name = Path(path).name
        fr = H.RawFrame(Path(path))
        try:
            if not fr.bayer:
                raise ValueError(f"{self.name}: not a Bayer RAW file (burst merge needs RAW photos)")
            clean_raw_frame(fr, hotpixel_map)
            self.u16 = H.bayer_u16(fr.raw)                           # (h, w) uint16, sensor orientation
            cols = np.asarray(fr.raw.raw_colors_visible)
            desc = fr.raw.color_desc.decode() if isinstance(fr.raw.color_desc, bytes) else str(fr.raw.color_desc)
            # channel (0 R, 1 G, 2 B) of each of the 2x2 pattern's photosites
            self.pattern = np.array([[{"R": 0, "G": 1, "B": 2}[desc[int(c)]] for c in row] for row in cols[:2, :2]],
                                    np.int8)
            self.code = H.bayer_code(fr.raw)
            self.info = _RawInfo(fr.raw)
            self.wb = H.resolve_wb(fr.raw, H.parse_raw_wb(raw_wb))
        finally:
            fr.close()
        h, w = self.u16.shape
        self.h, self.w = h - h % 2, w - w % 2
        self._make_grey()

    def _make_grey(self):
        # half size grey from the demosaiced frame: the raw 2x2 cells would put each
        # colour at a different spot, which biases the line-up by tenths of a pixel
        rgb = self.demosaic()[:self.h, :self.w]
        g = cv2.transform(rgb, np.array([[0.25, 0.5, 0.25]], np.float32))
        self.grey = cv2.resize(g, (self.w // 2, self.h // 2), interpolation=cv2.INTER_AREA)
        self.sharp = _sharpness(self.grey)
        self.level = float(np.median(self.grey[::4, ::4])) + 1e-6

    @classmethod
    def from_mosaic(cls, u16, pattern="RGGB", name="frame", info=None, wb=None):
        """A frame from a 16-bit mosaic in memory (tests, or other sources)."""
        self = cls.__new__(cls)
        self.path = self.name = name
        self.u16 = np.ascontiguousarray(u16, np.uint16)
        self.pattern = np.array([[{"R": 0, "G": 1, "B": 2}[c] for c in pattern[:2]],
                                 [{"R": 0, "G": 1, "B": 2}[c] for c in pattern[2:]]], np.int8)
        self.code = H._CV_BAYER[pattern]
        self.info = info
        self.wb = wb
        h, w = self.u16.shape
        self.h, self.w = h - h % 2, w - w % 2
        self._make_grey()
        return self

    def demosaic(self):
        """Camera RGB, float 0..1 of the white range, sensor orientation."""
        u = cv2.copyMakeBorder(self.u16, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)
        rgb = cv2.cvtColor(u, self.code)[4:-4, 4:-4]
        return cv2.multiply(rgb, (1 / 65535.0,) * 3 + (0.0,), dtype=cv2.CV_32F)


def _sharpness(g):
    t = cv2.GaussianBlur(np.sqrt(np.clip(g / (np.percentile(g[::4, ::4], 99.5) + 1e-6), 0, 1)), (0, 0), 1.0)
    lap = cv2.Laplacian(t, cv2.CV_32F, ksize=3)
    return float(np.mean(lap * lap))


def _tone(g, level):
    """Grey copy for comparing frames: brightness-matched, square root (noise about
    even from shadows to highlights), slightly blurred."""
    t = np.sqrt(np.clip(g * (0.18 / level), 0, 4))
    return cv2.GaussianBlur(t.astype(np.float32), (0, 0), 1.2)


# ------------------------------------------------------------------ lining up
def _plausible(Hm, w, h):
    if Hm is None or not np.all(np.isfinite(Hm)):
        return False
    A = Hm[:2, :2] / Hm[2, 2]
    s = math.sqrt(abs(np.linalg.det(A)))
    rot = abs(math.degrees(math.atan2(A[1, 0], A[0, 0])))
    c = np.array([w / 2, h / 2, 1.0])
    p = Hm @ c
    p = p[:2] / p[2]
    persp = np.abs(Hm[2, :2] / Hm[2, 2]).max() * max(w, h)
    return 0.85 < s < 1.18 and rot < 15 and abs(p[0] - w / 2) < 0.3 * w and abs(p[1] - h / 2) < 0.3 * h and persp < 0.08


def align(ref_t, mov_t, work=1400):
    """Homography H (3x3, float64) mapping reference half-size coordinates to the moving
    frame's, and the ECC match 0..1; (None, match) if it can't be lined up.
    A turn-and-shift fit (what hand shake mostly is) is used unless a full perspective
    fit matches clearly better: with noisy night frames the extra freedom otherwise
    costs tenths of a pixel of accuracy (measured: 0.04-0.09 px against 0.17-0.34 px)."""
    h, w = ref_t.shape
    s = min(1.0, work / max(h, w))
    small = (max(8, int(round(w * s))), max(8, int(round(h * s))))
    r = cv2.resize(ref_t, small, interpolation=cv2.INTER_AREA)
    m = cv2.resize(mov_t, small, interpolation=cv2.INTER_AREA)

    def u8(x):
        lo, hi = np.percentile(x, (0.5, 99.5))
        return np.clip((x - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    init = np.eye(2, 3, dtype=np.float32)
    orb = cv2.ORB_create(5000)
    ka, da = orb.detectAndCompute(u8(r), None)
    kb, db = orb.detectAndCompute(u8(m), None)
    if da is not None and db is not None and len(ka) > 20 and len(kb) > 20:
        matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        if len(matches) >= 20:
            pa = np.float32([ka[x.queryIdx].pt for x in matches])
            pb = np.float32([kb[x.trainIdx].pt for x in matches])
            M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if M is not None and inl is not None and int(inl.sum()) >= 15 and \
                    _plausible(np.vstack([M, [0, 0, 1]]), *small):
                init = M.astype(np.float32)
    S = np.diag([s, s, 1.0])

    def ecc(t1, t2, warp, mode, its):
        try:
            return cv2.findTransformECC(t1, t2, warp, mode, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, its,
                                                             1e-6), None, 3)
        except cv2.error:
            return 0.0, warp
    if not init.any() or np.allclose(init, np.eye(2, 3)):
        # no feature match: a quick look on a thumbnail first - another scene is turned
        # away in a fraction of a second instead of after a long fruitless fit
        q = 360 / max(small)
        tq = (max(8, int(small[0] * q)), max(8, int(small[1] * q)))
        cq, _ = ecc(cv2.resize(r, tq, interpolation=cv2.INTER_AREA), cv2.resize(m, tq, interpolation=cv2.INTER_AREA),
                    np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, 40)
        if cq < 0.6 * MIN_MATCH:
            return None, float(cq)

    def up(W):                                        # small-size warp -> half-size homography
        W = np.vstack([W, [0, 0, 1]]) if W.shape[0] == 2 else W
        return np.linalg.inv(S) @ W.astype(np.float64) @ S
    cc, we = ecc(r, m, init, cv2.MOTION_EUCLIDEAN, 100)
    if cc < 0.6 * MIN_MATCH:                           # clearly another scene: don't spend longer on it
        return None, float(cc)
    cch, wh = ecc(r, m, np.vstack([we, [0, 0, 1]]).astype(np.float32), cv2.MOTION_HOMOGRAPHY, 60)
    use_h = cch > cc + 0.004 and _plausible(up(wh), w, h)
    best, best_cc = (up(wh), cch) if use_h else (up(we), cc)
    if s < 1.0:                                        # a few refining steps at the full half size
        if use_h:
            c2, w2 = ecc(ref_t, mov_t, best.astype(np.float32), cv2.MOTION_HOMOGRAPHY, 20)
            cand = w2.astype(np.float64)
        else:
            c2, w2 = ecc(ref_t, mov_t, best[:2].astype(np.float32), cv2.MOTION_EUCLIDEAN, 20)
            cand = np.vstack([w2, [0, 0, 1]]).astype(np.float64)
        if c2 > 0 and _plausible(cand, w, h):
            best, best_cc = cand, c2
    if best_cc < MIN_MATCH or not _plausible(best, w, h):
        return None, float(best_cc)
    return best / best[2, 2], float(best_cc)


def _to_full(Hh):
    """Half-size homography -> full-size (half pixel i covers full pixels 2i, 2i+1)."""
    S = np.array([[2.0, 0, 0.5], [0, 2.0, 0.5], [0, 0, 1.0]])
    return S @ Hh @ np.linalg.inv(S)


# ------------------------------------------------------------------ robustness
def _motion_weight(ref_t, mov_t_warped, valid, k=3.0):
    """0..1 per half-size pixel: 1 where the lined-up frame agrees with the reference
    within its noise, falling to 0 where something moved (or lined up badly)."""
    d = cv2.GaussianBlur(ref_t - mov_t_warped, (0, 0), 2.0)
    d = np.abs(d)
    v = d[valid] if valid.any() else d.ravel()
    sd = 1.4826 * float(np.median(v[::7] if v.size > 100000 else v)) + 1e-4
    x = np.maximum(d - k * sd, 0) / (k * sd)
    w = np.exp(-(x * x) * 4.0).astype(np.float32)
    # rejection spreads a little: the edges of a moving thing go too
    w = cv2.erode(w, np.ones((5, 5), np.uint8))
    w = cv2.GaussianBlur(w, (0, 0), 2.0)
    w[~valid] = 0
    return w


# ------------------------------------------------------------------ main
def merge(paths, hotpixel_map=None, size=1.0, noise="Normal", raw_wb="as-shot", sharpen=True,
          motion=True, progress=None, stop=None, log=None):
    """Merge a hand-held burst of RAW photos. Returns (uint16 RGB image, notes)."""
    paths = list(paths)
    if len(paths) < 2:
        raise ValueError("choose at least two shots of the same scene")
    frames = []
    for k, p in enumerate(paths):
        if stop is not None and stop():
            raise RuntimeError("stopped")
        if progress:
            progress(0.25 * k / len(paths))
        frames.append(Frame(p, hotpixel_map, raw_wb))
    return merge_frames(frames, size, noise, sharpen, motion, progress, stop, log)


def merge_frames(frames, size=1.0, noise="Normal", sharpen=True, motion=True, progress=None, stop=None,
                 log=None, finish=True):
    """The merge itself, on loaded Frames. finish=False: returns (camera RGB float in
    the reference frame's sensor orientation, at the chosen size, notes) - no colour,
    curve, noise reduction or sharpening (for tests)."""
    t0 = time.time()
    size = float(size)
    notes = []
    n_in = len(frames)

    def step(f, msg=None):
        if stop is not None and stop():
            raise RuntimeError("stopped")
        if progress:
            progress(min(1.0, f))
        if msg and log:
            log(msg)
    shape = (frames[0].h, frames[0].w)
    same = [f for f in frames if (f.h, f.w) == shape]
    if len(same) < len(frames):
        notes.append(f"{len(frames) - len(same)} photo(s) left out - a different size from the first")
    frames = same
    # the sharpest shot is the reference - unless it isn't of the same scene as the
    # rest (then the next sharpest is tried)
    order = sorted(range(len(frames)), key=lambda i: -frames[i].sharp)
    best_try = None
    tones = {}
    failed = set()                                     # pairs already found not to line up
    for attempt, ref_i in enumerate(order[:3]):
        ref = frames[ref_i]
        hh, hw = ref.grey.shape
        ref_t = _tone(ref.grey, ref.level)
        lnotes = [f"Reference (sharpest): {ref.name}" if attempt == 0 else
                  f"Reference: {ref.name} (the sharpest shot{'s' if attempt > 1 else ''} didn't match the rest)"]
        used = []                                      # (frame, H full ref->frame, gain, weight half-size)
        for k, f in enumerate(frames):
            step(0.25 + 0.15 * k / len(frames))
            if f is ref:
                used.append((f, np.eye(3), 1.0, np.ones((hh, hw), np.float32)))
                continue
            if frozenset((ref_i, k)) in failed:
                lnotes.append(f"{f.name}: left out - couldn't be lined up")
                continue
            mov_t = tones.get(k)
            if mov_t is None:
                mov_t = tones[k] = _tone(f.grey, f.level)
            Hh, cc = align(ref_t, mov_t)
            if Hh is None:
                failed.add(frozenset((ref_i, k)))
                lnotes.append(f"{f.name}: left out - couldn't be lined up (match {cc:.2f})")
                continue
            warped = cv2.warpPerspective(f.grey, Hh, (hw, hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
            valid = warped >= 0
            both = valid & (ref.grey > 0.002) & (ref.grey < 0.9) & (warped < 0.9)
            gain = float(np.median(ref.grey[both]) / max(np.median(warped[both]), 1e-6)) if both.sum() > 1000 else 1.0
            wt = (_motion_weight(ref_t, _tone(np.where(valid, warped, 0) * gain, ref.level), valid)
                  if motion else valid.astype(np.float32))
            kept = float(wt[valid].mean()) if valid.any() else 0.0
            shift = _to_full(Hh) @ np.array([ref.w / 2, ref.h / 2, 1.0])
            shift = shift[:2] / shift[2] - (ref.w / 2, ref.h / 2)
            lnotes.append(f"{f.name}: lined up (match {cc:.2f}, moved {math.hypot(*shift):.1f} px"
                          + (f", brightness x{gain:.2f}" if abs(gain - 1) > 0.03 else "")
                          + (f", {100 * (1 - kept):.0f}% left out for movement" if kept < 0.97 else "") + ")")
            used.append((f, _to_full(Hh), gain, wt))
        if best_try is None or len(used) > len(best_try[1]):
            best_try = (ref, used, lnotes)
        if len(used) - 1 >= max(1, (len(frames) - 1) // 2):     # at least half the others match it
            break
    ref, used, lnotes = best_try
    hh, hw = ref.grey.shape
    if len(used) < 2:
        raise ValueError("fewer than two shots could be lined up - are they of the same scene?")
    if lnotes[0].startswith("Reference:") and ref is frames[order[0]]:
        lnotes[0] = f"Reference (sharpest): {ref.name}"
    notes += lnotes

    h, w = ref.h, ref.w
    # ---- pass 1 and 2: same-size merge of the demosaiced frames
    def warped_rgb(f, Hf, gain):
        rgb = f.demosaic()[:h, :w]
        if f is not ref:
            rgb = cv2.warpPerspective(rgb, Hf, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if gain != 1.0:
            rgb *= gain
        return rgb

    def full_w(wt):
        return cv2.resize(wt, (w, h), interpolation=cv2.INTER_LINEAR)

    acc = np.zeros((h, w, 3), np.float32)
    den = np.zeros((h, w), np.float32)
    for k, (f, Hf, gain, wt) in enumerate(used):
        step(0.4 + 0.15 * k / len(used))
        W = full_w(wt)
        acc += warped_rgb(f, Hf, gain) * W[..., None]
        den += W
    mean1 = acc / np.maximum(den, 1e-6)[..., None]
    # pass 2: single values far outside the noise are dropped (the reference is never doubted)
    lum1 = mean1.mean(2)
    acc[:] = 0
    den2 = np.zeros((h, w), np.float32)
    rej = 0
    sig = None
    for k, (f, Hf, gain, wt) in enumerate(used):
        step(0.55 + 0.15 * k / len(used))
        W = full_w(wt)
        rgb = warped_rgb(f, Hf, gain)
        if f is not ref and len(used) >= 3:
            r = np.abs(rgb - mean1).max(2)
            if sig is None:
                sig = _noise_curve(r, lum1, W)
            bad = r > 4.0 * np.interp(lum1, *sig)
            rej += int((bad & (W > 0.5)).sum())
            W = np.where(bad, 0, W)
        acc += rgb * W[..., None]
        den2 += W
    merged = np.where(den2[..., None] > 1e-3, acc / np.maximum(den2, 1e-6)[..., None], mean1)
    del acc, mean1
    n_eff = float(np.median(den2[::8, ::8]))
    notes.insert(1, f"Merged {len(used)} of {n_in} shots; typically {n_eff:.1f} shots' worth at each "
                    f"pixel (noise about {1 / math.sqrt(max(n_eff, 1)):.2f} x a single shot)"
                 + (f"; {rej / (h * w) * 100:.3f}% of values dropped as outliers" if rej else ""))

    # ---- larger: Bayer drizzle
    if size > 1.0:
        step(0.7)
        cam = drizzle(used, merged, size, progress=lambda x: step(0.7 + 0.2 * x))
        notes.append(f"Detail: every photosite of every shot placed on a {size:g}x finer grid (drizzle)")
    else:
        cam = merged
    del merged
    if not finish:
        return cam, notes
    step(0.9)
    out = H.finish_camera_rgb(cam, ref.info, 16, wb=ref.wb, in_scale=1.0)
    del cam
    b = int(round(10 * size))
    if min(out.shape[:2]) > 4 * b:
        out = np.ascontiguousarray(out[b:-b, b:-b])
    # ---- finish
    kind = NOISE.get(noise)
    if kind is not None:
        method, s_, c_ = kind
        lv = 4 + (1 if size > 1.2 else 0)               # larger sizes: the grain is coarser in pixels
        fn = (lambda x: H.denoise_hq(x, s_, c_)) if method == "nlm" else (lambda x: H.denoise(x, s_, c_, levels=lv))
        out = H.in_bands(fn, out)
        notes.append(f"Noise reduction after merging: {noise}")
    if sharpen and size > 1.0:
        out = H.in_bands(lambda x: _sharpen(x, 0.5 * size), out, margin=32)
        notes.append("Gentle sharpening for the larger size")
    step(1.0)
    notes.append(f"{out.shape[1]} x {out.shape[0]} pixels, {time.time() - t0:.0f} s")
    return out, notes


def _noise_curve(r, lum, W, bins=12):
    """Robust spread of the residuals as a function of brightness: (levels, sigmas)."""
    s = (slice(None, None, 3), slice(None, None, 3))
    r, lum, W = r[s], lum[s], W[s]
    ok = W > 0.5
    r, lum = r[ok], lum[ok]
    if r.size < 1000:
        return np.array([0.0, 1.0]), np.array([1.0, 1.0])
    edges = np.quantile(lum, np.linspace(0, 1, bins + 1))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (lum >= lo) & (lum <= hi)
        if m.sum() > 100:
            xs.append(float(np.median(lum[m])))
            ys.append(1.4826 * float(np.median(r[m])) + 1e-4)
    return np.array(xs), np.maximum.accumulate(np.array(ys)) if len(ys) else np.array([1.0])


def _sharpen(img, radius, amount=0.5):
    """Unsharp mask on brightness only (no colour fringes)."""
    maxv = 65535.0 if img.dtype == np.uint16 else 255.0
    f = img.astype(np.float32) / maxv
    y = f.mean(2)
    d = y - cv2.GaussianBlur(y, (0, 0), radius)
    out = f + (amount * d)[..., None]
    return np.clip(out * maxv + 0.5, 0, maxv).astype(img.dtype)


# ------------------------------------------------------------------ drizzle
_YW = np.array([[0.25, 0.5, 0.25]], np.float32)


def drizzle(used, fallback, size, band_rows=384, progress=None, chroma_from_merge=None):
    """Bayer drizzle onto a grid `size` times finer than the reference frame.
    used: [(frame, H full-size ref->frame, gain, motion weight half-size)].
    fallback: the same-size merge (camera RGB, float), used where a colour has no
    photosite close by. chroma_from_merge: take the colour from the enlarged
    same-size merge and only the brightness detail from the drizzle (default: with
    fewer than 8 frames). Returns camera RGB float at the larger size."""
    if chroma_from_merge is None:
        chroma_from_merge = len(used) < 8
    ref = used[0][0] if np.allclose(used[0][1], np.eye(3)) else next(f for f, Hf, _, _ in used if np.allclose(Hf, np.eye(3)))
    h, w = ref.h, ref.w
    oh, ow = int(round(h * size)), int(round(w * size))
    out = np.empty((oh, ow, 3), np.float32)
    # Gaussian footprint per colour (output pixels): green has twice the photosites
    sig = {0: DZ_RB * size, 1: DZ_G * size, 2: DZ_RB * size}
    margin = int(math.ceil(3 * max(sig.values()))) + 2
    # how strongly the enlarged same-size merge counts where samples are sparse
    prior = DZ_PRIOR
    inv = [(f, np.linalg.inv(Hf), gain, wt) for f, Hf, gain, wt in used]
    planes = [np.ascontiguousarray(fallback[..., c]) for c in range(3)]
    done = [0]
    lock = threading.Lock()

    def band(b0):
        b1 = min(oh, b0 + band_rows)
        a0, a1 = max(0, b0 - margin), min(oh, b1 + margin)
        bh = a1 - a0
        num = np.zeros((3, bh * ow), np.float64)
        den = np.zeros((3, bh * ow), np.float64)
        # reference rows this band covers (output y -> ref y)
        ry0 = (a0 + 0.5) / size - 0.5
        ry1 = (a1 - 0.5) / size - 0.5
        for f, Hi, gain, wt in inv:
            Hf = np.linalg.inv(Hi)                                   # ref -> frame
            corners = np.array([[0, ry0, 1], [w, ry0, 1], [0, ry1, 1], [w, ry1, 1]], np.float64).T
            fc = Hf @ corners
            fy = fc[1] / fc[2]
            fy0 = max(0, int(math.floor(fy.min())) - 2)
            fy1 = min(f.h, int(math.ceil(fy.max())) + 3)
            if fy1 <= fy0:
                continue
            fy0 -= fy0 % 2
            for pi in (0, 1):
                for pj in (0, 1):
                    c_ = int(f.pattern[pi, pj])            # this sub-grid of photosites is one colour
                    ys = np.arange(fy0 + pi, fy1, 2, dtype=np.float32)[:, None]
                    xs = np.arange(pj, f.w, 2, dtype=np.float32)[None, :]
                    if ys.size == 0 or xs.size == 0:
                        continue
                    vals = f.u16[fy0 + pi:fy1:2, pj:f.w:2].astype(np.float32) * np.float32(gain / 65535.0)
                    # frame -> reference coordinates (pixel centres)
                    Z = Hi[2, 0] * xs + Hi[2, 1] * ys + np.float32(Hi[2, 2])
                    X = ((Hi[0, 0] * xs + Hi[0, 1] * ys + np.float32(Hi[0, 2])) / Z).astype(np.float32)
                    Y = ((Hi[1, 0] * xs + Hi[1, 1] * ys + np.float32(Hi[1, 2])) / Z).astype(np.float32)
                    # motion weight there, and the outlier check against the same-size merge
                    wgt = cv2.remap(wt, X * 0.5 - 0.25, Y * 0.5 - 0.25, cv2.INTER_NEAREST,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    ev = cv2.remap(planes[c_], X, Y, cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
                    tol = 3 * (0.02 + 0.25 * ev)                # generous: noise at ISO 6400 is big
                    wgt = np.where(np.abs(vals - ev) > tol, 0, wgt)
                    U = (X + 0.5) * size - 0.5
                    V = (Y + 0.5) * size - 0.5 - a0
                    inside = (wgt > 0.01) & (V > -1) & (V < bh) & (U > -1) & (U < ow)
                    if not inside.any():
                        continue
                    U, V, vals, wgt = U[inside], V[inside], vals[inside], wgt[inside]
                    u0 = np.floor(U)
                    v0 = np.floor(V)
                    du = U - u0
                    dv = V - v0
                    u0 = u0.astype(np.int64)
                    v0 = v0.astype(np.int64)
                    idx_all, kw_all, val_all = [], [], []
                    for oy, ox, kw in ((0, 0, (1 - du) * (1 - dv)), (0, 1, du * (1 - dv)),
                                       (1, 0, (1 - du) * dv), (1, 1, du * dv)):
                        uu, vv = u0 + ox, v0 + oy
                        ok = (uu >= 0) & (uu < ow) & (vv >= 0) & (vv < bh)
                        idx_all.append(vv[ok] * ow + uu[ok])
                        kw_all.append((kw * wgt)[ok])
                        val_all.append(vals[ok])
                    idx = np.concatenate(idx_all)
                    kk = np.concatenate(kw_all)
                    num[c_] += np.bincount(idx, weights=kk * np.concatenate(val_all), minlength=bh * ow)
                    den[c_] += np.bincount(idx, weights=kk, minlength=bh * ow)
        # enlarged same-size merge for these rows
        M = np.array([[size, 0, (size - 1) / 2], [0, size, (size - 1) / 2 - a0]], np.float64)
        fb = cv2.warpAffine(fallback, M, (ow, bh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        dz = np.empty((bh, ow, 3), np.float32)
        for c_ in range(3):
            n_ = cv2.GaussianBlur(num[c_].reshape(bh, ow).astype(np.float32), (0, 0), sig[c_])
            d_ = cv2.GaussianBlur(den[c_].reshape(bh, ow).astype(np.float32), (0, 0), sig[c_])
            # weight of the prior: a fraction of the typical sample weight of this colour
            p = prior * (float(np.median(d_[d_ > 0])) if np.any(d_ > 0) else 1.0)
            dz[..., c_] = (n_ + p * fb[..., c_]) / (d_ + p)
        if chroma_from_merge:
            # detail (brightness) from the drizzle, colour from the same-size merge: red and
            # blue photosites are sparse on the fine grid, so their own colour is noisy
            # until there are many frames, and the eye sees detail in brightness anyway
            yd = cv2.transform(dz, _YW)
            yf = cv2.transform(fb, _YW)
            dz = fb * (np.maximum(yd, 0) / np.maximum(yf, 1e-5))[..., None]
            low = yf < 1e-4
            if low.any():
                dz[low] = fb[low]
        out[b0:b1] = dz[b0 - a0:b1 - a0]
        with lock:
            done[0] += b1 - b0
            if progress:
                progress(done[0] / oh)

    # bands on a few threads (numpy and OpenCV let go of the interpreter lock for big arrays)
    workers = max(1, min(4, (os.cpu_count() or 2) - 1))
    starts = list(range(0, oh, band_rows))
    if workers > 1 and len(starts) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers, thread_name_prefix="drizzle") as ex:
            list(ex.map(band, starts))
    else:
        for b0 in starts:
            band(b0)
    return out
