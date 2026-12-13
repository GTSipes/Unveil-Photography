"""Focus / blur check for the IR Hotpixel Cleaner.

Flags photos where *nothing* is in focus. A photo passes if any part of it is
sharp, so shallow depth of field, soft backgrounds and slightly soft shots are
not flagged. Night / astro frames and near-black frames are never flagged.

How it works (on a ~1000 px grey copy of the photo, from the camera's own
JPEG preview for raw files, so it is fast):
  * Isolated bright pixels (hot pixels, stars) are removed with a 3x3 median.
  * The photo is cut into a grid of tiles. In each tile, and in four directions
    (across, down, both diagonals), it measures how much of the pixel-to-pixel
    variation survives a deliberate 9-pixel blur in that direction (the
    no-reference blur measure of Crete-Roffet et al., 2007). Sharp detail is
    destroyed by the extra blur; detail that is already blurred is not. The
    measure is a ratio, so it doesn't depend on contrast - which matters for
    low-contrast infrared photos.
  * A tile is as sharp as its blurriest direction (motion blur / camera shake
    only blurs one way). Tiles with almost no structure are ignored.
  * The photo's score is its second-sharpest tile (one lucky tile is not
    enough), 0-100: about 100 = crisp, 75 = slightly soft, 50 = soft,
    20 = clearly out of focus, under 10 = nothing recognisable.
  * Blur in mostly one direction is labelled "motion blur" (often intentional:
    panning, ICM) instead of "out of focus".

Per-camera models: each camera model (read from the photo's EXIF data) can
have its own settings file - how strict to be, and later, a model trained on
your own keep/delete decisions for that camera. Photos from cameras without
their own file use the built-in settings.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

VERSION = 4
WORK_SIZE = 1000          # long side of the analysed copy, px
GRID = (8, 6)             # tiles across, down (landscape; swapped for portrait)

# Thresholds on the 0-100 score, checked on D90 (NEF/JPEG) and Canon photos with
# added blur: Gaussian blur at the analysed size sigma 1 -> ~75, 2 -> ~50, 4 -> ~22, 8 -> ~7.
DEFAULT_SENSITIVITY = 50  # 0 = flag only the very worst, 100 = flag anything soft
FLAG_AT = {0: 15.0, 50: 30.0, 100: 50.0}   # score below this = flagged, by sensitivity
MOTION_AT = 0.30          # direction imbalance above this = motion blur
EXTRAS_VERSION = 1        # EXIF, fingerprint and face measurements stored next to the analysis
BURST_GAP = 2.0           # frames this close in time are one burst (even if zoomed/reframed)
SERIES_GAP = 10.0         # repeated shots of the same scene a little further apart ...
SERIES_HASH = 10          # ... with fingerprints this similar (differing bits of 64)
BURST_REL = 0.85          # a frame below 85% of the sharpest comparable frame is "softer than the others"
BURST_EXPOSURE = 1.8      # only frames within 1.8x of each other's brightness are compared
BURST_MIN_DROP = 8.0      # ... and at least this many points below it
FACE_REL = 0.5            # faces below half the photo's score: focus missed the subject
SUBJECT_FACE = 0.003      # face box area (fraction of the frame) that counts as the subject
STRUCTURE_AT = 0.25       # contrast of large shapes that makes "no detail" mean "blurry"

JPEG_EXT = {".jpg", ".jpeg"}
RAW_EXT = {".nef", ".nrw", ".dng", ".cr2", ".cr3", ".arw", ".orf", ".rw2", ".pef", ".raf"}
OTHER_EXT = {".tif", ".tiff", ".png"}
IMAGE_EXT = JPEG_EXT | RAW_EXT | OTHER_EXT


def flag_threshold(sensitivity=DEFAULT_SENSITIVITY):
    s = max(0.0, min(100.0, float(sensitivity)))
    if s <= 50:
        return FLAG_AT[0] + (FLAG_AT[50] - FLAG_AT[0]) * s / 50
    return FLAG_AT[50] + (FLAG_AT[100] - FLAG_AT[50]) * (s - 50) / 50


# ------------------------------------------------------------------ loading

def _decode(buf, long_side):
    """Decode a JPEG at the smallest of 1/4, 1/2, full size that is at least ~long_side."""
    img = None
    for flag in (cv2.IMREAD_REDUCED_GRAYSCALE_4, cv2.IMREAD_REDUCED_GRAYSCALE_2, cv2.IMREAD_GRAYSCALE):
        img = cv2.imdecode(buf, flag)
        if img is None or max(img.shape) >= long_side * 0.9:
            break
    return img


def load_grey(path, long_side=WORK_SIZE):
    """A grey float32 copy (0..1) of the photo, long side about `long_side` px."""
    p = Path(path)
    ext = p.suffix.lower()
    img = None
    if ext in RAW_EXT:
        # raw files carry the camera's own JPEG preview (full size on the D90)
        blob = raw_preview_bytes(p)
        if blob is not None:
            img = _decode(np.frombuffer(blob, np.uint8), long_side)
        if img is None:
            img = _largest_preview_scan(p.read_bytes())
    elif ext in JPEG_EXT:
        img = _decode(np.fromfile(str(p), np.uint8), long_side)
    else:
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"can't read {p.name}")
    img = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img


def raw_orientation(path):
    """EXIF Orientation (1-8) of a TIFF-based raw file (NEF, DNG...), or 1. The
    preview JPEG inside a raw file is stored unrotated; this says how to turn it."""
    import struct
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            if head[:2] not in (b"II", b"MM"):
                return 1
            bo = "<" if head[:2] == b"II" else ">"
            fh.seek(struct.unpack(bo + "I", head[4:8])[0])
            n = struct.unpack(bo + "H", fh.read(2))[0]
            raw = fh.read(12 * min(n, 500))
            for k in range(min(n, 500)):
                tag, typ = struct.unpack(bo + "HH", raw[12 * k:12 * k + 4])
                if tag == 0x0112:
                    o = struct.unpack(bo + "H", raw[12 * k + 8:12 * k + 10])[0]
                    return o if 1 <= o <= 8 else 1
    except Exception:
        pass
    return 1


def orient_image(img, o):
    """Turn/flip an image stored with EXIF orientation `o` so it shows upright."""
    if o == 2:
        return cv2.flip(img, 1)
    if o == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if o == 4:
        return cv2.flip(img, 0)
    if o == 5:
        return cv2.transpose(img)
    if o == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if o == 7:
        return cv2.rotate(cv2.transpose(img), cv2.ROTATE_180)
    if o == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _orient_point(x, y, o):
    return {2: (1 - x, y), 3: (1 - x, 1 - y), 4: (x, 1 - y), 5: (y, x),
            6: (1 - y, x), 7: (1 - y, 1 - x), 8: (y, 1 - x)}.get(o, (x, y))


def orient_box(box, o, inverse=False):
    """A box (x0, y0, x1, y1 as fractions) on the stored image, moved to where it is on
    the upright image (or back, with inverse=True)."""
    if o in (None, 1):
        return tuple(box[:4]) + tuple(box[4:])
    if inverse:
        o = {6: 8, 8: 6}.get(o, o)
    (ax, ay), (bx, by) = _orient_point(box[0], box[1], o), _orient_point(box[2], box[3], o)
    return (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)) + tuple(box[4:])


def display_orientation(path):
    """How a stored box of this photo must be turned for display: raw files are
    measured on their unrotated preview; JPEG/TIFF are read already upright."""
    return raw_orientation(path) if Path(path).suffix.lower() in RAW_EXT else 1


def raw_preview_bytes(path):
    """The largest JPEG preview inside a TIFF-based raw file (NEF, DNG, CR2, ARW...),
    read without loading the whole raw file: walks IFD0 and its sub-IFDs for
    JPEGInterchangeFormat (0x0201/0x0202) entries."""
    import struct
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
            if head[:2] not in (b"II", b"MM"):
                return None
            bo = "<" if head[:2] == b"II" else ">"
            first = struct.unpack(bo + "I", head[4:8])[0]
            found, seen, todo = [], set(), [first]
            while todo and len(seen) < 12:
                off = todo.pop()
                if off in seen or off <= 0:
                    continue
                seen.add(off)
                fh.seek(off)
                n = struct.unpack(bo + "H", fh.read(2))[0]
                if n > 500:
                    continue
                raw = fh.read(12 * n + 4)
                tags = {}
                for k in range(n):
                    tag, typ, cnt = struct.unpack(bo + "HHI", raw[12 * k:12 * k + 8])
                    val = raw[12 * k + 8:12 * k + 12]
                    if tag == 0x014A:                    # SubIFDs
                        if cnt == 1:
                            todo.append(struct.unpack(bo + "I", val)[0])
                        else:
                            p = fh.tell()
                            fh.seek(struct.unpack(bo + "I", val)[0])
                            todo.extend(struct.unpack(bo + f"{cnt}I", fh.read(4 * cnt)))
                            fh.seek(p)
                    elif tag in (0x0201, 0x0202):
                        tags[tag] = struct.unpack(bo + ("H" if typ == 3 else "I"), val[:2] if typ == 3 else val)[0]
                if 0x0201 in tags and tags.get(0x0202, 0) > 10000:
                    found.append((tags[0x0202], tags[0x0201]))
                nxt = struct.unpack(bo + "I", raw[12 * n:12 * n + 4])[0]
                if nxt:
                    todo.append(nxt)
            if not found:
                return None
            ln, off = max(found)
            fh.seek(off)
            return fh.read(ln)
    except (OSError, struct.error):
        return None


def _largest_preview_scan(data):
    """Try every JPEG embedded in a raw file and keep the biggest that decodes."""
    best, i = None, 0
    while True:
        s = data.find(b"\xff\xd8\xff", i)
        if s < 0:
            break
        im = cv2.imdecode(np.frombuffer(data[s:s + 30_000_000], np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if im is not None and (best is None or im.size > best.size):
            best = im
        i = s + 3
    return best


# ------------------------------------------------------------------ analysis

_KERNELS = None


def _kernels(n=9):
    global _KERNELS
    if _KERNELS is None:
        k0 = np.ones((1, n), np.float32) / n
        k2 = np.eye(n, dtype=np.float32) / n
        _KERNELS = [k0, k0.T.copy(), k2, np.fliplr(k2).copy()]
    return _KERNELS


def _diffs(x, d):
    """Absolute neighbour differences in direction d (0 across, 1 down, 2/3 diagonals)."""
    if d == 0:
        return np.abs(x[:-1, 1:] - x[:-1, :-1])
    if d == 1:
        return np.abs(x[1:, :-1] - x[:-1, :-1])
    if d == 2:
        return np.abs(x[1:, 1:] - x[:-1, :-1])
    return np.abs(x[1:, :-1] - x[:-1, 1:])


def _grid(shape, grid=GRID):
    h, w = shape
    gx, gy = grid if w >= h else grid[::-1]
    return np.linspace(0, h - 1, gy + 1).astype(int), np.linspace(0, w - 1, gx + 1).astype(int)


def _tile_sums(a, ys, xs):
    """Sum of `a` over each tile, via an integral image."""
    ii = cv2.integral(a.astype(np.float64))
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    tot = ii[Y, X]
    return tot[1:, 1:] - tot[:-1, 1:] - tot[1:, :-1] + tot[:-1, :-1]


def _blur_maps(g, grid=GRID, floor=1.5 / 255):
    """Per tile and direction: blur (0 sharp .. 1 blurry) and mean variation.
    Differences smaller than `floor` (8-bit rounding steps, faint noise) are
    ignored - otherwise the rounding of a smooth, blurry JPEG looks like detail."""
    ys, xs = _grid((g.shape[0] - 1, g.shape[1] - 1), grid)
    area = np.diff(ys)[:, None] * np.diff(xs)[None, :]
    B, S = [], []
    for d, k in enumerate(_kernels()):
        df = np.maximum(_diffs(g, d) - floor, 0)
        db = np.maximum(_diffs(cv2.filter2D(g, -1, k, borderType=cv2.BORDER_REFLECT), d) - floor / 3, 0)
        sf = _tile_sums(df, ys, xs)
        sv = _tile_sums(np.maximum(0, df - db), ys, xs)
        B.append((sf - sv) / np.maximum(sf, 1e-9))
        S.append(sf / np.maximum(area, 1))
    return np.array(B, np.float32), np.array(S, np.float32), ys, xs


SHARP_REF = 0.70          # 1 - blur of a crisp photo at the analysed size
NOISE_FLOOR = 1.5         # neighbour differences below this many x the noise (before the median filter) are noise
NOISE_ISO = 1600          # photos checked before the noise floor existed are re-checked from this ISO
_LAPK = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(g, tile=32, q=20):
    """Noise of a grey image (0..1 floats): Immerkaer's estimate in each tile, taken
    from the smoother tiles (a low percentile) so edges and texture don't count;
    nearly black or white tiles are left out (clipping hides noise there)."""
    c = np.abs(cv2.filter2D(g, -1, _LAPK, borderType=cv2.BORDER_REFLECT))
    h, w = g.shape
    h, w = h - h % tile, w - w % tile
    if h < tile or w < tile:
        return float(np.median(c)) / (0.6745 * 6.0)
    ct = c[:h, :w].reshape(h // tile, tile, w // tile, tile).transpose(0, 2, 1, 3).reshape(-1, tile * tile)
    m = g[:h, :w].reshape(h // tile, tile, w // tile, tile).mean((1, 3)).ravel()
    ok = (m > 0.03) & (m < 0.97)
    if ok.sum() < 8:
        ok[:] = True
    return float(np.percentile(np.median(ct[ok], axis=1), q)) / (0.6745 * 6.0)


def analyse(grey):
    """Score one grey image (0..1 floats). Returns a dict of measurements (the
    "features" a per-camera model can be trained on later); see `classify`."""
    u8 = (np.clip(grey, 0, 1) * 255).astype(np.uint8)
    sig = noise_sigma(u8.astype(np.float32) / 255)       # before the median filter softens it
    g = cv2.medianBlur(u8, 3).astype(np.float32) / 255
    # dark or flat exposures (indoor IR, dusk) have their detail squeezed into a few
    # grey levels; stretch them (up to 4x) so their detail can be judged like any other
    lo, hi = np.percentile(g, (0.5, 99.5))
    gain = 1.0
    if hi - lo > 0.01:
        gain = float(min(4.0, max(1.0, 0.9 / (hi - lo))))
        g = np.clip((g - lo) * gain, 0, 1)
    h, w = g.shape
    # high-ISO grain looks like fine detail: differences at the grain's level are
    # ignored, so a soft but grainy photo isn't called sharp (clean photos: no change)
    sig *= gain
    B, S, ys, xs = _blur_maps(g, floor=max(1.5 / 255, NOISE_FLOOR * sig))
    # tiles with structure: mean neighbour difference above a noise-ish floor
    textured = S.max(0) > 0.004
    sharp_dir = 1 - B                                   # per direction
    tile_sharp = np.where(textured, sharp_dir.min(0), 0.0)
    tiles = np.clip(tile_sharp / SHARP_REF * 100, 0, 100)
    n_tex = int(textured.sum())
    srt = np.sort(tiles, axis=None)[::-1]
    score = float(srt[1]) if n_tex >= 2 else float(srt[0])
    by, bx = np.unravel_index(int(np.argmax(tiles)), tiles.shape)
    best_box = (int(xs[bx]) / w, int(ys[by]) / h, int(xs[bx + 1]) / w, int(ys[by + 1]) / h)

    # direction imbalance: compare opposite directions of the same kind (across vs
    # down, diagonal vs diagonal) so the diagonal step length doesn't bias it
    if n_tex:
        ds = [float(sharp_dir[d][textured].mean()) for d in range(4)]
    else:
        ds = [0.0] * 4
    a_ax = abs(ds[0] - ds[1]) / max(ds[0], ds[1], 1e-6)
    a_dg = abs(ds[2] - ds[3]) / max(ds[2], ds[3], 1e-6)
    anis = max(a_ax, a_dg)
    worst = int(np.argmin(ds)) if n_tex else 0
    angle = (0, 90, 45, 135)[worst]                    # direction the detail was smeared in

    # large-scale shapes: contrast of a tiny copy. A photo with clear shapes but no
    # textured tile is blurry, not blank.
    small = cv2.resize(g, (32, max(1, round(32 * h / w))), interpolation=cv2.INTER_AREA)
    structure = float(np.percentile(small, 95) - np.percentile(small, 5))

    # night / astro: mostly dark photo with many small isolated bright points (stars, lights)
    mean = float(grey.mean())
    p99 = float(np.percentile(grey, 99.5))
    dark_frac = float((grey < 0.12).mean())
    pts = 0
    if dark_frac > 0.6:
        top = cv2.morphologyEx(u8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n, lab, stats, _ = cv2.connectedComponentsWithStats((top > 40).astype(np.uint8))
        pts = int(((stats[1:, cv2.CC_STAT_AREA] >= 1) & (stats[1:, cv2.CC_STAT_AREA] <= 30)).sum())

    return {"score": round(score, 1), "best_box": best_box, "textured_tiles": n_tex,
            "tiles": tiles.round(1).tolist(), "dir_sharp": [round(x, 3) for x in ds],
            "anisotropy": round(anis, 3), "angle": angle, "mean": round(mean, 3),
            "structure": round(structure, 3), "gain": round(gain, 2),
            "p99": round(p99, 3), "dark_frac": round(dark_frac, 3), "points": pts,
            "noise": round(sig, 5), "noise_aware": True, "version": VERSION}


def classify(a, model=None):
    """Turn an analysis into (status, reason). Status is one of:
    ok, soft, blurry, motion, night, dark, blank.
    `model`: a FocusModel (per camera) or a sensitivity number (0-100)."""
    if model is None or isinstance(model, (int, float)):
        model = FocusModel(sensitivity=DEFAULT_SENSITIVITY if model is None else model)
    return model.classify(a)


# ------------------------------------------------------------------ camera models

def _tiff_model(fh, base, bo):
    """Make/Model from IFD0 of a TIFF structure starting at `base`."""
    import struct
    fh.seek(base + 4)
    off = struct.unpack(bo + "I", fh.read(4))[0]
    fh.seek(base + off)
    n = struct.unpack(bo + "H", fh.read(2))[0]
    if n > 1000:
        return "", ""
    raw = fh.read(12 * n)
    vals = {}
    for k in range(n):
        tag, typ, cnt = struct.unpack(bo + "HHI", raw[12 * k:12 * k + 8])
        if tag in (0x010F, 0x0110) and typ == 2:
            if cnt <= 4:
                b = raw[12 * k + 8:12 * k + 8 + cnt]
            else:
                pos = fh.tell()
                fh.seek(base + struct.unpack(bo + "I", raw[12 * k + 8:12 * k + 12])[0])
                b = fh.read(min(cnt, 128))
                fh.seek(pos)
            vals[tag] = b.split(b"\0")[0].decode("ascii", "replace").strip()
    return vals.get(0x010F, ""), vals.get(0x0110, "")


def camera_model(path):
    """The camera's model name from the photo's EXIF data, e.g. "NIKON D90" or
    "Canon EOS 500D". Works for TIFF-based raw files (NEF, DNG, CR2, ARW...),
    JPEG and TIFF; returns "Unknown camera" when it can't be read."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
            if head[:2] in (b"II", b"MM"):
                make, model = _tiff_model(fh, 0, "<" if head[:2] == b"II" else ">")
            elif head[:2] == b"\xff\xd8":
                fh.seek(2)
                make = model = ""
                for _ in range(20):                       # walk the JPEG markers to APP1 "Exif"
                    m = fh.read(4)
                    if len(m) < 4 or m[0] != 0xFF:
                        break
                    ln = int.from_bytes(m[2:4], "big")
                    if m[1] == 0xE1:
                        start = fh.tell()
                        if fh.read(6) == b"Exif\0\0":
                            bom = fh.read(2)
                            make, model = _tiff_model(fh, start + 6, "<" if bom == b"II" else ">")
                            break
                        fh.seek(start)
                    fh.seek(fh.tell() + ln - 2)
            else:
                return "Unknown camera"
    except Exception:
        return "Unknown camera"
    if not model:
        return "Unknown camera"
    # "NIKON D90" already has the brand; "EOS 500D" from Canon doesn't always
    first = make.split()[0] if make else ""
    if first and first.lower() not in model.lower():
        model = f"{first} {model}"
    return " ".join(model.split())


def model_slug(camera):
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", camera).strip("_").lower() or "unknown"


class FocusModel:
    """How one camera's photos are judged. A built-in model uses the score
    thresholds above; `sensitivity` moves them. A trained model (later) adds
    `weights`: a logistic regression over FEATURES, learned from your own
    keep/delete decisions for that camera, giving the chance a photo is blurry."""

    FEATURES = ("score", "top3", "median", "frac_sharp", "textured", "anisotropy", "structure",
                "log_gain", "dark_frac", "score_sq", "shake", "face_rel")

    def __init__(self, camera="All cameras", sensitivity=DEFAULT_SENSITIVITY, weights=None,
                 bias=0.0, trained_on=0, note="", path=None, norm=None, metrics=None,
                 analysis_version=VERSION):
        self.camera = camera
        self.sensitivity = float(sensitivity)
        self.weights = weights            # {feature: weight} or None
        self.bias = float(bias)
        self.trained_on = int(trained_on)
        self.note = note
        self.path = path
        self.norm = norm                  # {feature: [mean, std]} used when training
        self.metrics = metrics or {}
        self.analysis_version = analysis_version

    @property
    def kind(self):
        if self.weights and self.analysis_version != VERSION:
            return "built-in (trained model out of date)"
        return "trained" if self.weights else "built-in"

    def to_dict(self):
        return {"format": "ir-focus-model", "version": 2, "camera": self.camera,
                "sensitivity": self.sensitivity, "weights": self.weights, "bias": self.bias,
                "norm": self.norm, "trained_on": self.trained_on, "note": self.note,
                "metrics": self.metrics, "analysis_version": VERSION}

    @classmethod
    def from_dict(cls, d, path=None):
        if d.get("format") != "ir-focus-model":
            raise ValueError("not a focus model file")
        return cls(d.get("camera", "All cameras"), d.get("sensitivity", DEFAULT_SENSITIVITY),
                   d.get("weights"), d.get("bias", 0.0), d.get("trained_on", 0), d.get("note", ""), path,
                   d.get("norm"), d.get("metrics"), d.get("analysis_version", VERSION))

    @staticmethod
    def features(a):
        tiles = np.array(a.get("tiles") or [[0]], np.float32).ravel()
        n = max(1, tiles.size)
        tex = tiles[tiles > 0]
        top = np.sort(tiles)[::-1]
        s = a["score"] / 100
        return {"score": s, "top3": float(top[:3].mean()) / 100,
                "median": float(np.median(tex)) / 100 if tex.size else 0.0,
                "frac_sharp": float((tiles > 50).sum()) / n,
                "textured": a["textured_tiles"] / n, "anisotropy": a["anisotropy"],
                "structure": a.get("structure", 0.0), "log_gain": math.log(max(1.0, a.get("gain", 1.0))),
                "dark_frac": a["dark_frac"], "score_sq": s * s,
                "shake": float(a.get("shake_stops") or 0.0),
                "face_rel": float(min(1.5, (a.get("face_score") / max(a["score"], 1.0))))
                if a.get("face_score") is not None else 1.0}

    def blur_probability(self, a):
        """Chance (0-1) the photo is unwanted-blurry, from a trained model; None if untrained."""
        if not self.weights or self.analysis_version != VERSION or a.get("version") != VERSION:
            return None                    # trained on a different version of the measurements
        f = self.features(a)
        norm = self.norm or {}
        z = self.bias
        for k, v in f.items():
            m, sd = norm.get(k, (0.0, 1.0))
            z += float(self.weights.get(k, 0)) * (v - m) / (sd or 1.0)
        return 1 / (1 + math.exp(-max(-40, min(40, z))))

    def classify(self, a):
        st, why = self.base_status(a)
        if st in ("ok", "soft"):
            fs = a.get("face_score")
            if fs is not None and a.get("faces") and fs < FACE_REL * a["score"] \
                    and fs < flag_threshold(self.sensitivity) * 1.6:
                n = len(a["faces"])
                return "missed", (f"Focus missed the subject: {'the face is' if n == 1 else f'{n} faces are'} "
                                  f"soft (face {fs:.0f}) while something else is sharp (score {a['score']:.0f})")
            b = a.get("burst")
            if b and b.get("soft"):
                return "burst_soft", (f"Softer than the others in its burst ({b['size']} shots): "
                                      f"{b['rel']:.0%} of the detail of {Path(b.get('ref') or b['best']).name}")
        if st in FLAGGED and a.get("shake_stops", 0) >= 1:
            why += f" - {_shutter_text(a)} is slow for {a.get('focal', 0):.0f} mm handheld"
        return st, why

    def base_status(self, a):
        """The photo judged on its own (without its burst or faces)."""
        st, why = self._judge(a)
        if st in BASE_FLAGGED and a.get("dark_frac", 0) > 0.6 and a["points"] >= 25:
            # stars / city lights on a dark frame: blur measures don't apply
            return "night", f"Night / astro ({a['points']} point lights) - not judged"
        if st in BASE_FLAGGED and a.get("dark_frac", 0) > 0.7:
            # mostly black frame (moon, night scene, dark room): too little to judge fairly
            return "night", "Night or very dark frame - not judged"
        return st, why

    def _judge(self, a):
        if a["mean"] < 0.02 and a["p99"] < 0.08:
            return "dark", "Almost black (lens cap or dark frame) - not judged"
        if a["textured_tiles"] < 2:
            if a.get("structure", 0) >= STRUCTURE_AT:
                return "blurry", "No fine detail anywhere, though there are clear shapes - out of focus"
            return "blank", "Almost no detail anywhere (sky, fog, plain surface) - not judged"
        s = a["score"]
        motion = a["anisotropy"] >= MOTION_AT
        prob = self.blur_probability(a)
        if prob is not None:                      # trained model decides; sensitivity shifts its cut-off
            cut = 0.97 - 0.6 * self.sensitivity / 100     # 50 -> 0.67, 20 -> 0.85, 80 -> 0.49
            if prob < cut:
                return ("ok" if prob < cut / 2 else "soft"), f"Sharp enough for this camera ({prob:.0%} blur, score {s:.0f})"
            if motion:
                return "motion", f"Motion blur, smeared {_way(a)} ({prob:.0%}) - may be intentional"
            return "blurry", f"Nothing in focus ({prob:.0%} blur, score {s:.0f})"
        thr = flag_threshold(self.sensitivity)
        if a["textured_tiles"] <= 4 and a.get("structure", 0) >= STRUCTURE_AT and s < thr * 1.6:
            # clear shapes, but fine detail in only a handful of tiles - and not crisp there
            return ("motion" if motion else "blurry"), (
                f"Almost no fine detail ({a['textured_tiles']} small areas, score {s:.0f}) - out of focus"
                + (" or moving" if motion else ""))
        if motion and s < thr * 1.25:              # smeared one way: a bit stricter
            return "motion", (f"Motion blur, smeared {_way(a)} "
                              f"(score {s:.0f}) - may be intentional")
        if s >= thr * 1.6:
            return "ok", f"Sharp (score {s:.0f})"
        if s >= thr:
            return "soft", f"Slightly soft but has detail (score {s:.0f}) - not flagged"
        if motion:
            return "motion", (f"Motion blur, smeared {_way(a)} "
                              f"(score {s:.0f}) - may be intentional")
        return "blurry", f"Nothing in focus (score {s:.0f})"


def _way(a):
    return {0: "sideways", 90: "up and down"}.get(a.get("angle"), "diagonally")


def _shutter_text(a):
    t = a.get("exposure") or 0
    return f"1/{round(1 / t)} s" if 0 < t < 1 else f"{t:g} s"


def train_model(camera, records, labels, l2=1.0, iters=3000, note="", sample_weight=None):
    """Fit a logistic-regression focus model. records: analyses (dicts), labels:
    1 = unwanted blur, 0 = fine. Returns a FocusModel with its own metrics."""
    X = np.array([[FocusModel.features(r)[k] for k in FocusModel.FEATURES] for r in records], np.float64)
    y = np.asarray(labels, np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    pos = max(1.0, y.sum())
    neg = max(1.0, len(y) - y.sum())
    sw = np.where(y > 0, len(y) / (2 * pos), len(y) / (2 * neg))     # balance the two classes
    if sample_weight is not None:
        sw = sw * np.asarray(sample_weight, np.float64)
        sw = sw * len(sw) / sw.sum()
    lr = 0.5
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    p = 1 / (1 + np.exp(-(Z @ w + b)))
    acc = float(((p > 0.5) == (y > 0.5)).mean())
    m = FocusModel(camera, DEFAULT_SENSITIVITY,
                   {k: round(float(v), 5) for k, v in zip(FocusModel.FEATURES, w)}, round(float(b), 5),
                   len(y), note, None, {k: [round(float(a), 5), round(float(c), 5)]
                                         for k, a, c in zip(FocusModel.FEATURES, mu, sd)},
                   {"train_accuracy": round(acc, 4), "positives": int(y.sum()), "negatives": int(len(y) - y.sum())})
    return m


def cross_check(records, labels, folds=5, seed=1):
    """Honest accuracy of a model trained this way: each photo is judged by a model
    trained without it (k-fold). Returns (accuracy, blurry caught, sharp kept) in 0-1."""
    y = np.asarray(labels)
    idx = np.random.default_rng(seed).permutation(len(y))
    pred = np.zeros(len(y))
    for k in range(folds):
        test = idx[k::folds]
        train = np.setdiff1d(idx, test)
        if len(set(y[train])) < 2:
            continue
        m = train_model("cv", [records[i] for i in train], y[train], iters=1500)
        pred[test] = [m.blur_probability(dict(records[i], version=VERSION)) or 0.0 for i in test]
    hit = (pred > 0.5) == (y > 0.5)
    pos, neg = y > 0.5, y < 0.5
    return (float(hit.mean()), float(hit[pos].mean()) if pos.any() else 0.0,
            float(hit[neg].mean()) if neg.any() else 0.0)


def _cut(sensitivity):
    """Blur probability above which a trained model flags a photo (see _judge)."""
    return 0.97 - 0.6 * sensitivity / 100


def _fit(records, targets, weights, l2=1.0, iters=2500):
    """Weighted logistic regression with soft targets (0-1). Returns (w, b, mu, sd)."""
    X = np.array([[FocusModel.features(r)[k] for k in FocusModel.FEATURES] for r in records], np.float64)
    y = np.asarray(targets, np.float64)
    sw = np.asarray(weights, np.float64)
    sw = sw * len(sw) / sw.sum()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w, b, lr = np.zeros(Z.shape[1]), 0.0, 0.5
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w, b, mu, sd


def _model_from(camera, fit, sensitivity, note, n, metrics):
    w, b, mu, sd = fit
    return FocusModel(camera, sensitivity, {k: round(float(v), 5) for k, v in zip(FocusModel.FEATURES, w)},
                      round(float(b), 5), n, note, None,
                      {k: [round(float(a), 5), round(float(c), 5)] for k, a, c in zip(FocusModel.FEATURES, mu, sd)},
                      metrics)


def _prior_targets(prior, library):
    """What the current model thinks of each photo (0-1), used to keep its knowledge."""
    out = []
    for r in library:
        p = prior.blur_probability(r)
        if p is None:                                # built-in rules: flagged = 1, else 0
            p = 1.0 if prior.base_status(r)[0] in BASE_FLAGGED else 0.0
        out.append(float(p))
    return out


def _user_weights(ys):
    ys = np.asarray(ys)
    pos, neg = max(1, int((ys > 0.5).sum())), max(1, int((ys < 0.5).sum()))
    return np.where(ys > 0.5, len(ys) / (2 * pos), len(ys) / (2 * neg))


def update_model(camera, prior, user_recs, user_ys, library, note="", folds=5, seed=1):
    """Update a camera's model with your Keep/Delete decisions without forgetting
    what it already knew: the current model's verdicts on the rest of your photos
    (soft labels) get the same total weight as your decisions. Returns (model, report).
    report: cross-checked results on your decisions for the new model ("new_*") and
    the current one ("old_*"), each judged at this camera's strictness."""
    user_ys = [float(y) for y in user_ys]
    labelled = {os.path.normcase(str(r.get("src"))) for r in user_recs}
    lib = [r for r in library if os.path.normcase(str(r.get("src"))) not in labelled]
    lib_t = _prior_targets(prior, lib)
    n_u = len(user_ys)
    lib_w = np.full(len(lib), n_u / max(1, len(lib)))
    def train(idx):
        recs = [user_recs[i] for i in idx] + lib
        tg = [user_ys[i] for i in idx] + lib_t
        wu = _user_weights([user_ys[i] for i in idx])
        return _fit(recs, tg, np.concatenate([wu, lib_w]))

    def flagged(model, r):                        # the full rules, as Review applies them
        return model.base_status(dict(r, version=VERSION))[0] in BASE_FLAGGED

    y = np.asarray(user_ys)
    order = np.random.default_rng(seed).permutation(n_u)
    pred = np.zeros(n_u)
    for k in range(folds):
        test = order[k::folds]
        tr = np.setdiff1d(order, test)
        if len(set(y[tr] > 0.5)) < 2:
            continue
        fold = _model_from(camera, train(tr), prior.sensitivity, "", 0, {})
        for i in test:
            pred[i] = flagged(fold, user_recs[i])
    old = np.array([flagged(prior, r) for r in user_recs], float)
    pos, neg = y > 0.5, y < 0.5

    def score(p):
        hit = (p > 0.5) == pos
        return (float(hit.mean()), float(hit[pos].mean()) if pos.any() else 0.0,
                float(hit[neg].mean()) if neg.any() else 0.0)
    fit = train(np.arange(n_u))
    new_model = _model_from(camera, fit, prior.sensitivity, "", 0, {})
    agree = float(np.mean([flagged(new_model, r) == flagged(prior, r) for r in lib])) if lib else 1.0
    n_acc, n_caught, n_kept = score(pred)
    o_acc, o_caught, o_kept = score(old)
    report = {"new_accuracy": n_acc, "new_caught": n_caught, "new_kept": n_kept,
              "old_accuracy": o_acc, "old_caught": o_caught, "old_kept": o_kept,
              "agree_with_old": agree, "decisions": n_u, "blurry": int(pos.sum()), "sharp": int(neg.sum()),
              "library": len(lib)}
    metrics = {k: round(v, 4) if isinstance(v, float) else v for k, v in report.items()}
    model = _model_from(camera, fit, prior.sensitivity, note, n_u + len(lib), metrics)
    return model, report


class ModelRegistry:
    """The per-camera models, one JSON file per camera in `folder`, plus the
    labelled examples (your keep/delete decisions) collected for training."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._seed_from_program()
        self.models = {}
        for f in sorted(self.folder.glob("*.json")):
            try:
                m = FocusModel.from_dict(json.loads(f.read_text(encoding="utf-8")), f)
                self.models[m.camera] = m
            except Exception:
                continue
        self.default = self.models.get("All cameras") or FocusModel("All cameras")

    def _seed_from_program(self):
        """A new computer starts with the models shipped in the program folder
        (Models/blur/*.json); a camera's model already here is never replaced."""
        src = Path(__file__).resolve().parent / "Models" / "blur"
        try:
            for f in src.glob("*.json"):
                dst = self.folder / f.name
                if not dst.exists():
                    shutil.copyfile(f, dst)
        except OSError:
            pass

    def get(self, camera):
        """The model for this camera, or the general one if it has none."""
        return self.models.get(camera) or self.default

    def has_own(self, camera):
        return camera in self.models

    def save(self, model):
        model.path = self.folder / f"{model_slug(model.camera)}.json"
        tmp = model.path.with_name(model.path.name + ".tmp")     # a crash never leaves half a model
        tmp.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, model.path)
        self.models[model.camera] = model
        if model.camera == "All cameras":
            self.default = model

    def ensure(self, camera):
        """This camera's own model, created from the general settings if missing."""
        if camera not in self.models:
            self.save(FocusModel(camera, self.default.sensitivity))
        return self.models[camera]

    def set_sensitivity(self, camera, value):
        m = self.ensure(camera)
        m.sensitivity = float(value)
        self.save(m)

    def import_file(self, path, camera=None):
        """Use a model file (e.g. trained elsewhere) for a camera."""
        m = FocusModel.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        if camera:
            m.camera = camera
        self.save(m)
        return m

    def export_file(self, camera, path):
        Path(path).write_text(json.dumps(self.get(camera).to_dict(), indent=2), encoding="utf-8")

    def remove(self, camera):
        m = self.models.pop(camera, None)
        if m and m.path and Path(m.path).exists():
            Path(m.path).unlink()
        if camera == "All cameras":
            self.default = FocusModel("All cameras")

    # --- labelled examples for training later
    @property
    def labels_path(self):
        return self.folder / "labels.jsonl"

    def add_label(self, rec, label):
        """Remember a decision ("blurry" or "sharp") with the photo's measurements."""
        import datetime
        e = {"camera": rec.get("camera", "Unknown camera"), "src": rec.get("src"), "label": label,
             "when": datetime.datetime.now().isoformat(timespec="seconds"),
             "analysis": {k: rec[k] for k in ("score", "anisotropy", "textured_tiles", "mean", "p99",
                                              "dark_frac", "points", "dir_sharp", "tiles", "version",
                                              "structure", "gain", "shake_stops", "face_score", "faces",
                                              "exposure", "focal", "lens")
                          if k in rec}}
        with open(self.labels_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(e) + "\n")

    def label_counts(self):
        """{camera: {"blurry": n, "sharp": n}} - latest label per photo."""
        latest = {}
        try:
            with open(self.labels_path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                        latest[(e["camera"], e["src"])] = e["label"]
                    except Exception:
                        continue
        except OSError:
            pass
        out = {}
        for (cam, _), lab in latest.items():
            if lab is None:
                continue
            out.setdefault(cam, {"blurry": 0, "sharp": 0})
            out[cam][lab] = out[cam].get(lab, 0) + 1
        return out


BASE_FLAGGED = ("blurry", "motion")                       # judged on the photo alone
FLAGGED = ("blurry", "motion", "missed", "burst_soft")    # shown for review


# ------------------------------------------------------------------ EXIF, fingerprints, faces

_EXIF_TAGS = {0x9003: "taken", 0x9291: "subsec", 0x829A: "exposure", 0x829D: "fnumber", 0x8827: "iso",
              0x920A: "focal", 0xA434: "lens", 0xA405: "focal35"}


def _ifd(data, base, bo, off, want=None):
    """{tag: value} of one TIFF IFD in `data` (offsets relative to `base`)."""
    import struct
    out = {}
    p = base + off
    if p + 2 > len(data):
        return out
    n = struct.unpack(bo + "H", data[p:p + 2])[0]
    if n > 1000:
        return out
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
    for k in range(n):
        e = p + 2 + 12 * k
        if e + 12 > len(data):
            break
        tag, typ, cnt = struct.unpack(bo + "HHI", data[e:e + 8])
        if want is not None and tag not in want:
            continue
        ln = size.get(typ, 1) * cnt
        vo = e + 8 if ln <= 4 else base + struct.unpack(bo + "I", data[e + 8:e + 12])[0]
        raw = data[vo:vo + ln]
        if len(raw) < ln:
            continue
        if typ == 2:
            out[tag] = raw.split(b"\0")[0].decode("latin-1").strip()
        elif typ == 3:
            out[tag] = list(struct.unpack(bo + "H" * cnt, raw))
        elif typ in (4, 9):
            out[tag] = list(struct.unpack(bo + ("I" if typ == 4 else "i") * cnt, raw))
        elif typ in (5, 10):
            v = struct.unpack(bo + ("I" if typ == 5 else "i") * (2 * cnt), raw)
            out[tag] = [v[2 * i] / v[2 * i + 1] if v[2 * i + 1] else 0.0 for i in range(cnt)]
        else:
            out[tag] = raw
        if typ in (3, 4, 9) and tag != 0x0084:
            out[tag] = out[tag][0] if len(out[tag]) == 1 else out[tag]
    return out


def exif_info(path):
    """When the photo was taken and how: {"time": seconds (sortable), "exposure": s,
    "fnumber", "iso", "focal": mm, "lens": text}. Missing values are left out."""
    import struct
    import datetime
    try:
        with open(path, "rb") as fh:
            data = fh.read(600_000)
    except OSError:
        return {}
    if data[:2] in (b"II", b"MM"):
        base = 0
    elif data[:2] == b"\xff\xd8":
        i = data.find(b"Exif\0\0")
        if i < 0:
            return {}
        base = i + 6
    else:
        return {}
    bo = "<" if data[base:base + 2] == b"II" else ">"
    try:
        ifd0 = _ifd(data, base, bo, struct.unpack(bo + "I", data[base + 4:base + 8])[0], {0x8769})
        ex_off = ifd0.get(0x8769)
        if ex_off is None:
            return {}
        ex = _ifd(data, base, bo, ex_off, set(_EXIF_TAGS) | {0x927C})
    except Exception:
        return {}
    out = {}
    for tag, name in _EXIF_TAGS.items():
        v = ex.get(tag)
        if v is None:
            continue
        if isinstance(v, list):
            v = v[0] if v else None
        if v is not None and v != "":
            out[name] = v
    if "taken" in out:
        try:
            t = datetime.datetime.strptime(out["taken"], "%Y:%m:%d %H:%M:%S").timestamp()
            sub = str(out.pop("subsec", "")).strip()
            if sub.isdigit():
                t += int(sub) / 10 ** len(sub)
            out["time"] = round(t, 3)
        except ValueError:
            pass
    out.pop("subsec", None)
    # Nikon maker note: the lens's focal and aperture range (tag 0x0084), when EXIF has no lens name
    mn = ex.get(0x927C)
    if "lens" not in out and isinstance(mn, (bytes, bytearray)) and mn[:6] == b"Nikon\0":
        try:
            start = data.find(bytes(mn[:18]))
            mt = start + 10
            mbo = "<" if data[mt:mt + 2] == b"II" else ">"
            lens = _ifd(data, mt, mbo, struct.unpack(mbo + "I", data[mt + 4:mt + 8])[0], {0x0084}).get(0x0084)
            if lens and len(lens) == 4 and lens[0]:
                f0, f1, a0, a1 = lens
                fl = f"{f0:g}mm" if abs(f0 - f1) < 0.5 else f"{f0:g}-{f1:g}mm"
                ap = f"f/{a0:g}" if abs(a0 - a1) < 0.05 else f"f/{a0:g}-{a1:g}"
                out["lens"] = f"{fl} {ap}"
        except Exception:
            pass
    for k in ("exposure", "fnumber", "focal", "focal35"):
        if k in out:
            out[k] = round(float(out[k]), 6)
    return out


def shake_stops(info, crop=1.5):
    """How many stops slower than the 1/(focal length) hand-holding rule the shutter
    was (0 = fine). Unknown -> 0."""
    t, f = info.get("exposure"), info.get("focal35") or (info.get("focal") or 0) * crop
    if not t or not f:
        return 0.0
    return round(max(0.0, math.log2(t * f)), 2)


def dhash(grey):
    """64-bit difference hash of the whole frame (similar photos -> few differing bits)."""
    small = cv2.resize(np.asarray(grey, np.float32), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(a, b):
    try:
        return bin(int(a, 16) ^ int(b, 16)).count("1")
    except (TypeError, ValueError):
        return 64


def _prep(grey):
    """The same clean-up analyse() applies before measuring (median, dark-photo stretch)."""
    u8 = (np.clip(grey, 0, 1) * 255).astype(np.uint8)
    g = cv2.medianBlur(u8, 3).astype(np.float32) / 255
    lo, hi = np.percentile(g, (0.5, 99.5))
    if hi - lo > 0.01:
        g = np.clip((g - lo) * float(min(4.0, max(1.0, 0.9 / (hi - lo)))), 0, 1)
    return g


def detail_score(grey):
    """Like the photo score but not capped at 100 (mean of the 3 sharpest tiles), so
    frames that all score 100 can still be ranked against each other."""
    g = _prep(grey)
    B, S, _, _ = _blur_maps(g)
    textured = S.max(0) > 0.004
    sharp = np.where(textured, (1 - B).min(0), 0.0).ravel()
    top = np.sort(sharp)[::-1][:3]
    return round(float(top.mean() / SHARP_REF * 100), 1) if textured.any() else 0.0


def region_score(g, box):
    """Sharpness (0-100, same scale as the photo score) of a box (fractions) of a
    prepared image: the best of its 2x2 sub-areas that have detail; None if none do."""
    h, w = g.shape
    x0, y0, x1, y1 = box
    x0, x1 = int(max(0, x0 * w)), int(min(w, x1 * w))
    y0, y1 = int(max(0, y0 * h)), int(min(h, y1 * h))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    B, S, _, _ = _blur_maps(g[y0:y1, x0:x1], grid=(2, 2))
    textured = S.max(0) > 0.004
    if not textured.any():
        return None
    sharp = np.where(textured, (1 - B).min(0), 0.0)
    return round(float(np.clip(sharp.max() / SHARP_REF * 100, 0, 100)), 1)


_FACE = {"det": None, "kind": None, "tried": False, "path": None}


def face_model_dirs():
    here = Path(__file__).resolve().parent
    return [here / "Models", here / "models"]


def face_detector():
    """(detector, kind) using a face model file next to the program, or (None, None).
    Looks in Models/ for YuNet (face_detection_yunet*.onnx, preferred) or OpenCV's
    haarcascade_frontalface_default.xml; also OpenCV's own data folder if it has one."""
    if _FACE["tried"]:
        return _FACE["det"], _FACE["kind"]
    _FACE["tried"] = True
    cands = []
    for d in face_model_dirs():
        if d.is_dir():
            cands += sorted(d.glob("face_detection_yunet*.onnx")) + sorted(d.glob("haarcascade_frontalface*.xml"))
    cvdata = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if cvdata:
        cands.append(Path(cvdata) / "haarcascade_frontalface_default.xml")
    for f in cands:
        if not f.is_file():
            continue
        try:
            if f.suffix.lower() == ".onnx" and hasattr(cv2, "FaceDetectorYN"):
                det = cv2.FaceDetectorYN.create(str(f), "", (320, 320), 0.8, 0.3, 50)
                _FACE.update(det=det, kind="yunet", path=str(f))
                break
            if f.suffix.lower() == ".xml" and hasattr(cv2, "CascadeClassifier"):
                det = cv2.CascadeClassifier(str(f))
                if not det.empty():
                    _FACE.update(det=det, kind="haar", path=str(f))
                    break
        except Exception:
            continue
    return _FACE["det"], _FACE["kind"]


def find_faces(grey):
    """Face boxes as fractions (x0, y0, x1, y1), largest first; [] without a face model."""
    det, kind = face_detector()
    if det is None:
        return []
    u8 = (np.clip(grey, 0, 1) * 255).astype(np.uint8)
    h, w = u8.shape
    boxes = []
    try:
        if kind == "yunet":
            det.setInputSize((w, h))
            _, found = det.detect(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR))
            for f in (found if found is not None else []):
                x, y, bw, bh = [float(v) for v in f[:4]]
                boxes.append((x, y, bw, bh))
        else:
            eq = cv2.equalizeHist(u8)
            for x, y, bw, bh in det.detectMultiScale(eq, 1.1, 6, minSize=(max(24, w // 40), max(24, w // 40))):
                boxes.append((float(x), float(y), float(bw), float(bh)))
    except Exception:
        return []
    boxes = [b for b in boxes if b[2] * b[3] >= (w * h) * 0.0008]          # ignore tiny false hits
    boxes.sort(key=lambda b: -b[2] * b[3])
    return [(max(0.0, x / w), max(0.0, y / h), min(1.0, (x + bw) / w), min(1.0, (y + bh) / h))
            for x, y, bw, bh in boxes[:6]]


def extras(path, grey):
    """Measurements kept with the analysis: EXIF (time, shutter, focal length, lens),
    a fingerprint for finding bursts, and the sharpness of any faces."""
    info = exif_info(path)
    out = dict(info)
    out["shake_stops"] = shake_stops(info)
    out["dhash"] = dhash(grey)
    o = display_orientation(path)
    faces = find_faces(orient_image(grey, o) if o != 1 else grey)
    if o != 1:                                   # back to the stored (measured) image's coordinates
        faces = [list(orient_box(f, o, inverse=True)) for f in faces]
    out["faces"] = []
    out["face_score"] = None
    if faces:
        g = _prep(grey)
        scored = []
        for b in faces:
            s = region_score(g, b)
            if s is not None:
                scored.append([round(v, 4) for v in b] + [s])
        out["faces"] = scored
        # only faces big enough to be the subject count (a soft passer-by in the
        # background, or a logo that looks like a face, says nothing about focus)
        subject = [f for f in scored if (f[2] - f[0]) * (f[3] - f[1]) >= SUBJECT_FACE]
        if subject:
            out["face_score"] = max(f[4] for f in subject)         # the sharpest subject face counts
    out["detail"] = detail_score(grey)
    out["face_model"] = _FACE["kind"]
    out["extras_version"] = EXTRAS_VERSION
    out["faces_upright"] = True                  # faces looked for on the upright photo
    return out


def _similar_exposure(a, b):
    ma, mb = max(a.get("mean", 0), 1e-3), max(b.get("mean", 0), 1e-3)
    return max(ma, mb) / min(ma, mb) <= BURST_EXPOSURE


def group_bursts(records, model_for):
    """Mark bursts / repeated shots of the same scene and, within each, the frames
    clearly softer than the sharpest. `model_for(rec)` -> FocusModel. Changes the
    records in place ("burst" key); returns the number of groups. A RAW+JPEG pair
    (same file name) is one shot: the RAW stands for both."""
    for r in records:
        r.pop("burst", None)
    shots = {}
    for r in records:
        if r.get("time") and r.get("dhash") and "score" in r:
            p = Path(r.get("src", ""))
            shots.setdefault((r.get("folder", str(p.parent)), p.stem.lower()), []).append(r)
    reps, twins = [], {}
    for key, rs in shots.items():
        rs.sort(key=lambda r: (Path(r["src"]).suffix.lower() not in RAW_EXT, r["src"]))
        reps.append(rs[0])
        twins[id(rs[0])] = rs[1:]
    reps.sort(key=lambda r: (r.get("camera", ""), r.get("folder", ""), r["time"], r.get("src", "")))
    groups, cur = [], []
    for r in reps:
        if cur:
            p = cur[-1]
            same = (p.get("camera") == r.get("camera") and p.get("folder") == r.get("folder"))
            dt = r["time"] - p["time"]
            if same and (dt <= BURST_GAP or (dt <= SERIES_GAP and hamming(p["dhash"], r["dhash"]) <= SERIES_HASH)):
                cur.append(r)
                continue
            if len(cur) > 1:
                groups.append(cur)
        cur = [r]
    if len(cur) > 1:
        groups.append(cur)
    m = lambda r: r.get("detail", r["score"])                            # noqa: E731
    for gi, g in enumerate(groups, 1):
        judged = [r for r in g if model_for(r).base_status(r)[0] not in ("dark", "blank", "night")]
        best = max(judged, key=m) if judged else None
        order = sorted(g, key=lambda r: -m(r))
        gid = f"{g[0].get('folder', '')}|{g[0]['time']}"
        for r in g:
            info = {"id": gid, "n": gi, "size": len(g), "rank": order.index(r) + 1,
                    "best": best["src"] if best else None, "rel": 1.0, "soft": False}
            if best is not None and r in judged:
                # compare only with frames exposed about the same: a darker or brighter
                # frame shows less detail without being less sharp (and fast frames of a
                # different scene usually differ in brightness too)
                comp = [o for o in judged if o is not r and _similar_exposure(o, r)]
                ref = max(comp, key=m) if comp else None
                if ref is not None and m(ref) > m(r):
                    rel = m(r) / max(m(ref), 1.0)
                    info["rel"] = round(rel, 3)
                    info["ref"] = ref["src"]
                    info["soft"] = bool(rel < BURST_REL and m(ref) - m(r) >= BURST_MIN_DROP
                                        and model_for(r).base_status(r)[0] in ("ok", "soft"))
            r["burst"] = info
            for tw in twins.get(id(r), []):
                tw["burst"] = dict(info, twin=True)
    return len(groups)


def check_file(path, model=None):
    a = analyse(load_grey(path))
    a["camera"] = camera_model(path)
    st, why = classify(a, model)
    a.update(status=st, reason=why)
    return a


# ------------------------------------------------------------------ store

class FocusStore:
    """Results kept between runs: {source path: analysis + decision}.
    decision: None (not reviewed), "keep", "deleted"."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {}

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def key(src):
        return os.path.normcase(os.path.abspath(str(src)))

    def get(self, src):
        return self.data.get(self.key(src))

    def put(self, src, analysis, mtime=None):
        k = self.key(src)
        old = self.data.get(k, {})
        rec = dict(analysis)
        rec["src"] = str(src)
        rec["mtime"] = mtime if mtime is not None else _mtime(src)
        rec["decision"] = old.get("decision")
        rec["outputs"] = old.get("outputs", [])
        self.data[k] = rec
        return rec

    def fresh(self, src):
        r = self.get(src)
        return bool(r) and r.get("version") == VERSION and abs(r.get("mtime", 0) - _mtime(src)) < 2

    def set_outputs(self, src, outputs):
        r = self.data.setdefault(self.key(src), {"src": str(src)})
        r["outputs"] = sorted({str(o) for o in outputs} | set(r.get("outputs", [])))

    def decide(self, src, decision):
        r = self.data.setdefault(self.key(src), {"src": str(src)})
        r["decision"] = decision

    def flagged(self, registry=None, include_decided=False):
        out = []
        for k, r in self.data.items():
            if "score" not in r or r.get("version") != VERSION:
                continue
            st, why = self.status(r, registry)
            if st in FLAGGED and (include_decided or not r.get("decision")):
                out.append(dict(r, status=st, reason=why))
        return sorted(out, key=lambda r: r["score"])

    @staticmethod
    def status(r, registry=None):
        model = registry.get(r.get("camera", "Unknown camera")) if registry else None
        return classify(r, model)

    def records(self):
        return [r for r in self.data.values() if "score" in r and r.get("version") == VERSION]

    def forget(self, src):
        self.data.pop(self.key(src), None)


def _mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return 0.0


# ------------------------------------------------------------------ recycle bin

def send_to_trash(paths):
    """Move files to the Recycle Bin (Windows) / Trash (Linux, macOS).
    Returns (moved, errors)."""
    moved, errors = [], []
    paths = [str(Path(p)) for p in paths if Path(p).exists()]
    if not paths:
        return moved, errors
    try:
        from send2trash import send2trash      # if installed, it handles every platform
        for p in paths:
            try:
                send2trash(p)
                moved.append(p)
            except Exception as e:
                errors.append(f"{p}: {e}")
        return moved, errors
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT),
                        ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                        ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
                        ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]
        FO_DELETE, FOF_ALLOWUNDO, FOF_NOCONFIRMATION, FOF_SILENT, FOF_NOERRORUI = 3, 0x40, 0x10, 0x4, 0x400
        for p in paths:
            op = SHFILEOPSTRUCTW(None, FO_DELETE, os.path.abspath(p) + "\0", None,
                                 FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI,
                                 False, None, None)
            r = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
            (moved.append(p) if r == 0 and not Path(p).exists() else errors.append(f"{p}: error {r}"))
        return moved, errors
    # freedesktop Trash (Fedora etc.)
    import datetime
    import shutil
    import urllib.parse
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "Trash"
    (base / "files").mkdir(parents=True, exist_ok=True)
    (base / "info").mkdir(parents=True, exist_ok=True)
    for p in paths:
        try:
            src = Path(p).resolve()
            name, n = src.name, 1
            while (base / "files" / name).exists() or (base / "info" / (name + ".trashinfo")).exists():
                name = f"{src.stem}.{n}{src.suffix}"
                n += 1
            (base / "info" / (name + ".trashinfo")).write_text(
                "[Trash Info]\nPath=" + urllib.parse.quote(str(src)) +
                "\nDeletionDate=" + datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S") + "\n")
            shutil.move(str(src), str(base / "files" / name))
            moved.append(p)
        except Exception as e:
            errors.append(f"{p}: {e}")
    return moved, errors


# ------------------------------------------------------------------ service

def photo_files(folder, recursive=False):
    folder = Path(folder)
    it = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXT
                  and ".partial" not in p.name)


class FocusService:
    """What the Clean and Review tabs share: the results store, the per-camera
    models and a lock (cleaning runs in a background thread)."""

    def __init__(self, app_dir):
        import threading
        self.dir = Path(app_dir) / "focus"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.store = FocusStore(self.dir / "results.json")
        self.registry = ModelRegistry(self.dir / "models")
        self._save_timer = None

    def save_soon(self, delay=1.0):
        """Save the results a moment after the last change (Keep/Delete stay instant)."""
        import threading
        with self.lock:
            if self._save_timer is not None:
                self._save_timer.cancel()
            self._save_timer = threading.Timer(delay, self.flush)
            self._save_timer.daemon = True
            self._save_timer.start()

    def flush(self):
        """Write any unsaved results now (also called when Unveil closes)."""
        with self.lock:
            if self._save_timer is not None:
                self._save_timer.cancel()
                self._save_timer = None
            self.store.save()

    def upgrade_orientation(self, cancel=None, progress=None):
        """Photos checked before faces were looked for on the upright picture (Dec 3,
        2026) have no 'faces_upright' mark. Most of them are landscape and were measured
        right anyway: they just get the mark. Portrait photos (a raw file's rotation
        tag says turned) get their faces measured again, upright. Photos no longer on
        disk are left as they are. Returns (marked, remeasured, missing)."""
        with self.lock:
            todo = [(k, r.get("src")) for k, r in self.store.data.items() if not r.get("faces_upright")]
        marked = remeasured = missing = 0
        has_faces = bool(face_detector()[1])
        for i, (key, src) in enumerate(todo, 1):
            if cancel is not None and cancel.is_set():
                break
            try:
                f = Path(src or "")
                if not src or not f.is_file():
                    missing += 1
                    continue
                if display_orientation(f) != 1 and has_faces:
                    ex = extras(f, load_grey(f))
                    with self.lock:
                        rec = self.store.data.get(key)
                        if rec is not None:
                            rec.update(ex)
                    remeasured += 1
                else:
                    with self.lock:
                        rec = self.store.data.get(key)
                        if rec is not None:
                            rec["faces_upright"] = True
                    marked += 1
            except Exception:
                missing += 1
            if progress:
                progress(i, len(todo))
        if marked or remeasured:
            with self.lock:
                if remeasured:
                    self.regroup()
                self.store.save()
        return marked, remeasured, missing

    def upgrade_noise(self, cancel=None, progress=None):
        """Photos checked before the blur check allowed for high-ISO grain (Dec 13,
        2026) have no 'noise_aware' mark. Those shot at ISO NOISE_ISO or above (or
        with no ISO recorded) are measured again; the rest just get the mark, since
        their result can't change much. Keep/Delete decisions are kept. Returns
        (marked, remeasured, missing)."""
        with self.lock:
            todo = [(k, r.get("src"), r.get("iso")) for k, r in self.store.data.items()
                    if "score" in r and not r.get("noise_aware")]
        marked = remeasured = missing = 0
        for i, (key, src, iso) in enumerate(todo, 1):
            if cancel is not None and cancel.is_set():
                break
            try:
                f = Path(src or "")
                if iso is not None and float(iso) < NOISE_ISO:
                    with self.lock:
                        rec = self.store.data.get(key)
                        if rec is not None:
                            rec["noise_aware"] = True
                    marked += 1
                elif not src or not f.is_file():
                    missing += 1
                else:
                    a = analyse(load_grey(f))
                    with self.lock:
                        rec = self.store.data.get(key)
                        if rec is not None:
                            rec.update(a)
                    remeasured += 1
            except Exception:
                missing += 1
            if progress:
                progress(i, len(todo))
        if marked or remeasured:
            with self.lock:
                if remeasured:
                    self.regroup()
                self.store.save()
        return marked, remeasured, missing

    def scan(self, files, out_dir=None, cancel=None, progress=None, force=False):
        """Check each photo (re-using earlier results for unchanged files) and
        note its cleaned copies in `out_dir`. Returns the records."""
        history = None
        if out_dir and Path(out_dir).is_dir():
            try:
                import ir_hotpixel_fix as H
                history = H.History(out_dir)
            except Exception:
                history = None
        recs = []
        n = len(files)
        for i, f in enumerate(files, 1):
            if cancel is not None and cancel.is_set():
                break
            f = Path(f)
            try:
                with self.lock:
                    rec = None if force else (self.store.get(f) if self.store.fresh(f) else None)
                if rec is None:
                    g = load_grey(f)
                    a = analyse(g)
                    a["camera"] = camera_model(f)
                    a["name"] = f.name
                    a["folder"] = str(f.parent)
                    a.update(extras(f, g))
                    with self.lock:
                        rec = self.store.put(f, a)
                elif rec.get("extras_version") != EXTRAS_VERSION or \
                        (face_detector()[1] and rec.get("face_model") != face_detector()[1]) or \
                        (face_detector()[1] and not rec.get("faces_upright") and display_orientation(f) != 1):
                    ex = extras(f, load_grey(f))                 # checked before these existed / without a face model
                    with self.lock:
                        rec = self.store.get(f)
                        rec.update(ex)
                if history is not None:
                    outs = [str(o) for o in history.outputs_of(f)]
                    with self.lock:
                        r = self.store.get(f)
                        r["out_dir"] = str(out_dir)
                        r["outputs"] = outs            # what's there now (refreshes after deletes)
                        r["rejected"] = history.is_rejected(f)
                        rec = r
                recs.append(rec)
            except Exception as e:
                recs.append({"src": str(f), "error": str(e)})
            if progress:
                progress(i, n, f)
        with self.lock:
            self.regroup()
            self.store.save()
        return recs

    def regroup(self):
        """Find bursts across everything checked (cheap: uses stored measurements)."""
        with self.lock:
            return group_bursts(self.store.records(), lambda r: self.registry.get(r.get("camera", "Unknown camera")))

    def training_set(self, camera):
        """(records, labels) for training this camera's model from your decisions:
        the latest "blurry"/"sharp" decision per photo, with its current measurements."""
        latest = {}
        try:
            with open(self.registry.labels_path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    if e.get("camera") == camera or camera == "All cameras":
                        latest[e.get("src")] = e
        except OSError:
            pass
        recs, ys = [], []
        with self.lock:
            for src, e in latest.items():
                if e.get("label") not in ("blurry", "sharp"):
                    continue
                r = self.store.get(src) or dict(e.get("analysis") or {})
                if "score" not in r or r.get("version", VERSION) != VERSION:
                    continue
                recs.append(dict(r))
                ys.append(1 if e["label"] == "blurry" else 0)
        return recs, ys

    def status(self, rec):
        with self.lock:
            return self.store.status(rec, self.registry)

    def summary(self, recs):
        """Counts by status for a list of records (records re-read from the store,
        so burst marks found after the scan count)."""
        with self.lock:
            recs = [r if "error" in r else (self.store.get(r["src"]) or r) for r in recs]
        out = {}
        for r in recs:
            st = "error" if "error" in r else self.status(r)[0]
            out[st] = out.get(st, 0) + 1
        return out

    def delete_cleaned(self, rec):
        """Send this photo's cleaned copies to the Recycle Bin / Trash and mark the
        photo rejected in that output folder, so cleaning won't make it again.
        Only files recorded in the cleaning history as this photo's own copies, and
        inside its output folder, are touched - never the original."""
        import ir_hotpixel_fix as H
        src = Path(rec["src"])
        out_dir = rec.get("out_dir")
        if not out_dir:
            return [], ["No output folder known for this photo - nothing deleted."]
        hist = H.History(out_dir)
        outs = hist.outputs_of(src)
        root = os.path.normcase(os.path.abspath(out_dir))
        safe = []
        for o in outs:
            op = os.path.normcase(os.path.abspath(o))
            if not op.startswith(root + os.sep) or op == os.path.normcase(os.path.abspath(src)):
                continue                                  # outside the output folder: never
            safe.append(o)
        moved, errors = send_to_trash(safe)
        hist.set_rejected(src, True, f"blurry (score {rec.get('score')})")
        with self.lock:
            r = self.store.get(src) or rec
            r["outputs"] = [str(o) for o in hist.outputs_of(src)]
            r["rejected"] = True
            r["decision"] = "deleted"
            self.store.save()
        return moved, errors

    def set_rejected(self, rec, rejected):
        """Skip (or stop skipping) this photo when cleaning into its output folder."""
        import ir_hotpixel_fix as H
        if rec.get("out_dir"):
            H.History(rec["out_dir"]).set_rejected(Path(rec["src"]), rejected, "review tab")
        with self.lock:
            r = self.store.get(rec["src"]) or rec
            r["rejected"] = rejected
            self.store.save()

    def decide(self, rec, decision, label=None):
        with self.lock:
            self.store.decide(rec["src"], decision)
            if label:
                stored = self.store.get(rec["src"])
                self.registry.add_label(stored if stored and "score" in stored else rec, label)
        self.save_soon()
