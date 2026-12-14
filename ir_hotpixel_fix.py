#!/usr/bin/env python3
"""
ir_hotpixel_fix.py - find and remove hot/stuck pixels from a folder of images.

Works on RAW files (NEF, CR2, ARW, DNG, ...), JPEG/TIFF/PNG and video
(AVI, MP4, MOV, MKV, ...).

Hot pixels sit at the same sensor location in every frame, so the script
"learns" them from a set of images: anything that looks like an isolated
bright dot in most of the images is a defect, while real detail (stars,
lights, leaf highlights) moves from frame to frame and is ignored.

RAW files are repaired *before* demosaicing: each bad photosite is replaced
by the median of its same-colour neighbours, so no colour halo is ever
created. The cleaned image is then rendered with the camera white balance at
the exposure as shot (like the camera's JPEG), noise-reduced (raw files have
none of the camera's built-in noise reduction, so high-ISO shots look like
static without it) and saved as a 16-bit TIFF by default. The original RAW
file is never modified.
A dcraw-style bad-pixel list is also written so the same map can be used in
LibRaw/dcraw-based raw converters.

JPEG/TIFF/PNG files are repaired after the fact: the defect and its colour
fringe are detected and filled in from the surrounding pixels.

Videos are scaled down from the sensor, so their hot pixels sit in different
places than in stills. Each video therefore learns its own hot pixels from
~40 frames spread through the clip (defects stay put while the scene moves),
then every frame is repaired and the original audio is copied across
(needs ffmpeg on PATH; without it the video is saved without sound).
Output keeps the input format: AVI -> Motion-JPEG, MP4/MOV -> H.264.

Usage
-----
  # 1. Learn the hot-pixel map (more frames = better; dark frames shot with
  #    the lens cap on at your usual ISO/exposure are ideal).
  python ir_hotpixel_fix.py build-map ./training --map hotpixels.npz

  # 2. Clean a folder with that map (originals are never overwritten).
  python ir_hotpixel_fix.py fix ./photos --map hotpixels.npz --out ./photos_clean

  # Or learn from the folder itself and clean it in one go:
  python ir_hotpixel_fix.py run ./photos --out ./photos_clean

  # Dark frames reveal faint "warm" pixels that busy scenes hide. Build a map
  # from them separately and merge it with the scene map:
  python ir_hotpixel_fix.py build-map ./dark_frames --map dark.npz
  python ir_hotpixel_fix.py merge hotpixels.npz dark.npz scenes.npz

  # Watch a folder (e.g. where tethering software saves shots) and clean
  # each new image as it arrives; Ctrl+C to stop:
  python ir_hotpixel_fix.py watch ./incoming --map hotpixels.npz --out ./incoming_clean

Useful options
  --detect-each        also fix one-off outliers in each image that are not in the map.
                       Hot pixels get brighter with exposure time, so use this for
                       long exposures (more than ~1 s) unless your map came from
                       dark frames at that exposure.
  --raw-output tif|jpg|png   format for cleaned RAW files (default tif, 16-bit)
  --nr 1.0 / --nr-chroma 1.0 noise reduction for RAW files (0 = off, 2 = strong)
  --bright 2           brighten RAW renders (2 = one stop); --auto-bright lets
                       LibRaw decide (can turn dark frames into static)
  --debug              write a *_mask.png showing what was repaired
  --recursive          include sub-folders

Requires: numpy, opencv-python, pillow, and rawpy for RAW files
          pip install numpy opencv-python pillow rawpy
Optional: exiftool on PATH -> metadata is copied from RAW files to the output.
          ffmpeg on PATH   -> videos keep their audio and get better encoding.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RGB_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".m4v", ".mkv", ".mts", ".m2ts", ".wmv", ".mpg", ".mpeg"}
RAW_EXTS = {".nef", ".nrw", ".cr2", ".cr3", ".crw", ".arw", ".srf", ".sr2", ".dng",
            ".orf", ".rw2", ".raf", ".pef", ".srw", ".erf", ".kdc", ".mrw", ".3fr",
            ".iiq", ".x3f", ".rwl", ".raw"}


# =========================================================================== I/O
def is_raw(path):
    return path.suffix.lower() in RAW_EXTS


def is_video(path):
    return path.suffix.lower() in VIDEO_EXTS


def list_images(folder, recursive=False):
    folder = Path(folder)
    it = folder.rglob("*") if recursive else folder.iterdir()
    files = sorted(p for p in it if p.is_file() and p.suffix.lower() in RGB_EXTS | RAW_EXTS | VIDEO_EXTS)
    if not files:
        sys.exit(f"No images found in {folder}")
    return files


def get_rawpy():
    try:
        import rawpy
        return rawpy
    except ImportError:
        sys.exit("RAW files found but the 'rawpy' package is missing.\n"
                 "Install it with:  pip install rawpy")


def load_rgb(path):
    """Load as RGB uint8 in *stored* orientation (EXIF rotation is NOT applied,
    so pixel coordinates stay tied to the sensor)."""
    pil = Image.open(path)
    info = {k: pil.info[k] for k in ("exif", "icc_profile", "dpi") if k in pil.info}
    return np.asarray(pil.convert("RGB")), info


def _partial(dst):
    """Temporary name used while a file is being written."""
    dst = Path(dst)
    return dst.with_name(f"{dst.stem}.partial{dst.suffix}")


def _finish(part, dst):
    """Give a completely written file its final name (atomic on the same drive)."""
    os.replace(str(part), str(dst))


def _discard(part):
    try:
        if Path(part).exists():
            os.remove(str(part))
    except OSError:
        pass


def save_rgb(path, rgb, info, quality):
    """Save under a temporary name, then rename: a file with the final name is
    always complete, even if a run is interrupted (so skipping existing
    outputs is safe)."""
    part = _partial(path)
    try:
        _save_rgb_direct(part, rgb, info, quality)
        _finish(part, path)
    finally:
        _discard(part)


def _save_rgb_direct(path, rgb, info, quality):
    """Save 8-bit (PIL, keeps EXIF/ICC) or 16-bit (OpenCV) RGB."""
    ext = path.suffix.lower()
    if rgb.dtype == np.uint16:
        if ext in (".jpg", ".jpeg"):
            rgb = (rgb >> 8).astype(np.uint8)
        elif ext in (".tif", ".tiff"):
            import ir_tiff                          # Deflate on several threads: smaller and quicker
            ir_tiff.write_rgb16(path, rgb, workers=cpu_threads())
            return
        else:
            cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            return
    kw = dict(info or {})
    if ext in (".jpg", ".jpeg"):
        kw.update(quality=quality, subsampling=0, optimize=True)
    elif ext in (".tif", ".tiff"):
        kw["compression"] = "tiff_lzw"
    Image.fromarray(rgb).save(path, **kw)


def _no_window():
    """subprocess options that stop console windows flashing up (Windows GUI use)."""
    if sys.platform == "win32":
        return {"creationflags": 0x08000000}          # CREATE_NO_WINDOW
    return {}


_EXIFTOOL = []


def _exiftool():
    """exiftool's path (looked up once: searching PATH for every photo is slow on Windows)."""
    if not _EXIFTOOL:
        _EXIFTOOL.append(shutil.which("exiftool"))
    return _EXIFTOOL[0]


def copy_metadata(src, dst, keep_orientation=False):
    """Copy EXIF etc. from the RAW file to the output if exiftool exists.
    Rendered outputs are already rotated, so their orientation tag is cleared;
    DNG outputs keep it (the raw data is stored unrotated)."""
    exe = _exiftool()
    if not exe:
        return False
    extra = []
    if not keep_orientation:
        # a rendered (possibly cropped) photo: the source's small preview pictures and
        # stored size would be wrong, so they aren't copied
        extra = ["-Orientation=", "-IFD1:all=", "-PreviewImage=", "-ThumbnailImage=",
                 "-ExifIFD:ExifImageWidth=", "-ExifIFD:ExifImageHeight="]
    subprocess.run([exe, "-q", "-q", "-overwrite_original", "-TagsFromFile", str(src),
                    "-all:all", *extra, str(dst)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_no_window())
    return True


# ============================================================ RAW white balance
# Raw multipliers (R, G, B) that make each filter's photos neutral. Measured
# from this D90's own photos (median grey-world over many daylight NEFs). The
# camera can't store gains this far from daylight by measuring, so photos come
# out red; these replace the "as shot" values when rendering.
RAW_WB_PRESETS = {
    "as-shot": None,                                   # what the camera recorded
    "auto": "auto",                                    # grey-world per photo
    "590": (0.377, 1.0, 1.786),                        # LifePixel Super Color 590nm
    "r72": (0.580, 1.0, 1.367),                        # Hoya R72 (720nm)
}
RAW_WB_NAMES = {"as-shot": "As shot (camera)", "auto": "Auto (each photo)",
                "590": "LifePixel Super Color 590nm", "r72": "Hoya R72 infrared"}


def parse_raw_wb(text):
    """'as-shot' | 'auto' | preset name | 'R,G,B' multipliers."""
    t = str(text or "as-shot").strip().lower()
    if t in RAW_WB_PRESETS:
        return RAW_WB_PRESETS[t]
    try:
        vals = [float(x) for x in t.replace(":", ",").split(",")]
        if len(vals) == 3 and all(v > 0 for v in vals):
            return tuple(vals)
    except ValueError:
        pass
    raise ValueError(f"unknown RAW white balance {text!r} (use as-shot, auto, 590, r72 or R,G,B)")


def grey_world_wb(raw):
    """Multipliers that make the photo's average neutral (in raw values)."""
    vis = np.asarray(raw.raw_image_visible)
    cols = np.asarray(raw.raw_colors_visible)
    desc = raw.color_desc.decode() if isinstance(raw.color_desc, bytes) else str(raw.color_desc)
    black = np.asarray(raw.black_level_per_channel, np.float64)
    means = {}
    for i in (0, 1):                                  # the four photosites of the 2x2 pattern
        for j in (0, 1):
            idx = int(cols[i, j])
            plane = vis[i::2, j::2][::4, ::4].astype(np.float64) - black[idx]
            means.setdefault(desc[idx], []).append(max(float(plane.mean()), 1e-3))
    m = {c: float(np.mean(v)) for c, v in means.items()}
    if not all(c in m for c in "RGB"):
        return None
    return (m["G"] / m["R"], 1.0, m["G"] / m["B"])


def resolve_wb(raw, choice):
    """The (R, G, B) multipliers to render with, or None for as shot."""
    if choice is None:
        return None
    if isinstance(choice, str) and choice == "auto":
        return grey_world_wb(raw)
    return tuple(choice)


# ============================================================= RAW (Bayer) mode
class RawFrame:
    """Thin wrapper around a rawpy image giving access to the full Bayer mosaic.
    Coordinates are full-sensor (raw_image), so maps are independent of how a
    given LibRaw version crops the visible area."""

    def __init__(self, path):
        rawpy = get_rawpy()
        self.raw = rawpy.imread(str(path))
        pat = np.asarray(self.raw.raw_pattern) if self.raw.raw_pattern is not None else None
        # Only 2x2 Bayer sensors are handled at the photosite level; anything
        # else (Fuji X-Trans, Foveon, linear DNG) falls back to RGB mode.
        self.bayer = pat is not None and pat.shape == (2, 2)
        self.mosaic = self.raw.raw_image                # writable view: edits feed postprocess()
        self.black = float(np.mean(self.raw.black_level_per_channel))
        self.white = float(self.raw.white_level)

    @property
    def key(self):
        return f"raw_{self.mosaic.shape[1]}x{self.mosaic.shape[0]}"

    def planes(self):
        """Yield (row_offset, col_offset, plane_view) for the four CFA sites."""
        for i in (0, 1):
            for j in (0, 1):
                yield i, j, self.mosaic[i::2, j::2]

    def render(self, bps, args):
        """Render with the camera white balance at the exposure as shot (like the
        camera's own JPEG). Auto-brightening is opt-in: on dark and lens-cap
        frames it stretches pure sensor noise into visible static."""
        auto = getattr(args, "auto_bright", False)
        bright = getattr(args, "bright", 1.0)
        wb = resolve_wb(self.raw, parse_raw_wb(getattr(args, "raw_wb", "as-shot")))
        if getattr(args, "libraw_render", False):
            if wb is not None:
                return self.raw.postprocess(user_wb=[wb[0], wb[1], wb[2], wb[1]], output_bps=bps,
                                            no_auto_bright=not auto, bright=bright)
            return self.raw.postprocess(use_camera_wb=True, output_bps=bps,
                                        no_auto_bright=not auto, bright=bright)
        return render_bayer(self.raw, bps, auto, bright, wb=wb)

    def close(self):
        self.raw.close()


# OpenCV names Bayer patterns by a different corner than everyone else:
# real 2x2 pattern (row0col0, row0col1, row1col0, row1col1) -> OpenCV code
_CV_BAYER = {"RGGB": cv2.COLOR_BayerBG2RGB_EA, "BGGR": cv2.COLOR_BayerRG2RGB_EA,
             "GRBG": cv2.COLOR_BayerGB2RGB_EA, "GBRG": cv2.COLOR_BayerGR2RGB_EA}
_XYZ_SRGB = np.array([[0.412453, 0.357580, 0.180423],
                      [0.212671, 0.715160, 0.072169],
                      [0.019334, 0.119193, 0.950227]])


_LUT = {}


def _bt709_lut(bps=None):
    """BT.709 curve as a 16-bit lookup table: float (bps None), or straight to the
    output's 8- or 16-bit values (rounded), which saves two passes over the photo."""
    if "bt709" not in _LUT:
        x = np.arange(65536, dtype=np.float64) / 65535
        _LUT["bt709"] = np.where(x < 0.018, 4.5 * x, 1.099 * np.power(x, 1 / 2.222) - 0.099).astype(np.float32)
        f = _LUT["bt709"].astype(np.float64)
        _LUT[8] = (f * 255 + 0.5).astype(np.uint8)
        _LUT[16] = (f * 65535 + 0.5).astype(np.uint16)
    return _LUT["bt709"] if bps is None else _LUT[8 if bps == 8 else 16]


def bayer_code(raw):
    """OpenCV demosaic code for the camera's 2x2 colour pattern."""
    cols = np.asarray(raw.raw_colors_visible)
    desc = raw.color_desc.decode() if isinstance(raw.color_desc, bytes) else str(raw.color_desc)
    pattern = "".join(desc[int(c)] for c in cols[:2, :2].ravel())
    code = _CV_BAYER.get(pattern)
    if code is None:
        raise RuntimeError(f"unsupported CFA pattern {pattern}")
    return code


def bayer_u16(raw):
    """The visible mosaic with the black level off, scaled to 16 bits (sensor orientation)."""
    vis = np.asarray(raw.raw_image_visible)
    cols = np.asarray(raw.raw_colors_visible)
    levels = np.asarray(raw.black_level_per_channel, np.float32)
    white = float(raw.white_level)
    scale = 65535.0 / max(white - float(levels.max()), 1.0)
    # black level off and scaled to 16 bits (OpenCV rounds and clips to 0..65535 itself)
    if np.all(levels == levels[0]):
        u16 = cv2.subtract(vis.astype(np.float32), float(levels[0]))
    else:
        u16 = cv2.subtract(vis.astype(np.float32), levels[cols])               # per photosite
    return cv2.multiply(u16, scale, dtype=cv2.CV_16U)


def demosaic_u16(raw, u16=None):
    """Edge-aware demosaic of the 16-bit mosaic: camera RGB, uint16, sensor orientation."""
    u16 = bayer_u16(raw) if u16 is None else u16
    u16 = cv2.copyMakeBorder(u16, 4, 4, 4, 4, cv2.BORDER_REFLECT_101)       # padding avoids bright edges
    return cv2.cvtColor(u16, bayer_code(raw))[4:-4, 4:-4]


def wb_gains(raw, wb=None):
    """R, G, B multipliers, smallest = 1 (as LibRaw)."""
    if wb is not None:                                    # chosen white balance (R, G, B multipliers)
        wb = np.asarray(wb, np.float64)[:3]
    else:
        wb = np.asarray(raw.camera_whitebalance, np.float64)[:3]                # R, G, B as shot
    if not np.all(wb > 0):
        wb = np.asarray(raw.daylight_whitebalance, np.float64)[:3]
    return wb / wb.min() if np.all(wb > 0) else np.ones(3)


def finish_camera_rgb(cam, raw, bps, wb=None, headroom=1.0, auto_bright=False, bright=1.0, orient=True,
                      in_scale=None):
    """Camera RGB (uint16 from demosaic_u16, or float 0..1) -> white balance -> camera
    colour matrix -> sRGB (BT.709 curve) -> orientation. raw: anything with the
    rawpy colour fields (camera_whitebalance, daylight_whitebalance, rgb_xyz_matrix,
    sizes.flip)."""
    if in_scale is None:
        in_scale = 1 / 65535.0 if cam.dtype == np.uint16 else 1.0
    gain = wb_gains(raw, wb)
    # headroom: keep colours white balance pushed above white (Develop's tone curve)
    gain = gain * (in_scale / float(headroom))
    rgb = cv2.multiply(cam, (*gain.tolist(), 0.0), dtype=cv2.CV_32F)
    np.clip(rgb, 0, 1, out=rgb)

    cam_xyz = np.asarray(raw.rgb_xyz_matrix, np.float64)[:3, :3]
    if np.abs(cam_xyz).sum() > 0:
        cam_rgb = cam_xyz @ _XYZ_SRGB
        cam_rgb /= cam_rgb.sum(axis=1, keepdims=True)
        rgb = cv2.transform(rgb, np.linalg.inv(cam_rgb).astype(np.float32))

    if auto_bright:                                   # like LibRaw: let 1% of pixels clip
        rgb /= max(float(np.percentile(rgb[::4, ::4], 99)), 1e-6)
    if bright != 1.0:
        rgb *= bright
    # BT.709 curve through a 16-bit lookup table (much faster than pow per pixel),
    # straight to the output bit depth
    out = _bt709_lut(bps)[cv2.multiply(rgb, (65535.0, 65535.0, 65535.0, 0.0), dtype=cv2.CV_16U)]
    return orient_like_camera(out, raw) if orient else np.ascontiguousarray(out)


def orient_like_camera(img, raw):
    flip = int(getattr(raw.sizes, "flip", 0) or 0)  # LibRaw: 3 = 180, 5 = 90 ccw, 6 = 90 cw
    if flip == 3:
        img = img[::-1, ::-1]
    elif flip == 5:
        img = np.rot90(img, 1)
    elif flip == 6:
        img = np.rot90(img, -1)
    return np.ascontiguousarray(img)


def render_bayer(raw, bps, auto_bright=False, bright=1.0, wb=None, headroom=1.0, orient=True):
    """Self-contained raw conversion (rawpy is used only to read the data), so
    the output is the same on every computer and every LibRaw version:
    black level -> camera white balance -> edge-aware demosaic -> camera colour
    matrix -> sRGB (BT.709 curve, as LibRaw) -> camera orientation."""
    return finish_camera_rgb(demosaic_u16(raw), raw, bps, wb, headroom, auto_bright, bright, orient)


def detect_raw(frame, sigma=8.0, min_frac=0.01, max_blob=2, iso_ratio=0.25):
    """Hot photosites: much brighter than their same-colour neighbours, while
    the adjacent photosites of *other* colours are normal. Real point lights
    (lamps, stars) spill into neighbouring photosites through the lens and
    anti-aliasing filter, so they fail this isolation test."""
    h, w = frame.mosaic.shape
    score = np.zeros((h, w), np.float32)               # excess / noise, per photosite
    hit = np.zeros((h, w), bool)
    min_abs = max(4.0, min_frac * (frame.white - frame.black))
    for i, j, p in frame.planes():
        p = np.ascontiguousarray(p, dtype=np.uint16)
        med = cv2.medianBlur(p, 5).astype(np.float32)
        diff = p.astype(np.float32) - med
        noise = 1.25 * cv2.blur(np.abs(diff), (15, 15)) + 1.0
        score[i::2, j::2] = diff / noise
        ph = (diff > sigma * noise) & (diff > min_abs)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ph.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] <= max_blob
        hit[i::2, j::2] = keep[labels]
    # isolation test against the 8 immediate (other-colour) neighbours
    ys, xs = np.nonzero(hit)
    if len(ys):
        neigh = np.full(len(ys), -np.inf, np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    yy, xx = np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)
                    neigh = np.maximum(neigh, score[yy, xx])
        bad = neigh > np.maximum(3.0, iso_ratio * score[ys, xs])
        hit[ys[bad], xs[bad]] = False
    return hit


def _mirror(idx, size):
    """Reflect out-of-range indices back inside (keeps Bayer parity for even offsets)."""
    idx = np.where(idx < 0, -idx, idx)
    return np.where(idx >= size, 2 * (size - 1) - idx, idx)


def repair_raw(frame, mask):
    """Replace each bad photosite with the median of its good same-colour neighbours."""
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for i, j, p in frame.planes():
        m = mask[i::2, j::2]
        ys, xs = np.nonzero(m)
        if not len(ys):
            continue
        h, w = p.shape
        vals = np.full((len(ys), 8), np.nan, np.float32)
        for k, (dy, dx) in enumerate(offs):
            yy, xx = _mirror(ys + dy, h), _mirror(xs + dx, w)
            v = p[yy, xx].astype(np.float32)
            v[m[yy, xx]] = np.nan                     # don't borrow from other bad pixels
            vals[:, k] = v
        rep = np.nanmedian(vals, axis=1)
        rep = np.where(np.isnan(rep), p[ys, xs], rep)  # fully surrounded: leave as is
        p[ys, xs] = np.round(rep).astype(p.dtype)      # p is a view -> edits raw data



# ------------------------------------------------- intermittent hot pixels
# Some photosites are only hot sometimes (warm at high ISO, long exposures or
# a warm sensor). The map stores them separately under "<key>_intermittent";
# they are repaired only when they are actually bright in the current photo,
# so in all other photos the real image detail at that spot is kept.
INTERMITTENT = "_intermittent"


def intermittent_raw(frame, cand, k=3.0, min_frac=0.004, iso_ratio=0.35):
    """Which of the intermittent photosites `cand` are hot in this frame."""
    mos = frame.mosaic
    h, w = mos.shape
    ys, xs = np.nonzero(cand)
    out = np.zeros(mos.shape, bool)
    if not len(ys):
        return out

    def excess(yy, xx):
        nb = _same_colour_neighbours(mos, yy, xx)
        med = np.median(nb, 0)
        return mos[yy, xx].astype(np.float32) - med, 1.4826 * np.median(np.abs(nb - med), 0) + 2.0

    e, spread = excess(ys, xs)
    min_abs = max(4.0, min_frac * (frame.white - frame.black))
    hot = (e > k * spread) & (e > min_abs)
    # real point lights also brighten the neighbouring (other-colour) photosites
    neigh = np.full(len(ys), -np.inf, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                en, _ = excess(_mirror(ys + dy, h), _mirror(xs + dx, w))
                neigh = np.maximum(neigh, en)
    hot &= ~(neigh > np.maximum(k * spread, iso_ratio * e))
    out[ys[hot], xs[hot]] = True
    return out


def intermittent_rgb(rgb, centres, k=5.0, min_abs=12):
    """Which of the intermittent spot centres are visible in this 8-bit image;
    returns a core mask (the bright pixels of each visible spot)."""
    h, w = rgb.shape[:2]
    out = np.zeros((h, w), bool)
    ys, xs = np.nonzero(centres)
    if not len(ys):
        return out
    r_in, r_out = 4, 7
    oy, ox = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1]
    cheb = np.maximum(abs(oy), abs(ox))
    ring = cheb >= r_in
    win = rgb[_mirror(ys[:, None, None] + oy, h), _mirror(xs[:, None, None] + ox, w)].astype(np.float32)
    rv = win[:, ring]                                          # (n, ring px, 3)
    bg = np.median(rv, 1)
    noise = 1.4826 * np.median(np.abs(rv - bg[:, None]), 1) + 1.0
    diff = win - bg[:, None, None]
    core = diff[:, cheb <= 1].max(1)                           # (n, 3) peak excess near the centre
    vis = ((core > k * noise) & (core > min_abs)).any(1)
    near = cheb <= 2
    for i in np.nonzero(vis)[0]:
        hit = ((diff[i] > np.maximum(3 * noise[i], min_abs / 2)).any(-1)) & near
        yy, xx = np.nonzero(hit)
        yy, xx = ys[i] + yy - r_out, xs[i] + xx - r_out
        ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        out[yy[ok], xx[ok]] = True
    return out


# ============================================================ noise reduction
# optimal 19-comparator sorting network for 8 values (element-wise on whole arrays)
_NET8 = [(0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3),
         (4, 5), (6, 7), (2, 4), (3, 5), (1, 4), (3, 6), (1, 2), (3, 4), (5, 6)]


def _sort8(arrs):
    """Sort 8 same-shaped arrays element-wise; returns list ordered low -> high.
    Much faster than np.sort over a stacked axis."""
    a = [np.array(x, dtype=np.float32, copy=True) for x in arrs]
    for i, j in _NET8:
        lo = np.minimum(a[i], a[j])
        np.maximum(a[i], a[j], out=a[j])
        a[i] = lo
    return a


def clamp_impulses(mosaic, protect=3.0, margin=2.5):
    """Suppress isolated noise spikes in the Bayer mosaic (in place).

    Each photosite is limited to the 2nd-highest (and raised to the 2nd-lowest)
    of its 8 same-colour neighbours, which removes single spikes and pairs of
    spikes that demosaicing would turn into coloured specks. A photosite is left
    untouched when its immediate neighbours of the *other* colours are also
    raised: that is real light (a star, a lamp, an edge), which always reaches
    several neighbouring photosites through the lens, whereas noise does not."""
    from concurrent.futures import ThreadPoolExecutor
    h, w = mosaic.shape
    src = mosaic.astype(np.float32)
    score = np.zeros((h, w), np.float32)               # how unusual each photosite is
    planes = {}

    def plane(ij):                                     # the four colour planes, on separate threads
        i, j = ij
        p = np.ascontiguousarray(src[i::2, j::2])
        pad = cv2.copyMakeBorder(p, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
        ph, pw = p.shape
        nb = _sort8([pad[1 + dy:1 + dy + ph, 1 + dx:1 + dx + pw]
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
        med = 0.5 * (nb[3] + nb[4])
        dev = p - med
        noise = 1.25 * cv2.blur(np.abs(dev), (15, 15)) + 1.0
        score[i::2, j::2] = dev / noise
        planes[ij] = (p, nb[1], nb[6], noise)
    quads = [(0, 0), (0, 1), (1, 0), (1, 1)]
    nt = min(4, cpu_threads())
    with ThreadPoolExecutor(nt) as ex:
        list(ex.map(plane, quads))
    # strongest positive deviation among the 8 adjacent (other-colour) photosites
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    nb_up = cv2.dilate(score, k, borderType=cv2.BORDER_REFLECT_101)
    nb_dn = cv2.erode(score, k, borderType=cv2.BORDER_REFLECT_101)

    def fix(ij):                                       # only clear outliers: texture and grain stay
        i, j = ij
        p, lo_lim, hi_lim, noise = planes[ij]
        t = margin * noise
        hi = (p - hi_lim > t) & (nb_up[i::2, j::2] < protect)
        lo = (lo_lim - p > t) & (nb_dn[i::2, j::2] > -protect)
        if hi.any() or lo.any():
            q = p.copy()
            q[hi] = hi_lim[hi]
            q[lo] = lo_lim[lo]
            sub = mosaic[i::2, j::2]
            ch = hi | lo
            sub[ch] = np.round(q[ch]).astype(mosaic.dtype)
    with ThreadPoolExecutor(nt) as ex:
        list(ex.map(fix, quads))


def _mad_sigma(a):
    """Robust noise level (MAD). On large images a regular 1-in-16 subsample
    gives the same estimate at a fraction of the cost."""
    if a.size > 400_000:
        a = a[::4, ::4]
    return 1.4826 * float(np.median(np.abs(a))) + 1e-6


THREADS = [0]          # threads one photo may use (0 = every core); set per cleaning process


def cpu_threads():
    """Threads for work inside one photo: the user's choice, else every core."""
    n = THREADS[0] or os.cpu_count() or 2
    return max(1, int(n))


def _shrink_add(rec, band, t):
    """rec += band shrunk towards 0 by t (soft threshold), in row bands on a few
    threads for big images (each piece is plain element-wise work)."""
    def part(a, b):
        sh = np.abs(b)
        sh -= t
        np.maximum(sh, 0, out=sh)
        np.copysign(sh, b, out=sh)
        a += sh
    h = rec.shape[0]
    if rec.size < 2_000_000:
        part(rec, band)
        return
    from concurrent.futures import ThreadPoolExecutor
    n = cpu_threads()
    if n <= 1:
        part(rec, band)
        return
    step = max(64, -(-h // n))
    with ThreadPoolExecutor(n) as ex:
        list(ex.map(lambda y: part(rec[y:y + step], band[y:y + step]), range(0, h, step)))


def denoise(rgb, strength=1.0, chroma=1.0, levels=4, threads=None):
    """Multi-scale noise reduction for a rendered RGB image (uint8 or uint16).
    The noise level is measured from the image itself, so clean (low-ISO,
    bright) images are barely touched and noisy ones are smoothed more.
    Brightness: soft-threshold the fine Laplacian-pyramid bands.
    Colour: median filter + much stronger thresholding (removes colour speckle)."""
    if strength <= 0 and chroma <= 0:
        return rgb
    if threads:                                       # for this call only
        keep = THREADS[0]
        THREADS[0] = int(threads)
        try:
            return denoise(rgb, strength, chroma, levels)
        finally:
            THREADS[0] = keep
    maxv = 65535.0 if rgb.dtype == np.uint16 else 255.0
    P = 32                                            # mirrored margin: no edge artefacts
    padded = cv2.copyMakeBorder(rgb, P, P, P, P, cv2.BORDER_REFLECT_101)
    ycc = cv2.cvtColor(cv2.multiply(padded, (1 / maxv,) * 3 + (0.0,), dtype=cv2.CV_32F), cv2.COLOR_RGB2YCrCb)
    # isolated luma spikes -> local median
    y = np.ascontiguousarray(ycc[..., 0])
    med = cv2.medianBlur(y, 3)
    dev = y - med
    spikes = np.abs(dev) > 4.0 * _mad_sigma(dev)
    y[spikes] = med[spikes]
    chans = [y, None, None]
    weights = [1.0, 0.6, 0.3, 0.15]                  # finest level gets the most

    def channel(c):                                   # Y, Cr and Cb on separate threads
        ch = chans[c] if c == 0 else np.ascontiguousarray(ycc[..., c])
        if c and chroma > 0:
            ch = cv2.medianBlur(ch, 5)
        k = strength if c == 0 else 2.5 * chroma
        if k > 0:
            gp = [ch]
            for _ in range(levels):
                gp.append(cv2.pyrDown(gp[-1]))
            rec = gp[-1]
            for lvl in range(levels - 1, -1, -1):
                size = (gp[lvl].shape[1], gp[lvl].shape[0])
                band = cv2.subtract(gp[lvl], cv2.pyrUp(gp[lvl + 1], dstsize=size))
                t = k * _mad_sigma(band) * weights[min(lvl, 3)]
                rec = cv2.pyrUp(rec, dstsize=size)
                _shrink_add(rec, band, t)
            ch = rec
        chans[c] = ch
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(min(3, cpu_threads())) as ex:
        list(ex.map(channel, range(3)))
    out = cv2.cvtColor(cv2.merge(chans), cv2.COLOR_YCrCb2RGB)[P:-P, P:-P]
    # back to 8/16 bits: OpenCV rounds and clips to the range itself
    return cv2.multiply(out, (maxv,) * 3 + (0.0,), dtype=cv2.CV_16U if rgb.dtype == np.uint16 else cv2.CV_8U)



def denoise_hq(rgb, strength=1.0, chroma=1.0):
    """'High quality' noise reduction: colour as denoise(), brightness by non-local
    means (patches compared across a 21x21 search area - keeps edges and fine
    texture better, and removes the dark speckles the pyramid leaves at high ISO).
    About 5x slower than denoise(). Tested on ISO 6400 D90 night shots (Dec 2026):
    best of the classical filters tried, on real shot pairs and on simulated noise."""
    if strength <= 0:
        return denoise(rgb, 0.0, chroma)
    base = denoise(rgb, 0.0, chroma) if chroma > 0 else rgb
    maxv = 65535.0 if rgb.dtype == np.uint16 else 255.0
    ycc = cv2.cvtColor(cv2.multiply(base, (1 / maxv,) * 3 + (0.0,), dtype=cv2.CV_32F), cv2.COLOR_RGB2YCrCb)
    y = ycc[..., 0]
    # noise of the brightness: neighbour differences, robust (MAD)
    sig = _mad_sigma(np.diff(y[::2, ::2] if y.size > 4_000_000 else y, axis=1)) / np.sqrt(2.0)
    h = float(1.6 * strength * sig * 65535.0)
    if h <= 0:
        return base
    y16 = cv2.multiply(y, 65535.0, dtype=cv2.CV_16U)
    y16 = cv2.fastNlMeansDenoising(y16, h=[h], templateWindowSize=7, searchWindowSize=21, normType=cv2.NORM_L1)
    ycc[..., 0] = cv2.multiply(y16, 1 / 65535.0, dtype=cv2.CV_32F)
    out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    return cv2.multiply(out, (maxv,) * 3 + (0.0,), dtype=cv2.CV_16U if rgb.dtype == np.uint16 else cv2.CV_8U)


def in_bands(fn, img, rows=1536, margin=128):
    """fn(img) worked in overlapping horizontal bands (bounded memory for very big
    images), the overlaps cross-faded so no seam shows even if fn measures each band
    a little differently."""
    h = img.shape[0]
    if h <= rows + 2 * margin:
        return fn(img)
    out = np.empty_like(img)
    starts = list(range(0, h, rows))
    prev = None                                   # (rows of the previous band's bottom overlap)
    for y0 in starts:
        y1 = min(h, y0 + rows)
        a0, a1 = max(0, y0 - margin), min(h, y1 + margin)
        part = fn(np.ascontiguousarray(img[a0:a1]))
        core = part[y0 - a0:y1 - a0].astype(np.float32)
        if prev is not None:                      # fade from the previous band over the first rows
            n = min(len(prev), y1 - y0)
            t = ((np.arange(n, dtype=np.float32) + 0.5) / n).reshape(-1, *([1] * (img.ndim - 1)))
            core[:n] = prev[:n] * (1 - t) + core[:n] * t
        out[y0:y1] = np.clip(core + (0.5 if img.dtype != np.float32 else 0), 0,
                             np.iinfo(img.dtype).max if img.dtype != np.float32 else np.inf).astype(img.dtype)
        # the previous band's view of the next rows (only the half of the margin
        # that still has enough context of its own)
        prev = part[y1 - a0:y1 - a0 + margin // 2].astype(np.float32) if y1 < h else None
    return out


# ======================================================================= DNG
def _source_exif(src):
    """Make/Model/capture settings from the original raw file's TIFF/EXIF header."""
    info = {"make": "", "model": "", "datetime": None, "exif": {}}
    try:
        with Image.open(src) as im:
            ex = im.getexif()
            info["make"] = str(ex.get(271, "") or "").strip("\x00 ")
            info["model"] = str(ex.get(272, "") or "").strip("\x00 ")
            sub = ex.get_ifd(0x8769)
            info["datetime"] = sub.get(36867) or ex.get(306)
            for tag in (33434, 33437, 34855, 36867, 37386):     # exposure, f-number, ISO, date, focal length
                if tag in sub:
                    info["exif"][tag] = sub[tag]
    except Exception:
        pass
    try:                                    # lens (and everything for CR3, which Pillow can't read)
        import ir_meta
        m = ir_meta.read(src)
        info["make"] = info["make"] or (m.get("make") or "")
        info["model"] = info["model"] or (m.get("model") or "")
        for tag, key in ((33434, "exposure"), (33437, "fnumber"), (34855, "iso"), (37386, "focal"),
                         (41989, "focal35")):
            if tag not in info["exif"] and m.get(key):
                info["exif"][tag] = m[key]
        if m.get("lens"):
            info["exif"][42036] = str(m["lens"])
        if m.get("lens_range"):
            info["exif"][42034] = tuple(float(x) for x in m["lens_range"])
    except Exception:
        pass
    return info


def _rational(x, signed=False, den=10000):
    import fractions
    fr = fractions.Fraction(float(x)).limit_denominator(1000000 if not signed else 100000)
    if fr.denominator == 0:
        fr = fractions.Fraction(int(round(float(x) * den)), den)
    return fr.numerator, fr.denominator


def write_dng(path, frame, src, wb=None):
    """Write the (hot-pixel repaired) raw mosaic as an uncompressed DNG 1.4:
    still a raw file, so white balance, exposure, colour and noise remain fully
    adjustable in Adobe Camera Raw / Lightroom / Photoshop, darktable,
    RawTherapee (and GIMP via those). Only the visible sensor area is stored;
    the noisy outer border is hidden with DefaultCrop, not thrown away."""
    import struct
    raw = frame.raw
    data = np.ascontiguousarray(np.asarray(raw.raw_image_visible), dtype="<u2")
    h, w = data.shape
    cols = np.asarray(raw.raw_colors_visible)[:2, :2]
    desc = raw.color_desc.decode() if isinstance(raw.color_desc, bytes) else str(raw.color_desc)
    cfa = [{"R": 0, "G": 1, "B": 2}[desc[int(c)]] for c in cols.ravel()]
    bl = list(np.asarray(raw.black_level_per_channel, float))
    black = [int(round(bl[int(c)])) if int(c) < len(bl) else 0 for c in cols.ravel()]
    white = int(raw.white_level)
    cam_xyz = np.asarray(raw.rgb_xyz_matrix, float)[:3, :3]
    if not np.abs(cam_xyz).sum() > 0:
        cam_xyz = np.linalg.inv(_XYZ_SRGB)                  # fallback: treat camera as sRGB
    wb = np.asarray(wb if wb is not None else raw.camera_whitebalance, float)[:3]
    if not np.all(wb > 0):
        wb = np.asarray(raw.daylight_whitebalance, float)[:3]
    neutral = (wb[1] / wb) if np.all(wb > 0) else np.ones(3)
    neutral = neutral / neutral.max()
    flip = int(getattr(raw.sizes, "flip", 0) or 0)
    orientation = {0: 1, 3: 3, 5: 8, 6: 6}.get(flip, 1)
    meta = _source_exif(src)
    make = meta["make"] or "Unknown"
    model = meta["model"] or "Camera"
    unique = model if model.lower().startswith(make.lower()[:5].lower()) else f"{make} {model}"
    b = 10 if min(w, h) > 400 else 0                        # same border the TIFF output trims
    import datetime
    dt = str(meta["datetime"] or datetime.datetime.now().strftime("%Y:%m:%d %H:%M:%S"))[:19]

    # ---- tiny TIFF writer -------------------------------------------------
    BYTE, ASCII, SHORT, LONG, RATIONAL, SRATIONAL = 1, 2, 3, 4, 5, 10

    def pack(typ, vals):
        if typ == ASCII:
            return vals.encode("ascii", "replace") + b"\x00"
        if typ == BYTE:
            return bytes(vals)
        if typ == SHORT:
            return struct.pack(f"<{len(vals)}H", *vals)
        if typ == LONG:
            return struct.pack(f"<{len(vals)}I", *vals)
        if typ in (RATIONAL, SRATIONAL):
            out = b""
            for v in vals:
                n, d = _rational(v, typ == SRATIONAL)
                out += struct.pack("<ii" if typ == SRATIONAL else "<II", n, d)
            return out
        raise ValueError(typ)

    def count(typ, vals):
        return len(vals) + 1 if typ == ASCII else len(vals)

    ifd0 = [
        (254, LONG, [0]), (256, LONG, [w]), (257, LONG, [h]), (258, SHORT, [16]), (259, SHORT, [1]),
        (262, SHORT, [32803]), (271, ASCII, make), (272, ASCII, model), (273, LONG, [0]),
        (274, SHORT, [orientation]), (277, SHORT, [1]), (278, LONG, [h]), (279, LONG, [w * h * 2]),
        (284, SHORT, [1]), (305, ASCII, "ir_hotpixel_fix"), (306, ASCII, dt),
        (33421, SHORT, [2, 2]), (33422, BYTE, cfa), (34665, LONG, [0]),
        (50706, BYTE, [1, 4, 0, 0]), (50707, BYTE, [1, 1, 0, 0]), (50708, ASCII, unique),
        (50710, BYTE, [0, 1, 2]), (50711, SHORT, [1]), (50713, SHORT, [2, 2]), (50714, LONG, black),
        (50717, LONG, [white]), (50719, LONG, [b, b]), (50720, LONG, [w - 2 * b, h - 2 * b]),
        (50721, SRATIONAL, list(cam_xyz.ravel())), (50728, RATIONAL, list(neutral)),
        (50778, SHORT, [21]),
    ]
    exif = []
    ex = meta["exif"]
    if 33434 in ex:
        exif.append((33434, RATIONAL, [float(ex[33434])]))
    if 33437 in ex:
        exif.append((33437, RATIONAL, [float(ex[33437])]))
    if 34855 in ex:
        iso = ex[34855]
        exif.append((34855, SHORT, [int(iso[0] if isinstance(iso, tuple) else iso)]))
    if 36867 in ex:
        exif.append((36867, ASCII, str(ex[36867])[:19]))
    if 37386 in ex:
        exif.append((37386, RATIONAL, [float(ex[37386])]))
    if 41989 in ex:
        exif.append((41989, SHORT, [int(round(float(ex[41989])))]))      # focal length in 35 mm
    if 42034 in ex:
        exif.append((42034, RATIONAL, [float(v) for v in ex[42034]]))   # lens focal / aperture range
    if 42036 in ex:
        exif.append((42036, ASCII, str(ex[42036])[:120]))               # lens model
    exif.append((36864, 7, b"0230"))                       # ExifVersion (UNDEFINED)

    def layout(entries, start):
        """Return (ifd_bytes_len, extra_blobs) with offsets assigned from `start`."""
        n = len(entries)
        ifd_len = 2 + 12 * n + 4
        cursor = start + ifd_len
        blobs = []
        for tag, typ, vals in entries:
            data_b = vals if typ == 7 else pack(typ, vals)
            if len(data_b) > 4:
                if cursor % 2:
                    cursor += 1
                blobs.append((tag, cursor, data_b))
                cursor += len(data_b)
        return ifd_len, blobs, cursor

    def build(entries, start, overrides):
        ifd_len, blobs, end = layout(entries, start)
        offsets = {tag: off for tag, off, _ in blobs}
        out = struct.pack("<H", len(entries))
        for tag, typ, vals in sorted(entries, key=lambda e: e[0]):
            if tag in overrides:
                vals = [overrides[tag]]
            data_b = vals if typ == 7 else pack(typ, vals)
            cnt = len(data_b) if typ == 7 else count(typ, vals)
            if len(data_b) > 4:
                field = struct.pack("<I", offsets[tag])
            else:
                field = data_b.ljust(4, b"\x00")
            out += struct.pack("<HHI", tag, typ, cnt) + field
        out += struct.pack("<I", 0)
        body = bytearray(out)
        for tag, off, data_b in blobs:
            pad = off - (start + len(body))
            body += b"\x00" * pad + data_b
        return bytes(body), end

    ifd0.sort(key=lambda e: e[0])
    exif.sort(key=lambda e: e[0])
    _, _, end0 = layout(ifd0, 8)
    exif_off = end0 + (end0 % 2)
    _, _, end1 = layout(exif, exif_off)
    data_off = (end1 + 15) // 16 * 16
    ifd0_bytes, _ = build(ifd0, 8, {273: data_off, 34665: exif_off})
    exif_bytes, _ = build(exif, exif_off, {})
    part = _partial(path)
    try:
        with open(part, "wb") as fh:
            fh.write(b"II*\x00" + struct.pack("<I", 8))
            fh.write(ifd0_bytes)
            fh.write(b"\x00" * (exif_off - fh.tell()))
            fh.write(exif_bytes)
            fh.write(b"\x00" * (data_off - fh.tell()))
            fh.write(data.tobytes())
        _finish(part, path)
    finally:
        _discard(part)



def photo_iso(path):
    """(ISO from EXIF or None, whether the file has camera EXIF at all)."""
    try:
        meta = _source_exif(path)
        iso = meta["exif"].get(34855)
        iso = iso[0] if isinstance(iso, (tuple, list)) else iso
        return (int(iso) if iso else None), bool(meta["make"] or meta["model"])
    except Exception:
        return None, False


def _each_by_iso(args, path):
    """Per-image detection for high-ISO photos (--detect-each-iso). A camera photo
    with no ISO in its EXIF counts as high ISO: the D90 leaves it out at its Hi
    settings (above 3200). Files without camera EXIF don't."""
    lim = int(getattr(args, "detect_each_iso", 0) or 0)
    if lim <= 0:
        return False
    iso, camera = photo_iso(path)
    return iso >= lim if iso is not None else camera


# =============================================================== diagnostics
DIAG_MAX_EXTRA = 300            # strongest new candidates kept per file
_DIAG_LAST = [None]


def _diag_set(d):
    _DIAG_LAST[0] = d


def _diag_take():
    d, _DIAG_LAST[0] = _DIAG_LAST[0], None
    return d


def _same_colour_neighbours(mosaic, ys, xs):
    """(8, n) values of the 8 same-colour neighbours (2 photosites away)."""
    h, w = mosaic.shape
    return np.stack([mosaic[_mirror(ys + dy, h), _mirror(xs + dx, w)]
                     for dy in (-2, 0, 2) for dx in (-2, 0, 2) if dy or dx]).astype(np.float32)


def _conditions(src, raw=None):
    """Shooting conditions: camera, exposure, ISO, white balance..."""
    meta = _source_exif(src)
    ex = meta["exif"]
    fl = lambda v: round(float(v), 6) if v is not None else None
    iso = ex.get(34855)
    d = {"camera": f"{meta['make']} {meta['model']}".strip(),
         "datetime": str(meta["datetime"]) if meta["datetime"] else None,
         "exposure_s": fl(ex.get(33434)), "f_number": fl(ex.get(33437)),
         "iso": int(iso[0] if isinstance(iso, tuple) else iso) if iso is not None else None,
         "focal_mm": fl(ex.get(37386)),
         "exif_white_balance": ex.get(41987), "exif_light_source": ex.get(37384)}
    if raw is not None:
        try:
            d["wb_multipliers_rgbg"] = [round(float(v), 5) for v in raw.camera_whitebalance]
            d["black_level"] = [int(v) for v in raw.black_level_per_channel]
            d["white_level"] = int(raw.white_level)
        except Exception:
            pass
    return d


def diag_raw(fr, map_mask, args, src):
    """Per-photo measurements for a raw file (taken before the repair)."""
    raw, mos = fr.raw, fr.mosaic
    d = {"kind": "raw", "sensor": fr.key, **_conditions(src, raw)}
    try:
        pat = np.asarray(raw.raw_pattern)
        desc = raw.color_desc.decode() if isinstance(raw.color_desc, bytes) else str(raw.color_desc)
        d["cfa"] = "".join(desc[int(c)] for c in pat.ravel())        # colour at (0,0),(0,1),(1,0),(1,1)
    except Exception:
        d["cfa"] = None
    # scene light per CFA position: mean and 99th percentile (cheap subsample)
    d["scene_mean"] = [round(float(mos[i::2, j::2][::4, ::4].mean()), 2) for i in (0, 1) for j in (0, 1)]
    d["scene_p99"] = [int(np.percentile(mos[i::2, j::2][::4, ::4], 99)) for i in (0, 1) for j in (0, 1)]
    if map_mask is not None and map_mask.shape == mos.shape:
        ys, xs = np.nonzero(map_mask)                     # same order as the log header
        nb = _same_colour_neighbours(mos, ys, xs)
        med = np.median(nb, 0)
        spread = 1.4826 * np.median(np.abs(nb - med), 0)
        d["map_value"] = mos[ys, xs].astype(int).tolist()
        d["map_background"] = np.round(med).astype(int).tolist()
        d["map_spread"] = np.round(spread, 1).tolist()
        d["_map_yx"] = (ys, xs)                           # internal: for the after-repair values
    else:
        map_mask = np.zeros(mos.shape, bool)
    # isolated hot photosites the map does not know about
    cand = detect_raw(fr, args.sigma, args.raw_min_abs, args.raw_max_blob) & ~map_mask
    cy, cx = np.nonzero(cand)
    if len(cy):
        nb = _same_colour_neighbours(mos, cy, cx)
        bg = np.median(nb, 0)
        exc = mos[cy, cx].astype(np.float32) - bg
        order = np.argsort(-exc)[:DIAG_MAX_EXTRA]
        strong = max(100.0, 0.025 * (fr.white - fr.black))       # clearly visible, not just noise
        d["new_candidates_total"] = int(len(cy))
        d["new_candidates_strong"] = int((exc > strong).sum())
        d["new_candidates"] = [[int(cy[i]), int(cx[i]), int(mos[cy[i], cx[i]]), int(bg[i])] for i in order]
    else:
        d["new_candidates_total"], d["new_candidates_strong"], d["new_candidates"] = 0, 0, []
    return d


def diag_raw_after(d, fr):
    """Add the values of the known hot pixels after repair (checks the repair)."""
    yx = d.pop("_map_yx", None)
    if yx is not None:
        d["map_after"] = fr.mosaic[yx[0], yx[1]].astype(int).tolist()


def _blob_stats(img, labels, n, stats):
    """Per blob: centroid, area, and per-channel peak excess over a surrounding ring."""
    h, w = img.shape[:2]
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        x0, y0, x1, y1 = max(0, x - 8), max(0, y - 8), min(w, x + bw + 8), min(h, y + bh + 8)
        win = img[y0:y1, x0:x1].astype(np.float32)
        inner = np.zeros(win.shape[:2], bool)
        inner[max(0, y - 3 - y0):y + bh + 3 - y0, max(0, x - 3 - x0):x + bw + 3 - x0] = True
        ring = win[~inner]
        bg = np.median(ring, 0) if len(ring) else np.zeros(3)
        blob = labels[y0:y1, x0:x1] == i
        peak = win[blob].max(0)
        cy, cx = np.argwhere(blob).mean(0)
        out.append([int(round(y0 + cy)), int(round(x0 + cx)), int(area)] +
                   [int(round(v)) for v in (peak - bg)] + [int(round(v)) for v in bg])
    return out          # [y, x, area, excess_R, excess_G, excess_B, bg_R, bg_G, bg_B]


def diag_rgb(rgb, map_core, args, src):
    """Per-photo measurements for a JPEG/TIFF/PNG (taken before the repair)."""
    d = {"kind": "image", "size": [rgb.shape[1], rgb.shape[0]], **_conditions(src)}
    d["scene_mean_rgb"] = [round(float(rgb[::4, ::4, c].mean()), 2) for c in range(3)]
    known = np.zeros(rgb.shape[:2], bool) if map_core is None else map_core
    if known.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(known.astype(np.uint8), connectivity=8)
        d["map_spots"] = _blob_stats(rgb, lab, n, st)
        d["_map_blobs"] = (n, lab, st)
    near = cv2.dilate(known.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    cand = detect_rgb(rgb, args.sigma, args.min_abs, args.max_blob) & ~near
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    spots = _blob_stats(rgb, lab, n, st) if n > 1 else []
    spots.sort(key=lambda r: -max(r[3:6]))
    d["new_candidates_total"] = len(spots)
    d["new_candidates_strong"] = sum(1 for r in spots if max(r[3:6]) > 60)
    d["new_candidates"] = spots[:DIAG_MAX_EXTRA]
    return d


def diag_rgb_after(d, out):
    blobs = d.pop("_map_blobs", None)
    if blobs is not None:
        n, lab, st = blobs
        d["map_spots_after"] = [r[3:6] for r in _blob_stats(out, lab, n, st)]


class DiagLog:
    """Writes _diagnostics/diagnostics_<date-time>.jsonl.gz in the output folder:
    a header line (settings, notes, map coordinates) then one line per file.
    Compressed text (JSON lines) - open with 7-Zip, or send it as it is."""

    def __init__(self, out_dir, args, maps, notes=""):
        import datetime
        import gzip
        import hashlib
        d = Path(out_dir) / "_diagnostics"
        d.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = d / f"diagnostics_{stamp}.jsonl.gz"
        self.fh = gzip.open(self.path, "at", encoding="utf-8")
        try:
            script_md5 = hashlib.md5(Path(__file__).read_bytes()).hexdigest()
        except Exception:
            script_md5 = None
        keep = ("raw_output", "sigma", "min_abs", "max_blob", "raw_min_abs", "raw_max_blob", "each_min_abs",
                "detect_each", "detect_each_iso", "nr", "nr_chroma", "nr_method", "bright", "raw_border", "recursive", "video_samples",
                "video_motion", "map", "workers")
        header = {"record": "header", "version": 1, "created": stamp, "script_md5": script_md5,
                  "notes": notes or "", "settings": {k: getattr(args, k, None) for k in keep},
                  "maps": {}}
        for key, m in (maps or {}).items():
            if key.startswith("raw_"):
                ys, xs = np.nonzero(m)
                header["maps"][key] = {"hot_pixels": int(len(ys)), "yx": np.stack([ys, xs], 1).tolist()}
            else:
                header["maps"][key] = {"hot_pixels": int(m.sum())}
        self.write(header)

    def write(self, rec):
        try:
            self.fh.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
            self.fh.flush()
        except Exception:
            pass

    def file(self, f, args, ok, secs, dst, diag, fp=None):
        rec = {"record": "file", "file": display_name(f, args), "fingerprint": fp, "ok": bool(ok),
               "seconds": round(float(secs or 0), 2),
               "output": [Path(d).name for d in dst] if isinstance(dst, (list, tuple)) else
                         (Path(dst).name if dst else None)}
        if diag:
            rec.update(diag)
        self.write(rec)

    def close(self):
        try:
            self.fh.close()
        except Exception:
            pass


# ================================================================== RGB mode
def _per_channel(fn, arr):
    return np.stack([fn(np.ascontiguousarray(arr[..., c])) for c in range(arr.shape[2])], -1)


def analyse(rgb):
    """Brightness excess over the local background and local noise level, per channel."""
    bg = _per_channel(lambda ch: cv2.medianBlur(ch, 11), rgb).astype(np.int16)
    diff = rgb.astype(np.int16) - bg
    absd = np.clip(np.abs(diff), 0, 255).astype(np.uint8)
    mad = _per_channel(lambda ch: cv2.medianBlur(ch, 31), absd).astype(np.float32)
    return diff, 1.4826 * mad + 1.0


def detect_rgb(rgb, sigma=8.0, min_abs=20, max_blob=49):
    """Isolated outlier blobs (hot-pixel cores) in an 8-bit RGB image."""
    diff, noise = analyse(rgb)
    hit = ((diff > sigma * noise) & (diff > min_abs)).any(axis=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(hit.astype(np.uint8), connectivity=8)
    side = int(np.ceil(np.sqrt(max_blob))) + 2          # blobs must also be compact
    keep = np.zeros(n, bool)
    keep[1:] = ((stats[1:, cv2.CC_STAT_AREA] <= max_blob)
                & (stats[1:, cv2.CC_STAT_WIDTH] <= side)
                & (stats[1:, cv2.CC_STAT_HEIGHT] <= side))
    return keep[labels]


def halo(rgb, core, reach=6, low_sigma=3.0, low_abs=8):
    """Extend each defect core over its connected colour fringe (demosaic/JPEG smear).
    Only small windows around the defects are analysed (defects cover a tiny
    fraction of the frame), which is ~20x faster than analysing the whole image."""
    if not core.any():
        return core
    h, w = core.shape
    pad = reach + 32                                  # context for the 31px noise estimate
    out = core.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    # group nearby defects into windows so overlapping work is done once
    boxes = []
    for i in range(1, n):
        x, y, bw, bh = stats[i, :4]
        boxes.append([max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)])
    boxes.sort()
    merged = []
    for b in boxes:
        if merged and b[0] <= merged[-1][2] and b[1] <= merged[-1][3] and b[3] >= merged[-1][1]:
            m = merged[-1]
            m[0], m[1], m[2], m[3] = min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])
        else:
            merged.append(b)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    for x0, y0, x1, y1 in merged:
        sub, c = rgb[y0:y1, x0:x1], core[y0:y1, x0:x1]
        diff, noise = analyse(sub)
        weak = ((np.abs(diff) > low_sigma * noise) & (np.abs(diff) > low_abs)).any(axis=2)
        zone = cv2.dilate(c.astype(np.uint8), se).astype(bool)
        nl, lab = cv2.connectedComponents(((weak & zone) | c).astype(np.uint8), connectivity=8)
        touch = np.zeros(nl, bool)
        touch[np.unique(lab[c])] = True
        touch[0] = False
        out[y0:y1, x0:x1] |= touch[lab]
    return out


def _mask_windows(mask, margin):
    """Bounding windows (x0, y0, x1, y1) around the blobs of a mask, padded by margin."""
    h, w = mask.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(max(0, x - margin), max(0, y - margin), min(w, x + bw + margin), min(h, y + bh + margin))
            for x, y, bw, bh, _ in stats[1:]]


def inpaint_windows(img, mask_u8, radius, windows=None):
    """cv2.inpaint, but only inside small windows around the masked areas
    (same result, far less work when defects cover a tiny part of the frame)."""
    out = img.copy()
    if windows is None:
        windows = _mask_windows(mask_u8 > 0, radius + 4)
    for x0, y0, x1, y1 in windows:
        out[y0:y1, x0:x1] = cv2.inpaint(np.ascontiguousarray(out[y0:y1, x0:x1]),
                                        np.ascontiguousarray(mask_u8[y0:y1, x0:x1]), radius, cv2.INPAINT_TELEA)
    return out


def repair_rgb(rgb, core, grow=1, radius=3, reach=6):
    if not core.any():
        return rgb.copy(), core
    region = halo(rgb, core, reach)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
    mask = cv2.dilate(region.astype(np.uint8), k)
    return inpaint_windows(rgb, mask * 255, radius), mask.astype(bool)


def to_landscape(a):
    return np.ascontiguousarray(np.rot90(a, -1)) if a.shape[0] > a.shape[1] else a


def rgb_map_for(rgb, maps, suffix="", like=None):
    """Stored RGB map for this image size, handling 90-degree rotation.
    `like`: the already-rotated main map, so a companion map turns the same way."""
    h, w = rgb.shape[:2]
    m = maps.get(f"rgb_{max(w, h)}x{min(w, h)}{suffix}")
    if m is None or h <= w:
        return m
    if suffix:
        main = maps.get(f"rgb_{max(w, h)}x{min(w, h)}")
        turn = -1 if (like is not None and main is not None
                      and np.array_equal(np.rot90(main, -1), like)) else 1
        return np.rot90(m, turn)
    excess = rgb.max(axis=2).astype(np.int16) - cv2.medianBlur(rgb.max(axis=2), 5).astype(np.int16)
    cands = [np.rot90(m, 1), np.rot90(m, -1)]
    scores = [excess[c].mean() if c.any() else 0 for c in cands]
    return cands[int(np.argmax(scores))]




# ============================================================ planning / ETA
TYPE_NAMES = {".jpeg": "JPEG", ".jpg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF"}


def type_label(f):
    ext = Path(f).suffix.lower()
    return TYPE_NAMES.get(ext, ext.lstrip(".").upper())


def file_kind(f):
    return "video" if is_video(f) else "raw" if is_raw(f) else "image"


def app_data_dir():
    """Where settings, logs and learned speeds live:
    Windows %APPDATA%\\IR Hotpixel Cleaner, Linux ~/.config/ir-hotpixel-cleaner
    (or $XDG_CONFIG_HOME), macOS ~/Library/Application Support/IR Hotpixel Cleaner."""
    if os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "IR Hotpixel Cleaner"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "IR Hotpixel Cleaner"
    if sys.platform.startswith("linux"):
        base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
        return Path(base) / "ir-hotpixel-cleaner"
    return Path.home() / "IR Hotpixel Cleaner"


def speed_path():
    return app_data_dir() / "speed.json"


class SpeedModel:
    """Predicts how long each file takes on *this* computer.

    Work is measured in what actually costs time - not file size:
      raw   : seconds per file (a camera's raw files all have the same pixel count)
      image : seconds per megapixel
      video : learning its hot pixels (~40 sample frames) always happens;
              repairing every frame only happens when hot pixels are found -
              clips without any are copied unchanged in a couple of seconds.
              So the repair part is weighted by how often your videos need it.
    Starting values were measured on a modest 2-core PC; every finished file
    adjusts them, and they are remembered between runs, so estimates settle on
    this PC's real speed."""

    BASE = {"raw": 3.7, "raw_dng": 0.6, "raw_both": 4.0, "image": 0.04, "video_learn": 0.2, "video_frame": 0.018}
    KEYS = ("raw", "raw_dng", "raw_both", "image", "video_learn", "video_frame")

    def __init__(self):
        self.factor = {k: 1.0 for k in self.KEYS}
        self.p_repair = 0.3                   # share of videos that turn out to need repair
        self.calibrated = False
        try:
            saved = json.loads(speed_path().read_text(encoding="utf-8"))
            for k in self.KEYS:
                if k in saved:
                    self.factor[k] = float(saved[k])
            self.p_repair = float(saved.get("p_repair", self.p_repair))
            self.calibrated = bool(saved.get("calibrated", False))
        except Exception:
            pass

    def _parts(self, item):
        k = item["kind"]
        if k in ("raw", "raw_dng", "raw_both"):
            return self.BASE[k] * self.factor[k], 0.0
        if k == "image":
            return self.BASE["image"] * item["mp"] * self.factor["image"], 0.0
        learn = 0.1 + self.BASE["video_learn"] * min(item["frames"], item.get("samples", 40)) * item["mp"]
        frames = self.BASE["video_frame"] * item["frames"] * item["mp"]
        return learn * self.factor["video_learn"], frames * self.factor["video_frame"]

    def seconds(self, item):
        fixed, repair = self._parts(item)
        return fixed + self.p_repair * repair

    def learn(self, item, actual, text=""):
        """Blend a measured time (and, for videos, whether it needed repair) into the model."""
        if actual <= 0:
            return
        self.calibrated = True
        blend = lambda old, ratio: 0.7 * old + 0.3 * min(max(ratio, 0.05), 20.0)
        k = item["kind"]
        fixed, repair = self._parts(item)
        if k in ("raw", "raw_dng", "raw_both", "image"):
            self.factor[k] = blend(self.factor[k], actual / max(fixed / self.factor[k], 1e-6))
            return
        repaired = "hot pixels in" in text            # "repaired N hot pixels in M frames"
        self.p_repair = 0.8 * self.p_repair + 0.2 * (1.0 if repaired else 0.0)
        learn_base = fixed / self.factor["video_learn"]
        if repaired and repair > 0:
            frame_base = repair / self.factor["video_frame"]
            spent_on_frames = max(actual - fixed, 0.05 * actual)
            self.factor["video_frame"] = blend(self.factor["video_frame"], spent_on_frames / frame_base)
        else:
            self.factor["video_learn"] = blend(self.factor["video_learn"], actual / learn_base)

    def save(self):
        try:
            p = speed_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            data = dict(self.factor, p_repair=self.p_repair, calibrated=self.calibrated)
            p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass


def scan_files(files, args=None):
    """Cheap look at every file (headers only): type, size and amount of work."""
    samples = getattr(args, "video_samples", 40) if args is not None else 40
    items = []
    for f in files:
        f = Path(f)
        kind = file_kind(f)
        if kind == "raw" and args is not None:
            fm = getattr(args, "only_formats", {}).get(str(f)) or raw_formats(args)
            if fm == ["dng"]:
                kind = "raw_dng"                        # stays raw: no conversion, much quicker
            elif "dng" in fm:
                kind = "raw_both"
        it = {"path": f, "kind": kind, "type": type_label(f), "bytes": 0, "mp": 0.0,
              "frames": 0, "samples": samples}
        if is_raw(f) and args is not None:
            it["outputs"] = list(getattr(args, "only_formats", {}).get(str(f)) or raw_formats(args))
        else:
            it["outputs"] = [f.suffix.lower().lstrip(".")]
        try:
            it["bytes"] = f.stat().st_size
        except OSError:
            pass
        try:
            if it["kind"] == "image":
                with Image.open(f) as im:
                    it["mp"] = im.size[0] * im.size[1] / 1e6
            elif it["kind"] == "video":
                n, _, w, h = video_info(f)
                it["frames"], it["mp"] = max(n, 1), w * h / 1e6
        except Exception:
            it["mp"] = it["mp"] or 12.0
            it["frames"] = it["frames"] or 1
        items.append(it)
    return items


def human_size(n):
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024


def human_time(sec):
    sec = int(round(sec))
    if sec < 60:
        return f"{max(sec, 1)} s"
    if sec < 3600:
        m, s_ = divmod(sec, 60)
        return f"{m} min {s_:02d} s" if m < 10 else f"{m} min"
    h, m = divmod(sec // 60, 60)
    return f"{h} h {m:02d} min"


def sizes_path():
    return speed_path().with_name("sizes.json")


OUT_LABEL = {"tif": "TIFF", "tiff": "TIFF", "dng": "DNG", "png": "PNG", "jpg": "JPEG", "jpeg": "JPEG"}


def out_label(ext):
    return OUT_LABEL.get(ext.lower(), ext.upper())


class SizeModel:
    """Predicts the size of the cleaned files (per output format).

    Most outputs scale with the original's size (a noisier/more detailed photo
    compresses less well both in the camera and here), so each format is
    predicted as  ratio x original size  - e.g. NEF -> 16-bit TIFF is ~6x.
    A DNG holds the raw data uncompressed, so its size hardly depends on the
    NEF's size: it is predicted as the average DNG size seen so far.
    Starting values were measured on D90 files; every finished file adjusts
    them and they are remembered between runs."""

    RATIO = {"raw>tif": 6.0, "raw>png": 6.5, "raw>jpg": 0.55,      # x original size
             "image": 0.65, "image_lossless": 1.0, "video": 1.1}
    DNG_BYTES = 25.0e6                                           # D90: 4352x2868 x 16 bit

    def __init__(self):
        self.ratio = dict(self.RATIO)
        self.dng = {}                                            # raw extension -> bytes
        self.calibrated = False
        try:
            saved = json.loads(sizes_path().read_text(encoding="utf-8"))
            self.ratio.update({k: float(v) for k, v in saved.get("ratio", {}).items()})
            self.dng = {k: float(v) for k, v in saved.get("dng", {}).items()}
            self.calibrated = bool(saved.get("calibrated", False))
        except Exception:
            pass

    @staticmethod
    def _key(item, ext):
        if item["kind"].startswith("raw"):
            return "raw>" + ("jpg" if ext in ("jpg", "jpeg") else "png" if ext == "png" else "tif")
        if item["kind"] == "video":
            return "video"
        return "image" if ext in ("jpg", "jpeg") else "image_lossless"

    def predict(self, item):
        """{output extension: predicted bytes} for one file."""
        out = {}
        src = Path(item["path"]).suffix.lower()
        for ext in item.get("outputs") or [Path(item["path"]).suffix.lower().lstrip(".")]:
            if ext == "dng" and item["kind"].startswith("raw"):
                out[ext] = self.dng.get(src, self.DNG_BYTES)
            else:
                out[ext] = self.ratio.get(self._key(item, ext), 1.0) * item["bytes"]
        return out

    def learn(self, item, dsts):
        """Blend the real sizes of the files just written into the model."""
        src = Path(item["path"]).suffix.lower()
        dsts = dsts if isinstance(dsts, (list, tuple)) else [dsts] if dsts else []
        for d in dsts:
            try:
                n = Path(d).stat().st_size
            except OSError:
                continue
            ext = Path(d).suffix.lower().lstrip(".")
            self.calibrated = True
            if ext == "dng" and item["kind"].startswith("raw"):
                self.dng[src] = 0.5 * self.dng.get(src, n) + 0.5 * n
            elif item["bytes"] > 0:
                k = self._key(item, ext)
                r = min(max(n / item["bytes"], 0.01), 100.0)
                self.ratio[k] = 0.7 * self.ratio.get(k, r) + 0.3 * r

    def save(self):
        try:
            p = sizes_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"ratio": self.ratio, "dng": self.dng, "calibrated": self.calibrated},
                                    indent=2), encoding="utf-8")
        except Exception:
            pass


def free_space(folder):
    """Free bytes on the drive holding `folder` (or its nearest existing parent)."""
    import shutil
    p = Path(folder).resolve() if folder else None
    while p is not None and not p.exists():
        p = p.parent if p.parent != p else None
    try:
        return shutil.disk_usage(str(p)).free if p is not None else None
    except OSError:
        return None


def output_size_lines(items, sizes, out_dir=None):
    """Per output-type breakdown of the estimated size of the cleaned files."""
    groups = {}
    for it in items:
        for ext, n in sizes.predict(it).items():
            g = groups.setdefault(out_label(ext), {"n": 0, "bytes": 0.0, "from": set()})
            g["n"] += 1
            g["bytes"] += n
            g["from"].add(it["type"])
    if not groups:
        return []
    lines = ["Estimated size of the cleaned files:"]
    for t, g in sorted(groups.items(), key=lambda kv: -kv[1]["bytes"]):
        src = sorted(g["from"])
        made = "" if src == [t] else f"  (from {', '.join(src)})"
        lines.append(f"  {t:<5} {g['n']:>6,} file{'s' if g['n'] != 1 else ' '}  "
                     f"~{human_size(g['bytes']):>9}{made}")
    total = sum(g["bytes"] for g in groups.values())
    nfiles = sum(g["n"] for g in groups.values())
    lines.append(f"  Total {nfiles:>6,} file{'s' if nfiles != 1 else ' '}  ~{human_size(total):>9}"
                 + ("" if sizes.calibrated else "  (first-run estimate; it adapts as files finish)"))
    free = free_space(out_dir) if out_dir else None
    if free is not None:
        if free < total * 1.1:
            lines.append(f"  WARNING: only {human_size(free)} free on the output drive - "
                         f"not enough for about {human_size(total)} of cleaned files.")
        else:
            lines.append(f"  Free space on the output drive: {human_size(free)}")
    return lines


def estimated_output_bytes(items, sizes):
    return sum(sum(sizes.predict(it).values()) for it in items)


def plan_order(items, model):
    """Longest jobs first: with several files in progress at once, starting
    the big ones (videos, raw files) early and filling gaps with quick ones at
    the end finishes soonest; small-first leaves cores idle at the end."""
    return sorted(items, key=lambda it: model.seconds(it), reverse=True)


def estimate_wall(items, model, workers):
    """Wall-clock estimate: total work shared over the parallel jobs, but never
    less than the single longest file (one file can't be split)."""
    if not items:
        return 0.0
    secs = [model.seconds(it) for it in items]
    return max(sum(secs) / max(workers, 1), max(secs))


def summary_lines(items, model, workers, sizes=None, out_dir=None):
    """Per-type breakdown + total + time estimate (+ size of the cleaned
    files when a SizeModel is given), for display before a run."""
    groups = {}
    for it in items:
        g = groups.setdefault(it["type"], {"n": 0, "bytes": 0, "frames": 0, "secs": 0.0})
        g["n"] += 1
        g["bytes"] += it["bytes"]
        g["frames"] += it["frames"]
        g["secs"] += model.seconds(it)
    lines = []
    for t, g in sorted(groups.items(), key=lambda kv: -kv[1]["secs"]):
        extra = f", {g['frames']:,} frames" if g["frames"] else ""
        lines.append(f"  {t:<5} {g['n']:>6,} file{'s' if g['n'] != 1 else ' '}  {human_size(g['bytes']):>10}{extra}")
    tb = sum(it["bytes"] for it in items)
    lines.append(f"  Total {len(items):>6,} file{'s' if len(items) != 1 else ' '}  {human_size(tb):>10}")
    lines.append(f"Estimated time: about {human_time(estimate_wall(items, model, workers))} "
                 f"using {workers} parallel job{'s' if workers > 1 else ''}"
                 + ("" if model.calibrated else
                    " (first-run estimate; it adapts to this PC as files finish)"))
    if sizes is not None:
        lines += output_size_lines(items, sizes, out_dir)
    return lines


class ProgressClock:
    """Live time-remaining from the work still to do (not the number of files)."""

    def __init__(self, items, model, workers, sizes=None):
        self.model, self.workers, self.sizes = model, max(workers, 1), sizes
        self.left = {str(it["path"]): it for it in items}

    def finished(self, path, secs, text="", dsts=None):
        it = self.left.pop(str(path), None)
        if it is not None and secs:
            self.model.learn(it, secs, text)
        if it is not None and dsts and self.sizes is not None:
            self.sizes.learn(it, dsts)

    def remaining(self):
        return estimate_wall(list(self.left.values()), self.model, self.workers)


# ===================================================================== video
def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, fps, w, h


def sample_video_frames(path, count):
    """Yield (index, BGR frame) for `count` frames spread evenly through the video."""
    n, _, _, _ = video_info(path)
    cap = cv2.VideoCapture(str(path))
    idxs = sorted(set(np.linspace(0, max(n - 1, 0), max(1, min(count, n or count))).astype(int)))
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            yield i, fr
    cap.release()


def _camera_shift(frames):
    """Largest whole-picture displacement (pixels) of any sampled frame relative
    to the first one, via phase correlation on a downscaled copy."""
    def prep(fr):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        s = 320.0 / max(g.shape)
        return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s
    ref, s = prep(frames[0])
    win = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_32F)
    best = 0.0
    for fr in frames[1:]:
        g, _ = prep(fr)
        (dx, dy), resp = cv2.phaseCorrelate(ref, g, win)
        if resp > 0.05:
            best = max(best, float(np.hypot(dx, dy)) / s)
    return best


def learn_video_map(frames, args):
    """Hot pixels of one video: compact outliers that recur in the same place
    while the scene moves, confirmed by the same persistence test as stills."""
    count, n = None, len(frames)
    for fr in frames:
        m = detect_rgb(fr, args.sigma, args.min_abs, args.max_blob)
        count = m.astype(np.uint16) if count is None else count + m
    need = max(2, int(np.ceil(args.min_frac * n)))
    cand = max(2, int(np.ceil(args.cand_frac * n)))
    ys, xs = np.nonzero(count >= min(need, cand))
    elev = np.zeros(len(ys), np.uint16)
    for fr in frames:
        elev += elevation(fr.max(axis=2), ys, xs, 3)
    keep = (count[ys, xs] >= need) | (elev >= args.persist * n)
    # A hot pixel can only be told apart from scenery if the camera moved during
    # the clip: then anything that stays fixed on screen is a sensor defect.
    # In a still shot a lamp, highlight or edge also stays put (and people moving
    # in front of it don't change that), so a still clip cannot confirm its own
    # hot pixels; use a saved map for those (build-map on several clips or a
    # lens-cap clip at the same video size).
    if len(ys) and _camera_shift(frames) < args.video_motion:
        keep[:] = False
    m = np.zeros(count.shape, bool)
    m[ys[keep], xs[keep]] = True
    return m


def _ffmpeg():
    """ffmpeg: the path Unveil's Settings tab passes in UNVEIL_FFMPEG, or the one on PATH."""
    p = os.environ.get("UNVEIL_FFMPEG")
    if p and os.path.isfile(p):
        return p
    return shutil.which("ffmpeg")


_H264 = {}


def _h264_args(ff, w, h, fps, crf):
    """Best available H.264 (or fallback) encoder in this ffmpeg build.
    Fedora's own ffmpeg ("ffmpeg-free") has no libx264, but it has OpenH264;
    RPM Fusion's full ffmpeg and the Windows builds have libx264."""
    if ff not in _H264:
        try:
            out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True,
                                 timeout=20, **_no_window()).stdout
        except Exception:
            out = ""
        names = {line.split()[1] for line in out.splitlines() if len(line.split()) > 1 and line.startswith(" V")}
        _H264[ff] = next((e for e in ("libx264", "libopenh264") if e in names), "mpeg4")
    enc = _H264[ff]
    if enc == "libx264":
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]
    # no constant-quality mode: pick a generous bit rate (~0.3 bits per pixel)
    rate = max(2_000_000, int(w * h * max(fps, 1) * 0.3))
    if enc == "libopenh264":
        return ["-c:v", "libopenh264", "-b:v", str(rate), "-maxrate", str(int(rate * 1.5)),
                "-allow_skip_frames", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p"]


def fix_video(f, maps, args, out_dir):
    label = display_name(f, args)
    n, fps, w, h = video_info(f)
    print(f"  {label}: {w}x{h}, {n} frames @ {fps:.2f} fps - learning hot pixels...")
    samples = [fr for _, fr in sample_video_frames(f, args.video_samples)]
    if not samples:
        print(f"  {label}: skipped (no readable frames)")
        return None
    core = learn_video_map(samples, args) if len(samples) >= 3 else np.zeros((h, w), bool)
    if len(samples) >= 3 and _camera_shift(samples) < args.video_motion:
        print(f"  {label}: camera barely moves - relying on the saved map for this video size")
    stored = maps.get(f"rgb_{w}x{h}")              # e.g. from lens-cap videos via build-map
    if stored is not None and stored.shape == core.shape:
        core |= stored
    n_defects = cv2.connectedComponents(core.astype(np.uint8))[0] - 1
    if getattr(args, "diagnostics", False):
        try:
            shift = _camera_shift(samples) if len(samples) >= 3 else 0.0
            nl, lab, st, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
            mid = samples[len(samples) // 2][..., ::-1]           # BGR -> RGB
            _diag_set({"kind": "video", "size": [w, h], "frames": n, "fps": round(fps, 3),
                       "samples": len(samples), "camera_shift_px": round(shift, 1),
                       "confirmed_by_motion": bool(shift >= args.video_motion),
                       "used_saved_map": stored is not None,
                       "hot_spots": _blob_stats(mid, lab, nl, st) if nl > 1 else []})
        except Exception as e:
            _diag_set({"kind": "video", "diag_error": str(e)})
    dst = out_dir / expected_output(f, args, out_dir).name
    part = _partial(dst)
    if n_defects == 0:                              # nothing to fix: keep the original, untouched
        shutil.copy2(f, part)
        _finish(part, dst)
        print(f"  {label}: no hot pixels found - copied unchanged -> {dst.name}")
        return dst
    # Hot pixels don't move, so the repair region (defect + colour fringe) is
    # worked out once from the sample frames and reused for every frame.
    region = np.zeros(core.shape, bool)
    for fr in samples[:: max(1, len(samples) // 8)]:
        region |= halo(fr, core, args.reach)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.grow + 1,) * 2)
    mask = cv2.dilate(region.astype(np.uint8), k) * 255
    if args.debug:
        cv2.imwrite(str(out_dir / f"{f.stem}_mask.png"), mask)
    print(f"  {label}: {n_defects} hot pixels found - cleaning {n} frames...")

    ff = _ffmpeg()
    import tempfile
    tmp_dir = Path(tempfile.mkdtemp(prefix="hotpixel_"))   # scratch space, not the output folder
    tmp = tmp_dir / f"video{f.suffix.lower() if f.suffix.lower() in ('.avi', '.mkv') else '.mp4'}"
    if ff:
        if tmp.suffix.lower() == ".avi":
            vcodec = ["-c:v", "mjpeg", "-q:v", str(args.video_q), "-pix_fmt", "yuvj420p"]
        else:
            vcodec = _h264_args(ff, w, h, fps, args.video_crf)
        proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                 "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-", *vcodec, str(tmp)],
                                stdin=subprocess.PIPE, **_no_window())
        write = proc.stdin.write
    else:
        fourcc = cv2.VideoWriter_fourcc(*("MJPG" if f.suffix.lower() == ".avi" else "mp4v"))
        vw = cv2.VideoWriter(str(part), fourcc, fps, (w, h))
        write = lambda b: vw.write(np.frombuffer(b, np.uint8).reshape(h, w, 3))

    windows = _mask_windows(mask > 0, args.radius + 4)     # same windows for every frame
    cap = cv2.VideoCapture(str(f))
    done, step = 0, max(1, n // 10)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[:2] != (h, w):
            fr = cv2.resize(fr, (w, h))
        if windows:
            fr = inpaint_windows(fr, mask, args.radius, windows)
        write(np.ascontiguousarray(fr).tobytes())
        done += 1
        if done % step == 0:
            print(f"    {done}/{n} frames", end="\r", flush=True)
    cap.release()
    print(" " * 40, end="\r")

    if ff:
        proc.stdin.close()
        proc.wait()
        if proc.returncode != 0 or not tmp.exists():
            print(f"  {label}: ffmpeg failed to encode")
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return None
        # copy the original audio across (re-encode only if the container needs it)
        mux = [ff, "-y", "-loglevel", "error", "-i", str(tmp), "-i", str(f),
               "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy"]
        r = subprocess.run(mux + ["-c:a", "copy", str(part)], **_no_window())
        if r.returncode != 0:
            r = subprocess.run(mux + ["-c:a", "aac", "-b:a", "192k", str(part)], **_no_window())
        if r.returncode != 0:
            shutil.copyfile(str(tmp), str(part))
            print(f"  {label}: could not copy audio - saved video without sound")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _finish(part, dst)
        note = ""
    else:
        vw.release()
        _finish(part, dst)
        note = " (no audio - install ffmpeg to keep sound)"
    print(f"  {label}: repaired {n_defects} hot pixels in {done} frames -> {dst.name}{note}")
    return dst


# ================================================================ map building
def open_frame(path):
    """Return ('raw', RawFrame) for Bayer RAW files, otherwise ('rgb', (array, info, rawframe|None))."""
    if is_raw(path):
        fr = RawFrame(path)
        if fr.bayer:
            return "raw", fr
        return "rgb", (fr.render(8, ARGS), {}, fr)     # non-Bayer RAW: render then RGB mode
    rgb, info = load_rgb(path)
    return "rgb", (rgb, info, None)


def elevation(img, ys, xs, step):
    """For each (y, x): is it clearly brighter than the ring of neighbours `step`
    pixels away? (step=2 -> same-colour photosites in a Bayer mosaic)."""
    h, w = img.shape
    nb = np.stack([img[_mirror(ys + dy, h), _mirror(xs + dx, w)]
                   for dy in (-step, 0, step) for dx in (-step, 0, step) if dy or dx]).astype(np.float32)
    med = np.median(nb, 0)
    spread = 1.48 * np.median(np.abs(nb - med), 0) + 2.0
    return (img[ys, xs].astype(np.float32) - med) > 2.0 * spread


def build_map(files, args):
    """Pass 1: detect candidates per frame and count them.
    Pass 2: re-check every candidate seen in >= cand_frac of frames in *all*
    frames; keep it if it is brighter than its surroundings in >= persist of
    them. Real defects stay elevated even where too faint to be flagged;
    noise and scene detail do not."""
    groups, meta = {}, {}
    for f in files:
        if is_video(f):                             # e.g. a lens-cap video: every sampled frame counts
            try:
                frames = list(sample_video_frames(f, args.video_samples))
            except Exception as e:
                print(f"  {f.name}: skipped ({e})")
                continue
            for idx, fr in frames:
                m = detect_rgb(fr, args.sigma, args.min_abs, args.max_blob)
                key = f"rgb_{fr.shape[1]}x{fr.shape[0]}"
                g = groups.setdefault(key, {"count": np.zeros(m.shape, np.uint16), "n": 0, "files": []})
                g["count"] += m
                g["n"] += 1
                g["files"].append((f, ("frame", idx)))
            print(f"  {f.name}: {len(frames)} frames sampled  [rgb_{frames[0][1].shape[1]}x{frames[0][1].shape[0]}]"
                  if frames else f"  {f.name}: no readable frames")
            continue
        try:
            kind, obj = open_frame(f)
        except Exception as e:                      # unreadable / unsupported file
            print(f"  {f.name}: skipped ({e})")
            continue
        rot = 0
        if kind == "raw":
            m, key = detect_raw(obj, args.sigma, args.raw_min_abs, args.raw_max_blob), obj.key
            meta[key] = {"note": "full-sensor coordinates"}
            obj.close()
        else:
            rgb, _, fr = obj
            if fr:
                fr.close()
            if rgb.shape[0] > rgb.shape[1]:
                rot = -1
            rgb = to_landscape(rgb)
            m = detect_rgb(rgb, args.sigma, args.min_abs, args.max_blob)
            key = f"rgb_{rgb.shape[1]}x{rgb.shape[0]}"
        g = groups.setdefault(key, {"count": np.zeros(m.shape, np.uint16), "n": 0, "files": []})
        if rot and g["n"]:                          # portrait could be cw or ccw: match running map
            alt = np.rot90(m, 2)
            if (alt & (g["count"] > 0)).sum() > (m & (g["count"] > 0)).sum():
                m, rot = alt, 1
        g["count"] += m
        g["n"] += 1
        g["files"].append((f, rot))
        print(f"  {f.name}: {int(m.sum())} candidates  [{key}]")

    if not groups:
        sys.exit("No usable images.")
    maps = {}
    for key, g in groups.items():
        n = g["n"]
        need = min(n, max(args.min_count, int(np.ceil(args.min_frac * n))))
        cand_need = min(need, max(2, int(np.ceil(args.cand_frac * n))))
        ys, xs = np.nonzero(g["count"] >= cand_need)
        elev = np.zeros(len(ys), np.uint16)
        if len(ys) and n >= 3:
            print(f"{key}: re-checking {len(ys)} candidates across {n} frames...")
            for f, rot in g["files"]:
                if isinstance(rot, tuple):          # a video frame
                    cap = cv2.VideoCapture(str(f))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, rot[1])
                    ok, fr = cap.read()
                    cap.release()
                    if ok:
                        elev += elevation(fr.max(axis=2), ys, xs, 3)
                    continue
                kind, obj = open_frame(f)
                if kind == "raw":
                    img, step = obj.mosaic, 2
                    elev += elevation(img, ys, xs, step)
                    obj.close()
                else:
                    rgb, _, fr = obj
                    if fr:
                        fr.close()
                    rgb = to_landscape(rgb)
                    if rot == 1:
                        rgb = np.rot90(rgb, 2)
                    elev += elevation(rgb.max(axis=2), ys, xs, 3)
        keep = (g["count"][ys, xs] >= need) | (elev >= args.persist * n)
        maps[key] = np.zeros(g["count"].shape, bool)
        maps[key][ys[keep], xs[keep]] = True
        blobs = "" if key.startswith("raw_") else \
            f" = {cv2.connectedComponents(maps[key].astype(np.uint8))[0] - 1} separate defects"
        print(f"{key}: {n} images -> {int(keep.sum())} hot pixels{blobs} "
              f"({int((g['count'][ys, xs] >= need).sum())} flagged in >= {need} frames, "
              f"{int((keep & (g['count'][ys, xs] < need)).sum())} more confirmed by re-check)")
        if n < 3:
            print(f"  note: only {n} image(s) of this size - map may include real detail; "
                  "add more frames or dark frames for a reliable map")
    return maps, meta


def save_map(path, maps, meta):
    path = Path(path)
    np.savez_compressed(path, __meta__=np.array(json.dumps(meta)), **maps)
    stem = str(path.with_suffix(""))
    for key, m in maps.items():
        vis = cv2.dilate(m.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        cv2.imwrite(f"{stem}_{key}.png", vis)              # viewable overview
        if key.startswith("raw_") and not key.endswith(INTERMITTENT):   # dcraw/LibRaw bad-pixel list
            ys, xs = np.nonzero(m)                          # (full-sensor col row time)
            with open(f"{stem}_{key}_badpixels.txt", "w") as fh:
                for y, x in zip(ys, xs):
                    fh.write(f"{x} {y} 0\n")


def load_map(path):
    d = np.load(path)
    meta = json.loads(str(d["__meta__"])) if "__meta__" in d.files else {}
    return {k: d[k] for k in d.files if k != "__meta__"}, meta


# ======================================================================= fix
LAYOUTS = ("folders", "prefix", "flat")


def source_folder(f, args):
    """The folder a photo came from, as it should appear in the output:
    its path below the input folder, or the input folder's own name for files
    directly in it (e.g. 122NCD90). Empty for a drive root."""
    parent = Path(os.path.abspath(f)).parent
    root = Path(os.path.abspath(getattr(args, "folder", parent) or parent))
    try:
        rel = parent.relative_to(root)
    except ValueError:                              # not under the input folder
        return Path(parent.name)
    if str(rel) in ("", "."):
        return Path(root.name) if root.name else Path()
    return rel


def output_dir_for(f, args, out_dir, create=True):
    """Where the cleaned copy of `f` goes. The camera reuses file names in every
    folder (122NCD90\\DSC_0001.NEF, 123NCD90\\DSC_0001.NEF ...), so by default
    each source folder gets a matching folder in the output (--layout folders).
    --layout prefix keeps one folder and puts the folder name in the file name
    instead; --layout flat is the old behaviour (sub-folders kept only with
    --recursive)."""
    out_dir = Path(out_dir)
    layout = getattr(args, "layout", "folders")
    if layout == "folders":
        out_dir = out_dir / source_folder(f, args)
    elif layout == "flat" and getattr(args, "recursive", False):
        try:
            rel = Path(os.path.abspath(f)).parent.relative_to(os.path.abspath(args.folder))
            out_dir = out_dir / rel
        except ValueError:
            pass                                    # not under the input folder: keep flat
    if create:
        out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def output_stem(f, args):
    """File name (without extension) of the cleaned copy."""
    stem = f"{Path(f).stem}{args.suffix}"
    if getattr(args, "layout", "folders") == "prefix":
        name = Path(os.path.abspath(f)).parent.name
        if name:
            stem = f"{name}_{stem}"
    return stem


RAW_FORMAT_CHOICES = ("tif", "dng", "png", "jpg")


def raw_formats(args):
    """Formats wanted for raw files, e.g. "tif+dng" -> ["dng", "tif"] (DNG first:
    it is written from the repaired raw data before anything else touches it)."""
    want = []
    for part in str(getattr(args, "raw_output", "tif") or "tif").replace(",", "+").split("+"):
        p = part.strip().lower().replace("jpeg", "jpg").replace("tiff", "tif")
        if p and p not in want:
            want.append(p)
    want = want or ["tif"]
    return sorted(want, key=lambda x: x != "dng")


def _raw_format_arg(value):
    """argparse type for --raw-output: tif, dng, png, jpg or a combination like tif+dng."""
    import argparse
    parts = [p.strip().lower().replace("jpeg", "jpg").replace("tiff", "tif")
             for p in value.replace(",", "+").split("+") if p.strip()]
    bad = [p for p in parts if p not in RAW_FORMAT_CHOICES]
    if not parts or bad:
        raise argparse.ArgumentTypeError(f"use tif, dng, png, jpg or a combination such as tif+dng (got {value!r})")
    return "+".join(dict.fromkeys(parts))


def expected_outputs(f, args, out_dir):
    """Full paths of every cleaned copy of `f` (single source of truth for
    output names: used both to save and to skip files already cleaned).
    Raw files get one per chosen format; everything else keeps its format."""
    f = Path(f)
    folder = output_dir_for(f, args, out_dir, create=False)
    exts = [f".{x}" for x in raw_formats(args)] if is_raw(f) else [f.suffix]
    return [folder / f"{output_stem(f, args)}{e}" for e in exts]


def expected_output(f, args, out_dir):
    return expected_outputs(f, args, out_dir)[0]


def missing_outputs(f, args, out_dir, history):
    """The outputs of `f` that do not exist yet (per format: having the TIFF
    does not mean the DNG exists). Outputs found where this run would write
    them but missing from the history are added to it."""
    missing = []
    if history.is_rejected(f):                     # rejected in the Review tab: skip it
        return missing
    for exp in expected_outputs(f, args, out_dir):
        if history.is_done(f, exp.suffix):
            continue
        if exp.is_file() and not history.owned_by_other(f, exp):
            history.record(f, exp)                  # cleaned before the history existed
            continue
        missing.append(exp)
    return missing


HISTORY_NAME = "_cleaned_history.jsonl"


def fingerprint(f, head=65536):
    """Identity of an original file based on its *content*, not its name or
    folder: file size + a hash of the first 64 KB (which holds the camera's
    capture data). The same photo on the SD card and on the PC gets the same
    fingerprint, so it is recognised wherever it is imported from."""
    import hashlib
    f = Path(f)
    size = f.stat().st_size
    with open(f, "rb") as fh:
        digest = hashlib.sha1(fh.read(head)).hexdigest()[:24]
    return f"{size}-{digest}"


class History:
    """Record of every file cleaned into an output folder, kept in that folder
    as _cleaned_history.jsonl (one line per file). Lets "skip files already
    cleaned" work even after the originals were deleted or moved, or when
    importing the same photos from another place (e.g. the camera's SD card)."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.path = self.out_dir / HISTORY_NAME
        self.entries = {}
        self.owner = {}                                 # output file -> photo that wrote it last
        self.fps = {}                                   # source path -> fingerprint (this run)
        self.rejected = {}                              # fingerprint -> True/False (Review tab)
        try:
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                        if "rejected" in e:                     # a keep/reject decision, not an output
                            self.rejected[e["fp"]] = bool(e["rejected"])
                            continue
                        self.entries[(e["fp"], Path(e["output"]).suffix.lower())] = e
                        self.owner[e["output"]] = e["fp"]       # last photo written to that name
                    except Exception:
                        continue
        except OSError:
            pass

    def fp(self, f):
        key = str(f)
        if key not in self.fps:
            try:
                self.fps[key] = fingerprint(f)
            except OSError:
                self.fps[key] = None
        return self.fps[key]

    def is_done(self, f, suffix):
        """Cleaned before into this format (e.g. ".dng"), and that cleaned copy
        is still in the output folder. A different format counts as new work."""
        fp = self.fp(f)
        e = self.entries.get((fp, suffix.lower()))
        # a same-named photo from another camera folder may have overwritten it since
        return bool(e) and self.owner.get(e["output"]) == fp and (self.out_dir / e["output"]).is_file()

    def is_rejected(self, f):
        """Rejected in the Review tab (e.g. blurry): never cleaned into this folder again."""
        return self.rejected.get(self.fp(f), False)

    def set_rejected(self, f, rejected=True, reason=""):
        fp = self.fp(f)
        if not fp:
            return
        import datetime
        self.rejected[fp] = bool(rejected)
        e = {"fp": fp, "source": Path(f).name, "rejected": bool(rejected), "reason": reason,
             "when": datetime.datetime.now().isoformat(timespec="seconds")}
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(e) + "\n")
        except OSError:
            pass

    def outputs_of(self, f):
        """The cleaned copies of this photo that are still in the output folder
        (only files this photo wrote - never a same-named photo's copy)."""
        fp = self.fp(f)
        out = []
        for (efp, _), e in self.entries.items():
            if efp == fp and self.owner.get(e["output"]) == fp:
                p = self.out_dir / e["output"]
                if p.is_file():
                    out.append(p)
        return sorted(out)

    def owned_by_other(self, f, dst):
        """Is this output file the cleaned copy of a *different* photo (same name,
        other camera folder)?"""
        try:
            rel = Path(os.path.abspath(dst)).relative_to(os.path.abspath(self.out_dir)).as_posix()
        except ValueError:
            return False
        owner = self.owner.get(rel)
        return owner is not None and owner != self.fp(f)

    def record(self, f, dst):
        if isinstance(dst, (list, tuple)):          # a raw file can have several outputs
            for d in dst:
                self.record(f, d)
            return
        fp = self.fp(f)
        if not fp or not dst:
            return
        try:
            rel = Path(os.path.abspath(dst)).relative_to(os.path.abspath(self.out_dir)).as_posix()
        except ValueError:
            return
        import datetime
        e = {"fp": fp, "source": Path(f).name, "output": rel,
             "cleaned": datetime.datetime.now().isoformat(timespec="seconds")}
        self.entries[(fp, Path(rel).suffix.lower())] = e
        self.owner[rel] = fp
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(e) + "\n")
        except OSError:
            pass


def split_done(files, args, out_dir, history=None):
    """(to_do, already_done). A file counts as already cleaned when the history
    knows its content and that cleaned copy still exists, or when a cleaned
    copy sits exactly where this run would write it (older runs without a
    history are recognised that way and added to the history)."""
    history = history or History(out_dir)
    todo, done = [], []
    only = {}
    for f in files:
        missing = missing_outputs(f, args, out_dir, history)
        if not missing:
            done.append(f)
            continue
        todo.append(f)
        if is_raw(f) and len(missing) < len(raw_formats(args)):
            only[str(f)] = [p.suffix.lstrip(".") for p in missing]   # e.g. TIFF exists: make just the DNG
    args.only_formats = only
    return todo, done


def display_name(f, args):
    """File name for messages; includes the sub-folder when sub-folders are processed."""
    if getattr(args, "recursive", False):
        try:
            return str(Path(os.path.abspath(f)).relative_to(os.path.abspath(args.folder)))
        except ValueError:
            pass
    return Path(f).name


def is_inside(path, folder):
    """True if `path` is `folder` or somewhere below it (no symlink resolution)."""
    p, d = os.path.abspath(path), os.path.abspath(folder)
    return p == d or p.startswith(d.rstrip(os.sep) + os.sep)


def fix_one(f, maps, args, out_dir):
    """Clean one file; returns the output path (or None if skipped)."""
    label = display_name(f, args)
    out_dir = output_dir_for(f, args, out_dir)
    if is_video(f):
        try:
            return fix_video(f, maps, args, out_dir)
        except Exception as e:
            print(f"  {label}: skipped ({e})")
            return None
    try:
        kind, obj = open_frame(f)
    except Exception as e:
        print(f"  {label}: skipped ({e})")
        return None

    if kind == "raw":
        fr = obj
        m = maps.get(fr.key)
        if m is not None and m.shape != fr.mosaic.shape:
            m = None
        mask = m.copy() if m is not None else np.zeros(fr.mosaic.shape, bool)
        im = maps.get(fr.key + INTERMITTENT)
        n_int = 0
        if im is not None and im.shape == fr.mosaic.shape:
            hot_now = intermittent_raw(fr, im & ~mask)
            n_int = int(hot_now.sum())
            mask |= hot_now
        if args.detect_each or m is None or _each_by_iso(args, f):
            if m is None:
                print(f"  {label}: no map for {fr.key}, using per-image detection")
            mask |= detect_raw(fr, args.sigma, args.each_min_abs, args.raw_max_blob)
        dg = None
        if getattr(args, "diagnostics", False):
            try:
                dg = diag_raw(fr, m, args, f)
            except Exception as e:
                dg = {"kind": "raw", "diag_error": str(e)}
        repair_raw(fr, mask)
        if dg is not None:
            diag_raw_after(dg, fr)
            dg["repaired_pixels"] = int(mask.sum())
            dg["intermittent_repaired"] = n_int
            _diag_set(dg)
        fmts = getattr(args, "only_formats", {}).get(str(f)) or raw_formats(args)
        names = {p.suffix.lstrip("."): p.name for p in expected_outputs(f, args, out_dir)}
        outputs, notes = [], []
        if "dng" in fmts:                           # stays raw: only the hot pixels are changed
            dst = out_dir / names["dng"]
            write_dng(dst, fr, f, resolve_wb(fr.raw, parse_raw_wb(getattr(args, "raw_wb", "as-shot"))))
            if copy_metadata(f, dst, keep_orientation=True):
                notes.append("metadata")
            outputs.append(dst)
        rendered = [x for x in fmts if x != "dng"]
        if rendered:
            if args.nr > 0:
                clamp_impulses(fr.mosaic)              # kill single-photosite noise spikes
            bps = 16 if any(x in ("tif", "png") for x in rendered) else 8
            out = fr.render(bps, args)
            b = args.raw_border                     # sensor edge rows/cols are much noisier;
            if b > 0 and min(out.shape[:2]) > 4 * b:    # the camera crops them from its JPEGs too
                out = np.ascontiguousarray(out[b:-b, b:-b])
            if args.nr > 0 or args.nr_chroma > 0:
                if getattr(args, "nr_method", "pyramid") == "nlm":
                    out = denoise_hq(out, args.nr, args.nr_chroma)
                else:
                    out = denoise(out, args.nr, args.nr_chroma)
            for x in rendered:
                dst = out_dir / names[x]
                save_rgb(dst, out, None, args.quality)
                if copy_metadata(f, dst):
                    notes.append("metadata")
                outputs.append(dst)
        fr.close()
        n = int(mask.sum())
        dst = outputs
        meta_note = " (+metadata)" if notes else ""
    else:
        rgb, info, fr = obj
        if fr:
            fr.close()
        m = rgb_map_for(rgb, maps)
        core = m.copy() if m is not None else np.zeros(rgb.shape[:2], bool)
        im = rgb_map_for(rgb, maps, INTERMITTENT, like=m)
        n_int = 0
        if im is not None:
            hot_now = intermittent_rgb(rgb, im) & ~core
            n_int = int(cv2.connectedComponents(hot_now.astype(np.uint8))[0] - 1)
            core |= hot_now
        if args.detect_each or m is None or _each_by_iso(args, f):
            if m is None:
                print(f"  {label}: no map for this image size, using per-image detection")
            core |= detect_rgb(rgb, args.sigma, args.min_abs, args.max_blob)
        dg = None
        if getattr(args, "diagnostics", False):
            try:
                dg = diag_rgb(rgb, m, args, f)
            except Exception as e:
                dg = {"kind": "image", "diag_error": str(e)}
        out, mask = repair_rgb(rgb, core, args.grow, args.radius, args.reach)
        if dg is not None:
            diag_rgb_after(dg, out)
            dg["repaired_pixels"] = int(mask.sum())
            dg["intermittent_repaired"] = n_int
            _diag_set(dg)
        dst = out_dir / expected_output(f, args, out_dir).name
        if is_raw(f):                               # non-Bayer raw (e.g. X-Trans): no DNG, one image
            img_fmts = [x for x in raw_formats(args) if x != "dng"] or ["tif"]
            dst = dst.with_suffix(f".{img_fmts[0]}")
        save_rgb(dst, out, info, args.quality)
        meta_note = " (+metadata)" if is_raw(f) and copy_metadata(f, dst) else ""
        n = int(core.sum())

    if args.debug:
        cv2.imwrite(str(out_dir / f"{f.stem}_mask.png"),
                    cv2.dilate(mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)))
    shown = " + ".join(p.name for p in dst) if isinstance(dst, list) else dst.name
    print(f"  {label}: repaired {n} pixels -> {shown}{meta_note}")
    return dst


def available_memory_gb():
    """Free physical memory in GB (Windows, macOS/Linux), or None if unknown."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 1e9
        import os
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except Exception:
        return None


def core_budget(cpu_cores=0):
    """CPU cores cleaning may use: the user's choice, or every core but one
    (left for the window and everything else on the computer)."""
    cpus = os.cpu_count() or 2
    if cpu_cores and int(cpu_cores) > 0:
        return max(1, min(int(cpu_cores), cpus))
    return max(1, cpus - 1)


def plan_cores(files, workers=0, cpu_cores=0):
    """How to spend the cores: (files at once, threads per file). Several files at
    once is the quickest way through a batch, but each needs ~1.4 GB of memory, so
    when memory (or a short list) limits that, each file gets more threads instead
    - noise reduction, the impulse clamp, rendering and TIFF writing all use them."""
    budget = core_budget(cpu_cores)
    n = min(int(workers), budget) if workers else auto_workers(files, budget)
    n = max(1, min(n, len(files) or 1))
    return n, max(1, budget // n)


def auto_workers(files, cores=None):
    """Parallel jobs: one per spare CPU core (or per core of `cores`), limited by
    free memory (a 12 MP raw file needs ~1.3 GB while it is being processed)."""
    n = cores or core_budget()
    per_job = 1.4 if any(is_raw(f) for f in files) else 0.6
    mem = available_memory_gb()
    if mem:
        n = min(n, max(1, int((mem - 1.0) / per_job)))
    return max(1, min(n, len(files)))


_W = {}


def _worker_init(maps, args, out_dir, threads=1):
    _W.update(maps=maps, args=args, out_dir=out_dir)
    global ARGS
    ARGS = args
    THREADS[0] = threads                            # this file's share of the cores
    cv2.setNumThreads(threads)


def _worker_run(f):
    """Process one file in a worker; returns (path, ok, captured log text)."""
    import io
    import contextlib
    import time as _t
    t0 = _t.time()
    buf = io.StringIO()
    ok, dst = True, None
    _diag_take()
    try:
        with contextlib.redirect_stdout(buf):
            dst = fix_one(f, _W["maps"], _W["args"], _W["out_dir"])
            ok = bool(dst)
    except Exception as e:
        buf.write(f"  {f.name}: failed ({e})\n")
        ok = False
    dsts = [str(p) for p in (dst if isinstance(dst, list) else [dst] if dst else [])]
    return f, ok, buf.getvalue(), _t.time() - t0, dsts, _diag_take()


def process_files(files, maps, args, out_dir, workers=None, on_event=None, cancel=None):
    """Clean a list of files, in parallel when worthwhile.
    on_event(kind, payload) receives ("start", total), ("file", (done, total, path, ok, text))
    and ("end", (done, total, cancelled)). cancel: a threading.Event-like object."""
    import concurrent.futures as cf
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = list(files)
    total = len(files)
    emit = on_event or (lambda kind, p: print(p[4], end="") if kind == "file" else None)
    emit("start", total)
    n, threads = plan_cores(files, workers or getattr(args, "workers", 0), getattr(args, "cpu_cores", 0))
    done = 0
    if n <= 1:
        keep = THREADS[0], cv2.getNumThreads()
        _worker_init(maps, args, out_dir, threads)
        for f in files:
            if cancel is not None and cancel.is_set():
                break
            f, ok, text, secs, dst, dg = _worker_run(f)
            done += 1
            emit("file", (done, total, f, ok, text, secs, dst, dg))
        THREADS[0] = keep[0]
        cv2.setNumThreads(keep[1])
    else:
        import multiprocessing as mp
        # "spawn" starts each worker fresh (Windows always does this). Forking a
        # process whose OpenCV thread pool is already running can deadlock.
        with cf.ProcessPoolExecutor(max_workers=n, initializer=_worker_init, initargs=(maps, args, out_dir, threads),
                                    mp_context=mp.get_context("spawn")) as ex:
            pending = {ex.submit(_worker_run, f) for f in files}
            try:
                while pending:
                    finished, pending = cf.wait(pending, timeout=0.5, return_when=cf.FIRST_COMPLETED)
                    for fut in finished:
                        f, ok, text, secs, dst, dg = fut.result()
                        done += 1
                        emit("file", (done, total, f, ok, text, secs, dst, dg))
                    if cancel is not None and cancel.is_set():
                        for p in pending:
                            p.cancel()
                        break
            finally:
                ex.shutdown(wait=True, cancel_futures=True)
    cancelled = cancel is not None and cancel.is_set()
    emit("end", (done, total, cancelled))
    return done


def do_fix(files, maps, args):
    files = [f for f in files if not is_inside(f, args.out)]   # output inside input folder
    history = History(args.out)
    if args.skip_existing:
        files, done = split_done(files, args, args.out, history)
        if done:
            print(f"Skipping {len(done)} file{'s' if len(done) != 1 else ''} already cleaned.")
    if not files:
        print("Nothing to clean - every file already has a cleaned copy." if args.skip_existing
              else "Nothing to clean (only files in the output folder were found).")
        return
    n = plan_cores(files, args.workers, getattr(args, "cpu_cores", 0))[0]
    model = SpeedModel()
    items = plan_order(scan_files(files, args), model)
    sizes = SizeModel()
    print(f"Cleaning {len(items)} file{'s' if len(items) != 1 else ''}:")
    for line in summary_lines(items, model, n, sizes, args.out):
        print(line)
    clock = ProgressClock(items, model, n, sizes)

    def on_event(kind, p):
        if kind == "file":
            done, total, f, ok, text, secs, dst, dg = p
            clock.finished(f, secs, text, dst if ok else None)
            if ok:
                history.record(f, dst)
            if dlog:
                dlog.file(f, args, ok, secs, dst, dg, history.fp(f))
            print(text, end="")
            if done < total:
                print(f"    [{done}/{total}] about {human_time(clock.remaining())} left")
        elif kind == "end":
            print(f"Done: {p[0]} of {p[1]} files.")

    dlog = DiagLog(args.out, args, maps, args.diag_note) if args.diagnostics else None
    try:
        process_files([it["path"] for it in items], maps, args, Path(args.out), workers=n, on_event=on_event)
    finally:
        if dlog:
            dlog.close()
            print(f"Diagnostics written to {dlog.path}")
    model.save()
    sizes.save()


def watch(args, maps, stop=None):
    """Poll a folder and clean each new image as soon as it has finished
    arriving (size unchanged between two polls). Runs until Ctrl+C, or until
    `stop` (a threading.Event) is set."""
    import time
    folder, out_dir = Path(args.folder), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    exts = RGB_EXTS | RAW_EXTS | VIDEO_EXTS

    def scan():
        it = folder.rglob("*") if args.recursive else folder.iterdir()
        res = {}
        for p in it:
            try:
                if p.is_file() and p.suffix.lower() in exts and not is_inside(p, out_dir):
                    st = p.stat()
                    res[p] = (st.st_size, st.st_mtime)
            except OSError:
                pass                                # file vanished / locked mid-scan
        return res

    history = History(out_dir)
    dlog = DiagLog(out_dir, args, maps, getattr(args, "diag_note", "")) if getattr(args, "diagnostics", False) else None

    def done_already(p):
        missing = missing_outputs(p, args, out_dir, history)
        if missing and is_raw(p) and len(missing) < len(raw_formats(args)):
            args.only_formats = {**getattr(args, "only_formats", {}), str(p): [m.suffix.lstrip(".") for m in missing]}
        return not missing

    handled = {}                                    # path -> (size, mtime) when last processed/failed
    if args.new_only:                               # ignore what is already there
        handled = dict(scan())
    pending = {}
    print(f"Watching {folder} -> {out_dir}  (checking every {args.interval:g}s"
          + (", Ctrl+C to stop)" if stop is None else ")"))
    try:
        while stop is None or not stop.is_set():
            for p, sig in scan().items():
                if stop is not None and stop.is_set():
                    break
                if handled.get(p) == sig:
                    continue                        # nothing new since last time
                if p not in handled and done_already(p):
                    handled[p] = sig
                    continue
                settled = pending.get(p) == sig and time.time() - sig[1] > args.settle
                if not settled:
                    pending[p] = sig                # new or still being written
                    continue
                pending.pop(p, None)
                handled[p] = sig
                try:
                    _diag_take()
                    t_file = time.time()
                    dst = fix_one(p, maps, args, out_dir)
                    if dlog:
                        dlog.file(p, args, bool(dst), time.time() - t_file, dst, _diag_take())
                    if not dst:
                        print(f"  {p.name}: will retry if the file changes (incomplete copy?)")
                    else:
                        history.fps.pop(str(p), None)          # fingerprint the finished file
                        history.record(p, dst)
                except Exception as e:          # keep watching whatever happens
                    print(f"  {p.name}: failed ({e}); will retry if the file changes")
            t_end = time.time() + args.interval
            while time.time() < t_end and not (stop is not None and stop.is_set()):
                time.sleep(0.1)
        print("Stopped watching.")
    except KeyboardInterrupt:
        print("Stopped watching.")
    finally:
        if dlog:
            dlog.close()
            print(f"Diagnostics written to {dlog.path}")


# ====================================================================== main
ARGS = None


def build_parser():
    """Command-line options (also used by the GUI, so both share the same defaults)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("folder")
        sp.add_argument("--map", default="hotpixels.npz", help="hot-pixel map file")
        sp.add_argument("--recursive", action="store_true", help="include sub-folders")
        sp.add_argument("--sigma", type=float, default=8.0, help="outlier strength vs local noise (higher = stricter)")
        sp.add_argument("--min-abs", type=int, default=20, help="[JPEG/TIFF] minimum brightness excess, 0-255")
        sp.add_argument("--max-blob", type=int, default=49, help="[JPEG/TIFF] largest blob (px) treated as a defect")
        sp.add_argument("--raw-min-abs", type=float, default=0.01,
                        help="[RAW] minimum excess as a fraction of the sensor range (0.01 = 1%%)")
        sp.add_argument("--raw-max-blob", type=int, default=2, help="[RAW] largest cluster of same-colour photosites")
        sp.add_argument("--video-samples", type=int, default=40,
                        help="[VIDEO] frames sampled per video to learn its hot pixels")
        sp.add_argument("--video-motion", type=float, default=8.0,
                        help="[VIDEO] camera movement (pixels) a clip needs before it can confirm its own "
                             "hot pixels; still clips use the saved map only")
        sp.add_argument("--auto-bright", action="store_true",
                        help="[RAW] let LibRaw brighten dark images (amplifies noise; off by default)")
        sp.add_argument("--no-auto-bright", action="store_true", help=argparse.SUPPRESS)  # old flag, now default
        sp.add_argument("--bright", type=float, default=1.0, help="[RAW] brightness multiplier (e.g. 2 = one stop)")
        sp.add_argument("--raw-wb", default="as-shot",
                        help="[RAW] white balance: as-shot (camera), auto (grey world per photo), "
                             "590 (LifePixel Super Color), r72 (Hoya R72) or R,G,B multipliers. "
                             "Also sets the DNG's as-shot white balance.")
        sp.add_argument("--raw-border", type=int, default=10,
                        help="[RAW] pixels trimmed from each edge (noisy sensor edge, as the camera does; 0 = keep)")
        sp.add_argument("--libraw-render", action="store_true",
                        help="[RAW] convert with LibRaw's own pipeline instead of the built-in one")

    def map_opts(sp):
        sp.add_argument("--min-frac", type=float, default=0.5, help="fraction of frames a pixel must be hot in")
        sp.add_argument("--min-count", type=int, default=2, help="...and at least this many frames")
        sp.add_argument("--cand-frac", type=float, default=0.2,
                        help="pixels flagged in this fraction of frames get re-checked in every frame")
        sp.add_argument("--persist", type=float, default=0.75,
                        help="...and are kept if brighter than their surroundings in this fraction of frames")

    def video_map_opts(sp):
        for a, d, hlp in (("--min-frac", 0.5, "fraction of frames a pixel must be hot in"),
                          ("--cand-frac", 0.2, "pixels flagged in this fraction of frames get re-checked"),
                          ("--persist", 0.75, "...and kept if brighter than surroundings in this fraction")):
            if not any(a in act.option_strings for act in sp._actions):
                sp.add_argument(a, type=float, default=d, help=hlp)

    def fix_opts(sp):
        sp.add_argument("--out", required=True, help="output folder")
        sp.add_argument("--suffix", default="_clean")
        sp.add_argument("--layout", choices=LAYOUTS, default="folders",
                        help="folders: a sub-folder per source folder (out/122NCD90/DSC_0001_clean.tif, default); "
                             "prefix: folder name in the file name (out/122NCD90_DSC_0001_clean.tif); "
                             "flat: everything in the output folder (sub-folders only with --recursive)")
        sp.add_argument("--quality", type=int, default=95, help="JPEG quality")
        sp.add_argument("--raw-output", default="tif", type=_raw_format_arg,
                        help="output format(s) for RAW inputs: tif / png = 16-bit image, jpg, dng = still a "
                             "raw file (hot pixels removed, everything else editable in a raw editor); "
                             "combine with + to get several, e.g. tif+dng")
        sp.add_argument("--reach", type=int, default=6, help="[JPEG/TIFF] max radius of colour fringe to clean")
        sp.add_argument("--grow", type=int, default=1, help="[JPEG/TIFF] extra margin (px) around each repair")
        sp.add_argument("--radius", type=int, default=3, help="[JPEG/TIFF] inpaint radius")
        sp.add_argument("--detect-each", action="store_true",
                        help="also fix per-image outliers not in the map (recommended for exposures over ~1 s)")
        sp.add_argument("--detect-each-iso", type=int, default=0, metavar="ISO",
                        help="also fix per-image outliers in photos shot at this ISO or higher "
                             "(high ISO adds random hot pixels a map can't know about; 0 = off)")
        sp.add_argument("--each-min-abs", type=float, default=0.03,
                        help="[RAW] --detect-each threshold as a fraction of sensor range (stricter than training)")
        sp.add_argument("--debug", action="store_true", help="write repair masks")
        sp.add_argument("--diagnostics", action="store_true",
                        help="write a diagnostics log (shooting conditions + strength of every hot pixel and new "
                             "candidate) to <output>/_diagnostics/, for tuning the map and detection")
        sp.add_argument("--diag-note", default="",
                        help="free-text note stored in the diagnostics log (filter, lighting, white balance...)")
        sp.add_argument("--skip-existing", action="store_true",
                        help="leave out files whose cleaned copy already exists in the output folder")
        sp.add_argument("--cpu-cores", type=int, default=0,
                        help="CPU cores cleaning may use (0 = all but one); shared between files "
                             "cleaned at once and threads within each file")
        sp.add_argument("--workers", type=int, default=0,
                        help="files processed in parallel (0 = automatic, from CPU cores and free memory)")
        sp.add_argument("--nr", type=float, default=1.0,
                        help="[RAW] noise reduction strength for brightness detail (0 = off, 2 = strong)")
        sp.add_argument("--nr-chroma", type=float, default=1.0,
                        help="[RAW] colour-speckle reduction strength (0 = off)")
        sp.add_argument("--nr-method", choices=["pyramid", "nlm"], default="pyramid",
                        help="[RAW] pyramid (quick) or nlm: non-local means for brightness (slower, cleaner at high ISO)")
        sp.add_argument("--video-crf", type=int, default=16,
                        help="[VIDEO] H.264 quality for MP4/MOV output (lower = better, 16 is near-lossless)")
        sp.add_argument("--video-q", type=int, default=2,
                        help="[VIDEO] Motion-JPEG quality for AVI output (2 = best, 31 = worst)")

    b = sub.add_parser("build-map", help="learn hot pixels from a folder")
    common(b); map_opts(b)
    fx = sub.add_parser("fix", help="clean a folder using a saved map")
    common(fx); fix_opts(fx); video_map_opts(fx)
    r = sub.add_parser("run", help="build map from the folder, then clean it")
    common(r); map_opts(r); fix_opts(r); video_map_opts(r)
    w = sub.add_parser("watch", help="clean new images as they arrive in a folder (e.g. tethered shooting)")
    common(w); fix_opts(w); video_map_opts(w)
    w.add_argument("--interval", type=float, default=3.0, help="seconds between folder checks")
    w.add_argument("--new-only", action="store_true", help="ignore images already in the folder at start")
    w.add_argument("--settle", type=float, default=3.0,
                   help="seconds a file must be unchanged before it is processed")
    mg = sub.add_parser("merge", help="combine several maps (e.g. dark-frame map + scene map)")
    mg.add_argument("out")
    mg.add_argument("inputs", nargs="+")

    return p


def main(argv=None):
    global ARGS
    p = build_parser()
    args = ARGS = p.parse_args(argv)
    if getattr(args, "raw_wb", None):
        try:
            parse_raw_wb(args.raw_wb)
        except ValueError as e:
            p.error(str(e))
    if args.cmd == "merge":
        maps, meta = {}, {}
        for path in args.inputs:
            m, md = load_map(path)
            meta.update(md)
            for k, v in m.items():
                maps[k] = maps[k] | v if k in maps and maps[k].shape == v.shape else v
        save_map(args.out, maps, meta)
        for k, v in maps.items():
            print(f"{k}: {int(v.sum())} hot pixels")
        print(f"Merged map saved to {args.out}")
        return
    if args.cmd == "watch":
        maps, meta = load_map(args.map) if Path(args.map).exists() else ({}, {})
        if not maps:
            print(f"Map {args.map} not found - using per-image detection only")
        watch(args, maps)
        return
    files = list_images(args.folder, args.recursive)

    if args.cmd in ("build-map", "run"):
        print(f"Learning hot pixels from {len(files)} images...")
        maps, meta = build_map(files, args)
        save_map(args.map, maps, meta)
        print(f"Map saved to {args.map}")
    elif Path(args.map).exists():
        maps, meta = load_map(args.map)
    else:
        print(f"Map {args.map} not found - using per-image detection only")
        maps, meta = {}, {}
    if args.cmd in ("fix", "run"):
        do_fix(files, maps, args)


if __name__ == "__main__":
    main()
