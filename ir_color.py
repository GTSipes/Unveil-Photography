"""IR colour looks for cleaned infrared photos.

Everything here works on float32 RGB images in 0..1 (gamma encoded, like the
TIFF/JPEG files) and is shared by the Color tab's live preview and by export:

  * a "look" = the slider settings (white balance, exposure, channel mixer /
    swaps, hue-saturation per colour range, levels, contrast, tone, glow ...)
    plus, optionally, steps imported from a Photoshop action (.atn)
  * built-in presets based on LifePixel / Kolari Vision / Rob Shea workflows
  * a reader for Photoshop action files that turns the colour adjustments in
    them (Channel Mixer, Hue/Saturation, Levels, Curves, Brightness/Contrast,
    Exposure, Invert, Desaturate, Color Balance, Selective Color, Vibrance,
    adjustment-layer blend modes and opacity) into the same steps.

Nothing here touches the original files.
"""
import copy
import json
import os
import math
import struct
from pathlib import Path

import cv2
import numpy as np

# ============================================================== tone curves
# The cleaner writes BT.709-encoded files (like LibRaw); camera JPEGs are sRGB.
# The two curves are close; one curve is used for "to linear / back" steps.
_N = 16384
_X = np.linspace(0.0, 1.0, _N, dtype=np.float32)
_TO_LIN = np.where(_X < 0.081, _X / 4.5, np.power((_X + 0.099) / 1.099, 1 / 0.45)).astype(np.float32)
_TO_GAM = np.where(_X < 0.018, 4.5 * _X, 1.099 * np.power(_X, 0.45) - 0.099).astype(np.float32)
_TO_LIN = np.concatenate([_TO_LIN, np.full(65536 - _N, _TO_LIN[-1], np.float32)])   # positions past 1: white
_TO_GAM = np.concatenate([_TO_GAM, np.full(65536 - _N, _TO_GAM[-1], np.float32)])


def _lut(img, table):
    # values -> 16-bit table positions in one rounding, clipping pass (below 0 -> 0,
    # NaN -> 0, above 1 -> the last entry: the table is padded to 65536)
    a = np.asarray(img, np.float32)
    idx = cv2.multiply(a.reshape(-1, 1) if a.ndim < 2 else a, float(_N - 1), dtype=cv2.CV_16U)
    return table.take(idx).reshape(a.shape)


def to_linear(img):
    return _lut(img, _TO_LIN)


def to_gamma(img):
    return _lut(img, _TO_GAM)


def luma(img):
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


# ================================================================== loading
IMAGE_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp", ".webp"}


RAW_HEADROOM = 4.0          # Develop renders RAW photos 2 stops darker, so nothing above white is lost


def clean_raw_frame(fr, hotpixel_map=None):
    """Hot-pixel repair (the map's permanent and intermittent photosites) and the
    impulse clamp, on an open RawFrame. Returns how many photosites were repaired."""
    import ir_hotpixel_fix as H
    if not fr.bayer:
        return 0
    mask = np.zeros(fr.mosaic.shape, bool)
    if hotpixel_map and Path(hotpixel_map).is_file():
        maps, _ = H.load_map(hotpixel_map)
        m = maps.get(fr.key)
        if m is not None and m.shape == fr.mosaic.shape:
            mask |= m
        im = maps.get(fr.key + H.INTERMITTENT)
        if im is not None and im.shape == fr.mosaic.shape:
            mask |= H.intermittent_raw(fr, im & ~mask)
    H.repair_raw(fr, mask)
    H.clamp_impulses(fr.mosaic)
    return int(mask.sum())


def load_photo(path, hotpixel_map=None, log=None, raw_wb="as-shot", headroom=1.0, denoise=True):
    """Load a photo for colour work. Returns (image as uint16 or uint8 RGB, info).
    RAW files (NEF/DNG/CR3...) are cleaned with the hot-pixel map first and rendered
    at 16 bits, exactly as the Clean tab's TIFF output - or, with headroom > 1, that
    many times darker so colours white balance pushes above white survive for the
    tone curve (info["headroom"]; build_steps brings the brightness back).
    denoise=False: RAW files without noise reduction (for stacking: averaging the
    frames does it better, and noise reduction first would blur what they add)."""
    path = Path(path)
    import ir_hotpixel_fix as H
    info = {"path": str(path), "name": path.name}
    if H.is_raw(path):
        fr = H.RawFrame(path)
        try:
            if fr.bayer:
                info["repaired"] = clean_raw_frame(fr, hotpixel_map)
            wb = H.resolve_wb(fr.raw, H.parse_raw_wb(raw_wb))
            out = H.render_bayer(fr.raw, 16, wb=wb, headroom=headroom)
            info["headroom"] = float(headroom)
            if wb is not None:
                info["raw_wb"] = [round(float(x), 3) for x in wb]
        finally:
            fr.close()
        b = 10
        if min(out.shape[:2]) > 4 * b:
            out = np.ascontiguousarray(out[b:-b, b:-b])
        if denoise:
            out = H.denoise(out, 1.0, 1.0)
        info["kind"] = "raw"
        return out, info
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if img is None:
        from PIL import Image
        img = np.asarray(Image.open(path).convert("RGB"))
    else:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.dtype not in (np.uint8, np.uint16):
            img = (np.clip(img.astype(np.float32), 0, 1) * 65535 + 0.5).astype(np.uint16)
    o = exif_orientation(path)
    if o != 1:                                   # shot in portrait (or upside down): show it upright
        img = orient(img, o)
        info["rotated_from"] = o
    info["kind"] = "image"
    return np.ascontiguousarray(img), info


def exif_orientation(path):
    """EXIF Orientation (1-8) of a JPEG/TIFF/PNG, or 1. The camera stores portrait
    photos sideways and sets this tag to say how to turn them."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            o = int(im.getexif().get(0x0112, 1) or 1)
        return o if 1 <= o <= 8 else 1
    except Exception:
        return 1


def orient(img, o):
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


def to_u16(img):
    """Float RGB (0-1) -> uint16, rounded, in bands on a few threads (no big temporaries).
    uint16 comes back as it is; uint8 is scaled up."""
    if isinstance(img, np.ndarray) and img.dtype == np.uint16:
        return img
    if isinstance(img, np.ndarray) and img.dtype == np.uint8:
        return img.astype(np.uint16) * 257
    img = np.asarray(img, np.float32)
    out = np.empty(img.shape, np.uint16)
    h = img.shape[0]

    def band(y):
        t = np.multiply(img[y:y + 256], np.float32(65535), dtype=np.float32)
        np.clip(t, 0, 65535, out=t)
        t += 0.5
        out[y:y + 256] = t
    if h > 512:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(band, range(0, h, 256)))
    else:
        band(0) if h <= 256 else [band(y) for y in range(0, h, 256)]
    return out


def to_float(img):
    if img.dtype == np.uint8:
        return img.astype(np.float32) * (1 / 255)
    if img.dtype == np.uint16:
        return img.astype(np.float32) * (1 / 65535)
    return img.astype(np.float32)


# ===================================================== colour ranges (PS-like)
RANGES = ["Reds", "Yellows", "Greens", "Cyans", "Blues", "Magentas"]
# Photoshop's default ranges: (begin ramp, begin solid, end solid, end ramp) in degrees
RANGE_DEFAULT = {"Reds": (315, 345, 15, 45), "Yellows": (15, 45, 75, 105), "Greens": (75, 105, 135, 165),
                 "Cyans": (135, 165, 195, 225), "Blues": (195, 225, 255, 285), "Magentas": (255, 285, 315, 345)}


def range_weight(h, rng):
    """Weight 0..1 of hue h (degrees) for a range (begin ramp, begin solid,
    end solid, end ramp), as Photoshop's Hue/Saturation colour ranges."""
    b0, b1, e1, e0 = [float(v) for v in rng]
    ramp_in = (b1 - b0) % 360 or 1e-6
    solid = (e1 - b1) % 360
    ramp_out = (e0 - e1) % 360 or 1e-6
    pos = (h - b0) % 360
    w = np.where(pos < ramp_in, pos / ramp_in,
                 np.where(pos <= ramp_in + solid, 1.0,
                          np.clip(1 - (pos - ramp_in - solid) / ramp_out, 0, 1)))
    return w.astype(np.float32)


# ============================================================= set-lum helpers
def _lum(c):
    return c[..., 0] * 0.3 + c[..., 1] * 0.59 + c[..., 2] * 0.11


def _clip_color(c):
    n = c.min(-1, keepdims=True)
    x = c.max(-1, keepdims=True)
    lo, hi = n < 0, x > 1
    any_lo, any_hi = bool(lo.any()), bool(hi.any())
    if not any_lo and not any_hi:              # usually nothing is out of range: skip the work
        return c
    l = _lum(c)[..., None]
    if any_lo:
        c = np.where(lo, l + (c - l) * l / np.maximum(l - n, 1e-6), c)
    if any_hi:
        c = np.where(hi, l + (c - l) * (1 - l) / np.maximum(x - l, 1e-6), c)
    return c


_LUM_ROW = np.array([[0.3, 0.59, 0.11]], np.float32)


def _set_lum(c, l):
    """Give colours c the luminosity l (the "Color" / "Luminosity" blend modes), worked
    one channel at a time with OpenCV; colours pushed out of range are brought back
    towards their luminosity (as _clip_color), only where that's needed."""
    if np.asarray(c).ndim != 3 or c.shape[0] * c.shape[1] < 64:
        return _set_lum_np(c, l)
    c = np.ascontiguousarray(c, np.float32)
    l = np.ascontiguousarray(l, np.float32)
    d = cv2.subtract(l, cv2.transform(c, _LUM_ROW))
    ch = [cv2.add(x, d) for x in cv2.split(c)]
    n = cv2.min(cv2.min(ch[0], ch[1]), ch[2])
    x = cv2.max(cv2.max(ch[0], ch[1]), ch[2])
    lo, hi = n < 0, x > 1
    any_lo, any_hi = bool(lo.any()), bool(hi.any())
    if any_lo or any_hi:
        # luminosity is unchanged by adding d to every channel: it is l itself
        if any_lo:
            k = cv2.divide(l, np.maximum(cv2.subtract(l, n), 1e-6))
            ch = [np.where(lo, cv2.add(l, cv2.multiply(cv2.subtract(v, l), k)), v) for v in ch]
        if any_hi:
            k = cv2.divide(cv2.subtract(1.0, l), np.maximum(cv2.subtract(x, l), 1e-6))
            ch = [np.where(hi, cv2.add(l, cv2.multiply(cv2.subtract(v, l), k)), v) for v in ch]
    return cv2.merge([np.ascontiguousarray(v, np.float32) for v in ch])


def _sat(c):
    return c.max(-1) - c.min(-1)


def _set_sat(c, s):
    mx = c.max(-1, keepdims=True); mn = c.min(-1, keepdims=True)
    rng = mx - mn
    out = np.where(rng > 1e-6, (c - mn) * (s[..., None] / np.maximum(rng, 1e-6)), 0.0)
    return out.astype(np.float32)


def blend(base, top, mode="normal", opacity=1.0):
    """Photoshop-style blend of an adjusted image over the image before it."""
    m = (mode or "normal").lower()
    if m in ("color", "colour"):
        out = _set_lum(top, _lum(base))
    elif m == "luminosity":
        out = _set_lum(base, _lum(top))
    elif m == "hue":
        out = _set_lum(_set_sat(top, _sat(base)), _lum(base))
    elif m == "saturation":
        out = _set_lum(_set_sat(base, _sat(top)), _lum(base))
    elif m == "screen":
        out = 1 - (1 - base) * (1 - top)
    elif m == "multiply":
        out = base * top
    elif m == "overlay":
        out = np.where(base < 0.5, 2 * base * top, 1 - 2 * (1 - base) * (1 - top))
    elif m in ("soft light", "softlight"):
        out = (1 - 2 * top) * base * base + 2 * top * base
    elif m == "lighten":
        out = np.maximum(base, top)
    elif m == "darken":
        out = np.minimum(base, top)
    else:
        out = top
    if opacity < 1.0:
        out = base + (out - base) * float(opacity)
    return out


# ================================================================ operations
def _clip(x):
    return np.clip(x, 0.0, 1.0, out=x)


def op_mixer(img, rows, const=(0, 0, 0), mono=False, gray=(40, 40, 20), gray_const=0, amount=100):
    """Channel mixer, Photoshop style: rows = output R, G, B; values in percent."""
    if mono:
        g = np.array(gray, np.float32) / 100
        y = img @ g + gray_const / 100
        out = np.repeat(y[..., None], 3, axis=-1)
    else:
        m = np.array(rows, np.float32) / 100
        a = float(amount) / 100
        if a != 1.0:
            m = np.eye(3, dtype=np.float32) + (m - np.eye(3, dtype=np.float32)) * a
        k = np.array(const, np.float32)[:, None] / 100 * float(amount) / 100
        out = cv2.transform(np.ascontiguousarray(img, np.float32), np.hstack([m, k]))
    return _clip(out)


_HBINS = 720                       # hue tables in half-degree steps


def _hue_tables(master, ranges):
    hue = np.arange(_HBINS, dtype=np.float32) * (360 / _HBINS)
    dh = np.full(_HBINS, float(master[0]), np.float32)
    ds = np.full(_HBINS, float(master[1]), np.float32)
    dl_master = float(master[2])
    dl = np.zeros(_HBINS, np.float32)
    for rng, rh, rs, rl in ranges or []:
        if not (rh or rs or rl):
            continue
        w = range_weight(hue, rng)
        dh += w * float(rh)
        ds += w * float(rs)
        dl += w * float(rl)
    return dh, ds, dl_master, dl


def op_hsl(img, master=(0, 0, 0), ranges=None, colorize=None):
    """Hue / Saturation / Lightness, master plus per colour range (Photoshop's
    Hue/Saturation dialog). ranges: list of (range tuple, hue, sat, light)."""
    hls = cv2.cvtColor(np.ascontiguousarray(img, np.float32), cv2.COLOR_RGB2HLS)
    H, L, S = cv2.split(hls)
    if colorize is None and ranges:
        # which colour range a pixel belongs to is read from a slightly smoothed copy,
        # so sensor noise near a range's edge doesn't speckle the result
        sm = cv2.cvtColor(cv2.blur(np.ascontiguousarray(img, np.float32), (5, 5)), cv2.COLOR_RGB2HLS)
        Hw, Sw = sm[..., 0], sm[..., 2]
    else:
        Hw, Sw = H, S
    if colorize is not None:
        h, s, l = colorize
        H = np.full_like(H, float(h) % 360)
        S = np.full_like(S, max(0.0, min(1.0, s / 100)))
        L = _light(L, l)
    else:
        dh, ds, dlm, dl = _hue_tables(master, ranges)
        hb = np.minimum((Hw * (_HBINS / 360)).astype(np.int32), _HBINS - 1)
        if np.any(dh):
            H = H + dh[hb]
            H = np.where(H >= 360, H - 360, np.where(H < 0, H + 360, H))
        if np.any(ds):
            S = np.clip(S * (1 + np.clip(ds[hb], -100, 100) * 0.01), 0, 1)
        if dlm or np.any(dl):
            lval = dl[hb] * np.clip(Sw * 8, 0, 1) + dlm if np.any(dl) else dlm
            L = _light(L, lval)
    out = cv2.cvtColor(cv2.merge([H.astype(np.float32), L.astype(np.float32), S.astype(np.float32)]),
                       cv2.COLOR_HLS2RGB)
    return _clip(out)


def _light(L, l):
    l = np.asarray(l, np.float32) / 100
    return np.clip(np.where(l < 0, L * (1 + l), L + (1 - L) * l), 0, 1)



def op_levels(img, chans):
    """chans: {"rgb"|"r"|"g"|"b": (in_black, in_white, gamma, out_black, out_white)}, 0..255."""
    out = img
    order = [c for c in ("r", "g", "b") if c in chans] + (["rgb"] if "rgb" in chans else [])
    for c in order:
        ib, iw, g, ob, ow = chans[c]
        sl = slice(None) if c == "rgb" else {"r": 0, "g": 1, "b": 2}[c]
        x = out[..., sl] if c != "rgb" else out
        x = np.clip((x - ib / 255) / max((iw - ib) / 255, 1e-4), 0, 1)
        if g and abs(g - 1) > 1e-4:
            x = np.power(x, 1 / float(g))
        x = ob / 255 + x * (ow - ob) / 255
        if c == "rgb":
            out = x
        else:
            out = out.copy() if out is img else out
            out[..., sl] = x
    return _clip(out.astype(np.float32))


def _spline_lut(points, n=1024):
    pts = sorted((float(x) / 255, float(y) / 255) for x, y in points)
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    t = np.linspace(0, 1, n)
    if len(xs) < 2:
        return t.astype(np.float32)
    if len(xs) == 2:
        return np.clip(np.interp(t, xs, ys), 0, 1).astype(np.float32)
    # natural cubic spline (as Photoshop's curves)
    k = len(xs) - 1
    hseg = np.diff(xs)
    alpha = np.zeros(k + 1)
    for i in range(1, k):
        alpha[i] = 3 / hseg[i] * (ys[i + 1] - ys[i]) - 3 / hseg[i - 1] * (ys[i] - ys[i - 1])
    l = np.ones(k + 1); mu = np.zeros(k + 1); z = np.zeros(k + 1)
    for i in range(1, k):
        l[i] = 2 * (xs[i + 1] - xs[i - 1]) - hseg[i - 1] * mu[i - 1]
        mu[i] = hseg[i] / l[i]
        z[i] = (alpha[i] - hseg[i - 1] * z[i - 1]) / l[i]
    c = np.zeros(k + 1); b = np.zeros(k); d = np.zeros(k)
    for j in range(k - 1, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (ys[j + 1] - ys[j]) / hseg[j] - hseg[j] * (c[j + 1] + 2 * c[j]) / 3
        d[j] = (c[j + 1] - c[j]) / (3 * hseg[j])
    seg = np.clip(np.searchsorted(xs, t, side="right") - 1, 0, k - 1)
    dx = t - xs[seg]
    y = ys[seg] + b[seg] * dx + c[seg] * dx * dx + d[seg] * dx ** 3
    y = np.where(t < xs[0], ys[0], np.where(t > xs[-1], ys[-1], y))
    return np.clip(y, 0, 1).astype(np.float32)


def op_curves(img, chans):
    """chans: {"rgb"|"r"|"g"|"b": [(x, y), ...]} with 0..255 points. The channel
    curves, then the RGB curve, are composed into one table per channel (as before:
    1024 steps, each value rounded to its nearest step)."""
    n = 1024
    pos = np.arange(n)
    comp = [pos.copy(), pos.copy(), pos.copy()]            # table index after each curve, per channel
    vals = [None, None, None]
    for c in [c for c in ("r", "g", "b") if c in chans] + (["rgb"] if "rgb" in chans else []):
        lut = _spline_lut(chans[c], n)
        for i in ((0, 1, 2) if c == "rgb" else ({"r": 0, "g": 1, "b": 2}[c],)):
            v = lut[comp[i]] if vals[i] is None else lut[np.clip(vals[i] * (n - 1) + 0.5, 0, n - 1).astype(np.int32)]
            vals[i] = v
    tab = np.stack([pos / (n - 1) if v is None else v for v in vals]).astype(np.float32)
    # nearest-step lookup, as the table was always read: a 1024-entry table read by
    # x * 1023 + 0.5 rounded down; remap's nearest rounds the same way
    img = np.ascontiguousarray(img, np.float32)
    h, w = img.shape[:2]
    if h * w < 64:
        idx = np.clip(img * (n - 1) + 0.5, 0, n - 1).astype(np.int32)
        out = np.stack([tab[c][idx[..., c]] if vals[c] is not None else img[..., c] for c in range(3)], -1)
        return _clip(out.astype(np.float32))
    mx = cv2.multiply(img.reshape(h, w * 3), float(n - 1))
    out = cv2.remap(tab, mx, _row_map(h, w), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE).reshape(h, w, 3)
    for i, v in enumerate(vals):
        if v is None:                                      # a channel with no curve is left as it was
            out[..., i] = img[..., i]
    return _clip(out)


def op_brightness_contrast(img, brightness=0, contrast=0):
    out = img
    if brightness:
        out = np.power(np.clip(out, 0, 1), 2 ** (-float(brightness) / 100))
    if contrast:
        k = float(contrast) / 100
        if k > 0:          # S-curve that keeps black and white in place
            s = 1 / (1 + np.exp(-(out - 0.5) * (4 + 10 * k)))
            lo, hi = 1 / (1 + math.exp((4 + 10 * k) / 2)), 1 / (1 + math.exp(-(4 + 10 * k) / 2))
            out = out + ((s - lo) / (hi - lo) - out) * min(1.0, k * 1.5)
        else:
            out = 0.5 + (out - 0.5) * (1 + k)
    return _clip(np.asarray(out, np.float32))


def op_exposure(img, ev=0.0, offset=0.0, gamma=1.0):
    lin = to_linear(np.clip(img, 0, 1)) * (2.0 ** float(ev)) + float(offset)
    out = to_gamma(np.clip(lin, 0, 1))
    if gamma and abs(gamma - 1) > 1e-4:
        out = np.power(out, 1 / float(gamma))
    return _clip(out.astype(np.float32))


def op_white_balance(img, gains=(1, 1, 1), ev=0.0, exact=False):
    """Gains/exposure act on light (linear) values; for a 2.2 power curve that
    is the same as multiplying the encoded values by gain^(1/2.2). exact: through
    the real BT.709 curve (needed for big changes, e.g. undoing RAW headroom)."""
    if exact:
        g = np.array(gains, np.float32) * np.float32(2.0 ** float(ev))
        return to_gamma(np.clip(to_linear(np.clip(img, 0, 1)) * g, 0, 1)).astype(np.float32)
    g = (np.array(gains, np.float32) * (2.0 ** float(ev))) ** (1 / 2.2)
    if np.allclose(g, 1):
        return img
    return _clip(img * g.astype(np.float32))


def op_invert(img):
    return 1.0 - img


def op_desaturate(img):
    y = (img.max(-1) + img.min(-1)) / 2
    return np.repeat(y[..., None], 3, axis=-1)


def op_vibrance(img, vibrance=0, saturation=0):
    if not vibrance and not saturation:
        return img
    if img.shape[0] * img.shape[1] < 64:
        return _vibrance_np(img, vibrance, saturation)
    img = np.ascontiguousarray(img, np.float32)
    r, g, b = cv2.split(img)
    y = cv2.transform(img, _LUMA_ROW)
    sat = cv2.subtract(cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b))
    f = cv2.add(cv2.multiply(cv2.subtract(1.0, np.clip(cv2.multiply(sat, 1.5), 0, 1)), vibrance / 100),
                1 + saturation / 100)
    yk = cv2.multiply(y, cv2.subtract(1.0, f))
    return _clip(cv2.merge([cv2.add(cv2.multiply(ch, f), yk) for ch in (r, g, b)]))


def op_color_balance(img, shadows=(0, 0, 0), midtones=(0, 0, 0), highlights=(0, 0, 0), preserve=True):
    """Color Balance: per tone (cyan-red, magenta-green, yellow-blue), -100..100.
    The shift depends only on each pixel's luma, so it is one 3-colour lookup."""
    if img.shape[0] * img.shape[1] < 64:
        return _color_balance_np(img, shadows, midtones, highlights, preserve)
    img = np.ascontiguousarray(img, np.float32)
    L = cv2.transform(img, _LUMA_ROW)
    x = np.linspace(0, 1, 4096, dtype=np.float32)
    ws = np.clip(1 - x / 0.5, 0, 1) ** 1.2
    wh = np.clip((x - 0.5) / 0.5, 0, 1) ** 1.2
    wm = np.clip(1 - ws - wh, 0, 1)
    tab = ((ws[:, None] * np.array(shadows, np.float32) + wm[:, None] * np.array(midtones, np.float32) +
            wh[:, None] * np.array(highlights, np.float32)) * (0.35 / 100)).astype(np.float32)[None]
    d = cv2.remap(tab, cv2.multiply(L, 4095.0), np.zeros_like(L), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
    out = cv2.add(img, d)
    if preserve:
        corr = cv2.subtract(L, cv2.transform(out, _LUMA_ROW))
        out = cv2.add(out, cv2.merge([corr, corr, corr]))
    return _clip(out)


_LUMA_ROW = np.array([[0.299, 0.587, 0.114]], np.float32)


_SC_RANGES = ["Reds", "Yellows", "Greens", "Cyans", "Blues", "Magentas", "Whites", "Neutrals", "Blacks"]


def op_selective_color(img, adjust, relative=True):
    """Selective Color: adjust = {range: (cyan, magenta, yellow, black)} percent.
    Worked per channel with OpenCV (every core); same result as the formula below:
    out(cmy) = cmy + sum over ranges of weight * (c,m,y + k) * (cmy if relative else 1)."""
    if np.asarray(img).ndim != 3 or img.shape[0] * img.shape[1] < 64:
        return _selective_color_np(img, adjust, relative)
    img = np.ascontiguousarray(img, np.float32)
    r, g, b = cv2.split(img)
    mx = cv2.max(cv2.max(r, g), b)
    mn = cv2.min(cv2.min(r, g), b)
    mid = cv2.subtract(cv2.subtract(cv2.add(cv2.add(r, g), b), mx), mn)
    top = cv2.subtract(mx, mid)
    low = cv2.subtract(mid, mn)
    zero = np.float32(0)

    def where(mask_src, ref, val):
        return np.where(mask_src == ref, val, zero)
    w = {                                      # only the colour ranges this step uses are computed
        "Reds": lambda: where(r, mx, top), "Greens": lambda: where(g, mx, top),
        "Blues": lambda: where(b, mx, top), "Cyans": lambda: where(r, mn, low),
        "Magentas": lambda: where(g, mn, low), "Yellows": lambda: where(b, mn, low),
        "Whites": lambda: cv2.multiply(cv2.subtract(mn, 0.5), 2.0),
        "Blacks": lambda: cv2.multiply(cv2.subtract(0.5, mx), 2.0),
        "Neutrals": lambda: cv2.subtract(1.0, cv2.add(cv2.absdiff(mx, 0.5), cv2.absdiff(mn, 0.5))),
    }
    cmy = [cv2.subtract(1.0, ch) for ch in (r, g, b)]
    out = [c.copy() for c in cmy]
    for name, vals in adjust.items():
        if name not in w or not any(vals):
            continue
        wt = np.clip(w[name](), 0, 1, dtype=np.float32)
        c, m, y, k = [float(v) / 100 for v in vals]
        for ch, a in enumerate((c + k, m + k, y + k)):
            if a:
                t = cv2.multiply(wt, cmy[ch], scale=a) if relative else cv2.multiply(wt, a)
                out[ch] = cv2.add(out[ch], t)
    res = [cv2.subtract(1.0, np.clip(o, 0, 1, out=o)) for o in out]
    return _clip(cv2.merge(res))


def op_split_tone(img, shadows=0, highlights=0):
    """Shadows / highlights towards blue (-) or yellow (+), like Rob Shea's
    'Color Balance Contrast (Blue/Yellow)'."""
    if not shadows and not highlights:
        return img
    return op_color_balance(img, (0, 0, -shadows), (0, 0, 0), (0, 0, -highlights), True)


def op_glow(img, amount=0, radius_px=10.0):
    """Infrared film glow: blurred copy screened over the image."""
    if amount <= 0 or radius_px < 0.3:
        return img
    f = max(1, int(radius_px / 4))
    h, w = img.shape[:2]
    if f > 1 and min(h, w) // f >= 4:
        small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        blur = cv2.resize(cv2.GaussianBlur(small, (0, 0), float(radius_px) / f), (w, h),
                          interpolation=cv2.INTER_LINEAR)
    else:
        blur = cv2.GaussianBlur(img, (0, 0), float(radius_px))
    return _clip(blend(img, blur, "screen", amount / 100).astype(np.float32))


BW_DEFAULT = {"Reds": 40, "Yellows": 60, "Greens": 40, "Cyans": 60, "Blues": 20, "Magentas": 80}
_BW_PRIMARY = ("Reds", "Greens", "Blues")
_BW_SECONDARY = ("Cyans", "Magentas", "Yellows")      # the colour opposite each channel


def op_black_white(img, weights=None, tint=None):
    """Photoshop's Black & White adjustment: grey = smallest channel + the
    "primary" part (largest - middle) times its colour's slider + the
    "secondary" part (middle - smallest) times its colour's slider."""
    if np.asarray(img).ndim != 3 or img.shape[0] * img.shape[1] < 64:
        return _black_white_np(img, weights, tint)
    w = dict(BW_DEFAULT)
    w.update(weights or {})
    prim = [w[n] / 100 for n in _BW_PRIMARY]
    sec = [w[n] / 100 for n in _BW_SECONDARY]          # indexed by the smallest channel
    img = np.ascontiguousarray(img, np.float32)
    r, g, b = cv2.split(img)
    mx = cv2.max(cv2.max(r, g), b)
    mn = cv2.min(cv2.min(r, g), b)
    mid = cv2.subtract(cv2.subtract(cv2.add(cv2.add(r, g), b), mx), mn)
    # which channel is largest / smallest (first one wins a tie, like argmax/argmin)
    pw = np.where(r == mx, np.float32(prim[0]), np.where(g == mx, np.float32(prim[1]), np.float32(prim[2])))
    sw = np.where(r == mn, np.float32(sec[0]), np.where(g == mn, np.float32(sec[1]), np.float32(sec[2])))
    y = cv2.add(mn, cv2.add(cv2.multiply(cv2.subtract(mx, mid), pw), cv2.multiply(cv2.subtract(mid, mn), sw)))
    y = np.clip(y, 0, 1, out=y)
    out = cv2.merge([y, y, y])
    if tint:                                   # (hue degrees, strength %)
        out = op_hsl(out, colorize=(float(tint[0]), float(tint[1]), 0))
    return out


def luminosity_mask(img, channel="r", power=1, invert=False):
    """Kolari-style channel mask: Ctrl-clicking a channel and intersecting it
    with itself n times = the channel value raised to the power n."""
    if channel in ("r", "g", "b"):
        m = img[..., "rgb".index(channel)]
    else:
        m = luma(img)
    m = np.clip(m, 0, 1)
    if invert:
        m = 1 - m
    return (m ** max(1, int(power))).astype(np.float32)


def auto_levels_stats(img, clip=0.001, per_channel=True, neutral_mid=False):
    """Black/white points for Auto Levels (per channel) or Auto Contrast; with
    neutral_mid, also a gamma per channel that makes the photo's midtones neutral
    grey (like Photoshop's Auto Color "snap neutral midtones")."""
    a = img[::2, ::2].reshape(-1, 3)
    if per_channel:
        lo = np.quantile(a, clip, axis=0); hi = np.quantile(a, 1 - clip, axis=0)
    else:
        v = a.reshape(-1)
        lo = np.repeat(np.quantile(v, clip), 3); hi = np.repeat(np.quantile(v, 1 - clip), 3)
    lo, hi = lo.astype(np.float32), np.maximum(hi, lo + 1e-3).astype(np.float32)
    gam = np.ones(3, np.float32)
    if neutral_mid:
        s = np.clip((a - lo) / (hi - lo), 0, 1)
        lum = s.mean(1)
        mid = (lum > np.quantile(lum, 0.25)) & (lum < np.quantile(lum, 0.75))
        if mid.sum() > 50:
            med = np.clip(np.median(s[mid], axis=0), 0.02, 0.98)
            gam = np.clip(np.log(float(med.mean())) / np.log(med), 0.33, 3.0).astype(np.float32)
    return lo, hi, gam


def op_auto_levels(img, stats):
    lo, hi = stats[0], stats[1]
    out = _clip(((img - lo) / (hi - lo)).astype(np.float32))
    if len(stats) > 2 and np.any(np.abs(stats[2] - 1) > 1e-4):
        out = np.power(out, stats[2]).astype(np.float32)
    return out


# ============================================================ look = op list
def default_params():
    return {
        "wb": [1.0, 1.0, 1.0], "temp": 0, "tint": 0, "exposure": 0.0,
        "mixer": [[100, 0, 0], [0, 100, 0], [0, 0, 100]], "const": [0, 0, 0],
        "swap_amount": 100, "mono": False, "gray": [40, 40, 20],
        "auto_levels": False, "auto_color": False, "black": 0, "white": 255, "gamma": 1.0,
        "hue": 0, "saturation": 0, "lightness": 0,
        "ranges": {n: {"hue": 0, "sat": 0, "light": 0} for n in RANGES},
        "vibrance": 0, "brightness": 0, "contrast": 0,
        "shadow_tone": 0, "highlight_tone": 0,
        "glow": 0, "glow_radius": 0.6,
        # detail (ir_retouch): amounts 0..100 (clarity, texture, dehaze -100..100)
        "nr_lum": 0, "nr_color": 0, "sharpen": 0, "sharpen_radius": 1.0, "sharpen_mask": 0,
        "clarity": 0, "texture": 0, "dehaze": 0,
        # retouch and geometry (applied to the photo before the recipe; see prepare())
        "spots": [], "spots_ref": None, "auto_dust": False,
        "angle": 0.0, "crop": None, "aspect": "Original", "persp_v": 0.0, "persp_h": 0.0,
        # tone (ir_tone): curve clip / sigmoid / soft; white point in EV from the brightest value
        # the photo holds (0 = all of it: RAW 2 stops above white, JPEG/TIFF white itself);
        # tone equalizer: EV per zone (ir_tone.TEQ_ZONES)
        "tone_curve": "clip", "tm_contrast": 1.0, "tm_white_ev": 0.0, "tm_preserve": 100,
        "teq": [0.0] * 7, "teq_smooth": 50, "teq_detail": 50,
        # local adjustments: [{name, on, shapes, range, invert, opacity, mask_blur, exposure, ...}]
        "local": [],
        # lens (ir_lens): lensfun profile and / or a flat field
        "lens_on": False, "lens_name": "", "lens_dist": True, "lens_tca": False, "lens_vig": True,
        "flat": "", "flat_strength": 100,
    }


def merge_params(p):
    d = default_params()
    for k, v in (p or {}).items():
        if k == "ranges" and isinstance(v, dict):
            for n, vals in v.items():
                if n in d["ranges"]:
                    d["ranges"][n].update(vals)
        elif k in d:
            d[k] = v
    return d


def wb_gains(p):
    """White-balance gains: picked neutral x temperature/tint sliders."""
    g = np.array(p.get("wb", [1, 1, 1]), np.float64)
    t = float(p.get("temp", 0)) / 100
    ti = float(p.get("tint", 0)) / 100
    g = g * np.array([2 ** (0.6 * t), 2 ** (-0.6 * ti), 2 ** (-0.6 * t)])
    return g


def build_steps(params, action_steps=(), headroom=1.0):
    """The full recipe: noise reduction, white balance/exposure (+ tone equalizer and
    tone curve), imported action steps, then the sliders. Each step: {"op": name,
    ...settings, "blend", "opacity", "enabled"}. headroom: how far above white the
    photo's values reach (RAW photos are developed with room above white, values / headroom)."""
    p = merge_params(params)
    steps = []
    if p["nr_lum"] or p["nr_color"]:
        steps.append({"op": "noise_reduction", "luminance": p["nr_lum"], "color": p["nr_color"]})
    g = wb_gains(p)
    hr = math.log2(max(float(headroom or 1.0), 1.0))
    teq = [float(x) for x in (p.get("teq") or [])][:7]
    if p.get("tone_curve", "clip") != "clip" or any(abs(x) > 1e-4 for x in teq):
        steps.append({"op": "scene", "gains": g.tolist(), "ev": float(p["exposure"]) + hr,
                      "curve": p.get("tone_curve", "clip"), "contrast": float(p.get("tm_contrast", 1.0)),
                      "white": float(max(float(headroom or 1.0), 1.0) * 2.0 ** float(p.get("tm_white_ev", 0.0))),
                      "preserve": float(p.get("tm_preserve", 100)),
                      "zones": teq if any(abs(x) > 1e-4 for x in teq) else None,
                      "smoothing": float(p.get("teq_smooth", 50)), "detail": float(p.get("teq_detail", 50))})
    elif not np.allclose(g, 1) or p["exposure"] or hr:
        st = {"op": "white_balance", "gains": g.tolist(), "ev": float(p["exposure"]) + hr}
        if hr:
            st["exact"] = True
        steps.append(st)
    if p["dehaze"]:
        steps.append({"op": "dehaze", "amount": p["dehaze"]})
    late = []                       # steps that run after the colour sliders (see lift_to_params)
    for s in action_steps or []:
        if s.get("enabled", True) and s.get("supported", True):
            (late if s.get("stage") == "after_color" else steps).append(s)
    ident = [[100, 0, 0], [0, 100, 0], [0, 0, 100]]
    if p["mono"] or p["mixer"] != ident or any(p["const"]):
        steps.append({"op": "mixer", "rows": p["mixer"], "const": p["const"], "mono": p["mono"],
                      "gray": p["gray"], "amount": p["swap_amount"]})
    if p["auto_levels"] or p.get("auto_color"):
        steps.append({"op": "auto_levels", "per_channel": True, "neutral_mid": bool(p.get("auto_color"))})
    if p["black"] or p["white"] != 255 or abs(float(p["gamma"]) - 1) > 1e-3:
        steps.append({"op": "levels", "chans": {"rgb": [p["black"], p["white"], p["gamma"], 0, 255]}})
    rngs = [(RANGE_DEFAULT[n], v["hue"], v["sat"], v["light"]) for n, v in p["ranges"].items()]
    if p["hue"] or p["saturation"] or p["lightness"] or any(r[1] or r[2] or r[3] for r in rngs):
        steps.append({"op": "hsl", "master": [p["hue"], p["saturation"], p["lightness"]],
                      "ranges": [[list(r[0]), r[1], r[2], r[3]] for r in rngs]})
    if p["vibrance"]:
        steps.append({"op": "vibrance", "vibrance": p["vibrance"], "saturation": 0})
    steps.extend(late)
    if p["shadow_tone"] or p["highlight_tone"]:
        steps.append({"op": "split_tone", "shadows": p["shadow_tone"], "highlights": p["highlight_tone"]})
    if p["brightness"] or p["contrast"]:
        steps.append({"op": "brightness_contrast", "brightness": p["brightness"], "contrast": p["contrast"]})
    if p["clarity"] or p["texture"]:
        steps.append({"op": "local_contrast", "clarity": p["clarity"], "texture": p["texture"]})
    loc = [a for a in (p.get("local") or []) if a.get("on", True)]
    if loc:
        steps.append({"op": "local", "adjustments": loc})
    if p["glow"]:
        steps.append({"op": "glow", "amount": p["glow"], "radius": p["glow_radius"]})
    if p["sharpen"]:
        steps.append({"op": "sharpen", "amount": p["sharpen"], "radius": p["sharpen_radius"],
                      "masking": p["sharpen_mask"]})
    return steps


def _plain(s):
    return (s.get("enabled", True) and s.get("supported", True) and not s.get("mask")
            and (s.get("blend") or "normal") == "normal" and float(s.get("opacity", 1.0)) >= 0.999)


def _range_name(bounds):
    for n, b in RANGE_DEFAULT.items():
        if [int(round(x)) for x in bounds] == [int(x) for x in b]:
            return n
    return None


def _slider_free(p, op):
    """The sliders for this kind of step are still neutral (so lifting can't overwrite them)."""
    d = default_params()
    if op == "mixer":
        return p["mixer"] == d["mixer"] and not p["mono"]
    if op == "auto_levels":
        return not p["auto_levels"] and not p.get("auto_color")
    if op == "levels":
        return p["black"] == 0 and p["white"] == 255 and abs(float(p["gamma"]) - 1) < 1e-6
    if op == "hsl":
        return not (p["hue"] or p["saturation"] or p["lightness"] or
                    any(any(v.values()) for v in p["ranges"].values()))
    return True


def lift_to_params(steps, params=None):
    """Move the opening steps of a look or Photoshop action that the sliders can
    show exactly (channel mixer, auto levels, levels, hue/saturation) into the
    slider settings, so the sliders show what the look does. Returns
    (params, remaining steps); the remaining steps run after the colour sliders,
    which keeps the original order. Stops at the first step the sliders can't
    represent, and only lifts each kind once, in the sliders' own order."""
    p = merge_params(params)
    steps = [dict(s) for s in steps or []]
    order = ["mixer", "auto_levels", "levels", "hsl"]
    pos, i = 0, 0
    lifted = 0
    while i < len(steps):
        s = steps[i]
        if not s.get("enabled", True) or not s.get("supported", True):
            break
        op = s.get("op")
        if op not in order or order.index(op) < pos or not _plain(s) or not _slider_free(p, op):
            break
        if op == "mixer":
            if any(s.get("const") or []) or float(s.get("amount", 100)) != 100:
                break
            p["mixer"] = [[float(x) for x in r] for r in s.get("rows")]
            p["mono"] = bool(s.get("mono"))
            if s.get("mono"):
                p["gray"] = [float(x) for x in s.get("gray", (40, 40, 20))]
        elif op == "auto_levels":
            if not s.get("per_channel", True):
                break
            p["auto_levels"] = True
            p["auto_color"] = bool(s.get("neutral_mid"))
        elif op == "levels":
            ch = s.get("chans") or {}
            if set(ch) - {"rgb"} or "rgb" not in ch or list(ch["rgb"][3:5]) != [0, 255]:
                break
            p["black"], p["white"], p["gamma"] = float(ch["rgb"][0]), float(ch["rgb"][1]), float(ch["rgb"][2])
        elif op == "hsl":
            if s.get("colorize"):
                break
            names = [(_range_name(r[0]), r) for r in s.get("ranges", [])]
            if any(n is None for n, r in names if r[1] or r[2] or r[3]):
                break
            m = s.get("master", (0, 0, 0))
            p["hue"], p["saturation"], p["lightness"] = float(m[0]), float(m[1]), float(m[2])
            for n, r in names:
                if n:
                    p["ranges"][n] = {"hue": float(r[1]), "sat": float(r[2]), "light": float(r[3])}
        pos = order.index(op) + 1
        lifted += 1
        i += 1
    rest = steps[i:]
    if lifted:
        for s in rest:
            s["stage"] = "after_color"
    return p, rest, lifted


# ---------------------------------------------------------------- IR film map
# Kodak Aerochrome / EIR recorded infrared in the red layer, visible red in the
# green layer and visible green in the blue layer. A digital IR photo can be
# mapped the same way once its "IR" and "visible" parts are separated:
#   Super Color 590nm: after white balancing the most IR-pure pixels (foliage)
#   to neutral, blue ~ IR and red - blue ~ visible red.
#   Hoya R72 / 720nm: no visible light, but sky and haze carry relatively more
#   short-wave IR, which shows as green - blue after the same white balance.
# Output: red = IR, green = a * visible, blue = b * visible + c * IR (in linear
# light). With 590 there is no visible green, so the sky (visible only) comes
# out cyan-blue instead of the film's deeper blue; b > a pushes it bluer.
EIR_DEFAULT = {"vis": 0, "ir": 2, "pct": 8.0, "lum_pct": 50.0, "a": 0.5, "b": 1.0, "c": 0.12,
               "vgain": 2.0, "damp": 0.0, "highlights": 1.0}


def _eir_args(s):
    return {k: s.get(k, v) for k, v in EIR_DEFAULT.items()}


def eir_stats(img, vis=0, ir=2, pct=8.0, lum_pct=50.0, a=0.5, b=1.0, c=0.12, vgain=2.0, damp=0.0,
              highlights=1.0):
    """Measure the IR white balance (gains that make the most IR-pure of the
    brighter pixels neutral) and the output range, on the small analysis copy."""
    img = np.asarray(img, np.float32)
    vis, ir = int(vis), int(ir)
    lum = img.mean(2)
    ok = (img.min(2) > 0.02) & (img.max(2) < 0.95)
    m = (ok & (lum >= np.percentile(lum[ok], lum_pct))) if ok.sum() > 100 else (lum > 0)
    if m.sum() < 5:                                       # (nearly) black: nothing to measure
        m = np.ones(lum.shape, bool)
    eps = 1e-4
    lv = np.log(np.maximum(img[..., vis][m], eps) / np.maximum(img[..., ir][m], eps))
    sel = lv <= np.percentile(lv, pct)
    ref = np.exp(np.log(np.maximum(img[m][sel], eps)).mean(0))
    g = ref.max() / np.maximum(ref, eps)
    g = g / g[ir]
    st = {"gains": [float(x) for x in g], "ir_hi": 1.0, "hi": 1.0}
    x, irl = _eir_linear(img, st, vis, ir)
    st["ir_hi"] = float(max(np.percentile(irl, 99), eps))
    out = _eir_map(x, irl, st, vis, ir, a, b, c, vgain, damp)
    st["hi"] = float(max(np.percentile(out, 99.5), eps))
    return st


def _eir_linear(img, st, vis, ir):
    x = np.power(np.clip(img * np.asarray(st["gains"], np.float32), 0, 1), 2.2)
    irl = x[..., ir] if vis != 1 else 0.5 * (x[..., 1] + x[..., ir])
    return x, irl


def _eir_map(x, irl, st, vis, ir, a, b, c, vgain, damp):
    v = np.clip(x[..., vis] - x[..., ir], 0, None) * float(vgain)
    if damp:
        v = v * np.clip(1 - irl / st["ir_hi"], 0, 1) ** float(damp)
    return np.stack([irl, a * v, b * v + c * irl], -1).astype(np.float32)


def op_eir(img, st, vis=0, ir=2, pct=8.0, lum_pct=50.0, a=0.5, b=1.0, c=0.12, vgain=2.0, damp=0.0,
           highlights=1.0):
    if np.asarray(img).ndim != 3 or img.shape[0] * img.shape[1] < 64:
        return _eir_np(img, st, vis, ir, pct, lum_pct, a, b, c, vgain, damp, highlights)
    # the same maths as _eir_linear / _eir_map, worked on one channel at a time
    # (2-D arrays and OpenCV: no (h, w, 3) stacking or reductions across colours)
    vis, ir = int(vis), int(ir)
    img = np.ascontiguousarray(img, np.float32)
    ch = cv2.split(img)
    gains = [float(g) for g in st["gains"]]

    def lin(k):
        return np.power(np.clip(cv2.multiply(ch[k], gains[k]), 0, 1), 2.2)
    xv, xi = lin(vis), lin(ir)
    irl = xi if vis != 1 else cv2.multiply(cv2.add(xv, xi), 0.5)
    v = cv2.multiply(np.maximum(cv2.subtract(xv, xi), 0), float(vgain))
    if damp:
        v = cv2.multiply(v, np.clip(1 - irl / st["ir_hi"], 0, 1) ** float(damp))
    k = 1.0 / float(st["hi"])
    o = [np.maximum(cv2.multiply(irl, k), 0),
         np.maximum(cv2.multiply(v, float(a) * k), 0),
         np.maximum(cv2.addWeighted(v, float(b) * k, irl, float(c) * k, 0.0), 0)]
    if highlights:
        # where the channels the map reads are clipped, visible and IR can't be told
        # apart: let those areas go pale cyan-white, as overexposed sky and snow do on film
        top = cv2.max(ch[vis], ch[ir])
        hl = np.clip(cv2.multiply(cv2.subtract(top, 0.90), 1 / 0.08), 0, 1)
        if highlights != 1.0:
            hl = cv2.multiply(hl, float(highlights))
        if hl.any():
            lvl = np.maximum(cv2.max(cv2.max(o[0], o[1]), o[2]), 0.85)
            keep = cv2.subtract(1.0, hl)
            hlv = cv2.multiply(hl, lvl)
            for i, t in enumerate((0.93, 0.98, 1.0)):
                o[i] = cv2.add(cv2.multiply(o[i], keep), cv2.multiply(hlv, t))
    return cv2.merge([np.power(np.clip(x, 0, 1), np.float32(1 / 2.2)).astype(np.float32) for x in o])


# ------------------------------------------------- Aerochrome by white balance
# The Kolari 550nm / Rob Shea method: white balance until the foliage is deep blue
# and the sky olive green, then swap red and blue (foliage crimson, sky cyan-teal)
# and take the colour cast off the clouds (Color Efex "White Neutralizer").
# A camera white balance can only shift both colours together, so on 590nm files
# the sky stays pink; here the foliage and sky colours are measured on each photo
# and a 3x3 colour matrix (like a DNG camera profile) sends both to their targets.
#   foliage: the most infrared-bright of the brighter pixels (lowest red/blue)
#   sky:     the most visible-red pixels (highest red/blue); when the photo has no
#            sky (too close to the foliage) the filter's usual sky colour is used,
#            and when it has no foliage the filter's usual foliage colour.
# AERO_F0 / AERO_OFF: foliage colour and sky-minus-foliage (log RGB) on the D90 with
# RAW white balance "LifePixel Super Color 590nm" (DSC_0791, 0813, 0824).
AERO_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
AERO_F0 = (0.62, 1.05, 1.55)
AERO_OFF = (0.82, -0.18, -0.72)
AERO_DEFAULT = {"foliage": (0.36, 0.13, 0.82), "sky": (0.70, 0.66, 0.32), "pct": 8.0, "fit": 0.15,
                "whites": 1.0, "f0": AERO_F0, "off": AERO_OFF}


def _aero_args(s):
    return {k: s.get(k, v) for k, v in AERO_DEFAULT.items()}


def _aero_norm(c):
    c = np.asarray(c, np.float64)
    return c / max(float(c @ AERO_LUMA), 1e-6)


def _ss(x, a, b):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def aero_stats(img, foliage=AERO_DEFAULT["foliage"], sky=AERO_DEFAULT["sky"], pct=8.0, fit=0.15, whites=1.0,
               f0=AERO_F0, off=AERO_OFF):
    """Measure the foliage and sky colours and fit the colour matrix, on the small
    analysis copy (so preview and export match)."""
    x = to_linear(np.clip(np.asarray(img, np.float32), 0, 1)).reshape(-1, 3).astype(np.float64)
    lum = x @ AERO_LUMA
    ok = (x.max(1) < 0.97) & (x.min(1) > 0.003)
    if ok.sum() < 200:
        ok = x.max(1) > 0
    if ok.sum() < 20:                                     # (nearly) black: nothing to measure
        ok = np.ones(len(x), bool)
    eps = 1e-5
    lv = np.log(np.maximum(x[:, 0], eps) / np.maximum(x[:, 2], eps))

    def gmean(sel):
        return _aero_norm(np.exp(np.log(np.maximum(x[sel], eps)).mean(0))) if sel.sum() else None
    b = ok & (lum >= np.percentile(lum[ok], 40))
    F = gmean(b & (lv <= np.percentile(lv[b], pct)))
    m = ok & (lum >= np.percentile(lum[ok], 15))
    S = gmean(m & (lv >= np.percentile(lv[m], 100 - pct)))
    F0 = _aero_norm(f0)
    if F is None:
        F = F0
    cf = _ss(-float(np.log(F[0] / F[2])), 0.0, 0.6)          # clearly infrared-bright foliage?
    F = _aero_norm(np.exp(cf * np.log(F) + (1 - cf) * np.log(F0)))
    Sp = _aero_norm(F * np.exp(np.asarray(off, np.float64)))
    if S is None:
        S = Sp
    cs = _ss(float(np.log(S[0] / S[2]) - np.log(F[0] / F[2])), 0.9, 1.25)   # a real sky, far from the foliage?
    S = _aero_norm(np.exp(cs * np.log(S) + (1 - cs) * np.log(Sp)))
    tF = _aero_norm(to_linear(np.clip(np.asarray(foliage, np.float32), 0, 1)))
    tS = _aero_norm(to_linear(np.clip(np.asarray(sky, np.float32), 0, 1)))
    lam = max(float(fit), 1e-3)
    D = np.diag(tF / F)                                          # white balance alone (foliage on target)
    A = np.outer(F, F) + np.outer(S, S) + lam * np.eye(3)
    M = (np.outer(tF, F) + np.outer(tS, S) + lam * D) @ np.linalg.inv(A)
    # brightness: the brighter part of the photo by lightness (deep foliage may clip a little in its
    # strongest channel, as saturated film colours do), not by the strongest channel
    y = x[ok] @ M.T
    hi = float(np.clip(np.percentile(y @ AERO_LUMA, 99.0) / 0.55, 0.25, 4.0))
    return {"M": M.tolist(), "hi": hi, "foliage_found": round(cf, 2), "sky_found": round(cs, 2)}


def op_aero(img, st, whites=1.0, **_):
    img = np.asarray(img, np.float32)
    x = to_linear(np.clip(img, 0, 1))
    M = np.asarray(st["M"], np.float32) / np.float32(st["hi"])
    y = cv2.transform(np.ascontiguousarray(x), M)
    out = to_gamma(np.clip(y, 0, 1))
    # worked on one channel at a time (2-D arrays are much quicker than (h, w, 1) broadcasting)
    o = list(cv2.split(out))
    r, g, b = cv2.split(np.ascontiguousarray(img))
    # where the photo itself is clipped the colours can't be measured: white, as on film
    top = cv2.max(cv2.max(r, g), b)
    hl = np.clip((top - 0.92) * (1 / 0.06), 0, 1)
    if hl.any():
        tgt = np.maximum(cv2.max(cv2.max(o[0], o[1]), o[2]), 0.9)
        for c in range(3):
            o[c] = o[c] + (tgt - o[c]) * hl
    if whites:
        # take the colour cast off bright, nearly neutral areas (clouds, snow): Kolari's White Neutralizer
        lm = (o[0] + o[1] + o[2]) * (1 / 3)
        sat = cv2.max(cv2.max(o[0], o[1]), o[2]) - cv2.min(cv2.min(o[0], o[1]), o[2])
        w = np.clip((lm - 0.55) * (1 / 0.25), 0, 1) * np.clip(1 - sat * (1 / 0.45), 0, 1)
        # and areas that were bright and neutral in the photo itself (clouds: visible and infrared alike;
        # foliage is far from neutral there, so it keeps its colour)
        ln = [cv2.log(np.maximum(c, 1e-4)) for c in cv2.split(x)]
        dist = cv2.max(cv2.absdiff(ln[0], ln[1]), cv2.absdiff(ln[2], ln[1]))
        im = (r + g + b) * (1 / 3)
        win = np.clip((im - 0.6) * (1 / 0.2), 0, 1) * np.clip(1 - dist * (1 / 0.3), 0, 1)
        w = np.maximum(w, win)
        if whites != 1.0:
            w *= float(whites)
        tgt = np.maximum(lm, im)
        for c in range(3):
            o[c] = o[c] + (tgt - o[c]) * w
    return cv2.merge(o).astype(np.float32, copy=False)


def step_margin(steps, full_width, scale):
    """Extra pixels a crop needs around it (for blur-based steps)."""
    import ir_retouch as R
    m = 0
    for s in steps:                    # each blur-based step needs the context of the ones before it too
        if s.get("op") == "glow":
            m += int(3 * float(s.get("radius", 0.6)) / 100 * full_width * scale) + 2
        elif s.get("op") == "scene":
            if s.get("zones"):
                import ir_tone as T
                m += T.teq_margin(full_width, scale, float(s.get("smoothing", 50)))
        elif s.get("op") == "local":
            import ir_tone as T
            m += T.local_margin(s.get("adjustments"), full_width, scale)
        elif s.get("op") == "star_reduce":
            import ir_astro as AS
            m += AS.star_margin(full_width, scale)
        elif s.get("op") == "halation":
            import ir_film as FM
            m += FM.halation_margin(full_width, scale, s.get("radius", 1.0))
        elif s.get("op") == "scnr":
            import ir_astro as AS
            m += AS.SCNR_MARGIN
        elif s.get("op") == "hsl":
            if s.get("ranges") and not s.get("colorize"):
                m += 3                 # colour ranges are read from a 5x5-smoothed copy
        else:
            m += R.detail_margin(s, full_width, scale)
    return m


def run_step(img, s, ctx, i):
    op = s.get("op")
    if op == "white_balance":
        out = op_white_balance(img, s.get("gains", (1, 1, 1)), s.get("ev", 0), bool(s.get("exact")))
    elif op == "mixer":
        out = op_mixer(img, s.get("rows"), s.get("const", (0, 0, 0)), s.get("mono", False),
                       s.get("gray", (40, 40, 20)), s.get("gray_const", 0), s.get("amount", 100))
    elif op == "hsl":
        out = op_hsl(img, s.get("master", (0, 0, 0)),
                     [(tuple(r[0]), r[1], r[2], r[3]) for r in s.get("ranges", [])],
                     tuple(s["colorize"]) if s.get("colorize") else None)
    elif op == "levels":
        out = op_levels(img, s.get("chans", {}))
    elif op == "curves":
        out = op_curves(img, s.get("chans", {}))
    elif op == "brightness_contrast":
        out = op_brightness_contrast(img, s.get("brightness", 0), s.get("contrast", 0))
    elif op == "exposure":
        out = op_exposure(img, s.get("ev", 0), s.get("offset", 0), s.get("gamma", 1))
    elif op == "invert":
        out = op_invert(img)
    elif op == "desaturate":
        out = op_desaturate(img)
    elif op == "vibrance":
        out = op_vibrance(img, s.get("vibrance", 0), s.get("saturation", 0))
    elif op == "color_balance":
        out = op_color_balance(img, s.get("shadows", (0, 0, 0)), s.get("midtones", (0, 0, 0)),
                               s.get("highlights", (0, 0, 0)), s.get("preserve", True))
    elif op == "selective_color":
        out = op_selective_color(img, s.get("adjust", {}), s.get("relative", True))
    elif op == "split_tone":
        out = op_split_tone(img, s.get("shadows", 0), s.get("highlights", 0))
    elif op == "auto_levels":
        stats = ctx.setdefault("stats", {})
        if ctx.get("measure") or i not in stats:
            stats[i] = auto_levels_stats(img, s.get("clip", 0.001), s.get("per_channel", True),
                                         s.get("neutral_mid", False))
        out = op_auto_levels(img, stats[i])
    elif op == "black_white":
        out = op_black_white(img, s.get("weights"), s.get("tint"))
    elif op == "eir":
        stats = ctx.setdefault("stats", {})
        if ctx.get("measure") or i not in stats:
            stats[i] = eir_stats(img, **_eir_args(s))
        out = op_eir(img, stats[i], **_eir_args(s))
    elif op in ("astro_bg", "astro_stretch", "star_reduce", "nb_extract"):
        import ir_astro as AS
        stats = ctx.setdefault("stats", {})
        fw, sc = ctx.get("full_width", img.shape[1]), ctx.get("scale", 1.0)
        if ctx.get("measure") or i not in stats:
            if op == "astro_bg":
                stats[i] = AS.bg_stats(img, s.get("degree", 2), s.get("grid", 24), s.get("gradient", True),
                                       s.get("neutral", True), s.get("star_color", True))
            elif op == "astro_stretch":
                stats[i] = AS.stretch_stats(img, s.get("target", 0.12), s.get("black", 2.8))
            elif op == "star_reduce":
                stats[i] = AS.stars_stats(img, fw, sc)
            else:
                stats[i] = AS.nb_stats(img, s.get("mode", "hoo"))
        if op == "astro_bg":
            out = AS.op_bg(img, stats[i], ctx)
        elif op == "astro_stretch":
            out = AS.op_stretch(img, stats[i])
        elif op == "star_reduce":
            out = AS.op_stars(img, stats[i], fw, sc, s.get("amount", 0.6))
        else:
            out = AS.op_nb(img, stats[i], s.get("mode", "hoo"))
    elif op == "hue_map":
        import ir_film as FM
        out = FM.op_hue_map(img, s.get("points", []), s.get("strength", 1.0))
    elif op == "grain":
        import ir_film as FM
        out = FM.op_grain(img, ctx, s.get("amount", 0.25), s.get("size", 1.0), s.get("color", 0.25))
    elif op == "halation":
        import ir_film as FM
        out = FM.op_halation(img, ctx.get("full_width", img.shape[1]), ctx.get("scale", 1.0), s.get("amount", 0.5),
                             s.get("radius", 1.0), s.get("threshold", 0.75), s.get("tint", (1.0, 0.32, 0.12)))
    elif op == "ndvi":
        import ir_ndvi as NV
        a = {k: s.get(k, v) for k, v in (("mode", "blue"), ("ir_in_blue", 0.0))}
        stats = ctx.setdefault("stats", {})
        if ctx.get("measure") or i not in stats:
            stats[i] = NV.stats(img, a["mode"], a["ir_in_blue"], s.get("auto", True), s.get("lo", -0.2),
                                s.get("hi", 0.9))
        out = NV.op_ndvi(img, stats[i], a["mode"], a["ir_in_blue"], s.get("scale", "classic"),
                         s.get("overlay", 0.0))
    elif op == "scnr":
        import ir_astro as AS
        out = AS.op_scnr(img, s.get("amount", 1.0))
    elif op == "nb_palette":
        import ir_astro as AS
        out = AS.op_palette(img, s.get("palette", "foraxx"))
    elif op == "aero":
        stats = ctx.setdefault("stats", {})
        if ctx.get("measure") or i not in stats:
            stats[i] = aero_stats(img, **_aero_args(s))
        out = op_aero(img, stats[i], **_aero_args(s))
    elif op == "glow":
        r = float(s.get("radius", 0.6)) / 100 * ctx.get("full_width", img.shape[1]) * ctx.get("scale", 1.0)
        out = op_glow(img, s.get("amount", 0), r)
    elif op == "scene":
        import ir_tone as T
        out = T.op_scene(img, s.get("gains", (1, 1, 1)), s.get("ev", 0), s.get("curve", "clip"),
                         s.get("contrast", 1.0), s.get("white", 2.0), s.get("preserve", 100), s.get("zones"),
                         s.get("smoothing", 50), s.get("detail", 50), ctx.get("full_width", img.shape[1]),
                         ctx.get("scale", 1.0))
    elif op == "local":
        import ir_tone as T
        import ir_retouch as R
        stats = ctx.setdefault("stats", {})
        if ctx.get("measure") or i not in stats:
            need = any(a.get("dehaze") for a in s.get("adjustments") or [])
            stats[i] = R.dehaze_stats(img) if need else [0.8, 0.8, 0.8]
        out = T.op_local(img, s.get("adjustments"), dict(ctx, airlight=stats[i]))
    elif op in ("noise_reduction", "sharpen", "local_contrast", "dehaze"):
        import ir_retouch as R
        sc, fw = ctx.get("scale", 1.0), ctx.get("full_width", img.shape[1])
        if op == "noise_reduction":
            out = R.op_noise_reduction(img, s.get("luminance", 0), s.get("color", 0), sc, ctx.get("nlf"))
        elif op == "sharpen":
            out = R.op_sharpen(img, s.get("amount", 0), s.get("radius", 1.0), s.get("masking", 0), sc)
        elif op == "local_contrast":
            out = R.op_local_contrast(img, s.get("clarity", 0), s.get("texture", 0), fw, sc)
        else:
            stats = ctx.setdefault("stats", {})
            if ctx.get("measure") or i not in stats:
                stats[i] = R.dehaze_stats(img)
            out = R.op_dehaze(img, s.get("amount", 0), stats[i], fw, sc)
    else:
        return img
    mode, opac = s.get("blend", "normal"), float(s.get("opacity", 1.0))
    if (mode and mode != "normal") or opac < 1.0:
        out = _clip(blend(img, out, mode, opac).astype(np.float32))
    m = s.get("mask")
    if m:                                     # only where the channel mask is bright
        k = luminosity_mask(img, m.get("channel", "r"), m.get("power", 1), m.get("invert", False))[..., None]
        out = (img + (out - img) * k).astype(np.float32)
    return out


_POINTWISE = {"white_balance", "levels", "curves", "brightness_contrast", "exposure", "invert", "auto_levels"}
_TN = 16384
_RAMP = np.repeat(np.linspace(0, 1, _TN, dtype=np.float32)[:, None, None], 3, axis=2)


def _is_pointwise(s, ctx, i):
    if s.get("op") not in _POINTWISE:
        return False
    if (s.get("blend") or "normal") != "normal" or float(s.get("opacity", 1.0)) < 1.0 or s.get("mask"):
        return False
    if s.get("op") == "auto_levels" and (ctx.get("measure") or i not in ctx.get("stats", {})):
        return False
    return True


def _apply_tables(img, group, ctx):
    """Several per-channel tone steps folded into one lookup table per channel."""
    ramp = _RAMP
    for i, s in group:
        ramp = run_step(ramp, s, ctx, i)
    return _lookup3(img, np.ascontiguousarray(ramp[:, 0, :].T))      # (3, N)


def _lookup3(img, tab):
    """Per-channel lookup: tab is (3, N) float32 over 0..1 (values outside take the end
    entries). One OpenCV remap does all three channels: the photo is read as one wide
    grey image, x = the value's place in the table and y = which channel's table row;
    each value takes its nearest entry (as the steps themselves use 16384-entry tables)."""
    _TN = tab.shape[1]
    h, w = img.shape[:2]
    if h * w < 64:
        idx = np.clip(img * (_TN - 1) + 0.5, 0, _TN - 1).astype(np.uint16)
        return np.stack([tab[c][idx[..., c]] for c in range(3)], -1).astype(np.float32)
    mx = cv2.multiply(np.ascontiguousarray(img, np.float32).reshape(h, w * 3), float(_TN - 1))
    out = cv2.remap(tab, mx, _row_map(h, w), cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(h, w, 3)


_ROWMAPS = {}


def _row_map(h, w):
    """(h, w*3) float map of 0, 1, 2, 0, 1, 2... (the channel of each value), cached."""
    m = _ROWMAPS.get((h, w))
    if m is None:
        m = np.ascontiguousarray(np.broadcast_to(np.arange(3, dtype=np.float32), (h, w, 3)).reshape(h, w * 3))
        if h * w <= 3_000_000:                    # previews: kept (big bands are rarely the same size twice)
            if len(_ROWMAPS) > 4:
                _ROWMAPS.clear()
            _ROWMAPS[(h, w)] = m
    return m


def run_steps(img, steps, ctx, lo=0, hi=None):
    """Apply steps[lo:hi] (default all) to img; steps keep their real positions
    (automatic steps look up their measured values by position)."""
    import ir_retouch as R
    with R.grid_origin(ctx.get("origin")):
        out = np.ascontiguousarray(img, np.float32)
        group = []
        for i in range(lo, len(steps) if hi is None else hi):
            s = steps[i]
            if _is_pointwise(s, ctx, i):
                group.append((i, s))
                continue
            if group:
                out = _apply_tables(out, group, ctx) if len(group) > 1 or out.size > 3 * _TN else \
                    run_step(out, group[0][1], ctx, group[0][0])
                group = []
            out = run_step(out, s, ctx, i)
        if group:
            out = _apply_tables(out, group, ctx)
        return out


def measure(steps, analysis_img, full_width, extra=None):
    """Run the recipe on a small copy of the whole photo to fix the values of
    automatic steps (Auto Levels, dehaze, masks' haze colour), so preview and export
    match. Only the steps up to the last automatic one are run. extra: more context
    (where masks sit on the photo: mask_context()), returned with the result."""
    ctx = dict(extra or {})
    ctx.update(stats={}, measure=True, full_width=full_width, origin=(0, 0),
               scale=analysis_img.shape[1] / max(full_width, 1))
    last = max((i for i, s in enumerate(steps) if s.get("op") in AUTO_OPS), default=-1)
    if last >= 0:
        run_steps(analysis_img, steps[:last + 1], ctx)
    ctx.pop("measure", None)
    ctx.pop("origin", None)
    return ctx


AUTO_OPS = ("auto_levels", "eir", "aero", "astro_bg", "astro_stretch", "star_reduce", "nb_extract", "ndvi",
            "dehaze", "local")      # steps whose values are measured on the whole photo
RENDER_WORKERS = max(1, min(4, (os.cpu_count() or 2) - 1))   # strips coloured at once (memory: ~0.5 GB each)


BAND_PIXELS = 14_000_000           # pixels worked on at once per band (~65 bytes each while a step runs)


def render_full(src_u, steps, ctx, rows=None, progress=None, workers=None):
    """Apply the recipe to the whole full-resolution photo, one step at a time. Each
    step is split into bands that only need that step's own margin (several bands at
    once on multi-core computers); every band is worked out exactly as on the whole
    photo, so the result doesn't depend on the bands. Per-pixel steps in a row run as
    one lookup table, as in run_steps. rows: most rows per band (default from BAND_PIXELS)."""
    h, w = src_u.shape[:2]
    c = dict(ctx, scale=1.0, full_width=w, origin=(0, 0))
    return _run_banded(to_float(src_u), steps, c, 0, len(steps), rows, progress, workers)


PREVIEW_BANDS_FROM = 600_000       # pixels: smaller views aren't worth splitting
PREVIEW_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 1))   # a screen-sized view needs little memory


def run_steps_banded(img, steps, ctx, lo=0, hi=None, workers=None):
    """run_steps on several cores: each step in horizontal bands (with the step's
    margin), as render_full does. ctx: as for run_steps (scale, full_width, origin of
    img on the scaled photo). Small images, or one core, just use run_steps."""
    hi = len(steps) if hi is None else hi
    workers = PREVIEW_WORKERS if workers is None else max(1, workers)
    if workers < 2 or img.shape[0] * img.shape[1] < PREVIEW_BANDS_FROM or img.shape[0] < 512 or hi <= lo:
        return run_steps(img, steps, ctx, lo, hi)
    c = dict(ctx)
    c.setdefault("origin", (0, 0))
    return _run_banded(np.ascontiguousarray(img, np.float32), steps, c, lo, hi, None, None, workers)


def _run_banded(cur, steps, c, lo_all, hi_all, rows, progress, workers):
    h, w = cur.shape[:2]
    full_w = c.get("full_width", w)
    scale = c.get("scale", 1.0)
    ox, oy = c.get("origin") or (0, 0)
    stats = c.setdefault("stats", {})
    workers = RENDER_WORKERS if workers is None else max(1, workers)
    cap = max(64, int(rows) if rows else BAND_PIXELS // max(w, 1))
    units = []                         # (lo, hi): a run of per-pixel steps, or one step
    i, n = lo_all, hi_all
    while i < n:
        j = i + 1
        if _is_pointwise(steps[i], c, i):
            while j < n and _is_pointwise(steps[j], c, j):
                j += 1
        units.append((i, j))
        i = j
    if not units:
        return cur
    pool = None
    if workers > 1 and h >= 512:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(workers, thread_name_prefix="render")
    try:
        for k, (lo, hi) in enumerate(units):
            s0 = steps[lo]
            # an automatic step not measured yet measures on what it's given: give it the whole photo
            whole = any(steps[t].get("op") in AUTO_OPS and t not in stats for t in range(lo, hi))
            m = 0 if hi - lo > 1 or _is_pointwise(s0, c, lo) else step_margin([s0], full_w, scale)
            if whole:
                bands = [(0, h)]
            else:
                nb = 1                         # fewest bands that fit (edge bands have a margin on one side)
                while nb < h // 32 and -(-h // nb) + m * min(2, nb - 1) > cap:
                    nb += 1
                if pool is not None and nb < workers and h // workers >= max(256, m):
                    nb = workers
                step_rows = -(-h // nb)
                bands = [(y0, min(h, y0 + step_rows)) for y0 in range(0, h, step_rows)]
            if len(bands) == 1:
                cur = run_steps(cur, steps, c, lo, hi)
                if progress:
                    progress((k + 1) / len(units))
                continue
            nxt = np.empty((h, w, 3), np.float32)

            def band(b, lo=lo, hi=hi, m=m, src=cur, dst=nxt):
                y0, y1 = b
                a0, a1 = max(0, y0 - m), min(h, y1 + m)
                part = run_steps(src[a0:a1], steps, dict(c, origin=(ox, oy + a0)), lo, hi)
                dst[y0:y1] = part[y0 - a0:y1 - a0]
                return y1 - y0

            done = 0
            results = map(band, bands) if pool is None else pool.map(band, bands)
            for r in results:
                done += r
                if progress:
                    progress((k + done / h) / len(units))
            cur = nxt
    finally:
        if pool is not None:
            pool.shutdown()
    return cur


def save_result(path, img, src_path=None, quality=95):
    """Save as 16-bit TIFF/PNG or 8-bit JPEG; copy EXIF from the source if exiftool exists."""
    path = Path(path)
    ext = path.suffix.lower()
    # written under a temporary name and renamed when complete, so an interrupted
    # save never leaves a half-written photo under the real name
    tmp = path.with_name(path.stem + ".part" + path.suffix)
    if ext in (".tif", ".tiff"):
        import ir_tiff                              # Deflate on several threads: smaller and quicker
        data = to_u16(img)
        try:
            ir_tiff.write_rgb16(tmp, data)
            ok = True
        except OSError:
            ok = False
    elif ext == ".png":
        data = to_u16(img)
        ok = cv2.imwrite(str(tmp), cv2.cvtColor(data, cv2.COLOR_RGB2BGR))
    else:
        if img.dtype == np.uint16:
            data = ((img.astype(np.uint32) + 128) // 257).astype(np.uint8)
        else:
            data = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        ok = cv2.imwrite(str(tmp), cv2.cvtColor(data, cv2.COLOR_RGB2BGR),
                         [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise IOError(f"could not write {path}")
    os.replace(tmp, path)
    if src_path:
        try:
            import ir_hotpixel_fix as H
            H.copy_metadata(src_path, path)
        except Exception:
            pass
    return path


def pick_neutral(img_f, x, y, r=3):
    """White-balance gains that make the area around (x, y) neutral grey."""
    h, w = img_f.shape[:2]
    a = img_f[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)].reshape(-1, 3)
    lin = to_linear(np.clip(a, 0, 1)).mean(0).astype(np.float64)
    lin = np.maximum(lin, 1e-4)
    g = lin.mean() / lin
    return (g / g[1]).tolist()          # keep green at 1 so brightness stays similar


# ================================================================== presets
SWAP_RB = [[0, 0, 100], [0, 100, 0], [100, 0, 0]]


def _rng(**kw):
    r = {n: {"hue": 0, "sat": 0, "light": 0} for n in RANGES}
    for n, v in kw.items():
        r[n].update(v)
    return r


SWAP_STEP = {"op": "mixer", "rows": SWAP_RB, "label": "Channel Mixer: red/blue swap"}
AUTO_STEP = {"op": "auto_levels", "per_channel": True, "label": "Auto Levels"}
IDENTITY_CURVE = {"rgb": [(0, 0), (255, 255)]}


def _steps(*steps):
    return [dict(st) for st in steps]


# "filters": which filters a look suits (full, 550, 590, 665, 720, uv, vis, irchrome, candy, ha, dual,
# blueir, redir, any); the Develop
# tab will use it to list the right looks first.
BUILTIN_PRESETS = [
    {"name": "Original (no changes)", "params": {}, "filters": ["any"]},
    {"name": "Red/blue swap + auto levels (LifePixel, Kolari)", "filters": ["550", "590", "665", "720", "full"],
     "about": "The standard false-colour swap: red output = 100% blue, blue output = 100% red, then Auto Levels.",
     "params": {"mixer": SWAP_RB, "auto_levels": True}},
    {"name": "Blue sky, gold foliage - Super Color 590nm (LifePixel)", "filters": ["590"],
     "about": "LifePixel's 'simple adjustment to Super Color': swap, then Cyans hue towards blue and Reds hue "
              "towards yellow. LifePixel gives no amounts - these are starting values.",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Cyans={"hue": 25, "sat": 15}, Reds={"hue": 20, "sat": 10})}},
    {"name": "Aerochrome-style (LifePixel)", "filters": ["590", "full"],
     "about": "LifePixel's Aerochrome emulation from Super Color: swap, master hue slightly right (blue sky), "
              "yellow foliage pushed to red. Amounts are starting values.",
     "params": {"mixer": SWAP_RB, "auto_levels": True, "hue": 8,
                "ranges": _rng(Yellows={"hue": -45, "sat": 30}, Reds={"hue": -10, "sat": 25},
                               Cyans={"hue": 15})}},
    {"name": "Aerochrome-style, deeper reds (LifePixel + Selective Color)", "filters": ["590", "full"],
     "about": "The Aerochrome look plus LifePixel's optional Selective Color pass on the Red and Blue ranges "
              "(deeper magenta-red foliage, cleaner blue sky). LifePixel gives no amounts - these are starting values.",
     "params": {},
     "steps": _steps(SWAP_STEP, AUTO_STEP,
                     {"op": "hsl", "master": [8, 0, 0], "label": "Hue/Saturation: foliage to red, sky to blue",
                      "ranges": [[list(RANGE_DEFAULT["Yellows"]), -45, 30, 0], [list(RANGE_DEFAULT["Reds"]), -10, 25, 0],
                                 [list(RANGE_DEFAULT["Cyans"]), 15, 0, 0]]},
                     {"op": "selective_color", "label": "Selective Color",
                      "adjust": {"Reds": [-40, 15, -10, 0], "Blues": [20, -10, -25, 0]}})},
    {"name": "Aerochrome by white balance, crimson - 550nm / 590nm (Kolari, Rob Shea)", "filters": ["550", "590"],
     "about": "The Kolari 550nm (Tiffen Orange 21) method with Rob Shea-style white balance: foliage to deep "
              "blue and sky to olive green, then the red/blue swap - crimson foliage, cyan-teal sky, white "
              "clouds. The foliage and sky colours are measured on each photo and a colour matrix puts both "
              "on target (a white balance alone leaves the sky pink on 590nm files). Photos without sky or "
              "foliage use the filter's usual colours. Best from a RAW with RAW white balance "
              "'LifePixel Super Color 590nm'.",
     "params": {}, "steps": _steps({"op": "aero", "label": "Aerochrome white balance"}, SWAP_STEP)},
    {"name": "Aerochrome by white balance, magenta - 550nm / 590nm", "filters": ["550", "590"],
     "about": "As the crimson version, with pinker-magenta foliage (foliage target more violet before the swap).",
     "params": {}, "steps": _steps({"op": "aero", "label": "Aerochrome white balance (magenta)",
                                    "foliage": [0.46, 0.12, 0.80]}, SWAP_STEP)},
    {"name": "Aerochrome by white balance, blue sky - 550nm / 590nm", "filters": ["550", "590"],
     "about": "As the crimson version, with the sky going to a deeper blue instead of cyan-teal (sky target "
              "more orange before the swap).",
     "params": {}, "steps": _steps({"op": "aero", "label": "Aerochrome white balance (blue sky)",
                                    "sky": [0.80, 0.52, 0.28]}, SWAP_STEP)},
    {"name": "Film - LomoChrome Purple (ISO 100, shiny purple)", "filters": ["any"],
     "about": "Lomography's colour-shifting negative film, for normal (visible light) photos: blue becomes "
              "green, green becomes purple, yellow becomes pink, pink turns yellow-orange, while reds and skin "
              "stay natural. Rated at ISO 100 the greens come out a shiny, lighter purple.",
     "params": {}, "steps": _steps(
        {"op": "hue_map", "label": "LomoChrome Purple colours",
         "points": [[0, 0, 1.0, 1.0], [22, 20, 1.0, 1.0], [40, 8, 1.1, 1.0], [60, 330, 1.2, 1.05], [90, 305, 1.1, 1.0],
                    [120, 285, 1.15, 1.08], [180, 160, 1.1, 1.0], [220, 135, 0.9, 1.05], [270, 95, 0.8, 1.0],
                    [330, 45, 1.1, 1.0]]},
        {"op": "curves", "label": "Film curve", "chans": {"rgb": [(0, 14), (64, 66), (128, 132), (192, 198), (255, 250)]}},
        {"op": "color_balance", "label": "Purple shadows", "shadows": [4, -10, 8]},
        {"op": "grain", "label": "Grain", "amount": 0.3})},
    {"name": "Film - LomoChrome Purple (ISO 400, indigo greens)", "filters": ["any"],
     "about": "LomoChrome Purple rated at ISO 400: greens shift into a darker indigo, more contrast and grain.",
     "params": {}, "steps": _steps(
        {"op": "hue_map", "label": "LomoChrome Purple colours (ISO 400)",
         "points": [[0, 0, 1.05, 1.0], [22, 20, 1.0, 1.0], [40, 6, 1.1, 0.95], [60, 325, 1.15, 1.0], [90, 290, 1.1, 0.9],
                    [120, 262, 1.2, 0.78], [180, 165, 1.1, 0.95], [220, 140, 0.95, 1.0], [270, 100, 0.8, 0.95],
                    [330, 45, 1.1, 1.0]]},
        {"op": "curves", "label": "Film curve", "chans": {"rgb": [(0, 6), (64, 56), (128, 128), (192, 202), (255, 252)]}},
        {"op": "color_balance", "label": "Purple shadows", "shadows": [6, -12, 12]},
        {"op": "grain", "label": "Grain", "amount": 0.4})},
    {"name": "Film - LomoChrome Turquoise", "filters": ["any"],
     "about": "Lomography's turquoise colour-shifting film: red and orange become blue, pink becomes purple, "
              "yellow becomes turquoise, green deep emerald, blue sky golden, purple brown.",
     "params": {}, "steps": _steps(
        {"op": "hue_map", "label": "LomoChrome Turquoise colours",
         "points": [[0, 220, 1.1, 1.0], [30, 210, 1.05, 1.0], [60, 175, 1.1, 1.05], [120, 140, 1.05, 0.75],
                    [180, 95, 0.8, 1.0], [220, 40, 1.1, 1.05], [280, 30, 0.6, 0.85], [330, 275, 1.0, 1.0]]},
        {"op": "curves", "label": "Film curve", "chans": {"rgb": [(0, 10), (64, 60), (128, 130), (192, 200), (255, 250)]}},
        {"op": "color_balance", "label": "Teal shadows", "shadows": [-10, 0, 12]},
        {"op": "grain", "label": "Grain", "amount": 0.35})},
    {"name": "Film - LomoChrome Metropolis", "filters": ["any"],
     "about": "Lomography Metropolis: high contrast with a muted palette ('colour film noir'), reds keep some "
              "punch, cool shadows, gritty grain.",
     "params": {}, "steps": _steps(
        {"op": "vibrance", "label": "Muted colours", "vibrance": 0, "saturation": -50},
        {"op": "hsl", "label": "Reds keep their punch", "master": [0, 0, 0],
         "ranges": [[list(RANGE_DEFAULT["Reds"]), 0, 35, 0]]},
        {"op": "curves", "label": "High-contrast curve", "chans": {"rgb": [(0, 4), (64, 46), (128, 128), (192, 212), (255, 252)]}},
        {"op": "color_balance", "label": "Cool shadows", "shadows": [-8, 0, 8], "highlights": [3, 0, -3]},
        {"op": "grain", "label": "Grain", "amount": 0.45})},
    {"name": "Film - Kodak Portra 400", "filters": ["any"],
     "about": "Portra's soft, warm, pastel colour negative look: gentle contrast with lifted blacks and "
              "rolled-off highlights, flattering skin, muted yellow-leaning greens, fine grain.",
     "params": {}, "steps": _steps(
        {"op": "curves", "label": "Soft film curve", "chans": {"rgb": [(0, 16), (64, 72), (128, 134), (192, 194), (255, 246)]}},
        {"op": "color_balance", "label": "Warm midtones", "midtones": [5, 0, -7], "shadows": [0, 0, 3]},
        {"op": "hsl", "label": "Muted greens and blues", "master": [0, 0, 0],
         "ranges": [[list(RANGE_DEFAULT["Greens"]), -8, -18, 0], [list(RANGE_DEFAULT["Blues"]), 0, -12, 0],
                    [list(RANGE_DEFAULT["Reds"]), 3, -6, 0]]},
        {"op": "grain", "label": "Grain", "amount": 0.2})},
    {"name": "Film - Kodak Ektar 100", "filters": ["any"],
     "about": "Ektar: the most vivid Kodak colour negative - punchy reds, deep blue skies, crisp contrast, "
              "almost no grain.",
     "params": {}, "steps": _steps(
        {"op": "curves", "label": "Contrast", "chans": {"rgb": [(0, 4), (64, 56), (128, 130), (192, 204), (255, 254)]}},
        {"op": "vibrance", "label": "Vivid", "vibrance": 15, "saturation": 10},
        {"op": "hsl", "label": "Reds and blues", "master": [0, 0, 0],
         "ranges": [[list(RANGE_DEFAULT["Reds"]), 0, 15, 0], [list(RANGE_DEFAULT["Blues"]), 5, 15, -5]]},
        {"op": "grain", "label": "Grain", "amount": 0.1})},
    {"name": "Film - Kodak Gold 200", "filters": ["any"],
     "about": "Kodak Gold's warm, golden consumer-film colours: yellow-warm midtones and highlights, "
              "saturated warm tones, slightly lifted blacks, visible grain.",
     "params": {}, "steps": _steps(
        {"op": "curves", "label": "Film curve", "chans": {"rgb": [(0, 12), (64, 68), (128, 134), (192, 198), (255, 250)]}},
        {"op": "color_balance", "label": "Golden warmth", "midtones": [8, 0, -12], "highlights": [4, 0, -10]},
        {"op": "vibrance", "label": "Saturation", "vibrance": 5, "saturation": 8},
        {"op": "hsl", "label": "Yellow-green foliage", "master": [0, 0, 0],
         "ranges": [[list(RANGE_DEFAULT["Greens"]), -10, -5, 0]]},
        {"op": "grain", "label": "Grain", "amount": 0.3})},
    {"name": "Film - Fuji Velvia 50", "filters": ["any"],
     "about": "Velvia slide film: very saturated, deep greens and blues, strong contrast and dense shadows - "
              "the classic landscape film.",
     "params": {}, "steps": _steps(
        {"op": "curves", "label": "Slide-film contrast", "chans": {"rgb": [(0, 0), (64, 50), (128, 128), (192, 208), (255, 255)]}},
        {"op": "vibrance", "label": "Saturation", "vibrance": 10, "saturation": 25},
        {"op": "hsl", "label": "Greens and blues", "master": [0, 0, 0],
         "ranges": [[list(RANGE_DEFAULT["Greens"]), 5, 20, 0], [list(RANGE_DEFAULT["Blues"]), 0, 20, -5],
                    [list(RANGE_DEFAULT["Reds"]), 0, 10, 0]]},
        {"op": "color_balance", "label": "Magenta shadows", "shadows": [0, -5, 3]},
        {"op": "grain", "label": "Grain", "amount": 0.08})},
    {"name": "Film - CineStill 800T", "filters": ["any"],
     "about": "CineStill 800T, tungsten-balanced cinema film: cool blue-teal colours (warm only under "
              "tungsten light), lifted blacks, and its trademark red-orange halation glow around bright "
              "lights. Best on night and city-light photos.",
     "params": {}, "steps": _steps(
        {"op": "color_balance", "label": "Tungsten balance", "midtones": [-6, 0, 14], "shadows": [-10, 0, 8]},
        {"op": "curves", "label": "Film curve", "chans": {"rgb": [(0, 14), (64, 66), (128, 130), (192, 196), (255, 250)]}},
        {"op": "halation", "label": "Halation", "amount": 0.6},
        {"op": "grain", "label": "Grain", "amount": 0.45})},
    {"name": "Film - Ilford HP5 Plus 400 (black and white)", "filters": ["any"],
     "about": "Ilford HP5 Plus: classic panchromatic black and white with medium contrast and visible grain.",
     "params": {}, "steps": _steps(
        {"op": "black_white", "label": "Black and white (panchromatic)"},
        {"op": "curves", "label": "Film curve", "chans": {"rgb": [(0, 8), (64, 60), (128, 130), (192, 200), (255, 250)]}},
        {"op": "grain", "label": "Grain", "amount": 0.5, "color": 0})},
    {"name": "Film - Kodak Tri-X 400 (black and white)", "filters": ["any"],
     "about": "Kodak Tri-X: punchy, gritty black and white - deeper blacks, bright highlights, strong grain.",
     "params": {}, "steps": _steps(
        {"op": "black_white", "label": "Black and white", "weights": {"Reds": 50, "Yellows": 70, "Greens": 50,
                                                                      "Cyans": 50, "Blues": 25, "Magentas": 60}},
        {"op": "curves", "label": "Contrasty curve", "chans": {"rgb": [(0, 0), (64, 44), (128, 128), (192, 214), (255, 255)]}},
        {"op": "grain", "label": "Grain", "amount": 0.65, "size": 1.3, "color": 0})},
    {"name": "Soft pink foliage - 550nm to 665nm (like Kolari's Soft Pink LUT)", "filters": ["550", "590", "665"],
     "about": "Red/blue swap and auto levels, then the yellow-orange foliage turned candy pink; the sky stays "
              "pale blue-turquoise. Tuned on Super Color 590nm photos.",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Yellows={"hue": -60, "sat": 25}, Reds={"hue": -25, "sat": 25}, Magentas={"sat": 15})}},
    {"name": "Deep pink foliage - 550nm to 665nm (like Kolari's Deep Pink LUT)", "filters": ["550", "590", "665"],
     "about": "As Soft pink, denser and more saturated pink, a little more colour in the sky.",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Yellows={"hue": -75, "sat": 35}, Reds={"hue": -35, "sat": 35}, Magentas={"sat": 25},
                               Cyans={"sat": 15})}},
    {"name": "Deep gold foliage - 550nm to 665nm (like Kolari's Deep Gold LUT)", "filters": ["550", "590", "665"],
     "about": "Red/blue swap and auto levels, then the foliage pushed to a rich gold.",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Yellows={"hue": -6, "sat": 55}, Reds={"hue": 18, "sat": 35}, Blues={"sat": 10})}},
    {"name": "IR Chrome - soft red (Kolari IR Chrome filter)", "filters": ["irchrome"],
     "about": "For Kolari's IR Chrome filter (Aerochrome colours straight out of the camera after a grey-card "
              "custom white balance - no swap). Like Kolari's Soft IR Chrome LUT: the orange the filter gives "
              "vegetation moved back to bright red, other colours left alone. Starting values - not yet "
              "checked on IR Chrome photos.",
     "params": {"ranges": _rng(Yellows={"hue": -30, "sat": 10}, Reds={"hue": -8, "sat": 15})}},
    {"name": "IR Chrome - deep red (Kolari IR Chrome filter)", "filters": ["irchrome"],
     "about": "As Soft red, with more intense, saturated reds (like Kolari's Deep IR Chrome LUT).",
     "params": {"saturation": 8, "ranges": _rng(Yellows={"hue": -40, "sat": 30}, Reds={"hue": -12, "sat": 35},
                                                Magentas={"sat": 10})}},
    {"name": "Candy Chrome - pink foliage, turquoise sky (Kolari Candy Chrome)", "filters": ["candy"],
     "about": "For Kolari's Candy Chrome filter after a grey-card custom white balance: the red/blue swap "
              "gives pink foliage and turquoise skies and water (Kolari); auto levels and a little extra "
              "saturation - varied reds, fuchsia and pinks, like the CandyChrome Original LUT. Starting values "
              "- not yet checked on Candy Chrome photos.",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Reds={"sat": 10}, Magentas={"sat": 10}, Cyans={"sat": 15})}},
    {"name": "Candy Chrome - deep pink (Kolari Candy Chrome)", "filters": ["candy"],
     "about": "Candy Chrome with denser, more saturated pinks (like Kolari's CandyChrome Pink deep LUT).",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Reds={"hue": -15, "sat": 30}, Magentas={"sat": 30}, Yellows={"hue": -40, "sat": 20},
                               Cyans={"sat": 20})}},
    {"name": "Candy Chrome - yellow foliage (Kolari Candy Chrome)", "filters": ["candy"],
     "about": "Candy Chrome with the pink foliage turned yellow-gold (like Kolari's CandyChrome Yellow LUT).",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Reds={"hue": 40, "sat": 25}, Magentas={"hue": 70, "sat": 15}, Yellows={"sat": 30})}},
    {"name": "NDVI plant health - brown to green (Blue + IR filter)", "filters": ["blueir"],
     "about": "Plant health map from one photo through a blue + infrared filter (Kolari NDVI Blue IR, LifePixel "
              "Super Blue, Public Lab Infragram): NDVI = (NIR - blue) / (NIR + blue). Healthy leaves dark "
              "green, stressed or sparse plants yellow, soil and wood brown, water blue-grey. The colours "
              "span this photo's own range (best for seeing differences within one scene). White balance on "
              "a grey card or white paper first.",
     "params": {}, "steps": _steps({"op": "ndvi", "label": "NDVI", "scale": "classic"})},
    {"name": "NDVI plant health - Fastie colours (Blue + IR filter)", "filters": ["blueir"],
     "about": "The same NDVI with Public Lab's Infragram 'Fastie' scale: non-plants grey to white, plants "
              "blue to green to yellow to red as they get healthier. Fixed range -0.2 to 0.9, so photos can "
              "be compared.",
     "params": {}, "steps": _steps({"op": "ndvi", "label": "NDVI (Fastie)", "scale": "fastie", "auto": False,
                                    "lo": -0.2, "hi": 0.9})},
    {"name": "NDVI plant health - heat over the photo (Blue + IR filter)", "filters": ["blueir"],
     "about": "NDVI as a heat scale laid over the photo's own light and shade, so leaves and branches stay "
              "readable.",
     "params": {}, "steps": _steps({"op": "ndvi", "label": "NDVI (heat, over the photo)", "scale": "heat",
                                    "overlay": 0.7})},
    {"name": "NDVI plant health - brown to green (Red + IR dual-band filter)", "filters": ["redir"],
     "about": "For a red + near-infrared dual-band filter (e.g. 660 / 850nm): the blue pixels record only "
              "NIR, the red pixels red + NIR, so NDVI = (NIR - red) / (NIR + red) - the classic satellite "
              "formula.",
     "params": {}, "steps": _steps({"op": "ndvi", "label": "NDVI", "mode": "red", "scale": "classic"})},
    {"name": "Blue + IR false colour (blue sky, gold foliage)", "filters": ["blueir"],
     "about": "Not NDVI: a landscape look from the same blue + IR filter, like a 590nm filter after the swap "
              "(Kolari): infrared to red, blue to blue, their mix to green - gold foliage, blue sky.",
     "params": {"mixer": [[100, 0, 0], [50, 0, 50], [0, 0, 100]], "auto_levels": True}},
    {"name": "Night sky - natural colour (stacked deep sky)", "filters": ["vis", "full", "ha", "dual"],
     "about": "For a stacked deep-sky photo (Combine tab > Stack night-sky frames) or a single long exposure: "
              "removes the light-pollution gradient, makes the sky neutral and the stars' colours balanced, "
              "then an arcsinh stretch brings up faint nebulae without blowing the stars; green cast removed. "
              "A full-spectrum camera records H-alpha strongly, so emission nebulae come out deep red. Use a "
              "UV/IR cut (or astro) filter, or stars bloat and turn pink from infrared.",
     "params": {}, "steps": _steps({"op": "astro_bg", "label": "Sky background"},
                                   {"op": "astro_stretch", "label": "Stretch"},
                                   {"op": "scnr", "label": "Remove green", "amount": 0.8})},
    {"name": "Night sky - natural colour, smaller stars", "filters": ["vis", "full"],
     "about": "As the natural colour look, with the stars made smaller so nebulae and galaxies stand out.",
     "params": {}, "steps": _steps({"op": "astro_bg", "label": "Sky background"},
                                   {"op": "astro_stretch", "label": "Stretch", "target": 0.14},
                                   {"op": "scnr", "label": "Remove green", "amount": 0.8},
                                   {"op": "star_reduce", "label": "Smaller stars", "amount": 0.6})},
    {"name": "Night sky - Milky Way landscape (gentle)", "filters": ["vis", "full"],
     "about": "For a single wide shot with the ground in it: no gradient removal (the ground would upset it), "
              "just a neutral sky, balanced star colours and a gentle stretch.",
     "params": {}, "steps": _steps({"op": "astro_bg", "label": "Sky colour", "gradient": False},
                                   {"op": "astro_stretch", "label": "Gentle stretch", "target": 0.13, "black": 3.0},
                                   {"op": "scnr", "label": "Remove green", "amount": 0.6})},
    {"name": "Nebula - HOO bicolour (dual-band filter)", "filters": ["dual"],
     "about": "For a dual-band (H-alpha + OIII) filter such as the Optolong L-eXtreme or L-eNhance on a colour "
              "camera: H-alpha (red pixels) in red, OIII (green and blue pixels) in green and blue - red "
              "nebula with teal-blue cores. OIII is lifted to match H-alpha.",
     "params": {}, "steps": _steps({"op": "astro_bg", "label": "Sky background", "star_color": False},
                                   {"op": "nb_extract", "label": "H-alpha and OIII", "mode": "hoo"},
                                   {"op": "astro_stretch", "label": "Stretch", "target": 0.10})},
    {"name": "Nebula - Foraxx palette (dual-band filter)", "filters": ["dual"],
     "about": "Paul Hancock's Foraxx dynamic palette from the same H-alpha + OIII data: gold where H-alpha is "
              "strong, blue OIII, and the mix decided pixel by pixel - often more striking than HOO.",
     "params": {}, "steps": _steps({"op": "astro_bg", "label": "Sky background", "star_color": False},
                                   {"op": "nb_extract", "label": "H-alpha and OIII", "mode": "hoo"},
                                   {"op": "astro_stretch", "label": "Stretch", "target": 0.10},
                                   {"op": "nb_palette", "label": "Foraxx palette", "palette": "foraxx"})},
    {"name": "Nebula - gold and blue (dual-band filter)", "filters": ["dual"],
     "about": "H-alpha shown gold-orange and OIII blue (a Hubble-like bicolour from a dual-band filter).",
     "params": {}, "steps": _steps({"op": "astro_bg", "label": "Sky background", "star_color": False},
                                   {"op": "nb_extract", "label": "H-alpha and OIII", "mode": "hoo"},
                                   {"op": "astro_stretch", "label": "Stretch", "target": 0.10},
                                   {"op": "nb_palette", "label": "Gold and blue", "palette": "goldblue"})},
    {"name": "Nebula - H-alpha black and white (H-alpha filter)", "filters": ["ha"],
     "about": "For an H-alpha narrowband filter (works even under city lights and moonlight): the red pixels "
              "carry the signal, shown as a stretched black and white.",
     "params": {}, "steps": _steps({"op": "astro_bg", "label": "Sky background", "star_color": False},
                                   {"op": "nb_extract", "label": "H-alpha", "mode": "ha"},
                                   {"op": "astro_stretch", "label": "Stretch", "target": 0.10})},
    {"name": "Aerochrome film map - Super Color 590nm", "filters": ["590"],
     "about": "Maps the photo the way Aerochrome film recorded it: infrared to red, visible red to green and "
              "blue. White balance is measured automatically on the most infrared-pure pixels (foliage). "
              "Crimson foliage, cyan-blue sky, white snow. Clipped sky goes white, as on film. Best from a RAW "
              "or a TIFF whose red channel isn't clipped (RAW white balance 'LifePixel Super Color 590nm').",
     "params": {}, "steps": _steps({"op": "eir", "label": "Aerochrome film map", "vis": 0, "c": 0.12})},
    {"name": "Aerochrome film map, magenta - Super Color 590nm", "filters": ["590"],
     "about": "As the film map, with pinker-magenta foliage (like Aerochrome III shot without a yellow filter) "
              "and a paler sky.",
     "params": {}, "steps": _steps({"op": "eir", "label": "Aerochrome film map (magenta)", "vis": 0,
                                    "a": 0.7, "b": 1.0, "c": 0.55})},
    {"name": "Aerochrome film map, deep blue sky - Super Color 590nm", "filters": ["590"],
     "about": "As the film map, with a deeper blue sky and slightly more saturated reds.",
     "params": {"saturation": 8}, "steps": _steps({"op": "eir", "label": "Aerochrome film map (blue sky)",
                                                    "vis": 0, "a": 0.32, "b": 1.2, "c": 0.06})},
    {"name": "Aerochrome film map - Hoya R72 / 720nm", "filters": ["720"],
     "about": "Aerochrome colours from an infrared-only photo: the small difference between the green and "
              "blue channels (sky and haze carry more short-wave IR) becomes the blue, bright foliage stays "
              "red-magenta. Best from a RAW opened with RAW white balance 'Hoya R72 infrared'.",
     "params": {}, "steps": _steps({"op": "eir", "label": "Aerochrome film map (720nm)", "vis": 1,
                                    "vgain": 12, "damp": 1.5, "c": 0.1})},
    {"name": "UV - standard false colour (PTFE white balance)", "filters": ["uv"],
     "about": "The usual reflected-UV palette: yellow, blue and grey (dandelions yellow with dark centres, "
              "daisies purple-blue). First click 'Pick neutral' on a thick PTFE (Teflon) target in the photo - "
              "UV colour only means something after white balance on PTFE. Then raise Exposure until the PTFE "
              "is about 95% bright (Show clipping helps).",
     "params": {"contrast": 12, "saturation": 15, "vibrance": 10}},
    {"name": "UV - violet shifted to blue", "filters": ["uv"],
     "about": "Standard UV colour with the violet cast most UV photos keep nudged towards blue, as the "
              "UltravioletPhotography forum walkthrough suggests (taste - amounts are starting values). "
              "Pick neutral on PTFE first.",
     "params": {"contrast": 12, "saturation": 12,
                "ranges": _rng(Magentas={"hue": -35, "sat": 5}, Blues={"hue": -8, "sat": 10})}},
    {"name": "UV - silver black & white (Kolari)", "filters": ["uv"],
     "about": "Kolari's silvery UV black and white: an even mix of all three channels (colour filters "
              "upset UV's tonal relationships), a little extra contrast.",
     "params": {"mono": True, "gray": [33, 34, 33], "contrast": 18, "gamma": 1.05}},
    {"name": "Black & white from Super Color (LifePixel 3 steps)", "filters": ["590", "665"],
     "about": "LifePixel's 3-step B&W: auto correction, swap, Black & White with Blues/Cyans darker (sky) and "
              "Reds/Yellows lighter (foliage), then Selective Color Black in Whites, Neutrals and Blacks. "
              "LifePixel gives directions only - these are starting values.",
     "params": {},
     "steps": _steps(SWAP_STEP, AUTO_STEP,
                     {"op": "black_white", "label": "Black & White",
                      "weights": {"Reds": 75, "Yellows": 95, "Greens": 40, "Cyans": 30, "Blues": 5, "Magentas": 80}},
                     {"op": "selective_color", "label": "Selective Color (Black only)",
                      "adjust": {"Whites": [0, 0, 0, 15], "Neutrals": [0, 0, 0, 5], "Blacks": [0, 0, 0, 10]}})},
    {"name": "Saturated yellow foliage - 665nm (Kolari luminosity masks)", "filters": ["665", "590"],
     "about": "Kolari's advanced tutorial: Selective Color in Color mode, only on bright red-channel areas "
              "(foliage), applied twice. Reds C-100 M+100 Y+100, Yellows C-100 M-100 Y+100.",
     "params": {},
     "steps": _steps(SWAP_STEP, AUTO_STEP,
                     *[{"op": "selective_color", "label": f"Selective Color, foliage {i}", "blend": "color",
                        "mask": {"channel": "r", "power": 3},
                        "adjust": {"Reds": [-100, 100, 100, 0], "Yellows": [-100, -100, 100, 0]}} for i in (1, 2)])},
    {"name": "Bright foliage, dramatic sky (Kolari luminosity masks)", "filters": ["590", "665", "720"],
     "about": "Kolari's advanced tutorial: Screen on bright red areas (foliage), Multiply on bright blue areas, "
              "an S-curve in Luminosity mode for cloud contrast, and a foliage curve that deepens shadows.",
     "params": {},
     "steps": _steps(SWAP_STEP, AUTO_STEP,
                     {"op": "curves", "chans": IDENTITY_CURVE, "blend": "screen", "label": "Brighten foliage",
                      "mask": {"channel": "r", "power": 4}},
                     {"op": "curves", "chans": IDENTITY_CURVE, "blend": "multiply", "label": "Darken clouds and ground",
                      "mask": {"channel": "b", "power": 4}},
                     {"op": "curves", "chans": {"rgb": [(0, 0), (64, 50), (192, 208), (255, 255)]},
                      "blend": "luminosity", "label": "Cloud contrast (S-curve)", "mask": {"channel": "b", "power": 3}},
                     {"op": "curves", "chans": {"rgb": [(0, 0), (64, 46), (255, 255)]},
                      "blend": "luminosity", "label": "Foliage depth", "mask": {"channel": "r", "power": 5}})},
    {"name": "White foliage, blue sky - 665nm to 720nm look (Kolari)", "filters": ["665", "590", "720"],
     "about": "Kolari's action: swap, Auto Levels, Yellows saturation -100 and lightness +100.",
     "params": {"mixer": SWAP_RB, "auto_levels": True, "ranges": _rng(Yellows={"sat": -100, "light": 100})}},
    {"name": "Swap, keep only blue (Kolari, for 720nm)", "filters": ["720"],
     "about": "Kolari's action: swap, Auto Levels, Reds/Yellows/Greens/Magentas saturation -100.",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Reds={"sat": -100}, Yellows={"sat": -100}, Greens={"sat": -100},
                               Magentas={"sat": -100})}},
    {"name": "590nm to 665nm look (Kolari)", "filters": ["590"],
     "about": "Kolari's action: swap, Auto Levels, Yellows saturation -39, Blues saturation -33.",
     "params": {"mixer": SWAP_RB, "auto_levels": True, "ranges": _rng(Yellows={"sat": -39}, Blues={"sat": -33})}},
    {"name": "590nm to 720nm look (Kolari)", "filters": ["590"],
     "about": "Kolari's action: swap, Auto Levels, Yellows saturation -100 / lightness +95, Blues saturation -44.",
     "params": {"mixer": SWAP_RB, "auto_levels": True,
                "ranges": _rng(Yellows={"sat": -100, "light": 95}, Blues={"sat": -44})}},
    {"name": "Swap, green to red (Rob Shea)", "filters": ["590", "665", "720"],
     "params": {"mixer": [[0, 0, 100], [100, 0, 0], [100, 0, 0]], "auto_levels": True}},
    {"name": "Swap, green split (Rob Shea)", "filters": ["590", "665", "720"],
     "params": {"mixer": [[0, 0, 100], [50, 0, 50], [100, 0, 0]], "auto_levels": True}},
    {"name": "Swap, green to blue (Rob Shea)", "filters": ["590", "665", "720"],
     "params": {"mixer": [[0, 0, 100], [0, 0, 100], [100, 0, 0]], "auto_levels": True}},
    {"name": "Swap, green 66/-32/66 (Rob Shea)", "filters": ["590", "665", "720"],
     "params": {"mixer": [[0, 0, 100], [66, -32, 66], [100, 0, 0]], "auto_levels": True}},
    {"name": "Rotate R>G>B>R: purple sky, green foliage (Rob Shea)", "filters": ["590", "665"],
     "params": {"mixer": [[0, 100, 0], [0, 0, 100], [100, 0, 0]], "auto_levels": True}},
    {"name": "Rotate R>B>G>R: teal sky, pink foliage (Rob Shea)", "filters": ["590", "665"],
     "params": {"mixer": [[0, 0, 100], [100, 0, 0], [0, 100, 0]], "auto_levels": True}},
    {"name": "720nm mix (Photography Life)", "filters": ["720"],
     "about": "Red = blue, green = blue, blue = red + green - blue.",
     "params": {"mixer": [[0, 0, 100], [0, 0, 100], [100, 100, -100]], "auto_levels": True}},
    {"name": "Hue 180, no swap (Rob Shea)", "params": {"hue": 180}, "filters": ["590", "665", "720"]},
    {"name": "Invert in Color mode (Rob Shea)", "filters": ["590", "665", "720"],
     "steps": [{"op": "invert", "blend": "color", "label": "Invert (Color blend)"}], "params": {}},
    {"name": "Swap + blue/yellow split tone", "filters": ["590", "665", "720"],
     "about": "Swap, then blue shadows and yellow highlights (Rob Shea's Color Balance Contrast).",
     "params": {"mixer": SWAP_RB, "auto_levels": True, "shadow_tone": -25, "highlight_tone": 25}},
    {"name": "Swap + infrared film glow (LifePixel film glow)", "filters": ["590", "665", "720"],
     "params": {"mixer": SWAP_RB, "auto_levels": True, "glow": 30, "glow_radius": 0.8}},
    {"name": "Infrared black & white", "filters": ["720", "665", "any"],
     "params": {"mono": True, "gray": [70, 30, 0], "auto_levels": True, "contrast": 25}},
]


# ===================================================== Photoshop .atn reader
class _R:
    def __init__(self, data):
        self.d = data
        self.p = 0

    def take(self, n):
        if self.p + n > len(self.d):
            raise ValueError("unexpected end of file")
        b = self.d[self.p:self.p + n]
        self.p += n
        return b

    def u8(self):
        return self.take(1)[0]

    def u16(self):
        return struct.unpack(">H", self.take(2))[0]

    def i32(self):
        return struct.unpack(">i", self.take(4))[0]

    def u32(self):
        return struct.unpack(">I", self.take(4))[0]

    def f64(self):
        return struct.unpack(">d", self.take(8))[0]

    def i64(self):
        return struct.unpack(">q", self.take(8))[0]

    def code(self):
        return self.take(4).decode("latin-1")

    def pstr(self):                    # uint32 length + bytes
        n = self.u32()
        if n > 1 << 20:
            raise ValueError("bad string length")
        return self.take(n).decode("latin-1").rstrip("\x00")

    def ustr(self):                    # uint32 count + UTF-16BE chars
        n = self.u32()
        if n > 1 << 20:
            raise ValueError("bad string length")
        return self.take(2 * n).decode("utf-16-be", "replace").rstrip("\x00")

    def key(self):                     # length 0 -> 4-char code, else string ID
        n = self.u32()
        if n == 0:
            return self.code()
        if n > 4096:
            raise ValueError("bad key length")
        return self.take(n).decode("latin-1")


def _read_descriptor(r):
    name = r.ustr()
    cls = r.key()
    n = r.u32()
    if n > 10000:
        raise ValueError("bad item count")
    items = {"_class": cls}
    if name:
        items["_name"] = name
    for _ in range(n):
        k = r.key()
        items[k] = _read_value(r, r.code())
    return items


def _read_reference(r):
    out = []
    for _ in range(r.u32()):
        t = r.code()
        if t == "prop":
            out.append(("prop", r.ustr(), r.key(), r.key()))
        elif t == "Clss":
            out.append(("Clss", r.ustr(), r.key()))
        elif t == "Enmr":
            out.append(("Enmr", r.ustr(), r.key(), r.key(), r.key()))
        elif t == "rele":
            out.append(("rele", r.ustr(), r.key(), r.i32()))
        elif t in ("Idnt", "indx"):
            out.append((t, r.i32()))
        elif t == "name":
            out.append(("name", r.ustr(), r.key(), r.ustr()))
        else:
            raise ValueError(f"unknown reference item {t!r}")
    return {"_ref": out}


def _read_value(r, t):
    if t in ("Objc", "GlbO"):
        return _read_descriptor(r)
    if t == "obj ":
        return _read_reference(r)
    if t == "VlLs":
        return [_read_value(r, r.code()) for _ in range(r.u32())]
    if t == "doub":
        return r.f64()
    if t == "UntF":
        unit = r.code()
        return {"_unit": unit, "value": r.f64()}
    if t == "UnFl":
        unit = r.code()
        return {"_unit": unit, "values": [r.f64() for _ in range(r.u32())]}
    if t == "TEXT":
        return r.ustr()
    if t == "enum":
        typ = r.key()
        return {"_enum": typ, "value": r.key()}
    if t == "long":
        return r.i32()
    if t == "comp":
        return r.i64()
    if t == "bool":
        return bool(r.u8())
    if t in ("type", "GlbC"):
        return {"_type": r.ustr(), "class": r.key()}
    if t in ("alis", "tdta", "Pth "):
        return {"_data": len(r.take(r.u32()))}
    if t == "ObAr":
        raise ValueError("object arrays are not supported")
    raise ValueError(f"unknown value type {t!r}")


def read_atn(data):
    """Parse a Photoshop actions file (bytes). Returns {"name", "actions": [
    {"name", "events": [{"event", "title", "enabled", "desc"}]}]}."""
    r = _R(data)
    version = r.u32()
    if version != 16:
        raise ValueError(f"not a Photoshop actions file (version {version})")
    setname = r.ustr()
    r.u8()                                     # expanded
    actions = []
    for _ in range(r.u32()):
        r.u16(); r.u8(); r.u8(); r.u16()       # function key, shift, command, colour
        aname = r.ustr()
        r.u8()                                 # expanded
        events = []
        for _ in range(r.u32()):
            r.u8()                             # expanded
            enabled = bool(r.u8())
            r.u8(); r.u8()                     # with dialog, dialog options
            kind = r.code()
            event = r.pstr() if kind == "TEXT" else r.code()
            title = r.pstr()
            has = r.i32()
            desc = None
            if has == -1:
                start = r.p
                try:
                    if r.u32() != 16:          # descriptor version (normally 16)
                        r.p = start
                    desc = _read_descriptor(r)
                except ValueError:
                    r.p = start
                    desc = _read_descriptor(r)
            events.append({"event": event, "title": title or event, "enabled": enabled, "desc": desc})
        actions.append({"name": aname, "events": events})
    return {"name": setname, "actions": actions}


# ---------------------------------------------------- PS event -> our steps
_CH = {"Rd  ": "r", "Grn ": "g", "Bl  ": "b", "Cmps": "rgb", "RGB ": "rgb"}
_BLEND = {"Nrml": "normal", "Clr ": "color", "Lmns": "luminosity", "Scrn": "screen", "Mltp": "multiply",
          "Ovrl": "overlay", "SftL": "soft light", "Lghn": "lighten", "Drkn": "darken", "H   ": "hue",
          "Strt": "saturation"}
# Newer Photoshop records events by name ("channelMixer"); older files use 4-letter codes
_EVENT_IDS = {"channelMixer": "ChnM", "hueSaturation": "HStr", "levels": "Lvls", "curves": "Crvs",
              "brightnessEvent": "BrgC", "exposure": "Exps", "invert": "Invr", "desaturate": "Dstt",
              "colorBalance": "ClrB", "selectiveColor": "SlcC", "make": "Mk  ", "set": "setd",
              "select": "slct", "flattenImage": "Fltn", "mergeVisible": "MrgV", "hide": "Hd  ",
              "show": "Shw ", "delete": "Dlt ", "duplicate": "Dplc", "gaussianBlur": "GsnB",
              "copyToLayer": "CpTL", "applyImageEvent": "AppI", "mergeLayersNew": "Mrg2",
              "convertMode": "CnvM", "autoTone": "AutoTone", "blackAndWhite": "BanW"}
_SC = {"Rds ": "Reds", "Ylws": "Yellows", "Grns": "Greens", "Cyns": "Cyans", "Bls ": "Blues",
       "Mgnt": "Magentas", "Whts": "Whites", "Ntrl": "Neutrals", "Blks": "Blacks"}
_NAMES = {"ChnM": "Channel Mixer", "HStr": "Hue/Saturation", "Lvls": "Levels", "Crvs": "Curves",
          "BrgC": "Brightness/Contrast", "Exps": "Exposure", "Invr": "Invert", "Dstt": "Desaturate",
          "ClrB": "Color Balance", "SlcC": "Selective Color", "vibrance": "Vibrance",
          "AdjL": "Adjustment layer", "Mk  ": "Make", "setd": "Set", "slct": "Select",
          "Dplc": "Duplicate", "GsnB": "Gaussian Blur", "Fltn": "Flatten", "MrgV": "Merge visible",
          "Hd  ": "Hide", "Shw ": "Show", "Dlt ": "Delete", "CnvM": "Convert mode", "AutoTone": "Auto Tone",
          "BanW": "Black & White"}


def _num(v, default=0.0):
    if isinstance(v, dict):
        return float(v.get("value", default))
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _channel_of(ref):
    for item in (ref or {}).get("_ref", []):
        if item[0] == "Enmr":
            return _CH.get(item[4], "rgb")
    return "rgb"


def _adjustment(cls, d):
    """A Photoshop adjustment (class code + its descriptor) -> our step (or None)."""
    d = d or {}
    if cls == "ChnM":
        rows = []
        for out_key in ("Rd  ", "Grn ", "Bl  "):
            o = d.get(out_key)
            if isinstance(o, dict):         # recorded output: sources left out are 0%
                rows.append([_num(o.get("Rd  "), 0), _num(o.get("Grn "), 0), _num(o.get("Bl  "), 0)])
            else:                           # output not recorded: unchanged
                rows.append({"Rd  ": [100, 0, 0], "Grn ": [0, 100, 0], "Bl  ": [0, 0, 100]}[out_key])
        const = [_num((d.get(k) or {}).get("Cnst"), 0) if d.get(k) else 0 for k in ("Rd  ", "Grn ", "Bl  ")]
        mono = bool(d.get("Mnch"))
        g = d.get("Gry ") or {}
        gray = [_num(g.get("Rd  "), 40), _num(g.get("Grn "), 40), _num(g.get("Bl  "), 20)]
        return {"op": "mixer", "rows": rows, "const": const, "mono": mono, "gray": gray,
                "gray_const": _num(g.get("Cnst"), 0)}
    if cls == "HStr":
        adjs = d.get("Adjs") or []
        if d.get("Clrz"):
            a = adjs[0] if adjs else {}
            return {"op": "hsl", "colorize": [_num(a.get("H   "), 0), _num(a.get("Strt"), 25),
                                              _num(a.get("Lght"), 0)]}
        master, ranges = [0, 0, 0], []
        for a in adjs:
            vals = [_num(a.get("H   ")), _num(a.get("Strt")), _num(a.get("Lght"))]
            if "LclR" in a or "BgnR" in a:
                rng = [_num(a.get("BgnR"), 0), _num(a.get("BgnS"), 0), _num(a.get("EndS"), 0),
                       _num(a.get("EndR"), 0)]
                if not any(rng):
                    rng = list(RANGE_DEFAULT[RANGES[max(0, min(5, int(_num(a.get("LclR"), 1)) - 1))]])
                ranges.append([rng] + vals)
            else:
                master = vals
        return {"op": "hsl", "master": master, "ranges": ranges}
    if cls in ("Lvls", "Crvs"):
        adjs = d.get("Adjs") or []
        auto = any(k.lower().startswith("auto") and d.get(k) for k in d if k != "_class")
        if auto or (not adjs and cls == "Lvls"):
            return {"op": "auto_levels", "per_channel": not d.get("autoBlackWhite", False) or
                    bool(d.get("autoNeutrals"))}
        if cls == "Lvls":
            chans = {}
            for a in adjs:
                inp = a.get("Inpt") or [0, 255]
                out = a.get("Otpt") or [0, 255]
                chans[_channel_of(a.get("Chnl"))] = [_num(inp[0]), _num(inp[1], 255), _num(a.get("Gmm "), 1.0),
                                                      _num(out[0]), _num(out[1], 255)]
            return {"op": "levels", "chans": chans}
        chans = {}
        for a in adjs:
            pts = [(_num(p.get("Hrzn")), _num(p.get("Vrtc"))) for p in (a.get("Crv ") or [])]
            if len(pts) >= 2:
                chans[_channel_of(a.get("Chnl"))] = pts
        return {"op": "curves", "chans": chans}
    if cls == "BrgC":
        return {"op": "brightness_contrast", "brightness": _num(d.get("Brgh")), "contrast": _num(d.get("Cntr"))}
    if cls == "Exps":
        return {"op": "exposure", "ev": _num(d.get("Exps")), "offset": _num(d.get("Ofst")),
                "gamma": _num(d.get("gammaCorrection"), 1.0) or 1.0}
    if cls == "Invr":
        return {"op": "invert"}
    if cls == "Dstt":
        return {"op": "desaturate"}
    if cls == "ClrB":
        f = lambda k: [_num(x) for x in (d.get(k) or [0, 0, 0])][:3]
        return {"op": "color_balance", "shadows": f("ShdL"), "midtones": f("MdtL"), "highlights": f("HghL"),
                "preserve": bool(d.get("PrsL", True))}
    if cls == "SlcC":
        adj = {}
        for a in d.get("ClrC") or []:
            rng = _SC.get((a.get("Clrs") or {}).get("value"))
            if rng:
                adj[rng] = [_num(a.get("Cyn ")), _num(a.get("Mgnt")), _num(a.get("Ylw ")), _num(a.get("Blck"))]
        mth = (d.get("Mthd") or {}).get("value", "Rltv")
        return {"op": "selective_color", "adjust": adj, "relative": mth != "Absl"}
    if cls == "BanW":
        keys = {"Reds": "Rd  ", "Yellows": "Yllw", "Greens": "Grn ", "Cyans": "Cyn ", "Blues": "Bl  ",
                "Magentas": "Mgnt"}
        weights = {n: _num(d.get(k), BW_DEFAULT[n]) for n, k in keys.items()}
        tint = None
        if d.get("useTint"):
            c = d.get("tintColor") or {}
            rgb = np.array([_num(c.get("Rd  "), 225), _num(c.get("Grn "), 211), _num(c.get("Bl  "), 179)],
                           np.float32).reshape(1, 1, 3) / 255
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[0, 0]
            tint = [float(hsv[0]), float(hsv[1] * 100)]
        return {"op": "black_white", "weights": weights, "tint": tint}
    if cls == "vibrance":
        return {"op": "vibrance", "vibrance": _num(d.get("vibrance")), "saturation": _num(d.get("Strt"))}
    return None


def _ref_classes(ref):
    return [i[2] for i in (ref or {}).get("_ref", []) if len(i) > 2]


def _merge(base, upd):
    """'Set' steps record only what changed: merge them into the layer's settings."""
    out = dict(base or {})
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and "_class" in v:
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _type_of(typ):
    """Adjustment-layer 'Type' value -> (class code, settings)."""
    if not isinstance(typ, dict):
        return None, {}
    if "_type" in typ:                       # e.g. {"_type": "Invert", "class": "Invr"}
        return typ.get("class"), {}
    return typ.get("_class"), typ


_HARMLESS = {"slct", "Fltn", "MrgV", "Hd  ", "Shw ", "CnvM", "Dlt "}
_HINTS = {"GsnB": "blur on a copied layer (Orton/glow) - use the Glow slider instead",
          "CpTL": "copies a layer - layers aren't reproduced", "Dplc": "duplicates a layer",
          "AppI": "Apply Image blends layers - not reproduced", "Mrg2": "merges layers"}


def atn_to_steps(action):
    """Turn one recorded action into our steps. Steps we can't reproduce are
    kept in the list as "supported": False with the reason, so they can be shown."""
    steps = []
    layer = None                     # last adjustment layer: {"cls", "desc", "step"}
    for ev in action.get("events", []):
        d = ev.get("desc") or {}
        e = _EVENT_IDS.get(ev["event"], ev["event"])
        if e not in _NAMES and d.get("_class") in _NAMES and d.get("_class") != "null":
            e = d["_class"]
        label = ev.get("title") or _NAMES.get(e, e)
        enabled = ev.get("enabled", True)
        step, reason = None, ""
        try:
            if e in ("ChnM", "HStr", "Lvls", "Crvs", "BrgC", "Exps", "Invr", "Dstt", "ClrB", "SlcC", "vibrance",
                     "BanW"):
                step = _adjustment(e, d)
                if step is None:
                    reason = "settings not understood"
                layer = None
            elif e == "Mk  " and "AdjL" in _ref_classes(d.get("null")):
                using = d.get("Usng") or {}
                cls, desc = _type_of(using.get("Type"))
                step = _adjustment(cls, desc)
                label = f"{_NAMES.get(cls, cls)} layer"
                if step is not None:
                    mode = _BLEND.get((using.get("Md  ") or {}).get("value"))
                    if mode:
                        step["blend"] = mode
                    if "Opct" in using:
                        step["opacity"] = _num(using["Opct"], 100) / 100
                    layer = {"cls": cls, "desc": desc, "step": step}
                else:
                    reason = f"adjustment layer type {cls!r} is not supported"
            elif e == "setd":
                target = d.get("T   ") or {}
                cls = target.get("_class")
                refs = _ref_classes(d.get("null"))
                if "AdjL" in refs and layer is not None and cls == layer["cls"]:
                    layer["desc"] = _merge(layer["desc"], target)
                    upd = _adjustment(cls, layer["desc"])
                    if upd is not None:
                        st = layer["step"]
                        keep = {k: st[k] for k in ("blend", "opacity", "label", "enabled") if k in st}
                        st.clear(); st.update(upd); st.update(keep); st["supported"] = True
                        continue
                if cls == "Lyr " and steps and steps[-1].get("supported"):
                    last = steps[-1]
                    mode = _BLEND.get((target.get("Md  ") or {}).get("value"))
                    if mode:
                        last["blend"] = mode
                    if "Opct" in target:
                        last["opacity"] = _num(target["Opct"], 100) / 100
                    if mode or "Opct" in target:
                        continue
                reason = "changes something other than colour"
            elif e in _HARMLESS:
                steps.append({"op": "none", "label": label, "supported": False, "harmless": True,
                              "reason": "layer housekeeping - nothing to do here", "enabled": enabled})
                continue
            else:
                reason = _HINTS.get(e, "not a colour adjustment this program can reproduce")
        except Exception as ex:          # malformed descriptor
            step, reason = None, f"could not read its settings ({ex})"
        if step is not None:
            step.setdefault("label", label)
            step["enabled"] = enabled
            step["supported"] = True
            steps.append(step)
        else:
            steps.append({"op": "none", "label": label, "supported": False, "reason": reason, "enabled": enabled})
    return steps


def load_atn(path):
    """Read an .atn file - or a .zip holding .atn files, as actions are usually
    downloaded: (set name, [(action name, steps)])."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        import zipfile
        sets = []
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.lower().endswith(".atn") and not n.startswith("__MACOSX"):
                    parsed = read_atn(z.read(n))
                    sets.append(parsed)
        if not sets:
            raise ValueError("no .atn files in this zip")
        if len(sets) == 1:
            return sets[0]["name"], [(a["name"], atn_to_steps(a)) for a in sets[0]["actions"]]
        return path.stem, [(f"{st['name']}: {a['name']}", atn_to_steps(a)) for st in sets for a in st["actions"]]
    parsed = read_atn(path.read_bytes())
    return parsed["name"], [(a["name"], atn_to_steps(a)) for a in parsed["actions"]]


def describe_step(s):
    """Short human description of a step (for the action list)."""
    op = s.get("op")
    lab = s.get("label") or op
    if s.get("supported", True) and ((s.get("blend") or "normal") != "normal" or s.get("opacity", 1) < 1):
        lab += f" [{s.get('blend', 'normal')} mode, {int(round(float(s.get('opacity', 1)) * 100))}%]"
    if s.get("mask"):
        m = s["mask"]
        lab += f" [only {'dark' if m.get('invert') else 'bright'} {m.get('channel', 'r').upper()}" \
               f"{'' if m.get('channel') == 'lum' else ' channel'} areas, strength {m.get('power', 1)}]"
    if not s.get("supported", True):
        return f"{lab} - skipped: {s.get('reason', 'not supported')}"
    if op == "mixer":
        if s.get("mono"):
            g = s.get("gray", [0, 0, 0])
            return f"{lab}: monochrome R{g[0]:+.0f} G{g[1]:+.0f} B{g[2]:+.0f}"
        rows = s.get("rows")
        return f"{lab}: " + "  ".join(f"{n}=({r[0]:.0f},{r[1]:.0f},{r[2]:.0f})" for n, r in zip("RGB", rows))
    if op == "hsl":
        if s.get("colorize"):
            return f"{lab}: colorize hue {s['colorize'][0]:.0f}"
        m = s.get("master", [0, 0, 0])
        return f"{lab}: hue {m[0]:+.0f}, sat {m[1]:+.0f}, light {m[2]:+.0f}" + \
               (f", {len(s.get('ranges', []))} colour range(s)" if s.get("ranges") else "")
    if op == "auto_levels":
        return f"{lab}: automatic (" + ("each channel" if s.get("per_channel", True) else "contrast only") + ")"
    if op == "hue_map":
        names = {0: "red", 30: "orange", 60: "yellow", 90: "yellow-green", 120: "green", 150: "green-cyan",
                 180: "cyan", 210: "sky blue", 220: "blue", 240: "blue", 270: "violet", 280: "purple",
                 300: "magenta", 330: "pink"}
        moves = [f"{names.get(int(p[0]), str(int(p[0])) + '\u00b0')} \u2192 "
                 f"{names.get(int(round(p[1] / 30.0) * 30) % 360, str(int(p[1])) + '\u00b0')}"
                 for p in s.get("points", []) if abs(((p[1] - p[0] + 180) % 360) - 180) > 12]
        return f"{lab}: " + (", ".join(moves) if moves else "colours adjusted")
    if op == "grain":
        return f"{lab}: film grain {float(s.get('amount', 0.25)) * 100:.0f}%, size {float(s.get('size', 1.0)):.1f}"
    if op == "halation":
        return f"{lab}: red glow around bright lights {float(s.get('amount', 0.5)) * 100:.0f}%"
    if op == "ndvi":
        import ir_ndvi as NV
        src = "blue pixels = NIR, red - blue = red (red + IR filter)" if s.get("mode") == "red" else \
            "red pixels = NIR, blue pixels = blue (blue + IR filter)"
        rng = "the photo's own range" if s.get("auto", True) else f"{s.get('lo', -0.2):+.2f} to {s.get('hi', 0.9):+.2f}"
        return f"{lab}: (NIR - visible) / (NIR + visible), {src}; colours {NV.SCALE_NAMES.get(s.get('scale', 'classic'))}" \
               f" across {rng}" + (f", over the photo {float(s.get('overlay', 0)) * 100:.0f}%" if s.get("overlay") else "")
    if op == "astro_bg":
        return f"{lab}: " + ("sky gradient removed (smooth surface, degree " + str(s.get("degree", 2)) + "), "
                             if s.get("gradient", True) else "") + \
            ("sky made neutral" if s.get("neutral", True) else "sky level kept") + \
            (", star colours balanced" if s.get("star_color", True) else "")
    if op == "astro_stretch":
        return f"{lab}: arcsinh stretch, sky to {float(s.get('target', 0.12)) * 100:.0f}%, black point " \
               f"{float(s.get('black', 2.8)):.1f} noise levels under the sky"
    if op == "scnr":
        return f"{lab}: remove green {float(s.get('amount', 1.0)) * 100:.0f}%"
    if op == "star_reduce":
        return f"{lab}: stars smaller {float(s.get('amount', 0.6)) * 100:.0f}%"
    if op == "nb_extract":
        return f"{lab}: " + ("H-alpha (red channel) as black and white" if s.get("mode") == "ha" else
                             "H-alpha from red, OIII from green + blue (OIII lifted to match)")
    if op == "nb_palette":
        return f"{lab}: " + {"foraxx": "Foraxx dynamic palette", "goldblue": "H-alpha gold, OIII blue"}.get(
            s.get("palette", "foraxx"), s.get("palette", ""))
    if op == "aero":
        a = _aero_args(s)
        f = lambda c: "/".join(f"{v * 255:.0f}" for v in c)
        return f"{lab}: foliage to deep blue ({f(a['foliage'])}), sky to olive ({f(a['sky'])}), measured on each photo"
    if op == "eir":
        a = _eir_args(s)
        src = "green - blue (R72)" if int(a["vis"]) == 1 else "red - blue (Super Color)"
        return f"{lab}: IR to red, visible from {src}, sky blue {a['b']:.2f}, foliage magenta {a['c']:.2f}"
    if op == "levels":
        return f"{lab}: " + ", ".join(f"{c.upper()} {v[0]:.0f}-{v[1]:.0f} gamma {v[2]:.2f}"
                                      for c, v in s.get("chans", {}).items())
    if op == "curves":
        return f"{lab}: " + ", ".join(f"{c.upper()} {len(v)} points" for c, v in s.get("chans", {}).items())
    if op == "brightness_contrast":
        return f"{lab}: brightness {s.get('brightness', 0):+.0f}, contrast {s.get('contrast', 0):+.0f}"
    if op == "vibrance":
        return f"{lab}: vibrance {s.get('vibrance', 0):+.0f}, saturation {s.get('saturation', 0):+.0f}"
    if op == "exposure":
        return f"{lab}: {s.get('ev', 0):+.2f} EV"
    if op == "color_balance":
        f = lambda v: "/".join(f"{x:+.0f}" for x in v)
        return f"{lab}: shadows {f(s.get('shadows', [0, 0, 0]))}, midtones {f(s.get('midtones', [0, 0, 0]))}, " \
               f"highlights {f(s.get('highlights', [0, 0, 0]))}"
    if op == "black_white":
        w = s.get("weights") or {}
        return f"{lab}: " + " ".join(f"{n[:3]} {w.get(n, BW_DEFAULT[n]):.0f}" for n in BW_DEFAULT)
    if op == "selective_color":
        a = s.get("adjust") or {}
        return f"{lab}: " + "; ".join(f"{n} C{v[0]:+.0f} M{v[1]:+.0f} Y{v[2]:+.0f} K{v[3]:+.0f}"
                                     for n, v in a.items() if any(v))
    if op == "glow":
        return f"{lab}: {s.get('amount', 0):.0f}%"
    return lab


# ==================================================================== I/O of looks
def save_look(path, name, params, action_steps=None, about=""):
    given = set(params or {})
    full = merge_params(params)
    # only what the look carries (no padding with camera / lens or retouch defaults)
    data = {"name": name, "about": about, "params": {k: v for k, v in full.items() if k in given},
            "steps": copy.deepcopy(action_steps or [])}
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_look(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"name": d.get("name", Path(path).stem), "about": d.get("about", ""),
            "params": d.get("params", {}), "steps": d.get("steps", [])}


# ============================================================ retouch + geometry
def prepare(img, params, dust_spots=(), pre=None, stages=None, lens_stage=None):
    """The photo the recipe works on, in this order (as darktable): sensor dust removed
    (dust map, sensor positions), flat field / lens vignetting, lens distortion and
    colour fringing, spots, then straightened, tilted and cropped (ir_retouch / ir_lens).
    pre: {"lens": ir_lens.Correction or None, "flat": flat-field map or None,
    "focal35": 35 mm equivalent focal length}. Manual spots, masks and the crop are
    left out on a photo the other way round or another shape than the one they were
    made on (e.g. settings pasted from a landscape photo onto a portrait one).
    lens_stage: img already through dust, flat field and lens (kept from an earlier
    call with the same camera settings): only spots and geometry are done."""
    import ir_retouch as R
    p = merge_params(params)
    pre = pre or {}
    h, w = img.shape[:2]
    ref = p.get("spots_ref") or (w, h)
    same_shape = R.place(0, 0, ref, w, h) is not None
    spots = p.get("spots") if same_shape else []
    out = img
    if lens_stage is not None:
        out = lens_stage
    else:
        if dust_spots:
            out = R.apply_spots(out, [], ref, dust_spots)
        if pre.get("flat") is not None:
            import ir_lens as L
            out = L.apply_flat(out, pre["flat"], float(p.get("flat_strength", 100)) / 100)
        if pre.get("lens") is not None:
            out = pre["lens"].apply(out)
    if stages is not None:
        stages["lens"] = out          # dust, flat field and lens done; spots and geometry not yet
    if spots:
        out = R.apply_spots(out, spots, ref, ())
    if same_shape:
        out = R.apply_geometry(out, p.get("angle", 0.0), p.get("crop"), persp_of(p, pre.get("focal35")))
    return out


def persp_of(p, focal35=None):
    pv, ph = float(p.get("persp_v", 0) or 0), float(p.get("persp_h", 0) or 0)
    return (pv, ph, focal35) if (abs(pv) > 1e-4 or abs(ph) > 1e-4) else None


def mask_context(params, base_w, base_h, focal35=None):
    """What local-adjustment masks need to find photo positions on the prepared photo."""
    import ir_retouch as R
    p = merge_params(params)
    ref = p.get("spots_ref") or (base_w, base_h)
    out = {"base_wh": (base_w, base_h), "ref": ref, "geom_inv": None}
    if R.place(0, 0, ref, base_w, base_h) is not None and not R.is_identity(
            base_w, base_h, p.get("angle", 0), p.get("crop"), persp_of(p, focal35)):
        M, _, _ = R.geometry(base_w, base_h, float(p.get("angle", 0) or 0), p.get("crop"), persp_of(p, focal35))
        out["geom_inv"] = np.linalg.inv(M).tolist()
    return out


# ---- small-image versions (plain numpy): OpenCV refuses some calls on 1-2 pixel images
def _color_balance_np(img, shadows=(0, 0, 0), midtones=(0, 0, 0), highlights=(0, 0, 0), preserve=True):
    """Color Balance: per tone (cyan-red, magenta-green, yellow-blue), -100..100."""
    L = luma(img)
    ws = np.clip(1 - L / 0.5, 0, 1) ** 1.2
    wh = np.clip((L - 0.5) / 0.5, 0, 1) ** 1.2
    wm = np.clip(1 - ws - wh, 0, 1)
    d = (ws[..., None] * np.array(shadows, np.float32) + wm[..., None] * np.array(midtones, np.float32) +
         wh[..., None] * np.array(highlights, np.float32)) * (0.35 / 100)
    out = img + d
    if preserve:
        out = out + (L - luma(out))[..., None]
    return _clip(out.astype(np.float32))


def _vibrance_np(img, vibrance=0, saturation=0):
    if not vibrance and not saturation:
        return img
    r, g, b = cv2.split(np.ascontiguousarray(img, np.float32))
    y = r * 0.299 + g * 0.587 + b * 0.114
    sat = cv2.max(cv2.max(r, g), b) - cv2.min(cv2.min(r, g), b)
    f = 1 + saturation / 100 + vibrance / 100 * (1 - np.clip(sat * 1.5, 0, 1))
    yk = y * (1 - f)
    return _clip(cv2.merge([r * f + yk, g * f + yk, b * f + yk]))


def _selective_color_np(img, adjust, relative=True):
    """Selective Color: adjust = {range: (cyan, magenta, yellow, black)} percent."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx = img.max(-1); mn = img.min(-1)
    mid = img.sum(-1) - mx - mn
    w = {                                      # only the colour ranges this step uses are computed
        "Reds": lambda: np.where(r == mx, mx - mid, 0), "Greens": lambda: np.where(g == mx, mx - mid, 0),
        "Blues": lambda: np.where(b == mx, mx - mid, 0), "Cyans": lambda: np.where(r == mn, mid - mn, 0),
        "Magentas": lambda: np.where(g == mn, mid - mn, 0), "Yellows": lambda: np.where(b == mn, mid - mn, 0),
        "Whites": lambda: np.clip((mn - 0.5) * 2, 0, 1), "Blacks": lambda: np.clip((0.5 - mx) * 2, 0, 1),
        "Neutrals": lambda: 1 - (np.abs(mx - 0.5) + np.abs(mn - 0.5)),
    }
    cmy = 1 - img
    out = cmy.copy()
    for name, vals in adjust.items():
        if name not in w or not any(vals):
            continue
        wt = np.clip(w[name](), 0, 1).astype(np.float32)[..., None]
        c, m, y, k = [float(v) / 100 for v in vals]
        adj = np.array([c, m, y], np.float32) + k
        base = cmy if relative else 1.0
        out = out + wt * adj * base
    return _clip((1 - np.clip(out, 0, 1)).astype(np.float32))


def _black_white_np(img, weights=None, tint=None):
    """Photoshop's Black & White adjustment: grey = smallest channel + the
    "primary" part (largest - middle) times its colour's slider + the
    "secondary" part (middle - smallest) times its colour's slider."""
    w = dict(BW_DEFAULT)
    w.update(weights or {})
    mx = img.max(-1); mn = img.min(-1)
    mid = img.sum(-1) - mx - mn
    imax = img.argmax(-1); imin = img.argmin(-1)
    prim = np.array([w[n] for n in _BW_PRIMARY], np.float32) / 100
    sec = np.array([w[n] for n in _BW_SECONDARY], np.float32) / 100   # indexed by the smallest channel
    y = mn + (mx - mid) * prim[imax] + (mid - mn) * sec[imin]
    out = np.repeat(np.clip(y, 0, 1)[..., None], 3, axis=-1).astype(np.float32)
    if tint:                                   # (hue degrees, strength %)
        out = op_hsl(out, colorize=(float(tint[0]), float(tint[1]), 0))
    return out


def _set_lum_np(c, l):
    return _clip_color(c + (l - _lum(c))[..., None])


def _eir_np(img, st, vis=0, ir=2, pct=8.0, lum_pct=50.0, a=0.5, b=1.0, c=0.12, vgain=2.0, damp=0.0,
           highlights=1.0):
    vis, ir = int(vis), int(ir)
    x, irl = _eir_linear(img, st, vis, ir)
    out = np.clip(_eir_map(x, irl, st, vis, ir, a, b, c, vgain, damp) / st["hi"], 0, None)
    if highlights:
        # where the channels the map reads are clipped, visible and IR can't be told
        # apart: let those areas go pale cyan-white, as overexposed sky and snow do on film
        top = np.maximum(img[..., vis], img[..., ir])
        hl = (np.clip((top - 0.90) / 0.08, 0, 1) * float(highlights))[..., None]
        lvl = np.maximum(out.max(2, keepdims=True), 0.85)
        out = out * (1 - hl) + hl * lvl * np.array([0.93, 0.98, 1.0], np.float32)
    return np.power(np.clip(out, 0, 1), 1 / 2.2).astype(np.float32)
