"""Combine frames of one scene shot through different filters (no GUI).

Modes (from the UV research notes in the project):
  - UV + visible colour blend (Kolari): brightness from the UV frame, colour
    from the visible frame (Photoshop's "Color" blend mode).
  - Bee view (Verhoeven/Ren/Lunau): the bee's UV, blue and green receptors
    shown as blue, green and red: R = visible green, G = visible blue, B = UV.
  - Tricolour / multispectral (Savazzi): R = infrared, G = visible, B = UV.
  - IR + visible colour blend: brightness from infrared, colour from visible.

Frames are aligned to the first one (camera bumped between filter changes, IR
focus shift): an affine fit on edge images, which works across wavebands where
the brightness of things differs, with a feature-matching fallback.
"""
from __future__ import annotations

import cv2
import numpy as np

from .core import C

MODES = {
    "UV + visible colour blend": ("uv", "vis"),
    "Bee view (UV, blue, green)": ("uv", "vis"),
    "Tricolour (IR, visible, UV)": ("ir", "vis", "uv"),
    "IR + visible colour blend": ("ir", "vis"),
}
ROLE_NAMES = {"vis": "Visible (colour, hot-mirror filter)", "uv": "UV (bandpass)", "ir": "Infrared (e.g. R72)"}


def load(path, hotpixel_map=None, raw_wb="as-shot", denoise=True):
    img, info = C.load_photo(path, hotpixel_map, raw_wb=raw_wb, denoise=denoise)
    return np.ascontiguousarray(C.to_float(img), np.float32), info


def mono(img):
    return (img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114).astype(np.float32)


def stretch(ch, lo=0.5, hi=99.5):
    a, b = np.percentile(ch[::4, ::4], (lo, hi))
    return np.clip((ch - a) / max(b - a, 1e-6), 0, 1).astype(np.float32)


def _edges(g):
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(gx, gy)
    return (m / (np.percentile(m, 99) + 1e-6)).clip(0, 1).astype(np.float32)


def _plausible(warp, w, h):
    """A fit that could come from re-shooting the same scene: modest turn, zoom and shift."""
    a, b = warp[0, 0], warp[1, 0]
    scale = float(np.hypot(a, b))
    rot = abs(float(np.degrees(np.arctan2(b, a))))
    cx, cy = w / 2, h / 2
    dx = warp[0, 0] * cx + warp[0, 1] * cy + warp[0, 2] - cx
    dy = warp[1, 0] * cx + warp[1, 1] * cy + warp[1, 2] - cy
    return 0.6 < scale < 1.7 and rot < 15 and abs(dx) < 0.4 * w and abs(dy) < 0.4 * h


def align(ref, mov, work=1200):
    """2x3 affine matrix mapping `mov` onto `ref` (full resolution) and a quality 0-1,
    or (None, 0) when the frames can't be lined up (not the same scene?).
    Feature matching finds the rough fit (handles zoom changes), then an edge-based
    ECC fit refines it."""
    h, w = ref.shape[:2]
    if mov.shape[:2] != ref.shape[:2]:
        mov = cv2.resize(mov, (w, h), interpolation=cv2.INTER_AREA)
    s = min(1.0, work / max(h, w))
    small = (max(1, int(w * s)), max(1, int(h * s)))
    r = cv2.resize(stretch(mono(ref)), small, interpolation=cv2.INTER_AREA)
    m = cv2.resize(stretch(mono(mov)), small, interpolation=cv2.INTER_AREA)
    sw, sh = small
    warp, q_orb = _orb(r, m)
    if warp is None or not _plausible(warp, sw, sh):
        warp, q_orb = np.eye(2, 3, dtype=np.float32), 0.0
    er, em = _edges(r), _edges(m)
    quality = 0.0
    try:
        cc, refined = cv2.findTransformECC(er, em, warp.copy(), cv2.MOTION_AFFINE,
                                           (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), None, 5)
        if _plausible(refined, sw, sh):
            warp, quality = refined, float(cc)
    except cv2.error:
        pass
    if quality < 0.25 and q_orb < 0.25:
        return None, max(quality, q_orb)
    full = warp.copy()
    full[:, 2] /= s
    return full, max(quality, q_orb)


def _orb(r, m):
    a, b = (np.clip(r * 255, 0, 255).astype(np.uint8), np.clip(m * 255, 0, 255).astype(np.uint8))
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None, 0.0
    matches = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(db, da), key=lambda x: x.distance)[:500]
    if len(matches) < 10:
        return None, 0.0
    src = np.float32([kb[x.queryIdx].pt for x in matches])
    dst = np.float32([ka[x.trainIdx].pt for x in matches])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None or inl is None or int(inl.sum()) < 12:
        return None, 0.0
    # ECC convention maps ref coords -> mov coords; invert the fitted mov -> ref
    return cv2.invertAffineTransform(M).astype(np.float32), float(inl.mean()) if inl is not None else 0.0


def warp_to(ref_shape, img, warp):
    h, w = ref_shape[:2]
    if img.shape[:2] != (h, w) and np.allclose(warp, np.eye(2, 3)):
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(img, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)


def _color_blend(lum_src, colour_src):
    """Photoshop 'Color' blend: colour (a*, b*) from one, lightness from the other."""
    lab = cv2.cvtColor(np.clip(colour_src, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
    lab[..., 0] = stretch(lum_src) * 100.0
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)


def combine(mode, frames, balance=True):
    """frames: {"uv"/"vis"/"ir": float RGB already aligned}. Returns float RGB 0-1."""
    st = stretch if balance else (lambda x: np.clip(x, 0, 1))
    if mode == "UV + visible colour blend":
        return _color_blend(mono(frames["uv"]), frames["vis"])
    if mode == "IR + visible colour blend":
        return _color_blend(mono(frames["ir"]), frames["vis"])
    if mode == "Bee view (UV, blue, green)":
        v = frames["vis"]
        return np.dstack([st(v[..., 1]), st(v[..., 2]), st(mono(frames["uv"]))])
    if mode == "Tricolour (IR, visible, UV)":
        return np.dstack([st(mono(frames["ir"])), st(mono(frames["vis"])), st(mono(frames["uv"]))])
    raise ValueError(mode)


def run(mode, paths, hotpixel_map=None, do_align=True, balance=True, preview=0, log=None):
    """paths: {role: file}. Returns (float RGB, notes). preview>0 works on a copy
    scaled to that long side (fast), 0 = full resolution."""
    roles = MODES[mode]
    missing = [ROLE_NAMES[r] for r in roles if not paths.get(r)]
    if missing:
        raise ValueError("needs " + " and ".join(missing))
    imgs = {}
    for r in roles:
        imgs[r], _ = load(paths[r], hotpixel_map)
        if preview:
            h, w = imgs[r].shape[:2]
            s = min(1.0, preview / max(h, w))
            if s < 1:
                imgs[r] = cv2.resize(imgs[r], (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ref_role = roles[1] if "vis" in roles else roles[0]
    ref = imgs[ref_role]
    notes = []
    for r in roles:
        if r == ref_role:
            continue
        if do_align:
            warp, q = align(ref, imgs[r])
            if warp is None:
                notes.append(f"{ROLE_NAMES[r].split(' (')[0]}: couldn't be lined up with the "
                             f"{ROLE_NAMES[ref_role].split(' (')[0].lower()} frame (match {q:.2f}) - are they the "
                             "same scene? Used as shot.")
                if imgs[r].shape[:2] != ref.shape[:2]:
                    imgs[r] = cv2.resize(imgs[r], (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
                continue
            h, w = ref.shape[:2]
            cx, cy = w / 2, h / 2
            dx = float(warp[0, 0] * cx + warp[0, 1] * cy + warp[0, 2] - cx)
            dy = float(warp[1, 0] * cx + warp[1, 1] * cy + warp[1, 2] - cy)
            rot = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
            notes.append(f"{ROLE_NAMES[r].split(' (')[0]} aligned: shifted {dx:+.0f}, {dy:+.0f} px, "
                         f"turned {rot:+.1f}\u00b0 "
                         f"(match {q:.2f})" + ("  - poor match, check the result" if q < 0.3 else ""))
            imgs[r] = warp_to(ref.shape, imgs[r], warp)
        elif imgs[r].shape[:2] != ref.shape[:2]:
            imgs[r] = cv2.resize(imgs[r], (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
    return combine(mode, imgs, balance), notes


def stack_run(paths, hotpixel_map=None, method="sigma", do_align=True, raw_wb="as-shot", progress=None, stop=None,
              darks=(), flats=(), finish_noise=True):
    """Stack night-sky frames (see ir_astro.stack). Returns (float RGB, notes).
    The frames are loaded without noise reduction (averaging removes noise without
    blurring what each frame adds); what noise is left is smoothed lightly at the end."""
    import ir_astro as AS
    img, notes = AS.stack(paths, lambda p: load(p, hotpixel_map, raw_wb, denoise=False)[0], method=method,
                          align=do_align, progress=progress, stop=stop, darks=darks, flats=flats)
    if finish_noise:
        import ir_hotpixel_fix as H
        u = H.in_bands(lambda b: H.denoise(b, 0.6, 0.8), C.to_u16(img))
        img = C.to_float(u)
        notes.append("light noise reduction after stacking")
    return img, notes


def burst_run(paths, hotpixel_map=None, size=1.0, noise="Normal", raw_wb="as-shot", sharpen=True, motion=True,
              progress=None, stop=None):
    """Hand-held night burst -> one photo (see ir_burst). Returns (uint16 RGB, notes)."""
    import ir_burst as IB
    return IB.merge(paths, hotpixel_map, size=size, noise=noise, raw_wb=raw_wb, sharpen=sharpen, motion=motion,
                    progress=progress, stop=stop)


# ================================================================== HDR merge
def _brightness(img):
    return float(np.median(mono(img)[::4, ::4]))


def hdr_merge(imgs, do_align=True, progress=None):
    """Bracketed exposures (float RGB, display gamma) -> one photo with detail in both
    the shadows and the highlights (Mertens exposure fusion: each pixel taken mostly
    from the frames where it is well exposed, sharp and colourful; no tone mapping
    needed). Frames are lined up on the middle exposure first."""
    if len(imgs) < 2:
        raise ValueError("choose at least two exposures of the same scene")
    order = sorted(range(len(imgs)), key=lambda i: _brightness(imgs[i]))
    imgs = [imgs[i] for i in order]
    ref_i = len(imgs) // 2
    ref = imgs[ref_i]
    h, w = ref.shape[:2]
    notes = [f"{len(imgs)} exposures, from darkest to brightest; lined up on the middle one"]
    frames = []
    for k, im in enumerate(imgs):
        if im.shape[:2] != (h, w):
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        if do_align and k != ref_i:
            # compare with the same brightness: exposure differences would upset the fit
            gain = (_brightness(ref) + 1e-4) / (_brightness(im) + 1e-4)
            warp, q = align(ref, np.clip(im * gain, 0, 1))
            if warp is None:
                notes.append(f"exposure {k + 1}: couldn't be lined up (match {q:.2f}) - used as shot")
            else:
                im = warp_to(ref.shape, im, warp)
                notes.append(f"exposure {k + 1}: lined up (match {q:.2f})")
        frames.append(np.clip(im, 0, 1).astype(np.float32))
        if progress:
            progress(0.6 * (k + 1) / len(imgs))
    fused = cv2.createMergeMertens().process(frames)
    lo, hi = np.percentile(fused[::4, ::4], (0.05, 99.95))
    out = np.clip((fused - min(lo, 0.0)) / max(hi - min(lo, 0.0), 1e-6), 0, 1)
    if progress:
        progress(1.0)
    return out.astype(np.float32), notes


def hdr_run(paths, hotpixel_map=None, do_align=True, raw_wb="as-shot", progress=None):
    imgs = [load(p, hotpixel_map, raw_wb)[0] for p in paths]
    return hdr_merge(imgs, do_align, progress)


# ================================================================== panorama
def _inner_rect(mask):
    """Largest axis-aligned rectangle (x0, y0, x1, y1) inside a filled mask (shrinks the
    worst edge until none of the rectangle's border is empty)."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    for _ in range(4 * max(mask.shape)):
        sub = mask[y0:y1, x0:x1]
        if sub.size == 0:
            break
        edges = {"top": 1 - sub[0].mean(), "bottom": 1 - sub[-1].mean(),
                 "left": 1 - sub[:, 0].mean(), "right": 1 - sub[:, -1].mean()}
        worst = max(edges, key=edges.get)
        if edges[worst] <= 0.0:
            break
        if worst == "top":
            y0 += 1
        elif worst == "bottom":
            y1 -= 1
        elif worst == "left":
            x0 += 1
        else:
            x1 -= 1
        if x1 - x0 < 8 or y1 - y0 < 8:
            break
    return int(x0), int(y0), int(x1), int(y1)


PANO_MODES = {"Panorama (camera turned)": "pano", "Flat scan / mosaic (camera moved)": "scans"}


def pano_stitch(imgs, mode="pano", crop=True):
    """Overlapping photos (float RGB) -> one panorama. Returns (float RGB, notes)."""
    if len(imgs) < 2:
        raise ValueError("choose at least two overlapping photos")
    u8 = [np.ascontiguousarray((np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1]) for im in imgs]
    st = cv2.Stitcher_create(cv2.Stitcher_SCANS if mode == "scans" else cv2.Stitcher_PANORAMA)
    status, pano = st.stitch(u8)
    if status != cv2.Stitcher_OK or pano is None:
        why = {getattr(cv2, "Stitcher_ERR_NEED_MORE_IMGS", 1): "not enough overlap found between the photos "
               "(they need roughly a third in common, with some detail)",
               getattr(cv2, "Stitcher_ERR_HOMOGRAPHY_EST_FAIL", 2): "the photos' shared details couldn't be matched",
               getattr(cv2, "Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL", 3): "the camera positions couldn't be worked out"}
        raise ValueError("Panorama failed: " + why.get(status, f"stitching error {status}") +
                         (". For photos taken by moving the camera sideways, try 'Flat scan / mosaic'."
                          if mode == "pano" else ""))
    out = pano[..., ::-1].astype(np.float32) / 255.0
    notes = [f"Stitched {len(imgs)} photos: {out.shape[1]} x {out.shape[0]} px"]
    if crop:
        filled = (pano.max(2) > 0).astype(np.uint8)
        filled = cv2.erode(filled, np.ones((3, 3), np.uint8))
        x0, y0, x1, y1 = _inner_rect(filled.astype(bool))
        out = out[y0:y1, x0:x1]
        notes.append(f"cropped to {out.shape[1]} x {out.shape[0]} px (no empty corners)")
    return np.ascontiguousarray(out), notes


def pano_run(paths, hotpixel_map=None, mode="pano", crop=True, raw_wb="as-shot"):
    imgs = [load(p, hotpixel_map, raw_wb)[0] for p in paths]
    return pano_stitch(imgs, mode, crop)
