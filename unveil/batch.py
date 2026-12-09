"""Batch Develop: give many photos a Develop look and save them at full size,
exactly as Develop's Save would (same loading, same recipe, same names).
No GUI here; the Library tab runs develop_many() in a background thread."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import cv2

from . import core, darktable as DT, develop_store as DS, library as LB, video as V
from .core import C, H

SAVE_FORMATS = {"TIFF (16-bit)": ".tif", "JPEG": ".jpg", "PNG (16-bit)": ".png"}
RAW_ENGINES = {"Unveil (fast)": "unveil", "Darktable": "darktable"}
DT_BASE_EV = 1.0                  # same as Develop: Darktable's plain render is ~1 stop darker
PER_PHOTO = ("wb", "temp", "tint", "exposure",      # belong to one photo, not to a look
             "spots", "spots_ref", "angle", "crop", "aspect", "persp_v", "persp_h", "local")

# where each photo's settings come from
OWN_ELSE_CURRENT = "own_else_current"   # its own saved settings, otherwise the current Develop settings
CURRENT_ALL = "current_all"             # the current Develop settings for every photo
OWN_ONLY = "own_only"                   # only photos that have their own saved settings


def look_slug(settings):
    look = (settings.get("look") or "").replace("My look: ", "") or settings.get("action_label") or "color"
    look = "".join(ch if ch.isalnum() else "_" for ch in look.split(" (")[0]).strip("_")[:30]
    return look or "color"


def out_path(src, settings, out_dir, ext):
    src = Path(src)
    stem = src.stem[:-6] if src.stem.endswith("_clean") else src.stem
    return Path(out_dir) / f"{stem}_{look_slug(settings)}{ext}"


def source_for(entry):
    """Which file of a Library entry to develop, and its saved settings (or None).
    A file with remembered settings wins (the original, then a cleaned copy);
    otherwise a RAW original (it is cleaned with the hot-pixel map while loading),
    otherwise a cleaned copy (hot pixels already fixed), otherwise the original."""
    path, twin = Path(entry["path"]), entry.get("twin")
    candidates = [path] + ([Path(twin)] if twin else []) + [Path(o) for o in entry.get("outputs") or []]
    for c in candidates:
        s = DS.get(c)
        if s:
            return c, s
    if V.is_video(path):                  # a video: its hot-pixel-cleaned copy if there is one
        vids = [Path(o) for o in entry.get("outputs") or [] if V.is_video(o)]
        return (vids[0] if vids else path), None
    for c in (path, Path(twin) if twin else None):
        if c is not None and H.is_raw(c):
            return c, None
    outs = [Path(o) for o in entry.get("outputs") or [] if Path(o).suffix.lower() in (".tif", ".tiff", ".jpg", ".jpeg", ".png")]
    outs.sort(key=lambda o: o.suffix.lower() not in (".tif", ".tiff"))      # TIFF (16-bit) first
    return (outs[0] if outs else path), None


def settings_for(src, own, current, mode, tag=None, copy_wb=False, tag_wb=True):
    """The settings to use for one photo, or None to leave it out."""
    if own and mode != CURRENT_ALL:
        return own
    if mode == OWN_ONLY:
        return None
    s = copy.deepcopy(current)
    if not copy_wb:                       # the current photo's picked neutral / exposure aren't this photo's
        d = C.default_params()
        params = C.merge_params(s.get("params"))
        for k in PER_PHOTO:
            params[k] = copy.deepcopy(d[k])
        s["params"] = params
    if tag_wb and tag and H.is_raw(Path(src)):
        wb = LB.FILTERS.get(tag, (None, None))[1]
        if wb and wb in core.RAW_WB_CHOICES:
            s["raw_wb"] = wb
    return s


def plan(entries, current, mode, copy_wb=False, tag_wb=True, out_dir=None, ext=".tif", skip_existing=True):
    """[(src, settings, out)] for the photos that will be developed, and the
    counts of photos left out: {"no_settings": n, "exists": n}."""
    todo, left = [], {"no_settings": 0, "exists": 0}
    seen = set()
    for e in entries:
        src, own = source_for(e)
        s = settings_for(src, own, current, mode, e.get("tag"), copy_wb, tag_wb)
        if s is None:
            left["no_settings"] += 1
            continue
        out = out_path(src, s, out_dir, V.out_suffix(src, V.ffmpeg()) if V.is_video(src) else ext)
        if str(out).lower() in seen:
            continue
        seen.add(str(out).lower())
        if skip_existing and out.exists():
            left["exists"] += 1
            continue
        todo.append((src, s, out))
    return todo, left


def develop_one(src, settings, out, hotpixel_map=None, dt=None, stop=None):
    """Load, colour and save one photo at full size. Returns the saved path."""
    src, out = Path(src), Path(out)
    if out.resolve() == src.resolve():
        raise ValueError("would overwrite the photo itself")
    if V.is_video(src):
        note = V.export_with_settings(src, settings, out, stop=stop)
        if note.startswith("stopped"):
            raise RuntimeError("stopped")
        return out
    params = C.merge_params(copy.deepcopy(settings.get("params") or {}))
    raw_wb = core.RAW_WB_CHOICES.get(settings.get("raw_wb"), "as-shot")
    use_dt = (RAW_ENGINES.get(settings.get("engine"), "unveil") == "darktable" and H.is_raw(src) and dt is not None)
    headroom = C.RAW_HEADROOM if H.is_raw(src) else 1.0
    if use_dt:
        hl = DT.HIGHLIGHT_MODES.get(settings.get("highlights"), 5)
        img, _ = dt.develop(src, hotpixel_map, raw_wb, exposure=DT_BASE_EV + float(params.get("exposure", 0))
                            - math.log2(headroom), highlights=hl)
        params["exposure"] = 0.0                       # Darktable applied it already
    else:
        img, _ = C.load_photo(src, hotpixel_map, raw_wb=raw_wb, headroom=headroom)
    result = render(img, params, settings.get("steps") or [], src, headroom)
    out.parent.mkdir(parents=True, exist_ok=True)
    C.save_result(out, result, src)
    return out


def render(base, params, action_steps, src, headroom=1.0, meta=None, dust=None, progress=None, extras=None):
    """A developed photo -> the finished full-size photo (float RGB), exactly as Develop:
    dust, flat field, lens, spots, straighten / tilt / crop, then the recipe with this
    photo's noise model and the masks placed on it."""
    from . import dustmap as DM
    from . import lenses as LN
    meta = meta if meta is not None else LN.meta_for(src)
    if dust is None:
        dust = DM.spots_for(base, src) if params.get("auto_dust") else []
    ex = extras if extras is not None else LN.prepare_extras(params, meta)
    stages = {}
    work = C.prepare(base, params, dust, ex, stages)
    steps = C.build_steps(params, action_steps, headroom)
    h, w = work.shape[:2]
    s = min(1.0, 900 / max(w, h))
    analysis = C.to_float(cv2.resize(work, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA))
    ctx = C.measure(steps, analysis, w, C.mask_context(params, base.shape[1], base.shape[0], ex.get("focal35")))
    if params.get("nr_lum") or params.get("nr_color"):
        ctx["nlf"] = LN.noise_model(stages.get("lens", work), meta)   # measured before spots and crop, as Develop
    return C.render_full(work, steps, ctx, progress=progress)


def develop_many(todo, hotpixel_map=None, dt=None, stop=None, progress=None):
    """Develop every (src, settings, out). progress(i, n, src, error_or_None).
    Returns (done, failed) where failed is [(src, error text)]."""
    done, failed = [], []
    n = len(todo)
    for i, (src, settings, out) in enumerate(todo):
        if stop is not None and stop.is_set():
            break
        err = None
        try:
            done.append(develop_one(src, settings, out, hotpixel_map, dt, stop))
        except Exception as e:                     # one bad photo doesn't stop the rest
            err = str(e) or type(e).__name__
            failed.append((src, err))
            core.alog(f"Batch develop: {src} failed: {err}", "warning", exc=True)
        if progress:
            progress(i + 1, n, src, err)
    return done, failed
