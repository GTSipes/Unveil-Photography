"""Optional graphics-card (OpenCL) help, for the few steps where it is quicker.

Measured on an AMD Radeon 780M-class integrated GPU against 16 CPU threads, copies
to and from the card included: the box filters of the guided filter (Develop's
edge-aware smoothing) about 2x quicker. Noise reduction as a whole was not quicker
(its pyramid is, but measuring the noise needs every level copied back), and the
rest - blurs, colour conversions, resizing, warping - was slower because of the
copying, so all of that stays on the CPU.

Off unless the user turns it on (Settings > "Use the graphics card"). If the card
or its driver fails, Unveil says so in the log and carries on with the CPU for the
rest of the session. Results can differ from the CPU's in the last decimal places.
"""
import threading

import cv2
import numpy as np

_STATE = {"on": False, "ok": None, "name": "", "error": ""}
_LOCK = threading.Lock()            # one job on the card at a time (it is one device)
MIN_PIXELS = 1_000_000              # smaller images: the copying costs more than it saves


def available():
    """(usable, description) - checked once per session."""
    if _STATE["ok"] is None:
        try:
            ok = bool(cv2.ocl.haveOpenCL())
            if ok:
                cv2.ocl.setUseOpenCL(True)
                d = cv2.ocl.Device.getDefault()
                _STATE["name"] = f"{d.name()} ({d.vendorName().split(',')[0]})"
                ok = bool(cv2.ocl.useOpenCL())
            _STATE["ok"] = ok
            if not ok:
                _STATE["error"] = "no OpenCL graphics driver found"
        except Exception as e:                      # driver problems must never stop Unveil
            _STATE["ok"] = False
            _STATE["error"] = str(e) or type(e).__name__
    return _STATE["ok"], (_STATE["name"] if _STATE["ok"] else _STATE["error"])


def set_enabled(on):
    _STATE["on"] = bool(on)


def enabled():
    return _STATE["on"] and available()[0]


def _failed(e):
    """Give up on the card for this session; the caller redoes the work on the CPU."""
    _STATE["ok"] = False
    _STATE["error"] = f"stopped after an error: {e}"
    try:
        from unveil import core
        core.alog(f"Graphics card turned off for this session: {e}", "warning")
    except Exception:
        pass


def box_mean(x, k, border):
    """cv2.boxFilter on the card, or None to say 'do it on the CPU'."""
    if not enabled() or x.size < MIN_PIXELS:
        return None
    try:
        with _LOCK:
            return cv2.boxFilter(cv2.UMat(np.ascontiguousarray(x)), -1, (k, k), borderType=border).get()
    except Exception as e:
        _failed(e)
        return None


def guided_exact(guide, srcs, r, eps):
    """He et al.'s guided filter (grey guide, radius r, every pixel) with all the
    in-between images kept on the card: the photo goes up once and the result
    comes back once. Returns a list like srcs, or None to say 'use the CPU'."""
    if not enabled() or guide.size < MIN_PIXELS:
        return None
    k = 2 * int(r) + 1
    bd = cv2.BORDER_REFLECT

    def box(u):
        return cv2.boxFilter(u, -1, (k, k), borderType=bd)
    try:
        with _LOCK:
            I = cv2.UMat(np.ascontiguousarray(guide, np.float32))
            mi = box(I)
            var = cv2.subtract(box(cv2.multiply(I, I)), cv2.multiply(mi, mi))
            den = cv2.add(var, float(eps))
            outs = []
            for p in srcs:
                if p is guide:
                    mp, cov = mi, var
                else:
                    P = cv2.UMat(np.ascontiguousarray(p, np.float32))
                    mp = box(P)
                    cov = cv2.subtract(box(cv2.multiply(I, P)), cv2.multiply(mi, mp))
                a = cv2.divide(cov, den)
                b = cv2.subtract(mp, cv2.multiply(a, mi))
                outs.append(cv2.add(cv2.multiply(box(a), I), box(b)).get())
            return outs
    except Exception as e:
        _failed(e)
        return None
