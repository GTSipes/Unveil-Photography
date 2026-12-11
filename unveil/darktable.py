"""Raw development with darktable-cli (no darktable window).

Unveil hands Darktable a *cleaned* DNG (hot pixels repaired with the camera's
map, the chosen filter white balance stored as "as shot"), plus a small XMP
sidecar holding only the settings Unveil controls:

  - exposure (raw stage, so highlights keep their headroom)
  - highlight reconstruction method (inpaint opposed, segmentation, ...)
  - lens correction on/off isn't offered: its settings format changes between
    Darktable versions and can't be checked here.

Darktable's own looks (sigmoid/filmic, colour calibration, auto exposure) are
switched off, so the result is a plain 16-bit sRGB TIFF that Unveil colours
exactly like its own RAW renders. Module settings are written in the binary
layout Darktable 5.x uses (checked against darktable 5.6.2's own XMP):

  exposure    v7: int mode, float black, float exposure, float percentile,
                  float target, int compensate_bias, int compensate_hilite
  highlights  v4: int mode, then 11 values kept at Darktable's defaults

Nothing here imports a GUI toolkit.
"""
from __future__ import annotations

import hashlib
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

HIGHLIGHT_MODES = {                       # name shown -> Darktable's mode number
    "Inpaint opposed (default)": 5,
    "Segmentation (big areas)": 4,
    "Guided laplacians": 3,
    "Reconstruct colour": 2,
    "Clip (no recovery)": 0,
}
_HL_DEFAULT = bytes.fromhex("050000000000803f00000000000000000000803f000000001e00000006000000"
                            "cdcccc3e000000400000000000000000")
_BLEND = "gz11eJxjYIAACQYYOOHEgAZY0QWAgBGLGANDgz0Ej1Q+dcF/IADRAGpyHQU="
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def find_cli(saved=""):
    """darktable-cli: the path set in Settings, else the usual places."""
    if saved and Path(saved).is_file():
        return saved
    p = shutil.which("darktable-cli")
    if p:
        return p
    for c in (r"C:\Program Files\darktable\bin\darktable-cli.exe", "/usr/bin/darktable-cli",
              "/app/bin/darktable-cli", "/Applications/darktable.app/Contents/MacOS/darktable-cli"):
        if Path(c).is_file():
            return c
    return ""


def version(cli):
    try:
        out = subprocess.run([cli, "--version"], capture_output=True, text=True, timeout=60,
                             creationflags=NO_WINDOW).stdout
        return out.split("\n", 1)[0].strip()
    except Exception as e:                       # noqa: BLE001
        return f"not working ({e})"


def exposure_params(ev):
    return struct.pack("<iffffii", 0, -0.000244140625, float(ev), 50.0, -4.0, 0, 1)


def highlight_params(mode):
    return struct.pack("<i", int(mode)) + _HL_DEFAULT[4:]


def _li(num, op, ver, params, enabled=1):
    return (f'     <rdf:li darktable:num="{num}" darktable:operation="{op}" darktable:enabled="{enabled}"'
            f' darktable:modversion="{ver}" darktable:params="{params.hex()}" darktable:multi_name=""'
            f' darktable:multi_name_hand_edited="0" darktable:multi_priority="0"'
            f' darktable:blendop_version="14" darktable:blendop_params="{_BLEND}"/>')


def make_xmp(name, exposure=0.0, highlights=5):
    """XMP sidecar text: exposure + highlight method; Darktable's auto looks off."""
    items = [_li(0, "highlights", 4, highlight_params(highlights)),
             _li(1, "exposure", 7, exposure_params(exposure))]
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
    xmlns:darktable="http://darktable.sf.net/"
   xmpMM:DerivedFrom="{name}"
   darktable:xmp_version="5"
   darktable:raw_params="0"
   darktable:auto_presets_applied="1"
   darktable:history_end="{len(items)}"
   darktable:iop_order_version="4">
   <darktable:masks_history><rdf:Seq/></darktable:masks_history>
   <darktable:history>
    <rdf:Seq>
{chr(10).join(items)}
    </rdf:Seq>
   </darktable:history>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


class Darktable:
    """Renders through darktable-cli with a private config folder, so the
    user's own Darktable settings and library are never touched."""

    def __init__(self, cli, work_dir):
        self.cli = cli
        self.dir = Path(work_dir)
        self.conf = self.dir / "config"
        self.cache = self.dir / "cache"
        for d in (self.conf, self.cache):
            d.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.slots = queue.Queue()                  # config folders free to render with
        self.slots.put(self.conf)
        self.parallel = 1

    def set_parallel(self, n):
        """Let n darktable-cli runs go at once. Each needs its own config folder (Darktable
        locks the one it uses); the extra ones are made on first use next to the first."""
        n = max(1, min(4, int(n)))
        while self.parallel < n:
            self.parallel += 1
            d = self.dir / f"config_{self.parallel}"
            d.mkdir(parents=True, exist_ok=True)
            rc = self.conf / "darktablerc"
            if rc.is_file() and not (d / "darktablerc").exists():
                try:
                    shutil.copy2(rc, d / "darktablerc")
                except OSError:
                    pass
            self.slots.put(d)
        return self.parallel

    # ---------------------------------------------------------- cleaned DNG
    def cleaned_dng(self, src, hotpixel_map=None, raw_wb="as-shot", log=None):
        """A hot-pixel-repaired DNG of a RAW photo with the chosen white balance
        as its "as shot" value (cached; the original is only read)."""
        import ir_hotpixel_fix as H
        src = Path(src)
        st = src.stat()
        mp = Path(hotpixel_map) if hotpixel_map else None
        mkey = f"{mp}|{mp.stat().st_mtime}" if mp and mp.is_file() else ""
        key = hashlib.md5(f"{src}|{st.st_size}|{st.st_mtime}|{mkey}|{raw_wb}".encode()).hexdigest()[:16]
        out = self.cache / f"{src.stem}_{key}.dng"
        if out.is_file():
            return out
        if src.suffix.lower() == ".dng" and not mkey and raw_wb == "as-shot":
            return src
        fr = H.RawFrame(src)
        try:
            if not fr.bayer:
                return src                          # not a Bayer RAW: let Darktable read it as is
            mask = None
            if mp and mp.is_file():
                import numpy as np
                maps, _ = H.load_map(str(mp))
                mask = np.zeros(fr.mosaic.shape, bool)
                m = maps.get(fr.key)
                if m is not None and m.shape == fr.mosaic.shape:
                    mask |= m
                im = maps.get(fr.key + H.INTERMITTENT)
                if im is not None and im.shape == fr.mosaic.shape:
                    mask |= H.intermittent_raw(fr, im & ~mask)
                H.repair_raw(fr, mask)
                H.clamp_impulses(fr.mosaic)
            wb = H.resolve_wb(fr.raw, H.parse_raw_wb(raw_wb))
            tmp = out.with_suffix(".part.dng")
            H.write_dng(tmp, fr, src, wb=wb)
            tmp.replace(out)
        finally:
            fr.close()
        self._prune()
        return out

    def _prune(self, keep_mb=4000):
        files = sorted(self.cache.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        total = 0
        for f in files:
            total += f.stat().st_size
            if total > keep_mb * 1e6:
                try:
                    f.unlink()
                except OSError:
                    pass

    # ---------------------------------------------------------- render
    def render(self, raw_path, out_tif, exposure=0.0, highlights=5, max_size=0, timeout=900):
        """Develop raw_path into a 16-bit sRGB TIFF. Returns (path, seconds, log)."""
        raw_path, out_tif = Path(raw_path), Path(out_tif)
        xmp = self.cache / (out_tif.stem + ".xmp")
        xmp.write_text(make_xmp(raw_path.name, exposure, highlights), encoding="utf-8")
        if out_tif.exists():
            out_tif.unlink()
        # darktable-cli reads the output name as a pattern: forward slashes only, no extension doubling
        cmd = [self.cli, raw_path.as_posix(), xmp.as_posix(), out_tif.as_posix(),
               "--apply-custom-presets", "false", "--hq", "true", "--upscale", "false"]
        if max_size:
            cmd += ["--width", str(int(max_size)), "--height", str(int(max_size))]
        conf = self.slots.get()                     # waits for a free config folder
        cmd += ["--core", "--configdir", conf.as_posix(),
                "--conf", "plugins/imageio/format/tiff/bpp=16",
                "--conf", "plugins/imageio/format/tiff/compress=0",
                "--conf", "plugins/darkroom/workflow=none",
                "--conf", "plugins/darkroom/chromatic-adaptation=legacy"]
        t0 = time.time()
        try:                                        # one darktable per config folder (it locks it)
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
        finally:
            self.slots.put(conf)
        log = (p.stdout + p.stderr)[-2000:]
        if p.returncode != 0 or not out_tif.is_file():
            raise RuntimeError(f"darktable-cli failed (code {p.returncode}): {log.strip()[-400:]}")
        return out_tif, time.time() - t0, log

    def develop(self, src, hotpixel_map=None, raw_wb="as-shot", exposure=0.0, highlights=5, max_size=0,
                denoise=True):
        """Cleaned DNG -> Darktable -> uint16 RGB array (cached by settings). denoise
        applies Unveil's own noise reduction, as on its own RAW renders."""
        import cv2
        import ir_hotpixel_fix as H
        dng = self.cleaned_dng(src, hotpixel_map, raw_wb)
        key = hashlib.md5(f"{dng}|{exposure:.3f}|{highlights}|{max_size}|dn{int(bool(denoise))}".encode()).hexdigest()[:12]
        out = self.cache / f"{Path(src).stem}_{key}.tif"
        secs = 0.0
        if out.is_file():                             # cached: already denoised
            img = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), {"darktable": True, "secs": 0.0, "dng": str(dng),
                                                                "tif": str(out), "cached": True}
        raw_out = out.with_name(out.stem + "_dt.tif")
        _, secs, _ = self.render(dng, raw_out, exposure, highlights, max_size)
        img = cv2.imread(str(raw_out), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"can't read Darktable's output {raw_out}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if denoise:
            img = H.denoise(img, 1.0, 1.0)
        tmp = out.with_name(out.stem + "_part.tif")
        if cv2.imwrite(str(tmp), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
            tmp.replace(out)                          # keep the finished (denoised) result
        try:
            raw_out.unlink()
        except OSError:
            pass
        return img, {"darktable": True, "secs": round(secs, 1), "dng": str(dng), "tif": str(out)}


def default_dir():
    import ir_hotpixel_fix as H
    return H.app_data_dir() / "darktable"


if __name__ == "__main__":                      # quick check: python -m unveil.darktable photo.NEF
    here = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(here))
    dt = Darktable(find_cli(), default_dir())
    print(version(dt.cli))
    img, info = dt.develop(sys.argv[1], here / "hotpixels_D90.npz", "590", max_size=1200)
    print(img.shape, img.dtype, info)
