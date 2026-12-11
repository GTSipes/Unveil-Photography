"""Videos in Develop: show one frame, and give a whole video a look.

The look is the same recipe Develop uses for photos. Automatic steps (Auto
Levels and the like) are measured once, on frames spread through the clip,
and then used for every frame, so the colours don't flicker as the scene
changes. Frames are coloured in parallel and written with ffmpeg (H.264 MP4,
sound kept from the source). Without ffmpeg OpenCV writes the video, with no sound.
No GUI here: the Develop tab and Batch Develop call these functions."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .core import C, H

VIDEO_EXTS = H.VIDEO_EXTS
ANALYSIS_W = 900          # width of the frames the automatic steps are measured on
SAMPLES = 8               # frames spread through the clip for that
CRF = 16                  # H.264 quality: visually lossless for 720p footage


def is_video(path):
    return Path(path).suffix.lower() in VIDEO_EXTS


def ffmpeg_candidates():
    """Where ffmpeg usually is when it isn't on PATH yet (a program started from
    Explorer keeps the PATH from sign-in, so a fresh winget install isn't on it)."""
    if os.name != "nt":
        return ["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
    out = [os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Links\ffmpeg.exe")]
    pk = Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages"))
    try:                                            # winget's own copy, e.g. Gyan.FFmpeg.Essentials_*/ffmpeg-*/bin
        out += [str(x) for x in sorted(pk.glob("*FFmpeg*/*/bin/ffmpeg.exe"), reverse=True)]
    except OSError:
        pass
    out += [r"C:\ffmpeg\bin\ffmpeg.exe", r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
            os.path.expandvars(r"%ProgramData%\chocolatey\bin\ffmpeg.exe"),
            os.path.expanduser(r"~\scoop\shims\ffmpeg.exe")]
    return out


def ffmpeg():
    """ffmpeg's path: set in Settings (UNVEIL_FFMPEG), on PATH, or a usual install place."""
    p = os.environ.get("UNVEIL_FFMPEG")
    if p and Path(p).is_file():
        return p
    p = shutil.which("ffmpeg")
    if p:
        return p
    return next((c for c in ffmpeg_candidates() if Path(c).is_file()), None)


def info(path):
    """{"frames", "fps", "width", "height", "seconds"} or raises ValueError."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"can't open {Path(path).name} as a video")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 24.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            ok, fr = cap.read()
            if not ok:
                raise ValueError(f"{Path(path).name} has no readable frames")
            h, w = fr.shape[:2]
        return {"frames": max(n, 1), "fps": fps, "width": w, "height": h, "seconds": n / fps if n else 0.0}
    finally:
        cap.release()


def read_frame(path, index):
    """One frame (RGB uint8). index is clamped to the clip; seeking falls back
    to reading forward when the file's index is unreliable."""
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        index = max(0, min(int(index), max(0, n - 1)))
        if index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, fr = cap.read()
        if not ok and index:                         # some files can't seek: read from the start
            cap.release()
            cap = cv2.VideoCapture(str(path))
            for _ in range(index + 1):
                ok, fr = cap.read()
                if not ok:
                    break
        if not ok or fr is None:
            raise ValueError(f"couldn't read frame {index} of {Path(path).name}")
        return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def analysis_strip(path, samples=SAMPLES):
    """Frames spread through the clip, shrunk to ANALYSIS_W wide and stacked on
    top of each other (float, 0-1): what the automatic steps are measured on.
    Stacking keeps the width, so size-dependent steps measure correctly."""
    n = info(path)["frames"]
    idx = sorted({int(n * (i + 0.5) / samples) for i in range(samples)})
    rows = []
    for i in idx:
        try:
            fr = read_frame(path, i)
        except ValueError:
            continue
        h, w = fr.shape[:2]
        s = min(1.0, ANALYSIS_W / w)
        rows.append(cv2.resize(fr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA))
    if not rows:
        raise ValueError(f"{Path(path).name} has no readable frames")
    w0 = rows[0].shape[1]
    rows = [r if r.shape[1] == w0 else cv2.resize(r, (w0, r.shape[0])) for r in rows]
    return C.to_float(np.vstack(rows))


def colour_frame(rgb, steps, ctx):
    """One frame with the look (RGB uint8 in, BGR uint8 out, ready for writing)."""
    out = C.render_full(rgb, steps, ctx, rows=rgb.shape[0], workers=1)   # frames already run in parallel
    return cv2.cvtColor((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def out_suffix(src, ff=None):
    """MP4 with ffmpeg; without it AVI (Motion JPEG) for AVI sources, else MP4."""
    if ff:
        return ".mp4"
    return ".avi" if Path(src).suffix.lower() == ".avi" else ".mp4"


def _encoder_args(ff, w, h, fps):
    args = H._h264_args(ff, w, h, fps, CRF)
    if "libx264" in args:            # quicker export; quality is set by CRF, not the preset
        args[args.index("-preset") + 1] = "veryfast"
    return args + ["-movflags", "+faststart"]


def export(src, out, steps, ctx, progress=None, stop=None, workers=None, trim=None):
    """Give every frame of `src` the look and write `out`. Returns a note for the
    user ("" when all went well). progress(done, total). stop: threading.Event.
    trim: (first frame, last frame) to keep only part of the video (sound follows)."""
    src, out = Path(src), Path(out)
    if out.resolve() == src.resolve():
        raise ValueError("would overwrite the video itself")
    meta = info(src)
    n, fps, w, h = meta["frames"], meta["fps"], meta["width"], meta["height"]
    f0, f1 = 0, n - 1
    if trim:
        f0 = max(0, min(int(trim[0]), n - 1))
        f1 = max(f0, min(int(trim[1]) if trim[1] is not None else n - 1, n - 1))
    trimmed = (f0, f1) != (0, n - 1)
    n = f1 - f0 + 1
    ff = ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".part" + out.suffix)
    tmp_dir = Path(tempfile.mkdtemp(prefix="unveil_video_"))
    tmp = tmp_dir / ("video" + out.suffix)
    note = ""
    if ff:
        proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                 "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
                                 *_encoder_args(ff, w, h, fps), str(tmp)],
                                stdin=subprocess.PIPE, stderr=subprocess.PIPE, **H._no_window())

        def write(fr):
            proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    else:
        fourcc = cv2.VideoWriter_fourcc(*("MJPG" if out.suffix.lower() == ".avi" else "mp4v"))
        vw = cv2.VideoWriter(str(tmp), fourcc, fps, (w, h))
        if not vw.isOpened():
            raise RuntimeError("OpenCV can't write this video format - install ffmpeg (Settings tab)")

        def write(fr):
            vw.write(fr)
        note = "no sound - install ffmpeg (Settings tab) to keep it"

    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    cap = cv2.VideoCapture(str(src))
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        got = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
        if got != f0:                                   # seeking isn't exact in every format: read up to it
            cap.release()
            cap = cv2.VideoCapture(str(src))
            for _ in range(f0):
                if not cap.grab():
                    break
    done, stopped, read = 0, False, 0
    try:
        with ThreadPoolExecutor(workers, thread_name_prefix="video") as pool:
            pending = deque()
            while True:
                if stop is not None and stop.is_set():
                    stopped = True
                    break
                ok, fr = cap.read() if read < n else (False, None)
                read += ok
                if ok:
                    if fr.shape[:2] != (h, w):
                        fr = cv2.resize(fr, (w, h))
                    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                    pending.append(pool.submit(colour_frame, rgb, steps, ctx))
                # keep about two frames per worker in flight; write in order
                while pending and (not ok or len(pending) >= 2 * workers):
                    write(pending.popleft().result())
                    done += 1
                    if progress and (done % 12 == 0 or done == n):
                        progress(done, max(n, done))
                if not ok:
                    break
            for f in pending:
                f.cancel()
    finally:
        cap.release()
        if ff:
            try:
                proc.stdin.close()
            except OSError:
                pass
            err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
            proc.wait()
        else:
            vw.release()
    try:
        if stopped:
            return "stopped"
        if ff:
            if proc.returncode != 0 or not tmp.exists():
                raise RuntimeError(f"ffmpeg couldn't encode the video: {err[-300:] or proc.returncode}")
            # the source's sound: copied as it is, or converted to AAC when MP4 can't hold it (D90: PCM)
            cut = ["-ss", f"{f0 / fps:.3f}", "-t", f"{n / fps:.3f}"] if trimmed else []
            mux = [ff, "-y", "-loglevel", "error", "-i", str(tmp), *cut, "-i", str(src),
                   "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-shortest"]
            # MP4: AAC, the sound every player handles (the D90 records PCM, which many players
            # won't play from an MP4); other containers: copied as it is when possible
            tries = ([["-c:a", "aac", "-b:a", "192k"]] if out.suffix.lower() in (".mp4", ".m4v", ".mov")
                     else [["-c:a", "copy"], ["-c:a", "aac", "-b:a", "192k"]])
            for a in tries:
                r = subprocess.run(mux + a + [str(part)], capture_output=True, **H._no_window())
                if r.returncode == 0:
                    break
            if r.returncode != 0:
                shutil.copyfile(str(tmp), str(part))
                note = "couldn't copy the sound - saved without it"
        else:
            shutil.copyfile(str(tmp), str(part))
        os.replace(str(part), str(out))
        return note
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if part.exists():
            try:
                part.unlink()
            except OSError:
                pass


def export_with_settings(src, settings, out, progress=None, stop=None):
    """Batch Develop: export a video with saved Develop settings (and its saved trim)."""
    params = C.merge_params(settings.get("params") or {})
    steps = C.build_steps(params, settings.get("steps") or [])
    meta = info(src)
    vc = video_context(src, params, meta)
    ctx = C.measure(steps, analysis_strip(src), meta["width"], vc)
    return export(src, out, steps, ctx, progress, stop, trim=settings.get("trim"))


def video_context(src, params, meta=None):
    """Noise model (measured on a frame) and mask placement for a video's frames."""
    meta = meta or info(src)
    out = C.mask_context(params, meta["width"], meta["height"])
    if params.get("nr_lum") or params.get("nr_color"):
        try:
            import ir_noise as N
            out["nlf"] = N.fit(N.measure(read_frame(src, int(meta["frames"] * 0.3))))
        except Exception:
            pass
    return out

