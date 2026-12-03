"""
IR Hotpixel Cleaner - point-and-click front end for ir_hotpixel_fix.py

Double-click this file to open it (keep it in the same folder as
ir_hotpixel_fix.py and hotpixels_D90.npz). Pick an input folder and an
output folder, then press Clean. All cleaning is done by ir_hotpixel_fix.py,
so the window and the command line always give identical results.
"""
import json
import os
import queue
import sys
import threading
import time
import re
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ir_hotpixel_fix as H  # noqa: E402  (needs the path above)

APP_NAME = "IR Hotpixel Cleaner"
FRAME_COUNTER = re.compile(r"^\s*\d+/\d+ frames\s*$")
NOISE_PRESETS = {                      # label -> (--nr, --nr-chroma)
    "Off": (0.0, 0.0),
    "Light": (0.6, 0.8),
    "Normal": (1.0, 1.0),
    "Strong": (1.8, 1.5),
}
RAW_FORMATS = {"TIFF (16-bit)": "tif", "DNG (stays raw)": "dng", "TIFF + DNG (both)": "tif+dng",
               "PNG (16-bit)": "png", "JPEG": "jpg"}
DEFAULTS = {
    "input": "", "output": "", "map": str(HERE / "hotpixels_D90.npz"),
    "recursive": False, "raw_format": "TIFF (16-bit)", "bright_stops": 0.0,
    "noise": "Normal", "detect_each": False, "workers": 0, "new_only": True,
    "skip_existing": True, "diagnostics": False, "diag_note": "", "drag_drop": True,
    "raw_wb": "As shot (camera)", "layout": "Folder per camera folder",
}
# How cleaned files are arranged in the output folder (names shown -> script values)
LAYOUT_CHOICES = {"Folder per camera folder": "folders", "Folder name in file name": "prefix",
                  "All in one folder": "flat"}
# RAW white balance choices (names shown -> script values); see RAW_WB_PRESETS in the script
RAW_WB_CHOICES = {"As shot (camera)": "as-shot", "Auto (each photo)": "auto",
                  "LifePixel Super Color 590nm": "590", "Hoya R72 infrared": "r72"}


# ============================================================ logic (no GUI)
def settings_path():
    """Windows: %APPDATA%\\IR Hotpixel Cleaner; Linux: ~/.config/ir-hotpixel-cleaner."""
    return H.app_data_dir() / "settings.json"


def load_settings():
    s = dict(DEFAULTS)
    try:
        s.update(json.loads(settings_path().read_text(encoding="utf-8")))
    except Exception:
        pass
    return s


def save_settings(s):
    try:
        p = settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(s, indent=2), encoding="utf-8")
    except Exception:
        pass


# ------------------------------------------------------------------ queue
QUEUE_KEYS = ("input", "output", "map", "recursive", "layout", "raw_format", "raw_wb", "bright_stops", "noise",
              "detect_each", "workers", "skip_existing", "diagnostics", "diag_note")


def queue_path():
    return settings_path().with_name("queue.json")


def load_queue():
    try:
        jobs = json.loads(queue_path().read_text(encoding="utf-8"))
        return [j for j in jobs if isinstance(j, dict) and "settings" in j]
    except Exception:
        return []


def save_queue(jobs):
    try:
        p = queue_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        keep = [{k: j[k] for k in ("id", "settings", "files", "added") if k in j} for j in jobs]
        p.write_text(json.dumps(keep, indent=2), encoding="utf-8")
    except Exception:
        pass


def make_job(s, files=None):
    """A queued set: a snapshot of the window's settings (and picked files)."""
    import uuid
    return {"id": uuid.uuid4().hex[:8], "settings": {k: s.get(k, DEFAULTS.get(k)) for k in QUEUE_KEYS},
            "files": [str(f) for f in (files or [])], "added": time.strftime("%Y-%m-%d %H:%M")}


def job_summary(job):
    """(what, output, options) texts describing a queued set."""
    s, files = job["settings"], job.get("files") or []
    if files:
        what = f"{len(files)} picked file{'s' if len(files) != 1 else ''}"
    else:
        what = (Path(s["input"]).name or s["input"]) + (" + subfolders" if s.get("recursive") else "")
    fmt = " + ".join({"tif": "TIFF", "dng": "DNG", "png": "PNG", "jpg": "JPEG"}.get(x, x.upper())
                     for x in RAW_FORMATS.get(s.get("raw_format"), "tif").split("+"))
    opts = [f"RAW: {fmt}"]
    if RAW_WB_CHOICES.get(s.get("raw_wb"), "as-shot") != "as-shot":
        opts.append(f"WB {s.get('raw_wb')}")
    if fmt != "DNG":
        opts.append(f"noise {s.get('noise', 'Normal').lower()}")
        st = float(s.get("bright_stops") or 0)
        if st:
            opts.append(f"{st:+.1f} stops")
    if s.get("detect_each"):
        opts.append("one-off pixels")
    if s.get("skip_existing"):
        opts.append("skip cleaned")
    if s.get("diagnostics"):
        opts.append("diagnostics")
    out = Path(s["output"]).name or s["output"]
    return what, out, ", ".join(opts)


def build_args(s, mode="fix", set_global=True):
    """Turn the window's settings into the script's own options."""
    nr, nrc = NOISE_PRESETS.get(s["noise"], NOISE_PRESETS["Normal"])
    argv = [mode, s["input"], "--out", s["output"], "--map", s["map"],
            "--raw-output", RAW_FORMATS.get(s["raw_format"], "tif"),
            "--raw-wb", RAW_WB_CHOICES.get(s.get("raw_wb"), "as-shot"),
            "--layout", LAYOUT_CHOICES.get(s.get("layout"), "folders"),
            "--bright", f"{2 ** float(s['bright_stops']):.4f}",
            "--nr", str(nr), "--nr-chroma", str(nrc),
            "--workers", str(int(s["workers"]))]
    if s["recursive"]:
        argv.append("--recursive")
    if s["detect_each"]:
        argv.append("--detect-each")
    if s.get("skip_existing") and mode == "fix":
        argv.append("--skip-existing")
    if s.get("diagnostics"):
        argv += ["--diagnostics", "--diag-note", s.get("diag_note", "")]
    if mode == "watch" and s["new_only"]:
        argv.append("--new-only")
    args = H.build_parser().parse_args(argv)
    if set_global:                       # only for a real run: checks must not disturb one in progress
        H.ARGS = args
    return args


def check_settings(s, files=None):
    """Return an error message, or None if the settings can be used."""
    if files:
        if not s["output"]:
            return "Choose an output folder."
        return None
    if not s["input"] or not Path(s["input"]).is_dir():
        return "Choose an input folder that exists, or add files to clean."
    if not s["output"]:
        return "Choose an output folder."
    try:
        if Path(s["output"]).resolve() == Path(s["input"]).resolve():
            return "Choose an output folder different from the input folder."
    except OSError:
        pass
    return None


def load_maps(s, log):
    if s["map"] and Path(s["map"]).is_file():
        maps, _ = H.load_map(s["map"])
        log(f"Using hot-pixel map {Path(s['map']).name} ({', '.join(maps)})")
        return maps
    log("No hot-pixel map found - each file is checked on its own (less reliable).")
    return {}


def find_files(s):
    exts = H.RGB_EXTS | H.RAW_EXTS | H.VIDEO_EXTS
    folder = Path(s["input"])
    it = folder.rglob("*") if s["recursive"] else folder.iterdir()
    files = []
    for p in it:
        try:
            if p.is_file() and p.suffix.lower() in exts and not H.is_inside(p, s["output"]):
                files.append(p)
        except OSError:
            pass
    return sorted(files)




def plan_set(s, model):
    """What a set would clean: the files left after skipping already-cleaned
    ones, scanned and ordered. Used for estimates (no files are written)."""
    args = build_args(s, "fix", set_global=False)
    out_dir = Path(s["output"])
    if s.get("_files"):
        files = [Path(f) for f in s["_files"] if Path(f).is_file() and not H.is_inside(f, s["output"])]
    else:
        files = find_files(s) if Path(s["input"]).is_dir() else []
    found, already = len(files), []
    if files and s.get("skip_existing"):
        files, already = H.split_done(files, args, out_dir, H.History(out_dir))
    n = (args.workers or H.auto_workers(files)) if files else 1
    items = H.plan_order(H.scan_files(files, args), model) if files else []
    return {"items": items, "workers": n, "out_dir": out_dir, "found": found, "already": len(already)}


def job_files(job):
    """(prepared settings, every photo/video the set covers) - before skipping
    already-cleaned files, since a file is in the set either way."""
    files = job.get("files") or []
    st = Runner.prepare(job["settings"], "fix", files)
    if st.get("_files"):
        found = [Path(f) for f in st["_files"] if Path(f).is_file() and not H.is_inside(f, st["output"])]
    else:
        found = find_files(st) if st["input"] and Path(st["input"]).is_dir() else []
    return st, found


def _key(p):
    try:
        return os.path.normcase(str(Path(p).resolve()))
    except OSError:
        return os.path.normcase(os.path.abspath(p))


def queue_overlaps(jobs, stop=None):
    """Files that more than one queued set would clean.
    Returns groups: [{"folder", "names", "sets", "same_output"}] where
    same_output lists the set numbers that would write the very same cleaned file."""
    where = {}                                   # file -> [(set number, cleaned-file paths)]
    for num, job in enumerate(jobs, 1):
        if stop is not None and stop.is_set():
            return []
        try:
            st, found = job_files(job)
            args = build_args(st, "fix", set_global=False)
        except Exception:
            continue
        for f in found:
            outs = {_key(o) for o in H.expected_outputs(f, args, Path(st["output"]))}
            where.setdefault(_key(f), (f, []))[1].append((num, outs))
    groups = {}
    for _, (f, uses) in where.items():
        if len({n for n, _ in uses}) < 2:
            continue
        sets = tuple(sorted({n for n, _ in uses}))
        same = set()
        for i, (a, oa) in enumerate(uses):
            for b, ob in uses[i + 1:]:
                if oa & ob:
                    same.update((a, b))
        g = groups.setdefault((str(Path(f).parent), sets, tuple(sorted(same))),
                              {"folder": str(Path(f).parent), "names": [], "sets": sets, "same_output": sorted(same)})
        g["names"].append(Path(f).name)
    out = sorted(groups.values(), key=lambda g: (g["sets"], g["folder"]))
    for g in out:
        g["names"].sort()
    return out


def _and(nums):
    nums = [str(n) for n in nums]
    return nums[0] if len(nums) == 1 else ", ".join(nums[:-1]) + " and " + nums[-1]


def overlap_lines(groups, per_line=6, added=None):
    """Log lines describing files found in more than one queued set."""
    if not groups:
        return []
    total = sum(len(g["names"]) for g in groups)
    if added:
        lines = [f"Note: set {added} (just added) has {total} file{'s' if total != 1 else ''} "
                 "that are also in other queued sets:"]
    else:
        lines = [f"Note: {total} file{'s are' if total != 1 else ' is'} in more than one queued set:"]
    for g in groups:
        n = len(g["names"])
        head = f"  Sets {_and(g['sets'])} - {n} file{'s' if n != 1 else ''} in {g['folder']}"
        lines.append(head + ":")
        names = g["names"]
        for i in range(0, n, per_line):
            lines.append("      " + ", ".join(names[i:i + per_line]))
        if g["same_output"]:
            lines.append(f"    WARNING: sets {_and(g['same_output'])} would write the same cleaned file "
                         "(same output folder and format) - the later set skips it if 'Skip files already "
                         "cleaned' is on, otherwise it overwrites the earlier result.")
        else:
            lines.append("    (different output folders or formats, so each set makes its own cleaned copy)")
    return lines


def _drive_of(path):
    p = Path(path).resolve()
    return p.anchor or str(p)


def queue_total_lines(plans, model, sizes):
    """Combined estimate for several sets that run one after another."""
    items = [it for pl in plans for it in pl["items"]]
    groups = {}
    for it in items:
        g = groups.setdefault(it["type"], {"n": 0, "bytes": 0, "frames": 0})
        g["n"] += 1
        g["bytes"] += it["bytes"]
        g["frames"] += it["frames"]
    lines = [f"All {len(plans)} sets together:"]
    for t, g in sorted(groups.items(), key=lambda kv: -kv[1]["bytes"]):
        extra = f", {g['frames']:,} frames" if g["frames"] else ""
        lines.append(f"  {t:<5} {g['n']:>6,} file{'s' if g['n'] != 1 else ' '}  {H.human_size(g['bytes']):>10}{extra}")
    lines.append(f"  Total {len(items):>6,} file{'s' if len(items) != 1 else ' '}  {H.human_size(sum(it['bytes'] for it in items)):>10}")
    secs = sum(H.estimate_wall(pl["items"], model, pl["workers"]) for pl in plans)   # sets run in turn
    lines.append(f"Estimated time for the whole queue: about {H.human_time(secs)}")
    out_lines = H.output_size_lines(items, sizes, None)
    lines += out_lines
    # free space per output drive (several sets may write to the same drive)
    need = {}
    for pl in plans:
        b = H.estimated_output_bytes(pl["items"], sizes)
        if b:
            d = _drive_of(pl["out_dir"])
            need.setdefault(d, [0.0, pl["out_dir"]])[0] += b
    for d, (b, folder) in need.items():
        free = H.free_space(folder)
        if free is None:
            continue
        where = f"drive {d}" if len(need) > 1 else "the output drive"
        if free < b * 1.1:
            lines.append(f"  WARNING: only {H.human_size(free)} free on {where} - not enough for about "
                         f"{H.human_size(b)} of cleaned files.")
        else:
            lines.append(f"  Free space on {where}: {H.human_size(free)}")
    return lines, secs, H.estimated_output_bytes(items, sizes), len(items)


# ================================================================ app log
APP_LOG = {"path": None, "logger": None, "beat": 0.0}


def setup_app_log():
    """Session log in %APPDATA%\\IR Hotpixel Cleaner\\logs (last 15 kept). Records
    actions, timings, errors with tracebacks, hard crashes (faulthandler) and
    freezes (a watchdog writes where the window is stuck if it stops
    responding for more than 3 seconds)."""
    import logging
    import datetime
    d = settings_path().parent / "logs"
    try:
        d.mkdir(parents=True, exist_ok=True)
        old = sorted(d.glob("app_*.log"))
        for f in old[:-14]:
            try:
                f.unlink()
            except OSError:
                pass
        path = d / f"app_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
        lg = logging.getLogger("ir_hotpixel_app")
        lg.setLevel(logging.DEBUG)
        h = logging.FileHandler(path, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d [%(threadName)s] %(levelname)s %(message)s",
                                         "%H:%M:%S"))
        lg.addHandler(h)
        APP_LOG.update(path=path, logger=lg)
        try:
            import faulthandler
            APP_LOG["fault_fh"] = open(path.with_suffix(".crash.txt"), "w", encoding="utf-8")
            faulthandler.enable(APP_LOG["fault_fh"], all_threads=True)
        except Exception:
            pass

        def excepthook(t, e, tb):
            lg.critical("Unhandled error", exc_info=(t, e, tb))
        sys.excepthook = excepthook
        threading.excepthook = lambda a: lg.critical(f"Unhandled error in thread {a.thread.name}",
                                                     exc_info=(a.exc_type, a.exc_value, a.exc_traceback))
    except Exception:
        pass
    return APP_LOG["path"]


def alog(msg, level="info", exc=False):
    lg = APP_LOG.get("logger")
    if lg is not None:
        try:
            getattr(lg, level)(msg, exc_info=exc)
            for h in lg.handlers:
                h.flush()
        except Exception:
            pass


def log_environment(settings):
    import platform
    import hashlib
    alog(f"Program start: Python {sys.version.split()[0]} ({sys.executable}), {platform.platform()}")
    for name in ("IR_Hotpixel_Cleaner.pyw", "ir_hotpixel_fix.py"):
        try:
            alog(f"{name} md5 {hashlib.md5((HERE / name).read_bytes()).hexdigest()}")
        except Exception:
            pass
    for mod in ("numpy", "cv2", "PIL", "rawpy"):
        try:
            m = __import__(mod)
            alog(f"{mod} {getattr(m, '__version__', '?')}")
        except Exception as e:
            alog(f"{mod} not available ({e})", "warning")
    alog("Settings: " + json.dumps({k: v for k, v in settings.items()}, default=str))


def start_freeze_watchdog(main_thread_id, limit=3.0):
    """Background thread: if the window's heartbeat stops for `limit` seconds,
    write the main thread's current stack to the log (once per freeze)."""
    import traceback as tb

    def run():
        reported = False
        while True:
            time.sleep(0.5)
            beat = APP_LOG.get("beat", 0.0)
            if not beat:
                continue
            stalled = time.time() - beat
            if stalled > limit and not reported:
                frame = sys._current_frames().get(main_thread_id)
                stack = "".join(tb.format_stack(frame)) if frame else "(no frame)"
                alog(f"WINDOW NOT RESPONDING for {stalled:.1f}s - main thread is here:\n{stack}", "error")
                reported = True
            elif stalled <= limit and reported:
                alog(f"Window responding again", "warning")
                reported = False
    threading.Thread(target=run, name="freeze-watchdog", daemon=True).start()


def prevent_no_disk_prompts():
    """Stop Windows from popping up 'There is no disk in the drive' dialogs
    (which can freeze the program while waiting off-screen)."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x8000)   # SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX
        except Exception:
            pass


def list_drives():
    """Drive letters and their kind, WITHOUT touching the drives (no disk access,
    so empty card readers and disconnected network drives can't stall anything)."""
    if sys.platform != "win32":
        return linux_mounts()
    out = []
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        mask = k32.GetLogicalDrives()
        kinds = {2: "Removable", 3: "Local", 4: "Network", 5: "CD/DVD", 6: "RAM disk"}
        for i in range(26):
            if mask & (1 << i):
                letter = chr(65 + i)
                kind = kinds.get(k32.GetDriveTypeW(f"{letter}:\\"), "Drive")
                out.append((f"{letter}:  {kind}", Path(f"{letter}:\\")))
    except Exception as e:
        alog(f"Listing drives failed: {e}", "warning")
    return out

# ====================================================== file selection (logic)
SUPPORTED_EXTS = H.RGB_EXTS | H.RAW_EXTS | H.VIDEO_EXTS
BROWSER_FILTERS = {
    "Photos & videos": SUPPORTED_EXTS,
    "Raw photos": H.RAW_EXTS,
    "JPEG / TIFF / PNG": H.RGB_EXTS,
    "Videos": H.VIDEO_EXTS,
}


def expand_paths(paths, recursive=False):
    """Files and folders (e.g. dropped from File Explorer) -> supported files."""
    out = []
    for p in paths:
        p = Path(p)
        try:
            if p.is_dir():
                it = p.rglob("*") if recursive else p.iterdir()
                out += sorted(q for q in it if q.is_file() and q.suffix.lower() in SUPPORTED_EXTS)
            elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                out.append(p)
        except OSError:
            pass
    return out


def merge_selection(current, new):
    """Add files to the selection without duplicates, keeping order."""
    seen = {os.path.normcase(os.path.abspath(p)) for p in current}
    added = []
    for p in new:
        k = os.path.normcase(os.path.abspath(p))
        if k not in seen:
            seen.add(k)
            added.append(Path(p))
    return list(current) + added, len(added)


def selection_root(files):
    """How outputs of hand-picked files are arranged. They go straight into the
    output folder; only if two picked files share a name are their folders
    (below the folder they have in common) recreated, so nothing is overwritten.
    Returns (root folder, keep sub-folders)."""
    names = [Path(f).name.lower() for f in files]
    parents = {os.path.abspath(Path(f).parent) for f in files}
    if len(set(names)) == len(names) or len(parents) == 1:
        return Path(next(iter(parents))) if parents else None, False
    try:
        return Path(os.path.commonpath(list(parents))), True
    except ValueError:                      # different drives: fall back to flat
        return None, False


def list_folder(path, filter_name="Photos & videos"):
    """(folders, files) for the file browser; each entry is a dict."""
    exts = BROWSER_FILTERS.get(filter_name, SUPPORTED_EXTS)
    folders, files = [], []
    try:
        entries = list(os.scandir(path))
    except OSError:
        return folders, files
    for e in entries:
        try:
            if e.name.startswith(("$", ".")):
                continue
            if e.is_dir():
                folders.append({"name": e.name, "path": Path(e.path), "kind": "folder", "size": 0,
                                "mtime": e.stat().st_mtime, "type": "Folder"})
            elif os.path.splitext(e.name)[1].lower() in exts:
                st = e.stat()
                files.append({"name": e.name, "path": Path(e.path), "kind": "file", "size": st.st_size,
                              "mtime": st.st_mtime, "type": H.type_label(e.name)})
        except OSError:
            continue
    key = lambda d: d["name"].lower()
    return sorted(folders, key=key), sorted(files, key=key)


NETWORK_FS = {"nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "sshfs", "fuse.rclone", "9p", "davfs",
              "fuse.gvfsd-fuse", "afp"}


def linux_mounts(mounts_file="/proc/mounts"):
    """Linux "drives": the root file system, SD cards / USB drives (mounted under
    /run/media/<you> or /media) and network shares. Read from /proc/mounts, so
    no drive is touched (a dead network share can't stall the window)."""
    import getpass
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    out = [("File system  /", Path("/"))]
    try:
        lines = Path(mounts_file).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    seen = {"/"}
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt = parts[1].replace("\\040", " ").replace("\\011", "\t")
        fstype = parts[2]
        removable = (mnt.startswith((f"/run/media/{user}/", f"/media/{user}/")) or
                     (mnt.startswith(("/media/", "/mnt/")) and mnt.count("/") == 2))
        network = fstype in NETWORK_FS
        if mnt in seen or not (removable or network):
            continue
        seen.add(mnt)
        name = Path(mnt).name or mnt
        out.append((f"{name}  {'Network' if network else 'Removable'}", Path(mnt)))
    return out


def xdg_user_dir(key, fallback):
    """A folder from ~/.config/user-dirs.dirs (e.g. PICTURES), which may be translated."""
    try:
        cfg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "user-dirs.dirs"
        for line in cfg.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"XDG_{key}_DIR="):
                val = line.split("=", 1)[1].strip().strip('"').replace("$HOME", str(Path.home()))
                return Path(val)
    except Exception:
        pass
    return fallback


def quick_places(extra=()):
    """Folder shortcuts for the browser's side bar (only those that exist).
    Drives are added separately by list_drives(), which never touches them."""
    home = Path.home()
    if sys.platform.startswith("linux"):
        cand = [("Home", home), ("Pictures", xdg_user_dir("PICTURES", home / "Pictures")),
                ("Videos", xdg_user_dir("VIDEOS", home / "Videos")),
                ("Desktop", xdg_user_dir("DESKTOP", home / "Desktop")),
                ("Downloads", xdg_user_dir("DOWNLOAD", home / "Downloads"))]
    else:
        cand = [("Home", home), ("Desktop", home / "Desktop"), ("Pictures", home / "Pictures"),
                ("Downloads", home / "Downloads"), ("OneDrive Pictures", home / "OneDrive" / "Pictures")]
    cand += [(label, Path(p)) for label, p in extra if p]
    out, seen = [], set()
    for label, p in cand:
        try:
            if p.is_dir() and str(p) not in seen:
                seen.add(str(p))
                out.append((label, p))
        except OSError:
            pass
    return out


def load_preview(path, box=280):
    """Small preview image (PIL) for the browser, or None. Uses the camera's
    embedded JPEG for raw files and a middle frame for videos, so it's quick."""
    from PIL import Image
    path = Path(path)
    try:
        if H.is_raw(path):
            try:
                import rawpy
                with rawpy.imread(str(path)) as r:
                    th = r.extract_thumb()
                if th.format == rawpy.ThumbFormat.JPEG:
                    import io
                    im = Image.open(io.BytesIO(th.data))
                else:
                    im = Image.fromarray(th.data)
            except Exception:
                im = Image.open(path)              # TIFF-based raw: small embedded preview
        elif H.is_video(path):
            import cv2
            cap = cv2.VideoCapture(str(path))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
            ok, fr = cap.read()
            cap.release()
            if not ok:
                return None
            im = Image.fromarray(fr[..., ::-1])
        else:
            im = Image.open(path)
            im.draft("RGB", (box * 2, box * 2))       # fast JPEG decode at reduced size
        from PIL import ImageOps
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        im.thumbnail((box, box))
        return im
    except Exception:
        return None


def human_date(ts):
    import datetime
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


class QueueWriter:
    """File-like object that forwards printed text to the window's log."""

    def __init__(self, q):
        self.q, self.buf = q, ""

    def write(self, text):
        self.buf += text.replace("\r", "\n")
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.q.put(("log", line.rstrip()))
        return len(text)

    def flush(self):
        pass


class Runner:
    """Runs a clean or a watch in a background thread and reports through a
    queue, so the window never freezes. Usable without any GUI (for tests)."""

    def __init__(self):
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.thread = None
        self.jobs = []                     # the queue of sets (shared with the window)
        self.jobs_lock = threading.Lock()
        self.running_job = None            # id of the set being cleaned

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    @staticmethod
    def prepare(s, mode="fix", files=None):
        s = dict(s)
        if files and mode != "watch":
            # clean exactly these files (flat in the output unless names clash)
            files = [Path(f) for f in files]
            root, keep_folders = selection_root(files)
            s["_files"] = [str(f) for f in files]
            s["recursive"] = keep_folders
            if root is not None:
                s["input"] = str(root)
        return s

    def start(self, s, mode="fix", files=None):
        if self.busy:
            return
        self.stop.clear()
        s = self.prepare(s, mode, files)
        self.thread = threading.Thread(target=self._run, args=(s, mode), daemon=True)
        self.thread.start()

    # --- queue: sets run one after another; sets added while it runs are included
    def add_job(self, job):
        with self.jobs_lock:
            self.jobs.append(job)
            save_queue(self.jobs)

    def check_overlaps_async(self):
        """After a set is added: warn in the log if files are in several sets."""
        with self.jobs_lock:
            jobs = list(self.jobs)
        if len(jobs) < 2:
            return

        new = len(jobs)                            # the set just added is the last one

        def work():
            try:
                groups = [g for g in queue_overlaps(jobs) if new in g["sets"]]
                lines = overlap_lines(groups, added=new)
                for line in lines:
                    self.q.put(("log", line))
                if lines:
                    self.q.put(("overlap", lines[0]))
            except Exception as e:
                alog(f"Overlap check failed: {e}", "error", exc=True)
        threading.Thread(target=work, daemon=True).start()

    def remove_last_job(self):
        """Remove the last set (never the one being cleaned). Returns it or None."""
        with self.jobs_lock:
            if not self.jobs or self.jobs[-1]["id"] == self.running_job:
                return None
            job = self.jobs.pop()
            save_queue(self.jobs)
            return job

    def start_queue(self):
        if self.busy:
            return False
        with self.jobs_lock:
            if not self.jobs:
                return False
        self.stop.clear()
        self.thread = threading.Thread(target=self._run_queue, daemon=True)
        self.thread.start()
        return True

    def start_queue_estimate(self):
        if self.busy:
            return False
        self.stop.clear()
        self.thread = threading.Thread(target=self._estimate_queue, daemon=True)
        self.thread.start()
        return True

    def queue_estimate(self, log):
        """Log the estimate for each queued set, plus the whole queue when it
        holds more than one set. Returns (seconds, output bytes, files) or None."""
        with self.jobs_lock:
            jobs = list(self.jobs)
        if not jobs:
            return None
        model, sizes = H.SpeedModel(), H.SizeModel()
        if len(jobs) > 1:
            for line in overlap_lines(queue_overlaps(jobs, self.stop)):
                log(line)
        plans = []
        for i, job in enumerate(jobs, 1):
            if self.stop.is_set():
                return None
            what, out, opts = job_summary(job)
            if len(jobs) > 1:
                log(f"--- Set {i} of {len(jobs)}: {what} -> {out}  ({opts})")
            else:
                log(f"Queued set: {what} -> {out}  ({opts})")
            files = job.get("files") or []
            err = check_settings(job["settings"], files)
            if err:
                log(f"  Can't run: {err}")
                continue
            try:
                pl = plan_set(self.prepare(job["settings"], "fix", files), model)
            except Exception as e:
                log(f"  Can't scan this set: {e}")
                continue
            if pl["already"]:
                log(f"  Skipping {pl['already']} file{'s' if pl['already'] != 1 else ''} already cleaned.")
            if not pl["items"]:
                log("  Nothing to clean in this set.")
                continue
            for line in H.summary_lines(pl["items"], model, pl["workers"], sizes,
                                        None if len(jobs) > 1 else pl["out_dir"]):
                log(line)
            plans.append(pl)
        if not plans:
            return 0.0, 0.0, 0
        if len(jobs) > 1:
            log("")
            lines, secs, out_b, nfiles = queue_total_lines(plans, model, sizes)
            for line in lines:
                log(line)
            return secs, out_b, nfiles
        pl = plans[0]
        return (H.estimate_wall(pl["items"], model, pl["workers"]),
                H.estimated_output_bytes(pl["items"], sizes), len(pl["items"]))

    def _estimate_queue(self):
        log = lambda m: self.q.put(("log", m))
        try:
            with self.jobs_lock:
                n = len(self.jobs)
            log(f"Estimating {n} queued set{'s' if n != 1 else ''}...")
            res = self.queue_estimate(log)
            if res is not None:
                secs, out_b, nfiles = res
                head = f"Queue: {n} sets, " if n > 1 else "Queued set: "
                if nfiles:
                    self.q.put(("summary", f"{head}{nfiles} file{'s' if nfiles != 1 else ''} to clean - about "
                                           f"{H.human_time(secs)}, ~{H.human_size(out_b)} of cleaned files."))
                else:
                    self.q.put(("summary", f"{head}nothing new to clean."))
        except Exception as e:
            log(f"Estimate failed: {e}")
            alog(f"Queue estimate failed: {e}", "error", exc=True)
        finally:
            self.q.put(("done", "queue_estimate"))

    def _run_queue(self):
        log = lambda m: self.q.put(("log", m))
        done_n, failed = 0, []
        tried = set()
        try:
            with self.jobs_lock:
                n0 = len(self.jobs)
            log(f"Queue of {n0} set{'s' if n0 != 1 else ''} - estimate:")
            self.queue_estimate(log)
            while not self.stop.is_set():
                with self.jobs_lock:
                    job = next((j for j in self.jobs if j["id"] not in tried), None)
                    total = len(self.jobs) + done_n
                    if job:
                        self.running_job = job["id"]
                if job is None:
                    break
                tried.add(job["id"])
                num = done_n + len(failed) + 1
                what, out, opts = job_summary(job)
                log("")
                log(f"=== Set {num} of {total}: {what} -> {out}  ({opts}) ===")
                self.q.put(("job", (job["id"], num, total, "start")))
                files = [f for f in job.get("files") or []]
                err = check_settings(job["settings"], files)
                if err:
                    log(f"Skipped this set: {err}")
                    failed.append(num)
                    self.q.put(("job", (job["id"], num, total, "failed")))
                    continue
                s = self.prepare(job["settings"], "fix", files)
                ok = self._run(s, "fix", final=False)
                if self.stop.is_set():
                    self.q.put(("job", (job["id"], num, total, "stopped")))
                    break
                if ok:
                    done_n += 1
                    with self.jobs_lock:             # finished sets leave the queue
                        self.jobs = [j for j in self.jobs if j["id"] != job["id"]]
                        save_queue(self.jobs)
                    self.q.put(("job", (job["id"], num, total, "done")))
                else:
                    failed.append(num)
                    self.q.put(("job", (job["id"], num, total, "failed")))
            log("")
            if self.stop.is_set():
                msg = f"Queue stopped: {done_n} set{'s' if done_n != 1 else ''} finished; the rest stay in the queue."
            else:
                msg = f"Queue finished: {done_n} set{'s' if done_n != 1 else ''} cleaned" + \
                      (f"; set {', '.join(map(str, failed))} failed and stay{'s' if len(failed) == 1 else ''} "
                       "in the queue." if failed else ".")
            log(msg)
            self.q.put(("summary", msg))
        except Exception as e:
            log(f"Queue error: {e}")
            alog(f"Queue failed: {e}", "error", exc=True)
        finally:
            self.running_job = None
            self.q.put(("done", "queue"))

    def _run(self, s, mode, final=True):
        """Returns True if the run finished without an error."""
        import contextlib
        log = lambda m: self.q.put(("log", m))
        t0 = time.time()
        ok = False
        try:
            args = build_args(s, "watch" if mode == "watch" else "fix")
            maps = load_maps(s, log) if mode != "estimate" else {}
            out_dir = Path(s["output"])
            out_dir.mkdir(parents=True, exist_ok=True)
            if mode == "watch":
                log(f"Watching {s['input']} - new photos and videos are cleaned as they arrive.")
                self.q.put(("watching", True))
                with contextlib.redirect_stdout(QueueWriter(self.q)):
                    H.watch(args, maps, stop=self.stop)
                return
            if s.get("_files"):
                files = [Path(f) for f in s["_files"] if Path(f).is_file() and not H.is_inside(f, s["output"])]
                log(f"Selected files: {len(files)}")
            else:
                files = find_files(s)
            if not files:
                log("No photos or videos found in the input folder.")
                self.q.put(("summary", "No photos or videos found."))
                return True
            history = H.History(out_dir)
            if s.get("skip_existing"):
                files, already = H.split_done(files, args, out_dir, history)
                if already:
                    log(f"Skipping {len(already)} file{'s' if len(already) != 1 else ''} already cleaned.")
                if not files:
                    log("Nothing to clean - every file already has a cleaned copy.")
                    self.q.put(("summary", "Nothing new to clean."))
                    return True
            n = args.workers or H.auto_workers(files)
            model, sizes = H.SpeedModel(), H.SizeModel()
            items = H.plan_order(H.scan_files(files, args), model)     # longest jobs first
            log(f"{'Would clean' if mode == 'estimate' else 'Cleaning'} {len(items)} file{'s' if len(items) != 1 else ''}:")
            for line in H.summary_lines(items, model, n, sizes, out_dir):
                log(line)
            est = H.estimate_wall(items, model, n)
            out_bytes = H.estimated_output_bytes(items, sizes)
            if mode == "estimate":
                self.q.put(("summary", f"{len(items)} files to clean - about {H.human_time(est)}, "
                                       f"~{H.human_size(out_bytes)} of cleaned files."))
                return
            clock = H.ProgressClock(items, model, n, sizes)
            dlog = H.DiagLog(out_dir, args, maps, s.get("diag_note", "")) if s.get("diagnostics") else None

            def on_event(kind, payload):
                if kind == "start":
                    self.q.put(("progress", (0, payload, clock.remaining())))
                elif kind == "file":
                    done, total, f, ok, text, secs, dst, dg = payload
                    clock.finished(f, secs, text, dst if ok else None)
                    if ok:
                        history.record(f, dst)
                    if dlog:
                        dlog.file(f, args, ok, secs, dst, dg, history.fp(f))
                    for line in text.replace("\r", "\n").splitlines():
                        if line.strip() and not FRAME_COUNTER.match(line):   # skip "120/768 frames"
                            log(line.strip())
                    self.q.put(("progress", (done, total, clock.remaining())))
                elif kind == "end":
                    done, total, cancelled = payload
                    msg = (f"Stopped after {done} of {total} files." if cancelled
                           else f"Finished {done} files in {H.human_time(time.time() - t0)}.")
                    log(msg)
                    self.q.put(("summary", msg))

            try:
                H.process_files([it["path"] for it in items], maps, args, out_dir, workers=n,
                                on_event=on_event, cancel=self.stop)
            finally:
                if dlog:
                    dlog.close()
                    log(f"Diagnostics log: {dlog.path}")
            model.save()                                  # remember this PC's speed
            sizes.save()                                  # ... and how big its outputs get
            ok = True
        except SystemExit as e:
            log(f"Stopped: {e}")
        except Exception as e:
            log(f"Error: {e}")
            alog(f"Run failed: {e}", "error", exc=True)
            self.q.put(("log", traceback.format_exc()))
        finally:
            if final:
                self.q.put(("done", mode))
        return ok



# ====================================================================== theme
PALETTE = {
    "bg": "#1e1f24",       # window background
    "panel": "#2a2c33",    # buttons, tabs
    "field": "#2f323a",    # text boxes, drop-downs, tracks
    "log": "#16171b",      # log area
    "border": "#3c3f48",
    "fg": "#e8e8ea",       # main text
    "muted": "#8b9099",    # disabled text, hints
    "accent": "#e0a100",   # slider, progress, ticks
    "hover": "#363943",
    "press": "#41444f",
}


FONTS = {"ui": ("Segoe UI", 10), "mono": ("Consolas", 9)}


def pick_fonts(root):
    """Segoe UI / Consolas on Windows; on Linux the first installed of the usual families."""
    try:
        from tkinter import font as tkfont
        have = set(tkfont.families(root))
    except Exception:
        return FONTS
    for key, choices in (("ui", ("Segoe UI", "Cantarell", "Noto Sans", "Inter", "DejaVu Sans", "Liberation Sans")),
                         ("mono", ("Consolas", "Noto Sans Mono", "DejaVu Sans Mono", "Liberation Mono",
                                   "Source Code Pro"))):
        for fam in choices:
            if fam in have:
                FONTS[key] = (fam, FONTS[key][1])
                break
    return FONTS


def apply_dark_theme(root, ttk):
    """Fully self-coloured dark theme. Uses Tk's neutral 'clam' style and sets
    every colour explicitly, so Windows/visual-style themes (e.g. Windhawk)
    can't leave white boxes behind light text."""
    c = PALETTE
    root.configure(bg=c["bg"])
    pick_fonts(root)
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=c["bg"], foreground=c["fg"], fieldbackground=c["field"],
                 bordercolor=c["border"], lightcolor=c["bg"], darkcolor=c["bg"], troughcolor=c["field"],
                 focuscolor=c["accent"], selectbackground=c["accent"], selectforeground="#111111",
                 insertcolor=c["fg"], arrowcolor=c["fg"], font=FONTS["ui"])
    st.map(".", foreground=[("disabled", c["muted"])], background=[("disabled", c["bg"])])
    for w in ("TFrame", "TLabel", "TLabelframe"):
        st.configure(w, background=c["bg"], foreground=c["fg"])
    st.configure("TLabelframe", bordercolor=c["border"], lightcolor=c["border"], darkcolor=c["border"])
    st.configure("TLabelframe.Label", background=c["bg"], foreground=c["fg"])
    st.configure("Hint.TLabel", foreground=c["muted"])

    st.configure("TButton", background=c["panel"], foreground=c["fg"], bordercolor=c["border"],
                 lightcolor=c["panel"], darkcolor=c["panel"], padding=(12, 4), focusthickness=1)
    st.map("TButton",
           background=[("disabled", c["bg"]), ("pressed", c["press"]), ("active", c["hover"])],
           foreground=[("disabled", c["muted"])],
           lightcolor=[("pressed", c["press"]), ("active", c["hover"])],
           darkcolor=[("pressed", c["press"]), ("active", c["hover"])])
    st.configure("Accent.TButton", background=c["accent"], foreground="#111111",
                 lightcolor=c["accent"], darkcolor=c["accent"], bordercolor=c["accent"])
    st.map("Accent.TButton",
           background=[("disabled", c["bg"]), ("pressed", "#b88400"), ("active", "#f0b520")],
           foreground=[("disabled", c["muted"])],
           bordercolor=[("disabled", c["border"])],
           lightcolor=[("disabled", c["bg"]), ("active", "#f0b520")],
           darkcolor=[("disabled", c["bg"]), ("active", "#f0b520")])

    for w in ("TEntry", "TSpinbox", "TCombobox"):
        st.configure(w, fieldbackground=c["field"], foreground=c["fg"], background=c["panel"],
                     bordercolor=c["border"], lightcolor=c["field"], darkcolor=c["field"],
                     insertcolor=c["fg"], arrowcolor=c["fg"], selectbackground=c["accent"],
                     selectforeground="#111111")
        st.map(w, fieldbackground=[("readonly", c["field"]), ("disabled", c["bg"])],
               foreground=[("disabled", c["muted"]), ("readonly", c["fg"])],
               selectbackground=[("readonly", c["field"])], selectforeground=[("readonly", c["fg"])],
               bordercolor=[("focus", c["accent"])], background=[("active", c["hover"])])
    # the drop-down list of a combobox is a classic Tk listbox
    root.option_add("*TCombobox*Listbox.background", c["field"])
    root.option_add("*TCombobox*Listbox.foreground", c["fg"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["accent"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#111111")
    root.option_add("*TCombobox*Listbox.borderWidth", 0)

    st.configure("TCheckbutton", background=c["bg"], foreground=c["fg"], indicatorbackground=c["field"],
                 indicatorforeground="#111111", indicatormargin=(0, 0, 6, 0), focuscolor=c["bg"])
    st.map("TCheckbutton", background=[("active", c["bg"])],
           indicatorbackground=[("selected", c["accent"]), ("pressed", c["hover"])],
           foreground=[("disabled", c["muted"])])

    st.configure("Horizontal.TScale", background=c["accent"], troughcolor=c["field"], bordercolor=c["border"],
                 lightcolor=c["accent"], darkcolor=c["accent"])
    st.map("Horizontal.TScale", background=[("active", "#f0b520")])
    st.configure("Horizontal.TProgressbar", background=c["accent"], troughcolor=c["field"],
                 bordercolor=c["border"], lightcolor=c["accent"], darkcolor=c["accent"])
    st.configure("Vertical.TScrollbar", background=c["panel"], troughcolor=c["log"], bordercolor=c["log"],
                 lightcolor=c["panel"], darkcolor=c["panel"], arrowcolor=c["fg"], gripcount=0)
    st.map("Vertical.TScrollbar", background=[("active", c["hover"])])

    st.configure("Treeview", background=c["log"], fieldbackground=c["log"], foreground=c["fg"],
                 bordercolor=c["border"], lightcolor=c["log"], darkcolor=c["log"], rowheight=22)
    st.map("Treeview", background=[("selected", c["accent"])], foreground=[("selected", "#111111")])
    st.configure("Treeview.Heading", background=c["panel"], foreground=c["fg"], bordercolor=c["border"],
                 lightcolor=c["panel"], darkcolor=c["panel"], relief="flat", padding=(6, 3))
    st.map("Treeview.Heading", background=[("active", c["hover"])])
    st.configure("Horizontal.TScrollbar", background=c["panel"], troughcolor=c["log"], bordercolor=c["log"],
                 lightcolor=c["panel"], darkcolor=c["panel"], arrowcolor=c["fg"], gripcount=0)
    st.map("Horizontal.TScrollbar", background=[("active", c["hover"])])
    st.configure("Drop.TFrame", background=c["log"])
    st.configure("Drop.TLabel", background=c["log"], foreground=c["muted"])
    st.configure("TPanedwindow", background=c["bg"])
    st.configure("Sash", sashthickness=8, gripcount=16, background=c["border"], lightcolor=c["muted"],
                 darkcolor=c["border"], bordercolor=c["bg"])
    st.configure("TNotebook", background=c["bg"], bordercolor=c["border"], lightcolor=c["bg"],
                 darkcolor=c["bg"], tabmargins=(0, 4, 0, 0))
    st.configure("TNotebook.Tab", background=c["panel"], foreground=c["muted"], bordercolor=c["border"],
                 lightcolor=c["panel"], darkcolor=c["panel"], padding=(16, 6))
    st.map("TNotebook.Tab", background=[("selected", c["bg"])], foreground=[("selected", c["fg"])],
           lightcolor=[("selected", c["bg"])], darkcolor=[("selected", c["bg"])])
    return st


def dark_title_bar(root):
    """Ask Windows 10/11 for a dark title bar (ignored on other systems)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        on = ctypes.c_int(1)
        for attr in (20, 19):           # DWMWA_USE_IMMERSIVE_DARK_MODE (new / older Windows 10)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                break
    except Exception:
        pass



# ============================================================ file browser
class DarkFileBrowser:
    """Built-in file picker drawn entirely with the app's own dark theme (no
    Windows dialog, so visual-style themes can't turn it white). Multi-select
    with Ctrl/Shift, folder navigation, quick places, type filter, sortable
    columns and a preview of the selected photo or video.

    Everything that touches a disk (listing folders, checking shortcuts,
    making previews) runs in background threads, so a slow, sleeping or
    disconnected drive can never freeze the window."""

    SLOW_AFTER = 3.0            # seconds before "still loading" is shown

    def __init__(self, parent, start_dir, on_add, extra_places=()):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.on_add = on_add
        self.history = []
        self.sort_key, self.sort_rev = "name", False
        self.entries = {}
        self.listing = ([], [])                       # cached (folders, files) of the current folder
        self.cwd = None
        self.gen = 0                                  # current listing request
        self.pgen = 0                                 # current preview request
        self.loading_since = None
        self.closed = False
        self.pending = {}                             # folder -> time a listing request started
        self.unavailable = {}                         # folder -> time it was found unreachable
        self._places_cache = []
        self.q = queue.Queue()
        self._preview_img = None
        alog(f"Browser: opening (start folder {start_dir!r})")
        c = PALETTE
        w = self.win = tk.Toplevel(parent)
        w.title("Choose photos and videos")
        w.configure(bg=c["bg"])
        w.geometry("1000x620")
        w.minsize(760, 460)
        w.transient(parent)
        dark_title_bar(w)
        w.protocol("WM_DELETE_WINDOW", self.close)

        top = ttk.Frame(w, padding=(8, 8, 8, 4))
        top.pack(fill="x")
        ttk.Button(top, text="Back", width=6, command=self.back).pack(side="left")
        ttk.Button(top, text="Up", width=5, command=self.up).pack(side="left", padx=(4, 0))
        ttk.Button(top, text="Refresh", width=8, command=lambda: self.refresh(force=True))\
            .pack(side="left", padx=(4, 8))
        self.path_var = tk.StringVar()
        ent = ttk.Entry(top, textvariable=self.path_var)
        ent.pack(side="left", fill="x", expand=True)
        ent.bind("<Return>", lambda e: self.open(self.path_var.get()))
        self.filter_var = tk.StringVar(value="Photos & videos")
        fb = ttk.Combobox(top, textvariable=self.filter_var, values=list(BROWSER_FILTERS), state="readonly", width=18)
        fb.pack(side="left", padx=(8, 0))
        fb.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        body = ttk.Frame(w, padding=(8, 0, 8, 0))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self.places = tk.Listbox(body, width=22, bg=c["log"], fg=c["fg"], selectbackground=c["accent"],
                                 selectforeground="#111111", highlightthickness=1, highlightbackground=c["border"],
                                 highlightcolor=c["border"], relief="flat", activestyle="none", borderwidth=0)
        self.places.grid(row=0, column=0, sticky="ns", padx=(0, 8))
        self.place_paths = []
        self._set_places([], list_drives())           # drives at once (no disk access)
        threading.Thread(target=self._find_places, args=(extra_places,), name="browser-places",
                         daemon=True).start()
        self.places.bind("<<ListboxSelect>>", self._place_clicked)

        mid = ttk.Frame(body)
        mid.grid(row=0, column=1, sticky="nsew")
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(0, weight=1)
        cols = ("type", "size", "date")
        self.tree = ttk.Treeview(mid, columns=cols, selectmode="extended")
        self.tree.heading("#0", text="Name", command=lambda: self.sort("name"))
        self.tree.heading("type", text="Type", command=lambda: self.sort("type"))
        self.tree.heading("size", text="Size", command=lambda: self.sort("size"))
        self.tree.heading("date", text="Modified", command=lambda: self.sort("mtime"))
        self.tree.column("#0", width=300, stretch=True)
        self.tree.column("type", width=70, anchor="w", stretch=False)
        self.tree.column("size", width=90, anchor="e", stretch=False)
        self.tree.column("date", width=130, anchor="w", stretch=False)
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<Double-1>", self._double)
        self.tree.bind("<Return>", self._double)
        self.tree.bind("<<TreeviewSelect>>", self._selected)
        self.tree.bind("<Control-a>", lambda e: (self.select_all(), "break")[1])

        side = ttk.Frame(body, width=300)
        side.grid(row=0, column=2, sticky="ns", padx=(8, 0))
        # Fixed 300x300 px box: the label inside never sets its own size, so switching
        # between text ("No preview") and a picture can't resize or reflow the window.
        box = tk.Frame(side, width=300, height=300, bg=c["log"], highlightthickness=1,
                       highlightbackground=c["border"])
        box.pack()
        box.pack_propagate(False)
        self.preview = tk.Label(box, bg=c["log"], fg=c["muted"], text="No preview", bd=0)
        self.preview.pack(fill="both", expand=True)
        self.info = ttk.Label(side, style="Hint.TLabel", wraplength=280, justify="left")
        self.info.pack(fill="x", pady=(6, 0))

        bottom = ttk.Frame(w, padding=8)
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Select all", command=self.select_all).pack(side="left")
        self.count = ttk.Label(bottom, style="Hint.TLabel")
        self.count.pack(side="left", padx=10)
        ttk.Button(bottom, text="Close", command=self.close).pack(side="right")
        self.add_btn = ttk.Button(bottom, text="Add selected", style="Accent.TButton", command=self.add)
        self.add_btn.pack(side="right", padx=(0, 6))
        w.bind("<Escape>", lambda e: self.close())
        w.bind("<F5>", lambda e: self.refresh(force=True))

        start = start_dir or str(Path.home() / "Pictures")
        self.open(start, remember=False)
        self.win.after(60, self._pump)

    # --- background work -------------------------------------------------
    def _find_places(self, extra):
        t = time.time()
        try:
            places = quick_places(extra)
        except Exception as e:
            alog(f"Browser: shortcuts failed: {e}", "warning", exc=True)
            places = []
        alog(f"Browser: shortcuts ready in {time.time() - t:.2f}s")
        self.q.put(("places", places))

    def _list(self, gen, path, filt):
        t = time.time()
        err = None
        try:
            if not Path(path).is_dir():
                raise NotADirectoryError("not a folder (or not available)")
            folders, files = list_folder(path, filt)
        except Exception as e:
            folders, files, err = [], [], str(e)
        secs = time.time() - t
        alog(f"Browser: listed {path} in {secs:.2f}s -> {len(folders)} folders, {len(files)} files"
             + (f" (error: {err})" if err else ""), "warning" if err or secs > 2 else "info")
        self.q.put(("list", gen, path, filt, folders, files, err))

    def _make_preview(self, pgen, path):
        t = time.time()
        im = load_preview(path)
        alog(f"Browser: preview of {Path(path).name} in {time.time() - t:.2f}s ({'ok' if im else 'none'})")
        self.q.put(("preview", pgen, path, im))

    def _pump(self):
        """Apply results from the background threads (runs on the window's thread)."""
        if self.closed:
            return
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] == "places":
                    self._places_cache = msg[1]
                    self._set_places(msg[1], list_drives())
                elif msg[0] == "list":
                    _, _, path, filt, folders, files, err = msg
                    key = str(path)
                    self.pending.pop(key, None)
                    if err:
                        self.unavailable[key] = time.time()
                    else:
                        self.unavailable.pop(key, None)
                    self._set_places(self._places_cache, list_drives())     # update "(not connected)"
                    if self.cwd is not None and key == str(self.cwd):
                        if filt == self.filter_var.get() or err:
                            self.loading_since = None
                            self.listing = (folders, files)
                            self._fill(self._unavailable_text(path) if err else None)
                        else:
                            self.refresh()            # filter changed while waiting
                elif msg[0] == "preview" and msg[1] == self.pgen:
                    self._apply_preview(msg[2], msg[3])
        except queue.Empty:
            pass
        except Exception as e:
            alog(f"Browser: update failed: {e}", "error", exc=True)
        if self.loading_since and time.time() - self.loading_since > self.SLOW_AFTER:
            kids = self.tree.get_children()
            if kids:
                self.tree.item(kids[0], text="  Still loading... (slow, sleeping or disconnected drive?)")
        self.win.after(60, self._pump)

    def close(self):
        self.closed = True
        alog("Browser: closed")
        try:
            self.win.destroy()
        except Exception:
            pass

    # --- side bar ----------------------------------------------------------
    def _set_places(self, places, drives):
        self.places.delete(0, "end")
        self.place_paths = []
        for label, p in places:
            self.places.insert("end", "  " + label)
            self.place_paths.append(p)
        if places and drives:
            self.places.insert("end", "")
            self.place_paths.append(None)
        for label, p in drives:
            gone = str(p) in self.unavailable
            self.places.insert("end", "  " + label + ("  (not connected)" if gone else ""))
            self.place_paths.append(p)

    def _place_clicked(self, _e=None):
        sel = self.places.curselection()
        if sel and self.place_paths[sel[0]] is not None:
            self.open(self.place_paths[sel[0]])

    # --- navigation ----------------------------------------------------------
    def open(self, path, remember=True):
        p = Path(str(path).strip())
        if remember and self.cwd is not None and p != self.cwd:
            self.history.append(self.cwd)
        self.cwd = p
        self.path_var.set(str(p))
        alog(f"Browser: open {p}")
        self.refresh()

    def back(self):
        if self.history:
            self.open(self.history.pop(), remember=False)

    def up(self):
        if self.cwd is not None and self.cwd.parent != self.cwd:
            self.open(self.cwd.parent)

    # --- listing ---------------------------------------------------------------
    UNAVAILABLE_FOR = 60.0      # seconds an unreachable folder/drive is remembered

    def _unavailable_text(self, path):
        return (f"{path} isn't available right now (disconnected network drive, or no card in the reader?). "
                "Press Refresh to try again.")

    def refresh(self, force=False):
        """Ask a background thread for the folder contents; show a message meanwhile.
        Only one request per folder runs at a time, and a folder found unreachable
        is remembered for a minute (Refresh retries at once)."""
        self.gen += 1
        key = str(self.cwd)
        self.tree.delete(*self.tree.get_children())
        self.entries = {}
        self.listing = ([], [])
        self.count.config(text="")
        self._show_preview(None)
        gone = self.unavailable.get(key)
        if gone and not force and time.time() - gone < self.UNAVAILABLE_FOR:
            self.loading_since = None
            self._fill(self._unavailable_text(self.cwd))
            return
        if key in self.pending:                       # already waiting for this folder
            self.loading_since = self.pending[key]
            self.tree.insert("", "end", text="  Waiting for this folder to respond...", values=("", "", ""))
            return
        self.tree.insert("", "end", text="  Loading...", values=("", "", ""))
        self.loading_since = self.pending[key] = time.time()
        threading.Thread(target=self._list, args=(self.gen, self.cwd, self.filter_var.get()),
                         name="browser-list", daemon=True).start()

    def _fill(self, err=None):
        folders, files = self.listing
        k = self.sort_key
        files = sorted(files, key=lambda d: (d[k].lower() if isinstance(d[k], str) else d[k]), reverse=self.sort_rev)
        self.tree.delete(*self.tree.get_children())
        self.entries = {}
        if err:
            self.tree.insert("", "end", text="  " + str(err), values=("", "", ""))
        for d in folders:
            iid = self.tree.insert("", "end", text="  \U0001F4C1 " + d["name"], values=("Folder", "", human_date(d["mtime"])))
            self.entries[iid] = d
        for d in files:
            iid = self.tree.insert("", "end", text="  " + d["name"],
                                   values=(d["type"], H.human_size(d["size"]), human_date(d["mtime"])))
            self.entries[iid] = d
        n = len(files)
        self.count.config(text=f"{n} photo/video file{'s' if n != 1 else ''} here")

    def sort(self, key):
        self.sort_rev = (not self.sort_rev) if self.sort_key == key else False
        self.sort_key = key
        self._fill()                                  # re-sorts the cached listing (no disk access)

    def select_all(self):
        self.tree.selection_set([i for i, d in self.entries.items() if d["kind"] == "file"])

    def chosen(self):
        return [self.entries[i]["path"] for i in self.tree.selection() if self.entries.get(i, {}).get("kind") == "file"]

    def _selected(self, _e=None):
        files = self.chosen()
        total = sum(self.entries[i]["size"] for i in self.tree.selection() if self.entries.get(i, {}).get("kind") == "file")
        self.count.config(text=f"{len(files)} selected ({H.human_size(total)})" if files else
                          f"{sum(1 for d in self.entries.values() if d['kind'] == 'file')} photo/video files here")
        self._show_preview(files[-1] if files else None)

    def _double(self, _e=None):
        sel = self.tree.selection()
        if len(sel) == 1 and self.entries.get(sel[0], {}).get("kind") == "folder":
            self.open(self.entries[sel[0]]["path"])
        elif self.chosen():
            self.add()

    # --- preview ------------------------------------------------------------
    def _show_preview(self, path):
        self.pgen += 1
        if path is None:
            self._preview_img = None
            self.preview.config(image="", text="No preview")
            self.info.config(text="")
            return
        self.preview.config(image="", text="Loading preview...")
        d = next((d for d in self.entries.values() if d["path"] == path), None)
        if d:
            self.info.config(text=f"{d['name']}\n{d['type']}, {H.human_size(d['size'])}\n{human_date(d['mtime'])}")
        threading.Thread(target=self._make_preview, args=(self.pgen, path), name="browser-preview",
                         daemon=True).start()

    def _apply_preview(self, path, im):
        if im is None:
            self.preview.config(image="", text="No preview")
            return
        try:
            from PIL import ImageTk
            self._preview_img = ImageTk.PhotoImage(im)
            self.preview.config(image=self._preview_img, text="")
        except Exception as e:
            alog(f"Browser: showing preview failed: {e}", "warning")
            self.preview.config(image="", text="No preview")

    def add(self):
        files = self.chosen()
        if files:
            alog(f"Browser: add {len(files)} files")
            self.on_add(files)
            self.count.config(text=f"Added {len(files)} file{'s' if len(files) != 1 else ''} to the list")


def enable_tkdnd_drop(root, callback):
    """Drag and drop on Linux (and macOS) through the tkdnd extension, which
    the pip package 'tkinterdnd2' ships ready-built. Every widget in the window
    accepts dropped files/folders. Returns True if enabled."""
    try:
        from tkinterdnd2 import TkinterDnD
        TkinterDnD._require(root)                  # loads tkdnd into this window
    except Exception as e:
        alog(f"tkdnd drag and drop not available: {e}")
        return False

    def on_drop(data):
        try:
            paths = [p for p in root.tk.splitlist(data) if p]
            paths = [p[7:] if p.startswith("file://") else p for p in paths]
            if paths:
                callback(paths)
        except Exception as e:
            alog(f"Drop failed: {e}", "warning")
        return "copy"

    cmd = root.register(on_drop)
    count = [0]

    def register(w):
        try:
            root.tk.call("tkdnd::drop_target", "register", w._w, "DND_Files")
            root.tk.call("bind", w._w, "<<Drop:DND_Files>>", f"{cmd} %D")
            count[0] += 1
        except Exception:
            pass
        for child in w.winfo_children():
            register(child)
    register(root)
    alog(f"tkdnd drop targets: {count[0]} widgets")
    return count[0] > 0


def paths_from_clipboard(text):
    """Files copied in a file manager and pasted here: GNOME Files puts
    'x-special/nautilus-clipboard / copy / file:///...' lines on the clipboard;
    plain paths (one per line) work too."""
    from urllib.parse import unquote, urlparse
    out = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if line.startswith("file://"):
            line = unquote(urlparse(line).path)
        if line and (line.startswith("/") or (len(line) > 2 and line[1] == ":")):
            try:
                if Path(line).exists():
                    out.append(line)
            except OSError:
                pass
    return out


def enable_windows_drop(root, callback):
    """Accept files/folders dragged from File Explorer onto the window, using
    Windows' own drop mechanism (no extra package). Returns True if enabled."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        user32, shell32 = ctypes.windll.user32, ctypes.windll.shell32
        WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        set_long = getattr(user32, "SetWindowLongPtrW", None) or user32.SetWindowLongW
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        set_long.restype = ctypes.c_void_p
        call_proc = user32.CallWindowProcW
        call_proc.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        call_proc.restype = ctypes.c_ssize_t
        query = shell32.DragQueryFileW
        query.argtypes = [ctypes.c_void_p, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
        query.restype = wintypes.UINT
        finish = shell32.DragFinish
        finish.argtypes = [ctypes.c_void_p]
        shell32.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        root.update_idletasks()
        hwnd = user32.GetParent(root.winfo_id())
        WM_DROPFILES, GWLP_WNDPROC = 0x0233, -4
        state = {}

        def proc(h, msg, wp, lp):
            if msg == WM_DROPFILES:
                try:
                    paths = []
                    for i in range(query(wp, 0xFFFFFFFF, None, 0)):
                        n = query(wp, i, None, 0)
                        buf = ctypes.create_unicode_buffer(n + 1)
                        query(wp, i, buf, n + 1)
                        paths.append(buf.value)
                    finish(wp)
                    callback(paths)
                except Exception:
                    pass
                return 0
            return call_proc(state["old"], h, msg, wp, lp)

        state["proc"] = WNDPROC(proc)                      # keep a reference alive
        state["old"] = set_long(hwnd, GWLP_WNDPROC, ctypes.cast(state["proc"], ctypes.c_void_p))
        shell32.DragAcceptFiles(hwnd, True)
        root._drop_state = state
        return True
    except Exception:
        return False


# ===================================================================== window
def layout_path():
    return settings_path().with_name("layout.json")


def load_layout():
    try:
        return json.loads(layout_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_layout(d):
    try:
        p = layout_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    except Exception:
        pass


def make_scroll_frame(tk, ttk, parent, fill=False, fit_width=False, padding=0):
    """A frame whose contents scroll vertically when the space it is given is
    smaller than they need (the scrollbar only appears then).
      fill:      when there is more room than needed, stretch the contents to
                 fill it (so lists inside can grow)
      fit_width: the frame is exactly as wide as its contents (side button columns)
    Returns the outer frame; put widgets in outer.inner."""
    outer = ttk.Frame(parent)
    outer.columnconfigure(0, weight=1)
    outer.rowconfigure(0, weight=1)
    canvas = tk.Canvas(outer, highlightthickness=0, borderwidth=0, background=PALETTE["bg"])
    sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=sb.set)
    canvas.grid(row=0, column=0, sticky="nsew")
    inner = ttk.Frame(canvas, padding=padding)
    win = canvas.create_window(0, 0, window=inner, anchor="nw")
    state = {"sb": False}

    def layout(_e=None):
        rw, rh = inner.winfo_reqwidth(), inner.winfo_reqheight()
        if fit_width and state.get("w") != rw:       # (cget("width") can be "10c", so track it ourselves)
            state["w"] = rw
            canvas.configure(width=rw)
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw <= 1 or ch <= 1:
            return
        h = max(rh, ch) if fill else rh
        canvas.itemconfigure(win, width=max(cw, rw if fit_width else 1), height=h)
        canvas.configure(scrollregion=(0, 0, cw, max(h, ch)))
        need = rh > ch + 1
        if need != state["sb"]:
            state["sb"] = need
            if need:
                sb.grid(row=0, column=1, sticky="ns")
            else:
                sb.grid_remove()
                canvas.yview_moveto(0)

    def natural():
        """Ask for exactly the contents' size (used to lay out the window at start)."""
        canvas.configure(height=inner.winfo_reqheight())
        if fit_width:
            state["w"] = inner.winfo_reqwidth()
            canvas.configure(width=state["w"])

    inner.bind("<Configure>", layout, add="+")
    canvas.bind("<Configure>", layout, add="+")
    outer.inner, outer.canvas, outer.natural, outer.relayout = inner, canvas, natural, layout
    outer.is_scrollable = lambda: state["sb"]
    SCROLL_FRAMES.append(outer)
    return outer


SCROLL_FRAMES = []


def enable_wheel_scrolling(root):
    """Mouse wheel scrolls the section under the pointer (lists and the log
    keep scrolling themselves)."""
    def on_wheel(e):
        try:
            w = root.winfo_containing(e.x_root, e.y_root)
        except Exception:
            return
        while w is not None:
            cls = w.winfo_class()
            if cls in ("Treeview", "Text", "Listbox", "TCombobox", "TSpinbox"):
                return
            for sf in SCROLL_FRAMES:
                if w is sf.canvas or w is sf.inner:
                    if sf.is_scrollable():
                        delta = e.delta if e.delta else (120 if getattr(e, "num", 0) == 4 else -120)
                        sf.canvas.yview_scroll(int(-delta / 120) or (-1 if delta > 0 else 1), "units")
                    return
            w = w.master
    root.bind_all("<MouseWheel>", on_wheel, add="+")
    root.bind_all("<Button-4>", on_wheel, add="+")
    root.bind_all("<Button-5>", on_wheel, add="+")


def fit_to_screen(root, margin=90, saved=None):
    """Open the window no taller/wider than the screen (minus the taskbar),
    so nothing at the bottom ends up off-screen on high-DPI or small displays;
    the Log/Queue area takes up whatever space is left. `saved`: the size the
    window had last time ("WxH"), used when it still fits."""
    try:
        root.update_idletasks()
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = root.winfo_reqwidth(), root.winfo_reqheight()
        try:
            w, h = (int(x) for x in str(saved).split("+")[0].split("x"))
        except Exception:
            pass
        w = min(w, sw - 40)
        h = min(h, sh - margin)
        root.minsize(min(720, w), min(560, h))
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - margin - h) // 2)}")
        alog(f"Window {w}x{h} on a {sw}x{sh} screen (wanted {root.winfo_reqwidth()}x{root.winfo_reqheight()})")
    except Exception as e:
        alog(f"Could not fit the window to the screen: {e}", "warning")


def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    s = load_settings()
    log_path = setup_app_log()
    prevent_no_disk_prompts()
    log_environment(s)
    start_freeze_watchdog(threading.main_thread().ident)
    runner = Runner()
    runner.jobs = load_queue()                        # sets queued in an earlier session
    is_running = [False]

    root = tk.Tk(className="ir-hotpixel-cleaner")    # matches the Linux launcher (StartupWMClass)
    try:
        icon = HERE / "icon.png"
        if icon.is_file():
            root._icon = tk.PhotoImage(file=str(icon))
            root.iconphoto(True, root._icon)
    except Exception:
        pass

    def tk_error(exc, val, tb):
        alog("Error in a window action", "critical", exc=(exc, val, tb))
        try:
            status.config(text=f"Something went wrong: {val} - details are in the log (Logs button).")
        except Exception:
            pass
    root.report_callback_exception = tk_error

    def logged(name, fn):
        """Wrap a button action so every click is written to the session log."""
        def run(*a, **kw):
            alog(f"Clicked: {name}")
            return fn(*a, **kw)
        return run
    root.title(APP_NAME)
    root.minsize(720, 760)
    apply_dark_theme(root, ttk)
    dark_title_bar(root)

    v = {
        "input": tk.StringVar(value=s["input"]), "output": tk.StringVar(value=s["output"]),
        "map": tk.StringVar(value=s["map"]), "recursive": tk.BooleanVar(value=s["recursive"]),
        "raw_format": tk.StringVar(value=s["raw_format"]), "bright_stops": tk.DoubleVar(value=s["bright_stops"]),
        "noise": tk.StringVar(value=s["noise"]), "detect_each": tk.BooleanVar(value=s["detect_each"]),
        "workers": tk.IntVar(value=s["workers"]), "new_only": tk.BooleanVar(value=s["new_only"]),
        "skip_existing": tk.BooleanVar(value=s["skip_existing"]),
        "diagnostics": tk.BooleanVar(value=s["diagnostics"]), "diag_note": tk.StringVar(value=s["diag_note"]),
        "raw_wb": tk.StringVar(value=s.get("raw_wb", DEFAULTS["raw_wb"])),
        "layout": tk.StringVar(value=s.get("layout", DEFAULTS["layout"])),
    }

    def current():
        return {k: var.get() for k, var in v.items()}

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=8)
    tab = ttk.Frame(nb, padding=(10, 6, 10, 10))
    nb.add(tab, text="Clean")            # further tabs (e.g. colour looks) can be added here
    tab.columnconfigure(0, weight=1)
    tab.rowconfigure(0, weight=1)
    # every section is its own block; drag the bars between them to resize,
    # and a block that gets too small shows a scrollbar
    paned = ttk.PanedWindow(tab, orient="vertical")
    paned.grid(row=0, column=0, sticky="nsew")
    sections = []

    def section(title, weight, fill=False, name=""):
        outer = ttk.LabelFrame(paned, text=title, padding=(8, 2, 4, 6)) if title else ttk.Frame(paned)
        sf = make_scroll_frame(tk, ttk, outer, fill=fill, padding=(0, 2, 4, 2))
        sf.pack(fill="both", expand=True)
        paned.add(outer, weight=weight)
        sections.append((name or title, outer, sf))
        return sf.inner

    ftab = section("Folders", 0, name="folders")
    ftab.columnconfigure(1, weight=1)

    # --- folders
    def browse_dir(key, title):
        d = filedialog.askdirectory(title=title, initialdir=v[key].get() or str(Path.home()))
        if d:
            v[key].set(d)

    def browse_map():
        f = filedialog.askopenfilename(title="Hot-pixel map", filetypes=[("Hot-pixel map", "*.npz"), ("All files", "*.*")],
                                       initialdir=str(Path(v["map"].get()).parent if v["map"].get() else HERE))
        if f:
            v["map"].set(f)

    rows = [("Input folder", "input", lambda: browse_dir("input", "Folder with photos/videos to clean")),
            ("Output folder", "output", lambda: browse_dir("output", "Folder for cleaned files")),
            ("Hot-pixel map", "map", browse_map)]
    for r, (label, key, cmd) in enumerate(rows):
        ttk.Label(ftab, text=label).grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(ftab, textvariable=v[key]).grid(row=r, column=1, sticky="ew", padx=6)
        ttk.Button(ftab, text="Browse...", command=cmd).grid(row=r, column=2)
    chk = ttk.Frame(ftab)
    chk.grid(row=3, column=1, columnspan=2, sticky="w")
    ttk.Checkbutton(chk, text="Include subfolders", variable=v["recursive"]).pack(side="left")
    ttk.Checkbutton(chk, text="Skip files already cleaned",
                    variable=v["skip_existing"]).pack(side="left", padx=(18, 0))
    ttk.Label(ftab, text="Output layout").grid(row=4, column=0, sticky="w", pady=3)
    lay = ttk.Frame(ftab)
    lay.grid(row=4, column=1, columnspan=2, sticky="ew")
    ttk.Combobox(lay, textvariable=v["layout"], values=list(LAYOUT_CHOICES), state="readonly", width=26)\
        .pack(side="left", padx=(6, 0))
    layout_hint = ttk.Label(lay, style="Hint.TLabel")
    layout_hint.pack(side="left", padx=(10, 0))

    def show_layout(*_):
        out = Path(v["output"].get() or "Processed").name or "Processed"
        src = Path(v["input"].get()).name if v["input"].get() else "122NCD90"
        if src.upper() == "DCIM" or v["recursive"].get():
            src = "122NCD90"
        mode = LAYOUT_CHOICES.get(v["layout"].get(), "folders")
        sep = "\\" if sys.platform == "win32" else "/"
        ex = {"folders": f"{out}{sep}{src}{sep}DSC_0001_clean.tif",
              "prefix": f"{out}{sep}{src}_DSC_0001_clean.tif",
              "flat": f"{out}{sep}DSC_0001_clean.tif"}[mode]
        layout_hint.config(text=f"e.g. {ex}" + ("  (same names from different folders overwrite each other!)"
                                                 if mode == "flat" else ""))
    for key in ("layout", "output", "input", "recursive"):
        v[key].trace_add("write", show_layout)
    show_layout()


    # --- files to clean (optional: empty = whole input folder)
    selected = []
    drop_ok = [sys.platform == "win32"]
    fp = section("Files to clean", 1, fill=True, name="files")
    fp.columnconfigure(0, weight=1)
    fp.rowconfigure(0, weight=1)
    sel_tree = ttk.Treeview(fp, columns=("folder", "size"), height=5, selectmode="extended")
    sel_tree.heading("#0", text="Name")
    sel_tree.heading("folder", text="Folder")
    sel_tree.heading("size", text="Size")
    sel_tree.column("#0", width=200, stretch=False)
    sel_tree.column("folder", width=300, stretch=True)
    sel_tree.column("size", width=90, anchor="e", stretch=False)
    sel_sb = ttk.Scrollbar(fp, orient="vertical", command=sel_tree.yview)
    sel_tree.configure(yscrollcommand=sel_sb.set)
    sel_tree.grid(row=0, column=0, sticky="nsew")
    sel_sb.grid(row=0, column=1, sticky="ns")
    side_btns = ttk.Frame(fp)
    side_btns.grid(row=0, column=2, sticky="n", padx=(8, 0))
    sel_hint = ttk.Label(fp, style="Hint.TLabel")
    sel_hint.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

    def refresh_selection():
        sel_tree.delete(*sel_tree.get_children())
        total = 0
        for p in selected:
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
            total += size
            sel_tree.insert("", "end", iid=str(p), text=p.name, values=(str(p.parent), H.human_size(size)))
        if selected:
            sel_hint.config(text=f"{len(selected)} file{'s' if len(selected) != 1 else ''} ({H.human_size(total)}) - "
                                 "only these are cleaned. " +
                                 ("Drag in more, or " if drop_ok[0] else "") + "Clear to use the input folder instead.")
        else:
            fm = "File Explorer" if sys.platform == "win32" else "your file manager"
            paste = "" if sys.platform == "win32" else " You can also copy files there and press Ctrl+V here."
            sel_hint.config(text="Empty: the whole input folder is cleaned. Use Browse files..." +
                                 (f" or drag photos, videos or folders from {fm} onto this window."
                                  if drop_ok[0] else " to pick photos and videos.") + paste)

    def add_files(paths, from_drop=False):
        nonlocal selected
        alog(f"Adding {len(paths)} item(s) to the list ({'drop' if from_drop else 'browser'})")
        files = expand_paths(paths, recursive=True)       # dropped/added folders bring their sub-folders
        selected, n = merge_selection(selected, files)
        refresh_selection()
        skipped = len(paths) - sum(1 for p in paths if Path(p).is_dir() or Path(p).suffix.lower() in SUPPORTED_EXTS)
        msg = f"Added {n} file{'s' if n != 1 else ''}" + (" (already in the list)" if not n and files else "")
        if skipped:
            msg += (f"; ignored {skipped} items that aren't photos or videos" if skipped != 1 else
                    "; ignored 1 item that isn't a photo or video")
        status.config(text=msg + ".")

    def remove_selected():
        nonlocal selected
        gone = set(sel_tree.selection())
        selected = [p for p in selected if str(p) not in gone]
        refresh_selection()

    def clear_selection():
        nonlocal selected
        selected = []
        refresh_selection()

    def open_browser():
        start_dir = v["input"].get() or (str(selected[-1].parent) if selected else "")
        DarkFileBrowser(root, start_dir, add_files,
                        extra_places=[("Input folder", v["input"].get()), ("Output folder", v["output"].get())])

    ttk.Button(side_btns, text="Browse files...", command=logged("Browse files", open_browser)).pack(fill="x")
    ttk.Button(side_btns, text="Remove", command=logged("Remove", remove_selected)).pack(fill="x", pady=(6, 0))
    ttk.Button(side_btns, text="Clear", command=logged("Clear", clear_selection)).pack(fill="x", pady=(6, 0))
    sel_tree.bind("<Delete>", lambda e: remove_selected())

    # --- options
    opt = section("Options", 0, name="options")
    opt.columnconfigure(1, weight=1)

    ttk.Label(opt, text="RAW files save as").grid(row=0, column=0, sticky="w")
    ttk.Combobox(opt, textvariable=v["raw_format"], values=list(RAW_FORMATS), state="readonly", width=16)\
        .grid(row=0, column=1, sticky="w", padx=6, pady=2)

    raw_note = ttk.Label(opt, style="Hint.TLabel")
    raw_note.grid(row=0, column=2, sticky="w")
    ttk.Label(opt, text="RAW brightness").grid(row=1, column=0, sticky="w")
    bright_label = ttk.Label(opt, width=16)

    def show_bright(*_):
        st = round(v["bright_stops"].get() * 2) / 2
        v["bright_stops"].set(st)
        bright_label.config(text="as shot" if st == 0 else f"{st:+.1f} stop{'s' if abs(st) != 1 else ''}")
    bright_scale = ttk.Scale(opt, from_=-1, to=3, variable=v["bright_stops"], command=show_bright)
    bright_scale.grid(row=1, column=1, sticky="ew", padx=6, pady=2)
    bright_label.grid(row=1, column=2, sticky="w")
    show_bright()

    ttk.Label(opt, text="RAW noise reduction").grid(row=2, column=0, sticky="w")
    noise_box = ttk.Combobox(opt, textvariable=v["noise"], values=list(NOISE_PRESETS), state="readonly", width=16)
    noise_box.grid(row=2, column=1, sticky="w", padx=6, pady=2)

    def raw_format_changed(*_):
        fmt = RAW_FORMATS.get(v["raw_format"].get(), "tif")
        dng_only = fmt == "dng"
        # a DNG stays raw: brightness and noise are set later in the raw editor
        bright_scale.state(["disabled"] if dng_only else ["!disabled"])
        noise_box.config(state="disabled" if dng_only else "readonly")
        raw_note.config(text="  edit brightness, colour and noise later in your raw editor" if dng_only else
                        "  settings below apply to the TIFF; the DNG stays raw" if "dng" in fmt else "")
    v["raw_format"].trace_add("write", raw_format_changed)
    raw_format_changed()

    ttk.Label(opt, text="RAW white balance").grid(row=4, column=0, sticky="w")
    ttk.Combobox(opt, textvariable=v["raw_wb"], values=list(RAW_WB_CHOICES), state="readonly", width=26)\
        .grid(row=4, column=1, sticky="w", padx=6, pady=2)
    ttk.Label(opt, style="Hint.TLabel", text="  for filters the camera can't white-balance").grid(
        row=4, column=2, sticky="w")

    ttk.Checkbutton(opt, text="Also fix one-off hot pixels (recommended for exposures over ~1 s)",
                    variable=v["detect_each"]).grid(row=3, column=0, columnspan=3, sticky="w", pady=2)

    ttk.Checkbutton(opt, text="Write diagnostics log", variable=v["diagnostics"])\
        .grid(row=5, column=0, sticky="w", pady=(6, 2))
    note_entry = ttk.Entry(opt, textvariable=v["diag_note"])
    note_entry.grid(row=5, column=1, columnspan=2, sticky="ew", padx=6, pady=(6, 2))
    ttk.Label(opt, text="Notes: filter, light, white balance, temperature...", style="Hint.TLabel")\
        .grid(row=6, column=1, columnspan=2, sticky="w", padx=6)

    def diag_changed(*_):
        note_entry.state(["!disabled"] if v["diagnostics"].get() else ["disabled"])
    v["diagnostics"].trace_add("write", diag_changed)
    diag_changed()

    ttk.Label(opt, text="Files at once").grid(row=4, column=0, sticky="w")
    wf = ttk.Frame(opt)
    wf.grid(row=4, column=1, sticky="w", padx=6, pady=2)
    ttk.Spinbox(wf, from_=0, to=max(1, os.cpu_count() or 1), textvariable=v["workers"], width=5).pack(side="left")
    ttk.Label(wf, text="  (0 = automatic, based on your CPU and free memory)", style="Hint.TLabel").pack(side="left")

    # --- buttons
    act = section(None, 0, name="actions")
    act.columnconfigure(0, weight=1)
    btns = ttk.Frame(act)
    btns.grid(row=0, column=0, sticky="ew", pady=(6, 4))
    clean_btn = ttk.Button(btns, text="Clean", style="Accent.TButton")
    est_btn = ttk.Button(btns, text="Estimate")
    stop_btn = ttk.Button(btns, text="Stop", state="disabled")
    watch_btn = ttk.Button(btns, text="Watch folder")
    open_btn = ttk.Button(btns, text="Open output folder")
    logs_btn = ttk.Button(btns, text="Logs")
    layout_btn = ttk.Button(btns, text="Reset layout")
    for b in (clean_btn, est_btn, stop_btn, watch_btn):
        b.pack(side="left", padx=(0, 6))
    ttk.Checkbutton(btns, text="only new files", variable=v["new_only"]).pack(side="left")
    open_btn.pack(side="right")
    logs_btn.pack(side="right", padx=(0, 6))
    layout_btn.pack(side="right", padx=(0, 6))

    # --- progress + status (always visible)
    prog = ttk.Progressbar(act, mode="determinate")
    prog.grid(row=1, column=0, sticky="ew", pady=(4, 2))
    status = ttk.Label(act, text="Ready.")
    status.grid(row=2, column=0, sticky="w", pady=(0, 2))

    # --- bottom area: Log and Queue share the space as two tabs, so the
    # window fits on the screen and the log always gets the room it needs
    bottom = ttk.Notebook(paned)
    paned.add(bottom, weight=3)
    sections.append(("log", bottom, None))
    logframe = ttk.Frame(bottom, padding=(0, 6, 0, 0))
    qf = ttk.Frame(bottom, padding=(0, 8, 0, 0))
    bottom.add(logframe, text="Log")
    bottom.add(qf, text="Queue")
    show_log = lambda: bottom.select(0)
    show_queue = lambda: bottom.select(1)

    # --- queue: sets of files + options, cleaned one after another
    qf.columnconfigure(0, weight=1)
    qf.rowconfigure(0, weight=1)
    q_tree = ttk.Treeview(qf, columns=("what", "out", "opts"), show="headings", height=4,
                          selectmode="none")
    for col, title, width, stretch in (("what", "Clean", 190, False), ("out", "Into", 150, False),
                                       ("opts", "Options", 260, True)):
        q_tree.heading(col, text=title, anchor="w")
        q_tree.column(col, width=width, stretch=stretch, anchor="w")
    q_tree.tag_configure("running", foreground=PALETTE["accent"])
    q_tree.tag_configure("failed", foreground="#e06c6c")
    q_sb = ttk.Scrollbar(qf, orient="vertical", command=q_tree.yview)
    q_tree.configure(yscrollcommand=q_sb.set)
    q_tree.grid(row=0, column=0, sticky="nsew")
    q_sb.grid(row=0, column=1, sticky="ns")
    q_btns_box = make_scroll_frame(tk, ttk, qf, fit_width=True, padding=(0, 0, 2, 0))
    q_btns_box.grid(row=0, column=2, sticky="ns", padx=(8, 0))
    q_btns = q_btns_box.inner
    add_q_btn = ttk.Button(q_btns, text="Add to Queue")
    rem_q_btn = ttk.Button(q_btns, text="Remove from Queue")
    est_q_btn = ttk.Button(q_btns, text="Estimate Queue")
    run_q_btn = ttk.Button(q_btns, text="Clean Queue", style="Accent.TButton")
    for i, b in enumerate((add_q_btn, rem_q_btn, est_q_btn, run_q_btn)):
        b.pack(fill="x", pady=(0 if i == 0 else 6, 0))
    q_hint = ttk.Label(qf, style="Hint.TLabel")
    q_hint.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

    # --- log
    logframe.columnconfigure(0, weight=1)
    logframe.rowconfigure(0, weight=1)
    c = PALETTE
    logbox = tk.Text(logframe, height=9, state="disabled", wrap="word", font=FONTS["mono"],
                     bg=c["log"], fg=c["fg"], insertbackground=c["fg"], selectbackground=c["accent"],
                     selectforeground="#111111", relief="flat", borderwidth=0, padx=6, pady=4,
                     highlightthickness=1, highlightbackground=c["border"], highlightcolor=c["border"])
    logscroll = ttk.Scrollbar(logframe, orient="vertical", command=logbox.yview)
    logbox.configure(yscrollcommand=logscroll.set)
    logbox.grid(row=0, column=0, sticky="nsew")
    logscroll.grid(row=0, column=1, sticky="ns")

    def log(msg):
        logbox.configure(state="normal")
        logbox.insert("end", msg + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")

    job_state = {}                                    # set id -> "running" / "failed"
    set_prefix = [""]                                 # "Set 2 of 3 - " while the queue runs

    def refresh_queue():
        q_tree.delete(*q_tree.get_children())
        with runner.jobs_lock:
            jobs = list(runner.jobs)
        for i, job in enumerate(jobs, 1):
            what, out, opts = job_summary(job)
            st = job_state.get(job["id"])
            q_tree.insert("", "end", iid=job["id"], values=(f"{i}. {what}", out, opts),
                          tags=(st,) if st else ())
        bottom.tab(1, text=f"Queue ({len(jobs)})" if jobs else "Queue")
        if jobs:
            q_hint.config(text=f"{len(jobs)} set{'s' if len(jobs) != 1 else ''} queued. Each set keeps the folders, "
                               "files and options it had when added; finished sets leave the queue.")
        else:
            q_hint.config(text="Empty. Set up the folders/files and options, then Add to Queue; repeat for "
                               "each set with different options, then Clean Queue runs them all.")
        busy = is_running[0]
        run_q_btn.config(state="disabled" if busy or not jobs else "normal")
        est_q_btn.config(state="disabled" if busy or not jobs else "normal")
        last_running = bool(jobs) and jobs[-1]["id"] == runner.running_job
        rem_q_btn.config(state="disabled" if not jobs or last_running else "normal")

    def add_to_queue():
        cur = current()
        files = list(selected)
        err = check_settings(cur, files)
        if err:
            messagebox.showwarning(APP_NAME, err)
            return
        save_settings(cur)
        job = make_job(cur, files)
        runner.add_job(job)
        what, out, opts = job_summary(job)
        alog(f"Queued set {job['id']}: {what} -> {out} ({opts})")
        status.config(text=f"Added to the queue: {what} -> {out}" +
                           (" (it will run after the current set)" if runner.running_job else "."))
        refresh_queue()
        runner.check_overlaps_async()                 # warns in the log if files are in several sets

    def remove_from_queue():
        job = runner.remove_last_job()
        if job is not None:
            job_state.pop(job["id"], None)
            what, out, _ = job_summary(job)
            alog(f"Removed queued set {job['id']}")
            status.config(text=f"Removed from the queue: {what} -> {out}.")
        refresh_queue()

    def estimate_queue():
        if runner.busy:
            return
        with runner.jobs_lock:
            n = len(runner.jobs)
        if not n:
            return
        logbox.configure(state="normal")
        logbox.delete("1.0", "end")
        logbox.configure(state="disabled")
        prog["value"] = 0
        status.config(text="Scanning the queued sets...")
        show_log()
        set_running(True, "queue_estimate")
        if not runner.start_queue_estimate():
            set_running(False)

    def clean_queue():
        if runner.busy:
            return
        with runner.jobs_lock:
            n = len(runner.jobs)
        if not n:
            return
        logbox.configure(state="normal")
        logbox.delete("1.0", "end")
        logbox.configure(state="disabled")
        prog["value"] = 0
        job_state.clear()
        status.config(text="Starting the queue...")
        show_log()
        set_running(True, "queue")
        if not runner.start_queue():
            set_running(False)
        refresh_queue()

    def set_running(on, mode="fix"):
        is_running[0] = on
        refresh_queue()
        clean_btn.config(state="disabled" if on else "normal")
        est_btn.config(state="disabled" if on else "normal")
        watch_btn.config(state="disabled" if on else "normal")
        stop_btn.config(state="normal" if on else "disabled",
                        text="Stop watching" if (on and mode == "watch") else "Stop")
        if on and mode == "watch":
            prog.config(mode="indeterminate")
            prog.start(15)
        else:
            prog.stop()
            prog.config(mode="determinate")

    def start(mode):
        cur = current()
        files = list(selected) if mode != "watch" else None
        err = check_settings(cur, files)
        if err:
            messagebox.showwarning(APP_NAME, err)
            return
        save_settings(cur)
        logbox.configure(state="normal")
        logbox.delete("1.0", "end")
        logbox.configure(state="disabled")
        prog["value"] = 0
        status.config(text="Scanning files..." if mode == "estimate" else "Starting...")
        show_log()
        set_running(True, mode)
        runner.start(cur, mode, files)

    def stop():
        runner.stop.set()
        status.config(text="Stopping after the files already in progress...")
        stop_btn.config(state="disabled")

    def open_output():
        d = v["output"].get()
        if d and Path(d).is_dir():
            if sys.platform == "win32":
                os.startfile(d)
            else:
                import subprocess
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", d])

    def open_logs():
        d = settings_path().parent / "logs"
        alog("Opening log folder")
        if d.is_dir():
            if sys.platform == "win32":
                os.startfile(d)
            else:
                import subprocess
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(d)])

    clean_btn.config(command=logged("Clean", lambda: start("fix")))
    est_btn.config(command=logged("Estimate", lambda: start("estimate")))
    watch_btn.config(command=logged("Watch folder", lambda: start("watch")))
    stop_btn.config(command=logged("Stop", stop))
    add_q_btn.config(command=logged("Add to Queue", add_to_queue))
    rem_q_btn.config(command=logged("Remove from Queue", remove_from_queue))
    est_q_btn.config(command=logged("Estimate Queue", estimate_queue))
    run_q_btn.config(command=logged("Clean Queue", clean_queue))
    open_btn.config(command=logged("Open output folder", open_output))
    logs_btn.config(command=open_logs)

    def poll():
        APP_LOG["beat"] = time.time()                 # heartbeat for the freeze watchdog
        try:
            while True:
                kind, payload = runner.q.get_nowait()
                if kind == "log":
                    log(payload)
                    alog("Run: " + payload)
                elif kind == "progress":
                    done, total, left = payload
                    prog.config(maximum=max(total, 1))
                    prog["value"] = done
                    eta = f" - about {H.human_time(left)} left" if done < total and left > 0 else ""
                    status.config(text=f"{set_prefix[0]}{done} of {total} files done{eta}")
                elif kind == "watching":
                    status.config(text="Watching for new files...")
                elif kind == "summary":
                    if payload.startswith("Queue "):
                        set_prefix[0] = ""
                    status.config(text=set_prefix[0] + payload)
                elif kind == "overlap":
                    status.config(text=status.cget("text").rstrip(".") +
                                  " - note: some files are in more than one set (see the log).")
                elif kind == "job":
                    jid, num, total, state = payload
                    if state == "start":
                        set_prefix[0] = f"Set {num} of {total} - "
                        job_state[jid] = "running"
                        prog["value"] = 0
                        status.config(text=f"Set {num} of {total} - starting...")
                    elif state == "failed":
                        job_state[jid] = "failed"
                    else:
                        job_state.pop(jid, None)
                    refresh_queue()
                elif kind == "done":
                    set_running(False)
                    if payload == "queue":
                        set_prefix[0] = ""
                        for k in [k for k, st in job_state.items() if st == "running"]:
                            job_state.pop(k)
                        refresh_queue()
                    if payload == "watch":
                        status.config(text="Stopped watching.")
                    elif status.cget("text").startswith(("Starting", "Stopping", "Scanning")):
                        status.config(text="Ready.")
        except queue.Empty:
            pass
        root.after(100, poll)

    def on_close():
        alog("Window closing")
        save_settings(current())
        if runner.busy:
            if not messagebox.askyesno(APP_NAME, "Cleaning is still running. Stop and close?"):
                return
            runner.stop.set()
        if color is not None:
            color.close()
        root.destroy()

    # --- Color tab (colour looks for cleaned photos); optional, the Clean tab works without it
    G = sys.modules.get(__name__)
    if G is None:                                  # loaded without a module entry (tests)
        import types
        G = types.SimpleNamespace(**globals())
    G.current_map = lambda: v["map"].get()
    G.current_raw_wb = lambda: RAW_WB_CHOICES.get(v["raw_wb"].get(), "as-shot")
    G.color_output_dir = lambda src: (Path(v["output"].get()) / "Color") if v["output"].get() else Path(src).parent
    G.color_places = lambda: [("Output folder", v["output"].get()), ("Input folder", v["input"].get())]
    color = None
    try:
        import ir_color_ui
        color = ir_color_ui.build_color_tab(G, root, nb)
        alog("Color tab ready")
    except Exception as e:
        alog(f"Color tab not available: {e}", "error", exc=True)

    def color_tab_active():
        try:
            return color is not None and nb.select() == str(color.frame)
        except Exception:
            return False

    def route_paths(paths, from_drop=True):
        """Dropped/pasted files go to the Color tab when it's showing, else to Files to clean."""
        if color_tab_active():
            photos = [p for p in paths if color.accepts(p)]
            if photos:
                color.load(photos[0])
                return
        add_files(paths, from_drop=from_drop)

    dropped = []
    if s.get("drag_drop", True):
        enable_drop = enable_windows_drop if sys.platform == "win32" else enable_tkdnd_drop
        drop_ok[0] = enable_drop(root, lambda paths: dropped.append(paths))
    else:
        drop_ok[0] = False
    alog(f"Drag and drop {'enabled' if drop_ok[0] else 'not available (or turned off in settings)'}")

    def paste_files(e=None):
        try:
            if root.focus_get() is not None and root.focus_get().winfo_class() in (
                    "TEntry", "Entry", "Text", "TCombobox", "TSpinbox"):
                return None                        # normal text paste into a box
        except Exception:
            pass
        text = ""
        for kind in ("UTF8_STRING", "STRING"):
            try:
                text = root.clipboard_get(type=kind)
                break
            except Exception:
                continue
        paths = paths_from_clipboard(text)
        if paths:
            alog(f"Pasted {len(paths)} path(s)")
            route_paths(paths)
            return "break"
        return None
    root.bind_all("<Control-v>", paste_files, add="+")
    root.bind_all("<Control-V>", paste_files, add="+")
    refresh_selection()
    refresh_queue()
    if runner.jobs:
        alog(f"Loaded {len(runner.jobs)} queued set(s) from the last session")

    def drain_drops():
        while dropped:
            paths = dropped.pop(0)
            alog(f"Dropped {len(paths)} item(s): {paths[:5]}{' ...' if len(paths) > 5 else ''}")
            route_paths(paths)
        root.after(150, drain_drops)
    root.after(150, drain_drops)

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(100, poll)
    if not Path(v["map"].get()).is_file():
        log("Tip: choose your hot-pixel map (hotpixels_D90.npz) for the most accurate results.")
    if log_path:
        log(f"Session log: {log_path}")
    # --- section sizes: drag the bars between sections; remembered between sessions
    SASH = 8
    MINS = {"folders": 70, "files": 110, "options": 110, "log": 140}

    def apply_layout(heights=None, tries=0):
        total = paned.winfo_height()
        if total <= 1:
            if tries < 20:
                root.after(100, lambda: apply_layout(heights, tries + 1))
            return
        names = [n for n, _, _ in sections]
        n = len(sections)
        if heights and len(heights) == n - 1:
            hs = [max(20, int(h)) for h in heights]
        else:
            hs = [o.winfo_reqheight() for _, o, _ in sections[:-1]]
        room = total - SASH * (n - 1) - MINS["log"]
        over = sum(hs) - room
        # too tall for the window: shrink the files list, then options, then folders
        # (the buttons/progress block keeps its size so it can always be reached)
        for key in ("files", "options", "folders"):
            if over <= 0:
                break
            i = names.index(key)
            cut = min(over, max(0, hs[i] - MINS[key]))
            hs[i] -= cut
            over -= cut
        targets, pos = [], 0
        for h in hs:
            pos += h
            targets.append(pos)
            pos += SASH
        # each bar is limited by its neighbours, so set them in both orders
        order = list(range(len(targets)))
        for seq in (order, order[::-1], order):
            for i in seq:
                try:
                    paned.sashpos(i, targets[i])
                except Exception:
                    pass
        alog(f"Section sizes: {dict(zip(names, hs))} (window area {total}px)")

    def current_heights():
        try:
            ps = [paned.sashpos(i) for i in range(len(sections) - 1)]
        except Exception:
            return None
        return [ps[0]] + [ps[i] - ps[i - 1] - SASH for i in range(1, len(ps))]

    def reset_layout():
        for sf in SCROLL_FRAMES:
            sf.natural()
        root.update_idletasks()
        apply_layout(None)
        status.config(text="Layout reset. Drag the bars between the sections to resize them.")
    layout_btn.config(command=logged("Reset layout", reset_layout))

    def remember_layout():
        save_layout({"window": root.geometry(), "sections": current_heights()})

    root.protocol("WM_DELETE_WINDOW", lambda: (remember_layout(), on_close()))
    enable_wheel_scrolling(root)
    root.update_idletasks()                       # measure every section first
    for sf in SCROLL_FRAMES:
        sf.natural()
    saved_layout = load_layout()
    fit_to_screen(root, saved=saved_layout.get("window"))
    root.after(150, lambda: apply_layout(saved_layout.get("sections")))
    root.mainloop()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()          # needed if this is ever packaged as an .exe
    run_gui()
