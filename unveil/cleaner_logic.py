"""Cleaning logic for Unveil: settings, the queue of sets, estimates, the
background Runner and the session log. Taken from the IR Hotpixel Cleaner
window (its GUI-free part) so Unveil runs without the old program's files;
the image work itself is in ir_hotpixel_fix.py / ir_focus.py."""
import json
import os
import queue
import sys
import threading
import time
import re
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent   # the program folder
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ir_hotpixel_fix as H  # noqa: E402  (needs the path above)

APP_NAME = "IR Hotpixel Cleaner"   # also the data folder name (shared settings)
FRAME_COUNTER = re.compile(r"^\s*\d+/\d+ frames\s*$")
NOISE_PRESETS = {                      # label -> (--nr, --nr-chroma)
    "Off": (0.0, 0.0),
    "Light": (0.6, 0.8),
    "Normal": (1.0, 1.0),
    "Strong": (1.8, 1.5),
    "High quality (slower)": (1.0, 1.0),   # non-local means for brightness (see NOISE_METHOD)
}
RAW_FORMATS = {"TIFF (16-bit)": "tif", "DNG (stays raw)": "dng", "TIFF + DNG (both)": "tif+dng",
               "PNG (16-bit)": "png", "JPEG": "jpg"}
DEFAULTS = {
    "input": "", "output": "", "map": str(HERE / "hotpixels_D90.npz"),
    "recursive": False, "raw_format": "TIFF (16-bit)", "bright_stops": 0.0,
    "noise": "Normal", "detect_each": False, "detect_each_iso": 1600, "workers": 0, "cpu_cores": 0, "new_only": True,
    "skip_existing": True, "diagnostics": False, "diag_note": "", "drag_drop": True,
    "raw_wb": "As shot (camera)", "layout": "Folder per camera folder", "blur_check": False,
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
    # the program folder moved (or settings came from another computer): use the map
    # file of the same name next to the program
    mp = s.get("map")
    if mp and not Path(mp).is_file() and (HERE / Path(mp).name).is_file():
        s["map"] = str(HERE / Path(mp).name)
    return s


def save_settings(s):
    try:
        p = settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")          # never a half-written settings file
        tmp.write_text(json.dumps(s, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except Exception as e:
        alog(f"Couldn't save settings: {e}", "warning")


# ------------------------------------------------------------------ queue
QUEUE_KEYS = ("input", "output", "map", "recursive", "layout", "raw_format", "raw_wb", "bright_stops", "noise",
              "detect_each", "detect_each_iso", "workers", "cpu_cores", "skip_existing", "diagnostics", "diag_note", "blur_check")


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
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(keep, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except Exception as e:
        alog(f"Couldn't save the cleaning queue: {e}", "warning")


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
    elif s.get("detect_each_iso"):
        opts.append(f"one-off pixels at ISO {int(s['detect_each_iso'])}+")
    if s.get("skip_existing"):
        opts.append("skip cleaned")
    if s.get("blur_check"):
        opts.append("blur check")
    if s.get("diagnostics"):
        opts.append("diagnostics")
    out = Path(s["output"]).name or s["output"]
    return what, out, ", ".join(opts)


NOISE_METHOD = {"High quality (slower)": "nlm"}     # label -> --nr-method (default: pyramid)


def build_args(s, mode="fix", set_global=True):
    """Turn the window's settings into the script's own options."""
    nr, nrc = NOISE_PRESETS.get(s["noise"], NOISE_PRESETS["Normal"])
    argv = [mode, s["input"], "--out", s["output"], "--map", s["map"],
            "--raw-output", RAW_FORMATS.get(s["raw_format"], "tif"),
            "--raw-wb", RAW_WB_CHOICES.get(s.get("raw_wb"), "as-shot"),
            "--layout", LAYOUT_CHOICES.get(s.get("layout"), "folders"),
            "--bright", f"{2 ** float(s['bright_stops']):.4f}",
            "--nr", str(nr), "--nr-chroma", str(nrc),
            "--workers", "0", "--cpu-cores", "0"]           # automatic: cores and free memory decide
    if NOISE_METHOD.get(s["noise"]):
        argv += ["--nr-method", NOISE_METHOD[s["noise"]]]
    if s["recursive"]:
        argv.append("--recursive")
    if s["detect_each"]:
        argv.append("--detect-each")
    elif s.get("detect_each_iso"):
        argv += ["--detect-each-iso", str(int(s["detect_each_iso"]))]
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
    n = H.plan_cores(files, args.workers, args.cpu_cores)[0] if files else 1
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
        keep = {f.stem for f in old[-14:]}
        for f in d.glob("app_*.crash.txt"):         # crash records of sessions no longer kept,
            try:                                    # and empty ones (nothing went wrong)
                if f.name[:-len(".crash.txt")] not in keep or f.stat().st_size == 0:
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
            _quiet_file_dialogs()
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
    for name in ("Unveil.pyw", "ir_hotpixel_fix.py", "ir_color.py", "ir_focus.py"):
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
        n = 0
        while True:
            time.sleep(0.5)
            n += 1
            if n % 20 == 0:
                _check_crash_file()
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
                alog("Window responding again", "warning")
                reported = False
    threading.Thread(target=run, name="freeze-watchdog", daemon=True).start()


CRASH_FILE_LIMIT = 256 * 1024


def _check_crash_file():
    """Windows reports some harmless internal exceptions (code 0x8001010e, e.g. from
    accessibility tools or drag and drop) as 'fatal' to the crash recorder, which then
    writes every thread's stack each time - thousands of times, megabytes of text and
    a slower program. If the record grows past 256 KB with nothing but those, turn the
    recorder off for this session and say so in the log."""
    fh = APP_LOG.get("fault_fh")
    if not fh or fh.closed or APP_LOG.get("fault_off"):
        return
    try:
        size = os.path.getsize(fh.name)
        if size < CRASH_FILE_LIMIT:
            return
        with open(fh.name, encoding="utf-8", errors="replace") as f:
            text = f.read()
        codes = {c.lower().replace("code ", "") for c in re.findall(
            r"(?:Windows )?[Ff]atal (?:exception|Python error): (code 0x[0-9a-fA-F]{8}|access violation|"
            r"stack overflow|in page error|illegal instruction|int divide by zero|Segmentation fault|Aborted)",
            text)}
        harmless = {"0x8001010e", "0x80010108", "0x8001010d"}
        import faulthandler
        if codes and codes <= harmless:
            faulthandler.disable()
            APP_LOG["fault_off"] = True
            fh.close()
            with open(fh.name, "w", encoding="utf-8") as f:
                f.write(f"(crash recorder switched off: only harmless Windows notices {sorted(codes)} "
                        f"were being reported, {size // 1024} KB of them)\n")
            alog(f"Crash recorder off for this session: {size // 1024} KB of harmless Windows notices "
                 f"({', '.join(sorted(codes))})", "warning")
    except Exception:
        pass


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


_FOCUS = []


def focus_service():
    """The blur check's shared results and per-camera models (created on first use)."""
    if not _FOCUS:
        import ir_focus
        _FOCUS.append(ir_focus.FocusService(H.app_data_dir()))
    return _FOCUS[0]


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

    def blur_check(self, files, out_dir, log):
        """Check the photos just cleaned for blur; flagged ones appear in the Review tab."""
        photos = [Path(f) for f in files if Path(f).suffix.lower() not in H.VIDEO_EXTS]
        if not photos:
            return
        log(f"Checking {len(photos)} photo{'s' if len(photos) != 1 else ''} for blur...")
        try:
            svc = focus_service()
            recs = svc.scan(photos, out_dir, cancel=self.stop)
            summ = svc.summary(recs)
            import ir_focus as F
            flagged = sum(summ.get(k, 0) for k in F.FLAGGED)
            extra = [f"{summ[k]} {txt}" for k, txt in (("motion", "with motion blur"),
                                                          ("burst_soft", "softer than their burst"),
                                                          ("missed", "with focus missing the face")) if summ.get(k)]
            log(f"Blur check: {flagged} of {len(recs)} photo{'s' if len(recs) != 1 else ''} flagged"
                + (f" ({', '.join(extra)})" if extra else "")
                + (" - see the Review tab." if flagged else "."))
            self.q.put(("review", flagged))
        except Exception as e:
            log(f"Blur check failed: {e}")
            alog(f"Blur check failed: {e}", "error", exc=True)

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
            n = H.plan_cores(files, args.workers, args.cpu_cores)[0]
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
            cleaned = []
            dlog = H.DiagLog(out_dir, args, maps, s.get("diag_note", "")) if s.get("diagnostics") else None

            def on_event(kind, payload):
                if kind == "start":
                    self.q.put(("progress", (0, payload, clock.remaining())))
                elif kind == "file":
                    done, total, f, ok, text, secs, dst, dg = payload
                    clock.finished(f, secs, text, dst if ok else None)
                    if ok:
                        history.record(f, dst)
                        cleaned.append(f)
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
            if s.get("blur_check") and cleaned and not self.stop.is_set():
                self.blur_check(cleaned, out_dir, log)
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





def _quiet_file_dialogs():
    """Windows' own Open/Save dialogs raise harmless internal exceptions (code
    0x8001010e) that the crash recorder would log as 'fatal', thousands of times,
    with every thread's stack. Pause the recorder while such a dialog is open."""
    if os.name != "nt":
        return
    try:
        import faulthandler
        from PySide6 import QtWidgets
    except Exception:
        return
    fd = QtWidgets.QFileDialog
    if getattr(fd, "_unveil_quiet", False):
        return

    def wrap(fn):
        def quiet(*a, **k):
            fh = APP_LOG.get("fault_fh")
            faulthandler.disable()
            try:
                return fn(*a, **k)
            finally:
                if fh and not fh.closed:
                    faulthandler.enable(fh, all_threads=True)
        return staticmethod(quiet)
    for name in ("getOpenFileName", "getOpenFileNames", "getSaveFileName", "getExistingDirectory"):
        setattr(fd, name, wrap(getattr(fd, name)))
    fd._unveil_quiet = True
