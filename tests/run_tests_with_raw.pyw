"""Double-click: run the self-test, including one Darktable develop of the first
NEF in the Clean tab's input folder (read only). Results: tests/last_results.txt"""
import json, os, subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
args = [sys.executable.replace("pythonw", "python"), str(here / "run_tests.py")]
try:
    s = json.loads((Path(os.environ.get("APPDATA", "")) / "IR Hotpixel Cleaner" / "settings.json").read_text())
    raw = next(iter(sorted(Path(s["input"]).glob("*.NEF"))), None)
    if raw:
        args += ["--raw", str(raw)]
except Exception:
    pass
subprocess.run(args, creationflags=0x08000000 if os.name == "nt" else 0)
