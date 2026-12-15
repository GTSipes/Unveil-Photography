"""Settings tab: where outside programs are, and where Unveil keeps its data."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from . import core
from .widgets import Bridge, Section, button, hint, path_row

Qt = QtCore.Qt

def _ffmpeg_places():
    from .video import ffmpeg_candidates
    return ffmpeg_candidates()


TOOLS = {
    "darktable_cli": ("Darktable (darktable-cli)", ["darktable-cli"],
                      [r"C:\Program Files\darktable\bin\darktable-cli.exe"]),
    "gimp": ("GIMP", ["gimp", "gimp-3.0", "gimp-2.10"],
             [r"C:\Program Files\GIMP 3\bin\gimp-3.0.exe", r"C:\Program Files\GIMP 3\bin\gimp-3.exe",
              r"C:\Program Files\GIMP 2\bin\gimp-2.10.exe"]),
    "ffmpeg": ("ffmpeg (videos)", ["ffmpeg"], _ffmpeg_places()),
}


def apply_ffmpeg():
    """Tell the video code (Develop, Batch Develop, video cleaning) where ffmpeg is."""
    p = find_tool("ffmpeg")
    if p:
        os.environ["UNVEIL_FFMPEG"] = p
    else:
        os.environ.pop("UNVEIL_FFMPEG", None)
    return p


def apply_gpu():
    """Turn the graphics card on or off as the user chose (off unless chosen)."""
    try:
        import ir_gpu
        ir_gpu.set_enabled(bool(core.load_state().get("use_gpu", False)))
    except Exception:
        pass


def find_tool(key):
    """The saved path of an outside program, or a guess from the usual places."""
    saved = core.load_state().get("tools", {}).get(key)
    if saved and Path(saved).exists():
        return saved
    _label, names, paths = TOOLS[key]
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    for p in paths:
        if Path(p).exists():
            return p
    return ""


def open_folder(path):
    path = str(path)
    if os.name == "nt":
        os.startfile(path)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


class SettingsTab(QtWidgets.QWidget):
    status = QtCore.Signal(str)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.bridge = Bridge()
        self.bridge.message.connect(lambda kind, v: kind == "tools" and (self.dt_lbl.setText(v[0]),
                                                                         self.gimp_lbl.setText(v[1])))
        self.bridge.message.connect(lambda kind, v: kind == "selftest" and self._self_test_done(*v))
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)

        s = Section("Outside programs", key="settings:tools")
        self.edits = {}
        for key, (label, _n, _p) in TOOLS.items():
            e = QtWidgets.QLineEdit(find_tool(key))
            e.setPlaceholderText("Not found - click Browse")
            e.editingFinished.connect(self._save)
            self.edits[key] = e
            s.row(path_row(e, f"Where is {label}?", folder=False, parent=self,
                           filters="Programs (*.exe);;All files (*)"), label=label)
        s.row(hint("Darktable is used without its window (darktable-cli) to develop RAW photos in the "
                   "Develop tab ('Develop RAW with'), with its own private settings - your Darktable library "
                   "isn't touched. GIMP is where photos are sent for further editing. ffmpeg writes videos "
                   "(H.264 MP4) with their sound; without it videos are saved silently. To install it: "
                   "winget install \"FFmpeg (Essentials Build)\" in a terminal, then restart Unveil."))
        self.dt_lbl = hint("", wrap=False)
        s.row(self.dt_lbl, button("Check", self._check_tools), None, label="Status")
        self.gimp_lbl = hint("", wrap=False)
        s.row(self.gimp_lbl, button("Install GIMP plugin", self._install_plugin), None, label="GIMP plugin")
        s.row(hint("The plugin adds File > Send back to Unveil in GIMP: it saves a flattened copy next to the "
                   "file (<name>_gimp.tif, never over it) and opens that in Unveil's Develop tab. Restart GIMP "
                   "after installing."))
        lay.addWidget(s)
        QtCore.QTimer.singleShot(1500, self._check_tools)

        s = Section("Speed", key="settings:speed")
        import ir_gpu
        ok, what = ir_gpu.available()
        self.gpu_chk = QtWidgets.QCheckBox("Use the graphics card where it's quicker")
        self.gpu_chk.setChecked(bool(core.load_state().get("use_gpu", False)) and ok)
        self.gpu_chk.setEnabled(ok)
        self.gpu_chk.toggled.connect(self._gpu_toggled)
        s.row(self.gpu_chk, None)
        self.gpu_lbl = hint((f"Graphics card: {what}." if ok else f"Not available here: {what}.") +
                            " Used for the step it does faster than the processor: the edge-aware "
                            "smoothing behind Develop's detail and mask tools. Everything else, noise "
                            "reduction included, stays on the processor, which measured as fast or faster "
                            "for it. If the card or its driver ever fails, Unveil goes back to the "
                            "processor and notes it in the log. Results can differ from the processor's by "
                            "a hair.")
        s.row(self.gpu_lbl)
        lay.addWidget(s)

        s = Section("Data", key="settings:data")
        d = core.data_dir()
        s.row(QtWidgets.QLabel(str(d)), button("Open", lambda: open_folder(d)), None, label="Data folder")
        logs = d / "logs"
        s.row(QtWidgets.QLabel(str(logs)), button("Open", lambda: open_folder(logs)), None, label="Logs")
        s.row(hint("Settings, the cleaning queue, saved looks and the per-camera blur models live here. "
                   "They are shared with the old IR Hotpixel Cleaner window."))
        prof = core.data_dir() / "lensfun"
        try:
            from . import lenses as LN
            prof_txt = LN.status()
        except Exception as e:
            prof_txt = f"camera profiles not available: {e}"
        self.prof_lbl = hint(prof_txt + ". Lens and noise profiles come from darktable's install; put newer "
                             "lensfun XML files in the folder on the right to add or update lenses.")
        s.row(self.prof_lbl, button("Open", lambda: (prof.mkdir(parents=True, exist_ok=True), open_folder(prof))),
              label="Camera profiles")
        self.test_btn = button("Run self-test", self.run_self_test,
                               "Check that Unveil works on this computer: every engine and tab is tried on "
                               "made-up test pictures (about a minute). Your photos and settings aren't touched.")
        self.test_lbl = hint("", wrap=True)
        s.row(self.test_btn, self.test_lbl, label="Self-test")
        lay.addWidget(s)

        from .notify import NotifySection
        s = Section("Notifications", key="settings:notify")
        self.notify_box = NotifySection(lambda: getattr(self.main, "notifier", None))
        s.row(self.notify_box)
        lay.addWidget(s)

        from .maplearn_panel import MapLearnSection
        self.maplearn = MapLearnSection(self)
        self.maplearn.status.connect(self.status)
        lay.addWidget(self.maplearn)

        s = Section("Blur check", key="settings:blur")
        from .core import F
        det, kind = F.face_detector()
        models_dir = F.face_model_dirs()[0]
        if det is not None:
            face_txt = f"Face check on ({'YuNet' if kind == 'yunet' else 'Haar cascade'}: {Path(F._FACE['path']).name})"
        else:
            face_txt = "Face check off - no face model file found"
        self.face_lbl = QtWidgets.QLabel(face_txt)
        s.row(self.face_lbl, button("Open Models folder", lambda: (models_dir.mkdir(exist_ok=True),
                                                                    open_folder(models_dir))), None)
        s.row(hint("The face check finds photos where the focus missed a person's face. It needs one model file "
                   "from OpenCV in the Models folder (then restart Unveil): face_detection_yunet_2023mar.onnx "
                   "from github.com/opencv/opencv_zoo (models/face_detection_yunet), or "
                   "haarcascade_frontalface_default.xml from github.com/opencv/opencv (data/haarcascades). "
                   "Bursts, spot check and training work without it."))
        lay.addWidget(s)

        s = Section("Cameras", key="settings:cameras", open_=False)
        s.row(hint("Camera profiles (sensor, filters you own, UV/IR white-balance defaults) will be set "
                   "up here. For now: per-camera blur strictness is in Review > Camera models, and the "
                   "hot-pixel map is chosen in the Clean tab."))
        lay.addWidget(s)

        about = hint(f"{core.APP_NAME} {core.VERSION}  -  Qt {QtCore.qVersion()}, "
                     f"Python {sys.version.split()[0]}", wrap=False)
        lay.addWidget(about)
        lay.addStretch(1)

    def busy_tasks(self):
        return self.maplearn.busy_tasks()

    def _check_tools(self):
        """Ask both programs for their version (in the background)."""
        import threading
        from . import darktable as DT
        from . import gimp as G
        dt, gp = self.edits["darktable_cli"].text().strip(), self.edits["gimp"].text().strip()
        ff = self.edits["ffmpeg"].text().strip()
        self.dt_lbl.setText("Checking...")

        known = dict(core.load_state().get("tool_versions", {}))

        def ver(exe, ask):
            """A program's version, asked once per program file (it can take seconds)."""
            try:
                stamp = f"{Path(exe).stat().st_mtime:.0f}"
            except OSError:
                return ""
            k = known.get(exe)
            if k and k[0] == stamp:
                return k[1]
            v = ask(exe)
            known[exe] = [stamp, v]
            core.save_state({"tool_versions": known})
            return v

        def work():
            dv = ver(dt, DT.version) if dt and Path(dt).exists() else "darktable-cli not found"
            gv = ver(gp, G.version) if gp and Path(gp).exists() else ""
            self._gimp_ver = gv
            plug = ("installed" if G.plugin_installed(gv) else "not installed") if gv else "GIMP not found"
            fv = ver(ff, _ffmpeg_version) if ff and Path(ff).exists() else "not found"
            self.bridge.message.emit("tools", (f"{dv}   |   GIMP {gv or 'not found'}   |   ffmpeg {fv}", plug))
        threading.Thread(target=work, daemon=True).start()

    def run_self_test(self, *_):
        """tests/run_tests.py in a separate Python (no window), results shown when done."""
        import threading
        script = core.HERE / "tests" / "run_tests.py"
        if not script.is_file():
            QtWidgets.QMessageBox.information(self, "Self-test", f"The self-test isn't here: {script}")
            return
        exe = Path(sys.executable)
        if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").is_file():
            exe = exe.with_name("python.exe")
        self.test_btn.setEnabled(False)
        self.test_lbl.setText("Running... (about a minute)")
        core.alog("Settings: self-test started")

        def work():
            try:
                kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
                r = subprocess.run([str(exe), "-u", str(script)], capture_output=True, text=True, timeout=1800,
                                   cwd=str(core.HERE), encoding="utf-8", errors="replace", **kw)
                out = (r.stdout or "") + (("\n" + r.stderr[-3000:]) if r.returncode and r.stderr else "")
                self.bridge.message.emit("selftest", (r.returncode, out))
            except Exception as e:
                self.bridge.message.emit("selftest", (-1, str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _self_test_done(self, code, text):
        self.test_btn.setEnabled(True)
        last = [ln for ln in text.strip().splitlines() if ln.strip()][-1:] or ["no output"]
        self.test_lbl.setText(("All passed: " if code == 0 else "Problems found: ") + last[0])
        core.alog(f"Settings: self-test finished ({code}): {last[0]}")
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Self-test")
        box.setText(("Everything works." if code == 0 else "Some checks failed - details below.") +
                    "\n" + last[0])
        box.setDetailedText(text)
        box.setIcon(QtWidgets.QMessageBox.Information if code == 0 else QtWidgets.QMessageBox.Warning)
        box.show()

    def _install_plugin(self):
        from . import gimp as G
        gp = self.edits["gimp"].text().strip()
        ver = getattr(self, "_gimp_ver", "") or (G.version(gp) if gp else "")
        if not ver:
            QtWidgets.QMessageBox.information(self, "GIMP", "Set where GIMP is first (above).")
            return
        try:
            f = G.install_plugin(ver)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "GIMP", f"Couldn't install the plugin: {e}")
            return
        self.gimp_lbl.setText("installed")
        self.status.emit(f"GIMP plugin installed in {f.parent} - restart GIMP to see File > Send back to Unveil.")

    def _gpu_toggled(self, on):
        core.save_state({"use_gpu": bool(on)})
        apply_gpu()
        core.alog(f"Graphics card {'on' if on else 'off'}")

    def _save(self):
        tools = dict(core.load_state().get("tools", {}))
        for k, e in self.edits.items():
            tools[k] = e.text().strip()
        core.save_state({"tools": tools})
        apply_ffmpeg()


def _ffmpeg_version(exe):
    try:
        out = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True, text=True, timeout=20,
                             creationflags=0x08000000 if os.name == "nt" else 0).stdout
        return out.split()[2] if out.startswith("ffmpeg version") else "found"
    except Exception:
        return "found (didn't answer)"
