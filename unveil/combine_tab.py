"""Combine tab: merge UV, visible and infrared frames of one scene (aligned
automatically) into a UV colour blend, bee view, tricolour or IR colour blend;
and stack night-sky frames."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from . import combine as CB
from . import core
from .core import C

try:
    from ir_astro import METHODS
except ImportError:                                  # pragma: no cover
    METHODS = {"Average, outliers removed (satellites, planes)": "sigma"}
try:
    from ir_burst import NOISE as BURST_NOISE, SIZES as BURST_SIZES
except ImportError:                                  # pragma: no cover
    BURST_SIZES = {"Same size": 1.0}
    BURST_NOISE = {"Normal": None}
from .widgets import Bridge, PhotoCanvas, Section, accent, button, hint, np_to_qimage, scroll_panel

Qt = QtCore.Qt

ABOUT = {
    "UV + visible colour blend": "Brightness from the UV frame, colour from a normal visible frame shot from "
                                 "the same spot (Kolari's 'Color' blend). Static subjects only.",
    "Bee view (UV, blue, green)": "What a bee's three receptors see, the scientific standard: UV shown as "
                                  "blue, blue as green, green as red. Needs a UV frame and a visible frame.",
    "Tricolour (IR, visible, UV)": "Multispectral false colour: infrared as red, visible as green, UV as blue.",
    "IR + visible colour blend": "Brightness (foliage glow) from the infrared frame, colour from the "
                                 "visible frame.",
}


class CombineTab(QtWidgets.QWidget):
    status = QtCore.Signal(str)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.bridge = Bridge()
        self.bridge.message.connect(self._on_message)
        self.result = None
        self.busy = False
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.canvas = PhotoCanvas()
        self.canvas.message = "Choose the frames on the right, then Preview."
        lay.addWidget(self.canvas, 1)
        area, panel = scroll_panel(400)
        lay.addWidget(area)

        st = core.load_state().get("combine", {})
        s = Section("Frames of one scene", key="combine:frames")
        self.edits = {}
        for role, name in CB.ROLE_NAMES.items():
            e = QtWidgets.QLineEdit(st.get(role, ""))
            e.setPlaceholderText("Photo file")
            self.edits[role] = e
            s.row(QtWidgets.QLabel(name))
            s.row(e, button("...", lambda _=False, r=role: self._browse(r)))
        panel.addWidget(s)

        s = Section("Combine", key="combine:mode")
        self.mode_box = QtWidgets.QComboBox()
        self.mode_box.addItems(list(CB.MODES))
        self.mode_box.setCurrentText(st.get("mode", "UV + visible colour blend"))
        self.mode_box.currentTextChanged.connect(self._mode_changed)
        s.row(self.mode_box)
        self.about = hint("")
        s.row(self.about)
        self.align_chk = QtWidgets.QCheckBox("Line the frames up automatically")
        self.align_chk.setChecked(st.get("align", True))
        self.bal_chk = QtWidgets.QCheckBox("Balance the channels (stretch each one)")
        self.bal_chk.setChecked(st.get("balance", True))
        s.row(self.align_chk)
        s.row(self.bal_chk)
        self.prev_btn = accent(button("Preview", lambda: self.run(preview=True)))
        self.save_btn = button("Save full size...", lambda: self.run(preview=False))
        s.row(self.prev_btn, self.save_btn, None)
        self.notes = hint("")
        s.row(self.notes)
        panel.addWidget(s)
        # ---- night sky stacking
        s = Section("Stack night-sky frames", key="combine:stack")
        s.row(hint("Many photos of the same patch of sky, averaged: noise drops, faint nebulae appear, and "
                   "satellite / plane trails are removed. Frames are lined up by their stars (the sky turns "
                   "between shots). Then open the result in Develop and pick a Night sky or Nebula look."))
        self.stack_list = QtWidgets.QListWidget()
        self.stack_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.stack_list.setMinimumHeight(120)
        for f in st.get("stack", []):
            self.stack_list.addItem(f)
        s.row(self.stack_list)
        s.row(button("Add photos...", self._stack_add), button("Remove", self._stack_remove),
              button("Clear", self._stack_clear), None)
        self.stack_method = QtWidgets.QComboBox()
        self.stack_method.addItems(list(METHODS))
        self.stack_method.setCurrentText(st.get("stack_method", next(iter(METHODS))))
        s.row(QtWidgets.QLabel("Combine"), self.stack_method)
        self.stack_align = QtWidgets.QCheckBox("Line the frames up by their stars")
        self.stack_align.setChecked(st.get("stack_align", True))
        s.row(self.stack_align)
        self.cal = {"darks": [f for f in st.get("stack_darks", []) if f], "flats": [f for f in st.get("stack_flats", []) if f]}
        self.cal_lbl = hint("")
        s.row(button("Dark frames...", lambda: self._cal_pick("darks"),
                     "Optional: shots with the lens cap on at the same exposure, ISO and temperature - remove warm "
                     "pixels and amp glow"),
              button("Flat frames...", lambda: self._cal_pick("flats"),
                     "Optional: shots of an evenly lit white surface (or the dusk sky through a white T-shirt) "
                     "with the same lens, focus and aperture - remove vignetting and dust shadows"),
              button("No calibration", self._cal_clear), None)
        s.row(self.cal_lbl)
        self._cal_show()
        self.stack_btn = accent(button("Stack and save...", self.run_stack))
        self.stack_stop = button("Stop", self._stack_cancel)
        self.stack_stop.setEnabled(False)
        s.row(self.stack_btn, self.stack_stop, None)
        self.stack_notes = hint("")
        s.row(self.stack_notes)
        panel.addWidget(s)
        self._stop_stack = False

        # ---- night burst
        s = Section("Night burst (hand-held shots of one scene)", key="combine:burst")
        s.row(hint("Several RAW shots of the same scene taken one after another at the same settings (4-16 is "
                   "best; hand-held is fine - the small shifts between shots are what the larger sizes use). "
                   "They are lined up and averaged: noise drops about as the square root of the number of "
                   "shots, without the smoothing of noise reduction. Moving people, cars and leaves are kept "
                   "from the sharpest shot instead of ghosting. The larger sizes place every photosite of "
                   "every shot on a finer grid (drizzle) - real detail, nothing invented."))
        self.burst_list = QtWidgets.QListWidget()
        self.burst_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.burst_list.setMinimumHeight(110)
        for f in st.get("burst", []):
            self.burst_list.addItem(f)
        s.row(self.burst_list)
        s.row(button("Add photos...", self._burst_add), button("Remove", self._burst_remove),
              button("Clear", self._burst_clear), None)
        self.burst_size = QtWidgets.QComboBox()
        self.burst_size.addItems(list(BURST_SIZES))
        self.burst_size.setCurrentText(st.get("burst_size", next(iter(BURST_SIZES))))
        s.row(QtWidgets.QLabel("Size"), self.burst_size)
        self.burst_noise = QtWidgets.QComboBox()
        self.burst_noise.addItems(list(BURST_NOISE))
        self.burst_noise.setCurrentText(st.get("burst_noise", "Light"))
        s.row(QtWidgets.QLabel("Noise reduction after"), self.burst_noise)
        self.burst_motion = QtWidgets.QCheckBox("Keep moving things from the sharpest shot (no ghosts)")
        self.burst_motion.setChecked(st.get("burst_motion", True))
        s.row(self.burst_motion)
        self.burst_sharpen = QtWidgets.QCheckBox("Sharpen the larger sizes a little")
        self.burst_sharpen.setChecked(st.get("burst_sharpen", True))
        s.row(self.burst_sharpen)
        self.burst_btn = accent(button("Merge and save...", self.run_burst))
        self.burst_stop = button("Stop", self._burst_cancel)
        self.burst_stop.setEnabled(False)
        s.row(self.burst_btn, self.burst_stop, None)
        self.burst_notes = hint("")
        s.row(self.burst_notes)
        panel.addWidget(s)
        self._stop_burst = False

        # ---- HDR and panorama
        self.multi = {}
        self._multi_section(panel, st, "hdr", "HDR merge (bracketed exposures)",
                            "Two or more shots of one scene at different exposures (e.g. -2, 0, +2 EV): "
                            "detail in both the shadows and the bright sky, no tone-mapping look. Lined up "
                            "automatically (hand-held is fine for small moves; moving people may ghost).",
                            None, "Merge and save...")
        self._multi_section(panel, st, "pano", "Panorama",
                            "Overlapping photos (about a third in common), left to right or any order: "
                            "stitched into one wide photo, empty corners cropped away.",
                            list(CB.PANO_MODES), "Stitch and save...")

        panel.addWidget(hint("Shoot the frames on a tripod without moving the camera; refocus for each band "
                             "if needed (UV and IR focus differently) - small shifts and turns are lined up "
                             "automatically. RAW files are cleaned of hot pixels first. Open the result in "
                             "Develop to colour it further."))
        panel.addStretch(1)
        self._mode_changed(self.mode_box.currentText())

    def busy_tasks(self):
        return [("Combining frames (Combine tab)", True)] if self.busy else []

    # ---- HDR / panorama (a list of photos -> one photo)
    def _multi_section(self, panel, st, key, title, about, modes, run_text):
        s = Section(title, key=f"combine:{key}", open_=False)
        s.row(hint(about))
        lst = QtWidgets.QListWidget()
        lst.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        lst.setMinimumHeight(90)
        for f in st.get(f"{key}_files", []):
            lst.addItem(f)
        s.row(lst)
        box = None
        if modes:
            box = QtWidgets.QComboBox()
            box.addItems(modes)
            box.setCurrentText(st.get(f"{key}_mode", modes[0]))
            s.row(QtWidgets.QLabel("Kind"), box)
        chk = QtWidgets.QCheckBox("Line the photos up automatically" if key == "hdr" else "Crop away empty corners")
        chk.setChecked(st.get(f"{key}_opt", True))
        s.row(chk)
        btn = accent(button(run_text, lambda: self.run_multi(key)))
        s.row(button("Add photos...", lambda: self._multi_add(key)), button("Remove", lambda: self._multi_remove(key)),
              button("Clear", lambda: self._multi_clear(key)), None)
        s.row(btn, None)
        notes = hint("")
        s.row(notes)
        panel.addWidget(s)
        self.multi[key] = {"list": lst, "mode": box, "opt": chk, "btn": btn, "notes": notes, "title": title}

    def _multi_files(self, key):
        lst = self.multi[key]["list"]
        return [lst.item(i).text() for i in range(lst.count())]

    def _multi_add(self, key):
        files = self._multi_files(key)
        start = files[-1] if files else (core.load_settings().get("output") or "")
        exts = " ".join(f"*{e}" for e in sorted(core.PHOTO_EXTS))
        got, _ = QtWidgets.QFileDialog.getOpenFileNames(self, self.multi[key]["title"], start, f"Photos ({exts})")
        for f in got:
            if f not in files:
                self.multi[key]["list"].addItem(f)
        self._remember()

    def _multi_remove(self, key):
        lst = self.multi[key]["list"]
        for it in lst.selectedItems():
            lst.takeItem(lst.row(it))
        self._remember()

    def _multi_clear(self, key):
        self.multi[key]["list"].clear()
        self._remember()

    def run_multi(self, key):
        if self.busy:
            return
        m = self.multi[key]
        files = [f for f in self._multi_files(key) if Path(f).is_file()]
        if len(files) < 2:
            QtWidgets.QMessageBox.information(self, m["title"], "Add at least two photos.")
            return
        first = Path(files[0])
        o = core.load_settings().get("output")
        d = Path(o) / "Combine" if o else first.parent
        out, _ = QtWidgets.QFileDialog.getSaveFileName(self, f"Save the {'HDR' if key == 'hdr' else 'panorama'}",
                                                       str(d / f"{first.stem}_{key}{len(files)}.tif"),
                                                       "TIFF (16-bit) (*.tif);;PNG (16-bit) (*.png);;JPEG (*.jpg)")
        if not out:
            return
        if any(Path(out).resolve() == Path(p).resolve() for p in files):
            QtWidgets.QMessageBox.critical(self, m["title"], "Choose a new name - originals are never overwritten.")
            return
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        self._remember()
        self.busy = True
        m["btn"].setEnabled(False)
        mp = core.load_settings().get("map")
        mp = mp if mp and Path(mp).is_file() else None
        opt = m["opt"].isChecked()
        mode = CB.PANO_MODES.get(m["mode"].currentText(), "pano") if m["mode"] is not None else None
        self.status.emit(("Merging" if key == "hdr" else "Stitching") + f" {len(files)} photos...")

        def work():
            t0 = time.time()
            try:
                if key == "hdr":
                    img, notes = CB.hdr_run(files, mp, opt)
                else:
                    img, notes = CB.pano_run(files, mp, mode, opt)
                C.save_result(out, img, files[0])
                self.bridge.message.emit("multi_done", (key, img, notes, out, time.time() - t0))
            except Exception as e:
                core.alog(f"Combine {key} failed: {e}", "error", exc=True)
                self.bridge.message.emit("multi_error", (key, e))
        threading.Thread(target=work, daemon=True).start()

    # ---- stacking
    def _stack_files(self):
        return [self.stack_list.item(i).text() for i in range(self.stack_list.count())]

    def _stack_add(self):
        files = self._stack_files()
        start = files[-1] if files else (core.load_settings().get("output") or "")
        exts = " ".join(f"*{e}" for e in sorted(core.PHOTO_EXTS))
        got, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Night-sky frames to stack", start, f"Photos ({exts})")
        for f in got:
            if f not in files:
                self.stack_list.addItem(f)
        self._remember()

    def _stack_remove(self):
        for it in self.stack_list.selectedItems():
            self.stack_list.takeItem(self.stack_list.row(it))
        self._remember()

    def _stack_clear(self):
        self.stack_list.clear()
        self._remember()

    def _cal_pick(self, kind):
        start = (self.cal[kind] or self._stack_files() or [core.load_settings().get("output") or ""])[0]
        exts = " ".join(f"*{e}" for e in sorted(core.PHOTO_EXTS))
        got, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Dark frames" if kind == "darks" else "Flat frames",
                                                        start, f"Photos ({exts})")
        if got:
            self.cal[kind] = list(got)
            self._cal_show()
            self._remember()

    def _cal_clear(self):
        self.cal = {"darks": [], "flats": []}
        self._cal_show()
        self._remember()

    def _cal_show(self):
        d, f = len(self.cal["darks"]), len(self.cal["flats"])
        self.cal_lbl.setText(("Calibration: " + ", ".join(x for x in (f"{d} dark frame{'s' if d != 1 else ''}" if d else "",
                                                                       f"{f} flat{'s' if f != 1 else ''}" if f else "") if x))
                             if d or f else "No calibration frames (optional).")

    def _stack_cancel(self):
        self._stop_stack = True
        self.status.emit("Stopping the stack...")

    def run_stack(self):
        if self.busy:
            return
        files = [f for f in self._stack_files() if Path(f).is_file()]
        if len(files) < 2:
            QtWidgets.QMessageBox.information(self, "Stack", "Add at least two photos of the same patch of sky.")
            return
        first = Path(files[0])
        o = core.load_settings().get("output")
        d = Path(o) / "Combine" if o else first.parent
        out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the stacked photo",
                                                       str(d / f"{first.stem}_stack{len(files)}.tif"),
                                                       "TIFF (16-bit) (*.tif);;PNG (16-bit) (*.png)")
        if not out:
            return
        if any(Path(out).resolve() == Path(p).resolve() for p in files):
            QtWidgets.QMessageBox.critical(self, "Stack", "Choose a new name - originals are never overwritten.")
            return
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        self._remember()
        self.busy, self._stop_stack = True, False
        self.stack_btn.setEnabled(False)
        self.stack_stop.setEnabled(True)
        mp = core.load_settings().get("map")
        mp = mp if mp and Path(mp).is_file() else None
        method = METHODS.get(self.stack_method.currentText(), "sigma")
        align = self.stack_align.isChecked()
        darks = [f for f in self.cal["darks"] if Path(f).is_file()]
        flats = [f for f in self.cal["flats"] if Path(f).is_file()]
        self.status.emit(f"Stacking {len(files)} frames...")

        def prog(f):
            self.bridge.message.emit("stack_progress", f)

        def work():
            t0 = time.time()
            try:
                img, notes = CB.stack_run(files, mp, method, align, progress=prog, stop=lambda: self._stop_stack,
                                          darks=darks, flats=flats)
                C.save_result(out, img, files[0])
                self.bridge.message.emit("stacked", (img, notes, out, time.time() - t0))
            except Exception as e:
                if str(e) != "stopped":
                    core.alog(f"Stack failed: {e}", "error", exc=True)
                self.bridge.message.emit("stack_error", e)
        threading.Thread(target=work, daemon=True).start()

    # ---- night burst
    def _burst_files(self):
        return [self.burst_list.item(i).text() for i in range(self.burst_list.count())]

    def _burst_add(self):
        files = self._burst_files()
        start = files[-1] if files else (core.load_settings().get("input") or "")
        exts = " ".join(f"*{e}" for e in sorted(core.RAW_EXTS)) if hasattr(core, "RAW_EXTS") else \
            "*.nef *.NEF *.dng *.DNG *.cr2 *.CR2 *.cr3 *.CR3 *.arw *.ARW *.orf *.ORF *.rw2 *.RW2 *.raf *.RAF"
        got, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Night burst: RAW shots of one scene", start,
                                                        f"RAW photos ({exts})")
        for f in got:
            if f not in files:
                self.burst_list.addItem(f)
        self._remember()

    def _burst_remove(self):
        for it in self.burst_list.selectedItems():
            self.burst_list.takeItem(self.burst_list.row(it))
        self._remember()

    def _burst_clear(self):
        self.burst_list.clear()
        self._remember()

    def _burst_cancel(self):
        self._stop_burst = True
        self.status.emit("Stopping the burst merge...")

    def run_burst(self):
        if self.busy:
            return
        files = [f for f in self._burst_files() if Path(f).is_file()]
        if len(files) < 2:
            QtWidgets.QMessageBox.information(self, "Night burst", "Add at least two RAW shots of the same scene.")
            return
        import ir_hotpixel_fix as H
        if not all(H.is_raw(Path(f)) for f in files):
            QtWidgets.QMessageBox.information(self, "Night burst", "Night burst needs the RAW files (NEF, DNG...) - "
                                              "the merge works on the sensor's own photosites.")
            return
        size = BURST_SIZES.get(self.burst_size.currentText(), 1.0)
        first = Path(files[0])
        o = core.load_settings().get("output")
        d = Path(o) / "Combine" if o else first.parent
        tag = f"_burst{len(files)}" + (f"_x{size:g}" if size > 1 else "")
        out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the merged photo", str(d / f"{first.stem}{tag}.tif"),
                                                       "TIFF (16-bit) (*.tif);;PNG (16-bit) (*.png);;JPEG (*.jpg)")
        if not out:
            return
        if any(Path(out).resolve() == Path(p).resolve() for p in files):
            QtWidgets.QMessageBox.critical(self, "Night burst", "Choose a new name - originals are never overwritten.")
            return
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        self._remember()
        self.busy, self._stop_burst = True, False
        self.burst_btn.setEnabled(False)
        self.burst_stop.setEnabled(True)
        mp = core.load_settings().get("map")
        mp = mp if mp and Path(mp).is_file() else None
        raw_wb = core.load_settings().get("raw_wb", "as-shot")
        try:
            raw_wb = core.L.RAW_WB_CHOICES.get(raw_wb, "as-shot")
        except Exception:
            raw_wb = "as-shot"
        noise = self.burst_noise.currentText()
        motion, sharpen = self.burst_motion.isChecked(), self.burst_sharpen.isChecked()
        self.status.emit(f"Merging {len(files)} shots...")

        def prog(f):
            self.bridge.message.emit("burst_progress", f)

        def work():
            t0 = time.time()
            try:
                img, notes = CB.burst_run(files, mp, size, noise, raw_wb, sharpen, motion, progress=prog,
                                          stop=lambda: self._stop_burst)
                C.save_result(out, img, files[0])
                self.bridge.message.emit("burst_done", (img, notes, out, time.time() - t0))
            except Exception as e:
                if str(e) != "stopped":
                    core.alog(f"Night burst failed: {e}", "error", exc=True)
                self.bridge.message.emit("burst_error", e)
        threading.Thread(target=work, daemon=True).start()

    def _browse(self, role):
        start = self.edits[role].text() or core.load_settings().get("output") or ""
        exts = " ".join(f"*{e}" for e in sorted(core.PHOTO_EXTS))
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, CB.ROLE_NAMES[role], start, f"Photos ({exts})")
        if f:
            self.edits[role].setText(f)
            self._remember()

    def _remember(self):
        st = dict({r: e.text() for r, e in self.edits.items()}, mode=self.mode_box.currentText(),
                  align=self.align_chk.isChecked(), balance=self.bal_chk.isChecked())
        if hasattr(self, "stack_list"):
            st.update(stack=self._stack_files(), stack_method=self.stack_method.currentText(),
                      stack_align=self.stack_align.isChecked(), stack_darks=self.cal["darks"],
                      stack_flats=self.cal["flats"])
        if hasattr(self, "burst_list"):
            st.update(burst=self._burst_files(), burst_size=self.burst_size.currentText(),
                      burst_noise=self.burst_noise.currentText(), burst_motion=self.burst_motion.isChecked(),
                      burst_sharpen=self.burst_sharpen.isChecked())
        for key, m in getattr(self, "multi", {}).items():
            st[f"{key}_files"] = self._multi_files(key)
            st[f"{key}_opt"] = m["opt"].isChecked()
            if m["mode"] is not None:
                st[f"{key}_mode"] = m["mode"].currentText()
        core.save_state({"combine": st})

    def _mode_changed(self, mode):
        need = CB.MODES[mode]
        self.about.setText(ABOUT[mode] + "  Uses: " + ", ".join(CB.ROLE_NAMES[r].split(" (")[0] for r in need) + ".")
        for r, e in self.edits.items():
            e.setEnabled(r in need)

    def run(self, preview=True):
        if self.busy:
            return
        mode = self.mode_box.currentText()
        paths = {r: e.text().strip() for r, e in self.edits.items() if e.text().strip()}
        for r in CB.MODES[mode]:
            if not paths.get(r) or not Path(paths[r]).is_file():
                QtWidgets.QMessageBox.information(self, "Combine", f"Choose the {CB.ROLE_NAMES[r]} frame.")
                return
        out = None
        if not preview:
            first = Path(paths[CB.MODES[mode][0]])
            o = core.load_settings().get("output")
            d = Path(o) / "Combine" if o else first.parent
            name = "".join(ch if ch.isalnum() else "_" for ch in mode.split(" (")[0]).strip("_")
            out, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save combined photo",
                                                           str(d / f"{first.stem}_{name}.tif"),
                                                           "TIFF (16-bit) (*.tif);;PNG (16-bit) (*.png);;JPEG (*.jpg)")
            if not out:
                return
            if any(Path(out).resolve() == Path(p).resolve() for p in paths.values()):
                QtWidgets.QMessageBox.critical(self, "Combine", "Choose a new name - originals are never overwritten.")
                return
            Path(out).parent.mkdir(parents=True, exist_ok=True)
        self._remember()
        self.busy = True
        for b in (self.prev_btn, self.save_btn):
            b.setEnabled(False)
        self.status.emit("Combining..." if preview else "Combining at full size...")
        mp = core.load_settings().get("map")
        mp = mp if mp and Path(mp).is_file() else None
        align, bal = self.align_chk.isChecked(), self.bal_chk.isChecked()

        def work():
            t0 = time.time()
            try:
                img, notes = CB.run(mode, paths, mp, align, bal, preview=1600 if preview else 0)
                if out:
                    C.save_result(out, img, paths[CB.MODES[mode][0]])
                self.bridge.message.emit("done", (img, notes, out, time.time() - t0))
            except Exception as e:
                core.alog(f"Combine failed: {e}", "error", exc=True)
                self.bridge.message.emit("error", e)
        threading.Thread(target=work, daemon=True).start()

    def _on_message(self, kind, payload):
        if kind in ("multi_done", "multi_error"):
            self.busy = False
            key = payload[0]
            m = self.multi[key]
            m["btn"].setEnabled(True)
            if kind == "multi_error":
                m["notes"].setText(str(payload[1]))
                self.status.emit(f"{m['title']}: {payload[1]}")
                return
            _, img, notes, out, secs = payload
            self._show(img)
            m["notes"].setText("<br>".join(notes))
            core.alog(f"Combine {key}: saved {out} ({secs:.1f}s): " + "; ".join(notes))
            self.status.emit(f"Saved {Path(out).name} ({secs:.0f} s).")
            return
        if kind == "burst_progress":
            self.status.emit(f"Merging the burst... {payload * 100:.0f}%")
            return
        if kind in ("burst_done", "burst_error"):
            self.busy = False
            self.burst_btn.setEnabled(True)
            self.burst_stop.setEnabled(False)
            if kind == "burst_error":
                msg = "Burst merge stopped." if str(payload) == "stopped" else f"Night burst: {payload}"
                self.status.emit(msg)
                self.burst_notes.setText(msg)
                return
            img, notes, out, secs = payload
            self._show(img)
            self.burst_notes.setText("<br>".join(notes[:14]) + ("<br>..." if len(notes) > 14 else ""))
            core.alog(f"Night burst: saved {out} ({secs:.1f}s): " + "; ".join(notes))
            self.status.emit(f"Merged and saved {Path(out).name} ({secs:.0f} s). Open it in Develop to colour it.")
            return
        if kind == "stack_progress":
            self.status.emit(f"Stacking... {payload * 100:.0f}%")
            return
        if kind in ("stacked", "stack_error"):
            self.busy = False
            self.stack_btn.setEnabled(True)
            self.stack_stop.setEnabled(False)
            if kind == "stack_error":
                msg = "Stack stopped." if str(payload) == "stopped" else f"Stack: {payload}"
                self.status.emit(msg)
                self.stack_notes.setText(msg)
                return
            img, notes, out, secs = payload
            self._show(img)
            self.stack_notes.setText("<br>".join(notes[:12]) + ("<br>..." if len(notes) > 12 else ""))
            core.alog(f"Stack: saved {out} ({secs:.1f}s): " + "; ".join(notes))
            self.status.emit(f"Stacked and saved {Path(out).name} ({secs:.0f} s). Open it in Develop for a "
                             "Night sky or Nebula look.")
            return
        self.busy = False
        for b in (self.prev_btn, self.save_btn):
            b.setEnabled(True)
        if kind == "error":
            self.status.emit(f"Combine: {payload}")
            self.notes.setText(str(payload))
            return
        img, notes, out, secs = payload
        self._show(img)
        self.notes.setText("<br>".join(notes) or "Frames used as they are.")
        if out:
            core.alog(f"Combine: saved {out} ({secs:.1f}s)")
            self.status.emit(f"Saved {Path(out).name} in {Path(out).parent} ({secs:.1f} s).")
        else:
            self.status.emit(f"Preview ready ({secs:.1f} s).")

    def _show(self, img):
        import cv2
        import numpy as np
        if max(img.shape[:2]) > 3000:                  # big results: shown from a smaller copy
            sc = 3000 / max(img.shape[:2])
            img = cv2.resize(img, (int(img.shape[1] * sc), int(img.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / 65535.0
        rgb = (img.clip(0, 1) * 255 + 0.5).astype("uint8")
        self.canvas.size_img = None
        qi = np_to_qimage(rgb)
        w, h = self.canvas.width(), self.canvas.height()
        sc = qi.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.canvas.size_img = (sc.width(), sc.height())
        self.canvas.zoom, self.canvas.ox, self.canvas.oy = 1.0, 0.0, 0.0
        self.canvas.show_frame(sc, (w - sc.width()) // 2, (h - sc.height()) // 2)
