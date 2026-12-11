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
        self.stack_btn = accent(button("Stack and save...", self.run_stack))
        self.stack_stop = button("Stop", self._stack_cancel)
        self.stack_stop.setEnabled(False)
        s.row(self.stack_btn, self.stack_stop, None)
        self.stack_notes = hint("")
        s.row(self.stack_notes)
        panel.addWidget(s)
        self._stop_stack = False

        panel.addWidget(hint("Shoot the frames on a tripod without moving the camera; refocus for each band "
                             "if needed (UV and IR focus differently) - small shifts and turns are lined up "
                             "automatically. RAW files are cleaned of hot pixels first. Open the result in "
                             "Develop to colour it further."))
        panel.addStretch(1)
        self._mode_changed(self.mode_box.currentText())

    def busy_tasks(self):
        return [("Combining frames (Combine tab)", True)] if self.busy else []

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
        self.status.emit(f"Stacking {len(files)} frames...")

        def prog(f):
            self.bridge.message.emit("stack_progress", f)

        def work():
            t0 = time.time()
            try:
                img, notes = CB.stack_run(files, mp, method, align, progress=prog, stop=lambda: self._stop_stack)
                C.save_result(out, img, files[0])
                self.bridge.message.emit("stacked", (img, notes, out, time.time() - t0))
            except Exception as e:
                if str(e) != "stopped":
                    core.alog(f"Stack failed: {e}", "error", exc=True)
                self.bridge.message.emit("stack_error", e)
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
                      stack_align=self.stack_align.isChecked())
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
        rgb = (img.clip(0, 1) * 255 + 0.5).astype("uint8")
        self.canvas.size_img = None
        qi = np_to_qimage(rgb)
        w, h = self.canvas.width(), self.canvas.height()
        sc = qi.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.canvas.size_img = (sc.width(), sc.height())
        self.canvas.zoom, self.canvas.ox, self.canvas.oy = 1.0, 0.0, 0.0
        self.canvas.show_frame(sc, (w - sc.width()) // 2, (h - sc.height()) // 2)
