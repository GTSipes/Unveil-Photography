"""Combine tab: merge UV, visible and infrared frames of one scene (aligned
automatically) into a UV colour blend, bee view, tricolour or IR colour blend."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from . import combine as CB
from . import core
from .core import C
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
        panel.addWidget(hint("Shoot the frames on a tripod without moving the camera; refocus for each band "
                             "if needed (UV and IR focus differently) - small shifts and turns are lined up "
                             "automatically. RAW files are cleaned of hot pixels first. Open the result in "
                             "Develop to colour it further."))
        panel.addStretch(1)
        self._mode_changed(self.mode_box.currentText())

    def busy_tasks(self):
        return [("Combining frames (Combine tab)", True)] if self.busy else []

    def _browse(self, role):
        start = self.edits[role].text() or core.load_settings().get("output") or ""
        exts = " ".join(f"*{e}" for e in sorted(core.PHOTO_EXTS))
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, CB.ROLE_NAMES[role], start, f"Photos ({exts})")
        if f:
            self.edits[role].setText(f)
            self._remember()

    def _remember(self):
        core.save_state({"combine": dict({r: e.text() for r, e in self.edits.items()},
                                         mode=self.mode_box.currentText(), align=self.align_chk.isChecked(),
                                         balance=self.bal_chk.isChecked())})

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
        self.busy = False
        for b in (self.prev_btn, self.save_btn):
            b.setEnabled(True)
        if kind == "error":
            self.status.emit(f"Combine: {payload}")
            self.notes.setText(str(payload))
            return
        img, notes, out, secs = payload
        rgb = (img.clip(0, 1) * 255 + 0.5).astype("uint8")
        self.canvas.size_img = None
        qi = np_to_qimage(rgb)
        w, h = self.canvas.width(), self.canvas.height()
        sc = qi.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.canvas.size_img = (sc.width(), sc.height())
        self.canvas.zoom, self.canvas.ox, self.canvas.oy = 1.0, 0.0, 0.0
        self.canvas.show_frame(sc, (w - sc.width()) // 2, (h - sc.height()) // 2)
        self.notes.setText("<br>".join(notes) or "Frames used as they are.")
        if out:
            core.alog(f"Combine: saved {out} ({secs:.1f}s)")
            self.status.emit(f"Saved {Path(out).name} in {Path(out).parent} ({secs:.1f} s).")
        else:
            self.status.emit(f"Preview ready ({secs:.1f} s).")
