"""Settings > Hot-pixel map training: learn from your own RAW photos, check, update the map."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtWidgets

from . import core
from .widgets import Bridge, Section, button, hint

Qt = QtCore.Qt


def store_dir():
    return core.data_dir() / "maplearn"


def map_path():
    try:
        p = core.load_settings().get("map") or ""
    except Exception:
        p = ""
    return Path(p) if p else core.HERE / "hotpixels_D90.npz"


class MapLearnSection(Section):
    status = QtCore.Signal(str)
    notice = QtCore.Signal(str, str, float, bool)   # long work finished: title, text, seconds, warning

    def __init__(self, parent=None):
        super().__init__("Hot-pixel map training", key="settings:maplearn", open_=True, parent=parent)
        self.bridge = Bridge()
        self.bridge.message.connect(self._msg)
        self.stop = threading.Event()
        self.running = None                    # "scan" / "check" while working
        self.proposal = None

        self.info = hint("")
        self.row(self.info, label="Learned")
        self.map_lbl = hint("")
        self.row(self.map_lbl, label="Map")

        self.folders = QtWidgets.QListWidget()
        self.folders.setMaximumHeight(70)
        st = core.load_state()
        for f in st.get("maplearn_folders") or [st.get("library_root") or str(core.HERE.parent.parent)]:
            self.folders.addItem(f)
        side = QtWidgets.QVBoxLayout()
        side.addWidget(button("Add folder...", self._add_folder))
        side.addWidget(button("Remove", self._remove_folder))
        side.addStretch(1)
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(self.folders, 1)
        h.addLayout(side)
        self.row(w, label="Photos in")

        self.scan_btn = button("Learn from new photos", self.start_scan,
                               "Read the RAW photos in these folders (and their sub-folders) that haven't been "
                               "read before, note their hot photosites, then check the map. Photos are only "
                               "read, never changed.")
        self.stop_btn = button("Stop", lambda: self.stop.set())
        self.stop_btn.setEnabled(False)
        self.check_btn = button("Check map again", self.start_check,
                                "Work out the suggested changes again from what has been learned "
                                "(after an Undo, for example).")
        self.bar = QtWidgets.QProgressBar()
        self.bar.setTextVisible(True)
        self.bar.setFormat("%v / %m")
        self.bar.hide()
        bw = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(bw)
        bl.setContentsMargins(0, 0, 0, 0)
        for b in (self.scan_btn, self.stop_btn, self.check_btn):
            bl.addWidget(b)
        bl.addWidget(self.bar, 1)
        self.row(bw)

        self.report = QtWidgets.QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(120)
        self.report.setMaximumHeight(220)
        self.report.setPlaceholderText("Results show here.")
        self.row(self.report)

        self.apply_btn = button("Update the map", self.apply,
                                "Add the suggested photosites to the map. The current map is kept as a backup.")
        self.apply_btn.setEnabled(False)
        self.undo_btn = button("Undo last update", self.undo, "Put back the map as it was before the last update.")
        self.forget_btn = button("Forget learned photos...", self.forget,
                                 "Clear what has been learned (the map itself isn't changed).")
        aw = QtWidgets.QWidget()
        al = QtWidgets.QHBoxLayout(aw)
        al.setContentsMargins(0, 0, 0, 0)
        for b in (self.apply_btn, self.undo_btn, self.forget_btn):
            al.addWidget(b)
        al.addStretch(1)
        self.row(aw)
        self.row(hint(
            "Each photo is read once, so later runs only look at new photos. A spot is only suggested if it "
            "keeps coming back across several shooting sessions, and the suggestion is first checked on photos "
            "it didn't learn from. Updates only add to the map. Best extra material: 5-10 lens-cap shots at "
            "ISO 1600-6400 (1/60 s and 2 s) with the camera warm. Photos already cleaned keep their result "
            "until cleaned again."))
        self._refresh_info()

    # ------------------------------------------------------------ helpers
    def _store(self):
        import ir_maplearn as ML
        return ML.Store(store_dir())

    def _refresh_info(self):
        import ir_maplearn as ML
        try:
            self.info.setText(self._store().summary())
        except Exception as e:
            self.info.setText(f"Couldn't read what was learned: {e}")
        mp = map_path()
        try:
            import ir_hotpixel_fix as H
            maps, _ = H.load_map(mp)
            parts = [f"{k}: {int(v.sum())}" for k, v in maps.items() if k.startswith("raw_")]
            nb = len(ML.backups(store_dir() / "backups", mp.stem))
            self.map_lbl.setText(f"{mp}  ({'; '.join(parts) or 'no RAW lists'})" +
                                 (f"  -  {nb} backup{'s' if nb != 1 else ''}" if nb else ""))
            self.undo_btn.setEnabled(nb > 0 and not self.running)
        except Exception as e:
            self.map_lbl.setText(f"{mp} (couldn't read: {e})")
            self.undo_btn.setEnabled(False)

    def _folders(self):
        return [self.folders.item(i).text() for i in range(self.folders.count())]

    def _save_folders(self):
        core.save_state({"maplearn_folders": self._folders()})

    def _add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder with RAW photos",
                                                       self._folders()[0] if self._folders() else "")
        if d and d not in self._folders():
            self.folders.addItem(d)
            self._save_folders()

    def _remove_folder(self):
        for it in self.folders.selectedItems():
            self.folders.takeItem(self.folders.row(it))
        self._save_folders()

    def _busy(self, what):
        self.running = what
        on = what is not None
        for b in (self.scan_btn, self.check_btn, self.forget_btn):
            b.setEnabled(not on)
        self.stop_btn.setEnabled(what == "scan")
        if on:
            self.apply_btn.setEnabled(False)
            self.undo_btn.setEnabled(False)
        self.bar.setVisible(what == "scan")

    def busy_tasks(self):
        return [("Learning hot pixels from photos", False)] if self.running == "scan" else []

    # ------------------------------------------------------------ work
    def start_scan(self, *_):
        folders = [f for f in self._folders() if Path(f).is_dir()]
        if not folders:
            QtWidgets.QMessageBox.information(self, "Hot-pixel map", "Add a folder with RAW photos first.")
            return
        self.stop.clear()
        self.proposal = None
        self._scan_t0 = time.time()
        self._busy("scan")
        self.report.setPlainText("Looking for new photos...")
        core.alog(f"Map training: scanning {folders}")

        def work():
            import ir_maplearn as ML
            try:
                st = ML.Store(store_dir())
                new, failed = ML.scan(st, folders, stop=self.stop,
                                      progress=lambda d, n, name: self.bridge.message.emit("progress", (d, n, name)))
                self.bridge.message.emit("scanned", (new, failed, self.stop.is_set()))
                self._check(st)
            except Exception as e:
                core.alog(f"Map training failed: {e}", "error", exc=True)
                self.bridge.message.emit("failed", str(e))
        threading.Thread(target=work, daemon=True).start()

    def start_check(self, *_):
        self._busy("check")
        self.report.setPlainText("Checking...")

        def work():
            try:
                self._check(self._store())
            except Exception as e:
                core.alog(f"Map check failed: {e}", "error", exc=True)
                self.bridge.message.emit("failed", str(e))
        threading.Thread(target=work, daemon=True).start()

    def _check(self, store):
        import ir_hotpixel_fix as H
        import ir_maplearn as ML
        mp = map_path()
        maps, _ = H.load_map(mp)
        self.bridge.message.emit("checking", None)
        self.bridge.message.emit("proposal", ML.propose(store, maps))

    def _msg(self, kind, v):
        if kind == "progress":
            d, n, name = v
            self.bar.setMaximum(max(n, 1))
            self.bar.setValue(d)
            self.report.setPlainText(f"Reading photos: {d} of {n} new" + (f" ({name})" if name else "") + "...")
        elif kind == "scanned":
            new, failed, stopped = v
            self._scan_note = (f"Read {new} new photo{'s' if new != 1 else ''}" +
                               (f", {failed} couldn't be read" if failed else "") +
                               (" (stopped - the rest next time)" if stopped else "") + ".\n\n")
            self._last_read = self._scan_note.strip()
            self.bar.hide()
        elif kind == "checking":
            self.report.setPlainText(getattr(self, "_scan_note", "") + "Checking the map...")
        elif kind == "proposal":
            self.proposal = v
            self.report.setPlainText(getattr(self, "_scan_note", "") + v["text"])
            self._scan_note = ""
            self._busy(None)
            self.apply_btn.setEnabled(bool(v.get("ok")))
            self._refresh_info()
            core.alog("Map training: " + v["text"].replace("\n", " | ")[:1500])
            self.status.emit("Hot-pixel map checked" + (" - an update is ready" if v.get("ok") else "."))
            t0, self._scan_t0 = getattr(self, "_scan_t0", None), None
            if t0 is not None:                              # after reading photos (not a quick re-check)
                if v.get("ok"):
                    a = sum(x for x, _ in v["added"].values())
                    b = sum(y for _, y in v["added"].values())
                    text = (f"An update is ready: +{b} sometimes-hot" + (f", +{a} always-hot" if a else "") +
                            " photosites. Open Settings > Hot-pixel map training to apply it.")
                else:
                    text = "No changes needed: the map already covers what the photos show."
                self.notice.emit("Hot-pixel map training finished",
                                 (getattr(self, "_last_read", "") + "\n" + text).strip(), time.time() - t0, False)
        elif kind == "failed":
            t0, self._scan_t0 = getattr(self, "_scan_t0", None), None
            if t0 is not None:
                self.notice.emit("Hot-pixel map training stopped", f"Stopped by a problem: {v}", time.time() - t0, True)
            self._busy(None)
            self.report.appendPlainText(f"\nStopped by a problem: {v}")
            self._refresh_info()

    def apply(self, *_):
        import ir_maplearn as ML
        if not self.proposal or not self.proposal.get("ok"):
            return
        mp = map_path()
        try:
            bak = ML.apply(self.proposal, mp, store_dir() / "backups")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Hot-pixel map", f"Couldn't update the map: {e}")
            return
        added = self.proposal["added"]
        msg = (f"Map updated: +{sum(a for a, _ in added.values())} always-hot, "
               f"+{sum(b for _, b in added.values())} sometimes-hot photosites. Backup: {bak.name}")
        core.alog(f"Map training: {msg} ({mp})")
        self.proposal = None
        self.apply_btn.setEnabled(False)
        self.report.appendPlainText("\n" + msg + "\nPhotos cleaned from now on use the new map.")
        self._refresh_info()
        self.status.emit(msg)

    def undo(self, *_):
        import ir_maplearn as ML
        mp = map_path()
        b = ML.backups(store_dir() / "backups", mp.stem)
        if not b:
            return
        if QtWidgets.QMessageBox.question(self, "Hot-pixel map",
                                          f"Put back the map from before the last update ({b[-1].name})?") \
                != QtWidgets.QMessageBox.Yes:
            return
        got = ML.undo(mp, store_dir() / "backups")
        self.proposal = None
        self.apply_btn.setEnabled(False)
        self.report.appendPlainText(f"\nMap put back from {got.name}." if got else "\nNo backup to put back.")
        core.alog(f"Map training: undo -> {got}")
        self._refresh_info()

    def forget(self, *_):
        if QtWidgets.QMessageBox.question(self, "Hot-pixel map",
                                          "Forget every photo learned so far? The map isn't changed; the next "
                                          "run reads all the photos again.") != QtWidgets.QMessageBox.Yes:
            return
        self._store().clear()
        self.proposal = None
        self.apply_btn.setEnabled(False)
        self.report.setPlainText("Learned photos forgotten.")
        self._refresh_info()
