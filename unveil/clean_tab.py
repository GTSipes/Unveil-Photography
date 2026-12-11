"""Clean tab: remove hot pixels (and noise) from photos and videos, one set at a
time or as a queue of sets, optionally checking the results for blur. The
cleaning itself is the same code as the old program (Runner from
IR_Hotpixel_Cleaner.pyw), so both clean identically and share the queue,
settings and history."""
from __future__ import annotations

import os
import queue
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from . import core
from .core import H, L
from .widgets import Section, accent, button, hbox, hint, scroll_panel

Qt = QtCore.Qt


class FileList(QtWidgets.QListWidget):
    """Picked files; accepts files and folders dropped from the file manager."""
    dropped = QtCore.Signal(list)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.setMinimumHeight(90)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.dropped.emit(paths)
            e.acceptProposedAction()


class CleanTab(QtWidgets.QWidget):
    status = QtCore.Signal(str)
    cleaned = QtCore.Signal(int)          # blur check found this many flagged photos

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.s = core.load_settings()
        self.runner = core.Runner()
        self.runner.jobs = L.load_queue()
        self.files = []
        self.job_state = {}
        self.set_prefix = ""
        self.mode = None
        self._build()
        self._load_into_widgets()
        self.refresh_queue()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(80)

    # ================================================================ layout
    def _build(self):
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        split = QtWidgets.QSplitter(Qt.Horizontal)
        lay.addWidget(split)
        area, col = scroll_panel(420)
        split.addWidget(area)

        # --- what to clean
        s = Section("Photos to clean", key="clean:folders")
        self.input_edit = QtWidgets.QLineEdit()
        self.output_edit = QtWidgets.QLineEdit()
        self.map_edit = QtWidgets.QLineEdit()
        s.row(self.input_edit, button("Browse...", lambda: self._browse_dir(self.input_edit)), label="Input folder")
        self.recursive_chk = QtWidgets.QCheckBox("Include subfolders")
        s.row(self.recursive_chk)
        s.row(self.output_edit, button("Browse...", lambda: self._browse_dir(self.output_edit)), label="Output folder")
        s.row(self.map_edit, button("Browse...", self._browse_map), label="Hot-pixel map")
        s.row(hint("Or pick files instead of a whole folder (drop files or folders on the list):"))
        self.file_list = FileList()
        self.file_list.dropped.connect(self.add_paths)
        s.row(self.file_list)
        s.row(button("Add files...", self._add_files_dialog), button("Remove selected", self._remove_selected),
              button("Clear", self._clear_files), None)
        col.addWidget(s)

        # --- options
        s = Section("Output", key="clean:output")
        self.format_box = QtWidgets.QComboBox()
        self.format_box.addItems(list(core.RAW_FORMATS))
        s.row(self.format_box, label="RAW files to")
        self.rawwb_box = QtWidgets.QComboBox()
        self.rawwb_box.addItems(list(core.RAW_WB_CHOICES))
        s.row(self.rawwb_box, label="RAW white balance")
        self.layout_box = QtWidgets.QComboBox()
        self.layout_box.addItems(list(core.LAYOUT_CHOICES))
        s.row(self.layout_box, label="Arrange as")
        self.bright = QtWidgets.QDoubleSpinBox()
        self.bright.setRange(-3, 3)
        self.bright.setSingleStep(0.5)
        self.bright.setSuffix(" stops")
        self.bright.setMinimumWidth(110)
        s.row(self.bright, None, label="Brightness")
        self.noise_box = QtWidgets.QComboBox()
        self.noise_box.addItems(list(core.NOISE_PRESETS))
        self.noise_box.setMinimumWidth(110)
        s.row(self.noise_box, None, label="Noise reduction")
        col.addWidget(s)

        s = Section("Options", key="clean:options")
        self.skip_chk = QtWidgets.QCheckBox("Skip files that already have a cleaned copy")
        self.blur_chk = QtWidgets.QCheckBox("Check cleaned photos for blur (results in Review)")
        self.detect_chk = QtWidgets.QCheckBox("Also find one-off hot pixels in each photo (slower)")
        self.detect_iso_chk = QtWidgets.QCheckBox("... but at least in high-ISO photos (ISO 1600 and up)")
        self.detect_iso_chk.setToolTip("High ISO adds random hot pixels that change from photo to photo, so the "
                                       "map can't know them. Photos with no ISO recorded (the D90's Hi settings) "
                                       "count as high ISO.")
        self.detect_chk.toggled.connect(lambda on: self.detect_iso_chk.setEnabled(not on))
        self.newonly_chk = QtWidgets.QCheckBox("Watch: only files that arrive after starting")
        self.diag_chk = QtWidgets.QCheckBox("Write a diagnostics log")
        for c in (self.skip_chk, self.blur_chk, self.detect_chk, self.detect_iso_chk, self.newonly_chk,
                  self.diag_chk):
            s.row(c)
        ncpu = os.cpu_count() or 2
        self.cores = QtWidgets.QSpinBox()
        self.cores.setRange(0, ncpu)
        self.cores.setSpecialValueText(f"All but one ({max(1, ncpu - 1)})")
        self.cores.setToolTip(f"How many of this computer's {ncpu} CPU cores (threads) cleaning may use. "
                              "Fewer leaves the computer quicker for other things while a batch runs; "
                              "Unveil shares them between photos cleaned at once and the work inside each "
                              "photo (noise reduction, rendering, saving).")
        self.cores_lbl = QtWidgets.QLabel()
        s.row(self.cores, self.cores_lbl, None, label="CPU cores")
        self.workers = QtWidgets.QSpinBox()
        self.workers.setRange(0, 64)
        self.workers.setSpecialValueText("Auto")
        self.workers.setToolTip("Photos cleaned at the same time. Auto: as many as the cores and free "
                                "memory allow (each RAW needs about 1.4 GB); the rest of the cores speed up "
                                "each photo instead.")
        s.row(self.workers, None, label="Parallel files")
        self.cores.valueChanged.connect(self._show_cores)
        self.workers.valueChanged.connect(self._show_cores)
        col.addWidget(s)
        col.addStretch(1)

        # settings are written 0.4 s after the last change, not on every click
        self.save_timer = QtCore.QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(400)
        self.save_timer.timeout.connect(self._save)
        later = lambda *_: self.save_timer.start()  # noqa: E731
        for w in (self.input_edit, self.output_edit, self.map_edit):
            w.editingFinished.connect(later)
        for w in (self.format_box, self.rawwb_box, self.layout_box, self.noise_box):
            w.currentTextChanged.connect(later)
        for w in (self.recursive_chk, self.skip_chk, self.blur_chk, self.detect_chk, self.detect_iso_chk,
                  self.newonly_chk, self.diag_chk):
            w.toggled.connect(later)
        self.bright.valueChanged.connect(later)
        self.workers.valueChanged.connect(later)
        self.cores.valueChanged.connect(later)

        # --- right: actions, queue, log
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(4, 0, 0, 0)
        self.clean_btn = accent(button("Clean", self.clean_now, "Clean the picked files, or the input folder"))
        self.est_btn = button("Estimate", self.estimate, "How long it will take and how much space it needs")
        self.watch_btn = button("Watch folder", self.watch, "Clean new photos as they arrive in the input folder")
        self.stop_btn = button("Stop", self.stop)
        self.stop_btn.setEnabled(False)
        rl.addWidget(hbox(self.clean_btn, self.est_btn, self.watch_btn, None, self.stop_btn))
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(True)
        rl.addWidget(self.progress)
        self.run_lbl = QtWidgets.QLabel("Ready.")
        self.run_lbl.setWordWrap(True)
        rl.addWidget(self.run_lbl)

        tabs = QtWidgets.QTabWidget()
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(20000)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        tabs.addTab(self.log, "Log")
        q = QtWidgets.QWidget()
        ql = QtWidgets.QVBoxLayout(q)
        self.queue_list = QtWidgets.QTreeWidget()
        self.queue_list.setHeaderLabels(["#", "What", "To", "Options", "State"])
        self.queue_list.setRootIsDecorated(False)
        ql.addWidget(self.queue_list, 1)
        self.add_q_btn = button("Add these settings to the queue", self.add_to_queue)
        self.rm_q_btn = button("Remove last set", self.remove_last)
        self.run_q_btn = accent(button("Run queue", self.run_queue))
        self.est_q_btn = button("Estimate queue", self.estimate_queue)
        ql.addWidget(hbox(self.add_q_btn, self.rm_q_btn, None, self.est_q_btn, self.run_q_btn))
        tabs.addTab(q, "Queue")
        self.tabs = tabs
        rl.addWidget(tabs, 1)
        split.addWidget(right)
        split.setSizes(core.load_state().get("clean_split", [460, 700]))
        split.splitterMoved.connect(lambda *_: core.save_state({"clean_split": split.sizes()}))

    # ================================================================ settings
    def _load_into_widgets(self):
        s = self.s
        self.input_edit.setText(s.get("input", ""))
        self.output_edit.setText(s.get("output", ""))
        self.map_edit.setText(s.get("map", ""))
        self.recursive_chk.setChecked(bool(s.get("recursive")))
        for box, key in ((self.format_box, "raw_format"), (self.rawwb_box, "raw_wb"),
                         (self.layout_box, "layout"), (self.noise_box, "noise")):
            if s.get(key):
                box.setCurrentText(s[key])
        self.bright.setValue(float(s.get("bright_stops") or 0))
        self.skip_chk.setChecked(bool(s.get("skip_existing")))
        self.blur_chk.setChecked(bool(s.get("blur_check")))
        self.detect_chk.setChecked(bool(s.get("detect_each")))
        self.detect_iso_chk.setChecked(bool(s.get("detect_each_iso")))
        self.detect_iso_chk.setEnabled(not self.detect_chk.isChecked())
        self.newonly_chk.setChecked(bool(s.get("new_only")))
        self.diag_chk.setChecked(bool(s.get("diagnostics")))
        self.workers.setValue(int(s.get("workers") or 0))
        self.cores.setValue(int(s.get("cpu_cores") or 0))
        self._show_cores()

    def settings(self):
        s = dict(core.load_settings())        # keep keys this tab doesn't show
        s.update(input=self.input_edit.text().strip(), output=self.output_edit.text().strip(),
                 map=self.map_edit.text().strip(), recursive=self.recursive_chk.isChecked(),
                 raw_format=self.format_box.currentText(), raw_wb=self.rawwb_box.currentText(),
                 layout=self.layout_box.currentText(), bright_stops=float(self.bright.value()),
                 noise=self.noise_box.currentText(), skip_existing=self.skip_chk.isChecked(),
                 blur_check=self.blur_chk.isChecked(), detect_each=self.detect_chk.isChecked(),
                 detect_each_iso=1600 if self.detect_iso_chk.isChecked() else 0,
                 new_only=self.newonly_chk.isChecked(), diagnostics=self.diag_chk.isChecked(),
                 workers=int(self.workers.value()), cpu_cores=int(self.cores.value()))
        return s

    def _show_cores(self, *_):
        """How the chosen cores will be used, for a typical batch of RAWs."""
        n, t = H.plan_cores([Path("x.nef")] * 64, self.workers.value(), self.cores.value())
        self.cores_lbl.setText(f"{n} photo{'s' if n != 1 else ''} at a time, {t} core{'s' if t != 1 else ''} "
                               f"each")

    def _save(self, *_):
        self.save_timer.stop()
        self.s = self.settings()
        core.save_settings(self.s)

    def _browse_dir(self, edit):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose folder", edit.text())
        if d:
            edit.setText(d)
            self._save()

    def _browse_map(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Hot-pixel map", self.map_edit.text(),
                                                     "Hot-pixel map (*.npz);;All files (*)")
        if f:
            self.map_edit.setText(f)
            self._save()

    # ================================================================ files
    def add_paths(self, paths):
        new = L.expand_paths(paths, recursive=True)
        self.files, n = L.merge_selection(self.files, new)
        self._show_files()
        self.status.emit(f"Added {n} file{'s' if n != 1 else ''}." if n else "No new photos or videos there.")

    def _add_files_dialog(self):
        exts = " ".join(f"*{e}" for e in sorted(core.CLEANABLE_EXTS))
        fs, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Photos and videos to clean", self.input_edit.text(),
                                                       f"Photos and videos ({exts});;All files (*)")
        if fs:
            self.add_paths(fs)

    def _remove_selected(self):
        rows = {self.file_list.row(it) for it in self.file_list.selectedItems()}
        self.files = [f for i, f in enumerate(self.files) if i not in rows]
        self._show_files()

    def _clear_files(self):
        self.files = []
        self._show_files()

    def _show_files(self):
        self.file_list.clear()
        for f in self.files:
            it = QtWidgets.QListWidgetItem(Path(f).name)
            it.setToolTip(str(f))
            self.file_list.addItem(it)

    # ================================================================ running
    def _append(self, text):
        self.log.appendPlainText(text)

    def _set_running(self, on, mode=None):
        self.mode = mode if on else None
        for b in (self.clean_btn, self.est_btn, self.watch_btn, self.run_q_btn, self.est_q_btn):
            b.setEnabled(not on)
        self.stop_btn.setEnabled(on)
        self.main.set_busy(on)

    def _check(self, files):
        s = self.settings()
        err = core.check_settings(s, files)
        if err:
            QtWidgets.QMessageBox.information(self, "Clean", err)
            return None
        return s

    def clean_now(self):
        if self.runner.busy:
            return
        files = list(self.files)
        s = self._check(files)
        if s is None:
            return
        self._save()
        self.tabs.setCurrentIndex(0)
        self._append("")
        core.alog(f"Clean: {len(files) or 'folder'} -> {s['output']}")
        self.progress.setValue(0)
        self._set_running(True, "fix")
        self.runner.start(s, "fix", files or None)

    def estimate(self):
        if self.runner.busy:
            return
        files = list(self.files)
        s = self._check(files)
        if s is None:
            return
        self.tabs.setCurrentIndex(0)
        self._set_running(True, "estimate")
        self.runner.start(s, "estimate", files or None)

    def watch(self):
        if self.runner.busy:
            return
        s = self._check(None)
        if s is None:
            return
        self._save()
        self.tabs.setCurrentIndex(0)
        self._set_running(True, "watch")
        self.runner.start(s, "watch")

    def stop(self):
        self.runner.stop.set()
        self.run_lbl.setText("Stopping after the files in progress...")

    # ================================================================ queue
    def add_to_queue(self):
        files = list(self.files)
        s = self._check(files)
        if s is None:
            return
        job = core.make_job(s, files)
        self.runner.add_job(job)
        self.runner.check_overlaps_async()
        what, out, opts = core.job_summary(job)
        self._append(f"Added to the queue: {what} -> {out}  ({opts})")
        self.refresh_queue()
        self.tabs.setCurrentIndex(1)

    def remove_last(self):
        job = self.runner.remove_last_job()
        if job is None:
            self.status.emit("Nothing to remove (the set being cleaned can't be removed).")
        self.refresh_queue()

    def run_queue(self):
        if self.runner.start_queue():
            self._set_running(True, "queue")
            self.tabs.setCurrentIndex(0)
        else:
            self.status.emit("The queue is empty.")

    def estimate_queue(self):
        if not self.runner.jobs:
            self.status.emit("The queue is empty.")
            return
        if self.runner.start_queue_estimate():
            self._set_running(True, "queue_estimate")
            self.tabs.setCurrentIndex(0)

    def refresh_queue(self):
        t = self.queue_list
        t.clear()
        with self.runner.jobs_lock:
            jobs = list(self.runner.jobs)
        for i, job in enumerate(jobs, 1):
            what, out, opts = core.job_summary(job)
            st = self.job_state.get(job["id"], "waiting")
            t.addTopLevelItem(QtWidgets.QTreeWidgetItem([str(i), what, out, opts, st]))
        for i in range(5):
            t.resizeColumnToContents(i)
        self.rm_q_btn.setEnabled(bool(jobs))
        self.run_q_btn.setEnabled(bool(jobs) and not self.runner.busy)

    def _poll(self):
        lines = []                       # log lines are added in one go per poll
        try:
            for _ in range(2000):
                kind, payload = self.runner.q.get_nowait()
                if kind == "log":
                    lines.append(str(payload).rstrip("\n"))
                    continue
                if lines:                # keep the log in order with other messages
                    self._append("\n".join(lines))
                    lines = []
                if kind == "progress":
                    done, total, left = payload
                    self.progress.setMaximum(max(total, 1))
                    self.progress.setValue(done)
                    eta = f" - about {H.human_time(left)} left" if done < total and left > 0 else ""
                    self.run_lbl.setText(f"{self.set_prefix}{done} of {total} files done{eta}")
                elif kind == "watching":
                    self.run_lbl.setText("Watching for new files...")
                elif kind == "summary":
                    if str(payload).startswith("Queue "):
                        self.set_prefix = ""
                    self.run_lbl.setText(self.set_prefix + str(payload))
                    self.status.emit(str(payload))
                elif kind == "review":
                    self.cleaned.emit(int(payload or 0))
                elif kind == "overlap":
                    self.run_lbl.setText(self.run_lbl.text().rstrip(".") +
                                         " - note: some files are in more than one set (see the log).")
                elif kind == "job":
                    jid, num, total, state = payload
                    if state == "start":
                        self.set_prefix = f"Set {num} of {total} - "
                        self.job_state[jid] = "running"
                        self.progress.setValue(0)
                        self.run_lbl.setText(f"Set {num} of {total} - starting...")
                    else:
                        self.job_state[jid] = state
                    self.refresh_queue()
                elif kind == "done":
                    self._set_running(False)
                    if payload == "queue":
                        self.set_prefix = ""
                        self.job_state = {k: v for k, v in self.job_state.items() if v != "running"}
                    self.refresh_queue()
        except queue.Empty:
            pass
        if lines:
            self._append("\n".join(lines))

    def busy(self):
        return self.runner.busy

    def busy_tasks(self):
        """What's in progress, for the close warning: [(text, finishes_by_itself)]."""
        if not self.runner.busy:
            return []
        return [{"fix": ("Cleaning photos (Clean tab)", True),
                 "estimate": ("Estimating how long cleaning takes (Clean tab)", True),
                 "watch": ("Watching the folder for new photos (Clean tab) - this doesn't stop by itself", False),
                 "queue": ("Running the clean queue (Clean tab)", True),
                 "queue_estimate": ("Estimating the clean queue (Clean tab)", True)}.get(
            self.mode, ("Cleaning (Clean tab)", True))]

    def shutdown(self):
        if self.save_timer.isActive():
            self._save()
        if self.runner.busy:
            self.runner.stop.set()
            t0 = time.time()
            while self.runner.busy and time.time() - t0 < 5:
                time.sleep(0.1)
