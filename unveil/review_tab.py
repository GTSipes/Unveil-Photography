"""Review tab: photos flagged as blurry, with keep / delete, and the per-camera
focus settings. Logic is in ir_focus.py (FocusService), shared with the old
program; photo loading helpers come from ir_review_ui.py.

Deleting only ever removes the cleaned copies recorded in the cleaning
history (to the Recycle Bin / Trash). Original photos are never touched."""
from __future__ import annotations

import hashlib
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets

from . import core
from .core import F
from .widgets import ThumbCache, scrolled, splitter, COLORS, Bridge, PhotoCanvas, Section, accent, button, hbox, hint, np_to_qimage

from . import review_util as RU  # photo loading and status texts

Qt = QtCore.Qt
TW, TH = 168, 112


def _ord(n):
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def _size(n):
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024


def _inside(p, folder):
    try:
        return os.path.normcase(os.path.abspath(p)).startswith(os.path.normcase(os.path.abspath(folder)) + os.sep)
    except Exception:
        return False


class ReviewTab(QtWidgets.QWidget):
    status = QtCore.Signal(str)
    notice = QtCore.Signal(str, str, float, bool)   # long work finished: title, text, seconds, warning
    openInDevelop = QtCore.Signal(str)
    sendToGimp = QtCore.Signal(list)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.svc = core.focus_service()
        self.view = []
        self.items = {}               # src -> QListWidgetItem
        self.thumbs = ThumbCache()    # src -> QIcon, capped
        self.thumb_q = queue.Queue()
        self.wanted = set()
        self.stop = threading.Event()
        self.worker = None
        self.preview_token = 0
        self.bridge = Bridge()
        self.bridge.message.connect(self._on_message)
        self._build()
        self.recs = []
        self._status_cache = {}
        self.spot = list(core.load_state().get("review_spot", []))
        self.thumb_dir = core.data_dir() / "thumbs"
        try:
            self.thumb_dir.mkdir(parents=True, exist_ok=True)
            core.alog(f"Review: thumbnail cache in {self.thumb_dir}")
        except Exception as e:
            core.alog(f"Review: no thumbnail cache ({e})", "warning")
            self.thumb_dir = None
        for _ in range(max(2, min(6, (os.cpu_count() or 4) // 2))):
            threading.Thread(target=self._thumb_worker, daemon=True, name="review-thumbs").start()
        threading.Thread(target=self._prune_thumb_cache, daemon=True, name="thumb-prune").start()
        QtCore.QTimer.singleShot(0, self.refresh)

    # ================================================================ layout
    def _build(self):
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        main = QtWidgets.QWidget()                # everything above the Camera models pane
        lay = QtWidgets.QVBoxLayout(main)
        lay.setContentsMargins(0, 0, 0, 0)

        top = Section("Check photos for blur", key="review:check")
        self.folder_edit = QtWidgets.QLineEdit()
        self.folder_edit.setPlaceholderText("Folder with the original photos")
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText("Output folder of the cleaned copies (optional)")
        s = core.load_settings()
        self.folder_edit.setText(s.get("input") or s.get("output") or "")
        self.out_edit.setText(s.get("output") or "")
        top.row(self.folder_edit, button("Browse...", lambda: self._browse(self.folder_edit)), label="Photos in")
        top.row(self.out_edit, button("Browse...", lambda: self._browse(self.out_edit)), label="Cleaned copies in")
        self.sub_chk = QtWidgets.QCheckBox("Include subfolders")
        self.scan_btn = accent(button("Check for blur", self.scan_folder))
        self.stop_btn = button("Stop", lambda: self.stop.set())
        self.stop_btn.setEnabled(False)
        top.row(self.sub_chk, None, self.scan_btn, self.stop_btn)
        lay.addWidget(top)

        filt = QtWidgets.QHBoxLayout()
        self.show_box = QtWidgets.QComboBox()
        self.show_box.addItems(list(RU.SHOW))
        self.cam_box = QtWidgets.QComboBox()
        self.cam_box.addItem("All cameras")
        self.sort_box = QtWidgets.QComboBox()
        self.sort_box.addItems(list(RU.SORTS))
        for w, lab in ((self.show_box, "Show"), (self.cam_box, "Camera"), (self.sort_box, "Sort")):
            filt.addWidget(QtWidgets.QLabel(lab))
            filt.addWidget(w)
            w.activated.connect(lambda _=0: self.refresh())
        self.spot_btn = button("New sample", self.new_spot_sample,
                               "Pick a new random sample of photos the check judged sharp or slightly soft")
        self.burst_btn = button("Mark softer burst frames...", self.mark_burst_soft,
                                "Mark every undecided 'softer than burst' frame shown for deletion")
        filt.addWidget(self.spot_btn)
        filt.addWidget(self.burst_btn)
        filt.addStretch(1)
        lay.addLayout(filt)
        self.count_lbl = hint("")                 # wraps, so it never forces the window wider
        lay.addWidget(self.count_lbl)
        self.mode_hint = hint("")
        lay.addWidget(self.mode_hint)

        split = QtWidgets.QSplitter(Qt.Horizontal)
        self.grid = QtWidgets.QListWidget()
        self.grid.setViewMode(QtWidgets.QListView.IconMode)
        self.grid.setIconSize(QtCore.QSize(TW, TH))
        self.grid.setGridSize(QtCore.QSize(TW + 16, TH + 44))
        self.grid.setResizeMode(QtWidgets.QListView.Adjust)
        self.grid.setMovement(QtWidgets.QListView.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setWordWrap(True)
        self.grid.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.grid.currentRowChanged.connect(lambda _: self._show_selected())
        self.grid.itemDoubleClicked.connect(lambda it: self.openInDevelop.emit(self._best_file(it.data(Qt.UserRole))))
        self.want_timer = QtCore.QTimer(self)
        self.want_timer.setSingleShot(True)
        self.want_timer.setInterval(50)
        self.want_timer.timeout.connect(self._want_visible)
        self.grid.verticalScrollBar().valueChanged.connect(lambda _: self.want_timer.start())
        self.grid.viewport().installEventFilter(self)
        split.addWidget(self.grid)

        right_top = QtWidgets.QWidget()           # preview; details below it in their own scroll pane
        rl = QtWidgets.QVBoxLayout(right_top)
        rl.setContentsMargins(0, 0, 0, 0)
        mode = QtWidgets.QHBoxLayout()
        self.mode_whole = QtWidgets.QRadioButton("Whole photo")
        self.mode_crop = QtWidgets.QRadioButton("Sharpest area at 100%")
        self.mode_whole.setChecked(True)
        for r in (self.mode_whole, self.mode_crop):
            r.toggled.connect(lambda on: on and self._show_selected())
            mode.addWidget(r)
        mode.addStretch(1)
        rl.addLayout(mode)
        self.preview = PhotoCanvas()
        self.preview.message = "Select a photo"
        self.preview.viewChanged.connect(lambda quick: self._draw_cached())
        rl.addWidget(self.preview, 1)
        details = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(details)
        rl.setContentsMargins(0, 2, 4, 0)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rl.addWidget(self.info)
        self.keep_btn = button("Keep  (K)", lambda: self.decide("keep"))
        self.del_btn = button("Mark for deletion  (D)", lambda: self.decide("delete"))
        self.undo_btn = button("Undecided  (U)", lambda: self.decide(None))
        rl.addWidget(hbox(self.keep_btn, self.del_btn, self.undo_btn, None))
        self.skip_chk = QtWidgets.QCheckBox("Skip this photo when cleaning into its output folder")
        self.skip_chk.toggled.connect(self._toggle_skip)
        rl.addWidget(self.skip_chk)
        self.keepall_btn = button("Keep all shown", self.keep_all)
        self.gimp_btn = button("Send to GIMP", lambda: self.sendToGimp.emit(
            [self._best_file(it.data(Qt.UserRole)) for it in self.grid.selectedItems()]),
            "Open the selected photos' cleaned TIFFs in GIMP")
        self.apply_btn = accent(button("Delete marked (0)...", self.apply_deletions))
        rl.addWidget(hbox(self.keepall_btn, self.gimp_btn, None, self.apply_btn))
        rl.addWidget(hint("Deleting sends only the cleaned copies to the Recycle Bin. Original photos are "
                          "never touched. Double-click a photo to open it in Develop."))
        rl.addStretch(1)
        right = splitter(Qt.Vertical, "review_right_split", [420, 260], right_top, scrolled(details))
        split.addWidget(right)
        split.setSizes(core.load_state().get("review_split", [700, 600]))
        split.splitterMoved.connect(lambda *_: core.save_state({"review_split": split.sizes()}))
        lay.addWidget(split, 1)

        self.models = Section("Camera models", key="review:models", open_=False)
        self.models_tree = QtWidgets.QTreeWidget()
        self.models_tree.setHeaderLabels(["Camera", "Settings", "Strictness", "Your decisions"])
        self.models_tree.setRootIsDecorated(False)
        self.models_tree.setMinimumHeight(70)
        self.models_tree.itemSelectionChanged.connect(self._model_selected)
        self.models.row(self.models_tree)
        self.sens = QtWidgets.QSlider(Qt.Horizontal)
        self.sens.setRange(0, 100)
        self.sens.setValue(int(F.DEFAULT_SENSITIVITY))
        self.sens_lbl = hint(self._sens_text(F.DEFAULT_SENSITIVITY), wrap=False)
        self.sens.valueChanged.connect(lambda v: self.sens_lbl.setText(self._sens_text(v)))
        self.models.row(self.sens, self.sens_lbl, button("Apply", self._set_sensitivity), label="Strictness")
        self.models.row(accent(button("Train from my decisions...", self._train)),
                        button("Use model file...", self._import_model), button("Save model file...", self._export_model),
                        button("Back to general", self._remove_model), None)
        self.models.row(hint("Each camera can have its own strictness and a model trained on your Keep/Delete "
                             "decisions (at least 15 blurry and 15 sharp; Spot check collects sharp ones quickly). "
                             "Others use the general settings."))
        self.models.toggled.connect(lambda on: on and self._refresh_models())
        models_pane = QtWidgets.QWidget()
        ml = QtWidgets.QVBoxLayout(models_pane)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(self.models)
        ml.addStretch(1)
        self.models_area = scrolled(models_pane)
        self.vsplit = QtWidgets.QSplitter(Qt.Vertical)
        self.vsplit.setHandleWidth(7)
        self.vsplit.setChildrenCollapsible(False)
        self.vsplit.addWidget(scrolled(main, False))   # squeezable: scrolls rather than blocking the divider
        self.vsplit.addWidget(self.models_area)
        self.vsplit.setStretchFactor(0, 1)
        self.vsplit.splitterMoved.connect(self._models_pane_moved)
        self.models.toggled.connect(lambda on: QtCore.QTimer.singleShot(0, self._fit_models_pane))
        outer.addWidget(self.vsplit, 1)
        QtCore.QTimer.singleShot(0, self._fit_models_pane)

        for key, fn in ((Qt.Key_K, lambda: self.decide("keep")), (Qt.Key_D, lambda: self.decide("delete")),
                        (Qt.Key_U, lambda: self.decide(None))):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)

    def busy_tasks(self):
        return [("Checking photos for blur (Review tab)", True)] if self.stop_btn.isEnabled() else []

    # --- the Camera models pane: drag its handle to make it taller; hidden = just its header
    def _fit_models_pane(self):
        total = sum(self.vsplit.sizes()) or self.height()
        head = self.models.head.sizeHint().height() + 6
        if self.models.is_open():
            want = int(core.load_state().get("review_models_h", 300))
            want = max(head + 120, min(want, total - 200))
            self.models_area.setMinimumHeight(head + 60)
            self.models_area.setMaximumHeight(16777215)
        else:
            want = head
            self.models_area.setMinimumHeight(head)
            self.models_area.setMaximumHeight(head)
        self.vsplit.setSizes([max(200, total - want), want])

    def _models_pane_moved(self, *_):
        if self.models.is_open():
            core.save_state({"review_models_h": self.vsplit.sizes()[1]})

    def _browse(self, edit):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose folder", edit.text())
        if d:
            edit.setText(d)

    @staticmethod
    def _sens_text(v):
        thr = F.flag_threshold(v)
        word = "lenient" if v < 35 else "strict" if v > 65 else "balanced"
        return f"{v:.0f} ({word}: flags score < {thr:.0f})"

    # ================================================================ scanning
    def scan_folder(self):
        folder = self.folder_edit.text().strip()
        if not folder or not Path(folder).is_dir():
            self.status.emit("Choose a folder with photos first.")
            return
        if self.worker and self.worker.is_alive():
            return
        out = self.out_edit.text().strip() or None
        sub = self.sub_chk.isChecked()
        self.stop.clear()
        self._scan_t0 = time.time()
        self.scan_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status.emit("Finding photos...")
        core.alog(f"Review: checking {folder} (subfolders: {sub}), cleaned copies in {out}")

        def work():
            try:
                files = F.photo_files(folder, sub)
                if out:
                    files = [p for p in files if not _inside(p, out)]
                self.bridge.message.emit("status", f"Checking {len(files)} photos...")
                recs = self.svc.scan(files, out, cancel=self.stop,
                                     progress=lambda i, n, f: self.bridge.message.emit("progress", (i, n, f.name)))
                self.bridge.message.emit("scanned", recs)
            except Exception as e:
                self.bridge.message.emit("status", f"Check failed: {e}")
                core.alog(f"Review scan failed: {e}", "error", exc=True)
            finally:
                self.bridge.message.emit("scan_done", None)
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _on_message(self, kind, payload):
        if kind == "status":
            self.status.emit(payload)
        elif kind == "progress":
            i, n, name = payload
            if i % 5 == 0 or i == n:
                self.status.emit(f"Checked {i} of {n} photos ({name})")
        elif kind == "scanned":
            self._status_cache.clear()
            summ = self.svc.summary(payload)
            flagged = sum(summ.get(k, 0) for k in F.FLAGGED)
            extra = [f"{summ[k]} {txt}" for k, txt in (("motion", "with motion blur"),
                                                          ("burst_soft", "softer than their burst"),
                                                          ("missed", "with focus missing the face")) if summ.get(k)]
            msg = (f"Checked {len(payload)} photos: {flagged} flagged"
                   + (f" ({', '.join(extra)})" if extra else "")
                   + (f", {summ.get('soft', 0)} slightly soft (not flagged)" if summ.get("soft") else "")
                   + (f", {sum(summ.get(k, 0) for k in ('dark', 'blank', 'night'))} not judged"
                      if any(summ.get(k) for k in ('dark', 'blank', 'night')) else "")
                   + (f", {summ['error']} couldn't be read" if summ.get("error") else "") + ".")
            self.status.emit(msg)
            core.alog("Review: " + msg)
            self.refresh()
            stopped = self.stop.is_set()
            self.notice.emit("Blur check stopped" if stopped else "Blur check finished",
                             msg + ("\nThe flagged photos are in the Review tab." if flagged else ""),
                             time.time() - getattr(self, "_scan_t0", time.time()), stopped)
        elif kind == "scan_done":
            self.scan_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
        elif kind == "thumb":
            src, img = payload
            icon = QtGui.QIcon(QtGui.QPixmap.fromImage(img))
            for gone in self.thumbs.put(src, icon):
                old = self.items.get(gone)
                if old is not None:
                    old.setIcon(self.thumbs.placeholder())
            it = self.items.get(src)
            if it is not None:
                it.setIcon(icon)
        elif kind == "preview":
            token, img, box = payload
            if token == self.preview_token:
                self._preview_img = (img, box)
                self._draw_cached()

    # ================================================================ data -> view
    def refresh(self, keep_sel=True):
        cur = self._current()
        cur_src = cur["src"] if (keep_sel and cur) else None
        with self.svc.lock:
            recs = [dict(r) for r in self.svc.store.records()]
        cams = sorted({r.get("camera", "Unknown camera") for r in recs})
        camsel = self.cam_box.currentText()
        self.cam_box.blockSignals(True)
        self.cam_box.clear()
        self.cam_box.addItems(["All cameras"] + cams)
        self.cam_box.setCurrentText(camsel if camsel in cams else "All cameras")
        self.cam_box.blockSignals(False)
        cam = self.cam_box.currentText()
        cache = self._status_cache            # statuses change only after a check, training or model change
        for r in recs:
            hit = cache.get(r["src"])
            if hit is None:
                hit = cache[r["src"]] = self.svc.status(r)
            r["status"], r["reason"] = hit
        self.recs = recs
        raws = {(str(Path(r["src"]).parent).lower(), Path(r["src"]).stem.lower())
                for r in recs if Path(r["src"]).suffix.lower() in F.RAW_EXT}
        raw_flag = {(str(Path(r["src"]).parent).lower(), Path(r["src"]).stem.lower()): r["status"] in F.FLAGGED
                    for r in recs if Path(r["src"]).suffix.lower() in F.RAW_EXT}
        self.twins = {}
        for r in recs:                            # a JPEG shot together with a RAW: the same photo twice
            p = Path(r["src"])
            k = (str(p.parent).lower(), p.stem.lower())
            r["_twin"] = p.suffix.lower() in F.JPEG_EXT and k in raws
            # hidden when its RAW is listed for the same reason; decisions on the RAW apply to it too
            r["_hide"] = r["_twin"] and raw_flag.get(k) == (r["status"] in F.FLAGGED)
            if r["_twin"]:
                self.twins[k] = r
        mode = RU.SHOW.get(self.show_box.currentText(), "todo")
        if mode == "spot":
            have = {r["src"] for r in recs}
            self.spot = [s for s in self.spot if s in have]
            if not self.spot:
                self._make_spot_sample(recs)
        self.spot_set = set(self.spot)
        view = []
        for r in recs:
            if cam != "All cameras" and r.get("camera") != cam:
                continue
            if not self._belongs(r):
                continue
            view.append(r)
        srt = self.sort_box.currentText()
        if mode == "spot":
            order = {s: i for i, s in enumerate(self.spot)}
            view.sort(key=lambda r: order.get(r["src"], 1e9))
        elif mode in ("burst", "bursts") or srt == "Time taken":
            view.sort(key=lambda r: ((r.get("burst") or {}).get("id", ""), r.get("time") or 0, r["src"]))
        elif srt == "File name":
            view.sort(key=lambda r: (Path(r["src"]).name.lower(), r["src"]))
        elif srt.startswith("Folder"):
            view.sort(key=lambda r: (str(Path(r["src"]).parent).lower(), Path(r["src"]).name.lower()))
        else:
            view.sort(key=lambda r: (r.get("score", 0), r["src"]))
        self.view = view
        self.spot_btn.setVisible(mode == "spot")
        self.burst_btn.setVisible(mode in ("burst", "bursts", "todo", "flagged"))
        self._mode_txt = {
            "spot": "Spot check: a random sample of photos the check passed. Press K if a photo is fine, D if it's "
                    "blurry, U to skip. Each answer teaches this camera's model (Camera models > Train).",
            "burst": "Frames clearly softer than a similar frame shot moments before or after. The sharpest frame "
                     "of each burst is marked \u2605.",
            "bursts": "Shots taken within 2 s of each other (or similar shots within 10 s). \u2605 = sharpest.",
        }.get(mode, "")
        self._update_counts()
        self._fill_grid()
        idx = next((i for i, r in enumerate(view) if r["src"] == cur_src), None) if cur_src else None
        if view:
            self.grid.setCurrentRow(idx if idx is not None else 0)
        else:
            self._show_selected()
        if self.models.is_open():
            self._refresh_models()

    def _update_counts(self):
        recs = self.recs
        marked = sum(1 for r in recs if r.get("decision") == "delete")
        self.apply_btn.setText(f"Delete marked ({marked})...")
        self.apply_btn.setEnabled(bool(marked))
        flagged_all = sum(1 for r in recs if r["status"] in F.FLAGGED and not r.get("_hide"))
        todo = sum(1 for r in recs if r["status"] in F.FLAGGED and not r.get("decision") and not r.get("_hide"))
        txt = f"{len(self.view)} shown  |  {flagged_all} flagged, {todo} to review, {marked} marked  |  {len(recs)} checked"
        if RU.SHOW.get(self.show_box.currentText()) == "spot":
            done = sum(1 for r in self.view if r.get("decision"))
            counts = self.svc.registry.label_counts()
            cam = self.cam_box.currentText()
            c = counts.get(cam, {}) if cam != "All cameras" else {
                "blurry": sum(v.get("blurry", 0) for v in counts.values()),
                "sharp": sum(v.get("sharp", 0) for v in counts.values())}
            txt = (f"Spot check: {done} of {len(self.view)} answered  |  your decisions so far: "
                   f"{c.get('blurry', 0)} blurry, {c.get('sharp', 0)} sharp")
        self.count_lbl.setText(txt)
        old = sum(1 for r in recs if r.get("extras_version") != F.EXTRAS_VERSION)
        note = (f"{old} photos were checked before burst, EXIF and face checks existed - run Check for blur "
                "again on their folder to add them." if old else "")
        mode_txt = getattr(self, "_mode_txt", "")
        self.mode_hint.setText("  ".join(x for x in (mode_txt, note) if x))
        self.mode_hint.setVisible(bool(self.mode_hint.text()))

    def _item_look(self, it, r):
        """Text and colour of one grid item."""
        dec = r.get("decision")
        st_txt = RU.STATUS_TEXT.get(r["status"], r["status"])
        b = r.get("burst") or {}
        star = " \u2605" if b.get("best") == r["src"] or (b.get("twin") and b.get("rank") == 1) else ""
        it.setText(f"{Path(r['src']).name}{star}\n{RU.DECISION_TEXT.get(dec, st_txt) if dec else st_txt}")
        color = {"delete": COLORS["bad"], "deleted": COLORS["muted"], "keep": COLORS["ok"]}.get(
            dec, RU.STATUS_COLOR.get(r["status"], COLORS["fg"]))
        it.setForeground(QtGui.QColor(color))

    def _belongs(self, r):
        """Whether a photo still belongs in the current Show filter."""
        show = RU.SHOW.get(self.show_box.currentText(), "todo")
        st, dec = r["status"], r.get("decision")
        if show == "todo":
            return st in F.FLAGGED and not dec and not r.get("_hide")
        if show == "flagged":
            return st in F.FLAGGED and not r.get("_hide")
        if show == "marked":
            return dec == "delete"
        if show == "skipped":
            return st in ("dark", "blank", "night")
        if show == "burst":
            return st == "burst_soft" and not r.get("_twin")
        if show == "bursts":
            return bool(r.get("burst")) and not r.get("_twin")
        if show == "spot":
            return r["src"] in getattr(self, "spot_set", ())
        return True

    def _fill_grid(self):
        g = self.grid
        g.blockSignals(True)
        g.clear()
        self.items = {}
        ph = self.thumbs.placeholder()
        for r in self.view:
            it = QtWidgets.QListWidgetItem(self.thumbs.get(r["src"], ph), "")
            it.setData(Qt.UserRole, r)
            self._item_look(it, r)
            it.setToolTip(f"{r['src']}\n{r.get('reason', '')}")
            g.addItem(it)
            self.items[r["src"]] = it
        g.blockSignals(False)
        self.want_timer.start()

    def eventFilter(self, obj, ev):
        if obj is self.grid.viewport() and ev.type() == QtCore.QEvent.Resize:
            self.want_timer.start()
        return super().eventFilter(obj, ev)

    def _want_visible(self):
        """Queue thumbnails for the photos on screen plus a couple of rows below.
        Only grid cells inside the view are looked at, so this stays quick for
        thousands of photos."""
        g = self.grid
        if not g.count():
            return
        gs = g.gridSize()
        gw, gh = max(1, gs.width()), max(1, gs.height())
        vw, vh = g.viewport().width(), g.viewport().height()
        rows = set()
        for y in range(gh // 2, vh + gh * 3, gh):
            for x in range(gw // 2, vw, gw):
                idx = g.indexAt(QtCore.QPoint(x, min(y, vh - 1)))
                if idx.isValid():
                    rows.add(idx.row())
        if rows:                                  # plus the rows just below the view
            last = max(rows)
            cols = max(1, vw // gw)
            rows.update(range(last + 1, min(g.count(), last + 1 + cols * 2)))
        for row in sorted(rows):
            src = g.item(row).data(Qt.UserRole)["src"]
            if src in self.thumbs:
                self.thumbs.touch(src)
                continue
            if src in self.wanted:
                continue
            self.wanted.add(src)
            self.thumb_q.put(src)

    def _cache_path(self, src):
        if self.thumb_dir is None:
            return None
        try:
            st = os.stat(src)
        except OSError:
            return None
        key = f"{os.path.normcase(os.path.abspath(src))}|{st.st_size}|{int(st.st_mtime)}|{TW}x{TH}|upright"
        return self.thumb_dir / (hashlib.md5(key.encode("utf-8")).hexdigest() + ".jpg")

    def _prune_thumb_cache(self, keep=20000):
        """Keep the thumbnail cache from growing without limit (oldest go first)."""
        if self.thumb_dir is None:
            return
        try:
            files = list(self.thumb_dir.glob("*.jpg"))
            if len(files) > keep:
                files.sort(key=lambda f: f.stat().st_mtime)
                for f in files[:len(files) - keep]:
                    f.unlink(missing_ok=True)
        except OSError:
            pass

    def _thumb_worker(self):
        while True:
            src = self.thumb_q.get()
            try:
                cp = self._cache_path(src)
                rgb = None
                if cp is not None and cp.exists():
                    bgr = cv2.imdecode(np.fromfile(str(cp), np.uint8), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if rgb is None:
                    rgb = RU.fit(RU.load_rgb(src, max(TW, TH) * 2), TW, TH)
                    if cp is not None:
                        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                               [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ok:
                            try:
                                buf.tofile(str(cp))
                            except Exception as e:
                                core.alog(f"Review: can't cache thumbnail {cp}: {e}", "warning")
                self.bridge.message.emit("thumb", (src, np_to_qimage(rgb)))
            except Exception as e:
                core.alog(f"Review: thumbnail failed for {src}: {e}", "warning")
            finally:
                self.wanted.discard(src)

    def _current(self):
        it = self.grid.currentItem()
        return it.data(Qt.UserRole) if it is not None else None

    def _best_file(self, r):
        """The file to colour: a cleaned TIFF first, then other cleaned copies, then the original."""
        outs = [o for o in (r or {}).get("outputs", []) if Path(o).exists()]
        order = {".tif": 0, ".tiff": 0, ".png": 1, ".jpg": 2, ".jpeg": 2}
        outs.sort(key=lambda o: order.get(Path(o).suffix.lower(), 5))
        return outs[0] if outs else (r or {}).get("src", "")

    def _show_selected(self):
        r = self._current()
        on = r is not None
        for b in (self.keep_btn, self.del_btn, self.undo_btn):
            b.setEnabled(on)
        self.skip_chk.setEnabled(bool(on and r.get("out_dir")))
        if not on:
            self.info.setText("")
            self._preview_img = None
            self.preview.size_img = None
            self.preview.set_message("Nothing to review here." if not self.view else "Select a photo")
            return
        model = self.svc.registry.get(r.get("camera", "Unknown camera"))
        own = self.svc.registry.has_own(r.get("camera", ""))
        outs = [o for o in r.get("outputs", []) if Path(o).exists()]
        lines = [f"<b>{Path(r['src']).name}</b>  ({Path(r['src']).parent})",
                 f"{RU.STATUS_TEXT.get(r['status'], r['status'])}: {r['reason']}",
                 f"Camera: {r.get('camera', 'Unknown camera')} - {'its own' if own else 'general'} "
                 f"{model.kind} settings, strictness {model.sensitivity:.0f}"]
        ex = RU.exif_text(r)
        if ex:
            lines.append(ex)
        b = r.get("burst")
        if b:
            best = Path(b["best"]).name if b.get("best") else "?"
            lines.append(f"Burst of {b['size']} shots: {b['rank']}{_ord(b['rank'])} sharpest"
                         + ("" if b.get("best") == r["src"] else f" - sharpest is {best}"))
        if r.get("faces"):
            n = len(r["faces"])
            lines.append(f"{n} face{'s' if n != 1 else ''} found, sharpest face {r.get('face_score') or 0:.0f} "
                         f"(photo {r['score']:.0f})")
        if r.get("decision"):
            lines.append(f"Decision: {RU.DECISION_TEXT[r['decision']]}")
        if outs:
            lines.append(f"Cleaned copies ({len(outs)}): " + ", ".join(Path(o).name for o in outs))
        elif r.get("out_dir"):
            lines.append("No cleaned copies of this photo in " + r["out_dir"])
        else:
            lines.append("Not checked against an output folder - set \"Cleaned copies in\" and check again "
                         "to find its cleaned copies.")
        if r.get("rejected"):
            lines.append("Skipped when cleaning into that output folder.")
        self.info.setText("<br>".join(lines))
        self.skip_chk.blockSignals(True)
        self.skip_chk.setChecked(bool(r.get("rejected")))
        self.skip_chk.blockSignals(False)
        self.preview_token += 1
        token, crop = self.preview_token, self.mode_crop.isChecked()
        w, h = max(50, self.preview.width()), max(50, self.preview.height())
        self.preview.set_message("Loading...")

        def work():
            try:
                box = None
                if crop:
                    full = RU.load_rgb(r["src"], 4000)
                    H_, W_ = full.shape[:2]
                    x0, y0, x1, y1 = F.orient_box(r.get("best_box", (0, 0, 1, 1)), F.display_orientation(r["src"]))[:4]
                    cx, cy = (x0 + x1) / 2 * W_, (y0 + y1) / 2 * H_
                    cw, ch = min(W_, w), min(H_, h)
                    ax = int(max(0, min(W_ - cw, cx - cw / 2)))
                    ay = int(max(0, min(H_ - ch, cy - ch / 2)))
                    rgb = full[ay:ay + ch, ax:ax + cw]
                else:
                    rgb = RU.load_rgb(r["src"], max(w, h) * 2)
                    box = []
                    o = F.display_orientation(r["src"])     # boxes were measured on the stored image
                    if r.get("best_box"):
                        box.append((F.orient_box(r["best_box"], o)[:4], "sharpest area", COLORS["accent"]))
                    for f in r.get("faces") or []:
                        box.append((F.orient_box(f[:4], o)[:4], f"face {f[4]:.0f}", COLORS["warn"]))
                self.bridge.message.emit("preview", (token, np_to_qimage(rgb), box))
            except Exception as e:
                self.bridge.message.emit("status", f"Can't show {Path(r['src']).name}: {e}")
        threading.Thread(target=work, daemon=True).start()

    def _draw_cached(self):
        """Scale the loaded preview image to the preview area."""
        data = getattr(self, "_preview_img", None)
        if not data:
            return
        img, box = data
        pw, ph = self.preview.width(), self.preview.height()
        s = min(pw / img.width(), ph / img.height(), 1.0 if self.mode_crop.isChecked() else 10)
        scaled = img.scaled(max(1, int(img.width() * s)), max(1, int(img.height() * s)),
                            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.preview.size_img = (scaled.width(), scaled.height())
        self.preview.zoom, self.preview.ox, self.preview.oy = 1.0, 0.0, 0.0
        self.preview.overlay = box
        self.preview.show_frame(scaled, (pw - scaled.width()) // 2, (ph - scaled.height()) // 2)

    # ================================================================ decisions
    def decide(self, decision):
        """Keep / mark / undo the selected photos. Only the changed grid items are
        updated (no rebuild), so K/D/U stay instant in big folders."""
        g = self.grid
        rows = sorted({g.row(it) for it in g.selectedItems()} or
                      ({g.currentRow()} if g.currentRow() >= 0 else set()))
        if not rows:
            return
        changed = []
        for row in rows:
            r = self.view[row]
            if r.get("decision") == "deleted" and decision is not None:
                continue
            if decision == "keep":
                label = "sharp"
            elif decision == "delete":           # relative / subject misses don't teach "blurry overall"
                label = {"burst_soft": "burst", "missed": "missed"}.get(r["status"], "blurry")
            else:
                label = None
            self.svc.decide(r, decision, label)
            if decision:
                r["decision"] = decision
            else:
                r.pop("decision", None)
            p = Path(r["src"])
            tw = getattr(self, "twins", {}).get((str(p.parent).lower(), p.stem.lower()))
            if tw is not None and tw is not r and p.suffix.lower() in F.RAW_EXT and \
                    tw.get("decision") != "deleted":
                self.svc.decide(tw, decision, None)      # same photo as JPEG: same decision, no extra label
                if decision:
                    tw["decision"] = decision
                else:
                    tw.pop("decision", None)
            core.alog(f"Review: {Path(r['src']).name} -> {decision or 'undecided'}")
            changed.append(row)
        if not changed:
            return
        sb = g.verticalScrollBar()
        pos = sb.value()                          # changing items re-lays the grid; keep the view still
        g.blockSignals(True)
        removed = 0
        for row in reversed(changed):             # bottom-up so row numbers stay valid
            r = self.view[row]
            if self._belongs(r):
                self._item_look(g.item(row), r)
            else:
                g.takeItem(row)
                self.items.pop(r["src"], None)
                del self.view[row]
                removed += 1
        g.blockSignals(False)
        self._update_counts()
        if self.view:
            nxt = changed[0] if removed else changed[-1] + (1 if decision else 0)
            g.clearSelection()
            g.setCurrentRow(min(nxt, len(self.view) - 1))
        sb.setValue(pos)
        QtCore.QTimer.singleShot(0, lambda: (sb.setValue(pos), g.scrollToItem(g.currentItem()) if g.currentItem() else None))
        self._show_selected()
        self.want_timer.start()

    def keep_all(self):
        todo = [r for r in self.view if not r.get("decision")]
        if not todo:
            return
        if QtWidgets.QMessageBox.question(self, "Keep all", f"Keep all {len(todo)} undecided photos shown?") \
                != QtWidgets.QMessageBox.Yes:
            return
        for r in todo:
            self.svc.decide(r, "keep", "sharp" if r["status"] in F.FLAGGED or
                            RU.SHOW.get(self.show_box.currentText()) == "spot" else None)
            self._twin_follow(r, "keep")
        self.refresh()

    def _twin_follow(self, r, decision):
        """The JPEG the camera saved with a RAW gets the RAW's decision (no training label)."""
        p = Path(r["src"])
        if p.suffix.lower() not in F.RAW_EXT:
            return
        tw = getattr(self, "twins", {}).get((str(p.parent).lower(), p.stem.lower()))
        if tw is not None and tw.get("decision") != "deleted":
            self.svc.decide(tw, decision, None)

    def apply_deletions(self):
        with self.svc.lock:
            marked = [dict(r) for r in self.svc.store.records() if r.get("decision") == "delete"]
        if not marked:
            return
        files, nothing = [], []
        for r in marked:
            outs = [o for o in r.get("outputs", []) if Path(o).exists()]
            (files.extend(outs) if outs else nothing.append(r))
        size = sum(Path(f).stat().st_size for f in files if Path(f).exists())
        bin_name = "Recycle Bin" if os.name == "nt" else "Trash"
        n_ph = len(marked) - len(nothing)
        lines = [f"Send {len(files)} cleaned cop{'y' if len(files) == 1 else 'ies'} of {n_ph} "
                 f"photo{'s' if n_ph != 1 else ''} to the {bin_name} ({_size(size)})?", ""]
        lines += [f"  {Path(f).name}" for f in files[:12]]
        if len(files) > 12:
            lines.append(f"  ... and {len(files) - 12} more")
        if nothing:
            lines += ["", f"{len(nothing)} marked photo{'s have' if len(nothing) != 1 else ' has'} no cleaned "
                          "copies; they will just be skipped when cleaning (if their output folder is known)."]
        lines += ["", "The original photos are not touched. Cleaning will skip these photos from now on."]
        if QtWidgets.QMessageBox.question(self, "Delete cleaned copies", "\n".join(lines)) != QtWidgets.QMessageBox.Yes:
            return
        moved_n, errs = 0, []
        for r in marked:
            if r.get("outputs"):
                moved, e = self.svc.delete_cleaned(r)
                moved_n += len(moved)
                errs += e
            else:
                if r.get("out_dir"):
                    self.svc.set_rejected(r, True)
                self.svc.decide(r, "deleted")
        msg = f"Sent {moved_n} cleaned cop{'y' if moved_n == 1 else 'ies'} to the {bin_name}." + \
              (f" {len(errs)} problem(s) - see the log." if errs else "")
        core.alog("Review: " + msg + (" " + "; ".join(errs[:10]) if errs else ""))
        if errs:
            QtWidgets.QMessageBox.warning(self, "Delete cleaned copies", msg + "\n\n" + "\n".join(errs[:10]))
        self.status.emit(msg)
        self.refresh()

    # ================================================================ spot check / bursts
    def _make_spot_sample(self, recs, n=30):
        """About half "slightly soft" and half "sharp" photos nobody has decided on,
        one per RAW+JPEG pair, from the camera shown."""
        import random
        cam = self.cam_box.currentText()
        pool = [r for r in recs if not r.get("decision") and r["status"] in ("ok", "soft") and not r.get("_twin")
                and (cam == "All cameras" or r.get("camera") == cam)]
        rng = random.Random()
        soft = [r for r in pool if r["status"] == "soft"]
        ok = [r for r in pool if r["status"] == "ok"]
        rng.shuffle(soft)
        rng.shuffle(ok)
        pick = soft[:n // 2]
        pick += ok[:n - len(pick)]
        rng.shuffle(pick)
        self.spot = [r["src"] for r in pick]
        core.save_state({"review_spot": self.spot})

    def new_spot_sample(self):
        self._make_spot_sample(self.recs)
        self.refresh(keep_sel=False)

    def mark_burst_soft(self):
        todo = [r for r in self.view if r["status"] == "burst_soft" and not r.get("decision")]
        if not todo:
            self.status.emit("No undecided 'softer than burst' frames shown.")
            return
        if QtWidgets.QMessageBox.question(
                self, "Softer burst frames",
                f"Mark {len(todo)} frame{'s' if len(todo) != 1 else ''} that are clearly softer than another "
                "frame of the same burst for deletion?\n\nNothing is deleted yet - review them under "
                "'Marked for deletion', then use Delete marked.") != QtWidgets.QMessageBox.Yes:
            return
        for r in todo:
            self.svc.decide(r, "delete", "burst")
            self._twin_follow(r, "delete")
        core.alog(f"Review: marked {len(todo)} softer burst frames")
        self.refresh()

    def _train(self):
        """Update this camera's model with your decisions (keeping what it already
        knew), show how the new and current models do on your decisions, and ask."""
        cam = self._model_cam()
        if not cam or cam == "All cameras":
            self.status.emit("Pick the camera to train in the list first.")
            return
        recs, ys = self.svc.training_set(cam)
        nb, ns = sum(ys), len(ys) - sum(ys)
        if nb < 15 or ns < 15:
            QtWidgets.QMessageBox.information(
                self, "Train", f"{cam} has {nb} blurry and {ns} sharp decisions with measurements.\n\n"
                "Training needs at least 15 of each. Keep/Delete in the flagged lists adds blurry examples; "
                "Show > Spot check adds sharp ones (and finds blurry photos the check missed).")
            return
        old = self.svc.registry.get(cam)
        with self.svc.lock:
            library = [dict(r) for r in self.svc.store.records() if r.get("camera") == cam]
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            model, rep = F.update_model(cam, old, recs, ys, library,
                                        note=f"Updated in Unveil {time.strftime('%Y-%m-%d')} with {nb} blurry + "
                                             f"{ns} sharp decisions (on top of: {old.note[:200] or old.kind})")
        except Exception as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            core.alog(f"Review: training failed: {e}", "error", exc=True)
            QtWidgets.QMessageBox.critical(self, "Train", f"Training failed: {e}")
            return
        QtWidgets.QApplication.restoreOverrideCursor()
        better = rep["new_accuracy"] > rep["old_accuracy"] + 1e-9
        msg = (f"{cam}: {len(ys)} of your decisions ({nb} blurry, {ns} sharp), each judged fairly by a model "
               f"trained without it, at strictness {old.sensitivity:.0f}:\n\n"
               f"  Updated model:  {rep['new_accuracy']:.0%} right - catches {rep['new_caught']:.0%} of your blurry, "
               f"keeps {rep['new_kept']:.0%} of your sharp\n"
               f"  Current model:  {rep['old_accuracy']:.0%} right - catches {rep['old_caught']:.0%}, "
               f"keeps {rep['old_kept']:.0%}\n\n"
               f"On your other {rep['library']} {cam} photos the updated model agrees with the current one on "
               f"{rep['agree_with_old']:.1%}.\n\n")
        if better:
            msg += "The update does better on your decisions. Use it? ('Back to general' undoes this.)"
        else:
            msg += ("The current model already matches your decisions as well or better, so updating isn't "
                    "recommended yet. Spot-check more photos - D on blurry ones it passed is what teaches it most. "
                    "Use the update anyway?")
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, "Train", msg,
                                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, self)
        box.setDefaultButton(QtWidgets.QMessageBox.Yes if better else QtWidgets.QMessageBox.No)
        if box.exec() != QtWidgets.QMessageBox.Yes:
            core.alog(f"Review: training for {cam} not used (new {rep['new_accuracy']:.2f}, old {rep['old_accuracy']:.2f})")
            return
        model.camera = cam
        model.sensitivity = old.sensitivity
        try:                                          # keep the current model file as a backup
            if getattr(old, "path", None) and Path(old.path).is_file():
                bak = Path(old.path).with_name(Path(old.path).stem + time.strftime("_before_%Y%m%d_%H%M%S.json.bak"))
                bak.write_bytes(Path(old.path).read_bytes())
        except OSError:
            pass
        with self.svc.lock:
            self.svc.registry.save(model)
            self.svc.regroup()
            self.svc.store.save()
        core.alog(f"Review: updated model for {cam}: {len(ys)} decisions, new {rep['new_accuracy']:.1%} "
                  f"vs old {rep['old_accuracy']:.1%}, agrees {rep['agree_with_old']:.1%}")
        self.status.emit(f"{cam} now uses the updated model (previous one kept as a .bak file in the models folder).")
        self._status_cache.clear()
        self.refresh()

    def _toggle_skip(self, on):
        r = self._current()
        if r is None or not r.get("out_dir"):
            return
        self.svc.set_rejected(r, on)
        self.refresh()

    # ================================================================ models
    def _refresh_models(self):
        t = self.models_tree
        sel = self._model_cam()
        t.clear()
        with self.svc.lock:
            reg = self.svc.registry
            cams = sorted({r.get("camera", "Unknown camera") for r in self.svc.store.records()}
                          | set(reg.models) - {"All cameras"})
            counts = reg.label_counts()
            rows = [("All cameras", "General (all other cameras)", f"{reg.default.kind}",
                     f"{reg.default.sensitivity:.0f}", "")]
            for cam in cams:
                own = reg.has_own(cam)
                m = reg.get(cam)
                c = counts.get(cam, {})
                rows.append((cam, cam, f"own, {m.kind}" if own else "general", f"{m.sensitivity:.0f}",
                             f"{c.get('blurry', 0)} blurry, {c.get('sharp', 0)} sharp"))
        for key, *cols in rows:
            it = QtWidgets.QTreeWidgetItem(cols)
            it.setData(0, Qt.UserRole, key)
            t.addTopLevelItem(it)
            if key == sel:
                t.setCurrentItem(it)
        for i in range(4):
            t.resizeColumnToContents(i)

    def _model_cam(self):
        it = self.models_tree.currentItem()
        return it.data(0, Qt.UserRole) if it is not None else None

    def _model_selected(self):
        cam = self._model_cam()
        if not cam:
            return
        m = self.svc.registry.default if cam == "All cameras" else self.svc.registry.get(cam)
        self.sens.setValue(int(round(m.sensitivity)))

    def _set_sensitivity(self):
        cam = self._model_cam()
        if not cam:
            self.status.emit("Pick a camera in the list first.")
            return
        v = int(self.sens.value())
        with self.svc.lock:
            if cam == "All cameras":
                m = self.svc.registry.default
                m.sensitivity = v
                self.svc.registry.save(m)
            else:
                self.svc.registry.set_sensitivity(cam, v)
        core.alog(f"Review: strictness for {cam} set to {v}")
        self._status_cache.clear()
        self.refresh()

    def _import_model(self):
        cam = self._model_cam()
        if not cam:
            self.status.emit("Pick the camera the model is for in the list first.")
            return
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, f"Model file for {cam}", "",
                                                     "Focus model (*.json);;All files (*)")
        if not f:
            return
        try:
            with self.svc.lock:
                m = self.svc.registry.import_file(f, cam)
            core.alog(f"Review: imported model {f} for {cam}")
            self.status.emit(f"{cam} now uses {Path(f).name} ({m.kind}).")
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Use model file", f"Can't use that file: {e}")
        self._status_cache.clear()
        self.refresh()

    def _export_model(self):
        cam = self._model_cam()
        if not cam:
            return
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save model file",
                                                     f"focus_model_{F.model_slug(cam)}.json",
                                                     "Focus model (*.json)")
        if f:
            self.svc.registry.export_file(cam, f)

    def _remove_model(self):
        cam = self._model_cam()
        if not cam or cam == "All cameras" or not self.svc.registry.has_own(cam):
            return
        with self.svc.lock:
            self.svc.registry.remove(cam)
        self._status_cache.clear()
        self.refresh()

    # ================================================================ hooks
    def after_clean(self):
        s = core.load_settings()
        if s.get("output"):
            self.out_edit.setText(s["output"])
        self._status_cache.clear()
        self.refresh()

    def set_folder(self, p, scan=True):
        self.folder_edit.setText(str(p))
        if scan:
            self.scan_folder()
