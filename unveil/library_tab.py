"""Library tab: browse folders of photos, see each photo's status (cleaned,
flagged, developed, sent to GIMP), tag the filter it was shot with, rate and
colour-label photos (in XMP sidecars Darktable reads too), import from a memory
card, and hand photos on to Clean, Develop or GIMP.

Original photos are only read. Ratings/labels are written to sidecar files
next to them ("DSC_0001.NEF.xmp"); filter tags live in Unveil's data folder.
"""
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

from . import batch as BT
from . import core
from . import develop_store as DS
from . import library as LB
from . import review_util as RU
from .core import F, H
from .widgets import COLORS, Bridge, ScaledImage, ThumbCache, scrolled, Section, accent, button, hbox, hint, np_to_qimage

Qt = QtCore.Qt
TW, TH = RU.TW, RU.TH
SHOW = ("All photos", "Not tagged", "Not cleaned yet", "Cleaned", "Flagged as blurry", "Developed or edited",
        "Rated 1+ stars", "Rated 3+ stars", "Rejected", "Colour label set", "Similar photos (last search)")


class LibraryTab(QtWidgets.QWidget):
    status = QtCore.Signal(str)
    openInDevelop = QtCore.Signal(str)
    sendToGimp = QtCore.Signal(list)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.bridge = Bridge()
        self.bridge.message.connect(self._on_message)
        self.thumbs = ThumbCache()
        self.items = {}
        self.view = []
        self.wanted = set()
        self.thumb_q = queue.LifoQueue()
        self.folder = None
        self.thumb_dir = core.data_dir() / "thumbs"
        try:
            self.thumb_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.thumb_dir = None
        self.import_stop = threading.Event()
        self.sim = {}                   # path -> (group number, sharpest?) from the last similar-photo search
        self.sim_groups = []
        self._sigs = {}                 # path|size|mtime -> signature, for this session
        self.sim_busy = False
        self._exif = {}                 # path -> EXIF fields read for the details panel
        self.importing = 0              # photos being copied from a card
        self.batch_left = 0             # photos still to develop in a batch
        self.batch_stop = threading.Event()
        self._build()
        for i in range(2):
            threading.Thread(target=self._thumb_worker, daemon=True, name=f"library-thumbs-{i}").start()
        QtCore.QTimer.singleShot(0, self._restore)

    # ================================================================ layout
    def _build(self):
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        top = QtWidgets.QHBoxLayout()
        self.root_edit = QtWidgets.QLineEdit()
        self.root_edit.setPlaceholderText("Folder that holds your photo folders")
        self.root_edit.editingFinished.connect(self._set_root_from_edit)
        top.addWidget(QtWidgets.QLabel("Library"))
        top.addWidget(self.root_edit, 1)
        top.addWidget(button("Browse...", self._browse_root))
        top.addWidget(accent(button("Import from card...", self.import_dialog,
                                    "Copy new photos from a memory card into your photo folder")))
        lay.addLayout(top)

        filt = QtWidgets.QHBoxLayout()
        self.show_box = QtWidgets.QComboBox()
        self.show_box.addItems(list(SHOW) + [f"Filter: {v[0]}" for k, v in LB.FILTERS.items() if k])
        self.show_box.setMaxVisibleItems(20)
        self.pair_chk = QtWidgets.QCheckBox("RAW+JPEG as one")
        self.pair_chk.setChecked(bool(core.load_state().get("library_pairs", True)))
        self.pair_chk.setToolTip("A RAW and the JPEG the camera saved with it show as one photo; tags, "
                                 "ratings and labels go to both")
        self.sub_chk = QtWidgets.QCheckBox("Include subfolders")
        for w in (self.show_box,):
            w.activated.connect(lambda _=0: self.refresh())
        self.pair_chk.toggled.connect(lambda on: (core.save_state({"library_pairs": on}), self.load_folder()))
        self.sub_chk.toggled.connect(lambda _: self.load_folder())
        filt.addWidget(QtWidgets.QLabel("Show"))
        filt.addWidget(self.show_box)
        filt.addWidget(self.pair_chk)
        filt.addWidget(self.sub_chk)
        filt.addStretch(1)
        lay.addLayout(filt)
        self.count_lbl = hint("")
        lay.addWidget(self.count_lbl)

        split = QtWidgets.QSplitter(Qt.Horizontal)
        self.tree = QtWidgets.QTreeView()
        self.fs = None
        self._new_fs_model()
        self.tree.setHeaderHidden(True)
        self.tree.clicked.connect(lambda ix: self.open_folder(self.fs.filePath(ix)))
        split.addWidget(self.tree)

        self.grid = QtWidgets.QListWidget()
        self.grid.setViewMode(QtWidgets.QListView.IconMode)
        self.grid.setIconSize(QtCore.QSize(TW, TH))
        self.grid.setGridSize(QtCore.QSize(TW + 16, TH + 44))
        self.grid.setResizeMode(QtWidgets.QListView.Adjust)
        self.grid.setMovement(QtWidgets.QListView.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setWordWrap(True)
        self.grid.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.grid.itemSelectionChanged.connect(self._show_selected)
        self.grid.itemDoubleClicked.connect(lambda it: self.openInDevelop.emit(str(self._entry(it)["path"])))
        self.grid.setContextMenuPolicy(Qt.CustomContextMenu)
        self.grid.customContextMenuRequested.connect(self._grid_menu)
        self.want_timer = QtCore.QTimer(self)
        self.want_timer.setSingleShot(True)
        self.want_timer.setInterval(50)
        self.want_timer.timeout.connect(self._want_visible)
        self.grid.verticalScrollBar().valueChanged.connect(lambda _: self.want_timer.start())
        self.grid.viewport().installEventFilter(self)
        split.addWidget(self.grid)

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.big = ScaledImage(160)
        self.big.setStyleSheet(f"background:{COLORS['panel']};")
        rl.addWidget(self.big, 1)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rl.addWidget(self.info)

        s = Section("Filter used", key="library:filter")
        self.tag_box = QtWidgets.QComboBox()
        for k, v in LB.FILTERS.items():
            self.tag_box.addItem(v[0], k)
        s.row(self.tag_box, button("Tag selected", self.tag_selected), None)
        s.row(hint("Select a run of photos (Shift+click) and tag the filter. Develop then opens them with the "
                   "matching RAW white balance and lists that filter's looks first; Clean selected uses it too."))
        rl.addWidget(s)

        s = Section("Rating and label", key="library:rating")
        self.star_btns = []
        stars = QtWidgets.QHBoxLayout()
        for n in range(0, 6):
            b = button("✕" if n == 0 else "★" * n, lambda _=False, n=n: self.rate(n))
            b.setToolTip("No stars (0)" if n == 0 else f"{n} star{'s' if n > 1 else ''} (key {n})")
            stars.addWidget(b)
            self.star_btns.append(b)
        rej = button("Reject", lambda: self.rate(-1), "Darktable's 'rejected' (key R)")
        stars.addWidget(rej)
        stars.addStretch(1)
        w = QtWidgets.QWidget()
        w.setLayout(stars)
        s.row(w)
        self.label_btns = {}
        labs = QtWidgets.QHBoxLayout()
        for i, lab in enumerate(LB.LABELS):
            b = QtWidgets.QPushButton("●")
            b.setCheckable(True)
            b.setFixedWidth(34)
            b.setToolTip(f"{lab.title()} label (F{i + 1})")
            b.setStyleSheet(f"QPushButton {{ color: {LB.LABEL_COLORS[lab]}; font-size: 16px; }}")
            b.clicked.connect(lambda on, lab=lab: self.set_label(lab, on))
            labs.addWidget(b)
            self.label_btns[lab] = b
        labs.addStretch(1)
        w = QtWidgets.QWidget()
        w.setLayout(labs)
        s.row(w)
        s.row(hint("Saved next to each photo as a .xmp sidecar Darktable reads; the photo itself isn't changed."))
        rl.addWidget(s)

        s = Section("Do", key="library:do")
        s.row(button("Open in Develop", self.open_develop), button("Clean selected...", self.clean_selected), None)
        s.row(button("Send to GIMP", self.send_gimp), button("Show in folder", self.show_in_folder), None)
        self.batch_btn = button("Develop selected...", self.batch_dialog,
                                "Give the selected photos a Develop look and save them at full size")
        self.batch_stop_btn = button("Stop", self._batch_stop, "Stop after the photo being developed")
        self.batch_stop_btn.setEnabled(False)
        s.row(self.batch_btn, self.batch_stop_btn, None)
        self.batch_lbl = hint("")
        s.row(self.batch_lbl)
        rl.addWidget(s)

        s = Section("Similar photos", key="library:similar", open_=False)
        self.sim_box = QtWidgets.QComboBox()
        self.sim_box.addItems(list(LB.SIMILARITY))
        self.sim_box.setCurrentText(core.load_state().get("library_similar", "Similar (bursts, retakes)"))
        self.sim_box.activated.connect(lambda _=0: core.save_state({"library_similar": self.sim_box.currentText()}))
        self.sim_btn = button("Find", self.find_similar,
                              "Group photos in this folder (and subfolders, if ticked) that look alike - bursts, "
                              "retakes and copies - and mark the sharpest of each group")
        s.row(self.sim_box, self.sim_btn, None)
        self.sim_keep_btn = button("Reject all but the sharpest", self.reject_similar,
                                   "Rate every photo in each group 'rejected' except the sharpest (or, if you've "
                                   "selected one in a group, the one you chose). Nothing is deleted; R/0 undoes it.")
        self.sim_keep_btn.setEnabled(False)
        s.row(self.sim_keep_btn, None)
        self.sim_lbl = hint("Finds bursts and near-duplicates and picks the sharpest of each set. Nothing is "
                            "deleted or moved.")
        s.row(self.sim_lbl)
        rl.addWidget(s)
        rl.addStretch(1)
        split.addWidget(scrolled(right))   # the panel scrolls when the window is short
        split.setStretchFactor(1, 1)
        st = core.load_state()
        split.setSizes(st.get("library_split", [240, 760, 380]))
        split.splitterMoved.connect(lambda *_: core.save_state({"library_split": split.sizes()}))
        lay.addWidget(split, 1)

        keys = [(Qt.Key_0 + n, lambda n=n: self.rate(n)) for n in range(6)] + [(Qt.Key_R, lambda: self.rate(-1))]
        keys += [(Qt.Key_F1 + i, lambda lab=lab: self.toggle_label(lab)) for i, lab in enumerate(LB.LABELS)]
        for key, fn in keys:
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)

    def busy_tasks(self):
        out = []
        if self.importing:
            out.append((f"Copying {self.importing} photos from the memory card (Library tab)", True))
        if self.batch_left:
            out.append((f"Developing {self.batch_left} more photos (Library tab, Develop selected)", True))
        return out

    # ================================================================ folders
    def _default_root(self):
        s = core.load_settings()
        p = Path(s.get("input") or "")
        for cand in (p.parent.parent, p.parent, p):
            if str(cand) not in ("", ".") and cand.is_dir():
                return str(cand)
        return str(Path.home() / "Pictures")

    def _restore(self):
        st = core.load_state()
        root = st.get("library_root") or self._default_root()
        self.set_root(root)
        last = st.get("library_folder")
        if last and Path(last).is_dir():
            self.open_folder(last)

    def _browse_root(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Library folder", self.root_edit.text())
        if d:
            self.set_root(d)

    def _set_root_from_edit(self):
        if Path(self.root_edit.text()).is_dir():
            self.set_root(self.root_edit.text())

    def set_root(self, root):
        self.root_edit.setText(str(root))
        ix = self.fs.setRootPath(str(root))
        self.tree.setRootIndex(ix)
        core.save_state({"library_root": str(root)})

    def _new_fs_model(self):
        """A fresh folder model for the tree (the old one's cache can miss folders
        made by a copy from a card, especially on Windows and network drives)."""
        old = self.fs
        self.fs = QtWidgets.QFileSystemModel(self)
        self.fs.setFilter(QtCore.QDir.AllDirs | QtCore.QDir.NoDotAndDotDot)
        self.tree.setModel(self.fs)
        for c in (1, 2, 3):
            self.tree.hideColumn(c)
        if old is not None:
            old.deleteLater()

    def _expanded_folders(self):
        """Paths of the folders open in the tree now, so a refresh can open them again."""
        out, todo = [], [self.tree.rootIndex()]
        while todo:
            ix = todo.pop()
            for r in range(self.fs.rowCount(ix)):
                ch = self.fs.index(r, 0, ix)
                if self.tree.isExpanded(ch):
                    out.append(self.fs.filePath(ch))
                    todo.append(ch)
        return out

    def refresh_folders(self, select=None):
        """Re-read the folder tree from disk (new folders appear, deleted ones go),
        keep the open folders open and show `select` (or the current folder)."""
        expanded = self._expanded_folders() if self.fs is not None else []
        root = self.root_edit.text().strip()
        self._new_fs_model()
        if root:
            self.tree.setRootIndex(self.fs.setRootPath(root))
        for f in expanded:
            if Path(f).is_dir():
                self._reveal(f, expand=True)
        target = select or self.folder
        if target and Path(target).is_dir():
            self._reveal(target)

    def _reveal(self, folder, expand=False):
        ix = self.fs.index(str(folder))
        if not ix.isValid():
            return False
        p = ix.parent()
        while p.isValid():
            self.tree.expand(p)
            p = p.parent()
        if expand:
            self.tree.expand(ix)
        else:
            self.tree.setCurrentIndex(ix)
            self.tree.scrollTo(ix)
        return True

    def _inside_root(self, folder):
        try:
            Path(folder).resolve().relative_to(Path(self.root_edit.text()).resolve())
            return True
        except (ValueError, OSError):
            return False

    def open_folder(self, folder):
        if self.folder is not None and Path(folder) != self.folder and self.sim:
            self.sim, self.sim_groups = {}, []
            self.sim_keep_btn.setEnabled(False)
            self.sim_lbl.setText("Finds bursts and near-duplicates and picks the sharpest of each set. Nothing "
                                 "is deleted or moved.")
            if self.show_box.currentText().startswith("Similar photos"):
                self.show_box.setCurrentIndex(0)
        self.folder = Path(folder)
        core.save_state({"library_folder": str(folder)})
        self._reveal(folder)
        self.load_folder()

    def load_folder(self):
        """Read the folder's photos and everything known about them - in the
        background (fingerprints, sidecars and blur status take a moment for
        big folders); the grid fills in when it's done."""
        if not self.folder:
            return
        self.load_token = getattr(self, "load_token", 0) + 1
        token, folder = self.load_token, self.folder
        subs, pairs = self.sub_chk.isChecked(), self.pair_chk.isChecked()
        out_root = core.load_settings().get("output") or ""
        self.count_lbl.setText(f"Reading {folder.name}...")

        def work():
            try:
                entries = self._read_entries(folder, subs, pairs, out_root, token)
                if entries is not None:
                    self.bridge.message.emit("entries", (token, entries))
            except Exception as e:
                core.alog(f"Library: couldn't read {folder}: {e}", "error", exc=True)
                self.bridge.message.emit("status", f"Couldn't read {folder}: {e}")
        threading.Thread(target=work, daemon=True, name="library-load").start()

    def _read_entries(self, folder, subs, pairs, out_root, token):
        folders = [folder]
        if subs:
            try:
                folders += sorted(p for p in folder.rglob("*") if p.is_dir())
            except OSError:
                pass
        svc = core.focus_service()
        with svc.lock:
            recs = {os.path.normcase(r["src"]): dict(r) for r in svc.store.records()}
        edited = self._edited_stems(out_root)
        remembered = DS.all_paths()
        entries = []
        for fo in folders:
            if token != self.load_token:
                return None                               # another folder was picked meanwhile
            files = LB.list_media(fo)
            if not files:
                continue
            cleaned = LB.cleaned_index(fo, out_root)
            groups = LB.pair_up(files) if pairs else [(f, None) for f in files]
            for main, twin in groups:
                rec = recs.get(os.path.normcase(str(main)))
                status = None
                if rec:
                    status, _ = svc.status(rec)
                outs = LB.cleaned_outputs_of(main, cleaned) + (LB.cleaned_outputs_of(twin, cleaned) if twin else [])
                rating, labels = LB.read_sidecar(main)
                entries.append({"path": main, "twin": twin, "rec": rec, "status": status, "outputs": outs,
                                "edited": sorted(edited.get(main.stem.lower(), [])), "rating": rating,
                                "labels": labels, "tag": LB.tags().get(main),
                                # Develop settings may be on the photo, its JPEG twin or a cleaned copy
                                "dev": any(os.path.normcase(os.path.abspath(str(f))) in remembered
                                           for f in [main, twin, *outs] if f)})
        return entries

    def _edited_stems(self, out_root):
        """{stem: [developed / GIMP files]} from the output folder's Color and GIMP folders."""
        cache = getattr(self, "_edited_cache", None)
        if cache and cache[0] == out_root:
            return cache[1]
        out = {}
        if out_root:
            for sub in ("Color", "GIMP"):
                d = Path(out_root) / sub
                try:
                    for f in d.iterdir():
                        if f.is_file():               # "DSC_0099_Aerochrome.tif" -> dsc_0099, dsc_0099_aerochrome
                            parts = f.stem.lower().split("_")
                            for i in range(1, len(parts) + 1):
                                out.setdefault("_".join(parts[:i]), []).append(f)
                except OSError:
                    continue
        self._edited_cache = (out_root, out)
        return out

    # ================================================================ view
    def _belongs(self, e):
        show = self.show_box.currentText()
        if show.startswith("Filter: "):
            lab = show[8:]
            return LB.FILTERS.get(e["tag"], ("",))[0] == lab
        return {
            "Not tagged": not e["tag"],
            "Not cleaned yet": not e["outputs"],
            "Cleaned": bool(e["outputs"]),
            "Flagged as blurry": e["status"] in F.FLAGGED,
            "Developed or edited": bool(e["edited"]) or bool(e.get("dev")),
            "Rated 1+ stars": e["rating"] >= 1,
            "Rated 3+ stars": e["rating"] >= 3,
            "Rejected": e["rating"] < 0,
            "Colour label set": bool(e["labels"]),
            "Similar photos (last search)": str(e["path"]) in self.sim,
        }.get(show, True)

    def refresh(self):
        sel = {str(e["path"]) for e in self._selected()}
        self.view = [e for e in getattr(self, "entries", []) if self._belongs(e)]
        if self.show_box.currentText().startswith("Similar photos"):
            self.view.sort(key=lambda e: (self.sim[str(e["path"])][0], not self.sim[str(e["path"])][1]))
        g = self.grid
        g.blockSignals(True)
        g.clear()
        self.items = {}
        ph = self.thumbs.placeholder()
        for i, e in enumerate(self.view):
            it = QtWidgets.QListWidgetItem(self.thumbs.get(str(e["path"]), ph), "")
            it.setData(Qt.UserRole, i)              # index into self.view (Qt would copy a dict)
            self._look(it, e)
            g.addItem(it)
            self.items[str(e["path"])] = it
            if str(e["path"]) in sel:
                it.setSelected(True)
        g.blockSignals(False)
        n = len(getattr(self, "entries", []))
        cleaned = sum(1 for e in self.entries if e["outputs"]) if n else 0
        tagged = sum(1 for e in self.entries if e["tag"]) if n else 0
        self.count_lbl.setText(f"{len(self.view)} shown  |  {n} photos: {cleaned} cleaned, {tagged} tagged")
        self.want_timer.start()
        self._show_selected()

    def _look(self, it, e):
        name = e["path"].name + (" +JPG" if e["twin"] else "")
        bits = []
        if e["tag"]:
            bits.append(e["tag"].upper() if e["tag"] in ("uv", "vis") else e["tag"])
        if e["rating"] > 0:
            bits.append("★" * e["rating"])
        elif e["rating"] < 0:
            bits.append("rejected")
        if e["labels"]:
            bits.append("●" * len(e["labels"]))
        st = []
        if Path(e["path"]).suffix.lower() in H.VIDEO_EXTS:
            st.append("video")
        if e["outputs"]:
            st.append("cleaned")
        if e["status"] in F.FLAGGED:
            st.append(RU.STATUS_TEXT.get(e["status"], e["status"]).lower())
        if e["edited"] or e.get("dev"):
            st.append("edited")
        if str(e["path"]) in self.sim:
            gi, best = self.sim[str(e["path"])]
            st.insert(0, f"set {gi + 1}" + (" sharpest" if best else ""))
        it.setText(f"{name}\n{'  '.join(bits) or ' '}  {', '.join(st)}")
        color = COLORS["fg"]
        if e["rating"] < 0:
            color = COLORS["muted"]
        elif e["status"] in F.FLAGGED:
            color = RU.STATUS_COLOR.get(e["status"], color)
        elif e["labels"]:
            color = LB.LABEL_COLORS[e["labels"][0]]
        it.setForeground(QtGui.QColor(color))
        tip = [str(e["path"])]
        if e["twin"]:
            tip.append(f"with {e['twin'].name}")
        tip += [f"cleaned: {o.name}" for o in e["outputs"][:4]] + [f"edited: {o.name}" for o in e["edited"][:4]]
        it.setToolTip("\n".join(tip))

    def _entry(self, it):
        return self.view[it.data(Qt.UserRole)]

    def _selected(self):
        if not hasattr(self, "grid"):
            return []
        items = sorted(self.grid.selectedItems(), key=lambda it: it.data(Qt.UserRole))
        cur = self.grid.currentItem()
        if cur is not None and cur in items:          # the clicked one last (shown in the panel)
            items.remove(cur)
            items.append(cur)
        return [self._entry(it) for it in items]

    def _all_files(self, entries):
        out = []
        for e in entries:
            out.append(e["path"])
            if e["twin"]:
                out.append(e["twin"])
        return out

    def _show_selected(self):
        sel = self._selected()
        if not sel:
            self.info.setText("Select photos. Keys: 0-5 stars, R reject, F1-F5 colour labels, double-click opens "
                              "in Develop.")
            self.big.clear()
            return
        e = sel[-1]
        rec = e["rec"] or {}
        if not rec.get("taken"):
            ex = self._exif.get(str(e["path"]))
            if ex is None:
                threading.Thread(target=self._read_exif, args=(e["path"],), daemon=True).start()
            else:
                rec = dict(rec, **ex)
        lines = [f"<b>{e['path'].name}</b>" + (f" + {e['twin'].name}" if e["twin"] else "") +
                 (f"  ({len(sel)} selected)" if len(sel) > 1 else "")]
        if rec.get("taken"):
            lines.append(str(rec["taken"]))
        ex = RU.exif_text(rec)
        if ex:
            lines.append(ex)
        lines.append(f"Filter: {LB.FILTERS.get(e['tag'], ('Not tagged',))[0]}")
        if e["status"]:
            lines.append(f"Blur check: {RU.STATUS_TEXT.get(e['status'], e['status'])}"
                         + (f" - {RU.DECISION_TEXT[rec['decision']]}" if rec.get("decision") in RU.DECISION_TEXT else ""))
        else:
            lines.append("Blur check: not checked yet")
        lines.append(f"Cleaned copies: {', '.join(o.name for o in e['outputs'])}" if e["outputs"]
                     else "Not cleaned yet")
        if e.get("dev"):
            lines.append("Develop settings: " + DS.describe(DS.get(e["path"])))
        if e["edited"]:
            lines.append("Developed/edited: " + ", ".join(o.name for o in e["edited"][:5]))
        self.info.setText("<br>".join(lines))
        i = self.tag_box.findData(e["tag"])
        self.tag_box.setCurrentIndex(max(0, i))
        for lab, b in self.label_btns.items():
            b.setChecked(lab in e["labels"])
        icon = self.thumbs.get(str(e["path"]))
        self._big_for = str(e["path"])
        threading.Thread(target=self._load_big, args=(e["path"],), daemon=True).start()
        if icon is not None:
            self.big.set_image(icon.pixmap(TW, TH))

    def _read_exif(self, path):
        try:
            ex = F.exif_info(path)
        except Exception:
            ex = {}
        self.bridge.message.emit("exif", (str(path), ex))

    def _load_big(self, path):
        try:
            rgb = RU.load_rgb(path, 700)
            self.bridge.message.emit("big", (str(path), np_to_qimage(rgb)))
        except Exception:
            pass

    # ================================================================ thumbnails
    def eventFilter(self, obj, ev):
        if obj is self.grid.viewport() and ev.type() == QtCore.QEvent.Resize:
            self.want_timer.start()
        return super().eventFilter(obj, ev)

    def _want_visible(self):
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
        for row in sorted(rows, reverse=True):
            p = str(self._entry(g.item(row))["path"])
            if p in self.thumbs:
                self.thumbs.touch(p)
                continue
            if p in self.wanted:
                continue
            self.wanted.add(p)
            self.thumb_q.put(p)

    def _cache_path(self, src):
        """Same cache as the Review tab (same key), so thumbnails are made once."""
        if self.thumb_dir is None:
            return None
        try:
            st = os.stat(src)
        except OSError:
            return None
        key = f"{os.path.normcase(os.path.abspath(src))}|{st.st_size}|{int(st.st_mtime)}|{TW}x{TH}|upright"
        return self.thumb_dir / (hashlib.md5(key.encode("utf-8")).hexdigest() + ".jpg")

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
                            except Exception:
                                pass
                self.bridge.message.emit("thumb", (src, np_to_qimage(rgb)))
            except Exception as e:
                core.alog(f"Library: thumbnail failed for {src}: {e}", "warning")
            finally:
                self.wanted.discard(src)

    def _on_message(self, kind, payload):
        if kind == "thumb":
            src, img = payload
            icon = QtGui.QIcon(QtGui.QPixmap.fromImage(img))
            for gone in self.thumbs.put(src, icon):
                old = self.items.get(gone)
                if old is not None:
                    old.setIcon(self.thumbs.placeholder())
            it = self.items.get(src)
            if it is not None:
                it.setIcon(icon)
        elif kind == "big":
            src, img = payload
            if src == getattr(self, "_big_for", None):
                pm = QtGui.QPixmap.fromImage(img)
                self.big.set_image(pm)
        elif kind == "status":
            self.status.emit(payload)
        elif kind == "entries":
            token, entries = payload
            if token == getattr(self, "load_token", 0):
                self.entries = entries
                self.refresh()
        elif kind == "exif":
            path, ex = payload
            self._exif[path] = ex
            sel = self._selected()
            if sel and str(sel[-1]["path"]) == path:
                self._show_selected()
        elif kind == "import_plan":
            self._import_planned(*payload)
        elif kind == "import_done":
            self.importing = 0
            self._import_done(*payload)
        elif kind == "batch_progress":
            i, n, src, err, left = payload
            self.batch_left = left
            self.batch_lbl.setText(f"Developing {i} of {n}: {Path(src).name}" + (f" - failed: {err}" if err else ""))
            self.status.emit(f"Develop selected: {i} of {n} done")
        elif kind == "batch_done":
            self._batch_done(*payload)
        elif kind == "sim_progress":
            i, n = payload
            self.sim_lbl.setText(f"Looking at photo {i} of {n}...")
        elif kind == "sim_done":
            self._similar_done(*payload)
        elif kind == "import_failed":
            self.importing = 0
            err, done = payload if isinstance(payload, tuple) else (payload, [])
            self._after_import(sorted({Path(p).parent for p in done}))
            self.status.emit(f"Import stopped: {err}" + (f" ({len(done)} photos were copied first)" if done else ""))

    # ================================================================ tags, ratings, labels
    def _update_items(self, entries):
        for e in entries:
            it = self.items.get(str(e["path"]))
            if it is not None:
                self._look(it, e)
        self._show_selected()

    def tag_selected(self):
        self.set_tag(self.tag_box.currentData())

    def _grid_menu(self, pos):
        """Right-click on the photos: set the filter tag of the whole selection."""
        it = self.grid.itemAt(pos)
        if it is not None and not it.isSelected():          # right-click outside the selection: just that one
            self.grid.setCurrentItem(it)
            self.grid.clearSelection()
            it.setSelected(True)
        sel = self._selected()
        if not sel:
            return
        n = len(sel)
        same = {e.get("tag") or "" for e in sel}
        menu = QtWidgets.QMenu(self)
        head = menu.addAction(f"Filter for {n} photo{'s' if n != 1 else ''}:" if n > 1 else "Filter:")
        head.setEnabled(False)
        grp = QtGui.QActionGroup(menu)
        for k, v in LB.FILTERS.items():
            a = menu.addAction(v[0])
            a.setCheckable(True)
            a.setChecked(len(same) == 1 and k in same)
            grp.addAction(a)
            a.triggered.connect(lambda _=False, k=k: self.set_tag(k))
        if len(same) > 1:
            menu.addSeparator()
            note = menu.addAction("(the selection has mixed filters)")
            note.setEnabled(False)
        self._menu = menu                                      # kept for the self-test
        menu.popup(self.grid.viewport().mapToGlobal(pos))

    def set_tag(self, tag):
        """Set the filter tag (and so the RAW white balance) of every selected photo."""
        sel = self._selected()
        if not sel:
            return
        tag = tag or ""
        LB.tags().set(self._all_files(sel), tag)
        for e in sel:
            e["tag"] = tag
        self._update_items(sel)
        core.alog(f"Library: tagged {len(sel)} photos as {tag or 'untagged'}")
        self.status.emit(f"Tagged {len(sel)} photo{'s' if len(sel) != 1 else ''}: {LB.FILTERS[tag][0]}.")

    def rate(self, n):
        sel = self._selected()
        if not sel:
            return
        for e in sel:
            for f in [e["path"]] + ([e["twin"]] if e["twin"] else []):
                try:
                    LB.write_sidecar(f, rating=n)
                except OSError as ex:
                    self.status.emit(f"Can't write the sidecar for {f.name}: {ex}")
                    return
            e["rating"] = n
        self._update_items(sel)

    def set_label(self, lab, on):
        sel = self._selected()
        for e in sel:
            labs = [x for x in e["labels"] if x != lab] + ([lab] if on else [])
            labs = [x for x in LB.LABELS if x in labs]
            for f in [e["path"]] + ([e["twin"]] if e["twin"] else []):
                LB.write_sidecar(f, labels=labs)
            e["labels"] = labs
        self._update_items(sel)

    def toggle_label(self, lab):
        sel = self._selected()
        if sel:
            self.set_label(lab, lab not in sel[-1]["labels"])

    # ================================================================ similar photos
    def find_similar(self):
        entries = [e for e in getattr(self, "entries", []) if Path(e["path"]).suffix.lower() not in H.VIDEO_EXTS]
        if self.sim_busy or len(entries) < 2:
            if len(entries) < 2:
                self.sim_lbl.setText("Open a folder with at least two photos first.")
            return
        self.sim_busy = True
        self.sim_btn.setEnabled(False)
        strict = self.sim_box.currentText()
        byname = {str(e["path"]): e for e in entries}
        sigs = self._sigs

        def key(p):
            try:
                st = os.stat(p)
                return f"{p}|{st.st_size}|{int(st.st_mtime)}"
            except OSError:
                return p

        def work():
            t0 = time.time()
            try:
                keyed = {key(p): p for p in byname}
                groups = LB.similar_groups(list(keyed), lambda k: RU.load_rgb(keyed[k], LB.SIM_SIDE), strict,
                                           progress=lambda i, n: self.bridge.message.emit("sim_progress", (i, n))
                                           if i % 10 == 0 or i == n else None, sigs=sigs)
                for g in groups:
                    for d in g:
                        d["path"] = keyed[d["path"]]
                self.bridge.message.emit("sim_done", (groups, len(byname), time.time() - t0, ""))
            except Exception as ex:
                self.bridge.message.emit("sim_done", ([], len(byname), time.time() - t0, str(ex)))

        threading.Thread(target=work, daemon=True, name="library-similar").start()

    def _similar_done(self, groups, n, secs, err):
        self.sim_busy = False
        self.sim_btn.setEnabled(True)
        if err:
            self.sim_lbl.setText(f"Couldn't finish: {err}")
            return
        self.sim_groups = groups
        self.sim = {str(d["path"]): (gi, d["best"]) for gi, g in enumerate(groups) for d in g}
        extra = sum(len(g) - 1 for g in groups)
        self.sim_keep_btn.setEnabled(bool(groups))
        if groups:
            self.sim_lbl.setText(f"{len(groups)} set{'s' if len(groups) != 1 else ''} of similar photos among {n} "
                                 f"({extra} could go), {secs:.0f} s. Shown grouped, sharpest first; pick a "
                                 f"different keeper by selecting it before 'Reject all but...'.")
            self.show_box.setCurrentText("Similar photos (last search)")
        else:
            self.sim_lbl.setText(f"No similar photos among {n} ({secs:.0f} s).")
        core.alog(f"Library: similar-photo search found {len(groups)} sets in {n} photos")
        self.refresh()

    def reject_similar(self):
        if not self.sim_groups:
            return
        chosen = {str(e["path"]) for e in self._selected()}
        byname = {str(e["path"]): e for e in getattr(self, "entries", [])}
        losers = []
        for g in self.sim_groups:
            names = [str(d["path"]) for d in g]
            picked = [p for p in names if p in chosen]
            keep = set(picked) if picked else {names[0]}
            losers += [byname[p] for p in names if p not in keep and p in byname and byname[p]["rating"] >= 0]
        if not losers:
            self.sim_lbl.setText("Nothing to reject - the others are already rejected.")
            return
        ans = QtWidgets.QMessageBox.question(
            self, "Reject similar photos",
            f"Rate {len(losers)} photo{'s' if len(losers) != 1 else ''} 'rejected', keeping one per set?\n\n"
            "Nothing is deleted or moved: it's a rating in the .xmp sidecar (Darktable reads it too), and "
            "the 0 key or the Rejected filter brings them back.")
        if ans != QtWidgets.QMessageBox.Yes:
            return
        failed = 0
        for e in losers:
            for f in [e["path"]] + ([e["twin"]] if e["twin"] else []):
                try:
                    LB.write_sidecar(f, rating=-1)
                except OSError:
                    failed += 1
            e["rating"] = -1
        self._update_items(losers)
        self.sim_lbl.setText(f"Rejected {len(losers)} photos, kept one per set."
                             + (f" {failed} sidecars couldn't be written." if failed else ""))
        core.alog(f"Library: rejected {len(losers)} similar photos")

    # ================================================================ hand-offs
    def open_develop(self):
        sel = self._selected()
        if sel:
            self.openInDevelop.emit(str(sel[-1]["path"]))

    def show_in_folder(self):
        sel = self._selected()
        if not sel:
            return
        p = sel[-1]["path"]
        if os.name == "nt":
            import subprocess
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            from .settings_tab import open_folder
            open_folder(p.parent)

    def send_gimp(self):
        sel = self._selected()
        files = []
        for e in sel:
            tifs = [o for o in e["edited"] + e["outputs"] if o.suffix.lower() in (".tif", ".tiff", ".png", ".jpg")]
            files.append(str(tifs[0] if tifs else e["path"]))
        if files:
            self.sendToGimp.emit(files)

    def clean_selected(self):
        """Queue the selected photos for cleaning, one set per filter tag so each
        gets the RAW white balance for its filter."""
        sel = self._selected()
        if not sel:
            return
        clean = self.main.clean
        base = clean.settings()
        if not base.get("output"):
            QtWidgets.QMessageBox.information(self, "Clean", "Set the output folder in the Clean tab first.")
            return
        n_cleaned = sum(1 for e in sel if e["outputs"])
        has_raw = any(H.is_raw(Path(f)) for e in sel for f in [e["path"]] + ([e["twin"]] if e["twin"] else []))
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Clean selected")
        lay = QtWidgets.QVBoxLayout(d)
        info = QtWidgets.QLabel()
        info.setWordWrap(True)
        lay.addWidget(info)
        raw_only = QtWidgets.QCheckBox("RAW files only (skip the JPEG of RAW+JPEG pairs and other JPEGs)")
        raw_only.setToolTip("A filter's white balance only changes RAW files; JPEGs would come out the same")
        raw_only.setVisible(has_raw)
        again = QtWidgets.QCheckBox(f"Clean again the {n_cleaned} already cleaned - replaces their cleaned copies "
                                    "(originals are never touched)")
        again.setVisible(n_cleaned > 0)
        again.setChecked(not base.get("skip_existing"))
        lay.addWidget(raw_only)
        lay.addWidget(again)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Add to queue")
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)

        def groups_now():
            groups = {}
            for e in sel:
                files = [e["path"]] + ([e["twin"]] if e["twin"] else [])
                if raw_only.isChecked():
                    files = [f for f in files if H.is_raw(Path(f))]
                if files:
                    groups.setdefault(e["tag"], []).extend(str(f) for f in files)
            return groups

        def describe():
            lines = []
            for tag, files in groups_now().items():
                wb = LB.FILTERS.get(tag, ("", None))[1] or base.get("raw_wb")
                lines.append(f"{len(files)} files ({LB.FILTERS.get(tag, ('Not tagged',))[0]}) - RAW white balance: {wb}")
            info.setText("Add to the Clean queue:\n\n" + ("\n".join(lines) or "(nothing)") +
                         f"\n\nOutput: {base.get('output')}\nOther settings as in the Clean tab.")
        raw_only.toggled.connect(describe)
        describe()
        if d.exec() != QtWidgets.QDialog.Accepted:
            return
        groups = groups_now()
        if not groups:
            return
        for tag, files in groups.items():
            s = dict(base)
            wb = LB.FILTERS.get(tag, ("", None))[1]
            if wb:
                s["raw_wb"] = wb
            if n_cleaned:
                s["skip_existing"] = not again.isChecked()
            job = core.make_job(s, files)
            clean.runner.add_job(job)
        clean.refresh_queue()
        core.alog(f"Library: queued {sum(len(f) for f in groups.values())} files in {len(groups)} sets"
                  f"{' (RAW only)' if raw_only.isChecked() else ''}{' (clean again)' if n_cleaned and again.isChecked() else ''}")
        self.status.emit(f"Added {len(groups)} set{'s' if len(groups) != 1 else ''} to the Clean queue - "
                         "run it from the Clean tab.")

    # ================================================================ batch develop
    def batch_dialog(self, sel=None, mode=None):
        sel = self._selected() if sel is None else sel
        if not sel:
            QtWidgets.QMessageBox.information(self, "Develop selected", "Select some photos first "
                                              "(Ctrl+A selects every photo shown).")
            return
        if self.batch_left:
            QtWidgets.QMessageBox.information(self, "Develop selected", "A batch is already running.")
            return
        dev = self.main.develop
        dev.flush_settings()
        current = dev._snapshot()
        d = BatchDialog(self, len(sel), current, BT.RAW_ENGINES.get(current.get("engine")) == "darktable", mode)
        if d.exec() != QtWidgets.QDialog.Accepted:
            return
        o = d.options()
        core.save_state({"batch_develop": {k: o[k] for k in ("mode", "fmt", "copy_wb", "tag_wb", "skip", "quality",
                                                             "size")}})
        ext = BT.SAVE_FORMATS[o["fmt"]]
        todo, left = BT.plan(sel, current, o["mode"], o["copy_wb"], o["tag_wb"], o["out_dir"], ext, o["skip"],
                             BT.SIZES.get(o["size"], 0))
        msg = [f"{len(todo)} photo{'s' if len(todo) != 1 else ''} will be developed into {o['out_dir']}."]
        if left["exists"]:
            msg.append(f"{left['exists']} already saved with that look - skipped.")
        if left["no_settings"]:
            msg.append(f"{left['no_settings']} have no saved settings of their own - skipped.")
        if not todo:
            QtWidgets.QMessageBox.information(self, "Develop selected", "\n".join(msg))
            return
        looks = sorted({BT.look_slug(s) for _, s, _ in todo})
        msg.append("Looks: " + ", ".join(looks[:6]) + (" ..." if len(looks) > 6 else ""))
        if any(BT.RAW_ENGINES.get(s.get("engine")) == "darktable" for _, s, _ in todo):
            msg.append("Some RAW files use Darktable: about 8 s each"
                       + (f", {o['workers']} at a time." if o["workers"] > 1 else "."))
        msg.append("Original photos are never changed.")
        if QtWidgets.QMessageBox.question(self, "Develop selected", "\n\n".join(msg)) != QtWidgets.QMessageBox.Yes:
            return
        mp = core.load_settings().get("map")
        mp = mp if mp and Path(mp).is_file() else None
        dt = dev.darktable() if any(BT.RAW_ENGINES.get(s.get("engine")) == "darktable" for _, s, _ in todo) else None
        self.batch_stop.clear()
        self.batch_left = len(todo)
        self.batch_btn.setEnabled(False)
        self.batch_stop_btn.setEnabled(True)
        self._batch_out = o["out_dir"]
        core.alog(f"Batch develop: {len(todo)} photos -> {o['out_dir']} ({o['mode']}, {o['fmt']})")
        n = len(todo)

        def work():
            done, failed = BT.develop_many(
                todo, mp, dt, self.batch_stop,
                lambda i, n_, src, err: self.bridge.message.emit("batch_progress", (i, n_, str(src), err, n_ - i)),
                workers=o["workers"], quality=o["quality"], long_edge=BT.SIZES.get(o["size"], 0))
            self.bridge.message.emit("batch_done", (done, failed, n))
        threading.Thread(target=work, daemon=True, name="batch-develop").start()

    def _batch_stop(self):
        self.batch_stop.set()
        self.batch_stop_btn.setEnabled(False)
        self.batch_lbl.setText("Stopping after the photo being developed...")

    def _batch_done(self, done, failed, n):
        self.batch_left = 0
        self.batch_btn.setEnabled(True)
        self.batch_stop_btn.setEnabled(False)
        stopped = len(done) + len(failed) < n
        text = f"Developed {len(done)} of {n} photos" + (" (stopped)" if stopped else "") + \
            (f", {len(failed)} failed - see the log" if failed else "") + "."
        self.batch_lbl.setText(text + f" Saved in {getattr(self, '_batch_out', '')}")
        self.status.emit(text)
        core.alog(f"Batch develop: {text}")
        if done:
            self.load_folder()                    # show the new 'edited' marks

    # ================================================================ card import
    def import_dialog(self):
        cards = LB.card_folders()
        dest = core.load_state().get("import_dest") or str(Path(self._default_root()) / "Unprocessed")
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Import from memory card")
        d.resize(620, 480)
        lay = QtWidgets.QVBoxLayout(d)
        lay.addWidget(QtWidgets.QLabel("Camera folders found on cards (tick the ones to import):"))
        lst = QtWidgets.QListWidget()
        for c in cards:
            try:
                n = sum(1 for f in c.iterdir() if f.suffix.lower() in LB.PHOTO_EXTS)
            except OSError:
                n = 0
            it = QtWidgets.QListWidgetItem(f"{c}   ({n} photos)")
            it.setData(Qt.UserRole, str(c))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if n else Qt.Unchecked)
            lst.addItem(it)
        if not cards:
            lst.addItem("No memory card with a DCIM folder found - insert the card and try again, "
                        "or add a folder below.")
        lay.addWidget(lst, 1)
        lay.addWidget(button("Add another folder...", lambda: self._add_import_folder(lst)))
        dest_edit = QtWidgets.QLineEdit(dest)
        lay.addWidget(hbox(QtWidgets.QLabel("Copy into"), dest_edit,
                           button("Browse...", lambda: self._pick_dir(dest_edit))))
        tag_box = QtWidgets.QComboBox()
        for k, v in LB.FILTERS.items():
            tag_box.addItem(v[0], k)
        lay.addWidget(hbox(QtWidgets.QLabel("Tag the new photos as"), tag_box, None))
        queue_chk = QtWidgets.QCheckBox("Then add the new photos to the Clean queue")
        queue_chk.setChecked(True)
        lay.addWidget(queue_chk)
        lay.addWidget(hint("Photos keep their camera folder (e.g. 123NCD90). A photo already in your folders "
                           "(same size and content, whatever its name) is skipped. Nothing on the card is "
                           "changed or deleted."))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Check for new photos")
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        lay.addWidget(bb)
        if d.exec() != QtWidgets.QDialog.Accepted:
            return
        srcs = [lst.item(i).data(Qt.UserRole) for i in range(lst.count())
                if lst.item(i).data(Qt.UserRole) and lst.item(i).checkState() == Qt.Checked]
        dest = dest_edit.text().strip()
        if not srcs or not dest:
            return
        core.save_state({"import_dest": dest})
        self._import_opts = (dest, tag_box.currentData(), queue_chk.isChecked())
        self.status.emit("Looking for new photos on the card...")

        def work():
            try:
                todo, dup = LB.plan_import(srcs, dest, progress=lambda i, n, name: (i % 20 == 0) and
                                           self.bridge.message.emit("status", f"Comparing {i} of {n} ({name})..."))
                self.bridge.message.emit("import_plan", (todo, dup))
            except Exception as e:
                core.alog(f"Library: import check failed: {e}", "error", exc=True)
                self.bridge.message.emit("status", f"Import check failed: {e}")
        threading.Thread(target=work, daemon=True).start()

    def _add_import_folder(self, lst):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder to import")
        if d:
            it = QtWidgets.QListWidgetItem(d)
            it.setData(Qt.UserRole, d)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            lst.addItem(it)

    def _pick_dir(self, edit):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Copy into", edit.text())
        if d:
            edit.setText(d)

    def _import_planned(self, todo, dup):
        if not todo:
            QtWidgets.QMessageBox.information(self, "Import", f"Nothing new: all {len(dup)} photos are already "
                                                              "in your folders.")
            self.status.emit("Import: nothing new.")
            return
        size = sum(f.stat().st_size for f, _ in todo) / 1e9
        folders = sorted({d.parent.name for _, d in todo})
        if QtWidgets.QMessageBox.question(
                self, "Import", f"Copy {len(todo)} new photo{'s' if len(todo) != 1 else ''} ({size:.1f} GB) into "
                f"{', '.join(folders)}?\n{len(dup)} already in your folders will be skipped.") \
                != QtWidgets.QMessageBox.Yes:
            return
        self.import_stop.clear()
        self.importing = len(todo)

        def work():
            done = []
            try:
                LB.copy_files(todo, progress=lambda i, n, name: self.bridge.message.emit(
                    "status", f"Copying {i + 1} of {n} ({name})..."), stop=self.import_stop, done=done)
                self.bridge.message.emit("import_done", (done, len(dup)))
            except Exception as e:
                core.alog(f"Library: import failed: {e}", "error", exc=True)
                self.bridge.message.emit("import_failed", (str(e), list(done)))
        threading.Thread(target=work, daemon=True).start()

    def _import_done(self, done, ndup):
        dest, tag, queue_it = self._import_opts
        core.alog(f"Library: imported {len(done)} files into {dest} ({ndup} duplicates skipped)")
        if tag:
            LB.tags().set(done, tag)
        msg = f"Imported {len(done)} photo{'s' if len(done) != 1 else ''} ({ndup} already there skipped)."
        if queue_it and done:
            clean = self.main.clean
            s = clean.settings()
            if s.get("output"):
                wb = LB.FILTERS.get(tag, ("", None))[1]
                if wb:
                    s["raw_wb"] = wb
                clean.runner.add_job(core.make_job(s, [str(f) for f in done]))
                clean.refresh_queue()
                msg += " Added to the Clean queue."
            else:
                msg += " (Set the Clean output folder to queue them.)"
        folders = sorted({p.parent for p in done})
        self._after_import(folders)
        self.status.emit(msg)

    def _after_import(self, folders):
        """Show the folders the import made or added to: re-read the tree from disk
        and open the first one (also after an import that stopped part-way)."""
        if folders and not self._inside_root(folders[0]):
            # imported outside the library folder: show the import folder's parent instead
            dest = Path(getattr(self, "_import_opts", (folders[0].parent,))[0])
            self.set_root(dest.parent if dest.parent != dest else dest)
        self.refresh_folders(select=folders[0] if folders else None)
        if folders:
            self.open_folder(folders[0])
        elif self.folder:
            self.load_folder()


class BatchDialog(QtWidgets.QDialog):
    """Options for Develop selected."""

    def __init__(self, parent, n, current, dt_used=False, mode=None):
        super().__init__(parent)
        self.setWindowTitle("Develop selected")
        st = core.load_state().get("batch_develop") or {}
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel(f"<b>{n} photo{'s' if n != 1 else ''} selected.</b>"))
        look = current.get("look") or "Original (no changes)"
        lay.addWidget(hint(f"Current Develop settings: <b>{look}</b>" +
                           (f" + action '{current.get('action_label')}'" if current.get("steps") else "") +
                           f", RAW: {current.get('engine')}. Change them in the Develop tab first if needed."))
        self.mode = {}
        box = QtWidgets.QGroupBox("Settings for each photo")
        bl = QtWidgets.QVBoxLayout(box)
        for key, text in ((BT.OWN_ELSE_CURRENT, "Its own saved settings if it has them, otherwise the current Develop settings"),
                          (BT.CURRENT_ALL, "The current Develop settings for every photo"),
                          (BT.OWN_ONLY, "Only photos with their own saved settings (skip the rest)")):
            r = QtWidgets.QRadioButton(text)
            bl.addWidget(r)
            self.mode[key] = r
        self.mode.get(mode or st.get("mode"), self.mode[BT.OWN_ELSE_CURRENT]).setChecked(True)
        self.tag_wb = QtWidgets.QCheckBox("RAW files: use the white balance of each photo's filter tag")
        self.tag_wb.setChecked(st.get("tag_wb", True))
        self.copy_wb = QtWidgets.QCheckBox("Also copy the current photo's white balance pick and exposure")
        self.copy_wb.setChecked(st.get("copy_wb", False))
        self.copy_wb.setToolTip("Off: each photo keeps neutral white balance and exposure; only the look is applied")
        bl.addWidget(self.tag_wb)
        bl.addWidget(self.copy_wb)
        lay.addWidget(box)
        form = QtWidgets.QFormLayout()
        self.fmt = QtWidgets.QComboBox()
        self.fmt.addItems(list(BT.SAVE_FORMATS))
        self.fmt.setCurrentText(st.get("fmt", "TIFF (16-bit)"))
        form.addRow("Save as", self.fmt)
        self.quality = QtWidgets.QSpinBox()
        self.quality.setRange(50, 100)
        self.quality.setValue(int(st.get("quality", 95)))
        self.quality.setSuffix(" %")
        self.quality.setToolTip("JPEG quality: 95 looks the same as the original; 85 is about half the file size")
        form.addRow("JPEG quality", self.quality)
        self.fmt.currentTextChanged.connect(lambda t: self.quality.setEnabled(t == "JPEG"))
        self.quality.setEnabled(self.fmt.currentText() == "JPEG")
        self.size = QtWidgets.QComboBox()
        self.size.addItems(list(BT.SIZES))
        self.size.setCurrentText(st.get("size", "Full size"))
        form.addRow("Size", self.size)
        self.dt_used = dt_used
        out = core.load_settings().get("output")
        self.out = QtWidgets.QLineEdit(str(Path(out) / "Color") if out else "")
        browse = button("Browse...", self._browse)
        form.addRow("Save in", hbox(self.out, browse))
        lay.addLayout(form)
        self.skip = QtWidgets.QCheckBox("Skip photos already saved with the same look")
        self.skip.setChecked(st.get("skip", True))
        lay.addWidget(self.skip)
        lay.addWidget(hint("Files are named like Develop's Save: DSC_0001_<look>.tif. Originals are never changed."))
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Save developed photos in", self.out.text())
        if d:
            self.out.setText(d)

    def _ok(self):
        if not self.out.text().strip():
            QtWidgets.QMessageBox.information(self, "Develop selected", "Choose a folder to save in.")
            return
        self.accept()

    def options(self):
        return {"mode": next(k for k, r in self.mode.items() if r.isChecked()), "fmt": self.fmt.currentText(),
                "out_dir": self.out.text().strip(), "copy_wb": self.copy_wb.isChecked(),
                "tag_wb": self.tag_wb.isChecked(), "skip": self.skip.isChecked(), "quality": self.quality.value(),
                "size": self.size.currentText(),
                # Darktable is a separate program: two at once keep the cores busy; Unveil's own
                # engine already uses every core for one photo
                "workers": 2 if self.dt_used else 1}
