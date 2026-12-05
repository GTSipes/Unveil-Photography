"""Develop tab: open a photo, colour it (filter looks, white balance, channel
swap/mixer, Photoshop actions, tone, colour ranges, effects) with a live
full-resolution preview, and save the result. All image work is in ir_color.py,
shared with the old Color tab, so a look renders the same in both programs.

RAW photos can be developed by Unveil itself (fast) or by Darktable
(darktable-cli, no window): Unveil hands it a hot-pixel-cleaned DNG and Darktable
does exposure and highlight recovery at the raw stage; the colouring then runs
on its 16-bit result. See darktable.py."""
from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore, QtWidgets

from . import core
from . import darktable as DT
from . import develop_store as DS
from . import library as LB
from . import video as V
from .core import C, F, H
from .widgets import (Section, SliderRow, Bridge, PhotoCanvas, accent, button, hbox, hint,
                      np_to_qimage, scroll_panel)

Qt = QtCore.Qt

SWAPS = [("Red <> Blue", C.SWAP_RB), ("Red <> Green", [[0, 100, 0], [100, 0, 0], [0, 0, 100]]),
         ("Green <> Blue", [[100, 0, 0], [0, 0, 100], [0, 100, 0]]),
         ("R>G>B>R", [[0, 100, 0], [0, 0, 100], [100, 0, 0]]),
         ("R>B>G>R", [[0, 0, 100], [100, 0, 0], [0, 100, 0]]),
         ("No swap", [[100, 0, 0], [0, 100, 0], [0, 0, 100]])]
SAVE_FORMATS = {"TIFF (16-bit)": ".tif", "JPEG": ".jpg", "PNG (16-bit)": ".png"}
PER_PHOTO = ("wb", "temp", "tint", "exposure")          # kept when a look is applied
RAW_ENGINES = {"Unveil (fast)": "unveil", "Darktable": "darktable"}
DT_BASE_EV = 1.0          # Darktable's plain render is ~1 stop darker than Unveil's (measured on D90 NEFs)


def _tiff_orientation(path):
    """EXIF Orientation (1-8) of a raw file, or 1."""
    return F.raw_orientation(path)


def _get(params, key):
    v = params
    for part in key.split("."):
        v = v[int(part)] if isinstance(v, list) else v[part]
    return v


def _set(params, key, x):
    parts = key.split(".")
    v = params
    for part in parts[:-1]:
        v = v[int(part)] if isinstance(v, list) else v[part]
    last = parts[-1]
    if isinstance(v, list):
        v[int(last)] = x
    else:
        v[last] = x


class DevelopTab(QtWidgets.QWidget):
    status = QtCore.Signal(str)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.params = C.default_params()
        self.action_steps, self.action_label = [], ""
        self.atn_actions, self.atn_path = [], ""
        self.src = None
        self.src_info = {}
        self.analysis = None
        self.levels = {}
        self.ctx_cache = (None, None)
        self.ctx_lock = threading.Lock()
        self.loading = False
        self.provisional = False
        self.load_token = 0
        self._pcache = {}
        self.src_ver = 0                 # bumped whenever the photo being shown changes
        self.dt_ev = 0.0                 # exposure Darktable already applied to self.src
        self.family = None               # filter family of the photo (from its Library tag)
        self._dt = None
        self._settings_path = None       # the photo whose settings are being remembered
        self._baseline = None            # its settings as last saved (or as opened)
        self._suspend_autosave = True    # while a different photo is loading
        self._clip_settings = None       # Copy settings / Paste settings
        self._saving = None              # file being written by Save as / Send to GIMP
        self._remember_error = None      # a photo whose edit couldn't be remembered
        self.sliders = {}
        self.bridge = Bridge()
        self.bridge.message.connect(self._on_message)
        self.req = None
        self.req_lock = threading.Lock()
        self.req_event = threading.Event()
        self.closing = False
        self.full_timer = QtCore.QTimer(self)
        self.full_timer.setSingleShot(True)
        self.full_timer.setInterval(200)
        self.full_timer.timeout.connect(lambda: self.request(True))
        self.autosave_timer = QtCore.QTimer(self)
        self.autosave_timer.setSingleShot(True)
        self.autosave_timer.setInterval(1500)
        self.autosave_timer.timeout.connect(self._autosave)
        self._build()
        threading.Thread(target=self._render_loop, daemon=True, name="develop-render").start()
        QtCore.QTimer.singleShot(0, self.restore_state)

    # ================================================================ layout
    def _build(self):
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        split = QtWidgets.QSplitter(Qt.Horizontal)
        self.splitter = split
        lay.addWidget(split, 1)

        # --- left: the photo
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(button("Open photo...", self.open_dialog))
        self.info_lbl = hint("", wrap=False)
        # long names mustn't push the controls panel narrower: the text is cut instead (full text as tooltip)
        self.info_lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.info_lbl.setMinimumWidth(60)
        bar.addWidget(self.info_lbl, 1)
        self.orig_chk = QtWidgets.QCheckBox("Show original")
        self.orig_chk.setToolTip("Hold to compare: the photo before any colouring (also: hold the \\ key)")
        self.orig_chk.toggled.connect(lambda _: self.request(True))
        bar.addWidget(self.orig_chk)
        self.clip_chk = QtWidgets.QCheckBox("Clipping")
        self.clip_chk.setToolTip("Show where the photo's channels are clipped (before colouring): clipped "
                                 "channels in their own colour, all three white, pure black dark blue")
        self.clip_chk.toggled.connect(lambda _: self.request(True))
        bar.addWidget(self.clip_chk)
        bar.addWidget(button("Fit", lambda: self.canvas.fit()))
        bar.addWidget(button("100%", lambda: self.canvas.set_zoom(1.0)))
        self.zoom_lbl = hint("", wrap=False)
        self.zoom_lbl.setMinimumWidth(150)
        bar.addWidget(self.zoom_lbl)
        ll.addLayout(bar)
        self.canvas = PhotoCanvas()
        self.canvas.viewChanged.connect(lambda quick: self.request(not quick))
        self.canvas.picked.connect(self._picked)
        ll.addWidget(self.canvas, 1)
        # --- videos: which frame is shown (the look is applied to every frame when saving)
        self.vid_row = QtWidgets.QWidget()
        vl = QtWidgets.QHBoxLayout(self.vid_row)
        vl.setContentsMargins(0, 2, 0, 0)
        vl.addWidget(QtWidgets.QLabel("Frame"))
        self.vid_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.vid_slider.setToolTip("Which moment of the video to look at while you adjust the look. "
                                   "Saving gives every frame the same look.")
        self.vid_slider.valueChanged.connect(self._vid_slider_moved)
        self.vid_slider.sliderReleased.connect(lambda: self._seek(self.vid_slider.value()))
        vl.addWidget(self.vid_slider, 1)
        self.vid_lbl = hint("", wrap=False)
        self.vid_lbl.setMinimumWidth(130)
        vl.addWidget(self.vid_lbl)
        self.vid_row.setVisible(False)
        ll.addWidget(self.vid_row)
        self.vid_timer = QtCore.QTimer(self)
        self.vid_timer.setSingleShot(True)
        self.vid_timer.setInterval(250)
        self.vid_timer.timeout.connect(lambda: self._seek(self.vid_slider.value()))
        self.seek_token = 0
        self._video_stop = None
        split.addWidget(left)

        # --- right: the controls
        area, self.panel = scroll_panel(380)
        split.addWidget(area)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 0)
        st = core.load_state()
        split.setSizes(st.get("develop_split", [900, 400]))
        split.splitterMoved.connect(lambda *_: core.save_state({"develop_split": split.sizes()}))
        self._build_controls()

    def _section(self, title, open_=True):
        s = Section(title, key=f"develop:{title}", open_=open_)
        self.panel.addWidget(s)
        self.sections.append(s)
        return s

    def _slider(self, where, label, key, lo, hi, fmt="{:+.0f}", default=0.0, step=None):
        row = SliderRow(where, label, lo, hi, _get(self.params, key), fmt, default, step)
        row.moved.connect(lambda v, k=key: self._slider_moved(k, v, quick=True))
        row.done.connect(lambda v, k=key: self._slider_moved(k, v, quick=False))
        self.sliders[key] = row
        return row

    def _build_controls(self):
        self.sections = []
        self.panel.addWidget(hbox(hint("Sections:", wrap=False), button("Open all", lambda: self._all(True)),
                                  button("Close all", lambda: self._all(False)), None))

        # --- look
        s = self._section("Look")
        self.preset_box = QtWidgets.QComboBox()
        self.preset_box.setMaxVisibleItems(25)
        self.preset_box.activated.connect(lambda i: self.apply_preset(self.preset_box.itemText(i)))
        s.row(self.preset_box)
        s.row(button("Save look...", self.save_look), button("Delete look", self.delete_look), None,
              button("Reset all", self.reset_all, "Sliders back to neutral. Loaded Photoshop actions stay "
                                                  "but their steps are switched off."))
        s.row(button("Copy settings", self.copy_settings, "Copy this photo's whole edit (look, sliders, RAW settings)"),
              button("Paste settings", self.paste_settings, "Give this photo the copied edit"), None)
        self.remember_lbl = hint("")
        s.row(self.remember_lbl)
        self.about_lbl = hint("")
        s.row(self.about_lbl)
        self._fill_presets()

        # --- Photoshop action
        s = self._section("Photoshop action (.atn)", open_=False)
        s.row(button("Load action file...", self.load_atn_dialog), button("Remove", self.clear_action), None)
        self.atn_box = QtWidgets.QComboBox()
        self.atn_box.setEnabled(False)
        self.atn_box.activated.connect(lambda i: self.choose_action(self.atn_box.itemText(i)))
        s.row(self.atn_box)
        self.steps_list = QtWidgets.QListWidget()
        self.steps_list.setMaximumHeight(110)
        self.steps_list.itemChanged.connect(self._step_toggled)
        s.row(self.steps_list)
        s.row(hint("Runs after white balance and before the sliders below. Untick a step to turn it off. "
                   "Layer, blur and selection steps are skipped."))

        # --- white balance / exposure
        s = self._section("White balance and exposure")
        self.pick_btn = button("Pick neutral (click the photo)", self.toggle_pick)
        s.row(self.pick_btn, button("As shot", self.reset_wb), None)
        self.rawwb_box = QtWidgets.QComboBox()
        self.rawwb_box.addItems(list(core.RAW_WB_CHOICES))
        cur = core.load_settings().get("raw_wb", "As shot (camera)")
        if cur in core.RAW_WB_CHOICES:
            self.rawwb_box.setCurrentText(cur)
        self.rawwb_box.activated.connect(lambda _: self._raw_wb_changed())
        s.row(self.rawwb_box, label="RAW files")
        self.engine_box = QtWidgets.QComboBox()
        self.engine_box.addItems(list(RAW_ENGINES))
        st = core.load_settings()
        eng = "Darktable" if str(st.get("raw_engine", "")).startswith("Darktable") else st.get("raw_engine")
        if eng in RAW_ENGINES:
            self.engine_box.setCurrentText(eng)
        self.engine_box.activated.connect(lambda _: self._engine_changed())
        self.engine_box.setToolTip("Darktable: exposure at the raw stage and highlight recovery (slower; set "
                                   "Darktable's location in Settings)")
        s.row(self.engine_box, label="Develop RAW with")
        self.hl_box = QtWidgets.QComboBox()
        self.hl_box.addItems(list(DT.HIGHLIGHT_MODES))
        hl = next((k for k in DT.HIGHLIGHT_MODES if k.split(" (")[0] == str(st.get("dt_highlights", "")).split(" (")[0]),
                  None)
        if hl:
            self.hl_box.setCurrentText(hl)
        self.hl_box.activated.connect(lambda _: self._engine_changed())
        s.row(self.hl_box, label="Highlights")
        self.hl_box.setEnabled(RAW_ENGINES.get(self.engine_box.currentText()) == "darktable")
        self.dt_timer = QtCore.QTimer(self)
        self.dt_timer.setSingleShot(True)
        self.dt_timer.setInterval(900)
        self.dt_timer.timeout.connect(self._redevelop)
        self._slider(s, "Temperature", "temp", -100, 100)
        self._slider(s, "Tint", "tint", -100, 100)
        self._slider(s, "Exposure", "exposure", -3, 3, "{:+.2f} EV", 0.0)
        s.row(hint("For colour infrared, pick foliage or a grey card before swapping channels."))

        # --- channel mixer
        s = self._section("Channel swap / mixer")
        grid = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(grid)
        g.setContentsMargins(0, 0, 0, 0)
        for i, (txt, m) in enumerate(SWAPS):
            g.addWidget(button(txt, lambda _=False, m=m, t=txt: self.set_mixer(m, t)), i // 3, i % 3)
        s.row(grid)
        self.mix_lbl = hint("")
        s.row(self.mix_lbl)
        self._slider(s, "Swap amount", "swap_amount", 0, 100, "{:.0f}%", 100.0)
        self.adv_chk = QtWidgets.QCheckBox("Show all mixer sliders")
        s.row(self.adv_chk)
        self.adv = QtWidgets.QWidget()
        ag = QtWidgets.QGridLayout(self.adv)
        ag.setContentsMargins(0, 0, 0, 0)
        ag.setColumnStretch(1, 1)
        for oi, out in enumerate(("Red", "Green", "Blue")):
            ag.addWidget(hint(f"{out} output", wrap=False), ag.rowCount(), 0, 1, 3)
            for si, srcn in enumerate(("red", "green", "blue")):
                self._slider(ag, f"  from {srcn}", f"mixer.{oi}.{si}", -200, 200, "{:+.0f}%",
                             100.0 if oi == si else 0.0)
        self.mono_chk = QtWidgets.QCheckBox("Monochrome (uses the grey mix below)")
        self.mono_chk.toggled.connect(self._flags_changed)
        ag.addWidget(self.mono_chk, ag.rowCount(), 0, 1, 3)
        for si, srcn in enumerate(("red", "green", "blue")):
            self._slider(ag, f"  grey from {srcn}", f"gray.{si}", -200, 200, "{:+.0f}%", [40, 40, 20][si])
        s.row(self.adv)
        self.adv.setVisible(False)
        self.adv_chk.toggled.connect(self.adv.setVisible)

        # --- tone
        s = self._section("Tone")
        self.auto_chk = QtWidgets.QCheckBox("Auto levels")
        self.auto_chk.setToolTip("Stretch each channel between its darkest and brightest values")
        self.autocolor_chk = QtWidgets.QCheckBox("Neutral midtones (Auto Color)")
        self.autocolor_chk.setToolTip("Also balance the midtones, as Photoshop's Auto Color does - "
                                      "removes casts left after a channel swap")
        for c in (self.auto_chk, self.autocolor_chk):
            c.toggled.connect(self._flags_changed)
        s.row(self.auto_chk, self.autocolor_chk, None)
        self._slider(s, "Black point", "black", 0, 120, "{:.0f}", 0.0)
        self._slider(s, "White point", "white", 135, 255, "{:.0f}", 255.0)
        self._slider(s, "Midtones", "gamma", 0.3, 3.0, "{:.2f}", 1.0)
        self._slider(s, "Brightness", "brightness", -100, 100)
        self._slider(s, "Contrast", "contrast", -100, 100)

        # --- colour
        s = self._section("Color")
        self._slider(s, "Hue", "hue", -180, 180, "{:+.0f}°")
        self._slider(s, "Saturation", "saturation", -100, 100)
        self._slider(s, "Lightness", "lightness", -100, 100)
        self._slider(s, "Vibrance", "vibrance", -100, 100)
        self.range_box = QtWidgets.QComboBox()
        self.range_box.addItems(C.RANGES)
        self.range_box.setCurrentText("Yellows")
        self.range_box.currentTextChanged.connect(self._range_changed)
        s.row(self.range_box, None, label="Colour range")
        self.range_rows = {}
        for n in C.RANGES:
            rows = [self._slider(s, f"{n} hue", f"ranges.{n}.hue", -180, 180, "{:+.0f}°"),
                    self._slider(s, f"{n} saturation", f"ranges.{n}.sat", -100, 100),
                    self._slider(s, f"{n} lightness", f"ranges.{n}.light", -100, 100)]
            self.range_rows[n] = rows
        self.range_hint = hint("")
        s.row(self.range_hint)
        self._range_changed("Yellows")

        # --- effects
        s = self._section("Effects")
        self._slider(s, "Shadows blue/yellow", "shadow_tone", -100, 100)
        self._slider(s, "Highlights blue/yellow", "highlight_tone", -100, 100)
        self._slider(s, "IR film glow", "glow", 0, 100, "{:.0f}%", 0.0)
        self._slider(s, "Glow size", "glow_radius", 0.1, 3.0, "{:.1f}%", 0.6, step=0.1)

        # --- more (Darktable raw development - coming)
        s = self._section("More (raw development)", open_=False)
        s.row(hint("With 'Develop RAW with: Darktable' (White balance section), Darktable develops a "
                   "hot-pixel-cleaned copy of the RAW: exposure is applied at the raw stage and clipped "
                   "highlights are rebuilt with the method chosen there (Inpaint opposed suits most skies; "
                   "Segmentation large blown areas). The preview follows the sliders at once; the exact "
                   "Darktable render follows about a second after you stop. Lens correction, denoise and "
                   "crop come later."))

        # --- save
        s = self._section("Save")
        self.fmt_box = QtWidgets.QComboBox()
        self.fmt_box.addItems(list(SAVE_FORMATS))
        s.row(self.fmt_box, None, label="Format")
        self.save_btn = accent(button("Save as...", self.save_dialog))
        self.gimp_btn = button("Send to GIMP", self.send_to_gimp,
                               "Save a 16-bit TIFF with this look in <output>/GIMP and open it in GIMP")
        s.row(self.save_btn, self.gimp_btn, None)
        s.row(hint("Saves the full-resolution photo with this look. The original is never changed."))
        self.panel.addWidget(hint("Double-click a slider's number to reset it. Preview: drag to pan, wheel or "
                                  "two fingers to scroll, Ctrl+wheel to zoom, double-click for 100% / fit, "
                                  "F = fit, 1 = 100%."))
        self.panel.addStretch(1)
        self.sync_controls()

    def _all(self, open_):
        for s in self.sections:
            s.set_open(open_)

    # ================================================================ params
    def _slider_moved(self, key, v, quick):
        _set(self.params, key, float(v))
        if key == "exposure" and not quick and self._dt_active():
            self.dt_timer.start()
        if key.startswith("mixer."):
            self.params["mono"] = False
            self.mono_chk.blockSignals(True)
            self.mono_chk.setChecked(False)
            self.mono_chk.blockSignals(False)
            self._update_mix_label()
        if key.startswith("ranges."):
            self._update_range_hint()
        self.request(not quick)

    def _flags_changed(self, *_):
        self.params["mono"] = self.mono_chk.isChecked()
        self.params["auto_levels"] = self.auto_chk.isChecked()
        self.params["auto_color"] = self.autocolor_chk.isChecked()
        self._update_mix_label()
        self.request(True)

    def _range_changed(self, name):
        for n, rows in self.range_rows.items():
            for r in rows:
                r.set_visible(n == name)
        self._update_range_hint()

    def _update_range_hint(self):
        used = [n for n, v in self.params["ranges"].items() if any(v.values())]
        self.range_hint.setText(("Changed ranges: " + ", ".join(used)) if used else
                                "Pick a colour range to shift only those hues (e.g. Cyans towards blue).")

    def _update_mix_label(self):
        m = [[float(x) for x in r] for r in self.params["mixer"]]
        name = next((t for t, mm in SWAPS if [[float(x) for x in r] for r in mm] == m), None)
        if self.params.get("mono"):
            txt = "Current mix: monochrome (see all mixer sliders)"
        elif name:
            txt = f"Current mix: {name}"
        else:
            rows = "  ".join(f"{o}=" + "/".join(f"{x:.0f}" for x in r) for o, r in zip("RGB", m))
            txt = f"Current mix (custom): {rows}"
        self.mix_lbl.setText(txt)

    def sync_controls(self):
        """Move every control to the current parameters (after a look or reset)."""
        for key, row in self.sliders.items():
            try:
                row.set_value(float(_get(self.params, key)))
            except Exception:
                pass
        for chk, k in ((self.mono_chk, "mono"), (self.auto_chk, "auto_levels"), (self.autocolor_chk, "auto_color")):
            chk.blockSignals(True)
            chk.setChecked(bool(self.params.get(k)))
            chk.blockSignals(False)
        self._update_range_hint()
        self._update_mix_label()

    def _show_changed_range(self):
        used = [n for n in C.RANGES if any(self.params["ranges"][n].values())]
        if used and self.range_box.currentText() not in used:
            self.range_box.setCurrentText(used[0])

    def set_mixer(self, m, name=""):
        core.alog(f"Develop: swap {name}")
        self.params["mixer"] = [[float(x) for x in r] for r in m]
        self.params["mono"] = False
        self.sync_controls()
        self.request(True)

    # ================================================================ looks
    def _user_dir(self):
        d = core.data_dir() / "color_looks"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _user_looks(self):
        out = []
        try:
            for p in sorted(self._user_dir().glob("*.json")):
                try:
                    out.append((C.load_look(p), p))
                except Exception as e:
                    core.alog(f"Bad look file {p}: {e}", "warning")
        except OSError:
            pass
        return out

    def _fill_presets(self, select=None):
        cur = select or self.preset_box.currentText()
        self.preset_box.blockSignals(True)
        self.preset_box.clear()
        fam = self.family
        ordered = sorted(C.BUILTIN_PRESETS, key=lambda p: 0 if p["name"].startswith("Original") else
                         (1 if fam and fam in (p.get("filters") or []) else 2)) if fam else C.BUILTIN_PRESETS
        for p in ordered:
            self.preset_box.addItem(p["name"])
            filters = p.get("filters")
            tip = p.get("about", "") + (f"\nFor: {', '.join(filters)}" if filters else "")
            self.preset_box.setItemData(self.preset_box.count() - 1, tip, Qt.ToolTipRole)
        for lk, _ in self._user_looks():
            self.preset_box.addItem(f"My look: {lk['name']}")
        if cur:
            self.preset_box.setCurrentText(cur)
        self.preset_box.blockSignals(False)

    def _find_preset(self, name):
        for p in C.BUILTIN_PRESETS:
            if p["name"] == name:
                return {"name": p["name"], "about": p.get("about", ""), "params": p.get("params", {}),
                        "steps": p.get("steps", [])}, None
        for lk, path in self._user_looks():
            if f"My look: {lk['name']}" == name:
                return lk, path
        return None, None

    def apply_preset(self, name):
        look, _ = self._find_preset(name)
        if look is None:
            return
        core.alog(f"Develop: look '{name}'")
        keep = {k: copy.deepcopy(self.params[k]) for k in PER_PHOTO}
        steps = copy.deepcopy(look.get("steps") or [])
        steps = [dict(s, supported=s.get("supported", True), enabled=s.get("enabled", True)) for s in steps]
        self.params, steps, _lifted = C.lift_to_params(steps, look.get("params"))
        self.params.update(keep)
        self.action_steps = steps
        self.action_label = look.get("name", "") if steps else ""
        if not steps:
            self.atn_box.setCurrentIndex(-1)
        self._show_steps()
        self.about_lbl.setText(look.get("about", ""))
        self.sync_controls()
        self._show_changed_range()
        self.request(True)

    def reset_look(self):
        """No look (e.g. for a photo coming back from GIMP that already has one)."""
        self._reset_look_params()
        self.request(True)

    def _reset_look_params(self):
        name = C.BUILTIN_PRESETS[0]["name"]
        self.preset_box.setCurrentText(name)
        self.params = C.default_params()
        self.action_steps, self.action_label = [], ""
        self.about_lbl.setText("")
        self.sync_controls()
        self._show_steps()
        self._show_changed_range()

    def save_look(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Save look", "Name for this look:")
        if not ok or not name.strip():
            return
        name = name.strip()
        safe = "".join(ch if ch.isalnum() or ch in " -_()" else "_" for ch in name).strip() or "look"
        path = self._user_dir() / f"{safe}.json"
        if path.exists() and QtWidgets.QMessageBox.question(self, "Save look", f"Replace the look '{name}'?") \
                != QtWidgets.QMessageBox.Yes:
            return
        C.save_look(path, name, self.params, self.action_steps, about=f"Saved {time.strftime('%Y-%m-%d')}")
        self._fill_presets(select=f"My look: {name}")
        self.status.emit(f"Saved the look '{name}'.")

    def delete_look(self):
        look, path = self._find_preset(self.preset_box.currentText())
        if path is None:
            QtWidgets.QMessageBox.information(self, "Delete look",
                                              "Built-in looks can't be deleted - pick one of your saved looks.")
            return
        if QtWidgets.QMessageBox.question(self, "Delete look", f"Delete your look '{look['name']}'?") \
                == QtWidgets.QMessageBox.Yes:
            try:
                path.unlink()
            except OSError as e:
                QtWidgets.QMessageBox.critical(self, "Delete look", str(e))
            self._fill_presets(select=C.BUILTIN_PRESETS[0]["name"])

    def reset_all(self):
        """Sliders back to neutral. A loaded action set stays; its steps are switched off."""
        core.alog("Develop: reset all")
        self.params = C.default_params()
        for st in self.action_steps:
            if st.get("supported", True):
                st["enabled"] = False
        self._show_steps()
        self.preset_box.setCurrentIndex(0)
        self.about_lbl.setText("")
        self.sync_controls()
        self.request(True)

    # ================================================================ actions
    def load_atn_dialog(self):
        start = core.HERE / "Actions"
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Photoshop action file",
                                                     str(start if start.is_dir() else core.HERE),
                                                     "Photoshop actions (*.atn *.zip);;All files (*)")
        if f:
            self.load_atn(f)

    def load_atn(self, path, quiet=False):
        try:
            set_name, actions = C.load_atn(path)
        except Exception as e:
            core.alog(f"Could not read {path}: {e}", "warning")
            if not quiet:
                QtWidgets.QMessageBox.critical(self, "Photoshop action", f"Couldn't read this action file:\n{e}")
            return
        core.alog(f"Loaded actions '{set_name}' ({len(actions)}) from {path}")
        self.atn_actions, self.atn_path = actions, str(path)
        self.atn_box.blockSignals(True)
        self.atn_box.clear()
        self.atn_box.addItems([n for n, _ in actions])
        self.atn_box.setEnabled(bool(actions))
        self.atn_box.setCurrentIndex(-1)
        self.atn_box.blockSignals(False)
        if actions and not quiet:
            self.atn_box.setCurrentIndex(0)
            self.choose_action(actions[0][0])
        self._save_state()
        self._show_steps()
        self.status.emit(f"Loaded '{set_name}': {len(actions)} action(s). Pick one from the list.")

    def choose_action(self, name):
        for n, steps in self.atn_actions:
            if n == name:
                self.action_steps = copy.deepcopy(steps)
                self.action_label = name
                break
        keep = {k: copy.deepcopy(self.params[k]) for k in PER_PHOTO}
        total = len(self.action_steps)
        self.params, self.action_steps, lifted = C.lift_to_params(self.action_steps, None)
        self.params.update(keep)
        self.sync_controls()
        self._show_changed_range()
        self.preset_box.setCurrentIndex(-1)
        self.about_lbl.setText(f"Photoshop action: {name}." +
                               (f" {lifted} step(s) are now on the sliders below." if lifted else
                                " Sliders below adjust on top of it."))
        self._show_steps()
        ok = sum(1 for s in self.action_steps if s.get("supported")) + lifted
        skipped = [s for s in self.action_steps if not s.get("supported") and not s.get("harmless")]
        self.status.emit(f"Action '{name}': {ok} of {total} step(s) applied" +
                         (f", {len(skipped)} can't be reproduced (see the list)." if skipped else "."))
        self._save_state()
        self.request(True)

    def clear_action(self):
        self.action_steps, self.action_label = [], ""
        self.atn_box.setCurrentIndex(-1)
        self._show_steps()
        self.request(True)

    def _show_steps(self):
        lw = self.steps_list
        lw.blockSignals(True)
        lw.clear()
        for i, s in enumerate(self.action_steps):
            it = QtWidgets.QListWidgetItem(C.describe_step(s))
            if s.get("supported", True):
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if s.get("enabled", True) else Qt.Unchecked)
            else:
                it.setFlags(it.flags() & ~Qt.ItemIsEnabled)
                it.setText("– " + it.text())
            it.setData(Qt.UserRole, i)
            lw.addItem(it)
        if not self.action_steps:
            msg = "Pick an action from the list above" if self.atn_actions else "No action loaded"
            if self.action_label:
                msg = "All of this look's steps are on the sliders"
            it = QtWidgets.QListWidgetItem(msg)
            it.setFlags(Qt.NoItemFlags)
            lw.addItem(it)
        lw.blockSignals(False)

    def _step_toggled(self, item):
        i = item.data(Qt.UserRole)
        if i is None or i >= len(self.action_steps):
            return
        self.action_steps[i]["enabled"] = item.checkState() == Qt.Checked
        self.request(True)

    def _state_path(self):
        return self._user_dir().parent / "color_state.json"

    def _save_state(self):
        try:
            self._state_path().write_text(json.dumps({"atn": self.atn_path}), encoding="utf-8")
        except Exception:
            pass

    def restore_state(self):
        try:
            d = json.loads(self._state_path().read_text(encoding="utf-8"))
        except Exception:
            return
        f = d.get("atn")
        if f and Path(f).exists():
            self.load_atn(f, quiet=True)

    # ================================================================ per-photo settings
    def _snapshot(self):
        return {"params": copy.deepcopy(self.params), "steps": copy.deepcopy(self.action_steps),
                "action_label": self.action_label, "look": self.preset_box.currentText(),
                "raw_wb": self.rawwb_box.currentText(), "engine": self.engine_box.currentText(),
                "highlights": self.hl_box.currentText()}

    def _apply_snapshot(self, d):
        """Put a saved edit back into the controls (no reload, no preview)."""
        self.params = C.merge_params(copy.deepcopy(d.get("params") or {}))
        self.action_steps = copy.deepcopy(d.get("steps") or [])
        self.action_label = d.get("action_label", "")
        look = d.get("look")
        if look and self.preset_box.findText(look) >= 0:
            self.preset_box.setCurrentText(look)
            found, _ = self._find_preset(look)
            self.about_lbl.setText((found or {}).get("about", ""))
        for box, key in ((self.rawwb_box, "raw_wb"), (self.engine_box, "engine"), (self.hl_box, "highlights")):
            v = d.get(key)
            if v and box.findText(v) >= 0:
                box.setCurrentText(v)
        self.hl_box.setEnabled(self._engine() == "darktable")
        self.sync_controls()
        self._show_steps()
        self._show_changed_range()

    def _autosave(self):
        if self._suspend_autosave or not self._settings_path or self.provisional or self.src is None:
            return
        snap = self._snapshot()
        if self._baseline is not None and DS.same(snap, self._baseline):
            return
        try:
            DS.put(self._settings_path, snap)
            self._baseline = snap
            self._remember_error = None
            self.remember_lbl.setText(f"Settings for {Path(self._settings_path).name} remembered.")
        except OSError as e:
            self._remember_error = (Path(self._settings_path).name, str(e))
            self.remember_lbl.setText(f"Couldn't remember the settings for {Path(self._settings_path).name}: {e}")
            core.alog(f"Develop: couldn't remember settings: {e}", "warning")

    def flush_settings(self):
        """Save the current photo's edit now (before switching photos, saving, closing)."""
        self.autosave_timer.stop()
        self._autosave()

    def busy_tasks(self):
        out = []
        if self.loading:
            out.append((f"Developing {getattr(self, '_loading_name', 'a photo')} (Develop tab)", True))
        if self._saving:
            out.append((f"Saving {Path(self._saving).name} (Develop tab)", True))
        self.flush_settings()
        if self._remember_error:
            name, err = self._remember_error
            out.append((f"Your edit of {name} couldn't be saved ({err}) - it will be lost", False))
        return out

    def copy_settings(self):
        self._clip_settings = self._snapshot()
        self.status.emit("Settings copied - open another photo and click Paste settings.")

    def paste_settings(self):
        if not self._clip_settings or self.src is None:
            self.status.emit("Copy settings from a photo first.")
            return
        before = (self.rawwb_box.currentText(), self.engine_box.currentText(), self.hl_box.currentText())
        self._apply_snapshot(self._clip_settings)
        after = (self.rawwb_box.currentText(), self.engine_box.currentText(), self.hl_box.currentText())
        p = self.src_info.get("path")
        core.alog(f"Develop: pasted settings onto {p}")
        if p and H.is_raw(Path(p)) and before != after:
            self.load(p, keep_view=True)           # RAW white balance / engine changed: develop again
        else:
            self.request(True)
        self.autosave_timer.start()

    # ================================================================ raw engine
    def _engine(self):
        return RAW_ENGINES.get(self.engine_box.currentText(), "unveil")

    def _dt_active(self):
        p = self.src_info.get("path")
        return bool(p) and self._engine() == "darktable" and H.is_raw(Path(p)) and bool(self.src_info.get("darktable"))

    def darktable(self):
        """The Darktable runner, or None (with a message) if darktable-cli isn't set up."""
        from .settings_tab import find_tool
        cli = DT.find_cli(find_tool("darktable_cli"))
        if not cli:
            return None
        if self._dt is None or self._dt.cli != cli:
            self._dt = DT.Darktable(cli, DT.default_dir())
        return self._dt

    def _engine_changed(self):
        s = core.load_settings()
        s.update(raw_engine=self.engine_box.currentText(), dt_highlights=self.hl_box.currentText())
        core.save_settings(s)
        self.hl_box.setEnabled(self._engine() == "darktable")
        core.alog(f"Develop: RAW engine {self.engine_box.currentText()}, highlights {self.hl_box.currentText()}")
        p = self.src_info.get("path")
        if p and H.is_raw(Path(p)):
            self.load(p, keep_view=True)

    def _redevelop(self):
        p = self.src_info.get("path")
        if p and self._dt_active() and abs(self.params.get("exposure", 0) - self.dt_ev) > 1e-3:
            self.load(p, keep_view=True)

    def _eff_params(self, params):
        """The colouring parameters for the image on screen: exposure Darktable
        already applied isn't applied twice."""
        if self.dt_ev:
            params = copy.deepcopy(params)
            params["exposure"] = float(params.get("exposure", 0)) - self.dt_ev
        return params

    # ================================================================ white balance
    def _raw_wb_value(self):
        return core.RAW_WB_CHOICES.get(self.rawwb_box.currentText(), "as-shot")

    def _raw_wb_changed(self):
        core.alog(f"Develop: RAW white balance -> {self.rawwb_box.currentText()}")
        p = self.src_info.get("path")
        if p and H.is_raw(Path(p)):
            self.load(p, keep_view=True)
        else:
            self.status.emit("RAW white balance applies to NEF/DNG files; for TIFF/JPEG use Pick neutral.")

    def toggle_pick(self):
        if self.src is None:
            return
        self.canvas.start_pick()
        self.pick_btn.setText("Click something neutral...")

    def _picked(self, ix, iy):
        self.pick_btn.setText("Pick neutral (click the photo)")
        h, w = self.src.shape[:2]
        if not (0 <= ix < w and 0 <= iy < h):
            return
        r = max(2, int(3 / max(self.canvas.zoom, 0.05)))
        y0, y1 = max(0, int(iy) - r), min(h, int(iy) + r + 1)
        x0, x1 = max(0, int(ix) - r), min(w, int(ix) + r + 1)
        patch = C.to_float(self.src[y0:y1, x0:x1])
        g = C.pick_neutral(patch, patch.shape[1] // 2, patch.shape[0] // 2, r)
        self.params["wb"] = [float(x) for x in g]
        self.params["temp"] = self.params["tint"] = 0
        core.alog(f"Develop: neutral picked at {int(ix)},{int(iy)} -> gains {[round(x, 3) for x in g]}")
        self.status.emit(f"White balance set from the point you clicked "
                         f"(R x{g[0]:.2f}, G x{g[1]:.2f}, B x{g[2]:.2f}).")
        self.sync_controls()
        self.request(True)

    def reset_wb(self):
        self.params["wb"] = [1.0, 1.0, 1.0]
        self.params["temp"] = self.params["tint"] = 0
        self.sync_controls()
        self.request(True)

    # ================================================================ files
    def accepts(self, path):
        p = Path(path)
        return p.is_file() and (p.suffix.lower() in core.PHOTO_EXTS or V.is_video(p))

    def is_video(self):
        return self.src_info.get("kind") == "video" and self.src is not None

    @staticmethod
    def _cleaned_video(path):
        """The hot-pixel-cleaned copy of an original video, if the Clean tab made one."""
        out = core.load_settings().get("output")
        if not out or H.is_inside(path, out):
            return None
        try:
            copies = [Path(c) for c in LB.cleaned_outputs_of(path, LB.cleaned_index(Path(path).parent, out))]
        except Exception:
            return None
        copies = [c for c in copies if c.is_file() and V.is_video(c)]
        return copies[0] if copies else None

    def open_dialog(self):
        start = str(Path(self.src_info["path"]).parent) if self.src_info.get("path") else \
            (core.load_settings().get("output") or "")
        exts = " ".join(f"*{e}" for e in sorted(core.PHOTO_EXTS))
        vexts = " ".join(f"*{e}" for e in sorted(V.VIDEO_EXTS))
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open photo or video", start,
                                                     f"Photos and videos ({exts} {vexts});;Photos ({exts});;"
                                                     f"Videos ({vexts});;All files (*)")
        if f:
            self.load(f)

    def load(self, path, keep_view=False, fresh=False):
        path = Path(path)
        if not self.accepts(path):
            QtWidgets.QMessageBox.information(self, "Develop", f"{path.name} isn't a photo or video this tab can "
                                                               "open (TIFF, DNG, NEF and other RAW, JPEG, PNG, "
                                                               "AVI, MOV, MP4).")
            return
        if self.loading:
            return
        is_vid = V.is_video(path)
        swapped = None
        if is_vid and not keep_view:
            cleaned = self._cleaned_video(path)
            if cleaned is not None:              # develop the hot-pixel-cleaned copy, not the original
                swapped, path = path, cleaned
        self.loading = True
        self._loading_name = path.name
        self.status.emit(f"Loading {path.name}..." +
                         (" (RAW: cleaning hot pixels and rendering)" if H.is_raw(path) else ""))
        core.alog(f"Develop: loading {path}")
        mp = core.load_settings().get("map")
        mp = mp if mp and Path(mp).is_file() else None
        restored = None
        if not keep_view:
            self.flush_settings()                     # the photo being left keeps its edit
            self._suspend_autosave = True
            restored = DS.get(path)
            if restored:
                self._apply_snapshot(restored)
            elif fresh:                               # e.g. back from GIMP: its look is already baked in
                self._reset_look_params()
        if not keep_view:
            tag = LB.tags().get(path)
            fam = LB.FILTERS.get(tag, (None, None, None))[2]
            wb_name = LB.FILTERS.get(tag, (None, None, None))[1]
            if wb_name and wb_name in core.RAW_WB_CHOICES and H.is_raw(path) and not restored:
                self.rawwb_box.setCurrentText(wb_name)
            if fam != self.family:
                self.family = fam
                self._fill_presets()
        raw_wb = self._raw_wb_value()
        use_dt = self._engine() == "darktable" and H.is_raw(path)
        dt = self.darktable() if use_dt else None
        if use_dt and dt is None:
            self.status.emit("Darktable isn't set up (Settings > Outside programs) - developing with Unveil.")
            use_dt = False
        dt_ev = float(self.params.get("exposure", 0)) if (use_dt and keep_view) else 0.0
        hl = DT.HIGHLIGHT_MODES.get(self.hl_box.currentText(), 5)
        self._keep_view = keep_view
        self._restored = restored
        if not keep_view:
            self.canvas.set_message(f"Loading {path.name}...")
        self.load_token += 1
        token = self.load_token
        if H.is_raw(path) and not keep_view:
            threading.Thread(target=self._quick_preview, args=(path, token), daemon=True).start()
        if use_dt:
            self.status.emit(f"Developing {path.name} with Darktable...")

        def work():
            t0 = time.time()
            try:
                if is_vid:
                    meta = V.info(path)
                    pos = int(meta["frames"] * 0.1)          # a little way in: past fades and focusing
                    img = V.read_frame(path, pos)
                    an = V.analysis_strip(path)
                    info = {"path": str(path), "name": path.name, "kind": "video", "video": meta, "frame": pos,
                            "original": str(swapped) if swapped else None}
                    self.bridge.message.emit("loaded", (token, img, info, an, time.time() - t0))
                    return
                if use_dt:
                    img, info = dt.develop(path, mp, raw_wb, exposure=DT_BASE_EV + dt_ev, highlights=hl)
                    info.update(path=str(path), name=path.name, kind="raw", dt_ev=dt_ev,
                                raw_wb=raw_wb if raw_wb != "as-shot" else None)
                else:
                    img, info = C.load_photo(path, mp, raw_wb=raw_wb)
                h, w = img.shape[:2]
                s = min(1.0, 900 / max(w, h))
                an = C.to_float(cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))),
                                           interpolation=cv2.INTER_AREA))
                self.bridge.message.emit("loaded", (token, img, info, an, time.time() - t0))
            except Exception as e:
                core.alog(f"Develop: could not load {path}: {e}", "warning", exc=True)
                self.bridge.message.emit("load_error", (path, e))
        threading.Thread(target=work, daemon=True).start()

    def _quick_preview(self, path, token):
        """The JPEG the camera stored inside the RAW file, shown (and coloured)
        until the real development is ready a few seconds later."""
        try:
            b = F.raw_preview_bytes(path)
            if not b:
                return
            bgr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                return
            rot = {3: cv2.ROTATE_180, 6: cv2.ROTATE_90_CLOCKWISE, 8: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(
                _tiff_orientation(path))
            if rot is not None:
                bgr = cv2.rotate(bgr, rot)
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            s = min(1.0, 900 / max(w, h))
            an = C.to_float(cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA))
            self.bridge.message.emit("provisional", (token, img, an, Path(path).name))
        except Exception as e:
            core.alog(f"Develop: no quick preview for {path}: {e}", "warning")

    def _provisional(self, token, img, an, name):
        if token != self.load_token or not self.loading:
            return                                   # the real photo is already here
        self.provisional = True
        self.src, self.analysis = img, an
        self.src_ver += 1
        self.levels = {}
        with self.ctx_lock:
            self.ctx_cache = (None, None)
        h, w = img.shape[:2]
        self._set_info(f"{name}  -  camera preview, developing the RAW file...")
        for b in (self.save_btn, self.pick_btn):
            b.setEnabled(False)
        self.canvas.set_photo_size(w, h)
        self.request(True)

    def _loaded(self, token, img, info, an, secs):
        if token != self.load_token:
            return
        was_provisional, self.provisional = self.provisional, False
        for b in (self.save_btn, self.pick_btn):
            b.setEnabled(True)
        old_size = self.canvas.size_img
        self.loading = False
        self.src, self.src_info, self.analysis = img, info, an
        self.dt_ev = float(info.get("dt_ev", 0.0)) if info.get("darktable") else 0.0
        if str(info.get("path")) != str(self._settings_path):        # a different photo: start remembering it
            self._settings_path = str(info.get("path"))
            rs = getattr(self, "_restored", None)
            self._baseline = self._snapshot() if not rs else {k: rs.get(k) for k in self._snapshot()}
            self.remember_lbl.setText(f"Opened with your saved settings ({DS.describe(rs)})." if rs else
                                      "Changes to this photo are remembered.")
        self._suspend_autosave = False
        self.src_ver += 1
        self.levels = {}
        with self.ctx_lock:
            self.ctx_cache = (None, None)
        h, w = img.shape[:2]
        bits = 16 if img.dtype == np.uint16 else 8
        rep = f", {info['repaired']} hot pixels fixed" if info.get("repaired") else ""
        if info.get("rotated_from"):
            rep += ", turned upright"
        if info.get("darktable"):
            rep += ", hot pixels fixed, developed by Darktable"
        if info.get("kind") == "video":
            m = info["video"]
            secs_len = int(round(m["seconds"]))
            self._set_info(f"{info['name']}  -  {w} x {h} video, {m['fps']:.0f} fps, "
                                  f"{secs_len // 60}:{secs_len % 60:02d}" +
                                  ("  (cleaned copy)" if info.get("original") else ""))
            self.vid_slider.blockSignals(True)
            self.vid_slider.setRange(0, max(0, m["frames"] - 1))
            self.vid_slider.setValue(info["frame"])
            self.vid_slider.blockSignals(False)
            self._vid_label(info["frame"])
        else:
            self._set_info(f"{info['name']}  -  {w} x {h}, {bits}-bit{rep}")
        self._video_mode(info.get("kind") == "video")
        wbtxt = f" with RAW white balance '{self.rawwb_box.currentText()}'" if info.get("raw_wb") else ""
        if info.get("original"):
            wbtxt = f" (the hot-pixel-cleaned copy of {Path(info['original']).name})"
        self.status.emit(f"Loaded {info['name']}{wbtxt} in {secs:.1f} s.")
        core.alog(f"Develop: loaded {info['name']} {w}x{h} {bits}-bit in {secs:.1f}s")
        core.save_state({"develop_last": str(info.get("path", ""))})
        keep = getattr(self, "_keep_view", False) or \
            (was_provisional and old_size == (w, h) and not self.canvas.fit_mode)
        self.canvas.set_photo_size(w, h, keep=keep)
        self._keep_view = False
        self.request(True)
        if self._dt_active() and abs(float(self.params.get("exposure", 0)) - self.dt_ev) > 1e-3:
            self.dt_timer.start()                 # exposure moved while Darktable was rendering

    def save_dialog(self):
        if self._video_stop is not None:           # the button reads "Stop video export" meanwhile
            if QtWidgets.QMessageBox.question(self, "Video", "Stop saving the video?") == QtWidgets.QMessageBox.Yes:
                self._video_stop.set()
                self.save_btn.setEnabled(False)
                self.status.emit("Stopping the video export...")
            return
        self.flush_settings()
        if self.src is None:
            QtWidgets.QMessageBox.information(self, "Save", "Open a photo first.")
            return
        if self.is_video():
            self._save_video_dialog()
            return
        fmt = self.fmt_box.currentText()
        ext = SAVE_FORMATS[fmt]
        src = Path(self.src_info["path"])
        look = self._look_slug()
        stem = src.stem[:-6] if src.stem.endswith("_clean") else src.stem
        out = core.load_settings().get("output")
        out_dir = Path(out) / "Color" if out else src.parent
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            out_dir = src.parent
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save photo with this look",
                                                     str(out_dir / f"{stem}_{look}{ext}"),
                                                     f"{fmt} (*{ext});;All files (*)")
        if not f:
            return
        if Path(f).resolve() == src.resolve():
            QtWidgets.QMessageBox.critical(self, "Save", "Choose a different name - the original is never overwritten.")
            return
        self.save_btn.setEnabled(False)
        self._saving = f
        steps = C.build_steps(self._eff_params(self.params), self.action_steps)
        ctx = self._ctx(steps)
        srcimg = self.src

        def work():
            t0 = time.time()
            try:
                outimg = C.render_full(srcimg, steps, ctx,
                                       progress=lambda x: self.bridge.message.emit("save_progress", x))
                C.save_result(f, outimg, src)
                self.bridge.message.emit("saved", (f, time.time() - t0))
            except Exception as e:
                core.alog(f"Develop: save failed: {e}", "error", exc=True)
                self.bridge.message.emit("save_error", e)
        self.status.emit("Saving at full resolution...")
        threading.Thread(target=work, daemon=True).start()

    def _set_info(self, text):
        self.info_lbl.setText(text)
        self.info_lbl.setToolTip(text)

    def _look_slug(self):
        """The look's name for file names; 'edited' when the look is Original but
        something besides white balance / exposure was changed."""
        look = (self.preset_box.currentText().replace("My look: ", "") or self.action_label or "color")
        if look.startswith("Original"):
            cur, base = C.merge_params(self.params), C.merge_params({})
            if self.action_steps or any(cur.get(k) != base.get(k) for k in cur if k not in PER_PHOTO):
                look = "edited"
        return "".join(ch if ch.isalnum() else "_" for ch in look.split(" (")[0]).strip("_")[:30] or "color"

    # ================================================================ videos
    def _video_mode(self, on):
        self.vid_row.setVisible(on)
        self.fmt_box.setEnabled(not on)
        self.fmt_box.setToolTip("Videos are saved as MP4 (H.264)" if on else "")
        if self._video_stop is None:
            self.save_btn.setText("Save video as..." if on else "Save as...")

    def _vid_label(self, pos):
        m = self.src_info.get("video") or {}
        fps = m.get("fps") or 24
        s = pos / fps
        self.vid_lbl.setText(f"{int(s // 60)}:{s % 60:04.1f}  (frame {pos + 1} of {m.get('frames', 0)})")

    def _vid_slider_moved(self, pos):
        if self.is_video():
            self._vid_label(pos)
            if not self.vid_slider.isSliderDown():
                self.vid_timer.start()              # clicks and arrow keys: show it after a pause

    def _seek(self, pos):
        """Show another frame of the video (settings stay as they are)."""
        if not self.is_video():
            return
        self.vid_timer.stop()
        self.seek_token += 1
        token, path = self.seek_token, self.src_info["path"]

        def work():
            try:
                img = V.read_frame(path, pos)
                self.bridge.message.emit("video_frame", (token, pos, img))
            except Exception as e:
                core.alog(f"Develop: couldn't read frame {pos} of {path}: {e}", "warning")
                self.bridge.message.emit("render_error", e)
        threading.Thread(target=work, daemon=True).start()

    def _show_video_frame(self, token, pos, img):
        if token != self.seek_token or not self.is_video() or img.shape != self.src.shape:
            return
        self.src = img
        self.src_info["frame"] = pos
        self.src_ver += 1
        self.levels = {}
        self.request(True)

    def _save_video_dialog(self):
        src = Path(self.src_info["path"])
        look = self._look_slug()
        stem = src.stem[:-6] if src.stem.endswith("_clean") else src.stem
        out = core.load_settings().get("output")
        out_dir = Path(out) / "Color" if out else src.parent
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            out_dir = src.parent
        ff = V.ffmpeg()
        ext = V.out_suffix(src, ff)
        if not ff:
            self.status.emit("ffmpeg isn't set up (Settings tab): the video will be saved without sound.")
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save video with this look",
                                                     str(out_dir / f"{stem}_{look}{ext}"),
                                                     f"Video (*{ext});;All files (*)")
        if not f:
            return
        if Path(f).resolve() in (src.resolve(), Path(self.src_info.get("original") or src).resolve()):
            QtWidgets.QMessageBox.critical(self, "Save", "Choose a different name - the video itself is never "
                                                         "overwritten.")
            return
        steps = C.build_steps(self._eff_params(self.params), self.action_steps)
        ctx = self._ctx(steps)
        self._saving = f
        self._video_stop = threading.Event()
        stop = self._video_stop
        self.save_btn.setText("Stop video export")
        self.gimp_btn.setEnabled(False)
        core.alog(f"Develop: saving video {src} -> {f}")
        n = (self.src_info.get("video") or {}).get("frames", 0)
        self.status.emit(f"Saving the video ({n} frames)...")

        def work():
            t0 = time.time()
            try:
                note = V.export(src, f, steps, ctx, stop=stop,
                                progress=lambda d, n_: self.bridge.message.emit("video_progress", (d, n_, t0)))
                self.bridge.message.emit("video_saved", (f, note, time.time() - t0))
            except Exception as e:
                core.alog(f"Develop: video save failed: {e}", "error", exc=True)
                self.bridge.message.emit("video_saved", (f, f"failed: {e}", time.time() - t0))
        threading.Thread(target=work, daemon=True, name="video-export").start()

    def _video_saved(self, f, note, secs):
        self._saving = None
        self._video_stop = None
        self.save_btn.setEnabled(True)
        self.gimp_btn.setEnabled(True)
        self._video_mode(self.is_video())
        if note == "stopped":
            self.status.emit("Video export stopped - nothing was saved.")
        elif note.startswith("failed"):
            self.status.emit(f"Saving the video {note} - details in the log.")
        else:
            self.status.emit(f"Saved {Path(f).name} ({secs:.0f} s) in {Path(f).parent}" + (f" - {note}" if note else ""))
        core.alog(f"Develop: video {f}: {note or 'saved'} in {secs:.1f}s")

    def send_to_gimp(self):
        """Save this photo with its look as a 16-bit TIFF in <output>/GIMP and open it in GIMP."""
        self.flush_settings()
        if self.src is None:
            QtWidgets.QMessageBox.information(self, "GIMP", "Open a photo first.")
            return
        src = Path(self.src_info["path"])
        look = self._look_slug()
        stem = src.stem[:-6] if src.stem.endswith("_clean") else src.stem
        out = core.load_settings().get("output")
        out_dir = Path(out) / "GIMP" if out else src.parent / "GIMP"
        out_dir.mkdir(parents=True, exist_ok=True)
        f = out_dir / f"{stem}_{look}.tif"
        if f.resolve() == src.resolve():
            f = out_dir / f"{stem}_{look}_2.tif"
        steps = C.build_steps(self._eff_params(self.params), self.action_steps)
        ctx = self._ctx(steps)
        srcimg = self.src
        self.gimp_btn.setEnabled(False)
        self._saving = str(f)

        def work():
            try:
                outimg = C.render_full(srcimg, steps, ctx)
                C.save_result(f, outimg, src)
                self.bridge.message.emit("to_gimp", str(f))
            except Exception as e:
                core.alog(f"Develop: send to GIMP failed: {e}", "error", exc=True)
                self.bridge.message.emit("save_error", e)
        self.status.emit("Saving a 16-bit TIFF for GIMP...")
        threading.Thread(target=work, daemon=True).start()

    # ================================================================ rendering
    def _ctx(self, steps):
        key = json.dumps(steps, sort_keys=True, default=str)
        with self.ctx_lock:
            if self.ctx_cache[0] == key:
                return dict(self.ctx_cache[1])
        ctx = C.measure(steps, self.analysis, self.src.shape[1]) if self.analysis is not None else {}
        with self.ctx_lock:
            self.ctx_cache = (key, ctx)
        return dict(ctx)

    def request(self, full=True):
        """Ask for a new preview. While something is moving the preview is drawn
        at half resolution; the full one follows when it stops."""
        if self.src is None:
            return
        z, ox, oy, cw, ch = self.canvas.view()
        with self.req_lock:
            self.req = {"params": self._eff_params(copy.deepcopy(self.params)), "steps": copy.deepcopy(self.action_steps),
                        "clip": self.clip_chk.isChecked(),
                        "zoom": z, "ox": ox, "oy": oy, "cw": cw, "ch": ch, "quick": not full,
                        "original": self.orig_chk.isChecked(), "src": self.src, "ver": self.src_ver}
        self.req_event.set()
        if not full:
            self.full_timer.start()
        if not self._suspend_autosave:
            self.autosave_timer.start()

    def _level(self, src, z):
        """The photo scaled to zoom z (< 1), cached via a power-of-two pyramid."""
        if self.levels.get("_src") is not src:
            self.levels = {"_src": src}
        key = round(z, 4)
        lv = self.levels.get(key)
        if lv is None:
            h, w = src.shape[:2]
            base, bz = src, 1.0
            for pz in (0.5, 0.25, 0.125, 0.0625):
                if pz < z:
                    break
                pk = ("pyr", pz)
                if pk not in self.levels:
                    prev = self.levels.get(("pyr", pz * 2), src) if pz < 0.5 else src
                    self.levels[pk] = cv2.resize(prev, (max(1, int(round(w * pz))), max(1, int(round(h * pz)))),
                                                 interpolation=cv2.INTER_AREA)
                base, bz = self.levels[pk], pz
            lv = cv2.resize(base, (max(1, int(round(w * z))), max(1, int(round(h * z)))),
                            interpolation=cv2.INTER_AREA) if abs(bz - z) > 1e-6 else base
            exact = [k for k in self.levels if isinstance(k, float)]
            if len(exact) > 3:
                for k in exact:
                    del self.levels[k]
            self.levels[key] = lv
        return lv

    def _render(self, r):
        src = r["src"]
        h, w = src.shape[:2]
        z, cw, ch = r["zoom"], r["cw"], r["ch"]
        steps = [] if r["original"] else C.build_steps(r["params"], r["steps"])
        ctx = self._ctx(steps) if steps else {}
        q = 2 if r["quick"] and min(cw, ch) > 300 else 1
        scale = min(z, 1.0) / q
        x0, y0 = r["ox"], r["oy"]
        vw, vh = min(w, cw / z), min(h, ch / z)
        margin_s = C.step_margin(steps, w, scale) if steps else 0
        if z < 1 or q > 1:
            lv = self._level(src, scale) if scale < 1 else src
            sx0, sy0 = int(x0 * scale), int(y0 * scale)
            sx1, sy1 = int(np.ceil((x0 + vw) * scale)), int(np.ceil((y0 + vh) * scale))
        else:
            lv = src
            sx0, sy0 = int(x0), int(y0)
            sx1, sy1 = int(np.ceil(x0 + vw)), int(np.ceil(y0 + vh))
        Hh, Ww = lv.shape[:2]
        sx1, sy1 = min(sx1, Ww), min(sy1, Hh)
        a0, b0 = max(0, sx0 - margin_s), max(0, sy0 - margin_s)
        a1, b1 = min(Ww, sx1 + margin_s), min(Hh, sy1 + margin_s)
        ctx.update(scale=scale, full_width=w)
        if steps:
            out = self._run_cached(lv, (b0, b1, a0, a1), steps, ctx,
                                   key=(r["ver"], round(scale, 6), a0, b0, a1, b1), slot=q)
        else:
            out = C.to_float(lv[b0:b1, a0:a1])
        out = out[sy0 - b0:sy0 - b0 + (sy1 - sy0), sx0 - a0:sx0 - a0 + (sx1 - sx0)]
        dw, dh = max(1, int(round(vw * z))), max(1, int(round(vh * z)))
        if out.shape[1] != dw or out.shape[0] != dh:
            interp = cv2.INTER_NEAREST if z >= 2 and q == 1 else cv2.INTER_LINEAR
            out = cv2.resize(out, (dw, dh), interpolation=interp)
        rgb = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
        if r.get("clip"):
            rgb = self._clip_overlay(rgb, lv[sy0:sy1, sx0:sx1], dw, dh)
        dx, dy = max(0, (cw - dw) // 2), max(0, (ch - dh) // 2)
        return rgb, dx, dy

    @staticmethod
    def _clip_overlay(rgb, src_part, dw, dh):
        """Dim the view and paint clipped source pixels: each clipped channel in its
        own colour (all three: white); pure black (all channels at 0) dark blue."""
        s = C.to_float(src_part)
        if s.shape[1] != dw or s.shape[0] != dh:
            s = cv2.resize(s, (dw, dh), interpolation=cv2.INTER_NEAREST)
        hi = s >= 0.996
        lo = (s <= 0.002).all(axis=2)
        anyhi = hi.any(axis=2)
        out = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
        out[anyhi] = (hi[anyhi] * 255).astype(np.uint8)
        out[lo] = (0, 0, 140)
        return out

    # --- preview cache: the result part-way through the recipe is kept, so moving
    # a slider late in the recipe (tone, colour ranges, effects) only re-runs the
    # steps from there on. Only the render thread uses it.
    @staticmethod
    def _run_range(out, steps, ctx, lo, hi):
        """C.run_steps for steps[lo:hi], keeping the steps' real positions (automatic
        steps look up their measured values by position)."""
        group = []
        for i in range(lo, hi):
            s = steps[i]
            if C._is_pointwise(s, ctx, i):
                group.append((i, s))
                continue
            if group:
                out = C._apply_tables(out, group, ctx) if len(group) > 1 or out.size > 3 * C._TN else \
                    C.run_step(out, group[0][1], ctx, group[0][0])
                group = []
            out = C.run_step(out, s, ctx, i)
        if group:
            out = C._apply_tables(out, group, ctx)
        return out

    @staticmethod
    def _snap(steps, ctx, d):
        """Move a split point back so it never falls inside a run of per-pixel steps
        (those are folded into one lookup table; splitting one would change the
        result slightly, so preview and saved photo would no longer match)."""
        while d > 0 and C._is_pointwise(steps[d - 1], ctx, d - 1):
            d -= 1
        return d

    def _run_cached(self, lv, box, steps, ctx, key, slot):
        b0, b1, a0, a1 = box
        sj = [json.dumps(s, sort_keys=True, default=str) for s in steps]
        cache = self._pcache.get(slot)
        start, out = 0, None
        d = len(steps)
        if cache and cache["key"] == key:
            old = cache["sj"]
            d = next((i for i, (x, y) in enumerate(zip(sj, old)) if x != y), min(len(sj), len(old)))
            if cache["k"] <= d:
                start, out = cache["k"], cache["img"]
        d = self._snap(steps, ctx, d)
        if out is None or start > d:
            start, out = 0, np.ascontiguousarray(C.to_float(lv[b0:b1, a0:a1]), np.float32)
        if start < d:
            out = self._run_range(out.copy(), steps, ctx, start, d)
        self._pcache[slot] = {"key": key, "sj": sj, "k": d, "img": out}
        if d >= len(steps):
            return out.copy()
        return self._run_range(out.copy(), steps, ctx, d, len(steps))

    def _render_loop(self):
        while not self.closing:
            self.req_event.wait(0.5)
            if self.closing:
                return
            with self.req_lock:
                r, self.req = self.req, None
                self.req_event.clear()
            if r is None:
                continue
            try:
                t0 = time.time()
                rgb, dx, dy = self._render(r)
                self.bridge.message.emit("frame", (np_to_qimage(rgb), dx, dy, r["quick"], time.time() - t0))
            except Exception as e:
                core.alog(f"Develop preview failed: {e}", "error", exc=True)
                self.bridge.message.emit("render_error", e)

    def _on_message(self, kind, payload):
        if kind == "frame":
            img, dx, dy, quick, secs = payload
            self.canvas.show_frame(img, dx, dy)
            if not quick:
                self.zoom_lbl.setText(f"{self.canvas.zoom * 100:.0f}%   preview {secs * 1000:.0f} ms")
        elif kind == "loaded":
            self._loaded(*payload)
        elif kind == "provisional":
            self._provisional(*payload)
        elif kind == "load_error":
            path, e = payload
            self.loading = False
            if self._baseline is not None and self._settings_path and str(path) != str(self._settings_path):
                self._apply_snapshot(self._baseline)    # back to the photo still on screen
            self._suspend_autosave = False
            if self.provisional:
                self.provisional = False
                self.src = None
                for b in (self.save_btn, self.pick_btn):
                    b.setEnabled(True)
            self.canvas.set_message(f"Couldn't open {Path(path).name}")
            self.status.emit(f"Couldn't open {Path(path).name}: {e}")
        elif kind == "video_frame":
            self._show_video_frame(*payload)
        elif kind == "video_progress":
            d, n, t0 = payload
            el = time.time() - t0
            left = el / max(d, 1) * (n - d)
            self.status.emit(f"Saving the video... {d} of {n} frames ({d / max(n, 1) * 100:.0f}%), "
                             f"about {left / 60:.0f} min {left % 60:.0f} s left")
        elif kind == "video_saved":
            self._video_saved(*payload)
        elif kind == "save_progress":
            self.status.emit(f"Saving at full resolution... {payload * 100:.0f}%")
        elif kind == "saved":
            f, secs = payload
            self._saving = None
            self.save_btn.setEnabled(True)
            self.status.emit(f"Saved {Path(f).name} ({secs:.1f} s) in {Path(f).parent}")
            core.alog(f"Develop: saved {f} in {secs:.1f}s")
        elif kind == "to_gimp":
            self._saving = None
            self.gimp_btn.setEnabled(True)
            self.main.send_to_gimp([payload])
        elif kind == "save_error":
            self._saving = None
            self.save_btn.setEnabled(True)
            self.gimp_btn.setEnabled(True)
            self.status.emit(f"Saving failed: {payload}")
        elif kind == "render_error":
            self.status.emit(f"Preview problem: {payload} - details in the log.")

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Backslash and not e.isAutoRepeat():
            self.orig_chk.setChecked(True)
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Backslash and not e.isAutoRepeat():
            self.orig_chk.setChecked(False)
        else:
            super().keyReleaseEvent(e)

    def close(self):
        self.flush_settings()
        self.closing = True
        self.req_event.set()
