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
from . import develop_tools as DTL
from . import dustmap as DM
from .core import C, F, H, R
from .widgets import (Section, SliderRow, Bridge, PhotoCanvas, accent, button, hbox, hint,
                      np_to_qimage, scroll_panel)

Qt = QtCore.Qt

SWAPS = [("Red <> Blue", C.SWAP_RB), ("Red <> Green", [[0, 100, 0], [100, 0, 0], [0, 0, 100]]),
         ("Green <> Blue", [[100, 0, 0], [0, 0, 100], [0, 100, 0]]),
         ("R>G>B>R", [[0, 100, 0], [0, 0, 100], [100, 0, 0]]),
         ("R>B>G>R", [[0, 0, 100], [100, 0, 0], [0, 100, 0]]),
         ("No swap", [[100, 0, 0], [0, 100, 0], [0, 0, 100]])]
SAVE_FORMATS = {"TIFF (16-bit)": ".tif", "JPEG": ".jpg", "PNG (16-bit)": ".png",
                "Layers for GIMP / Krita (.ora)": ".ora"}
RETOUCH = ("spots", "spots_ref", "angle", "crop", "aspect")     # this photo's spots and crop
PER_PHOTO = ("wb", "temp", "tint", "exposure") + RETOUCH          # kept when a look is applied
DETAIL = ("nr_lum", "nr_color", "sharpen", "sharpen_radius", "sharpen_mask", "clarity", "texture", "dehaze",
          "auto_dust")
KEEP_ON_LOOK = PER_PHOTO + DETAIL                                  # a look changes colour, not these
ASPECTS = {"Original": "orig", "Free": None, "1:1": 1.0, "3:2": 1.5, "2:3": 2 / 3, "4:3": 4 / 3, "3:4": 0.75,
           "5:4": 1.25, "4:5": 0.8, "16:9": 16 / 9, "9:16": 9 / 16, "2:1": 2.0}
SPOT_KINDS = {"Heal": "heal", "Clone": "clone", "Dust shadow": "dust"}
ANALYSIS_SIZE = 900


def analysis_of(img):
    """The small copy automatic steps (Auto Levels, dehaze...) measure on."""
    h, w = img.shape[:2]
    s = min(1.0, ANALYSIS_SIZE / max(w, h))
    return C.to_float(cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA))


def _tip(row, text):
    for wdg in row.widgets():
        wdg.setToolTip(text)
    return row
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


def spots_in_result(p, W, H_, dust=()):
    """Where spots were removed, on the saved (straightened, cropped) photo: [(x, y, r)]."""
    ref = p.get("spots_ref") or (W, H_)
    same = R.place(0, 0, ref, W, H_) is not None
    pts = []
    for sp in (p.get("spots") or []) if same else []:
        q = R.place(sp.get("x", 0), sp.get("y", 0), ref, W, H_)
        if q is not None:
            pts.append((q[0], q[1], float(sp.get("r", 10)) * q[2]))
    pts += [(d[0], d[1], d[2]) for d in dust or []]
    if not pts:
        return []
    if same and not R.is_identity(W, H_, p.get("angle", 0), p.get("crop")):
        M, ow, oh = R.geometry(W, H_, float(p.get("angle", 0) or 0), p.get("crop"))
        xy = R.map_points(M, [(x, y) for x, y, _ in pts])
        pts = [(float(a), float(b), r) for (a, b), (_, _, r) in zip(xy, pts) if -r <= a <= ow + r and -r <= b <= oh + r]
    return pts


class DevelopTab(QtWidgets.QWidget):
    status = QtCore.Signal(str)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.params = C.default_params()
        self.action_steps, self.action_label = [], ""
        self.atn_actions, self.atn_path = [], ""
        self.src = None                  # the photo as the preview and colouring see it (spots fixed, cropped)
        self.base = None                 # the developed photo before spots and crop
        self.dust_spots = []             # the dust map's spots on this photo (base pixels)
        self.geom = None                 # (matrix, w, h) base -> src when straightened/cropped
        self.crop_mode = False           # showing the whole turned photo with the crop box
        self._crop_edit = None
        self.selected_spot = None
        self._spot_history = []
        self.prep_token = 0
        self._hist_key = None
        self._dust_stop = None           # set while a dust map is being made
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
        self.prep_timer = QtCore.QTimer(self)
        self.prep_timer.setSingleShot(True)
        self.prep_timer.setInterval(250)
        self.prep_timer.timeout.connect(self._reprep)
        self.spot_tool = DTL.SpotTool(self)
        self.crop_tool = DTL.CropTool(self)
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
        self.split_chk = QtWidgets.QCheckBox("Before/after")
        self.split_chk.setToolTip("Split view: left half before the look, right half with it")
        self.split_chk.toggled.connect(lambda _: self.request(True))
        bar.addWidget(self.split_chk)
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
        self.hist = DTL.Histogram()
        self.hist.toggled.connect(lambda _: self.request(True))
        self.panel.addWidget(self.hist)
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

        # --- spots and dust
        s = self._section("Spots and dust", open_=False)
        self.sec_spots = s
        self.spot_btn = button("Remove spots (click on the photo)", self.toggle_spot_tool)
        self.spot_btn.setCheckable(True)
        self.spot_btn.setToolTip("Click a spot to remove it. Drag a circle to move it; drag its dashed source "
                                 "circle to copy from somewhere else. Right-click or Delete removes one, "
                                 "[ and ] change the size, Ctrl+Z undoes. Shift+drag pans.")
        s.row(self.spot_btn)
        self.kind_box = QtWidgets.QComboBox()
        self.kind_box.addItems(list(SPOT_KINDS))
        self.kind_box.setToolTip("Heal: copies texture from nearby and matches it to the surroundings "
                                 "(most spots). Clone: copies exactly. Dust shadow: only lifts the "
                                 "darkening, keeping the detail underneath (sensor dust in sky or water).")
        self.kind_box.activated.connect(self._spot_kind_changed)
        s.row(self.kind_box, None, label="Type")
        self.size_row = _tip(SliderRow(s, "Size", 2, 300, core.load_state().get("spot_size", 20), "{:.0f} px", 20.0),
                             "Radius of new spots, in pixels of the full-size photo ([ and ] while removing)")
        self.size_row.moved.connect(lambda v: self.canvas.update())
        self.size_row.done.connect(self._size_done)
        s.row(button("Undo last", self.undo_spot, "Remove the last spot (Ctrl+Z)"),
              button("Clear spots", self.clear_spots, "Remove all of this photo's spots"), None)
        self.spots_lbl = hint("")
        s.row(self.spots_lbl)
        self.vis_chk = QtWidgets.QCheckBox("Find spots (show dust and specks)")
        self.vis_chk.setToolTip("Shows the photo as strong black-and-white local contrast, so faint dust "
                                "and specks stand out - like Lightroom's Visualize Spots")
        self.vis_chk.toggled.connect(lambda _: self.request(True))
        s.row(self.vis_chk)
        self.dust_chk = QtWidgets.QCheckBox("Remove sensor dust automatically (dust map)")
        self.dust_chk.setToolTip("Lift the shadows of the dust spots the dust map lists for this camera, "
                                 "in this photo and (Batch Develop) every photo you develop with these settings")
        self.dust_chk.toggled.connect(self._auto_dust_toggled)
        s.row(self.dust_chk)
        self.dustshow_chk = QtWidgets.QCheckBox("Show the dust map's spots")
        self.dustshow_chk.setToolTip("Yellow dotted circles where the dust map expects dust")
        self.dustshow_chk.toggled.connect(lambda on: self._show_dust_toggled(on))
        s.row(self.dustshow_chk)
        self.dustmap_lbl = hint("")
        s.row(self.dustmap_lbl)
        s.row(button("Make dust map...", self.make_dust_map,
                     "Pick photos from this camera with plain sky or a white wall, shot at f/11 or smaller "
                     "(more and more different photos = better). Unveil finds the dust that is in the same "
                     "place in all of them."),
              button("Delete map", self.delete_dust_map, "Forget the dust map for this camera and size"), None)

        # --- crop and straighten
        s = self._section("Crop and straighten", open_=False)
        self.sec_crop = s
        self.crop_btn = button("Crop (drag the box on the photo)", self.toggle_crop)
        self.crop_btn.setCheckable(True)
        self.crop_btn.setToolTip("Shows the whole photo with a crop box: drag its corners or edges, or drag "
                                 "inside it to move it. Click again (or Done) to see the result.")
        s.row(self.crop_btn)
        self.aspect_box = QtWidgets.QComboBox()
        self.aspect_box.addItems(list(ASPECTS))
        self.aspect_box.setToolTip("Shape of the crop. Original: the photo's own shape. Free: any shape.")
        self.aspect_box.activated.connect(self._aspect_changed)
        s.row(self.aspect_box, None, label="Shape")
        _tip(self._slider(s, "Straighten", "angle", -45, 45, "{:+.2f}°", 0.0, step=0.05),
             "Turn the photo (+ = clockwise). The crop shrinks so no empty corners show.")
        s.row(button("Auto straighten", self.auto_straighten, "Level the horizon or make buildings upright, "
                                                              "from the photo's long straight lines"),
              button("Reset crop", self.reset_crop, "No crop, no turning"),
              button("Done", lambda: self.toggle_crop(False)), None)
        self.crop_lbl = hint("")
        s.row(self.crop_lbl)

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

        # --- detail
        s = self._section("Detail", open_=False)
        _tip(self._slider(s, "Noise: brightness", "nr_lum", 0, 100, "{:.0f}", 0.0),
             "Smooths grain in brightness, keeping edges. Judge it at 100% zoom.")
        _tip(self._slider(s, "Noise: colour", "nr_color", 0, 100, "{:.0f}", 0.0),
             "Removes coloured speckles (common at high ISO)")
        _tip(self._slider(s, "Sharpen", "sharpen", 0, 150, "{:.0f}", 0.0),
             "Crisper fine detail (brightness only, so no colour fringes). Judge it at 100% zoom.")
        _tip(self._slider(s, "  radius", "sharpen_radius", 0.5, 3.0, "{:.1f} px", 1.0, step=0.1),
             "Size of the detail sharpened, in pixels of the full-size photo")
        _tip(self._slider(s, "  edges only", "sharpen_mask", 0, 100, "{:.0f}", 0.0),
             "Keep sharpening to edges, leaving smooth sky and skin alone")
        _tip(self._slider(s, "Clarity", "clarity", -100, 100),
             "Mid-size local contrast - foliage and clouds pop (negative: dreamy softness)")
        _tip(self._slider(s, "Texture", "texture", -100, 100),
             "Fine detail only, e.g. bark and leaves (negative: smoother)")
        _tip(self._slider(s, "Dehaze", "dehaze", -100, 100),
             "Removes haze and adds depth (negative adds haze)")
        s.row(hint("Noise and sharpening show their full effect at 100% zoom (key 1); zoomed out you see "
                   "what's left at that size."))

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
        self.layers_chk = QtWidgets.QCheckBox("Send to GIMP with layers")
        self.layers_chk.setChecked(bool(core.load_state().get("gimp_layers", False)))
        self.layers_chk.toggled.connect(lambda on: core.save_state({"gimp_layers": bool(on)}))
        self.layers_chk.setToolTip("Send a layered file (.ora) instead of a flat TIFF: the finished photo, "
                                   "the photo before the look, without spot removal, and the removed spots "
                                   "as a selection layer - for more work in GIMP or Krita")
        s.row(self.layers_chk)
        s.row(hint("Saves the full-resolution photo with this look, spots and crop. The original is never "
                   "changed. TIFF and PNG keep 16 bits for GIMP, Photoshop, Krita, Affinity and others; "
                   ".ora keeps layers (GIMP, Krita)."))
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
        if key == "angle":
            self._angle_changed(quick)
            return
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
        a = self.params.get("aspect") or "Original"
        self.aspect_box.setCurrentText(a if a in ASPECTS else "Original")
        self._update_spot_label()
        self._update_crop_label()
        for chk, k in ((self.mono_chk, "mono"), (self.auto_chk, "auto_levels"), (self.autocolor_chk, "auto_color"),
                       (self.dust_chk, "auto_dust")):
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
        keep = {k: copy.deepcopy(self.params[k]) for k in KEEP_ON_LOOK}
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
        look = {k: v for k, v in self.params.items() if k not in RETOUCH}      # a look has no spots or crop
        C.save_look(path, name, look, self.action_steps, about=f"Saved {time.strftime('%Y-%m-%d')}")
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
        keep = {k: copy.deepcopy(self.params[k]) for k in RETOUCH + ("auto_dust",)}
        self.params = C.default_params()
        self.params.update(keep)                  # spots and crop have their own Clear / Reset buttons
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
        self.selected_spot = None
        if self.base is not None and not self.loading:
            self._reprep()                      # pasted spots / crop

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
        if self._dust_stop is not None:
            out.append(("Making a dust map (Develop tab)", True))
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
        if self.crop_mode:
            self._leave_crop_mode(reprep=False)
        prep_params = copy.deepcopy(self.params)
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
                try:
                    dust = DM.spots_for(img, path)
                except Exception as e:
                    core.alog(f"Develop: dust map not used for {path}: {e}", "warning")
                    dust = []
                work = C.prepare(img, prep_params, dust if prep_params.get("auto_dust") else [])
                info["_base"], info["_dust"] = img, dust
                self.bridge.message.emit("loaded", (token, work, info, analysis_of(work), time.time() - t0))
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
        self.base, self.geom, self.dust_spots = None, None, []     # no spot editing on the camera preview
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
        self.base = info.pop("_base", None)
        self.dust_spots = info.pop("_dust", None) or []
        if self.base is None:                       # a video frame
            self.base = img
        self.prep_token += 1                        # anything prepared for the last photo is stale
        self.selected_spot = None
        self._spot_history = []
        self.src, self.src_info, self.analysis = img, info, an
        self._set_geom()
        self._update_spot_label()
        self._update_dust_label()
        self._update_crop_label()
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
        if self.geom is not None:
            bh, bw = self.base.shape[:2]
            rep += f", cropped from {bw} x {bh}"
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
            self._info_base = (info['name'], bits, rep.replace(f", cropped from {self.base.shape[1]} x {self.base.shape[0]}", ""))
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
        job = self._save_job()

        def work():
            t0 = time.time()
            try:
                self._write(job, f, src, progress=lambda x: self.bridge.message.emit("save_progress", x))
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
        for sec in (self.sec_spots, self.sec_crop):
            sec.setEnabled(not on)
            sec.setToolTip("Spots and crop are for photos (Detail and the look work on videos)" if on else "")
        if on:
            self.toggle_spot_tool(False)
            if self.crop_mode:
                self._leave_crop_mode(reprep=False)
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
        self.src = self.base = img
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
        ext = ".ora" if self.layers_chk.isChecked() else ".tif"
        f = out_dir / f"{stem}_{look}{ext}"
        if f.resolve() == src.resolve():
            f = out_dir / f"{stem}_{look}_2{ext}"
        job = self._save_job()
        self.gimp_btn.setEnabled(False)
        self._saving = str(f)

        def work():
            try:
                self._write(job, f, src)
                self.bridge.message.emit("to_gimp", str(f))
            except Exception as e:
                core.alog(f"Develop: send to GIMP failed: {e}", "error", exc=True)
                self.bridge.message.emit("save_error", e)
        self.status.emit("Saving a 16-bit TIFF for GIMP...")
        threading.Thread(target=work, daemon=True).start()

    # ================================================================ saving
    def _save_job(self):
        """Everything a background save needs, copied now (the controls may change meanwhile)."""
        params = self._eff_params(copy.deepcopy(self.params))
        return {"base": self.base, "params": params,
                "steps": C.build_steps(params, copy.deepcopy(self.action_steps)),
                "dust": list(self.dust_spots) if params.get("auto_dust") else [],
                "look": self.preset_box.currentText().replace("My look: ", "") or self.action_label or "look"}

    @staticmethod
    def _write(job, f, src, progress=None):
        """Spots, dust, crop, then the look at full size; saved as f (.ora: layers)."""
        f = Path(f)
        work = C.prepare(job["base"], job["params"], job["dust"])
        steps = job["steps"]
        ctx = C.measure(steps, analysis_of(work), work.shape[1])
        out = C.render_full(work, steps, ctx, progress=progress)
        if f.suffix.lower() != ".ora":
            C.save_result(f, out, src)
            return
        p = job["params"]
        layers = [(f"Unveil - {job['look']}", out, True),
                  ("Before the look (spots removed, cropped)", C.to_float(work), False)]
        spots = spots_in_result(p, job["base"].shape[1], job["base"].shape[0], job["dust"])
        if spots:
            plain = C.prepare(job["base"], dict(p, spots=[]), [])
            layers.append(("Without spot and dust removal", C.render_full(plain, steps, ctx), False))
            layers.append(("Removed spots (Layer > Transparency > Alpha to Selection)",
                           R.spot_mask(out.shape[1], out.shape[0], spots), False))
        R.save_ora(f, layers, merged=out)

    # ================================================================ spots
    def _base_wh(self):
        h, w = self.base.shape[:2]
        return w, h

    def _to_base(self, ix, iy):
        if self.geom is None:
            return float(ix), float(iy)
        p = R.map_points(self.geom[0], [(ix, iy)], inverse=True)[0]
        return float(p[0]), float(p[1])

    def _from_base(self, pts):
        if self.geom is None or not len(pts):
            return [(float(x), float(y)) for x, y in pts]
        return [(float(x), float(y)) for x, y in R.map_points(self.geom[0], pts)]

    def _set_geom(self):
        """The base -> preview transform for the photo now on screen."""
        self.geom = None
        if self.base is None or self.is_video():
            return
        W, H_ = self._base_wh()
        p = self.params
        if R.place(0, 0, p.get("spots_ref") or (W, H_), W, H_) is None:
            return
        crop = [0, 0, 1, 1] if self.crop_mode else p.get("crop")
        ang = float(p.get("angle", 0) or 0)
        if not R.is_identity(W, H_, ang, crop):
            self.geom = R.geometry(W, H_, ang, crop)

    def spot_view(self):
        """[(x, y, r, source x, source y, kind)] on the preview, one per spot (same order)."""
        if self.base is None:
            return []
        W, H_ = self._base_wh()
        ref = self.params.get("spots_ref") or (W, H_)
        out = []
        for sp in self.params.get("spots") or []:
            q = R.place(sp.get("x", 0), sp.get("y", 0), ref, W, H_)
            if q is None:
                out.append((-1e9, -1e9, 0, None, None, "heal"))
                continue
            kind = sp.get("kind", "heal")
            pts = [(q[0], q[1])]
            if kind != "dust" and "sx" in sp:
                qs = R.place(sp["sx"], sp["sy"], ref, W, H_)
                pts.append((qs[0], qs[1]))
            mp = self._from_base(pts)
            sx, sy = mp[1] if len(mp) > 1 else (None, None)
            out.append((mp[0][0], mp[0][1], float(sp.get("r", 10)) * q[2], sx, sy, kind))
        return out

    def dust_view(self):
        if not self.dust_spots:
            return []
        pts = self._from_base([(d[0], d[1]) for d in self.dust_spots])
        return [(x, y, d[2]) for (x, y), d in zip(pts, self.dust_spots)]

    def show_dust_spots(self):
        return self.dustshow_chk.isChecked()

    def spot_radius_px(self):
        return float(self.size_row.value())

    def _ref_scale(self):
        """(ref size, pixels of this photo per stored pixel); starts this photo's spot list if needed."""
        W, H_ = self._base_wh()
        p = self.params
        ref = p.get("spots_ref")
        q = R.place(0, 0, ref, W, H_) if ref else None
        if q is None:
            if p.get("spots"):
                core.alog("Develop: spots made on a photo of another shape were dropped")
            p["spots"], p["spots_ref"] = [], [W, H_]
            return p["spots_ref"], 1.0
        return ref, q[2]

    def add_spot(self, ix, iy):
        if self.base is None:
            return
        bx, by = self._to_base(ix, iy)
        W, H_ = self._base_wh()
        if not (0 <= bx < W and 0 <= by < H_):
            return
        _, k = self._ref_scale()
        r = self.spot_radius_px()
        kind = SPOT_KINDS.get(self.kind_box.currentText(), "heal")
        sp = {"x": round((bx - W / 2) / k, 2), "y": round((by - H_ / 2) / k, 2), "r": round(r / k, 2), "kind": kind}
        if kind != "dust":
            self._find_source(sp, bx, by, r, k)
        self.params.setdefault("spots", []).append(sp)
        self.selected_spot = len(self.params["spots"]) - 1
        self._spot_history.append(("add", None))
        core.alog(f"Develop: {kind} spot at {bx:.0f},{by:.0f} r {r:.0f}")
        self._spots_changed()

    def _find_source(self, sp, bx, by, r, k):
        W, H_ = self._base_wh()
        avoid = [(v[0], v[1], v[2]) for v in self._spots_base() if v is not None]
        sx, sy = R.find_source(self.base, bx, by, r, avoid)
        sp["sx"], sp["sy"] = round((sx - W / 2) / k, 2), round((sy - H_ / 2) / k, 2)

    def _spots_base(self):
        W, H_ = self._base_wh()
        ref = self.params.get("spots_ref") or (W, H_)
        out = []
        for sp in self.params.get("spots") or []:
            q = R.place(sp.get("x", 0), sp.get("y", 0), ref, W, H_)
            out.append(None if q is None else (q[0], q[1], float(sp.get("r", 10)) * q[2]))
        return out

    def select_spot(self, i):
        self.selected_spot = i
        sp = (self.params.get("spots") or [])[i]
        inv = {v: k for k, v in SPOT_KINDS.items()}
        self.kind_box.setCurrentText(inv.get(sp.get("kind", "heal"), "Heal"))
        _, k = self._ref_scale()
        self.size_row.set_value(float(sp.get("r", 10)) * k)
        self.canvas.update()

    def move_spot(self, i, which, x, y):
        spots = self.params.get("spots") or []
        if not (0 <= i < len(spots)):
            return
        bx, by = self._to_base(x, y)
        W, H_ = self._base_wh()
        _, k = self._ref_scale()
        keys = ("x", "y") if which == "spot" else ("sx", "sy")
        self._spot_history.append(("edit", (i, copy.deepcopy(spots[i]))))
        spots[i][keys[0]] = round((bx - W / 2) / k, 2)
        spots[i][keys[1]] = round((by - H_ / 2) / k, 2)
        self._spots_changed()

    def delete_spot(self, i, *_):
        spots = self.params.get("spots") or []
        if 0 <= i < len(spots):
            self._spot_history.append(("delete", (i, spots.pop(i))))
            self.selected_spot = None
            self._spots_changed()

    def undo_spot(self, *_):
        spots = self.params.setdefault("spots", [])
        if not self._spot_history:
            if spots:
                spots.pop()
                self.selected_spot = None
                self._spots_changed()
            return
        what, data = self._spot_history.pop()
        if what == "add" and spots:
            spots.pop()
        elif what == "delete":
            spots.insert(min(data[0], len(spots)), data[1])
        elif what == "edit" and data[0] < len(spots):
            spots[data[0]] = data[1]
        elif what == "clear":
            spots[:] = data
        self.selected_spot = None
        self._spots_changed()

    def clear_spots(self, *_):
        spots = self.params.get("spots") or []
        if not spots:
            return
        self._spot_history.append(("clear", copy.deepcopy(spots)))
        self.params["spots"] = []
        self.selected_spot = None
        self._spots_changed()
        self.status.emit("Spots cleared (Undo last brings them back).")

    def change_spot_size(self, f):
        spots = self.params.get("spots") or []
        if self.selected_spot is not None and self.selected_spot < len(spots):
            sp = spots[self.selected_spot]
            self._spot_history.append(("edit", (self.selected_spot, copy.deepcopy(sp))))
            sp["r"] = round(max(1.0, float(sp.get("r", 10)) * f), 2)
            _, k = self._ref_scale()
            self.size_row.set_value(sp["r"] * k)
            self._spots_changed()
        else:
            self.size_row.set_value(min(300.0, max(2.0, self.spot_radius_px() * f)))
            core.save_state({"spot_size": self.spot_radius_px()})

    def _size_done(self, v):
        core.save_state({"spot_size": float(v)})
        spots = self.params.get("spots") or []
        if self.selected_spot is not None and self.selected_spot < len(spots) and self.base is not None:
            _, k = self._ref_scale()
            sp = spots[self.selected_spot]
            self._spot_history.append(("edit", (self.selected_spot, copy.deepcopy(sp))))
            sp["r"] = round(float(v) / k, 2)
            self._spots_changed()
        self.canvas.update()

    def _spot_kind_changed(self, *_):
        spots = self.params.get("spots") or []
        if self.selected_spot is None or self.selected_spot >= len(spots) or self.base is None:
            return
        sp = spots[self.selected_spot]
        kind = SPOT_KINDS.get(self.kind_box.currentText(), "heal")
        if kind == sp.get("kind"):
            return
        self._spot_history.append(("edit", (self.selected_spot, copy.deepcopy(sp))))
        sp["kind"] = kind
        if kind != "dust" and "sx" not in sp:
            ref, k = self._ref_scale()
            W, H_ = self._base_wh()
            self._find_source(sp, W / 2 + sp["x"] * k, H_ / 2 + sp["y"] * k, float(sp["r"]) * k, k)
        self._spots_changed()

    def _spots_changed(self):
        self._update_spot_label()
        self.canvas.update()
        self._reprep()

    def _update_spot_label(self):
        spots = self.params.get("spots") or []
        if not spots:
            self.spots_lbl.setText("No spots removed. Click 'Remove spots', then click each spot on the photo.")
            return
        kinds = {}
        for sp in spots:
            kinds[sp.get("kind", "heal")] = kinds.get(sp.get("kind", "heal"), 0) + 1
        inv = {v: k.lower() for k, v in SPOT_KINDS.items()}
        self.spots_lbl.setText(f"{len(spots)} spot{'s' if len(spots) != 1 else ''} removed (" +
                               ", ".join(f"{n} {inv.get(k, k)}" for k, n in kinds.items()) + ").")

    def toggle_spot_tool(self, on=None):
        on = self.spot_btn.isChecked() if on is None else bool(on)
        if on and (self.base is None or self.is_video()):
            on = False
        self.spot_btn.blockSignals(True)
        self.spot_btn.setChecked(on)
        self.spot_btn.blockSignals(False)
        if on:
            if self.crop_mode:
                self._leave_crop_mode()
            self.canvas.set_tool(self.spot_tool)
            self.canvas.setFocus()
            self.status.emit("Click each spot to remove it. Shift+drag pans, [ ] size, right-click removes, "
                             "Esc ends.")
        elif self.canvas.tool is self.spot_tool:
            self.canvas.set_tool(None)
            self.selected_spot = None

    # ================================================================ dust
    def _auto_dust_toggled(self, on):
        self.params["auto_dust"] = bool(on)
        if on and not self.dust_spots and self.base is not None:
            self.status.emit("There's no dust map for this camera and photo size yet - use Make dust map.")
        self._update_dust_label()
        self._reprep()

    def _show_dust_toggled(self, on):
        if on and self.canvas.tool is None and self.base is not None and not self.crop_mode:
            self.toggle_spot_tool(True)
        self.canvas.update()

    def _update_dust_label(self):
        if self.base is None or self.is_video():
            self.dustmap_lbl.setText("")
            return
        path = self.src_info.get("path")
        W, H_ = self._base_wh()
        try:
            m = DM.find_map(W, H_, DM.orientation(path), DM.camera_model(path)) if path else None
        except Exception:
            m = None
        if m is None and not self.dust_spots:
            self.dustmap_lbl.setText("No dust map for this camera and photo size yet.")
        else:
            on = " - removed" if self.params.get("auto_dust") else " - tick the box above to remove them"
            self.dustmap_lbl.setText(f"Dust map: {DM.describe(m) if m else 'found'}. "
                                     f"{len(self.dust_spots)} spots fall on this photo{on}.")

    def make_dust_map(self, *_):
        if getattr(self, "_dust_stop", None) is not None:
            self._dust_stop.set()
            return
        start = str(Path(self.src_info["path"]).parent) if self.src_info.get("path") else ""
        exts = " ".join(f"*{e}" for e in sorted(core.PHOTO_EXTS))
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Photos for the dust map (plain sky or wall, f/11 or smaller, same camera)", start,
            f"Photos ({exts});;All files (*)")
        if not files:
            return
        if len(files) < DM.MIN_PHOTOS:
            QtWidgets.QMessageBox.information(self, "Dust map", f"Pick at least {DM.MIN_PHOTOS} photos "
                                              "(10 or more different scenes works best).")
            return
        mp = core.load_settings().get("map")
        mp = mp if mp and Path(mp).is_file() else None
        self._dust_stop = threading.Event()
        stop = self._dust_stop
        core.alog(f"Develop: making a dust map from {len(files)} photos")

        def work():
            try:
                res = DM.build(files, mp, progress=lambda i, n, name: self.bridge.message.emit(
                    "dust_progress", (i, n, name)), stop=stop)
                self.bridge.message.emit("dustmap", (res, None))
            except Exception as e:
                core.alog(f"Dust map failed: {e}", "error", exc=True)
                self.bridge.message.emit("dustmap", ([], e))
        threading.Thread(target=work, daemon=True).start()

    def _dustmap_done(self, res, err):
        self._dust_stop = None
        if err:
            self.status.emit(f"Making the dust map failed: {err}")
            return
        notes = [note for _, note in res] or ["No photos could be read."]
        QtWidgets.QMessageBox.information(self, "Dust map", "\n".join(notes) +
                                          "\n\nTick 'Remove sensor dust automatically' to use it.")
        self.status.emit("Dust map ready.")
        self._refresh_dust()

    def _refresh_dust(self):
        """Look the dust map up again for the photo on screen (after making or deleting one)."""
        if self.base is None or self.is_video():
            return
        base, path = self.base, self.src_info.get("path")

        def work():
            try:
                sp = DM.spots_for(base, path)
            except Exception:
                sp = []
            self.bridge.message.emit("dust_spots", (path, sp))
        threading.Thread(target=work, daemon=True).start()

    def delete_dust_map(self, *_):
        if self.base is None:
            return
        path = self.src_info.get("path")
        W, H_ = self._base_wh()
        m = DM.find_map(W, H_, DM.orientation(path), DM.camera_model(path)) if path else None
        if m is None:
            QtWidgets.QMessageBox.information(self, "Dust map", "There's no dust map for this photo's camera and size.")
            return
        if QtWidgets.QMessageBox.question(self, "Dust map", f"Delete the dust map {DM.describe(m)}?") \
                != QtWidgets.QMessageBox.Yes:
            return
        DM.remove(m)
        self.dust_spots = []
        self._update_dust_label()
        self._reprep()

    # ================================================================ crop
    def toggle_crop(self, on=None):
        on = self.crop_btn.isChecked() if on is None else bool(on)
        if on and (self.base is None or self.is_video()):
            on = False
        if not on:
            self._leave_crop_mode()
            return
        self.crop_btn.blockSignals(True)
        self.crop_btn.setChecked(True)
        self.crop_btn.blockSignals(False)
        self.toggle_spot_tool(False)
        W, H_ = self._base_wh()
        self._ref_scale()
        p = self.params
        ang = float(p.get("angle", 0) or 0)
        ar = self.crop_aspect()
        self._crop_edit = list(p["crop"]) if p.get("crop") else (
            R.auto_crop(W, H_, ang, ar) if (abs(ang) > 1e-3 or (ar and abs(ar - W / H_) > 1e-3)) else [0, 0, 1, 1])
        self.crop_mode = True
        self.canvas.set_tool(self.crop_tool)
        self.canvas.setFocus()
        self.status.emit("Drag the box's corners or edges, or drag inside it. Done (or Esc) shows the result.")
        self._reprep()

    def _leave_crop_mode(self, reprep=True):
        self.crop_btn.blockSignals(True)
        self.crop_btn.setChecked(False)
        self.crop_btn.blockSignals(False)
        was = self.crop_mode
        self.crop_mode = False
        self._crop_edit = None
        if self.canvas.tool is self.crop_tool:
            self.canvas.set_tool(None)
        if was and reprep:
            self._reprep()

    def crop_rect(self):
        return self._crop_edit or [0, 0, 1, 1]

    def crop_aspect(self):
        a = ASPECTS.get(self.aspect_box.currentText(), "orig")
        if a == "orig":
            if self.base is None:
                return None
            W, H_ = self._base_wh()
            return W / H_
        return a

    def set_crop(self, rect, final=False):
        self._crop_edit = list(rect)
        if final and self.base is not None:
            W, H_ = self._base_wh()
            ang = float(self.params.get("angle", 0) or 0)
            rect = R.fit_crop(W, H_, ang, rect)
            self._crop_edit = rect
            full = [round(v, 5) for v in rect] == [0, 0, 1, 1] and abs(ang) < 1e-3
            self.params["crop"] = None if full else [round(float(v), 6) for v in rect]
            self._update_crop_label()
            self.autosave_timer.start()
        self.canvas.update()

    def _aspect_changed(self, *_):
        self.params["aspect"] = self.aspect_box.currentText()
        if self.base is None:
            return
        ar = self.crop_aspect()
        W, H_ = self._base_wh()
        ang = float(self.params.get("angle", 0) or 0)
        self._ref_scale()
        if ar is not None:
            if abs(ar - W / H_) < 1e-3 and abs(ang) < 1e-3 and not self.crop_mode:
                self.params["crop"] = None
            else:
                self.params["crop"] = [round(float(v), 6) for v in R.auto_crop(W, H_, ang, ar)]
        if self.crop_mode:
            self._crop_edit = list(self.params["crop"] or [0, 0, 1, 1])
            self.canvas.update()
            self._update_crop_label()
            self.autosave_timer.start()
        else:
            self._reprep()

    def _angle_changed(self, quick):
        if self.base is None:
            return
        W, H_ = self._base_wh()
        self._ref_scale()
        ang = float(self.params.get("angle", 0) or 0)
        if self.params.get("crop"):
            self.params["crop"] = [round(float(v), 6) for v in R.fit_crop(W, H_, ang, self.params["crop"])]
        if self.crop_mode:
            ar = self.crop_aspect()
            self._crop_edit = list(self.params["crop"]) if self.params.get("crop") else (
                R.auto_crop(W, H_, ang, ar) if abs(ang) > 1e-3 else [0, 0, 1, 1])
        self._update_crop_label()
        if quick:
            self.prep_timer.start()
        else:
            self._reprep()

    def auto_straighten(self, *_):
        if self.base is None or self.is_video():
            return
        a = R.auto_straighten(self.base)
        if a is None:
            self.status.emit("Couldn't find a clear horizon or upright lines to level by.")
            return
        self.params["angle"] = float(a)
        self.sliders["angle"].set_value(float(a))
        self.status.emit(f"Turned {a:+.2f}° to level the photo.")
        core.alog(f"Develop: auto straighten {a:+.2f}")
        self._angle_changed(False)

    def reset_crop(self, *_):
        self.params.update(angle=0.0, crop=None, aspect="Original")
        self.sliders["angle"].set_value(0.0)
        self.aspect_box.setCurrentText("Original")
        if self.crop_mode:
            self._crop_edit = [0, 0, 1, 1]
        self._update_crop_label()
        self._reprep()

    def _update_crop_label(self):
        if self.base is None:
            self.crop_lbl.setText("")
            return
        W, H_ = self._base_wh()
        p = self.params
        ang = float(p.get("angle", 0) or 0)
        crop = self._crop_edit if self.crop_mode else p.get("crop")
        if R.place(0, 0, p.get("spots_ref") or (W, H_), W, H_) is None:
            self.crop_lbl.setText("The crop was made on a photo of another shape and isn't used here.")
        elif R.is_identity(W, H_, ang, crop):
            self.crop_lbl.setText(f"Not cropped ({W} x {H_}).")
        else:
            _, ow, oh = R.geometry(W, H_, ang, crop)
            self.crop_lbl.setText(f"Result {ow} x {oh} from {W} x {H_}" + (f", turned {ang:+.2f}°" if abs(ang) > 1e-3 else ""))

    # ================================================================ prepared photo
    def _reprep(self):
        """Redo spots / dust / crop on the developed photo (in the background)."""
        self.prep_timer.stop()
        if self.base is None or self.loading or self.provisional or self.is_video():
            return
        self.prep_token += 1
        token = self.prep_token
        base = self.base
        p = copy.deepcopy(self.params)
        dust = list(self.dust_spots) if p.get("auto_dust") else []
        if self.crop_mode:
            p["crop"] = [0, 0, 1, 1]
        self.autosave_timer.start()

        def work():
            try:
                img = C.prepare(base, p, dust)
                self.bridge.message.emit("prepared", (token, base, img, analysis_of(img)))
            except Exception as e:
                core.alog(f"Develop: spots/crop failed: {e}", "error", exc=True)
                self.bridge.message.emit("render_error", e)
        threading.Thread(target=work, daemon=True).start()

    def _prepared(self, token, base, img, an):
        if token != self.prep_token or base is not self.base:
            return
        old = self.canvas.size_img
        self.src, self.analysis = img, an
        self.src_ver += 1
        self.levels = {}
        with self.ctx_lock:
            self.ctx_cache = (None, None)
        self._set_geom()
        h, w = img.shape[:2]
        self.canvas.set_photo_size(w, h, keep=(old == (w, h)))
        self._update_crop_label()
        ib = getattr(self, "_info_base", None)
        if ib:
            name, bits, rep = ib
            bh, bw = self.base.shape[:2]
            crop = f", cropped from {bw} x {bh}" if self.geom is not None and not self.crop_mode else ""
            self._set_info(f"{name}  -  {w} x {h}, {bits}-bit{rep}{crop}")
        self.request(True)

    @staticmethod
    def _visualize(part, width_scaled):
        """Strong black-and-white local contrast: dust and specks stand out."""
        f = C.to_float(part)
        lum = cv2.GaussianBlur(f.mean(2), (0, 0), 0.8)            # tame the grain a little
        sig = max(1.5, 0.003 * width_scaled)
        bg = cv2.GaussianBlur(lum, (0, 0), sig)
        v = np.clip(0.5 + 5.0 * (lum / np.maximum(bg, 1e-3) - 1), 0, 1).astype(np.float32)
        return np.repeat(v[..., None], 3, axis=2)

    def _histogram(self, r):
        an, src = r.get("an"), r.get("src")
        if an is None or src is None:
            return
        steps = [] if r["original"] else C.build_steps(r["params"], r["steps"])
        key = (r["ver"], json.dumps(steps, sort_keys=True, default=str))
        if key == self._hist_key:
            return
        self._hist_key = key
        ctx = self._ctx(steps) if steps else {}
        w = src.shape[1]
        out = C.run_steps(an, steps, dict(ctx, scale=an.shape[1] / max(w, 1), full_width=w)) if steps else an
        self.bridge.message.emit("hist", DTL.histogram(out))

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
                        "original": self.orig_chk.isChecked(), "src": self.src, "ver": self.src_ver,
                        "split": self.split_chk.isChecked(), "outclip": self.hist.show_clip,
                        "visualize": self.vis_chk.isChecked(), "an": self.analysis}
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
        if r.get("visualize"):
            out = self._visualize(lv[b0:b1, a0:a1], w * scale)
        elif steps:
            out = self._run_cached(lv, (b0, b1, a0, a1), steps, ctx,
                                   key=(r["ver"], round(scale, 6), a0, b0, a1, b1), slot=q)
        else:
            out = C.to_float(lv[b0:b1, a0:a1])
        out = out[sy0 - b0:sy0 - b0 + (sy1 - sy0), sx0 - a0:sx0 - a0 + (sx1 - sx0)]
        dw, dh = max(1, int(round(vw * z))), max(1, int(round(vh * z)))
        interp = cv2.INTER_NEAREST if z >= 2 and q == 1 else cv2.INTER_LINEAR
        if out.shape[1] != dw or out.shape[0] != dh:
            out = cv2.resize(out, (dw, dh), interpolation=interp)
        if r.get("outclip") and steps and not r.get("visualize"):
            hi = (out >= 0.998).any(axis=2)
            lo = (out <= 0.002).all(axis=2)
            out = out.copy()
            out[hi] = (1.0, 0.15, 0.15)
            out[lo] = (0.15, 0.35, 1.0)
        if r.get("split") and steps and not r.get("visualize"):
            before = C.to_float(lv[sy0:sy1, sx0:sx1])
            if before.shape[1] != dw or before.shape[0] != dh:
                before = cv2.resize(before, (dw, dh), interpolation=interp)
            mid = int(round((cw / 2 - max(0, (cw - dw) // 2))))
            mid = min(max(mid, 0), dw)
            out = out.copy()
            out[:, :mid] = before[:, :mid]
            if 0 < mid < dw:
                out[:, mid] = 1.0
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
                if not r["quick"]:
                    self._histogram(r)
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
        elif kind == "prepared":
            self._prepared(*payload)
        elif kind == "hist":
            self.hist.set_data(*payload)
        elif kind == "dustmap":
            self._dustmap_done(*payload)
        elif kind == "dust_progress":
            i, n, name = payload
            self.status.emit(f"Making the dust map... photo {min(i + 1, n)} of {n} {name}")
        elif kind == "dust_spots":
            path, spots = payload
            if str(path) == str(self.src_info.get("path")):
                self.dust_spots = spots
                self._update_dust_label()
                if self.params.get("auto_dust"):
                    self._reprep()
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
        if e.key() == Qt.Key_Escape and (self.crop_mode or self.canvas.tool is not None):
            if self.crop_mode:
                self.toggle_crop(False)
            else:
                self.toggle_spot_tool(False)
            return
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
        if self._dust_stop is not None:
            self._dust_stop.set()
        self.flush_settings()
        self.closing = True
        self.req_event.set()
