"""The Color tab of IR Hotpixel Cleaner: load a photo, try colour looks with a
live full-resolution preview, import Photoshop actions, save the result.

Built by IR_Hotpixel_Cleaner.pyw (build_color_tab); all image work is in ir_color.py.
"""
import copy
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import ir_color as C

PHOTO_EXTS = C.IMAGE_EXTS


class ColorTab:
    def __init__(self, G, root, nb, tk, ttk):
        self.G, self.root, self.tk, self.ttk = G, root, tk, ttk
        self.alog = G.alog
        self.P = G.PALETTE
        self.params = C.default_params()
        self.action_steps = []           # steps imported from a Photoshop action
        self.action_label = ""
        self.atn_actions = []            # [(name, steps)] of the loaded .atn set
        self.src = None                  # full-resolution photo (uint16/uint8 RGB)
        self.src_info = {}
        self.analysis = None             # small float copy for Auto Levels
        self.levels = {}                 # zoom -> downscaled copy
        self.zoom = 1.0
        self.fit_mode = True
        self.ox = self.oy = 0.0          # image coordinates of the view's top-left
        self.show_original = tk.BooleanVar(value=False)
        self.picking = False
        self.photo = None
        self.vars = {}                   # param key -> (tk var, default, fmt label)
        self.req = None
        self.req_event = threading.Event()
        self.req_lock = threading.Lock()
        self.results = queue.Queue()
        self.ctx_cache = (None, None)
        self.last_full = 0.0
        self.full_timer = None
        self.closing = False
        self.drag = None
        self.loading = False
        self._suspend = False

        self.frame = ttk.Frame(nb, padding=(6, 6, 6, 6))
        nb.add(self.frame, text="Color")
        self._build()
        threading.Thread(target=self._render_loop, daemon=True).start()
        root.after(30, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        tk, ttk, P = self.tk, self.ttk, self.P
        f = self.frame
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)
        split = ttk.PanedWindow(f, orient="horizontal")
        split.grid(row=0, column=0, sticky="nsew")

        # preview side
        left = ttk.Frame(split)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        bar = ttk.Frame(left)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
        ttk.Button(bar, text="Open photo...", command=self._log("Color: open", self.open_dialog)).pack(side="left")
        for txt, cmd in (("Fit", self.zoom_fit), ("100%", lambda: self.set_zoom(1.0)),
                         ("200%", lambda: self.set_zoom(2.0))):
            ttk.Button(bar, text=txt, width=5, command=cmd).pack(side="left", padx=(6, 0))
        ttk.Checkbutton(bar, text="Show original", variable=self.show_original,
                        command=lambda: self.request(full=True)).pack(side="left", padx=(10, 0))
        self.zoom_lbl = ttk.Label(bar, text="", style="Hint.TLabel")
        self.zoom_lbl.pack(side="left", padx=(10, 0))
        self.info_lbl = ttk.Label(bar, text="No photo loaded", style="Hint.TLabel")
        self.info_lbl.pack(side="right")

        self.canvas = tk.Canvas(left, background="#121317", highlightthickness=0, borderwidth=0,
                                cursor="fleur")
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.vbar = ttk.Scrollbar(left, orient="vertical", command=self._yview)
        self.hbar = ttk.Scrollbar(left, orient="horizontal", command=self._xview)
        self.vbar.grid(row=1, column=1, sticky="ns")
        self.hbar.grid(row=2, column=0, sticky="ew")
        self.status = ttk.Label(left, text="Open a photo (or drag one onto this tab) to start.",
                                style="Hint.TLabel")
        self.status.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.msg_item = self.canvas.create_text(20, 20, anchor="nw", fill=P["muted"], font=self.G.FONTS["ui"],
                                                text="Open a photo, or drag a photo from your file manager here.\n"
                                                     "Cleaned TIFF/DNG files, NEF, JPEG and PNG all work.")
        c = self.canvas
        c.bind("<Configure>", lambda e: self._on_resize())
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._motion)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Double-Button-1>", self._double)
        c.bind("<MouseWheel>", self._wheel)
        c.bind("<Button-4>", self._wheel)
        c.bind("<Button-5>", self._wheel)
        c.bind("<Enter>", lambda e: c.focus_set())
        c.bind("<Key-f>", lambda e: self.zoom_fit())
        c.bind("<Key-1>", lambda e: self.set_zoom(1.0))
        c.bind("<Key-2>", lambda e: self.set_zoom(2.0))
        split.add(left, weight=1)

        # controls side
        right = ttk.Frame(split)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        box = self.G.make_scroll_frame(tk, ttk, right, padding=(6, 0, 10, 6))
        box.grid(row=0, column=0, sticky="nsew")
        box.canvas.configure(width=390)
        self.panel = box.inner
        self.panel.columnconfigure(0, weight=1)
        split.add(right, weight=0)
        self._build_controls()

    def _log(self, what, fn):
        def run(*a):
            self.alog(f"Clicked: {what}")
            return fn(*a)
        return run

    def _section(self, title):
        ttk = self.ttk
        lf = ttk.LabelFrame(self.panel, text=title, padding=(8, 4, 8, 8))
        lf.grid(row=len(self.panel.grid_slaves()), column=0, sticky="ew", pady=(0, 8))
        lf.columnconfigure(1, weight=1)
        return lf

    def _slider(self, parent, label, key, lo, hi, fmt="{:+.0f}", default=0.0, step=None):
        """A labelled slider bound to params[key] ('a.b.c' paths allowed)."""
        tk, ttk = self.tk, self.ttk
        r = len(parent.grid_slaves(column=0))
        ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", padx=(0, 6))
        var = tk.DoubleVar(value=self._get(key))
        val = ttk.Label(parent, width=7, anchor="e")
        val.grid(row=r, column=2, sticky="e")

        def changed(*_):
            x = float(var.get())
            if step:
                x = round(x / step) * step
            val.config(text=fmt.format(x))
            if not self._suspend:
                self._set(key, x)
                self.request(full=False)
        sc = ttk.Scale(parent, from_=lo, to=hi, variable=var, command=lambda *_: changed())
        sc.grid(row=r, column=1, sticky="ew", pady=1)
        sc.bind("<ButtonRelease-1>", lambda e: self.request(full=True))
        for w in (val,):
            w.bind("<Double-Button-1>", lambda e: (var.set(default), changed(), self.request(full=True)))
        val.config(text=fmt.format(float(var.get())))
        self.vars[key] = (var, default, val, fmt)
        return sc

    def _get(self, key):
        node = self.params
        for k in key.split("."):
            node = node[int(k)] if isinstance(node, list) else node[k]
        return node

    def _set(self, key, x):
        parts = key.split(".")
        node = self.params
        for k in parts[:-1]:
            node = node[int(k)] if isinstance(node, list) else node[k]
        last = parts[-1]
        if isinstance(node, list):
            node[int(last)] = x
        else:
            node[last] = x

    def _build_controls(self):
        tk, ttk = self.tk, self.ttk
        # --- looks
        s = self._section("Look")
        self.preset_var = tk.StringVar(value=C.BUILTIN_PRESETS[0]["name"])
        self.preset_box = ttk.Combobox(s, textvariable=self.preset_var, state="readonly")
        self.preset_box.grid(row=0, column=0, columnspan=3, sticky="ew")
        self.preset_box.bind("<<ComboboxSelected>>", lambda e: self.apply_preset(self.preset_var.get()))
        b = ttk.Frame(s)
        b.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Button(b, text="Save look...", command=self._log("Color: save look", self.save_look)).pack(side="left")
        ttk.Button(b, text="Delete look", command=self._log("Color: delete look", self.delete_look)).pack(
            side="left", padx=(6, 0))
        ttk.Button(b, text="Reset all", command=self._log("Color: reset", self.reset_all)).pack(side="right")
        self.about_lbl = ttk.Label(s, style="Hint.TLabel", wraplength=340, justify="left")
        self.about_lbl.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self._fill_presets()

        # --- Photoshop action
        s = self._section("Photoshop action (.atn)")
        b = ttk.Frame(s)
        b.grid(row=0, column=0, columnspan=3, sticky="ew")
        ttk.Button(b, text="Load action file...", command=self._log("Color: load atn", self.load_atn_dialog)).pack(
            side="left")
        ttk.Button(b, text="Remove", command=self._log("Color: clear action", self.clear_action)).pack(
            side="left", padx=(6, 0))
        self.atn_var = tk.StringVar()
        self.atn_box = ttk.Combobox(s, textvariable=self.atn_var, state="disabled")
        self.atn_box.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.atn_box.bind("<<ComboboxSelected>>", lambda e: self.choose_action(self.atn_var.get()))
        self.steps_tree = ttk.Treeview(s, columns=("step",), show="tree", height=4, selectmode="browse")
        self.steps_tree.column("#0", width=28, stretch=False)
        self.steps_tree.column("step", width=300, stretch=True)
        self.steps_tree.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        self.steps_tree.tag_configure("off", foreground=self.P["muted"])
        self.steps_tree.bind("<Double-Button-1>", self._toggle_step)
        self.steps_tree.bind("<space>", self._toggle_step)
        ttk.Label(s, style="Hint.TLabel", wraplength=340, justify="left",
                  text="Runs after white balance and before the sliders below. Double-click a step to "
                       "turn it off or on. Layer, blur and selection steps are skipped.").grid(
            row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # --- white balance / exposure
        s = self._section("White balance and exposure")
        b = ttk.Frame(s)
        b.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 4))
        self.pick_btn = ttk.Button(b, text="Pick neutral (click the photo)",
                                   command=self._log("Color: pick neutral", self.toggle_pick))
        self.pick_btn.pack(side="left")
        ttk.Button(b, text="As shot", command=self._log("Color: WB as shot", self.reset_wb)).pack(
            side="left", padx=(6, 0))
        r = len(s.grid_slaves(column=0))
        ttk.Label(s, text="RAW files").grid(row=r, column=0, sticky="w")
        self.rawwb_var = tk.StringVar(value=self._raw_wb_name(self.G.current_raw_wb()
                                                              if hasattr(self.G, "current_raw_wb") else "as-shot"))
        rw = ttk.Combobox(s, textvariable=self.rawwb_var, values=list(self.G.RAW_WB_CHOICES), state="readonly")
        rw.grid(row=r, column=1, columnspan=2, sticky="ew", pady=(0, 4))
        rw.bind("<<ComboboxSelected>>", lambda e: self._raw_wb_changed())
        self._slider(s, "Temperature", "temp", -100, 100)
        self._slider(s, "Tint", "tint", -100, 100)
        self._slider(s, "Exposure", "exposure", -3, 3, "{:+.2f} EV", 0.0)
        ttk.Label(s, style="Hint.TLabel", wraplength=340, justify="left",
                  text="For colour infrared, pick foliage or a grey card before swapping channels.").grid(
            row=10, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # --- channel mixer
        s = self._section("Channel swap / mixer")
        q = ttk.Frame(s)
        q.grid(row=0, column=0, columnspan=3, sticky="ew")
        swaps = [("Red <> Blue", C.SWAP_RB), ("Red <> Green", [[0, 100, 0], [100, 0, 0], [0, 0, 100]]),
                 ("Green <> Blue", [[100, 0, 0], [0, 0, 100], [0, 100, 0]]),
                 ("R>G>B>R", [[0, 100, 0], [0, 0, 100], [100, 0, 0]]),
                 ("R>B>G>R", [[0, 0, 100], [100, 0, 0], [0, 100, 0]]),
                 ("No swap", [[100, 0, 0], [0, 100, 0], [0, 0, 100]])]
        for i, (txt, m) in enumerate(swaps):
            ttk.Button(q, text=txt, command=self._log(f"Color: swap {txt}", lambda m=m: self.set_mixer(m))).grid(
                row=i // 3, column=i % 3, sticky="ew", padx=(0 if i % 3 == 0 else 4, 0), pady=(0, 4))
        for i in range(3):
            q.columnconfigure(i, weight=1)
        self._slider(s, "Swap amount", "swap_amount", 0, 100, "{:.0f}%", 100.0)
        self.adv_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(s, text="Show all mixer sliders", variable=self.adv_var,
                        command=self._toggle_adv).grid(row=20, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.adv = ttk.Frame(s)
        self.adv.columnconfigure(1, weight=1)
        for oi, out in enumerate(("Red", "Green", "Blue")):
            ttk.Label(self.adv, text=f"{out} output", style="Hint.TLabel").grid(
                row=len(self.adv.grid_slaves(column=0)), column=0, sticky="w", pady=(4, 0))
            for si, src in enumerate(("red", "green", "blue")):
                self._slider(self.adv, f"  from {src}", f"mixer.{oi}.{si}", -200, 200, "{:+.0f}%",
                             100.0 if oi == si else 0.0)
        self.mono_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.adv, text="Monochrome (uses the grey mix below)", variable=self.mono_var,
                        command=self._mono_changed).grid(row=len(self.adv.grid_slaves(column=0)), column=0,
                                                          columnspan=3, sticky="w", pady=(6, 0))
        for si, src in enumerate(("red", "green", "blue")):
            self._slider(self.adv, f"  grey from {src}", f"gray.{si}", -200, 200, "{:+.0f}%", [40, 40, 20][si])

        # --- tone
        s = self._section("Tone")
        self.auto_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(s, text="Auto levels (stretch each channel)", variable=self.auto_var,
                        command=self._auto_changed).grid(row=0, column=0, columnspan=3, sticky="w")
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
        r = len(s.grid_slaves(column=0))
        ttk.Label(s, text="Colour range").grid(row=r, column=0, sticky="w", pady=(8, 0))
        self.range_var = tk.StringVar(value="Yellows")
        rb = ttk.Combobox(s, textvariable=self.range_var, values=C.RANGES, state="readonly", width=12)
        rb.grid(row=r, column=1, sticky="w", pady=(8, 0))
        rb.bind("<<ComboboxSelected>>", lambda e: self._range_changed())
        self.range_frame = ttk.Frame(s)
        self.range_frame.grid(row=r + 1, column=0, columnspan=3, sticky="ew")
        self.range_frame.columnconfigure(1, weight=1)
        self._range_widgets = []
        self._range_changed()
        self.range_hint = ttk.Label(s, style="Hint.TLabel", wraplength=340, justify="left")
        self.range_hint.grid(row=r + 2, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # --- effects
        s = self._section("Effects")
        self._slider(s, "Shadows blue/yellow", "shadow_tone", -100, 100)
        self._slider(s, "Highlights blue/yellow", "highlight_tone", -100, 100)
        self._slider(s, "IR film glow", "glow", 0, 100, "{:.0f}%", 0.0)
        self._slider(s, "Glow size", "glow_radius", 0.1, 3.0, "{:.1f}%", 0.6)

        # --- save
        s = self._section("Save")
        self.fmt_var = tk.StringVar(value="TIFF (16-bit)")
        ttk.Label(s, text="Format").grid(row=0, column=0, sticky="w")
        ttk.Combobox(s, textvariable=self.fmt_var, values=["TIFF (16-bit)", "JPEG", "PNG (16-bit)"],
                     state="readonly", width=14).grid(row=0, column=1, sticky="w")
        self.save_btn = ttk.Button(s, text="Save as...", style="Accent.TButton",
                                   command=self._log("Color: save", self.save_dialog))
        self.save_btn.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        ttk.Label(s, style="Hint.TLabel", wraplength=340, justify="left",
                  text="Saves the full-resolution photo with this look. The original is never changed.").grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(self.panel, style="Hint.TLabel", wraplength=360, justify="left",
                  text="Double-click a slider's number to reset it. Preview: drag to pan, Ctrl+wheel to zoom, "
                       "double-click for 100% / fit, F = fit, 1 = 100%.").grid(
            row=len(self.panel.grid_slaves()), column=0, sticky="w", pady=(0, 6))

    def _range_changed(self):
        for w in self._range_widgets:
            w.destroy()
        for k in [k for k in self.vars if k.startswith("ranges.")]:
            del self.vars[k]
        n = self.range_var.get()
        before = set(self.range_frame.grid_slaves())
        self._slider(self.range_frame, f"{n} hue", f"ranges.{n}.hue", -180, 180, "{:+.0f}°")
        self._slider(self.range_frame, f"{n} saturation", f"ranges.{n}.sat", -100, 100)
        self._slider(self.range_frame, f"{n} lightness", f"ranges.{n}.light", -100, 100)
        self._range_widgets = [w for w in self.range_frame.grid_slaves() if w not in before]
        self._update_range_hint()

    def _update_range_hint(self):
        if not hasattr(self, "range_hint"):
            return
        used = [n for n, v in self.params["ranges"].items() if any(v.values())]
        self.range_hint.config(text=("Changed ranges: " + ", ".join(used)) if used else
                               "Pick a colour range to shift only those hues (e.g. Cyans towards blue).")

    def _toggle_adv(self):
        if self.adv_var.get():
            self.adv.grid(row=21, column=0, columnspan=3, sticky="ew")
        else:
            self.adv.grid_remove()

    def _mono_changed(self):
        self.params["mono"] = bool(self.mono_var.get())
        self.request(full=True)

    def _auto_changed(self):
        self.params["auto_levels"] = bool(self.auto_var.get())
        self.request(full=True)

    def sync_controls(self):
        """Move every slider to the current parameters (after a preset or reset)."""
        self._suspend = True
        try:
            for key, (var, _d, lbl, fmt) in list(self.vars.items()):
                try:
                    x = float(self._get(key))
                    var.set(x)
                    lbl.config(text=fmt.format(x))
                except Exception:
                    pass
            self.mono_var.set(bool(self.params.get("mono")))
            self.auto_var.set(bool(self.params.get("auto_levels")))
        finally:
            self._suspend = False
        self._update_range_hint()

    # ---------------------------------------------------------------- presets
    def _user_dir(self):
        d = self.G.H.app_data_dir() / "color_looks"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _user_looks(self):
        out = []
        try:
            for p in sorted(self._user_dir().glob("*.json")):
                try:
                    out.append((C.load_look(p), p))
                except Exception as e:
                    self.alog(f"Bad look file {p}: {e}", "warning")
        except OSError:
            pass
        return out

    def _fill_presets(self):
        names = [p["name"] for p in C.BUILTIN_PRESETS]
        users = [f"My look: {lk['name']}" for lk, _ in self._user_looks()]
        self.preset_box.config(values=names + users)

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
        self.alog(f"Color: look '{name}'")
        keep = {k: self.params[k] for k in ("wb", "temp", "tint", "exposure")}   # per-photo settings stay
        self.params = C.merge_params(look.get("params"))
        self.params.update(keep)
        # a look replaces any loaded Photoshop action with its own steps (if any)
        steps = copy.deepcopy(look.get("steps") or [])
        self.action_steps = [dict(s, supported=s.get("supported", True), enabled=s.get("enabled", True))
                             for s in steps]
        self.action_label = look.get("name", "") if steps else ""
        if not steps:
            self.atn_var.set("")
        self._show_steps()
        self.about_lbl.config(text=look.get("about", ""))
        self.sync_controls()
        self.request(full=True)

    def save_look(self):
        from tkinter import simpledialog, messagebox
        name = simpledialog.askstring("Save look", "Name for this look:", parent=self.root)
        if not name:
            return
        safe = "".join(ch if ch.isalnum() or ch in " -_()" else "_" for ch in name).strip() or "look"
        path = self._user_dir() / f"{safe}.json"
        if path.exists() and not messagebox.askyesno("Save look", f"Replace the look '{name}'?"):
            return
        C.save_look(path, name, self.params, self.action_steps, about=f"Saved {time.strftime('%Y-%m-%d')}")
        self._fill_presets()
        self.preset_var.set(f"My look: {name}")
        self.status.config(text=f"Saved the look '{name}'.")

    def delete_look(self):
        from tkinter import messagebox
        look, path = self._find_preset(self.preset_var.get())
        if path is None:
            messagebox.showinfo("Delete look", "Built-in looks can't be deleted - pick one of your saved looks.")
            return
        if messagebox.askyesno("Delete look", f"Delete your look '{look['name']}'?"):
            try:
                path.unlink()
            except OSError as e:
                messagebox.showerror("Delete look", str(e))
            self._fill_presets()
            self.preset_var.set(C.BUILTIN_PRESETS[0]["name"])

    def reset_all(self):
        self.params = C.default_params()
        self.action_steps, self.action_label = [], ""
        self._show_steps()
        self.preset_var.set(C.BUILTIN_PRESETS[0]["name"])
        self.about_lbl.config(text="")
        self.sync_controls()
        self.request(full=True)

    def set_mixer(self, m):
        self.params["mixer"] = [list(r) for r in m]
        self.params["mono"] = False
        self.sync_controls()
        self.request(full=True)

    # ------------------------------------------------------- Photoshop actions
    def load_atn_dialog(self):
        from tkinter import filedialog, messagebox
        start = str(Path(self.G.__file__).resolve().parent) if hasattr(self.G, "__file__") else str(Path.home())
        f = filedialog.askopenfilename(title="Photoshop action file", initialdir=start,
                                       filetypes=[("Photoshop actions", "*.atn *.zip"), ("All files", "*.*")])
        if f:
            self.load_atn(f)

    def load_atn(self, path):
        from tkinter import messagebox
        try:
            set_name, actions = C.load_atn(path)
        except Exception as e:
            self.alog(f"Could not read {path}: {e}", "warning")
            messagebox.showerror("Photoshop action", f"Couldn't read this action file:\n{e}")
            return
        self.alog(f"Loaded actions '{set_name}' ({len(actions)}) from {path}")
        self.atn_actions = actions
        names = [n for n, _ in actions]
        self.atn_box.config(values=names, state="readonly")
        if names:
            self.atn_var.set(names[0])
            self.choose_action(names[0])
        self.status.config(text=f"Loaded '{set_name}': {len(names)} action(s). Pick one from the list.")

    def choose_action(self, name):
        for n, steps in self.atn_actions:
            if n == name:
                self.action_steps = copy.deepcopy(steps)
                self.action_label = name
                break
        # the action is the look now: sliders back to neutral (white balance/exposure stay),
        # so e.g. a swap in the action isn't undone by a swap left on the sliders
        keep = {k: self.params[k] for k in ("wb", "temp", "tint", "exposure")}
        self.params = C.default_params()
        self.params.update(keep)
        self.sync_controls()
        self.preset_var.set("")
        self.about_lbl.config(text=f"Photoshop action: {name}. Sliders below adjust on top of it.")
        self._show_steps()
        ok = sum(1 for s in self.action_steps if s.get("supported"))
        skipped = [s for s in self.action_steps if not s.get("supported") and not s.get("harmless")]
        self.status.config(text=f"Action '{name}': {ok} step(s) applied" +
                                (f", {len(skipped)} can't be reproduced (see the list)." if skipped else "."))
        self.request(full=True)

    def clear_action(self):
        self.action_steps, self.action_label = [], ""
        self.atn_var.set("")
        self._show_steps()
        self.request(full=True)

    def _show_steps(self):
        t = self.steps_tree
        t.delete(*t.get_children())
        for i, s in enumerate(self.action_steps):
            on = s.get("enabled", True) and s.get("supported", True)
            mark = "✓" if on else ("–" if not s.get("supported", True) else "✗")
            t.insert("", "end", iid=str(i), text=mark, values=(C.describe_step(s),),
                     tags=() if on else ("off",))
        if not self.action_steps:
            t.insert("", "end", text="", values=("No action loaded",), tags=("off",))

    def _toggle_step(self, e=None):
        sel = self.steps_tree.focus()
        if not sel.isdigit():
            return
        s = self.action_steps[int(sel)]
        if not s.get("supported", True):
            return
        s["enabled"] = not s.get("enabled", True)
        self._show_steps()
        self.steps_tree.focus(sel)
        self.request(full=True)

    # ------------------------------------------------------------ white balance
    def _raw_wb_name(self, value):
        for name, val in self.G.RAW_WB_CHOICES.items():
            if val == value:
                return name
        return "As shot (camera)"

    def _raw_wb_value(self):
        return self.G.RAW_WB_CHOICES.get(self.rawwb_var.get(), "as-shot")

    def _raw_wb_changed(self):
        """A different RAW white balance: render the photo again (RAW files only)."""
        self.alog(f"Color: RAW white balance -> {self.rawwb_var.get()}")
        p = self.src_info.get("path")
        if p and self.G.H.is_raw(Path(p)):
            self.load(p, keep_view=True)
        else:
            self.status.config(text="RAW white balance applies to NEF/DNG files; for TIFF/JPEG use Pick neutral.")

    def toggle_pick(self):
        self.picking = not self.picking
        self.canvas.config(cursor="crosshair" if self.picking else "fleur")
        self.pick_btn.config(text="Click something neutral..." if self.picking else "Pick neutral (click the photo)")

    def reset_wb(self):
        self.params["wb"] = [1.0, 1.0, 1.0]
        self.params["temp"] = self.params["tint"] = 0
        self.sync_controls()
        self.request(full=True)

    # ------------------------------------------------------------------ files
    def open_dialog(self):
        start = str(Path(self.src_info["path"]).parent) if self.src_info.get("path") else ""
        try:
            self.G.DarkFileBrowser(self.root, start, lambda files: self.load(files[0]) if files else None,
                                   extra_places=self.G.color_places() if hasattr(self.G, "color_places") else ())
        except Exception as e:
            self.alog(f"Browser failed: {e}", "warning")

    def accepts(self, path):
        p = Path(path)
        return p.is_file() and (p.suffix.lower() in PHOTO_EXTS or p.suffix.lower() in self.G.H.RAW_EXTS)

    def load(self, path, keep_view=False):
        from tkinter import messagebox
        path = Path(path)
        if not self.accepts(path):
            messagebox.showinfo("Color", f"{path.name} isn't a photo this tab can open "
                                         "(TIFF, DNG, NEF and other RAW, JPEG or PNG).")
            return
        if self.loading:
            return
        self.loading = True
        self.status.config(text=f"Loading {path.name}..." +
                                (" (RAW: cleaning hot pixels and rendering)" if self.G.H.is_raw(path) else ""))
        self.alog(f"Color: loading {path}")
        mp = self.G.current_map() if hasattr(self.G, "current_map") else None
        raw_wb = self._raw_wb_value()
        self._keep_view = keep_view

        def work():
            t0 = time.time()
            try:
                img, info = C.load_photo(path, mp, raw_wb=raw_wb)
                h, w = img.shape[:2]
                s = min(1.0, 900 / max(w, h))
                an = C.to_float(cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA))
                self.results.put(("loaded", (img, info, an, time.time() - t0)))
            except Exception as e:
                self.results.put(("load_error", (path, e)))
        threading.Thread(target=work, daemon=True).start()

    def _loaded(self, img, info, an, secs):
        self.loading = False
        self.src, self.src_info, self.analysis = img, info, an
        self.levels = {}
        self.ctx_cache = (None, None)
        h, w = img.shape[:2]
        bits = 16 if img.dtype == np.uint16 else 8
        rep = f", {info['repaired']} hot pixels fixed" if info.get("repaired") else ""
        self.info_lbl.config(text=f"{info['name']}  -  {w} x {h}, {bits}-bit{rep}")
        self.canvas.itemconfigure(self.msg_item, text="")
        wbtxt = f" with RAW white balance '{self.rawwb_var.get()}'" if info.get("raw_wb") else ""
        self.status.config(text=f"Loaded {info['name']}{wbtxt} in {secs:.1f} s.")
        self.alog(f"Color: loaded {info['name']} {w}x{h} {bits}-bit in {secs:.1f}s {info.get('raw_wb', '')}")
        if getattr(self, "_keep_view", False):
            self._keep_view = False
            self._clamp()
            self.request(full=True)
        else:
            self.zoom_fit()

    def save_dialog(self):
        from tkinter import filedialog, messagebox
        if self.src is None:
            messagebox.showinfo("Save", "Open a photo first.")
            return
        fmt = self.fmt_var.get()
        ext = {"TIFF (16-bit)": ".tif", "JPEG": ".jpg", "PNG (16-bit)": ".png"}[fmt]
        src = Path(self.src_info["path"])
        look = (self.preset_var.get().replace("My look: ", "") or "color").split(" (")[0]
        look = "".join(ch if ch.isalnum() else "_" for ch in look).strip("_")[:30] or "color"
        stem = src.stem[:-6] if src.stem.endswith("_clean") else src.stem
        out_dir = self.G.color_output_dir(src) if hasattr(self.G, "color_output_dir") else src.parent
        f = filedialog.asksaveasfilename(title="Save photo with this look", initialdir=str(out_dir),
                                         initialfile=f"{stem}_{look}{ext}", defaultextension=ext,
                                         filetypes=[(fmt, f"*{ext}"), ("All files", "*.*")])
        if not f:
            return
        if Path(f).resolve() == src.resolve():
            messagebox.showerror("Save", "Choose a different name - the original is never overwritten.")
            return
        self.save_btn.config(state="disabled")
        steps = self._steps()
        ctx = self._ctx(steps)

        def work():
            t0 = time.time()
            try:
                out = C.render_full(self.src, steps, ctx,
                                    progress=lambda x: self.results.put(("save_progress", x)))
                C.save_result(f, out, src)
                self.results.put(("saved", (f, time.time() - t0)))
            except Exception as e:
                self.results.put(("save_error", e))
        self.status.config(text="Saving at full resolution...")
        threading.Thread(target=work, daemon=True).start()

    # --------------------------------------------------------------- the view
    def _canvas_size(self):
        return max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())

    def _fit_zoom(self):
        if self.src is None:
            return 1.0
        cw, ch = self._canvas_size()
        h, w = self.src.shape[:2]
        return min(cw / w, ch / h, 1.0)

    def zoom_fit(self):
        self.fit_mode = True
        self.zoom = self._fit_zoom()
        self.ox = self.oy = 0.0
        self._clamp()
        self.request(full=True)

    def set_zoom(self, z, at=None):
        if self.src is None:
            return
        cw, ch = self._canvas_size()
        z = max(self._fit_zoom() * 0.5, min(8.0, z))
        ax, ay = at if at else (cw / 2, ch / 2)
        ix, iy = self.ox + ax / self.zoom, self.oy + ay / self.zoom      # image point under the anchor
        self.zoom = z
        self.fit_mode = False
        self.ox, self.oy = ix - ax / z, iy - ay / z
        self._clamp()
        self.request(full=True)

    def _clamp(self):
        if self.src is None:
            return
        cw, ch = self._canvas_size()
        h, w = self.src.shape[:2]
        vw, vh = cw / self.zoom, ch / self.zoom
        self.ox = 0.0 if vw >= w else min(max(0.0, self.ox), w - vw)
        self.oy = 0.0 if vh >= h else min(max(0.0, self.oy), h - vh)
        self.zoom_lbl.config(text=f"{self.zoom * 100:.0f}%")
        # scrollbars
        self.hbar.set(self.ox / w, min(1.0, (self.ox + vw) / w))
        self.vbar.set(self.oy / h, min(1.0, (self.oy + vh) / h))

    def _xview(self, *args):
        self._scroll(args, 0)

    def _yview(self, *args):
        self._scroll(args, 1)

    def _scroll(self, args, axis):
        if self.src is None:
            return
        cw, ch = self._canvas_size()
        h, w = self.src.shape[:2]
        size, view = (w, cw / self.zoom) if axis == 0 else (h, ch / self.zoom)
        cur = self.ox if axis == 0 else self.oy
        if args[0] == "moveto":
            cur = float(args[1]) * size
        elif args[0] == "scroll":
            n = int(args[1])
            cur += n * (view * 0.9 if args[2] == "pages" else view * 0.1)
        if axis == 0:
            self.ox = cur
        else:
            self.oy = cur
        self._clamp()
        self.request(full=False)
        self._schedule_full()

    def _on_resize(self):
        if self.fit_mode:
            self.zoom = self._fit_zoom()
        self._clamp()
        self.request(full=True)

    def _to_image(self, x, y):
        cw, ch = self._canvas_size()
        h, w = self.src.shape[:2]
        dx = max(0, (cw - w * self.zoom) / 2)
        dy = max(0, (ch - h * self.zoom) / 2)
        return self.ox + (x - dx) / self.zoom, self.oy + (y - dy) / self.zoom

    def _press(self, e):
        if self.src is None:
            return
        if self.picking:
            ix, iy = self._to_image(e.x, e.y)
            h, w = self.src.shape[:2]
            if 0 <= ix < w and 0 <= iy < h:
                r = max(2, int(3 / max(self.zoom, 0.05)))
                y0, y1 = max(0, int(iy) - r), min(h, int(iy) + r + 1)
                x0, x1 = max(0, int(ix) - r), min(w, int(ix) + r + 1)
                patch = C.to_float(self.src[y0:y1, x0:x1])
                g = C.pick_neutral(patch, patch.shape[1] // 2, patch.shape[0] // 2, r)
                self.params["wb"] = g
                self.params["temp"] = self.params["tint"] = 0
                self.alog(f"Color: neutral picked at {int(ix)},{int(iy)} -> gains {[round(x, 3) for x in g]}")
                self.status.config(text=f"White balance set from the point you clicked "
                                        f"(R x{g[0]:.2f}, G x{g[1]:.2f}, B x{g[2]:.2f}).")
                self.sync_controls()
            self.toggle_pick()
            self.request(full=True)
            return
        self.drag = (e.x, e.y, self.ox, self.oy)

    def _motion(self, e):
        if self.drag and self.src is not None:
            x0, y0, ox, oy = self.drag
            self.ox = ox - (e.x - x0) / self.zoom
            self.oy = oy - (e.y - y0) / self.zoom
            self.fit_mode = False if self.zoom > self._fit_zoom() + 1e-6 else self.fit_mode
            self._clamp()
            self.request(full=False)

    def _release(self, e):
        if self.drag:
            self.drag = None
            self.request(full=True)

    def _double(self, e):
        if self.src is None:
            return
        if self.zoom < 0.999:
            self.set_zoom(1.0, at=(e.x, e.y))
        else:
            self.zoom_fit()

    def _wheel(self, e):
        if self.src is None:
            return
        delta = e.delta if e.delta else (120 if getattr(e, "num", 0) == 4 else -120)
        if e.state & 0x0004:                                   # Ctrl: zoom at the pointer
            self.set_zoom(self.zoom * (1.25 if delta > 0 else 0.8), at=(e.x, e.y))
        elif e.state & 0x0001:                                 # Shift: sideways
            self._scroll(("scroll", -1 if delta > 0 else 1, "units"), 0)
        else:
            self._scroll(("scroll", -1 if delta > 0 else 1, "units"), 1)

    # -------------------------------------------------------------- rendering
    def _steps(self):
        return C.build_steps(self.params, self.action_steps)

    def _ctx(self, steps):
        key = json.dumps(steps, sort_keys=True, default=str)
        if self.ctx_cache[0] != key:
            ctx = C.measure(steps, self.analysis, self.src.shape[1]) if self.analysis is not None else {}
            self.ctx_cache = (key, ctx)
        return dict(self.ctx_cache[1])

    def request(self, full=True):
        """Ask for a new preview. While a slider is moving the preview is drawn
        at half resolution; the full-resolution version follows when it stops."""
        if self.src is None:
            return
        self._update_range_hint()
        cw, ch = self._canvas_size()
        with self.req_lock:
            self.req = {"params": copy.deepcopy(self.params), "steps": copy.deepcopy(self.action_steps),
                        "zoom": self.zoom, "ox": self.ox, "oy": self.oy, "cw": cw, "ch": ch,
                        "quick": not full, "original": bool(self.show_original.get()), "t": time.time()}
        self.req_event.set()
        if not full:
            self._schedule_full()

    def _schedule_full(self):
        if self.full_timer:
            self.root.after_cancel(self.full_timer)
        self.full_timer = self.root.after(220, lambda: self.request(full=True))

    def _level(self, z):
        """The photo scaled to zoom z (< 1), cached."""
        key = round(z, 4)
        lv = self.levels.get(key)
        if lv is None:
            h, w = self.src.shape[:2]
            lv = cv2.resize(self.src, (max(1, int(round(w * z))), max(1, int(round(h * z)))),
                            interpolation=cv2.INTER_AREA)
            if len(self.levels) > 3:
                self.levels.clear()
            self.levels[key] = lv
        return lv

    def _render(self, r):
        src = self.src
        h, w = src.shape[:2]
        z, cw, ch = r["zoom"], r["cw"], r["ch"]
        steps = [] if r["original"] else C.build_steps(r["params"], r["steps"])
        ctx = self._ctx(steps) if steps else {}
        q = 2 if r["quick"] and min(cw, ch) > 300 else 1          # half resolution while dragging
        scale = min(z, 1.0) / q
        x0, y0 = r["ox"], r["oy"]
        vw, vh = min(w, cw / z), min(h, ch / z)                    # visible part, image pixels
        margin_s = C.step_margin(steps, w, scale) if steps else 0
        if z < 1 or q > 1:
            lv = self._level(scale) if scale < 1 else src
            sx0, sy0 = int(x0 * scale), int(y0 * scale)
            sx1, sy1 = int(np.ceil((x0 + vw) * scale)), int(np.ceil((y0 + vh) * scale))
        else:
            lv = src
            sx0, sy0 = int(x0), int(y0)
            sx1, sy1 = int(np.ceil(x0 + vw)), int(np.ceil(y0 + vh))
        H, W = lv.shape[:2]
        sx1, sy1 = min(sx1, W), min(sy1, H)
        a0, b0 = max(0, sx0 - margin_s), max(0, sy0 - margin_s)
        a1, b1 = min(W, sx1 + margin_s), min(H, sy1 + margin_s)
        crop = C.to_float(lv[b0:b1, a0:a1])
        ctx.update(scale=scale, full_width=w)
        out = C.run_steps(crop, steps, ctx) if steps else crop
        out = out[sy0 - b0:sy0 - b0 + (sy1 - sy0), sx0 - a0:sx0 - a0 + (sx1 - sx0)]
        # to screen size
        dw, dh = max(1, int(round(vw * z))), max(1, int(round(vh * z)))
        if out.shape[1] != dw or out.shape[0] != dh:
            interp = cv2.INTER_NEAREST if z >= 2 and q == 1 else cv2.INTER_LINEAR
            out = cv2.resize(out, (dw, dh), interpolation=interp)
        rgb = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
        dx, dy = max(0, (cw - dw) // 2), max(0, (ch - dh) // 2)
        return rgb, dx, dy

    def _render_loop(self):
        while not self.closing:
            self.req_event.wait(0.5)
            if self.closing:
                return
            with self.req_lock:
                r, self.req = self.req, None
                self.req_event.clear()
            if r is None or self.src is None:
                continue
            try:
                t0 = time.time()
                rgb, dx, dy = self._render(r)
                ppm = b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes()
                self.results.put(("frame", (ppm, rgb.shape[1], rgb.shape[0], dx, dy, r["quick"],
                                            time.time() - t0)))
            except Exception as e:
                self.alog(f"Color preview failed: {e}", "error", exc=True)
                self.results.put(("render_error", e))

    def _poll(self):
        try:
            while True:
                kind, payload = self.results.get_nowait()
                if kind == "frame":
                    ppm, w, h, dx, dy, quick, secs = payload
                    try:
                        img = self.tk.PhotoImage(data=ppm, format="PPM")
                    except Exception:
                        from PIL import Image, ImageTk
                        arr = np.frombuffer(ppm[ppm.index(b"\n255\n") + 5:], np.uint8).reshape(h, w, 3)
                        img = ImageTk.PhotoImage(Image.fromarray(arr))
                    self.photo = img
                    self.canvas.itemconfigure(self.img_item, image=img)
                    self.canvas.coords(self.img_item, dx, dy)
                    if not quick:
                        self.last_full = secs
                        self.zoom_lbl.config(text=f"{self.zoom * 100:.0f}%   preview {secs * 1000:.0f} ms")
                elif kind == "loaded":
                    self._loaded(*payload)
                elif kind == "load_error":
                    path, e = payload
                    self.loading = False
                    self.alog(f"Color: could not load {path}: {e}", "warning")
                    self.status.config(text=f"Couldn't open {Path(path).name}: {e}")
                elif kind == "save_progress":
                    self.status.config(text=f"Saving at full resolution... {payload * 100:.0f}%")
                elif kind == "saved":
                    f, secs = payload
                    self.save_btn.config(state="normal")
                    self.status.config(text=f"Saved {Path(f).name} ({secs:.1f} s) in {Path(f).parent}")
                    self.alog(f"Color: saved {f} in {secs:.1f}s")
                elif kind == "save_error":
                    self.save_btn.config(state="normal")
                    self.status.config(text=f"Saving failed: {payload}")
                    self.alog(f"Color: save failed: {payload}", "error")
                elif kind == "render_error":
                    self.status.config(text=f"Preview problem: {payload} - details in the log.")
        except queue.Empty:
            pass
        if not self.closing:
            self.root.after(30, self._poll)

    def close(self):
        self.closing = True
        self.req_event.set()


def build_color_tab(G, root, nb):
    import tkinter as tk
    from tkinter import ttk
    return ColorTab(G, root, nb, tk, ttk)
