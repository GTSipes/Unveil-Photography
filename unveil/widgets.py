"""Widgets shared by Unveil's tabs: dark theme, collapsible sections, labelled
sliders, a zoomable photo canvas and small helpers."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import core

Qt = QtCore.Qt

COLORS = {
    "bg": "#1e1f24", "panel": "#2a2c33", "field": "#2f323a", "border": "#3d414b",
    "fg": "#e6e6e6", "muted": "#9aa0aa", "accent": "#c9a227", "accent_hover": "#d8b444", "hover": "#353944",
    "ok": "#57ab5a", "warn": "#e0923a", "bad": "#e5534b",
}


def apply_dark_theme(app):
    app.setStyle("Fusion")
    c = COLORS
    pal = QtGui.QPalette()
    for role, col in ((QtGui.QPalette.Window, c["bg"]), (QtGui.QPalette.WindowText, c["fg"]),
                      (QtGui.QPalette.Base, c["field"]), (QtGui.QPalette.AlternateBase, c["panel"]),
                      (QtGui.QPalette.Text, c["fg"]), (QtGui.QPalette.Button, c["panel"]),
                      (QtGui.QPalette.ButtonText, c["fg"]), (QtGui.QPalette.Highlight, c["accent"]),
                      (QtGui.QPalette.HighlightedText, "#111111"), (QtGui.QPalette.ToolTipBase, c["panel"]),
                      (QtGui.QPalette.ToolTipText, c["fg"]), (QtGui.QPalette.PlaceholderText, c["muted"])):
        pal.setColor(role, QtGui.QColor(col))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor(c["muted"]))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor(c["muted"]))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, QtGui.QColor(c["muted"]))
    app.setPalette(pal)
    app.setStyleSheet(f"""
        QWidget {{ font-size: 10pt; }}
        QToolTip {{ border: 1px solid {c['border']}; padding: 4px; }}
        QPushButton {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 4px;
                       padding: 5px 12px; }}
        QPushButton:hover {{ background: {c['hover']}; }}
        QPushButton:pressed {{ background: {c['border']}; }}
        QPushButton:disabled {{ color: {c['muted']}; }}
        QPushButton[accent="true"] {{ background: {c['accent']}; color: #101418; border-color: {c['accent']};
                                      font-weight: bold; }}
        QPushButton[accent="true"]:hover {{ background: {c['accent_hover']}; border-color: {c['accent_hover']}; }}
        QPushButton[accent="true"]:disabled {{ background: {c['panel']}; color: {c['muted']}; }}
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QListWidget, QTreeWidget {{
            background: {c['field']}; border: 1px solid {c['border']}; border-radius: 3px; padding: 3px; }}
        QTabWidget::pane {{ border: 1px solid {c['border']}; top: -1px; }}
        QTabBar::tab {{ background: {c['panel']}; padding: 7px 18px; border: 1px solid {c['border']};
                        border-bottom: none; margin-right: 2px; border-top-left-radius: 4px;
                        border-top-right-radius: 4px; }}
        QTabBar::tab:selected {{ background: {c['bg']}; color: white; }}
        QToolButton#sectionHead {{ border: none; font-weight: bold; text-align: left; padding: 4px 2px;
                                   color: {c['fg']}; }}
        QToolButton#sectionHead:hover {{ color: {c['accent']}; }}
        QLabel[hint="true"] {{ color: {c['muted']}; }}
        QSplitter::handle {{ background: {c['border']}; }}
        QSplitter::handle:horizontal {{ width: 4px; }}
        QSplitter::handle:vertical {{ height: 4px; }}
        QProgressBar {{ border: 1px solid {c['border']}; border-radius: 3px; text-align: center;
                        background: {c['field']}; }}
        QProgressBar::chunk {{ background: {c['accent']}; }}
    """)


class _WheelGuard(QtCore.QObject):
    """Scrolling over a slider, list box or number box scrolls the panel instead
    of changing the value, unless that control was clicked first."""

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Wheel and not obj.hasFocus():
            ev.ignore()
            return True
        return False


WHEEL_GUARD = None


def guard_wheel(*widgets):
    global WHEEL_GUARD
    if WHEEL_GUARD is None:
        WHEEL_GUARD = _WheelGuard()
    for w in widgets:
        w.setFocusPolicy(Qt.StrongFocus)
        w.installEventFilter(WHEEL_GUARD)


def guard_all(root):
    """Apply guard_wheel to every slider, combo box and spin box under root, and let
    combo boxes with long entries shrink (their list still shows the full names), so
    they never force a panel or the window wider."""
    combos = root.findChildren(QtWidgets.QComboBox)
    for c in combos:
        c.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(14)
        c.view().setTextElideMode(Qt.ElideNone)
        if c.toolTip() == "":
            c.currentTextChanged.connect(lambda txt, c=c: c.setToolTip(txt if len(txt) > 20 else ""))
    guard_wheel(*root.findChildren(QtWidgets.QSlider), *combos, *root.findChildren(QtWidgets.QAbstractSpinBox))


def hint(text, wrap=True):
    lab = QtWidgets.QLabel(text)
    lab.setProperty("hint", True)
    lab.setWordWrap(wrap)
    return lab


def accent(btn):
    btn.setProperty("accent", True)
    return btn


def button(text, slot=None, tip=None):
    b = QtWidgets.QPushButton(text)
    if slot:
        b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
    return b


def hbox(*widgets, stretch_last=False, spacing=6):
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for x in widgets:
        if x is None:
            lay.addStretch(1)
        elif isinstance(x, QtWidgets.QLayout):
            lay.addLayout(x)
        elif isinstance(x, (QtWidgets.QLineEdit, QtWidgets.QComboBox, QtWidgets.QSlider)):
            lay.addWidget(x, 1)
        else:
            lay.addWidget(x)
    if stretch_last:
        lay.addStretch(1)
    return w


# ------------------------------------------------------------------ sections
class Section(QtWidgets.QWidget):
    """A titled block that can be hidden with one click. Hiding only hides the
    controls; their values stay in use. The open/closed state is remembered."""

    toggled = QtCore.Signal(bool)

    def __init__(self, title, key=None, open_=True, parent=None):
        super().__init__(parent)
        self.key = key or title
        state = core.load_state().get("sections", {})
        self._open = state.get(self.key, open_)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 4)
        lay.setSpacing(2)
        self.head = QtWidgets.QToolButton()
        self.head.setObjectName("sectionHead")
        self.head.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.head.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.head.clicked.connect(self.toggle)
        self.title = title
        lay.addWidget(self.head)
        self.body = QtWidgets.QFrame()
        self.body.setObjectName("sectionBody")
        self.body.setStyleSheet(f"QFrame#sectionBody {{ border: 1px solid {COLORS['border']}; "
                                f"border-radius: 4px; }}")
        self.form = QtWidgets.QGridLayout(self.body)
        self.form.setContentsMargins(8, 6, 8, 8)
        self.form.setHorizontalSpacing(8)
        self.form.setVerticalSpacing(4)
        self.form.setColumnStretch(1, 1)
        lay.addWidget(self.body)
        self._apply()

    def _apply(self):
        self.head.setArrowType(Qt.DownArrow if self._open else Qt.RightArrow)
        self.head.setText(self.title + ("" if self._open else "   (hidden - click to show)"))
        self.body.setVisible(self._open)

    def toggle(self):
        self.set_open(not self._open)

    def set_open(self, v):
        self._open = bool(v)
        self._apply()
        st = dict(core.load_state().get("sections", {}))
        st[self.key] = self._open
        core.save_state({"sections": st})
        self.toggled.emit(self._open)

    def is_open(self):
        return self._open

    def row(self, *widgets, label=None):
        """Add a row: optional label in column 0, widgets spanning the rest."""
        r = self.form.rowCount()
        if label is not None:
            self.form.addWidget(QtWidgets.QLabel(label), r, 0)
            col = 1
        else:
            col = 0
        if len(widgets) == 1:
            self.form.addWidget(widgets[0], r, col, 1, 3 - col)
        else:
            self.form.addWidget(hbox(*widgets), r, col, 1, 3 - col)
        return r


class SliderRow(QtCore.QObject):
    """Label + slider + value. Float values via an integer slider. Double-click
    the value to reset. `moved` fires while dragging, `done` on release/reset."""

    moved = QtCore.Signal(float)
    done = QtCore.Signal(float)

    def __init__(self, section_or_grid, label, lo, hi, value=0.0, fmt="{:+.0f}", default=None, step=None):
        super().__init__()
        self.lo, self.hi, self.fmt = float(lo), float(hi), fmt
        self.default = float(value if default is None else default)
        self.res = 100.0 if (hi - lo) <= 10 else 1.0
        if step:
            self.res = 1.0 / step
        grid = section_or_grid.form if isinstance(section_or_grid, Section) else section_or_grid
        r = grid.rowCount()
        self.label = QtWidgets.QLabel(label)
        self.slider = QtWidgets.QSlider(Qt.Horizontal)
        self.slider.setRange(int(round(lo * self.res)), int(round(hi * self.res)))
        self.slider.setMinimumWidth(120)
        self.value_lbl = QtWidgets.QLabel()
        self.value_lbl.setMinimumWidth(62)
        self.value_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.value_lbl.setToolTip("Double-click to reset")
        self.value_lbl.mouseDoubleClickEvent = lambda e: self.reset()
        self.label.mouseDoubleClickEvent = lambda e: self.reset()
        grid.addWidget(self.label, r, 0)
        grid.addWidget(self.slider, r, 1)
        grid.addWidget(self.value_lbl, r, 2)
        self._quiet = False
        self.slider.valueChanged.connect(self._changed)
        self.slider.sliderReleased.connect(lambda: self.done.emit(self.value()))
        self.set_value(value)

    def widgets(self):
        return (self.label, self.slider, self.value_lbl)

    def value(self):
        return self.slider.value() / self.res

    def set_value(self, v, quiet=True):
        self._quiet = quiet
        try:
            self.slider.setValue(int(round(float(v) * self.res)))
            self.value_lbl.setText(self.fmt.format(float(v)))
        finally:
            self._quiet = False

    def reset(self):
        self.set_value(self.default, quiet=False)
        self.done.emit(self.value())

    def _changed(self, _):
        v = self.value()
        self.value_lbl.setText(self.fmt.format(v))
        if not self._quiet:
            self.moved.emit(v)
            if not self.slider.isSliderDown():          # keyboard / click on the track
                self.done.emit(v)

    def set_visible(self, on):
        for w in self.widgets():
            w.setVisible(on)


def scroll_panel(width=380):
    """A vertical scroll area for a column of sections; returns (area, layout)."""
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    inner = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(inner)
    lay.setContentsMargins(2, 2, 10, 2)
    lay.setSpacing(6)
    area.setWidget(inner)
    area.setMinimumWidth(width)
    return area, lay


def path_row(edit, title, folder=True, parent=None, filters=""):
    def browse():
        start = edit.text() or ""
        if folder:
            d = QtWidgets.QFileDialog.getExistingDirectory(parent, title, start)
        else:
            d, _ = QtWidgets.QFileDialog.getOpenFileName(parent, title, start, filters)
        if d:
            edit.setText(d)
    return hbox(edit, button("Browse...", browse))


# the enum's short name went away in some PySide6 builds; the scoped name works everywhere
_RGB888 = getattr(getattr(QtGui.QImage, "Format", QtGui.QImage), "Format_RGB888", None) or QtGui.QImage.Format_RGB888

def np_to_qimage(rgb):
    """uint8 RGB numpy array -> QImage (copied, safe to keep)."""
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    img = QtGui.QImage(rgb.data, w, h, 3 * w, _RGB888)
    return img.copy()


# ------------------------------------------------------------------ photo canvas
class PhotoCanvas(QtWidgets.QWidget):
    """Shows a rendered part of a photo. The owner renders; this widget keeps
    the view (zoom, pan offset) and turns mouse input into view changes.
    Signals: viewChanged(quick: bool), picked(x, y) in image pixels."""

    viewChanged = QtCore.Signal(bool)
    picked = QtCore.Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 150)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(False)
        self.img = None                # QImage being shown
        self.img_pos = QtCore.QPoint(0, 0)
        self.size_img = None           # (w, h) of the photo, pixels
        self.zoom = 1.0
        self.ox = self.oy = 0.0        # top-left of the view, image pixels
        self.fit_mode = True
        self.picking = False
        self.message = "Open a photo, or drag one here."
        self.overlay = None            # (x0, y0, x1, y1) in image fractions, drawn as a box
        self.tool = None               # an editing tool (spots, crop): gets mouse input first, draws on top
        self._drag = None
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)

    # --- geometry
    def set_photo_size(self, w, h, keep=False):
        self.size_img = (w, h)
        if not keep:
            self.fit()
        else:
            self.clamp()

    def fit_zoom(self):
        if not self.size_img:
            return 1.0
        w, h = self.size_img
        return min(self.width() / w, self.height() / h, 1.0)

    def fit(self):
        self.fit_mode = True
        self.zoom = self.fit_zoom()
        self.ox = self.oy = 0.0
        self.clamp()
        self.viewChanged.emit(False)

    def set_zoom(self, z, at=None):
        if not self.size_img:
            return
        z = max(0.02, min(8.0, z))
        cx, cy = (at if at is not None else (self.width() / 2, self.height() / 2))
        ix, iy = self.to_image(cx, cy)
        self.zoom = z
        self.fit_mode = abs(z - self.fit_zoom()) < 1e-6
        self.ox = ix - cx / z
        self.oy = iy - cy / z
        self.clamp()
        self.viewChanged.emit(False)

    def clamp(self):
        if not self.size_img:
            return
        w, h = self.size_img
        vw, vh = self.width() / self.zoom, self.height() / self.zoom
        self.ox = 0.0 if vw >= w else max(0.0, min(w - vw, self.ox))
        self.oy = 0.0 if vh >= h else max(0.0, min(h - vh, self.oy))

    def view(self):
        """(zoom, ox, oy, width, height) for the renderer."""
        return self.zoom, self.ox, self.oy, max(1, self.width()), max(1, self.height())

    def to_image(self, x, y):
        if not self.size_img:
            return 0.0, 0.0
        w, h = self.size_img
        dx = max(0.0, (self.width() - w * self.zoom) / 2)
        dy = max(0.0, (self.height() - h * self.zoom) / 2)
        return self.ox + (x - dx) / self.zoom, self.oy + (y - dy) / self.zoom

    def to_screen(self, ix, iy):
        """Image pixels -> widget position (inverse of to_image)."""
        if not self.size_img:
            return 0.0, 0.0
        w, h = self.size_img
        dx = max(0.0, (self.width() - w * self.zoom) / 2)
        dy = max(0.0, (self.height() - h * self.zoom) / 2)
        return dx + (ix - self.ox) * self.zoom, dy + (iy - self.oy) * self.zoom

    def set_tool(self, tool):
        """An object with press(ix, iy, event) -> bool, move(ix, iy, event),
        release(ix, iy, event), hover(ix, iy), paint(painter, canvas), key(event) -> bool
        (any may be missing), or None."""
        self.tool = tool
        self.setMouseTracking(tool is not None)
        self.setCursor(Qt.CrossCursor if tool is not None else Qt.ArrowCursor)
        self.update()

    # --- drawing
    def show_frame(self, qimg, dx, dy):
        self.img = qimg
        self.img_pos = QtCore.QPoint(int(dx), int(dy))
        self.message = ""
        self.update()

    def set_message(self, text):
        self.message = text
        if text:
            self.img = None
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor("#15161a"))
        if self.img is not None:
            p.drawImage(self.img_pos, self.img)
            if self.overlay and self.size_img:
                w, h = self.size_img
                dx = max(0.0, (self.width() - w * self.zoom) / 2)
                dy = max(0.0, (self.height() - h * self.zoom) / 2)
                boxes = self.overlay
                if len(boxes) == 4 and all(isinstance(v, (int, float)) for v in boxes):
                    boxes = [(tuple(boxes), "sharpest area", COLORS["accent"])]
                for box, label, color in boxes:
                    x0, y0, x1, y1 = box
                    r = QtCore.QRectF(dx + (x0 * w - self.ox) * self.zoom, dy + (y0 * h - self.oy) * self.zoom,
                                      (x1 - x0) * w * self.zoom, (y1 - y0) * h * self.zoom)
                    p.setPen(QtGui.QPen(QtGui.QColor(color), 2))
                    p.drawRect(r)
                    p.drawText(r.topLeft() + QtCore.QPointF(4, 14), label)
            if self.tool is not None and hasattr(self.tool, "paint") and self.size_img:
                p.setRenderHint(QtGui.QPainter.Antialiasing, True)
                try:
                    self.tool.paint(p, self)
                except Exception:
                    pass
        if self.message:
            p.setPen(QtGui.QColor(COLORS["muted"]))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.message)
        p.end()

    # --- input
    def resizeEvent(self, e):
        if self.size_img:
            if self.fit_mode:
                self.zoom = self.fit_zoom()
            self.clamp()
            # redraw once the window has stopped changing size, not at every pixel of a drag
            if not hasattr(self, "_resize_timer"):
                self._resize_timer = QtCore.QTimer(self)
                self._resize_timer.setSingleShot(True)
                self._resize_timer.setInterval(120)
                self._resize_timer.timeout.connect(lambda: self.viewChanged.emit(True))
            self._resize_timer.start()
        super().resizeEvent(e)

    def mousePressEvent(self, e):
        if not self.size_img:
            return
        pos = e.position()
        if self.picking and e.button() == Qt.LeftButton:
            ix, iy = self.to_image(pos.x(), pos.y())
            self.picking = False
            self.setCursor(Qt.ArrowCursor)
            self.picked.emit(ix, iy)
            return
        if self.tool is not None and hasattr(self.tool, "press"):
            ix, iy = self.to_image(pos.x(), pos.y())
            if self.tool.press(ix, iy, e):
                self._tool_drag = True
                self.update()
                return
        if e.button() == Qt.LeftButton or (e.button() == Qt.MiddleButton and self.tool is not None):
            self._drag = (pos.x(), pos.y(), self.ox, self.oy)
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if getattr(self, "_tool_drag", False) and self.tool is not None:
            pos = e.position()
            if hasattr(self.tool, "move"):
                self.tool.move(*self.to_image(pos.x(), pos.y()), e)
            self.update()
            return
        if self.tool is not None and not self._drag and hasattr(self.tool, "hover"):
            pos = e.position()
            self.tool.hover(*self.to_image(pos.x(), pos.y()))
            self.update()
            return
        if self._drag:
            x0, y0, ox, oy = self._drag
            pos = e.position()
            self.ox = ox - (pos.x() - x0) / self.zoom
            self.oy = oy - (pos.y() - y0) / self.zoom
            self.clamp()
            self.viewChanged.emit(True)

    def mouseReleaseEvent(self, e):
        if getattr(self, "_tool_drag", False):
            self._tool_drag = False
            if self.tool is not None and hasattr(self.tool, "release"):
                pos = e.position()
                self.tool.release(*self.to_image(pos.x(), pos.y()), e)
            self.update()
            return
        if self._drag:
            self._drag = None
            self.setCursor(Qt.CrossCursor if self.tool is not None else Qt.ArrowCursor)
            self.viewChanged.emit(False)

    def mouseDoubleClickEvent(self, e):
        if not self.size_img or self.tool is not None:
            return
        pos = e.position()
        if self.zoom < 0.999:
            self.set_zoom(1.0, at=(pos.x(), pos.y()))
        else:
            self.fit()

    def wheelEvent(self, e):
        if not self.size_img:
            return
        d = e.angleDelta()
        pix = e.pixelDelta()
        pos = e.position()
        if e.modifiers() & Qt.ControlModifier:
            step = d.y() / 120.0 if d.y() else pix.y() / 60.0
            self.set_zoom(self.zoom * (1.25 ** step), at=(pos.x(), pos.y()))
            return
        # trackpads send pixel deltas; mouse wheels send angle deltas
        dx = pix.x() if not pix.isNull() else d.x() / 120.0 * 60
        dy = pix.y() if not pix.isNull() else d.y() / 120.0 * 60
        if e.modifiers() & Qt.ShiftModifier and not dx:
            dx, dy = dy, 0
        self.ox -= dx / self.zoom
        self.oy -= dy / self.zoom
        self.clamp()
        self.viewChanged.emit(True)

    def leaveEvent(self, e):
        if self.tool is not None and hasattr(self.tool, "hover"):
            self.tool.hover(None, None)
            self.update()
        super().leaveEvent(e)

    def keyPressEvent(self, e):
        if self.tool is not None and hasattr(self.tool, "key") and self.tool.key(e):
            self.update()
            return
        if e.key() == Qt.Key_F:
            self.fit()
        elif e.key() == Qt.Key_1:
            self.set_zoom(1.0)
        elif e.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self.set_zoom(self.zoom * 1.25)
        elif e.key() == Qt.Key_Minus:
            self.set_zoom(self.zoom * 0.8)
        else:
            super().keyPressEvent(e)

    def start_pick(self):
        self.picking = True
        self.setCursor(Qt.CrossCursor)


class Bridge(QtCore.QObject):
    """Carries results from worker threads to the GUI thread."""
    message = QtCore.Signal(str, object)


class ThumbCache:
    """Thumbnails in memory, at most `cap` of them (oldest-used go first; they
    reload from the disk cache when scrolled back into view)."""

    def __init__(self, cap=1500):
        from collections import OrderedDict
        self.cap = cap
        self.d = OrderedDict()
        self._ph = None

    def placeholder(self):
        if self._ph is None:
            from .review_util import TW, TH
            pm = QtGui.QPixmap(TW, TH)
            pm.fill(QtGui.QColor(COLORS["panel"]))
            self._ph = QtGui.QIcon(pm)
        return self._ph

    def __contains__(self, key):
        return key in self.d

    def get(self, key, default=None):
        return self.d.get(key, default)

    def touch(self, key):
        if key in self.d:
            self.d.move_to_end(key)

    def put(self, key, icon):
        """Store; returns the keys dropped to stay under the cap."""
        self.d[key] = icon
        self.d.move_to_end(key)
        dropped = []
        while len(self.d) > self.cap:
            k, _ = self.d.popitem(last=False)
            dropped.append(k)
        return dropped

    def clear(self):
        self.d.clear()


def scrolled(widget, horizontal=True):
    """`widget` inside a scroll area that grows with it (scrollbars appear only when
    the space is smaller than the widget needs)."""
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    if not horizontal:
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area


def splitter(orientation, key, default_sizes, *widgets):
    """A splitter whose sizes are remembered under `key`; handles are easy to grab."""
    s = QtWidgets.QSplitter(orientation)
    s.setHandleWidth(7)
    s.setChildrenCollapsible(False)
    for w in widgets:
        s.addWidget(w)
    sizes = core.load_state().get(key)
    s.setSizes(sizes if isinstance(sizes, list) and len(sizes) == len(widgets) else default_sizes)
    s.splitterMoved.connect(lambda *_: core.save_state({key: s.sizes()}))
    return s


class ScaledImage(QtWidgets.QLabel):
    """A picture that fits its space and never stops the space from shrinking
    (a plain QLabel with a pixmap insists on the pixmap's size)."""

    def __init__(self, min_h=120):
        super().__init__()
        self._pm = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(80, min_h)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._fit)

    def set_image(self, pm):
        self._pm = pm
        self._fit()

    def clear(self):
        self._pm = None
        super().clear()

    def _fit(self):
        if self._pm is None or self._pm.isNull():
            return
        super().setPixmap(self._pm.scaled(max(1, self.width()), max(1, self.height()), Qt.KeepAspectRatio,
                                          Qt.SmoothTransformation))

    def resizeEvent(self, e):
        self._timer.start()                     # rescale when resizing pauses
        super().resizeEvent(e)
