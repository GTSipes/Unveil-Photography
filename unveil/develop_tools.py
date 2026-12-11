"""Develop's on-photo tools: spot removal (click a spot), crop (drag the box)
and the histogram. The tools only handle the mouse and draw; DevelopTab owns
the settings and does the image work (see develop_tab.py, ir_retouch.py)."""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .widgets import COLORS

Qt = QtCore.Qt


def _pen(color, width=1.5, style=Qt.SolidLine):
    p = QtGui.QPen(QtGui.QColor(color), width)
    p.setStyle(style)
    return p


def _ring(p, x, y, r, color, width=1.5, style=Qt.SolidLine):
    """A circle that shows on light and dark photos: dark outline under a coloured one."""
    p.setBrush(Qt.NoBrush)
    p.setPen(_pen("#000000", width + 2, style))
    p.drawEllipse(QtCore.QPointF(x, y), r, r)
    p.setPen(_pen(color, width, style))
    p.drawEllipse(QtCore.QPointF(x, y), r, r)


class SpotTool:
    """Click a spot to remove it (the source is found automatically); drag a
    circle to move it, drag its dashed source circle to copy from somewhere
    else; right-click (or select + Delete) removes one; [ and ] change the size."""

    def __init__(self, owner):
        self.owner = owner              # DevelopTab: spot_view(), add_spot(), move_spot(), delete_spot(), ...
        self.cursor = None              # hover position, image pixels
        self.drag = None                # (index, "spot" | "source", dx, dy)
        self.live = None                # (index, which, x, y) while dragging

    def _hit(self, ix, iy):
        best = None
        for i, (x, y, r, sx, sy, kind) in enumerate(self.owner.spot_view()):
            if sx is not None and i == self.owner.selected_spot:
                d = math.hypot(ix - sx, iy - sy)
                if d <= max(r, 4 / self.owner.canvas.zoom):
                    return i, "source", sx - ix, sy - iy
            d = math.hypot(ix - x, iy - y)
            if d <= max(r, 4 / self.owner.canvas.zoom) and (best is None or d < best[0]):
                best = (d, i, x - ix, y - iy)
        return (best[1], "spot", best[2], best[3]) if best else None

    def press(self, ix, iy, e):
        if e.button() == Qt.RightButton:
            h = self._hit(ix, iy)
            if h:
                self.owner.delete_spot(h[0])
            return True
        if e.button() != Qt.LeftButton:
            return False
        if e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier):
            return False                # hold Shift or Ctrl to pan instead
        h = self._hit(ix, iy)
        if h:
            self.owner.select_spot(h[0])
            self.drag = h
            self.live = (h[0], h[1], ix + h[2], iy + h[3])
        else:
            self.owner.add_spot(ix, iy)
            self.drag = None
        return True

    def move(self, ix, iy, e):
        if self.drag:
            i, which, dx, dy = self.drag
            self.live = (i, which, ix + dx, iy + dy)

    def release(self, ix, iy, e):
        if self.drag and self.live:
            i, which, x, y = self.live
            self.owner.move_spot(i, which, x, y)
        self.drag = self.live = None

    def hover(self, ix, iy):
        self.cursor = None if ix is None else (ix, iy)

    def key(self, e):
        k = e.key()
        if k in (Qt.Key_Delete, Qt.Key_Backspace) and self.owner.selected_spot is not None:
            self.owner.delete_spot(self.owner.selected_spot)
            return True
        if k == Qt.Key_BracketLeft:
            self.owner.change_spot_size(1 / 1.2)
            return True
        if k == Qt.Key_BracketRight:
            self.owner.change_spot_size(1.2)
            return True
        if k == Qt.Key_Z and e.modifiers() & Qt.ControlModifier:
            self.owner.undo_spot()
            return True
        return False

    def paint(self, p, canvas):
        z = canvas.zoom
        if self.owner.show_dust_spots():
            for x, y, r in self.owner.dust_view():
                X, Y = canvas.to_screen(x, y)
                _ring(p, X, Y, max(3.0, r * z * 1.3), "#f0c040", 1.0, Qt.DotLine)
        for i, (x, y, r, sx, sy, kind) in enumerate(self.owner.spot_view()):
            if self.live and self.live[0] == i:
                if self.live[1] == "spot":
                    x, y = self.live[2], self.live[3]
                else:
                    sx, sy = self.live[2], self.live[3]
            X, Y = canvas.to_screen(x, y)
            R = max(3.0, r * z)
            sel = i == self.owner.selected_spot
            color = COLORS.get("accent", "#4da3ff") if sel else "#ffffff"
            _ring(p, X, Y, R, color, 2.0 if sel else 1.2)
            if sel and sx is not None:
                SX, SY = canvas.to_screen(sx, sy)
                _ring(p, SX, SY, R, color, 1.2, Qt.DashLine)
                ang = math.atan2(Y - SY, X - SX)
                p.setPen(_pen(color, 1.2))
                p.drawLine(QtCore.QPointF(SX + math.cos(ang) * R, SY + math.sin(ang) * R),
                           QtCore.QPointF(X - math.cos(ang) * R, Y - math.sin(ang) * R))
        if self.cursor and not self.drag:
            X, Y = canvas.to_screen(*self.cursor)
            _ring(p, X, Y, max(3.0, self.owner.spot_radius_px() * z), "#ffffff", 1.0, Qt.DashLine)


class CropTool:
    """Drag the corners or edges of the box to crop, drag inside it to move it.
    The box keeps the chosen shape; it can't take in the empty corners a
    straightened photo has."""
    HANDLE = 9                       # pixels on screen

    def __init__(self, owner):
        self.owner = owner          # DevelopTab: crop_rect(), crop_aspect(), set_crop(rect, final)
        self.drag = None            # (what, start ix, start iy, rect at start)

    def _rect_px(self):
        w, h = self.owner.canvas.size_img
        x0, y0, x1, y1 = self.owner.crop_rect()
        return x0 * w, y0 * h, x1 * w, y1 * h

    def _hit(self, ix, iy):
        x0, y0, x1, y1 = self._rect_px()
        t = self.HANDLE / max(self.owner.canvas.zoom, 1e-6)
        near = lambda a, b: abs(a - b) <= t
        L, Rr, T, B = near(ix, x0), near(ix, x1), near(iy, y0), near(iy, y1)
        inx, iny = x0 - t <= ix <= x1 + t, y0 - t <= iy <= y1 + t
        if L and T: return "tl"
        if Rr and T: return "tr"
        if L and B: return "bl"
        if Rr and B: return "br"
        if L and iny: return "l"
        if Rr and iny: return "r"
        if T and inx: return "t"
        if B and inx: return "b"
        if x0 < ix < x1 and y0 < iy < y1: return "move"
        return None

    def press(self, ix, iy, e):
        if e.button() != Qt.LeftButton or e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier):
            return False
        what = self._hit(ix, iy)
        if not what:
            return False
        self.drag = (what, ix, iy, self._rect_px())
        return True

    def move(self, ix, iy, e):
        if self.drag:
            self.owner.set_crop(self._dragged(ix, iy), final=False)

    def release(self, ix, iy, e):
        if self.drag:
            self.owner.set_crop(self._dragged(ix, iy), final=True)
        self.drag = None

    def hover(self, ix, iy):
        cur = {"tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor, "tr": Qt.SizeBDiagCursor,
               "bl": Qt.SizeBDiagCursor, "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor,
               "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor, "move": Qt.SizeAllCursor}
        what = None if ix is None else self._hit(ix, iy)
        self.owner.canvas.setCursor(cur.get(what, Qt.CrossCursor))

    def _dragged(self, ix, iy):
        what, sx, sy, (x0, y0, x1, y1) = self.drag
        w, h = self.owner.canvas.size_img
        dx, dy = ix - sx, iy - sy
        if what == "move":
            bw, bh = x1 - x0, y1 - y0
            nx0 = min(max(0.0, x0 + dx), w - bw)
            ny0 = min(max(0.0, y0 + dy), h - bh)
            return [nx0 / w, ny0 / h, (nx0 + bw) / w, (ny0 + bh) / h]
        if "l" in what: x0 = min(x0 + dx, x1 - 16)
        if "r" in what: x1 = max(x1 + dx, x0 + 16)
        if "t" in what: y0 = min(y0 + dy, y1 - 16)
        if "b" in what: y1 = max(y1 + dy, y0 + 16)
        x0, x1 = max(0.0, x0), min(float(w), x1)
        y0, y1 = max(0.0, y0), min(float(h), y1)
        a = self.owner.crop_aspect()
        if a:                                       # keep the shape: the dragged side leads
            bw, bh = x1 - x0, y1 - y0
            if what in ("l", "r"):
                nh = bw / a
                cy = (y0 + y1) / 2
                y0, y1 = cy - nh / 2, cy + nh / 2
            elif what in ("t", "b"):
                nw = bh * a
                cx = (x0 + x1) / 2
                x0, x1 = cx - nw / 2, cx + nw / 2
            else:
                if bw / max(bh, 1e-6) > a:
                    bw = bh * a
                else:
                    bh = bw / a
                if "l" in what: x0 = x1 - bw
                else: x1 = x0 + bw
                if "t" in what: y0 = y1 - bh
                else: y1 = y0 + bh
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:     # shape doesn't fit: shrink it to fit
                k = min(1.0, *(v for v in (
                    ((x1 - x0) - max(0, -x0) - max(0, x1 - w)) / max(x1 - x0, 1e-6),
                    ((y1 - y0) - max(0, -y0) - max(0, y1 - h)) / max(y1 - y0, 1e-6))))
                k = max(k, 0.05)
                ax = x1 if "l" in what else x0
                ay = y1 if "t" in what else y0
                x0, x1 = sorted((ax, ax + (x1 - x0) * k * (-1 if "l" in what else 1)))
                y0, y1 = sorted((ay, ay + (y1 - y0) * k * (-1 if "t" in what else 1)))
        return [x0 / w, y0 / h, x1 / w, y1 / h]

    def paint(self, p, canvas):
        w, h = canvas.size_img
        x0, y0, x1, y1 = self._rect_px() if not self.drag else [
            v * s for v, s in zip(self.owner.crop_rect(), (w, h, w, h))]
        X0, Y0 = canvas.to_screen(x0, y0)
        X1, Y1 = canvas.to_screen(x1, y1)
        FX0, FY0 = canvas.to_screen(0, 0)
        FX1, FY1 = canvas.to_screen(w, h)
        shade = QtGui.QColor(0, 0, 0, 150)
        for r in (QtCore.QRectF(FX0, FY0, FX1 - FX0, Y0 - FY0), QtCore.QRectF(FX0, Y1, FX1 - FX0, FY1 - Y1),
                  QtCore.QRectF(FX0, Y0, X0 - FX0, Y1 - Y0), QtCore.QRectF(X1, Y0, FX1 - X1, Y1 - Y0)):
            if r.width() > 0 and r.height() > 0:
                p.fillRect(r, shade)
        p.setBrush(Qt.NoBrush)
        p.setPen(_pen("#ffffff", 0.8))
        for k in (1, 2):                            # rule of thirds
            xx = X0 + (X1 - X0) * k / 3
            yy = Y0 + (Y1 - Y0) * k / 3
            p.drawLine(QtCore.QPointF(xx, Y0), QtCore.QPointF(xx, Y1))
            p.drawLine(QtCore.QPointF(X0, yy), QtCore.QPointF(X1, yy))
        p.setPen(_pen("#ffffff", 2))
        p.drawRect(QtCore.QRectF(X0, Y0, X1 - X0, Y1 - Y0))
        t = 14
        p.setPen(_pen("#ffffff", 4))
        for cx, cy, sx, sy in ((X0, Y0, 1, 1), (X1, Y0, -1, 1), (X0, Y1, 1, -1), (X1, Y1, -1, -1)):
            p.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(cx + sx * t, cy))
            p.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(cx, cy + sy * t))
        ow, oh = int(round((x1 - x0))), int(round((y1 - y0)))
        p.setPen(_pen("#ffffff", 1))
        p.drawText(QtCore.QPointF(X0 + 6, Y1 - 6), f"{ow} x {oh}")


class Histogram(QtWidgets.QWidget):
    """The finished photo's red, green and blue histogram (whole photo, after
    the look). The triangles show clipping: lit when part of the photo is pure
    black / pure white in a channel; click one to show where on the photo."""
    toggled = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(86)
        self.setMaximumHeight(110)
        self.hist = None
        self.lo = self.hi = 0.0
        self.show_clip = False
        self.setToolTip("Histogram of the finished photo (after the look). Left triangle: pure black, "
                        "right: pure white in a channel. Click either triangle to show the clipped "
                        "parts on the photo (blue = black, red = white).")

    def set_data(self, hist, lo, hi):
        self.hist, self.lo, self.hi = hist, lo, hi
        self.update()

    def mousePressEvent(self, e):
        if e.position().x() < 24 or e.position().x() > self.width() - 24:
            self.show_clip = not self.show_clip
            self.toggled.emit(self.show_clip)
            self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        r = self.rect().adjusted(1, 1, -1, -1)
        p.fillRect(r, QtGui.QColor("#15161a"))
        if self.hist is not None:
            h = np.asarray(self.hist, np.float64)
            top = max(1e-9, float(np.percentile(h[:, 2:-2], 99.7)) * 1.1)
            p.setCompositionMode(QtGui.QPainter.CompositionMode_Plus)
            for c, col in enumerate(((200, 60, 60), (60, 190, 60), (70, 110, 230))):
                path = QtGui.QPainterPath(QtCore.QPointF(r.left(), r.bottom()))
                n = h.shape[1]
                for i in range(n):
                    x = r.left() + r.width() * i / (n - 1)
                    y = r.bottom() - r.height() * min(1.0, h[c, i] / top)
                    path.lineTo(x, y)
                path.lineTo(r.right(), r.bottom())
                path.closeSubpath()
                p.fillPath(path, QtGui.QColor(*col, 200))
            p.setCompositionMode(QtGui.QPainter.CompositionMode_SourceOver)
        for left, val in ((True, self.lo), (False, self.hi)):
            lit = val > 0.0005
            col = QtGui.QColor("#ffffff" if lit else "#555a66")
            if self.show_clip:
                col = QtGui.QColor(COLORS.get("accent", "#4da3ff"))
            x = r.left() + 4 if left else r.right() - 4
            d = 1 if left else -1
            tri = QtGui.QPolygonF([QtCore.QPointF(x, r.top() + 4), QtCore.QPointF(x + d * 12, r.top() + 4),
                                   QtCore.QPointF(x, r.top() + 16)])
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawPolygon(tri)
            if lit:
                p.setPen(QtGui.QColor("#cfd3dc"))
                txt = f"{val * 100:.1f}%"
                fm = p.fontMetrics()
                tx = x + 16 if left else x - 16 - fm.horizontalAdvance(txt)
                p.drawText(QtCore.QPointF(tx, r.top() + 15), txt)
        p.end()


def histogram(img, bins=128):
    """(3 x bins counts, share pure black, share pure white) of a float RGB image."""
    a = np.clip(img.reshape(-1, 3), 0, 1)
    idx = np.minimum((a * bins).astype(np.int32), bins - 1)
    h = np.stack([np.bincount(idx[:, c], minlength=bins) for c in range(3)]).astype(np.float64)
    h /= max(1, a.shape[0])
    lo = float((a <= 0.002).any(1).mean())
    hi = float((a >= 0.998).any(1).mean())
    return h, lo, hi


class MaskTool:
    """Draw and edit the shapes of the selected local adjustment.
    Gradient: drag from where the effect is full to where it ends.
    Ellipse: drag from the centre outwards. Then drag the handles: the centre or the
    middle line moves it, the ends change size / direction, the small inner handle
    the feather. Right-click a shape's handle to delete the shape."""
    R = 7                                   # handle radius on screen

    def __init__(self, owner):
        self.owner = owner                  # DevelopTab: mask_shapes(), to_view(), from_view(), shape_* callbacks
        self.adding = None                  # "gradient" | "ellipse" while drawing a new one
        self.drag = None                    # (shape index, handle name, start view shape)
        self.new = None                     # the shape being drawn (view coords)
        self.cursor = None

    # --- view shapes: canvas pixels (brush strokes have their own tool)
    def _views(self):
        return [(i, self.owner.shape_to_view(s)) for i, s in enumerate(self.owner.mask_shapes())
                if s.get("type") in ("gradient", "ellipse")]

    def _handles(self, v):
        if v["type"] == "gradient":
            mx, my = (v["x1"] + v["x2"]) / 2, (v["y1"] + v["y2"]) / 2
            return {"p1": (v["x1"], v["y1"]), "p2": (v["x2"], v["y2"]), "mid": (mx, my)}
        a = math.radians(v.get("angle", 0))
        ca, sa = math.cos(a), math.sin(a)
        fe = 1 - v.get("feather", 0.3)
        return {"c": (v["x"], v["y"]), "rx": (v["x"] + ca * v["rx"], v["y"] + sa * v["rx"]),
                "ry": (v["x"] - sa * v["ry"], v["y"] + ca * v["ry"]),
                "fe": (v["x"] + ca * v["rx"] * fe, v["y"] + sa * v["rx"] * fe)}

    def _hit(self, ix, iy):
        z = max(self.owner.canvas.zoom, 1e-6)
        best = None
        for i, v in self._views():
            for name, (hx, hy) in self._handles(v).items():
                d = math.hypot(ix - hx, iy - hy) * z
                if d <= self.R + 3 and (best is None or d < best[0]):
                    best = (d, i, name, v)
        return best

    def press(self, ix, iy, e):
        if e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier):
            return False
        if e.button() == Qt.RightButton:
            h = self._hit(ix, iy)
            if h:
                self.owner.shape_delete(h[1])
            return True
        if e.button() != Qt.LeftButton:
            return False
        if self.adding:
            if self.adding == "gradient":
                self.new = {"type": "gradient", "x1": ix, "y1": iy, "x2": ix, "y2": iy + 1}
            else:
                self.new = {"type": "ellipse", "x": ix, "y": iy, "rx": 1.0, "ry": 1.0, "angle": 0.0, "feather": 0.3}
            return True
        h = self._hit(ix, iy)
        if h:
            _, i, name, v = h
            self.drag = (i, name, dict(v), ix, iy)
            return True
        return False                         # elsewhere: pan as usual

    def move(self, ix, iy, e):
        if self.new is not None:
            n = self.new
            if n["type"] == "gradient":
                n["x2"], n["y2"] = ix, iy
            else:
                r = max(2.0, math.hypot(ix - n["x"], iy - n["y"]))
                n["rx"] = n["ry"] = r
            return
        if self.drag:
            i, name, v0, sx, sy = self.drag
            v = dict(v0)
            dx, dy = ix - sx, iy - sy
            if v["type"] == "gradient":
                if name in ("p1", "mid"):
                    v["x1"], v["y1"] = v0["x1"] + dx, v0["y1"] + dy
                if name in ("p2", "mid"):
                    v["x2"], v["y2"] = v0["x2"] + dx, v0["y2"] + dy
            else:
                if name == "c":
                    v["x"], v["y"] = v0["x"] + dx, v0["y"] + dy
                elif name == "rx":
                    v["rx"] = max(2.0, math.hypot(ix - v0["x"], iy - v0["y"]))
                    v["angle"] = math.degrees(math.atan2(iy - v0["y"], ix - v0["x"]))
                elif name == "ry":
                    v["ry"] = max(2.0, math.hypot(ix - v0["x"], iy - v0["y"]))
                elif name == "fe":
                    d = math.hypot(ix - v0["x"], iy - v0["y"])
                    v["feather"] = min(0.99, max(0.0, 1 - d / max(v0["rx"], 1e-6)))
            self.owner.shape_preview(i, v)

    def release(self, ix, iy, e):
        if self.new is not None:
            n, self.new = self.new, None
            ok = (math.hypot(n["x2"] - n["x1"], n["y2"] - n["y1"]) > 3) if n["type"] == "gradient" else n["rx"] > 3
            if ok:
                self.owner.shape_added(n)
            self.adding = None
            return
        if self.drag:
            i = self.drag[0]
            self.drag = None
            self.owner.shape_commit(i)

    def hover(self, ix, iy):
        self.cursor = None if ix is None else (ix, iy)

    def key(self, e):
        return False

    def paint(self, p, canvas):
        views = self._views()
        if self.new is not None:
            views.append((-1, self.new))
        sel_color = COLORS.get("accent", "#4da3ff")
        for i, v in views:
            pv = self.owner.preview_shape(i) if i >= 0 else None
            v = pv or v
            if v["type"] == "gradient":
                x1, y1 = canvas.to_screen(v["x1"], v["y1"])
                x2, y2 = canvas.to_screen(v["x2"], v["y2"])
                dx, dy = x2 - x1, y2 - y1
                L = math.hypot(dx, dy) or 1.0
                nx, ny = -dy / L * 2000, dx / L * 2000            # long lines across the photo
                for (ax, ay), style in (((x1, y1), Qt.SolidLine), ((x2, y2), Qt.DashLine),
                                        (((x1 + x2) / 2, (y1 + y2) / 2), Qt.DotLine)):
                    p.setPen(_pen("#000000", 3, style))
                    p.drawLine(QtCore.QPointF(ax - nx, ay - ny), QtCore.QPointF(ax + nx, ay + ny))
                    p.setPen(_pen("#ffffff", 1.4, style))
                    p.drawLine(QtCore.QPointF(ax - nx, ay - ny), QtCore.QPointF(ax + nx, ay + ny))
            else:
                cx, cy = canvas.to_screen(v["x"], v["y"])
                z = canvas.zoom
                for k, style in ((1.0, Qt.SolidLine), (1 - v.get("feather", 0.3), Qt.DashLine)):
                    if k <= 0.01:
                        continue
                    p.save()
                    p.translate(cx, cy)
                    p.rotate(v.get("angle", 0))
                    p.setBrush(Qt.NoBrush)
                    p.setPen(_pen("#000000", 3, style))
                    p.drawEllipse(QtCore.QPointF(0, 0), v["rx"] * z * k, v["ry"] * z * k)
                    p.setPen(_pen("#ffffff", 1.4, style))
                    p.drawEllipse(QtCore.QPointF(0, 0), v["rx"] * z * k, v["ry"] * z * k)
                    p.restore()
            if i >= 0:
                for name, (hx, hy) in self._handles(v).items():
                    X, Y = canvas.to_screen(hx, hy)
                    p.setPen(_pen("#000000", 1.5))
                    p.setBrush(QtGui.QColor(sel_color if name in ("c", "mid") else "#ffffff"))
                    r = self.R - (2 if name == "fe" else 0)
                    p.drawEllipse(QtCore.QPointF(X, Y), r, r)


class BrushTool:
    """Paint the selected local adjustment's mask. Left-drag paints, right-drag (or
    Erase / X) erases; [ and ] change the brush size; Ctrl+Z takes back the last
    stroke; Shift+drag pans. Strokes are stored in photo pixels like spots."""

    def __init__(self, owner):
        self.owner = owner      # DevelopTab: brush_radius_view(), brush_softness(), brush_erase(), brush_stroke_done()...
        self.pts = None         # the stroke being painted (image pixels)
        self.erasing = False
        self.cursor = None

    def press(self, ix, iy, e):
        if e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier):
            return False
        if e.button() not in (Qt.LeftButton, Qt.RightButton):
            return False
        self.erasing = (e.button() == Qt.RightButton) != bool(self.owner.brush_erase())
        self.pts = [(ix, iy)]
        return True

    def move(self, ix, iy, e):
        if self.pts is None:
            return
        r = max(self.owner.brush_radius_view(), 1e-3)
        lx, ly = self.pts[-1]
        if math.hypot(ix - lx, iy - ly) >= r * 0.2:
            self.pts.append((ix, iy))
        self.cursor = (ix, iy)

    def release(self, ix, iy, e):
        if self.pts is None:
            return
        pts, self.pts = self.pts, None
        if ix is not None and (not pts or (ix, iy) != pts[-1]):
            pts.append((ix, iy))
        self.owner.brush_stroke_done(pts, self.erasing)

    def hover(self, ix, iy):
        self.cursor = None if ix is None else (ix, iy)

    def key(self, e):
        k = e.key()
        if k == Qt.Key_BracketLeft:
            self.owner.brush_size_change(1 / 1.2)
            return True
        if k == Qt.Key_BracketRight:
            self.owner.brush_size_change(1.2)
            return True
        if k == Qt.Key_X:
            self.owner.brush_toggle_erase()
            return True
        if k == Qt.Key_Z and e.modifiers() & Qt.ControlModifier:
            self.owner.brush_undo()
            return True
        return False

    def paint(self, p, canvas):
        z = canvas.zoom
        r = self.owner.brush_radius_view()
        soft = self.owner.brush_softness()
        if self.pts:
            col = QtGui.QColor("#4da3ff" if self.erasing else "#ff4040")
            col.setAlpha(110)
            pen = QtGui.QPen(col, max(1.0, 2 * r * z), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            path = QtGui.QPainterPath()
            X, Y = canvas.to_screen(*self.pts[0])
            path.moveTo(X, Y)
            for x, y in self.pts[1:]:
                X, Y = canvas.to_screen(x, y)
                path.lineTo(X, Y)
            if len(self.pts) == 1:
                path.lineTo(X + 0.1, Y)
            p.drawPath(path)
        if self.cursor is not None:
            X, Y = canvas.to_screen(*self.cursor)
            erase = bool(self.owner.brush_erase())
            for k_, style in ((1.0, Qt.SolidLine), (max(0.05, 1 - 0.6 * soft), Qt.DashLine)):
                p.setBrush(Qt.NoBrush)
                p.setPen(_pen("#000000", 3, style))
                p.drawEllipse(QtCore.QPointF(X, Y), r * z * k_, r * z * k_)
                p.setPen(_pen("#4da3ff" if erase else "#ffffff", 1.4, style))
                p.drawEllipse(QtCore.QPointF(X, Y), r * z * k_, r * z * k_)
