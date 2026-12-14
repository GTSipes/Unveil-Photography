"""Start-up: a small splash window with a progress bar, shown as soon as Qt is up,
while the heavy parts (numpy, OpenCV, the cleaning and colour engines, the tabs)
load. Nothing here imports those parts at module level, so the splash appears
before they start loading."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtNetwork, QtWidgets
from PySide6.QtCore import Qt

HERE = Path(__file__).resolve().parent.parent          # the program folder
APP_NAME = "Unveil"

# What start-up does, in order, with a rough share of the time each takes
# (measured on the laptop; only used to move the bar evenly).
STEPS = [
    ("numpy", "Loading numpy and OpenCV", 18),
    ("engine", "Loading the hot-pixel and noise engine", 10),
    ("color", "Loading the colour and develop engine", 14),
    ("tools", "Loading the focus and retouch tools", 6),
    ("settings", "Reading your settings", 4),
    ("Clean", "Building the Clean tab", 6),
    ("Library", "Building the Library tab", 8),
    ("Review", "Building the Review tab", 6),
    ("Develop", "Building the Develop tab", 12),
    ("Combine", "Building the Combine tab", 4),
    ("Settings", "Building the Settings tab", 3),
    ("gimp", "Checking the GIMP link", 3),
    ("window", "Opening the window", 2),
]


def version():
    """VERSION from core.py without importing it (that would load everything)."""
    try:
        m = re.search(r'^VERSION = "([^"]+)"', (HERE / "unveil" / "core.py").read_text(encoding="utf-8"), re.M)
        return m.group(1) if m else ""
    except OSError:
        return ""


def _server_name():
    """One Unveil per user: a second start hands its photo/folder to the first."""
    import getpass
    try:
        user = getpass.getuser()
    except Exception:
        user = "user"
    return "Unveil-" + re.sub(r"[^A-Za-z0-9_.-]", "_", user)


def forward_to_running(paths):
    """If Unveil is already running, give it these paths and return True."""
    sock = QtNetwork.QLocalSocket()
    sock.connectToServer(_server_name())
    if not sock.waitForConnected(1000):
        return False
    sock.write(json.dumps({"paths": [str(p) for p in paths]}).encode("utf-8"))
    sock.flush()
    sock.waitForBytesWritten(2000)
    sock.disconnectFromServer()
    return True


class Splash(QtWidgets.QWidget):
    """A frameless start-up window: icon, name, version, what's loading, progress bar."""

    def __init__(self, steps=STEPS):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.steps = list(steps)
        self.weights = {k: w for k, _, w in self.steps}
        self.texts = {k: t for k, t, _ in self.steps}
        self.total = sum(self.weights.values()) or 1
        self.done = 0
        self.current = None
        self.started = time.time()
        self.log = []                                   # (step, seconds) for the app log
        self.closed = False
        self._final = None
        self.setFixedSize(480, 230)
        self.setObjectName("splash")
        self.setStyleSheet(
            "#splash { background: #1f2124; border: 1px solid #3a3d42; border-radius: 10px; }"
            "QLabel { color: #d8dadf; background: transparent; }"
            "#title { font-size: 22pt; font-weight: 600; color: #f0f1f3; }"
            "#sub { color: #8b9099; }"
            "#what { color: #b9bcc3; }"
            "QProgressBar { background: #2b2e33; border: none; border-radius: 4px; height: 8px; }"
            "QProgressBar::chunk { background: #c9a227; border-radius: 4px; }")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 22)
        top = QtWidgets.QHBoxLayout()
        icon = QtWidgets.QLabel()
        for name in ("unveil.png", "icon.png"):
            p = HERE / name
            if p.exists():
                pm = QtGui.QPixmap(str(p))
                if not pm.isNull():
                    icon.setPixmap(pm.scaled(72, 72, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                    break
        top.addWidget(icon)
        names = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel(APP_NAME)
        title.setObjectName("title")
        v = version()
        sub = QtWidgets.QLabel(("Version " + v + "  ·  " if v else "") + "infrared photo cleaner and developer")
        sub.setObjectName("sub")
        names.addWidget(title)
        names.addWidget(sub)
        top.addLayout(names, 1)
        lay.addLayout(top)
        lay.addStretch(1)
        self.what = QtWidgets.QLabel("Starting...")
        self.what.setObjectName("what")
        lay.addWidget(self.what)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        lay.addWidget(self.bar)
        scr = QtGui.QGuiApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            self.move(g.center() - self.rect().center())

    def step(self, key, text=None):
        """Mark the previous step done and show this one as loading."""
        now = time.time()
        if self.current is not None:
            self.done += self.weights.get(self.current, 0)
            self.log.append((self.current, now - self._t))
        self.current, self._t = key, now
        self.what.setText((text or self.texts.get(key) or str(key)) + "...")
        self.bar.setValue(int(1000 * min(self.done, self.total) / self.total))
        self._pump()

    def _pump(self):
        if self.isVisible():
            self.repaint()
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)

    def finish(self, window=None):
        if self.current is not None:
            self.log.append((self.current, time.time() - self._t))
            self.current = None
        self.bar.setValue(1000)
        self._pump()
        self._final = self.summary()
        self.closed = True
        self.close()
        self.deleteLater()

    def summary(self):
        if self._final:
            return self._final
        return ", ".join(f"{k} {s:.1f}s" for k, s in self.log) + f"; total {time.time() - self.started:.1f}s"


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    if forward_to_running(argv[1:]):          # already running: hand over and quit (no splash, no second log)
        return 0
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setDesktopFileName("unveil")          # Linux: matches unveil.desktop (taskbar icon, Wayland app id)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Unveil.App")
        except Exception:
            pass
    splash = Splash()
    splash.show()
    splash.step("numpy")
    try:
        sys.path.insert(0, str(HERE))
        import numpy  # noqa: F401
        import cv2  # noqa: F401
        splash.step("engine")
        import ir_hotpixel_fix  # noqa: F401
        splash.step("color")
        import ir_color  # noqa: F401
        splash.step("tools")
        import ir_focus  # noqa: F401
        import ir_retouch  # noqa: F401
        splash.step("settings")
        from . import core
        core.setup_logging()
        from .app import MainWindow
        from .widgets import apply_dark_theme
        apply_dark_theme(app)
        w = MainWindow(progress=splash.step)
        splash.step("window")
        w.show()
        splash.finish(w)
        w.raise_()                            # the splash had the focus: hand it to the window
        w.activateWindow()
        core.alog(f"Start-up: {splash.summary()}")
    except BaseException:
        if not splash.closed:
            splash.close()
        raise
    if argv[1:]:                              # a photo or folder given (e.g. from GIMP or "Open with")
        w.handle_paths(argv[1:])
    return app.exec()
