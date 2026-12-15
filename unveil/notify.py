"""Desktop notifications when long work finishes (cleaning, blur check, map training).

Uses the system tray (a Windows notification, or the desktop's notification
service on Linux). Falls back to notify-send on Linux desktops without a tray.
The taskbar button also flashes. Settings in unveil_state.json under "notify"."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys

from PySide6 import QtCore, QtWidgets

from . import core

DEFAULTS = {"enabled": True, "min_secs": 30, "background_only": False}


def settings():
    s = dict(DEFAULTS)
    s.update(core.load_state().get("notify") or {})
    return s


def save_settings(**kw):
    s = settings()
    s.update(kw)
    core.save_state({"notify": s})


class Notifier(QtCore.QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.tray = None
        self.sent = []                                   # (title, text, how) - for the self-test and the log

    def _tray(self):
        if self.tray is None and QtWidgets.QSystemTrayIcon.isSystemTrayAvailable():
            icon = self.window.windowIcon()
            if icon.isNull():
                icon = QtWidgets.QApplication.style().standardIcon(QtWidgets.QStyle.SP_ComputerIcon)
            self.tray = QtWidgets.QSystemTrayIcon(icon, self)
            self.tray.setToolTip(core.APP_NAME)
            menu = QtWidgets.QMenu()
            menu.addAction(f"Show {core.APP_NAME}", self.show_window)
            menu.addAction("Turn notifications off", lambda: save_settings(enabled=False))
            self.tray.setContextMenu(menu)
            self._menu = menu
            self.tray.messageClicked.connect(self.show_window)
            self.tray.activated.connect(lambda reason: self.show_window()
                                        if reason == QtWidgets.QSystemTrayIcon.Trigger else None)
        return self.tray

    def show_window(self):
        w = self.window
        if w.isMinimized():
            w.showNormal()
        w.show()
        w.raise_()
        w.activateWindow()

    def finished(self, title, text, secs=None, force=False, warn=False):
        """Work is done. Shows a notification if they're on and the work took long enough.
        Returns how it was shown ("tray", "notify-send") or None."""
        s = settings()
        if not force:
            if not s.get("enabled", True):
                return None
            if secs is not None and secs < float(s.get("min_secs", 30)):
                return None
            if s.get("background_only") and self.window.isActiveWindow() and not self.window.isMinimized():
                return None
        if secs is not None and secs >= 60 and not re.search(r"\bin \d", text):   # unless it says already
            text = f"{text}\n(took {_human(secs)})"
        how = None
        tray = self._tray()
        if tray is not None:
            tray.show()
            icon = QtWidgets.QSystemTrayIcon.Warning if warn else QtWidgets.QSystemTrayIcon.Information
            tray.showMessage(f"{core.APP_NAME}: {title}", text, icon, 10000)
            how = "tray"
        elif sys.platform.startswith("linux") and shutil.which("notify-send"):
            try:
                subprocess.Popen(["notify-send", "-a", core.APP_NAME, f"{core.APP_NAME}: {title}", text])
                how = "notify-send"
            except OSError:
                pass
        try:
            QtWidgets.QApplication.alert(self.window, 0)    # flash the taskbar button until looked at
        except Exception:
            pass
        self.sent.append((title, text, how))
        core.alog(f"Notification ({how or 'not shown'}): {title} - {text.splitlines()[0]}")
        return how


def _human(secs):
    secs = int(round(secs))
    if secs < 90:
        return f"{secs} s"
    m, s = divmod(secs, 60)
    if m < 60:
        return f"{m} min {s:02d} s" if m < 10 else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


class NotifySection(QtWidgets.QWidget):
    """The settings block (put inside a Section by the Settings tab)."""

    def __init__(self, notifier_getter, parent=None):
        super().__init__(parent)
        self.get = notifier_getter
        s = settings()
        lay = QtWidgets.QGridLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.on = QtWidgets.QCheckBox("Show a desktop notification when long work finishes "
                                      "(cleaning, blur check, hot-pixel map training)")
        self.on.setChecked(bool(s["enabled"]))
        self.secs = QtWidgets.QSpinBox()
        self.secs.setRange(0, 3600)
        self.secs.setSuffix(" s")
        self.secs.setValue(int(s["min_secs"]))
        self.secs.setToolTip("Work that finishes quicker than this doesn't notify. 0 = always.")
        self.bg = QtWidgets.QCheckBox(f"Only when {core.APP_NAME} isn't the window in front")
        self.bg.setChecked(bool(s["background_only"]))
        test = QtWidgets.QPushButton("Send a test notification")
        test.clicked.connect(self.test)
        lay.addWidget(self.on, 0, 0, 1, 3)
        lay.addWidget(QtWidgets.QLabel("Only for work that took at least"), 1, 0)
        lay.addWidget(self.secs, 1, 1)
        lay.addWidget(test, 1, 2, alignment=QtCore.Qt.AlignLeft)
        lay.addWidget(self.bg, 2, 0, 1, 3)
        lay.setColumnStretch(2, 1)
        self.on.toggled.connect(self._save)
        self.bg.toggled.connect(self._save)
        self.secs.valueChanged.connect(self._save)
        self._sync()

    def _sync(self):
        self.secs.setEnabled(self.on.isChecked())
        self.bg.setEnabled(self.on.isChecked())

    def _save(self, *_):
        save_settings(enabled=self.on.isChecked(), min_secs=self.secs.value(), background_only=self.bg.isChecked())
        self._sync()

    def test(self):
        n = self.get()
        how = n.finished("Test", "Notifications are working.", force=True) if n else None
        if not how:
            QtWidgets.QMessageBox.information(
                self, "Notifications", "This desktop doesn't offer notifications to Unveil "
                "(no system tray or notification service found). The taskbar button still flashes.")

