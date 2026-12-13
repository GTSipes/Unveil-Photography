"""Unveil main window: Library, Clean, Review, Develop, Combine and Settings tabs."""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from pathlib import Path

from PySide6 import QtCore, QtGui, QtNetwork, QtWidgets

from . import core
from .widgets import apply_dark_theme

Qt = QtCore.Qt


TAB_TIPS = {
    "Library": "Browse your photo folders: see which photos are cleaned, blurry or edited, tag the filter used, "
               "rate and label them, import from a memory card, and clean or develop a selection.",
    "Clean": "Remove the camera's hot pixels: cleans photos into the output folder (originals are never changed), "
             "runs queued sets, or watches a folder for new photos.",
    "Review": "Check cleaned photos for blur, missed focus and soft burst frames; mark them Keep or Delete, "
              "and train the blur check for each camera.",
    "Develop": "Colour one photo: infrared looks, white balance, channel swap, tone and Photoshop actions; "
               "save it at full size or send it to GIMP. Settings are remembered per photo.",
    "Combine": "Blend two shots of the same scene, such as UV + visible or IR + visible, lined up automatically.",
    "Settings": "Outside programs (Darktable, GIMP), the GIMP plugin, the face model, and where Unveil keeps "
                "its data and logs.",
}


class ScrollTabs(QtWidgets.QTabWidget):
    """Tabs whose pages sit in scroll areas: when the window is smaller than a page
    needs, scrollbars appear instead of the page being cut off. The rest of the
    program still talks about the pages themselves (setCurrentWidget(self.review))."""

    def __init__(self):
        super().__init__()
        self._area = {}

    def add_page(self, page, name):
        area = QtWidgets.QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QtWidgets.QFrame.NoFrame)
        area.setWidget(page)
        self._area[page] = area
        self.addTab(area, name)

    def setCurrentWidget(self, page):
        super().setCurrentWidget(self._area.get(page, page))

    def currentWidget(self):
        w = super().currentWidget()
        return w.widget() if isinstance(w, QtWidgets.QScrollArea) and w in self._area.values() else w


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


def is_gimp_return(path):
    return bool(re.search(r"_gimp(_\d+)?$", Path(path).stem, re.I))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(core.APP_NAME)
        self.setAcceptDrops(True)
        for name in ("unveil.ico", "unveil.png", "icon.png"):
            icon = core.HERE / name
            if icon.exists():
                self.setWindowIcon(QtGui.QIcon(str(icon)))
                break

        from .library_tab import LibraryTab
        from .combine_tab import CombineTab
        from .clean_tab import CleanTab
        from .review_tab import ReviewTab
        from .develop_tab import DevelopTab
        from .settings_tab import SettingsTab

        self.tabs = ScrollTabs()
        self.tabs.setDocumentMode(True)
        self.setCentralWidget(self.tabs)
        self.clean = CleanTab(self)
        self.library = LibraryTab(self)
        self.review = ReviewTab(self)
        self.develop = DevelopTab(self)
        self.combine = CombineTab(self)
        from .settings_tab import apply_ffmpeg, apply_gpu
        apply_ffmpeg()                      # before any video is opened or cleaned
        apply_gpu()
        self.settings_tab = SettingsTab(self)
        for w, name in ((self.library, "Library"), (self.clean, "Clean"), (self.review, "Review"),
                        (self.develop, "Develop"), (self.combine, "Combine"), (self.settings_tab, "Settings")):
            self.tabs.add_page(w, name)
            self.tabs.setTabToolTip(self.tabs.count() - 1, TAB_TIPS[name])
            w.status.connect(self.show_status)
        from .widgets import guard_all
        guard_all(self)
        self.clean.cleaned.connect(self._after_clean)
        self.review.openInDevelop.connect(self.open_in_develop)
        self.library.openInDevelop.connect(self.open_in_develop)
        self.library.sendToGimp.connect(self.send_to_gimp)
        if hasattr(self.review, "sendToGimp"):
            self.review.sendToGimp.connect(self.send_to_gimp)

        # older blur-check results: mark them / measure portrait photos' faces upright, quietly
        self._upgrade_stop = threading.Event()
        QtCore.QTimer.singleShot(8000, self._upgrade_focus)

        # GIMP round trip: heartbeat so the plugin knows we're running; inbox for returned photos
        from . import gimp as G
        self.gimp_inbox = G.Inbox()
        G.heartbeat()
        try:
            G.refresh_plugin()
        except Exception as e:
            core.alog(f"GIMP: couldn't refresh the plugin: {e}", "warning")
        self.hb_timer = QtCore.QTimer(self)
        self.hb_timer.timeout.connect(G.heartbeat)
        self.hb_timer.start(5000)
        self.inbox_timer = QtCore.QTimer(self)
        self.inbox_timer.timeout.connect(self._poll_gimp)
        self.inbox_timer.start(1500)
        self._recent = {}                       # path -> time opened (GIMP inbox and forwarded paths)
        self.server = QtNetwork.QLocalServer(self)
        QtNetwork.QLocalServer.removeServer(_server_name())   # stale one from a crash (nothing answered)
        if self.server.listen(_server_name()):
            self.server.newConnection.connect(self._incoming)
        else:
            core.alog(f"Single-instance server not started: {self.server.errorString()}", "warning")

        self.status_lbl = QtWidgets.QLabel("Ready.")
        self.statusBar().addWidget(self.status_lbl, 1)
        self.busy_lbl = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self.busy_lbl)
        self.pending_close_btn = QtWidgets.QPushButton("Closing when finished \u2013 keep open")
        self.pending_close_btn.setToolTip(f"{core.APP_NAME} will close by itself when the work in progress "
                                          "has finished. Click to keep it open.")
        self.pending_close_btn.setStyleSheet("QPushButton { color: #c9a227; font-weight: bold; }")
        self.pending_close_btn.clicked.connect(self._cancel_pending_close)
        self.pending_close_btn.hide()
        self.statusBar().addPermanentWidget(self.pending_close_btn)

        st = core.load_state()
        geo = st.get("geometry")
        if geo:
            self.restoreGeometry(QtCore.QByteArray.fromBase64(geo.encode()))
        else:
            self.resize(1400, 900)
        self.tabs.setCurrentIndex(int(st.get("tab", 0)) % self.tabs.count())
        self.tabs.currentChanged.connect(lambda i: core.save_state({"tab": i}))

    def show_status(self, text):
        self.status_lbl.setText(text)

    def set_busy(self, on):
        self.busy_lbl.setText("Cleaning..." if on else "")

    def _after_clean(self, flagged):
        self.review.after_clean()
        if flagged:
            self.show_status(f"Blur check: {flagged} photo{'s' if flagged != 1 else ''} flagged - see Review.")

    def send_to_gimp(self, files):
        """Open files in GIMP (asks first for more than 10)."""
        from . import gimp as G
        from .settings_tab import find_tool
        exe = find_tool("gimp")
        if not exe:
            QtWidgets.QMessageBox.information(self, "GIMP", "Set where GIMP is in Settings > Outside programs.")
            return
        files = [f for f in files if f]
        if not files:
            return
        if len(files) > 10 and QtWidgets.QMessageBox.question(
                self, "GIMP", f"Open {len(files)} photos in GIMP at once?") != QtWidgets.QMessageBox.Yes:
            return
        try:
            G.send(exe, files)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "GIMP", f"Couldn't start GIMP: {e}")
            return
        self.show_status(f"Opening {len(files)} photo{'s' if len(files) != 1 else ''} in GIMP. When done, use "
                         "File > Send back to Unveil there (install the plugin in Settings).")

    def _poll_gimp(self):
        for e in self.gimp_inbox.poll():
            p = e.get("path")
            if p and Path(p).is_file():
                self.handle_paths([p])

    def _incoming(self):
        """Another Unveil start handed over its photos/folders."""
        while self.server.hasPendingConnections():
            sock = self.server.nextPendingConnection()
            buf = bytearray()

            def read(sock=sock, buf=buf):
                buf.extend(bytes(sock.readAll()))

            def done(sock=sock, buf=buf):
                read()
                try:
                    paths = json.loads(bytes(buf).decode("utf-8")).get("paths", [])
                except Exception:
                    paths = []
                core.alog(f"Another start handed over: {paths or 'nothing'}")
                self.handle_paths(paths)
                sock.deleteLater()
            sock.readyRead.connect(read)
            sock.disconnected.connect(done)

    def handle_paths(self, paths):
        """Open photos in Develop / folders in Review, and bring the window forward."""
        now = time.time()
        for a in paths:
            p = Path(a)
            key = str(p).lower()
            if now - self._recent.get(key, 0) < 15:
                continue                              # same photo via GIMP inbox and a forwarded start
            self._recent[key] = now
            if p.is_dir():
                self.tabs.setCurrentWidget(self.review)
                self.review.set_folder(p, scan=False)
            elif self.develop.accepts(p):
                gimp = is_gimp_return(p)
                if gimp:
                    core.alog(f"GIMP: received {p}")
                    self.show_status(f"Back from GIMP: {p.name}")
                # the photo being edited keeps its settings; a GIMP copy opens without a look
                self.open_in_develop(str(p), fresh=gimp)
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def open_in_develop(self, path, fresh=False):
        if path:
            self.tabs.setCurrentWidget(self.develop)
            self.develop.load(path, fresh=fresh)

    # --- dropping files on the window
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        if not paths:
            return
        cur = self.tabs.currentWidget()
        if cur is self.develop:
            photo = next((p for p in paths if self.develop.accepts(p)), None)
            if photo:
                self.develop.load(photo)
            return
        if cur is self.library and paths[0].is_dir():
            self.library.open_folder(paths[0])
            return
        if cur is self.review and paths[0].is_dir():
            self.review.set_folder(paths[0])
            return
        self.tabs.setCurrentWidget(self.clean)
        self.clean.add_paths([str(p) for p in paths])

    # --- closing
    def busy_tasks(self):
        """[(what, finishes_by_itself)] from every tab."""
        out = []
        for tab in (self.clean, self.library, self.review, self.develop, self.combine):
            try:
                out += tab.busy_tasks()
            except Exception as e:                       # never block closing on a check
                core.alog(f"busy check failed for {type(tab).__name__}: {e}", "warning")
        return out

    def _ask_close(self, tasks):
        """'keep', 'later' or 'now'."""
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle(f"{core.APP_NAME} is still working")
        box.setText(f"{core.APP_NAME} is still working on:\n\n" + "\n".join(f"  \u2022  {t}" for t, _ in tasks))
        box.setInformativeText(
            "Close now stops this part-way: a photo being saved or copied is left unfinished (with .part in its "
            "name) and cleaning stops after the files in progress. Your original photos are never touched.")
        keep = box.addButton(f"Keep {core.APP_NAME} open", QtWidgets.QMessageBox.RejectRole)
        later = None
        if all(fin for _, fin in tasks):
            later = box.addButton("Close when finished", QtWidgets.QMessageBox.AcceptRole)
        now = box.addButton("Close now", QtWidgets.QMessageBox.DestructiveRole)
        box.setDefaultButton(keep)
        box.setEscapeButton(keep)
        box.exec()
        clicked = box.clickedButton()
        return "now" if clicked is now else "later" if (later is not None and clicked is later) else "keep"

    def _cancel_pending_close(self):
        if hasattr(self, "idle_timer"):
            self.idle_timer.stop()
        self.pending_close_btn.hide()
        core.alog("Close when finished: cancelled")
        self.show_status(f"{core.APP_NAME} will stay open.")

    def _close_when_idle(self):
        if not self.busy_tasks():
            self.idle_timer.stop()
            self._close_confirmed = True
            core.alog("Closing now that the work in progress has finished")
            self.close()

    def _upgrade_focus(self):
        """Background pass over blur-check results made before faces were measured on
        the upright photo (see FocusService.upgrade_orientation)."""
        def work():
            try:
                svc = core.focus_service()
                m, r, gone = svc.upgrade_orientation(cancel=self._upgrade_stop)
                if m or r:
                    core.alog(f"Blur check results brought up to date: {m} marked, "
                              f"{r} portrait photo{'s' if r != 1 else ''} had faces measured again upright"
                              + (f", {gone} no longer on disk" if gone else ""))
            except Exception as e:
                core.alog(f"Blur check results: update skipped ({e})", "warning", exc=True)
            try:
                svc = core.focus_service()
                m, r, gone = svc.upgrade_noise(cancel=self._upgrade_stop)
                if m or r:
                    core.alog(f"Blur check allows for high-ISO grain now: {r} photo{'s' if r != 1 else ''} "
                              f"at high ISO measured again, {m} marked"
                              + (f", {gone} no longer on disk" if gone else ""))
            except Exception as e:
                core.alog(f"Blur check grain update skipped ({e})", "warning", exc=True)
        threading.Thread(target=work, daemon=True, name="focus-upgrade").start()

    def closeEvent(self, e):
        if not getattr(self, "_close_confirmed", False):
            tasks = self.busy_tasks()
            if tasks:
                choice = self._ask_close(tasks)
                core.alog(f"Close asked while busy ({'; '.join(t for t, _ in tasks)}): {choice}")
                if choice == "keep":
                    if hasattr(self, "idle_timer"):
                        self.idle_timer.stop()
                    self.pending_close_btn.hide()
                    self.show_status("Still running.")
                    e.ignore()
                    return
                if choice == "later":
                    if not hasattr(self, "idle_timer"):
                        self.idle_timer = QtCore.QTimer(self)
                        self.idle_timer.timeout.connect(self._close_when_idle)
                    self.idle_timer.start(1000)
                    self.pending_close_btn.show()
                    self.show_status(f"{core.APP_NAME} will close when the work in progress has finished.")
                    e.ignore()
                    return
                self.review.stop.set()                    # "now": stop what can be stopped
                self.library.import_stop.set()
                self.library.batch_stop.set()
                if self.develop._video_stop is not None:
                    self.develop._video_stop.set()
        self._upgrade_stop.set()                  # the quiet blur-check update picks up next time
        core.save_state({"geometry": bytes(self.saveGeometry().toBase64()).decode()})
        self.develop.close()
        from . import gimp as G
        G.clear_heartbeat()
        self.clean.shutdown()
        try:
            core.focus_service().flush()          # Keep/Delete answers saved in the background
        except Exception:
            pass
        core.flush_state()
        core.alog(f"{core.APP_NAME} closed")
        super().closeEvent(e)


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(argv)
    if forward_to_running(argv[1:]):          # already running: hand over and quit (no second log)
        return 0
    core.setup_logging()
    app.setApplicationName(core.APP_NAME)
    app.setOrganizationName(core.APP_NAME)
    app.setDesktopFileName("unveil")          # Linux: matches unveil.desktop (taskbar icon, Wayland app id)
    apply_dark_theme(app)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Unveil.App")
        except Exception:
            pass
    w = MainWindow()
    w.show()
    if argv[1:]:                              # a photo or folder given (e.g. from GIMP or "Open with")
        w.handle_paths(argv[1:])
    return app.exec()
