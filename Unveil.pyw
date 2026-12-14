"""Unveil - clean, review and colour infrared (and later UV) photos.

Double-click to start. Needs PySide6:  py -m pip install PySide6
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

try:
    import PySide6  # noqa: F401
except ImportError:
    msg = ("Unveil needs PySide6 (Qt for Python).\n\n"
           "Open a Command Prompt and run:\n\n"
           f'    "{sys.executable}" -m pip install PySide6\n\n'
           "then start Unveil again.")
    try:
        import tkinter as tk
        from tkinter import messagebox
        r = tk.Tk()
        r.withdraw()
        messagebox.showerror("Unveil", msg)
    except Exception:
        print(msg)
    sys.exit(1)

from unveil.boot import main  # noqa: E402  (shows the splash, then loads the rest)

if __name__ == "__main__":
    sys.exit(main())
