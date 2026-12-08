"""Application bootstrap."""

import sys

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from . import theme


def run():
    if sys.platform == "win32":
        try:                                   # own taskbar identity (icon grouping)
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SoftstripTool.Softstrip")
        except Exception:                      # noqa: BLE001
            pass
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Softstrip")
    app.setOrganizationName("SoftstripTool")
    font = QFont()
    font.setFamilies(["Segoe UI Variable Text", "Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", "Arial"])
    font.setPointSize(10)
    app.setFont(font)
    theme.apply_theme(app)

    from .main_window import MainWindow
    win = MainWindow()
    win.show()
    return app.exec()
