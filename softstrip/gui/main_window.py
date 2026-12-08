"""Main window: sidebar navigation + stacked pages."""

from PySide6.QtCore import QSettings, QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QStackedWidget,
                               QVBoxLayout, QWidget)

from .. import __version__
from . import theme
from .decode_page import DecodePage
from .encode_page import EncodePage
from .selftest_page import SelfTestPage
from .verify_page import VerifyPage
from .widgets import logo_pixmap


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Softstrip")
        self.setWindowIcon(self._icon())
        self.setMinimumSize(1120, 720)
        self.settings = QSettings("SoftstripTool", "Softstrip")

        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---------------------------------------------------------------- sidebar
        side = QFrame()
        side.setObjectName("Sidebar")
        side.setFixedWidth(236)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(16, 22, 16, 16)
        sl.setSpacing(4)
        brand = QHBoxLayout()
        brand.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(logo_pixmap(38))
        logo.setFixedSize(38, 38)
        brand.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(0)
        t = QLabel("Softstrip")
        t.setObjectName("AppTitle")
        s = QLabel("Encoder · Decoder")
        s.setObjectName("AppSub")
        names.addWidget(t)
        names.addWidget(s)
        brand.addLayout(names, 1)
        sl.addLayout(brand)
        sl.addSpacing(22)

        self.stack = QStackedWidget()
        self.pages = [
            ("Encode", "encode", EncodePage(self.settings)),
            ("Decode", "decode", DecodePage(self.settings)),
            ("Verify", "verify", VerifyPage(self.settings)),
            ("Self-test", "selftest", SelfTestPage(self.settings)),
        ]
        self.nav = QButtonGroup(self)
        self.nav.setExclusive(True)
        for i, (label, ico, page) in enumerate(self.pages):
            b = QPushButton(label)
            b.setProperty("nav", True)
            b.setCheckable(True)
            b.setIcon(theme.icon(ico, theme.MUTED, 20, on_color=theme.ACCENT))
            b.setIconSize(QSize(20, 20))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, n=i: self.stack.setCurrentIndex(n))
            self.nav.addButton(b)
            sl.addWidget(b)
            host = QWidget()
            hl = QVBoxLayout(host)
            hl.setContentsMargins(28, 24, 28, 24)
            hl.addWidget(page)
            self.stack.addWidget(host)
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, activated=lambda n=i, btn=b: (btn.setChecked(True),
                                                                                       self.stack.setCurrentIndex(n)))
            if i == 0:
                b.setChecked(True)
        sl.addStretch(1)

        tip = QFrame()
        tip.setObjectName("TipCard")
        tl = QVBoxLayout(tip)
        tl.setContentsMargins(14, 12, 14, 12)
        tl.setSpacing(3)
        tt = QLabel("Print at 100 %")
        tt.setObjectName("TipTitle")
        tx = QLabel("Choose “Actual size”, never “Fit to page” — scaling changes the cell size and can make strips unreadable.")
        tx.setObjectName("TipText")
        tx.setWordWrap(True)
        tl.addWidget(tt)
        tl.addWidget(tx)
        sl.addWidget(tip)
        sl.addSpacing(6)
        v = QLabel(f"Version {__version__}")
        v.setObjectName("Version")
        sl.addWidget(v)

        outer.addWidget(side)
        outer.addWidget(self.stack, 1)

        geo = self.settings.value("window/geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        else:
            self.resize(1260, 820)

    @staticmethod
    def _icon():
        from PySide6.QtGui import QIcon
        return QIcon(logo_pixmap(128))

    def closeEvent(self, event):
        self.settings.setValue("window/geometry", self.saveGeometry())
        for _l, _i, page in self.pages:
            page.shutdown()
        super().closeEvent(event)
