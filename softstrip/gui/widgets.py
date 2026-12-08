"""Reusable building blocks for the Softstrip interface."""

import os

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QImage, QLinearGradient, QPainter, QPainterPath,
                           QPixmap)
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QButtonGroup, QFileDialog, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QStyle, QStyledItemDelegate,
                               QToolButton, QVBoxLayout, QWidget)

from . import theme
from .theme import icon, set_prop, svg_pixmap

ROLE_PATH = Qt.ItemDataRole.UserRole + 1
ROLE_ISDIR = Qt.ItemDataRole.UserRole + 2
ROLE_DETAIL = Qt.ItemDataRole.UserRole + 3
ROLE_COUNT = Qt.ItemDataRole.UserRole + 4          # (files, bytes)


def fmt_bytes(n):
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{int(n)} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0


def hline():
    f = QFrame()
    f.setObjectName("Divider")
    f.setFrameShape(QFrame.Shape.NoFrame)
    return f


def logo_pixmap(size=64):
    """App logo: rounded accent square with a strip-like bar pattern."""
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size * 2
    grad = QLinearGradient(0, 0, s, s)
    grad.setColorAt(0, QColor("#5B82FF"))
    grad.setColorAt(1, QColor(theme.ACCENT_PRESS))
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, s, s), s * 0.26, s * 0.26)
    p.fillPath(path, grad)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("white"))
    x = s * 0.24
    for w in (0.07, 0.04, 0.10, 0.04, 0.07, 0.04, 0.09):
        p.drawRoundedRect(QRectF(x, s * 0.24, s * w, s * 0.52), s * 0.015, s * 0.015)
        x += s * (w + 0.045)
    p.end()
    pm.setDevicePixelRatio(2.0)
    return pm


# --------------------------------------------------------------------------------------
# layout helpers
# --------------------------------------------------------------------------------------
class PageHeader(QWidget):
    def __init__(self, title, subtitle="", parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        t = QLabel(title)
        t.setObjectName("PageTitle")
        lay.addWidget(t)
        if subtitle:
            s = QLabel(subtitle)
            s.setObjectName("PageSub")
            lay.addWidget(s)


class Card(QFrame):
    """White rounded panel with an optional title; optionally collapsible."""

    def __init__(self, title="", subtitle="", collapsible=False, collapsed=False, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 20)
        outer.setSpacing(14)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        if title:
            head = QVBoxLayout()
            head.setSpacing(2)
            t = QLabel(title)
            t.setObjectName("CardTitle")
            head.addWidget(t)
            if subtitle:
                s = QLabel(subtitle)
                s.setObjectName("CardSub")
                s.setWordWrap(True)
                head.addWidget(s)
            self.header.addLayout(head, 1)
            outer.addLayout(self.header)
        self._body = QWidget()
        self.body = QVBoxLayout(self._body)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(14)
        outer.addWidget(self._body, 1)
        self._toggle = None
        if collapsible and title:
            self._toggle = QToolButton()
            self._toggle.setCursor(Qt.CursorShape.PointingHandCursor)
            self._toggle.clicked.connect(self._flip)
            self.header.addWidget(self._toggle, 0, Qt.AlignmentFlag.AlignTop)
            self.set_collapsed(collapsed)

    def add_header_widget(self, w):
        self.header.addWidget(w, 0, Qt.AlignmentFlag.AlignTop)

    def add(self, item, stretch=0):
        if isinstance(item, QWidget):
            self.body.addWidget(item, stretch)
        else:
            self.body.addLayout(item, stretch)

    def _flip(self):
        self.set_collapsed(self._body.isVisible())

    def set_collapsed(self, collapsed):
        self._body.setVisible(not collapsed)
        if self._toggle is not None:
            self._toggle.setIcon(icon("chev-down" if collapsed else "chev-up", theme.MUTED, 18))


def field(label, widget, hint=None):
    """Label above a control (modern stacked form row)."""
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    lab = QLabel(label)
    lab.setObjectName("FieldLabel")
    lay.addWidget(lab)
    lay.addWidget(widget)
    if hint:
        h = QLabel(hint)
        h.setObjectName("Hint")
        h.setWordWrap(True)
        lay.addWidget(h)
    return w


def row(*widgets, spacing=12):
    lay = QHBoxLayout()
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for w in widgets:
        lay.addWidget(w, 1)
    return lay


class PathField(QWidget):
    """Line edit + folder browse button."""

    def __init__(self, placeholder="", parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.button = QPushButton()
        self.button.setIcon(icon("folder", theme.MUTED, 18))
        self.button.setToolTip("Browse…")
        self.button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button.clicked.connect(self._browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(self.button)

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Choose folder", self.edit.text() or os.path.expanduser("~"))
        if d:
            self.edit.setText(d)

    def text(self):
        return self.edit.text()

    def setText(self, t):
        self.edit.setText(t)


def button(text, kind=None, icon_name=None, icon_color=None, size=18):
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    if icon_name:
        col = icon_color or ("#FFFFFF" if kind == "primary" else theme.DANGER if kind == "danger" else theme.MUTED)
        b.setIcon(icon(icon_name, col, size))
        b.setIconSize(QSize(size, size))
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


# --------------------------------------------------------------------------------------
# controls
# --------------------------------------------------------------------------------------
class Switch(QAbstractButton):
    """iOS-style toggle."""

    def __init__(self, checked=False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFixedSize(40, 24)

    def sizeHint(self):
        return QSize(40, 24)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        on = self.isChecked()
        track = QColor(theme.ACCENT if on else "#CBD2E0")
        if not self.isEnabled():
            track.setAlpha(110)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track)
        p.drawRoundedRect(QRectF(2, 2, 36, 20), 10, 10)
        p.setBrush(QColor("white"))
        p.drawEllipse(QRectF(22 if on else 6, 4, 16, 16))
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QColor(theme.ACCENT))
            p.drawRoundedRect(QRectF(1, 1, 38, 22), 11, 11)


class OptionRow(QWidget):
    """Title + description on the left, switch on the right."""

    toggled = Signal(bool)

    def __init__(self, title, description="", checked=False, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        col = QVBoxLayout()
        col.setSpacing(1)
        t = QLabel(title)
        t.setObjectName("OptTitle")
        col.addWidget(t)
        if description:
            d = QLabel(description)
            d.setObjectName("OptDesc")
            d.setWordWrap(True)
            col.addWidget(d)
        lay.addLayout(col, 1)
        self.switch = Switch(checked)
        self.switch.toggled.connect(self.toggled)
        lay.addWidget(self.switch, 0, Qt.AlignmentFlag.AlignVCenter)

    def isChecked(self):
        return self.switch.isChecked()

    def setChecked(self, v):
        self.switch.setChecked(v)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.switch.isEnabled():
            self.switch.toggle()
        super().mouseReleaseEvent(event)


class Segmented(QFrame):
    """Pill-shaped single-choice selector."""

    changed = Signal(str)

    def __init__(self, options, value=None, parent=None):
        super().__init__(parent)
        self.setObjectName("Segmented")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons = {}
        for val, text in options:
            b = QPushButton(text)
            b.setProperty("seg", True)
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(self._clicked)
            self._group.addButton(b)
            lay.addWidget(b, 1)
            self._buttons[val] = b
        self._value = value if value in self._buttons else options[0][0]
        self._buttons[self._value].setChecked(True)

    def _clicked(self):
        for val, b in self._buttons.items():
            if b.isChecked() and val != self._value:
                self._value = val
                self.changed.emit(val)
                return

    def value(self):
        return self._value

    def setValue(self, val):
        if val in self._buttons:
            self._buttons[val].setChecked(True)
            if val != self._value:
                self._value = val
                self.changed.emit(val)


class Banner(QLabel):
    """Inline status message (info / success / warn / error)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Banner")
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setProperty("kind", "info")
        self.hide()

    def show_message(self, kind, text):
        set_prop(self, "kind", kind)
        self.setText(text)
        self.show()

    def clear_message(self):
        self.setText("")
        self.hide()


class ProgressRow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.label = QLabel("")
        self.label.setObjectName("ProgressText")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        lay.addWidget(self.label)
        lay.addWidget(self.bar)
        self.hide()

    def start(self, text="Working…"):
        self.label.setText(text)
        self.bar.setRange(0, 0)
        self.show()

    def update_progress(self, done, total, text=""):
        if total > 0:
            self.bar.setRange(0, total)
            self.bar.setValue(max(0, min(done, total)))
        if text:
            self.label.setText(text)

    def set_text(self, text):
        self.label.setText(text)

    def finish(self):
        self.hide()


# --------------------------------------------------------------------------------------
# file list with drag & drop
# --------------------------------------------------------------------------------------
class PathDelegate(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(0, 56)

    def paint(self, painter, option, index):
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(option.rect.adjusted(2, 2, -2, -2))
        if option.state & QStyle.StateFlag.State_Selected:
            bg = QColor(theme.ACCENT_SOFT)
        elif option.state & QStyle.StateFlag.State_MouseOver:
            bg = QColor(theme.HOVER)
        else:
            bg = QColor(theme.SURFACE)
        path = QPainterPath()
        path.addRoundedRect(r, 10, 10)
        painter.fillPath(path, bg)

        is_dir = bool(index.data(ROLE_ISDIR))
        name = index.data(Qt.ItemDataRole.DisplayRole) or ""
        full = index.data(ROLE_PATH) or ""
        detail = index.data(ROLE_DETAIL) or ""
        ext = os.path.splitext(name)[1].lower()
        ico = "folder" if is_dir else ("image" if ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp",
                                                           ".gif", ".webp", ".heic", ".heif") else "file")
        painter.drawPixmap(int(r.left()) + 14, int(r.center().y()) - 11,
                           svg_pixmap(ico, theme.ACCENT if is_dir else theme.MUTED, 22))

        f_name = QFont(option.font)
        f_name.setBold(True)
        f_sub = QFont(option.font)
        f_sub.setPointSizeF(max(7.5, option.font.pointSizeF() - 1.5))
        fm_n, fm_s = QFontMetrics(f_name), QFontMetrics(f_sub)
        painter.setFont(f_sub)
        det_w = fm_s.horizontalAdvance(detail) + 8 if detail else 0
        painter.setPen(QColor(theme.MUTED))
        painter.drawText(QRectF(r.right() - det_w - 12, r.top(), det_w, r.height()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, detail)
        tx = int(r.left()) + 50
        avail = int(r.right()) - det_w - 24 - tx
        painter.setFont(f_name)
        painter.setPen(QColor(theme.TEXT))
        painter.drawText(QRect(tx, int(r.top()) + 8, avail, fm_n.height()), Qt.AlignmentFlag.AlignLeft,
                         fm_n.elidedText(name, Qt.TextElideMode.ElideMiddle, avail))
        painter.setFont(f_sub)
        painter.setPen(QColor(theme.MUTED))
        painter.drawText(QRect(tx, int(r.top()) + 8 + fm_n.height() + 1, avail, fm_s.height()),
                         Qt.AlignmentFlag.AlignLeft,
                         fm_s.elidedText(os.path.dirname(full) or full, Qt.TextElideMode.ElideMiddle, avail))
        painter.restore()


def _describe_dir(path, limit=50000):
    files = size = 0
    for cur, _dirs, names in os.walk(path):
        for n in names:
            fp = os.path.join(cur, n)
            if os.path.isfile(fp):
                files += 1
                try:
                    size += os.path.getsize(fp)
                except OSError:
                    pass
        if files >= limit:
            return files, size, True
    return files, size, False


class DropList(QListWidget):
    """List of paths that accepts drag & drop of files and folders.

    exts=None  -> any file or folder is accepted; a folder is ONE entry (used for encoding)
    exts=set   -> only files with these extensions; folders are expanded into their files"""

    changed = Signal()
    rejected = Signal(int)

    def __init__(self, title, hint, exts=None, parent=None):
        super().__init__(parent)
        self._title, self._hint, self._exts = title, hint, exts
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setItemDelegate(PathDelegate(self))
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setSpacing(2)
        self._seen = set()
        self.setProperty("dragOver", False)
        self.setProperty("filled", False)

    # ---- content ------------------------------------------------------------------
    def paths(self):
        return [self.item(i).data(ROLE_PATH) for i in range(self.count())]

    def totals(self):
        """(entries, files, bytes, truncated)"""
        files = size = 0
        trunc = False
        for i in range(self.count()):
            f, b, t = self.item(i).data(ROLE_COUNT)
            files += f
            size += b
            trunc = trunc or t
        return self.count(), files, size, trunc

    def add_paths(self, paths):
        added = skipped = 0
        for p in paths:
            p = os.path.abspath(p)
            if os.path.isdir(p):
                if self._exts is None:
                    added += self._add_one(p, True)
                else:
                    for cur, dirs, names in os.walk(p):
                        dirs.sort()
                        for n in sorted(names):
                            fp = os.path.join(cur, n)
                            if os.path.splitext(n)[1].lower() in self._exts:
                                added += self._add_one(fp, False)
                            else:
                                skipped += 1
            elif os.path.isfile(p):
                if self._exts is not None and os.path.splitext(p)[1].lower() not in self._exts:
                    skipped += 1
                else:
                    added += self._add_one(p, False)
        self._refresh_state()
        if skipped:
            self.rejected.emit(skipped)
        if added:
            self.changed.emit()
        return added

    def _add_one(self, p, is_dir):
        key = os.path.normcase(p)
        if key in self._seen:
            return 0
        self._seen.add(key)
        it = QListWidgetItem(os.path.basename(p.rstrip("/\\")) or p)
        it.setToolTip(p)
        it.setData(ROLE_PATH, p)
        it.setData(ROLE_ISDIR, is_dir)
        if is_dir:
            f, b, t = _describe_dir(p)
            it.setData(ROLE_DETAIL, f"{f}{'+' if t else ''} file{'s' if f != 1 else ''} · {fmt_bytes(b)}")
        else:
            try:
                b = os.path.getsize(p)
            except OSError:
                b = 0
            f, t = 1, False
            it.setData(ROLE_DETAIL, fmt_bytes(b))
        it.setData(ROLE_COUNT, (f, b, t))
        self.addItem(it)
        return 1

    def remove_selected(self):
        for it in self.selectedItems():
            self._seen.discard(os.path.normcase(it.data(ROLE_PATH)))
            self.takeItem(self.row(it))
        self._refresh_state()
        self.changed.emit()

    def clear_all(self):
        self.clear()
        self._seen.clear()
        self._refresh_state()
        self.changed.emit()

    def _refresh_state(self):
        set_prop(self, "filled", self.count() > 0)

    # ---- drag & drop --------------------------------------------------------------
    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            set_prop(self, "dragOver", True)
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        set_prop(self, "dragOver", False)
        event.accept()

    def dropEvent(self, event):
        set_prop(self, "dragOver", False)
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            event.acceptProposedAction()
            self.add_paths(paths)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.remove_selected()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.count():
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.viewport().rect()
        pm = svg_pixmap("drop", theme.ACCENT if self.property("dragOver") else theme.FAINT, 34)
        cy = r.center().y()
        p.drawPixmap(r.center().x() - 17, cy - 48, pm)
        f = QFont(self.font())
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() + 1)
        p.setFont(f)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRect(r.left(), cy - 6, r.width(), 24), Qt.AlignmentFlag.AlignCenter, self._title)
        f2 = QFont(self.font())
        f2.setPointSizeF(max(7.5, f2.pointSizeF() - 1))
        p.setFont(f2)
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRect(r.left(), cy + 18, r.width(), 20), Qt.AlignmentFlag.AlignCenter, self._hint)
        p.end()


# --------------------------------------------------------------------------------------
# preview of generated pages / strips
# --------------------------------------------------------------------------------------
def pil_to_pixmap(im):
    g = im.convert("L")
    w, h = g.size
    qi = QImage(g.tobytes(), w, h, w, QImage.Format.Format_Grayscale8).copy()
    return QPixmap.fromImage(qi)


class PreviewPane(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pix = []
        self._i = 0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(10)
        self.area = QScrollArea()
        self.area.setWidgetResizable(True)
        self.area.setFrameShape(QFrame.Shape.NoFrame)
        self.label = QLabel("Encoded pages will appear here.")
        self.label.setObjectName("Empty")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setMinimumHeight(120)
        self.label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.area.setWidget(self.label)
        lay.addWidget(self.area, 1)
        nav = QHBoxLayout()
        nav.setSpacing(8)
        self.prev = QPushButton()
        self.prev.setIcon(icon("chev-left", theme.MUTED, 18))
        self.next = QPushButton()
        self.next.setIcon(icon("chev-right", theme.MUTED, 18))
        self.prev.clicked.connect(self._go_prev)
        self.next.clicked.connect(self._go_next)
        self.counter = QLabel("")
        self.counter.setObjectName("Summary")
        self.note = QLabel("")
        self.note.setObjectName("Hint")
        nav.addWidget(self.prev)
        nav.addWidget(self.counter)
        nav.addWidget(self.next)
        nav.addStretch(1)
        nav.addWidget(self.note)
        self._nav = QWidget()
        self._nav.setLayout(nav)
        lay.addWidget(self._nav)
        self.clear()

    def clear(self):
        self._pix, self._i = [], 0
        self.label.setPixmap(QPixmap())
        self.label.setText("Encoded pages will appear here.")
        self._nav.hide()

    def set_images(self, pil_images, note=""):
        self._pix = [pil_to_pixmap(im) for im in pil_images]
        self._i = 0
        self.note.setText(note)
        self._show()

    def _go_prev(self):
        if self._i > 0:
            self._i -= 1
            self._show()

    def _go_next(self):
        if self._i < len(self._pix) - 1:
            self._i += 1
            self._show()

    def _show(self):
        if not self._pix:
            self.clear()
            return
        box = self.area.viewport().size() - QSize(4, 4)
        pm = self._pix[self._i]
        if box.width() > 20 and box.height() > 20:
            pm = pm.scaled(box, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.label.setText("")
        self.label.setPixmap(pm)
        self.counter.setText(f"{self._i + 1} / {len(self._pix)}")
        self.prev.setEnabled(self._i > 0)
        self.next.setEnabled(self._i < len(self._pix) - 1)
        self._nav.setVisible(True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._pix:
            self._show()
