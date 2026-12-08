"""Modern light theme: colour tokens, vector icons, palette and the application style sheet."""

import atexit
import os
import shutil
import tempfile
from string import Template

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtSvg import QSvgRenderer

# --------------------------------------------------------------------------------------
# design tokens
# --------------------------------------------------------------------------------------
BG = "#F4F6FA"
SURFACE = "#FFFFFF"
SURFACE_ALT = "#FAFBFD"
BORDER = "#E3E7EF"
BORDER_STRONG = "#D3D9E6"
TEXT = "#1B2233"
MUTED = "#667085"
FAINT = "#A3ABBD"
ACCENT = "#3461F0"
ACCENT_HOVER = "#2A50D4"
ACCENT_PRESS = "#2342B8"
ACCENT_SOFT = "#EAF0FF"
ACCENT_TEXT = "#2447B8"
HOVER = "#F1F3F9"
PRESSED = "#E6EAF3"
SUCCESS = "#15803D"
SUCCESS_SOFT = "#E8F7EE"
WARN = "#B45309"
WARN_SOFT = "#FFF4E0"
DANGER = "#B42318"
DANGER_SOFT = "#FDECEC"

# --------------------------------------------------------------------------------------
# vector icons (24x24 viewBox, stroke only) - drawn with QtSvg so they stay crisp on any DPI
# --------------------------------------------------------------------------------------
_ICONS = {
    "encode": '<rect x="3" y="3" width="18" height="18" rx="3.5"/><path d="M8 7.5v9M12 7.5v9M16 7.5v9"/>',
    "decode": '<path d="M4 8V6a2 2 0 0 1 2-2h2M16 4h2a2 2 0 0 1 2 2v2M20 16v2a2 2 0 0 1-2 2h-2M8 20H6a2 2 0 0 1-2-2v-2"/>'
              '<path d="M4 12h16"/>',
    "verify": '<path d="M12 3l7 3v5c0 5-3 8-7 10-4-2-7-5-7-10V6z"/><path d="M9 12l2 2 4-4"/>',
    "selftest": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="1.6"/>'
             '<path d="M21 16l-5-5-8 8"/>',
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "trash": '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/>',
    "play": '<path d="M7 4.5l12 7.5-12 7.5z"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2.5"/>',
    "external": '<path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "chev-left": '<path d="M15 5l-7 7 7 7"/>',
    "chev-right": '<path d="M9 5l7 7-7 7"/>',
    "chev-down": '<path d="M5 9l7 7 7-7"/>',
    "chev-up": '<path d="M5 15l7-7 7 7"/>',
    "ok": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/>',
    "fail": '<circle cx="12" cy="12" r="9"/><path d="M9 9l6 6M15 9l-6 6"/>',
    "drop": '<path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
    "print": '<path d="M7 9V4h10v5M7 17H5a1 1 0 0 1-1-1v-5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v5a1 1 0 0 1-1 1h-2"/>'
             '<rect x="7" y="14" width="10" height="6" rx="1"/>',
    "reset": '<path d="M4 12a8 8 0 1 0 2.4-5.7M4 4v4h4"/>',
}

_pixmaps = {}


def svg_pixmap(name, color, size=20, dpr=2.0):
    """Render one of the icons above to a QPixmap (device-pixel-ratio aware, cached)."""
    key = (name, color, size, dpr)
    pm = _pixmaps.get(key)
    if pm is not None:
        return pm
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
           f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>')
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    px = max(1, int(size * dpr))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    renderer.render(painter)
    painter.end()
    pm.setDevicePixelRatio(dpr)
    _pixmaps[key] = pm
    return pm


def icon(name, color=MUTED, size=20, on_color=None):
    """QIcon with a normal, disabled and (optionally) checked rendering."""
    ic = QIcon()
    ic.addPixmap(svg_pixmap(name, color, size), QIcon.Mode.Normal, QIcon.State.Off)
    ic.addPixmap(svg_pixmap(name, on_color or color, size), QIcon.Mode.Normal, QIcon.State.On)
    ic.addPixmap(svg_pixmap(name, FAINT, size), QIcon.Mode.Disabled, QIcon.State.Off)
    ic.addPixmap(svg_pixmap(name, FAINT, size), QIcon.Mode.Disabled, QIcon.State.On)
    return ic


def set_prop(widget, name, value):
    """Set a dynamic property and make the style sheet re-evaluate the widget."""
    widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


# --------------------------------------------------------------------------------------
# style sheet
# --------------------------------------------------------------------------------------
_QSS = Template("""
* { outline: 0; }
QWidget { color: $text; }
QMainWindow, QWidget#Root { background: $bg; }
QLabel { background: transparent; }
QToolTip { background: $text; color: #FFFFFF; border: none; padding: 6px 9px; border-radius: 6px; }

/* ---------- sidebar ---------- */
QFrame#Sidebar { background: $surface; border: none; border-right: 1px solid $border; }
QLabel#AppTitle { font-size: 13pt; font-weight: 700; }
QLabel#AppSub { color: $muted; font-size: 9pt; }
QPushButton[nav="true"] { text-align: left; padding: 11px 14px; border: none; border-radius: 10px;
                          background: transparent; color: $muted; font-weight: 600; }
QPushButton[nav="true"]:hover { background: $hover; color: $text; }
QPushButton[nav="true"]:checked { background: $accent_soft; color: $accent; }
QFrame#TipCard { background: $accent_soft; border: none; border-radius: 12px; }
QLabel#TipTitle { color: $accent_text; font-weight: 700; font-size: 9.5pt; }
QLabel#TipText { color: $muted; font-size: 9pt; }
QLabel#Version { color: $faint; font-size: 8.5pt; }

/* ---------- page chrome ---------- */
QLabel#PageTitle { font-size: 20pt; font-weight: 700; }
QLabel#PageSub { color: $muted; font-size: 10pt; }
QFrame#Card { background: $surface; border: 1px solid $border; border-radius: 14px; }
QLabel#CardTitle { font-size: 11.5pt; font-weight: 700; }
QLabel#CardSub { color: $muted; font-size: 9pt; }
QLabel#FieldLabel { color: $muted; font-size: 9pt; font-weight: 600; }
QLabel#OptTitle { font-weight: 600; }
QLabel#OptDesc { color: $muted; font-size: 9pt; }
QLabel#Summary { color: $muted; font-size: 9pt; }
QLabel#Hint { color: $muted; font-size: 9pt; }
QLabel#ProgressText { color: $muted; font-size: 9pt; }
QLabel#Empty { color: $faint; font-size: 10pt; }
QFrame#Divider { background: $border; border: none; min-height: 1px; max-height: 1px; }
QWidget#ScrollInner { background: transparent; }
QScrollArea { background: transparent; border: none; }

/* ---------- banners ---------- */
QLabel#Banner { border-radius: 10px; padding: 10px 12px; }
QLabel#Banner[kind="info"] { background: $accent_soft; color: $accent_text; }
QLabel#Banner[kind="success"] { background: $success_soft; color: $success; }
QLabel#Banner[kind="warn"] { background: $warn_soft; color: $warn; }
QLabel#Banner[kind="error"] { background: $danger_soft; color: $danger; }

/* ---------- buttons ---------- */
QPushButton { background: $surface; border: 1px solid $border_strong; border-radius: 9px;
              padding: 8px 14px; font-weight: 600; }
QPushButton:hover { background: $hover; }
QPushButton:pressed { background: $pressed; }
QPushButton:disabled { color: $faint; background: $bg; border-color: $border; }
QPushButton[kind="primary"] { background: $accent; border: 1px solid $accent; color: #FFFFFF; padding: 11px 18px; }
QPushButton[kind="primary"]:hover { background: $accent_hover; border-color: $accent_hover; }
QPushButton[kind="primary"]:pressed { background: $accent_press; border-color: $accent_press; }
QPushButton[kind="primary"]:disabled { background: #B9C6F7; border-color: #B9C6F7; color: #FFFFFF; }
QPushButton[kind="danger"] { background: $danger_soft; border: 1px solid #F3C4C0; color: $danger; padding: 11px 18px; }
QPushButton[kind="danger"]:hover { background: #FADBD8; }
QPushButton[kind="ghost"] { background: transparent; border: 1px solid transparent; color: $muted; }
QPushButton[kind="ghost"]:hover { background: $hover; color: $text; }
QPushButton[kind="ghost"]:disabled { background: transparent; border-color: transparent; color: $faint; }
QToolButton { background: transparent; border: none; border-radius: 8px; padding: 6px; }
QToolButton:hover { background: $hover; }

/* ---------- segmented control ---------- */
QFrame#Segmented { background: #EDF0F6; border: none; border-radius: 11px; }
QPushButton[seg="true"] { background: transparent; border: 1px solid transparent; border-radius: 8px;
                          padding: 7px 14px; color: $muted; font-weight: 600; }
QPushButton[seg="true"]:hover { color: $text; background: transparent; }
QPushButton[seg="true"]:checked { background: $surface; color: $accent; border: 1px solid $border; }

/* ---------- inputs ---------- */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: $surface; border: 1px solid $border_strong; border-radius: 9px; padding: 7px 10px;
    min-height: 20px; selection-background-color: #CBD8FF; selection-color: $text; }
QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover { border-color: #B9C2D6; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border: 1px solid $accent; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    background: $bg; color: $faint; border-color: $border; }
QComboBox { combobox-popup: 0; padding-right: 28px; }
QComboBox::drop-down { border: none; width: 28px; subcontrol-origin: padding; subcontrol-position: center right; }
QComboBox::down-arrow { image: url("$chevron"); width: 12px; height: 12px; }
QComboBox QAbstractItemView { background: $surface; border: 1px solid $border; border-radius: 8px; padding: 4px;
    selection-background-color: $accent_soft; selection-color: $accent; outline: 0; }
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin: border; subcontrol-position: top right;
    width: 22px; border: none; background: transparent; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin: border; subcontrol-position: bottom right;
    width: 22px; border: none; background: transparent; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("$chevup"); width: 10px; height: 10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("$chevron"); width: 10px; height: 10px; }

/* ---------- tabs ---------- */
QTabWidget::pane { border: none; top: 0px; background: transparent; }
QTabWidget::tab-bar { left: 0px; }
QTabBar { background: transparent; qproperty-drawBase: 0; }
QTabBar::tab { background: transparent; color: $muted; padding: 8px 14px; margin-right: 6px; border: none;
               border-bottom: 2px solid transparent; font-weight: 600; }
QTabBar::tab:selected { color: $accent; border-bottom: 2px solid $accent; }
QTabBar::tab:hover:!selected { color: $text; }

/* ---------- lists, tables, text ---------- */
QListWidget { background: $surface_alt; border: 2px dashed $border_strong; border-radius: 12px; padding: 6px; }
QListWidget[dragOver="true"] { border-color: $accent; background: $accent_soft; }
QListWidget[filled="true"] { border: 1px solid $border; }
QTableWidget, QTableView { background: $surface; border: 1px solid $border; border-radius: 10px; gridline-color: transparent;
    selection-background-color: $accent_soft; selection-color: $text; alternate-background-color: $surface_alt; }
QTableWidget::item { padding: 6px 10px; border-bottom: 1px solid #EEF0F5; }
QHeaderView { background: transparent; }
QHeaderView::section { background: $surface_alt; color: $muted; border: none; border-bottom: 1px solid $border;
                       padding: 8px 10px; font-weight: 600; font-size: 9pt; }
QTableCornerButton::section { background: $surface_alt; border: none; }
QPlainTextEdit { background: $surface_alt; border: 1px solid $border; border-radius: 10px; padding: 10px;
    font-family: "Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", monospace; font-size: 9pt;
    selection-background-color: #CBD8FF; selection-color: $text; }

/* ---------- progress ---------- */
QProgressBar { background: #E8ECF5; border: none; border-radius: 3px; min-height: 6px; max-height: 6px;
               text-align: center; color: transparent; }
QProgressBar::chunk { background: $accent; border-radius: 3px; }

/* ---------- scrollbars ---------- */
QScrollBar:vertical { background: transparent; width: 12px; margin: 2px; }
QScrollBar::handle:vertical { background: #CDD3E0; border-radius: 4px; min-height: 32px; margin: 0px 2px; }
QScrollBar::handle:vertical:hover { background: #AEB7CA; }
QScrollBar:horizontal { background: transparent; height: 12px; margin: 2px; }
QScrollBar::handle:horizontal { background: #CDD3E0; border-radius: 4px; min-width: 32px; margin: 2px 0px; }
QScrollBar::handle:horizontal:hover { background: #AEB7CA; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0px; height: 0px; background: none; border: none; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
""")


def _make_arrow_assets():
    """Small PNGs referenced from the style sheet (combo / spin-box arrows)."""
    folder = tempfile.mkdtemp(prefix="softstrip-ui-")
    atexit.register(shutil.rmtree, folder, True)
    out = {}
    for key, name in (("chevron", "chev-down"), ("chevup", "chev-up")):
        path = os.path.join(folder, key + ".png")
        svg_pixmap(name, MUTED, 14, dpr=1.0).save(path, "PNG")
        out[key] = path.replace("\\", "/")
    return out


def stylesheet():
    tokens = dict(
        bg=BG, surface=SURFACE, surface_alt=SURFACE_ALT, border=BORDER, border_strong=BORDER_STRONG,
        text=TEXT, muted=MUTED, faint=FAINT, accent=ACCENT, accent_hover=ACCENT_HOVER,
        accent_press=ACCENT_PRESS, accent_soft=ACCENT_SOFT, accent_text=ACCENT_TEXT, hover=HOVER,
        pressed=PRESSED, success=SUCCESS, success_soft=SUCCESS_SOFT, warn=WARN, warn_soft=WARN_SOFT,
        danger=DANGER, danger_soft=DANGER_SOFT)
    tokens.update(_make_arrow_assets())
    return _QSS.substitute(tokens)


def apply_theme(app):
    """Fusion base style + explicit light palette (so OS dark mode never bleeds in) + style sheet."""
    app.setStyle("Fusion")
    pal = QPalette()
    role = QPalette.ColorRole
    for r, c in ((role.Window, BG), (role.WindowText, TEXT), (role.Base, SURFACE), (role.AlternateBase, SURFACE_ALT),
                 (role.Text, TEXT), (role.Button, SURFACE), (role.ButtonText, TEXT), (role.Highlight, ACCENT),
                 (role.HighlightedText, "#FFFFFF"), (role.ToolTipBase, TEXT), (role.ToolTipText, "#FFFFFF"),
                 (role.PlaceholderText, FAINT), (role.Link, ACCENT)):
        pal.setColor(r, QColor(c))
    for r in (role.Text, role.WindowText, role.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, r, QColor(FAINT))
    app.setPalette(pal)
    try:                                   # Qt >= 6.8: ignore the OS dark scheme
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    except Exception:                      # noqa: BLE001 - older Qt
        pass
    app.setStyleSheet(stylesheet())
