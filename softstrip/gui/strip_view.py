"""Live strip view for the Decode page.

The decoder measures a whole strip at once (vectorised); this view replays that measurement so you can
follow it: a black box walks over the strip bit by bit, every bit that was read correctly turns green
(amber = needed a parity / checksum repair, red = still failing), and as soon as a section is complete
(header, title, directory, folder / file names, a whole file, padding ...) it is outlined and named.

`Playback` is the Qt-free model (cursor, queue, which sections are revealed); `StripViewer` draws it.
"""

import bisect
from collections import deque

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from . import theme
from .widgets import button

# colour of every section kind (outline, label, mini map)
KIND_COLOR = {
    "hsync": "#667085", "vsync": "#667085",
    "header": "#7C3AED", "title": "#2563EB",
    "dir": "#D97706", "dirname": "#92400E", "name": "#0E7490",
    "file": "#DB2777", "data": "#4F46E5", "crc": "#475569", "pad": "#94A3B8",
}
READ_COLORS = {0: QColor(34, 197, 94, 125), 1: QColor(245, 158, 11, 150), 2: QColor(239, 68, 68, 150)}
SPEEDS = [("Slow", 900.0), ("Normal", 4200.0), ("Fast", 22000.0), ("Instant", float("inf"))]
OVS = 2                      # the read-marks layer is kept at 2x so single bits stay crisp
MAP_W, MAP_PAD = 12, 6


class Playback:
    """Cursor over one strip. t < 0: the horizontal sync is being read; t = r * J + j: dibit j of row r."""

    def __init__(self):
        self.queue = deque()
        self.trace = None
        self.t = 0.0
        self.hold = 0.0

    @property
    def total(self):
        return 0 if self.trace is None else self.trace.nrows * self.trace.J

    def start(self, trace):
        self.trace, self.t, self.hold = trace, float(-trace.J), 0.0

    @property
    def done(self):
        return self.trace is not None and self.t >= self.total

    def finish_now(self):
        if self.trace is not None:
            self.t = float(self.total)

    def advance(self, dt, rate):
        """Move the cursor; True while the current strip still has cells left."""
        if self.trace is None or self.done:
            return False
        self.t = float(self.total) if rate == float("inf") else min(float(self.total), self.t + dt * rate)
        return not self.done

    def cell(self):
        """(row, dibit) under the cursor, or None while reading the horizontal sync / when finished."""
        if self.trace is None or self.t < 0 or self.t >= self.total:
            return None
        return divmod(int(self.t), self.trace.J)


def section_order(trace):
    """Sections sorted by the cell at which they end: [(end_index, Section)]; hsync is index -1."""
    items = []
    for s in trace.sections:
        sp = trace.section_span(s)
        if sp is not None:
            items.append((sp[1], sp[0], s))
    items.sort(key=lambda x: (x[0], x[1]))
    return items


class _Canvas(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setMinimumSize(360, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(False)

    def paintEvent(self, _e):
        p = QPainter(self)
        self.owner.paint(p, self.width(), self.height())
        p.end()

    def wheelEvent(self, e):
        self.owner.scroll_by(-e.angleDelta().y() / 120.0 * 60.0)
        e.accept()

    def mousePressEvent(self, e):
        if e.position().x() < MAP_PAD + MAP_W + 8:
            self.owner.jump_to_map(e.position().y(), self.height())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton and e.position().x() < MAP_PAD + MAP_W + 30:
            self.owner.jump_to_map(e.position().y(), self.height())


class StripViewer(QWidget):
    drained = Signal()          # everything received has been shown (after finish())

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pb = Playback()
        self._strips = []           # every strip received, in order
        self._shown = -1            # index of the strip on screen
        self._job_done = False
        self._items = []            # revealed-in-order section records of the shown strip
        self._items_rev = -1
        self._nrev = 0              # how many items are revealed
        self._ends = []
        self._gimg = self._ov = None
        self._painted = 0
        self._oy = 0.0
        self._manual = False
        self._speed = SPEEDS[1][1]
        self._clock = QElapsedTimer()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.b_prev = button("", "ghost", "chev-left")
        self.b_next = button("", "ghost", "chev-right")
        self.b_prev.setToolTip("Previous strip")
        self.b_next.setToolTip("Next strip")
        self.b_prev.clicked.connect(lambda: self._browse(-1))
        self.b_next.clicked.connect(lambda: self._browse(+1))
        self.counter = QLabel("")
        self.counter.setObjectName("Summary")
        self.status = QLabel("Strips appear here while they are decoded.")
        self.status.setObjectName("Summary")
        self.status.setMinimumWidth(80)
        self.speed = QComboBox()
        for name, _r in SPEEDS:
            self.speed.addItem(name)
        self.speed.setCurrentIndex(1)
        self.speed.setToolTip("How fast the reading is replayed")
        self.speed.currentIndexChanged.connect(self._speed_changed)
        bar.addWidget(self.b_prev)
        bar.addWidget(self.counter)
        bar.addWidget(self.b_next)
        bar.addWidget(self.status, 1)
        bar.addWidget(QLabel("Speed"))
        bar.addWidget(self.speed)
        root.addLayout(bar)
        self.canvas = _Canvas(self)
        root.addWidget(self.canvas, 1)
        legend = QLabel(
            "<span style='color:#22C55E'>■</span> read OK &nbsp; <span style='color:#F59E0B'>■</span> repaired "
            "&nbsp; <span style='color:#EF4444'>■</span> failed &nbsp; <b>▢</b> being read now &nbsp; "
            "outlines = sections (header, title, dir, folder, name, file, padding)")
        legend.setObjectName("Hint")
        legend.setWordWrap(True)
        root.addWidget(legend)

        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self._update_nav()

    # ------------------------------------------------------------------ feeding
    def reset(self):
        self.timer.stop()
        self.pb = Playback()
        self._strips.clear()
        self._shown, self._job_done = -1, False
        self._items, self._items_rev, self._nrev, self._ends = [], -1, 0, []
        self._gimg = self._ov = None
        self._painted = 0
        self.counter.setText("")
        self.status.setText("Strips appear here while they are decoded.")
        self._update_nav()
        self.canvas.update()

    @Slot(str, object)
    def on_strip(self, event, trace):
        if event == "strip":
            self._strips.append(trace)
            self.pb.queue.append(trace)
            if not self.timer.isActive():
                self._next_strip()
                self._clock.start()
                self.timer.start()
        elif event == "update" and trace is self.pb.trace:
            self._items_rev = -1          # sections got more precise: rebuild lazily
        self._update_nav()
        self.canvas.update()

    def finish(self):
        """The job is complete: replay what is still queued quickly, then emit `drained`."""
        self._job_done = True
        if not self.timer.isActive():
            self.drained.emit()

    def has_strips(self):
        return bool(self._strips)

    # ------------------------------------------------------------------ playback
    def _speed_changed(self, i):
        self._speed = SPEEDS[i][1]

    def _rate(self):
        r = self._speed
        if r == float("inf"):
            return r
        r *= 1 + 2 * len(self.pb.queue)             # fall behind the decoder -> speed up
        return r * (8 if self._job_done else 1)

    def _next_strip(self):
        if not self.pb.queue:
            return False
        tr = self.pb.queue.popleft()
        self.pb.start(tr)
        self._shown = self._strips.index(tr)
        self._prepare(tr)
        self._oy, self._manual = 0.0, False
        if self._speed == float("inf"):
            self.pb.finish_now()
            self._paint_marks(self.pb.total)
            self._recount()
        return True

    def _prepare(self, tr):
        g = tr.gray
        self._gbuf = g if g.flags["C_CONTIGUOUS"] else g.copy()
        self._gimg = QImage(self._gbuf.data, g.shape[1], g.shape[0], g.shape[1], QImage.Format.Format_Grayscale8)
        self._ov = QImage(g.shape[1] * OVS, g.shape[0] * OVS, QImage.Format.Format_ARGB32_Premultiplied)
        self._ov.fill(Qt.GlobalColor.transparent)
        self._painted = 0
        self._corners = tuple(a.tolist() for a in tr.corners())
        self._items_rev = -1
        self._ensure_items()

    def _ensure_items(self):
        tr = self.pb.trace
        if tr is None or self._items_rev == tr.rev:
            return
        rev, items = tr.rev, []
        hs = QPolygonF([QPointF(x, y) for x, y in tr.hsync])
        items.append(dict(end=-1, kind="hsync", label="h-sync", poly=hs,
                          y0=min(y for _x, y in tr.hsync), y1=max(y for _x, y in tr.hsync)))
        for end, _start, s in section_order(tr):
            pts = tr.section_polygon(s)
            if not pts:
                continue
            ys = [y for _x, y in pts]
            items.append(dict(end=end, kind=s.kind, label=s.label, poly=QPolygonF([QPointF(x, y) for x, y in pts]),
                              y0=min(ys), y1=max(ys)))
        self._items, self._items_rev = items, rev
        self._ends = [it["end"] for it in items]
        self._recount()

    def _recount(self):
        # a section is complete once the cursor has moved beyond its last bit
        self._nrev = bisect.bisect_left(self._ends, int(self.pb.t)) if self.pb.t >= 0 else 0
        if self.pb.t >= 0 and self._ends:
            self._nrev = max(self._nrev, 1)               # hsync is read first
        if self.pb.done:
            self._nrev = len(self._items)

    @Slot()
    def _tick(self):
        dt = self._clock.restart() / 1000.0
        pb = self.pb
        if pb.trace is None:
            self.timer.stop()
            return
        self._ensure_items()
        if not pb.done:
            pb.advance(dt, self._rate())
            self._paint_marks(int(max(0, pb.t)))
            self._recount()
            self._follow()
        else:
            pb.hold += dt
            if pb.hold >= (0.05 if self._job_done else 0.25):
                if not self._next_strip():
                    self.timer.stop()
                    self._update_nav()
                    if self._job_done:
                        self.drained.emit()
        self._update_status()
        self.canvas.update()

    def _paint_marks(self, upto):
        """Paint the read marks of cells [painted, upto) into the overlay layer."""
        tr = self.pb.trace
        upto = min(upto, self.pb.total)
        if upto <= self._painted:
            return
        J = tr.J
        x0, x1, t0, t1, b0, b1 = self._corners
        st = tr.state.tolist()
        p = QPainter(self._ov)
        p.scale(OVS, OVS)
        p.setPen(Qt.PenStyle.NoPen)
        brushes = {k: QBrush(c) for k, c in READ_COLORS.items()}
        e = 0.35
        last = None
        for idx in range(self._painted, upto):
            r, j = divmod(idx, J)
            if last != st[r][j]:
                last = st[r][j]
                p.setBrush(brushes[last])
            p.drawPolygon(QPolygonF([QPointF(x0[r][j] + e, t0[r][j] + e), QPointF(x1[r][j] - e, t1[r][j] + e),
                                     QPointF(x1[r][j] - e, b1[r][j] - e), QPointF(x0[r][j] + e, b0[r][j] - e)]))
        p.end()
        self._painted = upto

    # ------------------------------------------------------------------ view helpers
    def _zoom(self, W):
        if self.pb.trace is None:
            return 1.0
        return max(0.25, min(2.5, (W - 2 * MAP_PAD - MAP_W - 24 - self._gutter(W)) / self.pb.trace.gray.shape[1]))

    @staticmethod
    def _gutter(W):
        return 170 if W >= 560 else 120

    def _view_h(self):
        return self.canvas.height() / self._zoom(self.canvas.width())

    def _max_oy(self):
        return max(0.0, self.pb.trace.gray.shape[0] - self._view_h())

    def _cursor_y(self):
        tr, t = self.pb.trace, self.pb.t
        if t < 0:
            return sum(y for _x, y in tr.hsync) / 4.0
        r = min(tr.nrows - 1, int(t // tr.J))
        return float(tr.topL[r] + tr.botL[r]) / 2.0

    def _follow(self):
        if self._manual or self.pb.trace is None:
            return
        target = max(0.0, min(self._max_oy(), self._cursor_y() - 0.4 * self._view_h()))
        self._oy += (target - self._oy) * 0.35

    def scroll_by(self, dy):
        if self.pb.trace is None:
            return
        self._manual = True
        self._oy = max(0.0, min(self._max_oy(), self._oy + dy / self._zoom(self.canvas.width())))
        self.canvas.update()

    def jump_to_map(self, y, H):
        if self.pb.trace is None:
            return
        self._manual = True
        frac = (y - MAP_PAD) / max(1.0, H - 2 * MAP_PAD)
        self._oy = max(0.0, min(self._max_oy(), frac * self.pb.trace.gray.shape[0] - self._view_h() / 2))
        self.canvas.update()

    # ------------------------------------------------------------------ strip browsing / status
    def _browse(self, d):
        i = self._shown + d
        if self.timer.isActive() or not 0 <= i < len(self._strips):
            return
        tr = self._strips[i]
        self.pb.start(tr)
        self.pb.finish_now()
        self._shown = i
        self._prepare(tr)
        self._paint_marks(self.pb.total)
        self._recount()
        self._oy, self._manual = 0.0, True
        self._update_status()
        self._update_nav()
        self.canvas.update()

    def _update_nav(self):
        idle = not self.timer.isActive()
        self.b_prev.setEnabled(idle and self._shown > 0)
        self.b_next.setEnabled(idle and 0 <= self._shown < len(self._strips) - 1)
        self.counter.setText(f"{self._shown + 1} / {len(self._strips)}" if self._strips else "")

    def _current_section(self):
        tr, t = self.pb.trace, self.pb.t
        if t < 0:
            return "h-sync"
        for it in self._items:
            if it["kind"] != "hsync" and t <= it["end"]:
                return it["label"]
        return ""

    def _update_status(self):
        tr, pb = self.pb.trace, self.pb
        if tr is None:
            return
        self._update_nav()
        ident = f"id {tr.strip_id!r} · strip {tr.seq}" if tr.seq else ""
        src = tr.label.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        if pb.done:
            bad = int((tr.state[:, 0] == 2).sum())
            rep = int((tr.state[:, 0] == 1).sum())
            self.status.setText(f"{src} · {ident} · {tr.nrows} rows read" +
                                (f", {rep} repaired" if rep else "") + (f", {bad} failed" if bad else ""))
        else:
            row = max(0, int(pb.t // tr.J))
            self.status.setText(f"{src} · {ident} · row {row + 1}/{tr.nrows} · reading {self._current_section()}")

    # ------------------------------------------------------------------ painting
    def paint(self, p, W, H):
        p.fillRect(0, 0, W, H, QColor(theme.SURFACE_ALT))
        tr = self.pb.trace
        if tr is None or self._gimg is None:
            p.setPen(QColor(theme.FAINT))
            p.drawText(QRectF(0, 0, W, H), Qt.AlignmentFlag.AlignCenter, "Decoded strips are shown here")
            return
        z = self._zoom(W)
        imgW, imgH = tr.gray.shape[1], tr.gray.shape[0]
        self._oy = max(0.0, min(self._max_oy(), self._oy))
        ox = 2 * MAP_PAD + MAP_W + 8

        p.save()
        p.setClipRect(QRectF(ox, 0, imgW * z, H))
        p.translate(ox, -self._oy * z)
        p.scale(z, z)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, z < 1.5)
        p.drawImage(QPointF(0, 0), self._gimg)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(QRectF(0, 0, imgW, imgH), self._ov)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for it in self._items[:self._nrev]:                     # finished sections
            c = QColor(KIND_COLOR.get(it["kind"], "#667085"))
            fill = QColor(c)
            fill.setAlpha(34)
            pen = QPen(c, 1.8)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.setBrush(fill)
            p.drawPolygon(it["poly"])
        # the bit being read: black bounding box with a white halo so it shows on ink as well
        cur = self.pb.cell()
        poly = None
        if cur is not None:
            r, j = cur
            poly = QPolygonF([QPointF(x, y) for x, y in tr.cell_poly(r, j)])
        elif self.pb.t < 0:
            poly = QPolygonF([QPointF(x, y) for x, y in tr.hsync])
        if poly is not None:
            p.setBrush(Qt.BrushStyle.NoBrush)
            halo = QPen(QColor(255, 255, 255, 230), 4.0)
            halo.setCosmetic(True)
            p.setPen(halo)
            p.drawPolygon(poly)
            ink = QPen(QColor(0, 0, 0), 2.0)
            ink.setCosmetic(True)
            p.setPen(ink)
            p.drawPolygon(poly)
        p.restore()
        self._paint_gutter(p, W, H, z, ox + imgW * z + 8, imgH)
        self._paint_map(p, H, imgH, z)

    def _paint_gutter(self, p, W, H, z, gx, imgH):
        font = QFont(p.font())
        font.setPointSizeF(8.5)
        font.setBold(True)
        p.setFont(font)
        fm = QFontMetrics(font)
        width = W - gx - 6
        if width < 40:
            return
        lab = []
        for it in self._items[:self._nrev]:
            a, b = (it["y0"] - self._oy) * z, (it["y1"] - self._oy) * z
            if b < 0 or a > H:
                continue
            a, b = max(a, 0.0), min(b, float(H))
            lab.append([(a + b) / 2, a, b, it])
        lab.sort(key=lambda x: x[0])
        lh, prev = fm.height() + 1, -1e9
        for L in lab:
            L[0] = max(L[0], prev + lh)
            prev = L[0]
        for ymid, a, b, it in lab:
            c = QColor(KIND_COLOR.get(it["kind"], "#667085"))
            pen = QPen(c, 4)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            p.setPen(pen)
            p.drawLine(QPointF(gx, a + 1), QPointF(gx, max(a + 1.5, b - 1)))
            p.setPen(c.darker(115))
            p.drawText(QPointF(gx + 9, ymid + fm.ascent() / 2 - 1),
                       fm.elidedText(it["label"], Qt.TextElideMode.ElideRight, int(width - 9)))

    def _paint_map(self, p, H, imgH, z):
        x, top, h = MAP_PAD, MAP_PAD, H - 2 * MAP_PAD
        if h < 20:
            return

        def my(y):
            return top + y / imgH * h

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.BORDER))
        p.drawRoundedRect(QRectF(x, top, MAP_W, h), 3, 3)
        tr = self.pb.trace
        if self.pb.t > 0:
            r = min(tr.nrows - 1, int(self.pb.t // tr.J))
            p.setBrush(READ_COLORS[0].lighter(140))
            p.drawRoundedRect(QRectF(x, top, MAP_W, max(2.0, my(float(tr.botL[r])) - top)), 3, 3)
        for it in self._items[:self._nrev]:
            c = QColor(KIND_COLOR.get(it["kind"], "#667085"))
            p.setBrush(c)
            p.drawRect(QRectF(x + 2, my(it["y0"]), MAP_W - 4, max(1.5, my(it["y1"]) - my(it["y0"]))))
        pen = QPen(QColor(theme.ACCENT), 1.5)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(x - 1, my(self._oy), MAP_W + 2, max(4.0, self._view_h() / imgH * h)))
