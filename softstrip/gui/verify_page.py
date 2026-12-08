"""Verify page: does a scan / generated image decode (checksum + parity)?"""

from PySide6.QtCore import QSettings, Slot
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)
import os

from ..core import verify_paths
from . import theme
from .decode_page import SCAN_EXTS, SCAN_FILTER
from .theme import set_prop
from .widgets import Banner, Card, DropList, PageHeader, ProgressRow, button
from .worker import TaskPage


class VerifyPage(TaskPage):
    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(18)
        root.addWidget(PageHeader("Verify", "Check whether scans or generated images decode cleanly."))
        cols = QHBoxLayout()
        cols.setSpacing(18)
        root.addLayout(cols, 1)

        left = QVBoxLayout()
        left.setSpacing(18)
        cols.addLayout(left, 1)
        src = Card("Images to check")
        self.src_list = DropList("Drop images or PDFs here", "every page is checked", exts=SCAN_EXTS)
        self.src_list.setMinimumHeight(130)
        self.src_list.changed.connect(self._source_changed)
        src.add(self.src_list, 1)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        b_files = button("Add files", icon_name="plus")
        self.b_remove = button("Remove", "ghost", "trash")
        self.b_clear = button("Clear", "ghost")
        b_files.clicked.connect(self._add_files)
        self.b_remove.clicked.connect(self.src_list.remove_selected)
        self.b_clear.clicked.connect(self.src_list.clear_all)
        btns.addWidget(b_files)
        btns.addStretch(1)
        btns.addWidget(self.b_remove)
        btns.addWidget(self.b_clear)
        src.add(btns)
        left.addWidget(src, 1)

        res = Card("Results")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Source", "Status", "Strips", "Parity-failed rows / details"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setShowGrid(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        res.add(self.table, 1)
        left.addWidget(res, 2)

        right = QVBoxLayout()
        right.setSpacing(14)
        wrap = QWidget()
        wrap.setFixedWidth(420)
        wrap.setLayout(right)
        right.setContentsMargins(0, 0, 0, 0)
        cols.addWidget(wrap)
        info = Card("What this checks")
        t = QLabel("Each strip is located, straightened and read. A strip passes when its per-row parity and "
                   "its checksum are consistent.\n\n“Parity-failed rows” counts rows the decoder had to repair; "
                   "a few are normal on real scans, many mean the scan is marginal.")
        t.setObjectName("OptDesc")
        t.setWordWrap(True)
        info.add(t)
        right.addWidget(info)
        right.addStretch(1)
        self.banner = Banner()
        right.addWidget(self.banner)
        self.progress_row = ProgressRow()
        right.addWidget(self.progress_row)
        self.b_run = button("Verify", "primary", "play")
        self.b_run.clicked.connect(self._run_clicked)
        right.addWidget(self.b_run)
        self._locked = [src]
        self._source_changed()

    @Slot()
    def _add_files(self):
        last = self.settings.value("verify/last_dir", os.path.expanduser("~"), type=str)
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose images", last, SCAN_FILTER)
        if paths:
            self.settings.setValue("verify/last_dir", os.path.dirname(paths[0]))
            self.src_list.add_paths(paths)

    @Slot()
    def _source_changed(self):
        n = self.src_list.count()
        self.b_remove.setEnabled(n > 0)
        self.b_clear.setEnabled(n > 0)
        self.b_run.setEnabled(n > 0 and not self.is_busy())

    @Slot()
    def _run_clicked(self):
        if self.is_busy():
            self.cancel_job()
            self.progress_row.set_text("Cancelling…")
            return
        paths = self.src_list.paths()
        self.table.setRowCount(0)
        self.banner.clear_message()
        self.progress_row.start("Checking…")
        self.run_job(lambda w: verify_paths(paths, progress=w.progress.emit, cancelled=w.is_stopped))

    def set_running(self, running):
        for c in self._locked:
            c.setEnabled(not running)
        if running:
            self.b_run.setText("Cancel")
            set_prop(self.b_run, "kind", "danger")
            self.b_run.setIcon(theme.icon("stop", theme.DANGER, 18))
            self.b_run.setEnabled(True)
        else:
            self.b_run.setText("Verify")
            set_prop(self.b_run, "kind", "primary")
            self.b_run.setIcon(theme.icon("play", "#FFFFFF", 18))
            self.progress_row.finish()
            self._source_changed()

    @Slot(int, int, str)
    def on_progress(self, done, total, text):
        self.progress_row.update_progress(done, total, f"Checking {text}…" if text else "Finishing…")

    @Slot(object)
    def on_success(self, rows):
        self.table.setRowCount(len(rows))
        bad = 0
        for i, r in enumerate(rows):
            status = QTableWidgetItem(" OK" if r.ok else " Failed")
            status.setIcon(theme.icon("ok" if r.ok else "fail", theme.SUCCESS if r.ok else theme.DANGER, 18))
            status.setForeground(QBrush(QColor(theme.SUCCESS if r.ok else theme.DANGER)))
            detail = (f"{r.bad_rows}" + (f"  ·  {r.message}" if r.message else "")) if r.ok else r.message
            self.table.setItem(i, 0, QTableWidgetItem(r.label))
            self.table.setItem(i, 1, status)
            self.table.setItem(i, 2, QTableWidgetItem(str(r.strips)))
            self.table.setItem(i, 3, QTableWidgetItem(detail))
            bad += not r.ok
        if not rows:
            self.banner.show_message("warn", "Nothing was checked.")
        elif bad:
            self.banner.show_message("error", f"{bad} of {len(rows)} page(s) did not decode.")
        else:
            self.banner.show_message("success", f"All {len(rows)} page(s) decode cleanly.")

    @Slot(str)
    def on_failure(self, message):
        self.banner.show_message("error", message)

    @Slot()
    def on_aborted(self):
        self.banner.show_message("info", "Verification cancelled.")
