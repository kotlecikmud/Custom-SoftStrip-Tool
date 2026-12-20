"""Decode page: scanned images / PDFs -> original files."""

import os
from dataclasses import dataclass
from dataclasses import field as dc_field

from PySide6.QtCore import QSettings, QUrl, Qt, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QPlainTextEdit,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget, QFrame, QScrollArea, QCheckBox)

from ..core import (PasswordRequired, StripError, WrongPassword, decode_paths, unpack_sequences,
                    write_decoded)
from . import theme
from .encode_page import default_folder
from .theme import set_prop
from .strip_view import StripViewer
from .widgets import Banner, Card, DropList, PageHeader, PathField, ProgressRow, button, field, fmt_bytes
from .worker import TaskPage

SCAN_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif", ".webp", ".heic", ".heif", ".pdf"}
SCAN_FILTER = "Scans (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.gif *.webp *.heic *.heif *.pdf);;All files (*)"


@dataclass
class DecodeOutcome:
    written: list = dc_field(default_factory=list)      # [(path, size)]
    messages: list = dc_field(default_factory=list)
    sequences: list = dc_field(default_factory=list)   # decoded jobs, possibly still packaged
    outdir: str = ""
    password: str = ""


class DecodePage(TaskPage):
    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._outcome = None
        self._switch_pending = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(18)
        root.addWidget(PageHeader("Decode", "Recover files from scans or PDFs of printed strips."))
        cols = QHBoxLayout()
        cols.setSpacing(18)
        root.addLayout(cols, 1)

        left = QVBoxLayout()
        left.setSpacing(18)
        cols.addLayout(left, 1)

        src = Card("Scans", "Give all strips of one job together — any order, any number of files or pages.")
        self.src_list = DropList("Drop scans or PDFs here", "PNG · JPG · HEIC · TIFF · BMP · PDF", exts=SCAN_EXTS)
        self.src_list.setMinimumHeight(150)
        self.src_list.changed.connect(self._source_changed)
        self.src_list.rejected.connect(self._rejected)
        src.add(self.src_list, 1)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        b_files = button("Add scans", icon_name="plus")
        b_dir = button("Add folder", icon_name="folder")
        self.b_remove = button("Remove", "ghost", "trash")
        self.b_clear = button("Clear", "ghost")
        b_files.clicked.connect(self._add_files)
        b_dir.clicked.connect(self._add_folder)
        self.b_remove.clicked.connect(self.src_list.remove_selected)
        self.b_clear.clicked.connect(self.src_list.clear_all)
        btns.addWidget(b_files)
        btns.addWidget(b_dir)
        btns.addStretch(1)
        btns.addWidget(self.b_remove)
        btns.addWidget(self.b_clear)
        src.add(btns)
        self.src_summary = QLabel("Nothing added yet.")
        self.src_summary.setObjectName("Summary")
        src.add(self.src_summary)
        left.addWidget(src, 1)

        res = Card("Result")
        self.b_open_folder = button("Show in folder", icon_name="external")
        self.b_open_folder.clicked.connect(self._open_folder)
        self.b_open_folder.hide()
        res.add_header_widget(self.b_open_folder)
        self.tabs = QTabWidget()
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["File", "Size", "Saved to"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Messages from the decoder appear here.")
        self.tabs.addTab(self.table, "Recovered files")
        self.tabs.addTab(self.log, "Log")
        self.viewer = StripViewer()
        self.viewer.drained.connect(self._viewer_drained)
        self.tabs.addTab(self.viewer, "Strip view")          # index 2: live reading of every strip
        self.tabs.tabBarClicked.connect(self._tab_clicked)
        res.add(self.tabs, 1)
        left.addWidget(res, 2)

        right = QVBoxLayout()
        right.setSpacing(14)
        wrap = QWidget()
        wrap.setFixedWidth(420)
        wrap.setLayout(right)
        right.setContentsMargins(0, 0, 0, 0)
        cols.addWidget(wrap)

        out = Card("Output")
        self.folder = PathField("Output folder")
        self.folder.setText(self.settings.value("decode/folder", os.path.join(default_folder(), "decoded"), type=str))
        out.add(field("Save recovered files to", self.folder,
                      "Directory structure is recreated. Existing files are never overwritten."))
        self.raw_dump = QCheckBox("Export raw bytes when checksum validation fails")
        self.raw_dump.setChecked(True)
        out.add(self.raw_dump)
        right.addWidget(out)

        enc = Card("Encryption")
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.setPlaceholderText("Only needed for encrypted strips")
        enc.add(field("Password", self.password, "Compression is detected automatically. If a password is needed "
                      "and this is empty, you will be asked."))
        right.addWidget(enc)

        tips = Card("Scanning tips")
        t = QLabel("• Flatbed scanner, 300 dpi or better (600–1200 dpi for long strips).\n"
                   "• Lay the paper flat and press it down — curled paper bends the strip.\n"
                   "• Any orientation and slight tilt are fine.\n"
                   "• Turn off sharpening / descreening; avoid heavy JPEG compression.\n"
                   "• Printed at 100 %? Scaled prints can become unreadable.")
        t.setObjectName("OptDesc")
        t.setWordWrap(True)
        tips.add(t)
        right.addWidget(tips)
        right.addStretch(1)

        self.banner = Banner()
        right.addWidget(self.banner)
        self.progress_row = ProgressRow()
        right.addWidget(self.progress_row)
        self.b_run = button("Decode", "primary", "play")
        self.b_run.clicked.connect(self._run_clicked)
        right.addWidget(self.b_run)

        self._locked = [src, out, enc]
        self._source_changed()

    # ------------------------------------------------------------------ source
    @Slot()
    def _add_files(self):
        last = self.settings.value("decode/last_dir", os.path.expanduser("~"), type=str)
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose scans", last, SCAN_FILTER)
        if paths:
            self.settings.setValue("decode/last_dir", os.path.dirname(paths[0]))
            self.src_list.add_paths(paths)

    @Slot()
    def _add_folder(self):
        last = self.settings.value("decode/last_dir", os.path.expanduser("~"), type=str)
        d = QFileDialog.getExistingDirectory(self, "Choose a folder with scans", last)
        if d:
            self.settings.setValue("decode/last_dir", os.path.dirname(d))
            self.src_list.add_paths([d])

    @Slot(int)
    def _rejected(self, n):
        self.banner.show_message("warn", f"Skipped {n} file{'s' if n != 1 else ''} that are not images or PDFs.")

    @Slot()
    def _source_changed(self):
        n, _f, size, _t = self.src_list.totals()
        self.b_remove.setEnabled(n > 0)
        self.b_clear.setEnabled(n > 0)
        self.b_run.setEnabled(n > 0 and not self.is_busy())
        self.src_summary.setText(f"{n} file{'s' if n != 1 else ''} · {fmt_bytes(size)}" if n else "Nothing added yet.")

    # ------------------------------------------------------------------ running
    @Slot()
    def _run_clicked(self):
        if self.is_busy():
            self.cancel_job()
            self.progress_row.set_text("Cancelling…")
            return
        paths = self.src_list.paths()
        outdir = self.folder.text().strip()
        if not paths:
            self.banner.show_message("error", "Add at least one scan.")
            return
        if not outdir:
            self.banner.show_message("error", "Choose an output folder.")
            return
        self.settings.setValue("decode/folder", outdir)
        self.log.clear()
        self.table.setRowCount(0)
        self.b_open_folder.hide()
        self.banner.clear_message()
        self.progress_row.start("Counting strips…")
        self._outcome = None
        self._switch_pending = False
        self.viewer.reset()
        self.tabs.setCurrentIndex(2)

        pw = self.password.text()

        def job(w):
            raw_dir = os.path.join(outdir, "raw_dump") if self.raw_dump.isChecked() else None
            seqs, msgs = decode_paths(paths, log=w.log.emit, progress=w.progress.emit, cancelled=w.is_stopped,
                                      on_strip=w.strip.emit, raw_dump_dir=raw_dir, strict_parity=False)
            return DecodeOutcome([], msgs, seqs, outdir, pw)

        self.run_job(job)

    def set_running(self, running):
        for c in self._locked:
            c.setEnabled(not running)
        if running:
            self.b_run.setText("Cancel")
            set_prop(self.b_run, "kind", "danger")
            self.b_run.setIcon(theme.icon("stop", theme.DANGER, 18))
            self.b_run.setEnabled(True)
        else:
            self.b_run.setText("Decode")
            set_prop(self.b_run, "kind", "primary")
            self.b_run.setIcon(theme.icon("play", "#FFFFFF", 18))
            self.progress_row.finish()
            self._source_changed()

    @Slot(str)
    def on_log(self, text):
        self.log.appendPlainText(text)

    @Slot(int, int, str)
    def on_progress(self, done, total, text):
        self.progress_row.update_progress(done, total, text or "Finishing…")

    @Slot(str, object)
    def on_strip(self, event, trace):
        self.viewer.on_strip(event, trace)

    @Slot(int)
    def _tab_clicked(self, _i):
        self._switch_pending = False            # the user chose a tab: leave it alone

    @Slot()
    def _viewer_drained(self):
        if self._switch_pending:
            self._switch_pending = False
            self.tabs.setCurrentIndex(0)

    def _show_files(self):
        """Show the recovered files - once the strip view has finished replaying the last strips."""
        if self.viewer.timer.isActive():
            self._switch_pending = True
        else:
            self.tabs.setCurrentIndex(0)

    @Slot(object)
    def on_success(self, out):
        self._outcome = out
        self.viewer.finish()
        seqs, pw, retry = out.sequences, out.password, False
        while seqs:
            try:
                seqs = unpack_sequences(seqs, pw, log=self.log.appendPlainText)
                break
            except (PasswordRequired, WrongPassword) as e:
                self.log.appendPlainText(f"error: {e}")
                pw, ok = QInputDialog.getText(
                    self, "Password required",
                    ("Wrong password — try again:" if isinstance(e, WrongPassword) else
                     "These strips are encrypted. Enter the password:"),
                    QLineEdit.EchoMode.Password)
                if not ok or not pw:
                    self.tabs.setCurrentIndex(1)
                    self.banner.show_message("error", "Decoding stopped: the strips are encrypted and no valid "
                                                      "password was given.")
                    return
            except StripError as e:
                self.tabs.setCurrentIndex(1)
                self.banner.show_message("error", str(e))
                return
        written = write_decoded(seqs, out.outdir, log=self.log.appendPlainText) if seqs else []
        out.written = written
        self.table.setRowCount(len(written))
        for i, (path, size) in enumerate(written):
            rel = os.path.relpath(path, out.outdir)
            it_size = QTableWidgetItem(fmt_bytes(size))
            it_size.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.table.setItem(i, 0, QTableWidgetItem(rel))
            self.table.setItem(i, 1, it_size)
            self.table.setItem(i, 2, QTableWidgetItem(os.path.dirname(path)))
        problems = [m for m in out.messages if "no strip decoded" in m or m.startswith("sequence") or "warning" in m]
        if not written:
            self.tabs.setCurrentIndex(1)
            self.banner.show_message("error", "No files could be recovered. Check the log — rescan flatter, at a higher "
                                              "resolution, and make sure all strips of the job are included.")
            return
        self._show_files()
        self.b_open_folder.show()
        total = sum(s for _p, s in written)
        msg = f"Recovered {len(written)} file{'s' if len(written) != 1 else ''} ({fmt_bytes(total)})."
        if problems:
            self.banner.show_message("warn", msg + f"  {len(problems)} message(s) need attention — see the log.")
        else:
            self.banner.show_message("success", msg)

    @Slot(str)
    def on_failure(self, message):
        self.viewer.finish()
        self.tabs.setCurrentIndex(1)
        self.banner.show_message("error", message)

    @Slot()
    def on_aborted(self):
        self.viewer.finish()
        self.banner.show_message("info", "Decoding cancelled.")

    @Slot()
    def _open_folder(self):
        if self._outcome:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._outcome.outdir))
