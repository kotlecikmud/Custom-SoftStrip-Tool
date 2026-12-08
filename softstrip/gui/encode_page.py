"""Encode page: files / folders -> printable Softstrip PNG / PDF."""

import os

from PySide6.QtCore import QSettings, QStandardPaths, QUrl, Qt, Slot
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout,
                               QWidget, QFrame)

from .. import core
from ..core import EncodeOptions, Layout, StripError, run_encode
from . import theme
from .theme import set_prop
from .widgets import (Banner, Card, DropList, OptionRow, PageHeader, PathField, PreviewPane, ProgressRow,
                      Segmented, button, field, fmt_bytes, row)
from .worker import TaskPage

PAGE_CHOICES = [("loose", "Loose strips (PNG only)"), ("A4", "A4"), ("A3", "A3"), ("A5", "A5"),
                ("B5", "B5"), ("Letter", "Letter"), ("Legal", "Legal"), ("custom", "Custom size…")]


def default_folder():
    d = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    return os.path.join(d or os.path.expanduser("~"), "Softstrip")


class EncodePage(TaskPage):
    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._result = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(18)
        root.addWidget(PageHeader("Encode", "Turn files and folders into printable Cauzin Softstrip strips."))
        cols = QHBoxLayout()
        cols.setSpacing(18)
        root.addLayout(cols, 1)

        # ------------------------------------------------------------------ left column
        left = QVBoxLayout()
        left.setSpacing(18)
        cols.addLayout(left, 1)

        src = Card("Source", "Drop files or whole folders. The folder structure is stored and rebuilt on decode.")
        self.src_list = DropList("Drop files or folders here", "or use the buttons below")
        self.src_list.setMinimumHeight(150)
        self.src_list.changed.connect(self._source_changed)
        src.add(self.src_list, 1)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        b_files = button("Add files", icon_name="plus")
        b_dir = button("Add folder", icon_name="folder")
        self.b_remove = button("Remove", "ghost", "trash")
        self.b_clear = button("Clear", "ghost")
        b_files.clicked.connect(self._add_files)
        b_dir.clicked.connect(self._add_folder)
        self.b_remove.clicked.connect(self.src_list.remove_selected)
        self.b_clear.clicked.connect(self.src_list.clear_all)
        for b in (b_files, b_dir):
            btns.addWidget(b)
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
        self.result_summary = QLabel("")
        self.result_summary.setObjectName("Summary")
        res.add(self.result_summary)
        self.tabs = QTabWidget()
        self.preview = PreviewPane()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Messages from the encoder appear here.")
        self.tabs.addTab(self.preview, "Preview")
        self.tabs.addTab(self.log, "Log")
        res.add(self.tabs, 1)
        left.addWidget(res, 2)

        # ------------------------------------------------------------------ right column
        right = QVBoxLayout()
        right.setSpacing(14)
        right_wrap = QWidget()
        right_wrap.setFixedWidth(420)
        right_wrap.setLayout(right)
        right.setContentsMargins(0, 0, 0, 0)
        cols.addWidget(right_wrap)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("ScrollInner")
        iv = QVBoxLayout(inner)
        iv.setContentsMargins(0, 0, 6, 0)
        iv.setSpacing(14)
        scroll.setWidget(inner)
        right.addWidget(scroll, 1)

        # output
        out = Card("Output")
        self.fmt = Segmented([("pdf", "PDF"), ("png", "PNG"), ("both", "Both")],
                             self.settings.value("encode/format", "pdf", type=str))
        self.fmt.changed.connect(self._format_changed)
        out.add(field("Format", self.fmt, "PDF is ready to print at true size."))
        self.page_combo = QComboBox()
        for key, text in PAGE_CHOICES:
            self.page_combo.addItem(text, key)
        self.page_combo.setCurrentIndex(1)
        self.page_combo.currentIndexChanged.connect(self._page_changed)
        self.page_custom = QLineEdit()
        self.page_custom.setPlaceholderText("width x height in mm, e.g. 210x297")
        self.page_custom.hide()
        pg = QWidget()
        pl = QVBoxLayout(pg)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(8)
        pl.addWidget(self.page_combo)
        pl.addWidget(self.page_custom)
        out.add(field("Paper", pg))
        self.folder = PathField("Output folder")
        self.folder.setText(self.settings.value("encode/folder", default_folder(), type=str))
        out.add(field("Save to", self.folder))
        self.name = QLineEdit(self.settings.value("encode/name", "softstrip", type=str))
        self.name.setPlaceholderText("softstrip")
        out.add(field("File name", self.name, "Extension is added automatically; several pages become name-page1, …"))
        iv.addWidget(out)

        # options
        opt = Card("Options")
        self.o_verify = OptionRow("Verify before saving", "Structural check of every strip.", True)
        self.o_labels = OptionRow("Label strips", "Print “id n/total” above each strip so the order is obvious.", False)
        self.o_fill = OptionRow("Fill the page", "Make strips as long as the page allows (fewer strips).", False)
        self.o_text = OptionRow("Text mode", "Convert to CRLF + ^Z (Cauzin generic text).", False)
        self.o_upper = OptionRow("Upper-case file names", "", False)
        self.o_exec = OptionRow("Mark files executable", "", False)
        rows = (self.o_verify, self.o_labels, self.o_fill, self.o_text, self.o_upper, self.o_exec)
        for i, o in enumerate(rows):
            opt.add(o)
        iv.addWidget(opt)

        # compression + encryption
        pack = Card("Compression & encryption", "Fewer strips for compressible data; optional password protection.")
        self.comp = Segmented([("none", "Off"), ("deflate", "Deflate"), ("lzma", "LZMA"), ("auto", "Best")],
                              self.settings.value("encode/compression", "none", type=str))
        pack.add(field("Compression", self.comp,
                       "Deflate is ZIP-like and fast; LZMA is smaller; Best tries all and keeps the smallest. "
                       "Already compressed data (zip, jpg …) will not shrink."))
        self.o_encrypt = OptionRow("Encrypt with a password", "AES-256-GCM; file names are hidden too.", False)
        self.o_encrypt.toggled.connect(self._encrypt_toggled)
        pack.add(self.o_encrypt)
        self.pw1 = QLineEdit()
        self.pw1.setEchoMode(QLineEdit.EchoMode.Password)
        self.pw1.setPlaceholderText("Password")
        self.pw2 = QLineEdit()
        self.pw2.setEchoMode(QLineEdit.EchoMode.Password)
        self.pw2.setPlaceholderText("Repeat password")
        self.pw_box = QWidget()
        pwl = QVBoxLayout(self.pw_box)
        pwl.setContentsMargins(0, 0, 0, 0)
        pwl.setSpacing(8)
        pwl.addWidget(self.pw1)
        pwl.addWidget(self.pw2)
        warn = QLabel("There is no recovery: if the password is lost, the printed strips cannot be decoded.")
        warn.setObjectName("Hint")
        warn.setWordWrap(True)
        pwl.addWidget(warn)
        self.pw_box.hide()
        pack.add(self.pw_box)
        iv.addWidget(pack)

        # geometry
        geo = Card("Strip geometry", "Defaults match the original reader. Change only if you know why.",
                   collapsible=True, collapsed=True)
        self.s_nib = self._spin(4, 16, 10)
        self.s_dpi = self._spin(72, 2400, 600)
        self.s_cell = self._spin(1, 32, 4)
        self.s_row = self._spin(1, 48, 6)
        self.s_max = self._dspin(20, 1000, 240.0)
        self.s_margin = self._dspin(0, 60, 12.0)
        self.s_gap = self._dspin(0, 60, 5.0)
        self.s_os = self._spin(0, 255, 0)
        self.s_id = QLineEdit()
        self.s_id.setMaxLength(6)
        self.s_id.setPlaceholderText("auto")
        geo.add(row(field("Nibbles per row", self.s_nib), field("Resolution (dpi)", self.s_dpi)))
        geo.add(row(field("Bit width (px)", self.s_cell), field("Bit height (px)", self.s_row)))
        geo.add(row(field("Max strip length (mm)", self.s_max), field("OS type", self.s_os)))
        geo.add(row(field("Page margin (mm)", self.s_margin), field("Strip gap (mm)", self.s_gap)))
        geo.add(field("Strip ID", self.s_id, "Up to 6 ASCII characters; leave empty to derive it from the content."))
        self.geo_info = Banner()
        geo.add(self.geo_info)
        b_reset = button("Reset defaults", "ghost", "reset")
        b_reset.clicked.connect(self._reset_geometry)
        geo.add(b_reset)
        for w in (self.s_nib, self.s_dpi, self.s_cell, self.s_row):
            w.valueChanged.connect(self._update_geometry)
        iv.addWidget(geo)
        iv.addStretch(1)

        # action bar
        self.banner = Banner()
        right.addWidget(self.banner)
        self.progress_row = ProgressRow()
        right.addWidget(self.progress_row)
        self.b_run = button("Encode", "primary", "play")
        self.b_run.clicked.connect(self._run_clicked)
        right.addWidget(self.b_run)

        self._locked = [src, out, opt, pack, geo]
        self._update_geometry()
        self._format_changed(self.fmt.value())
        self._source_changed()

    # ------------------------------------------------------------------ small factories
    @staticmethod
    def _spin(lo, hi, val):
        s = QSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        s.setButtonSymbols(QSpinBox.ButtonSymbols.UpDownArrows)
        return s

    @staticmethod
    def _dspin(lo, hi, val):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(1)
        s.setValue(val)
        return s

    # ------------------------------------------------------------------ source handling
    @Slot()
    def _add_files(self):
        last = self.settings.value("encode/last_dir", os.path.expanduser("~"), type=str)
        paths, _ = QFileDialog.getOpenFileNames(self, "Choose files to encode", last)
        if paths:
            self.settings.setValue("encode/last_dir", os.path.dirname(paths[0]))
            self.src_list.add_paths(paths)

    @Slot()
    def _add_folder(self):
        last = self.settings.value("encode/last_dir", os.path.expanduser("~"), type=str)
        d = QFileDialog.getExistingDirectory(self, "Choose a folder to encode", last)
        if d:
            self.settings.setValue("encode/last_dir", os.path.dirname(d))
            self.src_list.add_paths([d])

    @Slot()
    def _source_changed(self):
        n, files, size, trunc = self.src_list.totals()
        has = n > 0
        self.b_remove.setEnabled(has)
        self.b_clear.setEnabled(has)
        self.b_run.setEnabled(has and not self.is_busy())
        if not has:
            self.src_summary.setText("Nothing added yet.")
            return
        txt = f"{n} item{'s' if n != 1 else ''} · {files}{'+' if trunc else ''} file{'s' if files != 1 else ''} · {fmt_bytes(size)}"
        if files > 255:
            txt += "  —  a job holds at most 255 files; zip the folder first."
        self.src_summary.setText(txt)

    # ------------------------------------------------------------------ option plumbing
    @Slot(str)
    def _format_changed(self, fmt):
        loose = self.page_combo.model().item(0)
        if fmt in ("pdf", "both"):
            loose.setEnabled(False)
            if self.page_combo.currentIndex() == 0:
                self.page_combo.setCurrentIndex(1)
        else:
            loose.setEnabled(True)

    @Slot(bool)
    def _encrypt_toggled(self, on):
        self.pw_box.setVisible(on)
        if not on:
            self.pw1.clear()
            self.pw2.clear()

    @Slot(int)
    def _page_changed(self, _i):
        self.page_custom.setVisible(self.page_combo.currentData() == "custom")

    @Slot()
    def _reset_geometry(self):
        for w, v in ((self.s_nib, 10), (self.s_dpi, 600), (self.s_cell, 4), (self.s_row, 6), (self.s_max, 240.0),
                     (self.s_margin, 12.0), (self.s_gap, 5.0), (self.s_os, 0)):
            w.setValue(v)
        self.s_id.clear()

    @Slot()
    def _update_geometry(self):
        try:
            lay = Layout(self.s_nib.value(), self.s_dpi.value(), self.s_cell.value(), self.s_row.value())
            text = f"Strip width {lay.width_mm:.1f} mm · bit {lay.cell_mm:.3f} × {lay.row_mm:.3f} mm"
            warns = lay.warnings()
            if warns:
                self.geo_info.show_message("warn", text + "\n" + "\n".join(warns))
            else:
                self.geo_info.show_message("info", text)
        except StripError as e:
            self.geo_info.show_message("error", str(e))

    def _options(self):
        if not self.src_list.count():
            raise StripError("Add at least one file or folder.")
        name = self.name.text().strip() or "softstrip"
        if any(c in name for c in '\\/:*?"<>|'):
            raise StripError('The file name must not contain any of  \\ / : * ? " < > |')
        folder = self.folder.text().strip()
        if not folder:
            raise StripError("Choose an output folder.")
        key = self.page_combo.currentData()
        page = None if key == "loose" else (self.page_custom.text().strip() if key == "custom" else key)
        if key == "custom" and not page:
            raise StripError("Enter the custom paper size, e.g. 210x297.")
        fmt = self.fmt.value()
        if fmt in ("pdf", "both") and page is None:
            page = "A4"
        password = None
        if self.o_encrypt.isChecked():
            password = self.pw1.text()
            if not password:
                raise StripError("Enter a password or switch encryption off.")
            if password != self.pw2.text():
                raise StripError("The two passwords do not match.")
        return EncodeOptions(
            paths=self.src_list.paths(), output=os.path.join(folder, name), fmt=fmt, page=page,
            nibbles=self.s_nib.value(), dpi=self.s_dpi.value(), cell=self.s_cell.value(), row=self.s_row.value(),
            max_length=self.s_max.value(), strip_id=self.s_id.text().strip() or None, os_type=self.s_os.value(),
            execute=self.o_exec.isChecked(), text=self.o_text.isChecked(), upper=self.o_upper.isChecked(),
            fill=self.o_fill.isChecked(), labels=self.o_labels.isChecked(), margin=self.s_margin.value(),
            gap=self.s_gap.value(), verify=self.o_verify.isChecked(), compression=self.comp.value(),
            password=password)

    # ------------------------------------------------------------------ running
    @Slot()
    def _run_clicked(self):
        if self.is_busy():
            self.cancel_job()
            self.progress_row.set_text("Cancelling…")
            return
        try:
            opts = self._options()
        except StripError as e:
            self.banner.show_message("error", str(e))
            return
        existing = [p for p in (opts.output + ".png", opts.output + ".pdf") if os.path.exists(p)]
        if existing and QMessageBox.question(
                self, "Overwrite?", "These files already exist and will be replaced:\n\n" + "\n".join(existing),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.settings.setValue("encode/format", opts.fmt)
        self.settings.setValue("encode/compression", opts.compression)
        self.settings.setValue("encode/folder", os.path.dirname(opts.output))
        self.settings.setValue("encode/name", os.path.basename(opts.output))
        self.log.clear()
        self.preview.clear()
        self.result_summary.setText("")
        self.b_open_folder.hide()
        self.banner.clear_message()
        self.progress_row.start("Starting…")
        self._result = None
        self.run_job(lambda w: run_encode(opts, log=w.log.emit, progress=w.progress.emit, cancelled=w.is_stopped))

    def set_running(self, running):
        for c in self._locked:
            c.setEnabled(not running)
        if running:
            self.b_run.setText("Cancel")
            set_prop(self.b_run, "kind", "danger")
            self.b_run.setIcon(theme.icon("stop", theme.DANGER, 18))
            self.b_run.setEnabled(True)
        else:
            self.b_run.setText("Encode")
            set_prop(self.b_run, "kind", "primary")
            self.b_run.setIcon(theme.icon("play", "#FFFFFF", 18))
            self.progress_row.finish()
            self._source_changed()

    @Slot(str)
    def on_log(self, text):
        self.log.appendPlainText(text)

    @Slot(int, int, str)
    def on_progress(self, done, total, text):
        self.progress_row.update_progress(done, total, text)

    @Slot(object)
    def on_success(self, res):
        self._result = res
        where = f"{res.pages} {res.page} page{'s' if res.pages != 1 else ''}" if res.pages else "loose strips"
        self.result_summary.setText(
            f"{res.strips} strip{'s' if res.strips != 1 else ''} · {where} · strip width {res.width_mm:.1f} mm · "
            f"bit {res.cell_mm:.3f} × {res.row_mm:.3f} mm · id {res.strip_id}")
        self.preview.set_images(res.previews, "Downscaled preview — print the file at 100 %.")
        self.tabs.setCurrentIndex(0)
        self.b_open_folder.show()
        kind = "warn" if res.warnings else "success"
        msg = (f"Encoded {res.n_files} file{'s' if res.n_files != 1 else ''} ({fmt_bytes(res.n_bytes)}) → "
               f"{', '.join(os.path.basename(o) for o in res.outputs)}.  Print at 100 % / “Actual size”.")
        if res.packed_bytes:
            bits = []
            if res.compression != "none":
                bits.append(f"{res.compression}: {fmt_bytes(res.n_bytes)} → {fmt_bytes(res.packed_bytes)}")
            elif self.comp.value() != "none":
                bits.append("compression did not help, data stored as is")
            if res.encrypted:
                bits.append("encrypted")
            if bits:
                msg += "\n" + " · ".join(bits)
        if res.warnings:
            msg += "\n" + "\n".join(res.warnings)
        self.banner.show_message(kind, msg)

    @Slot(str)
    def on_failure(self, message):
        self.tabs.setCurrentIndex(1)
        self.banner.show_message("error", message)

    @Slot()
    def on_aborted(self):
        self.banner.show_message("info", "Encoding cancelled.")

    @Slot()
    def _open_folder(self):
        if self._result and self._result.outputs:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(os.path.abspath(self._result.outputs[0]))))
