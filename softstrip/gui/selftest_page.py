"""Self-test page: generator validity, multi-strip pages, interop and the distortion battery."""

import time

from PySide6.QtCore import QSettings, Slot
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QPlainTextEdit, QSpinBox, QVBoxLayout, QWidget

from ..core import Cancelled, run_interop, run_pagetest, run_selfcheck, run_stress
from . import theme
from .theme import set_prop
from .widgets import Banner, Card, OptionRow, PageHeader, ProgressRow, button, field, row
from .worker import TaskPage


class SelfTestPage(TaskPage):
    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(18)
        root.addWidget(PageHeader("Self-test", "Validate the encoder and stress the decoder with simulated scans."))
        cols = QHBoxLayout()
        cols.setSpacing(18)
        root.addLayout(cols, 1)

        out = Card("Output")
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        self.out.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.out.setPlaceholderText("Test results appear here.")
        out.add(self.out, 1)
        cols.addWidget(out, 1)

        right = QVBoxLayout()
        right.setSpacing(14)
        wrap = QWidget()
        wrap.setFixedWidth(420)
        wrap.setLayout(right)
        right.setContentsMargins(0, 0, 0, 0)
        cols.addWidget(wrap)

        tests = Card("Tests")
        self.t_self = OptionRow("Generator validity", "Every layout renders a valid strip; the validator catches corruption.", True)
        self.t_pages = OptionRow("Multi-strip pages", "Labels, stacked columns, rotated and scanned pages.", True)
        self.t_interop = OptionRow("Interoperability", "Compare with the independent “stripgen” decoder, if installed.", False)
        self.t_stress = OptionRow("Distortion battery", "Scale, rotation, blur, noise, JPEG, curl …", True)
        for t in (self.t_self, self.t_pages, self.t_interop, self.t_stress):
            tests.add(t)
        right.addWidget(tests)

        opt = Card("Distortion battery")
        self.quick = OptionRow("Quick run", "Fewer scenarios and trials.", True)
        opt.add(self.quick)
        self.trials = QSpinBox()
        self.trials.setRange(1, 50)
        self.trials.setValue(5)
        self.seed = QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(7)
        opt.add(row(field("Trials per scenario", self.trials), field("Random seed", self.seed)))
        self.only = QLineEdit()
        self.only.setPlaceholderText("e.g. rotate, JPEG, REALISTIC")
        opt.add(field("Only scenarios containing", self.only))
        right.addWidget(opt)
        right.addStretch(1)

        self.banner = Banner()
        right.addWidget(self.banner)
        self.progress_row = ProgressRow()
        right.addWidget(self.progress_row)
        self.b_run = button("Run tests", "primary", "play")
        self.b_run.clicked.connect(self._run_clicked)
        right.addWidget(self.b_run)
        self._locked = [tests, opt]

    @Slot()
    def _run_clicked(self):
        if self.is_busy():
            self.cancel_job()
            self.progress_row.set_text("Cancelling…")
            return
        sel = dict(self_=self.t_self.isChecked(), pages=self.t_pages.isChecked(),
                   interop=self.t_interop.isChecked(), stress=self.t_stress.isChecked())
        if not any(sel.values()):
            self.banner.show_message("error", "Select at least one test.")
            return
        trials, seed, quick = self.trials.value(), self.seed.value(), self.quick.isChecked()
        only = self.only.text().strip() or None
        self.out.clear()
        self.banner.clear_message()
        self.progress_row.start("Running tests…")

        def job(w):
            def out(line=""):
                if w.is_stopped():
                    raise Cancelled()
                w.log.emit(str(line))
            bad, ok, tot, t0 = 0, None, None, time.time()
            if sel["self_"]:
                out("== generator validity ==")
                bad += run_selfcheck(out)
            if sel["pages"]:
                out("\n== multi-strip pages ==")
                bad += run_pagetest(out)
            if sel["interop"]:
                out("\n== independent decoder interop ==")
                r = run_interop(out)
                bad += r or 0
            if sel["stress"]:
                out("\n== distortion battery ==")
                _res, ok, tot = run_stress(trials, seed, quick, only=only, out=out)
            out(f"\nfinished in {time.time() - t0:.0f} s")
            return dict(bad=bad, ok=ok, tot=tot)

        self.run_job(job)

    def set_running(self, running):
        for c in self._locked:
            c.setEnabled(not running)
        if running:
            self.b_run.setText("Cancel")
            set_prop(self.b_run, "kind", "danger")
            self.b_run.setIcon(theme.icon("stop", theme.DANGER, 18))
        else:
            self.b_run.setText("Run tests")
            set_prop(self.b_run, "kind", "primary")
            self.b_run.setIcon(theme.icon("play", "#FFFFFF", 18))
            self.progress_row.finish()

    @Slot(str)
    def on_log(self, text):
        self.out.appendPlainText(text)

    @Slot(object)
    def on_success(self, r):
        parts = []
        failed = r["bad"] > 0
        if r["tot"]:
            parts.append(f"distortion battery {r['ok']}/{r['tot']} strips decoded")
            failed = failed or r["ok"] != r["tot"]
        parts.append(f"{r['bad']} validity failure(s)")
        self.banner.show_message("error" if failed else "success",
                                 ("Some checks failed — " if failed else "All selected tests passed — ") + "; ".join(parts) + ".")

    @Slot(str)
    def on_failure(self, message):
        self.banner.show_message("error", message)

    @Slot()
    def on_aborted(self):
        self.banner.show_message("info", "Tests cancelled.")
