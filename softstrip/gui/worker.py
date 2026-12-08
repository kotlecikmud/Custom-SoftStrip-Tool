"""Background execution of engine jobs so the window never freezes."""

import traceback

from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtWidgets import QWidget

from ..core import Cancelled, StripError


class Worker(QThread):
    log = Signal(str)
    progress = Signal(int, int, str)
    strip = Signal(str, object)         # live strip view: ("strip" | "update", StripTrace)
    succeeded = Signal(object)
    failed = Signal(str)
    aborted = Signal()

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self._stop = False

    def request_stop(self):
        self._stop = True

    def is_stopped(self):
        return self._stop

    def run(self):
        try:
            result = self._fn(self)
        except Cancelled:
            self.aborted.emit()
            return
        except StripError as e:
            self.failed.emit(str(e))
            return
        except Exception as e:                      # noqa: BLE001 - show anything unexpected in the UI
            self.log.emit(traceback.format_exc())
            self.failed.emit(f"Unexpected error: {e}")
            return
        self.succeeded.emit(result)


class TaskPage(QWidget):
    """Base class of pages that run one background job at a time.

    Subclasses implement on_log / on_progress / on_success / on_failure / on_aborted and
    set_running(bool)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._worker = None

    def is_busy(self):
        return self._worker is not None and self._worker.isRunning()

    def run_job(self, fn):
        w = Worker(fn, self)
        w.log.connect(self.on_log)
        w.progress.connect(self.on_progress)
        w.succeeded.connect(self.on_success)
        w.failed.connect(self.on_failure)
        w.aborted.connect(self.on_aborted)
        if hasattr(self, "on_strip"):
            w.strip.connect(self.on_strip)
        w.finished.connect(self._thread_finished)
        self._worker = w
        self.set_running(True)
        w.start()

    def cancel_job(self):
        if self._worker is not None:
            self._worker.request_stop()

    def shutdown(self):
        if self._worker is not None:
            self._worker.request_stop()
            self._worker.wait(5000)

    @Slot()
    def _thread_finished(self):
        w, self._worker = self._worker, None
        self.set_running(False)
        if w is not None:
            w.deleteLater()

    # ---- to be provided by pages ----------------------------------------------------
    def set_running(self, running):
        raise NotImplementedError

    @Slot(str)
    def on_log(self, text):
        pass

    @Slot(int, int, str)
    def on_progress(self, done, total, text):
        pass

    @Slot(object)
    def on_success(self, result):
        pass

    @Slot(str)
    def on_failure(self, message):
        pass

    @Slot()
    def on_aborted(self):
        pass
