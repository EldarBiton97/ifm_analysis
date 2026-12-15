"""Run one operation at a time. All receivers run on the owner's Qt thread."""

import time
import traceback
from PyQt6.QtCore import QObject, QThread, pyqtSignal, pyqtSlot
from core.models import Cancelled


class Job(QThread):
    progress = pyqtSignal(str)

    def __init__(self, work):
        super().__init__()
        self.work = work
        self.result = None
        self.error = None
        self.cancelled = False
        self.last = 0.0

    def report(self, message):
        if self.isInterruptionRequested():
            raise Cancelled()
        now = time.monotonic()
        if now - self.last > 0.08:
            self.progress.emit(message)
            self.last = now

    def run(self):
        try:
            self.result = self.work(self.report)
        except Cancelled:
            self.cancelled = True
        except Exception:
            self.error = traceback.format_exc()


class Runner(QObject):
    progress = pyqtSignal(str)
    failed = pyqtSignal(str)
    busy = pyqtSignal(bool)
    stopped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.job = None

    def start(self, work, receive, current=lambda: True):
        if self.job is not None:
            raise ValueError("Wait for the current job or cancel it first.")
        self.receive = receive
        self.current = current
        self.job = Job(work)
        self.job.progress.connect(self.progress)
        self.job.finished.connect(self.finish)
        self.busy.emit(True)
        self.job.start()

    def cancel(self):
        if self.job is not None:
            self.job.cancelled = True
            self.job.requestInterruption()
            self.progress.emit("Cancelling after the current step…")

    @pyqtSlot()
    def finish(self):
        job = self.job
        job.wait()
        try:
            if job.cancelled:
                self.stopped.emit("Cancelled.")
            elif not self.current():
                self.stopped.emit("Inputs changed. Discarded the previous calculation.")
            elif job.error:
                self.failed.emit(job.error)
            else:
                self.receive(job.result)
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            self.job = self.receive = self.current = None
            job.deleteLater()
            self.busy.emit(False)
