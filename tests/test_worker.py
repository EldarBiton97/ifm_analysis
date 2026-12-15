import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from unittest import TestCase
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QThread
from PyQt6.QtTest import QSignalSpy, QTest
from ui.workers import Runner

app = QApplication.instance() or QApplication([])


def wait_for(runner):
    for _ in range(1500):
        if runner.job is None:
            return
        QTest.qWait(10)
    raise AssertionError("Worker did not finish")


class WorkerTests(TestCase):
    def test_jobs(self):
        r = Runner()
        messages = QSignalSpy(r.progress)
        errors = QSignalSpy(r.failed)
        stops = QSignalSpy(r.stopped)
        results = []

        def work(report):
            report("working")
            return QThread.currentThread() != app.thread()

        r.start(
            work, lambda result: results.append(result and QThread.currentThread() == app.thread())
        )
        wait_for(r)
        self.assertEqual(results, [True])
        self.assertEqual(messages[0], ["working"])
        r.start(work, results.append, lambda: False)
        wait_for(r)
        r.start(lambda cb: 1 / 0, results.append)
        wait_for(r)
        self.assertIn("ZeroDivisionError", errors[0][0])

        def long(cb):
            for _ in range(1000):
                cb("step")
                QThread.msleep(1)

        r.start(long, results.append)
        QTest.qWait(10)
        r.cancel()
        wait_for(r)
        self.assertEqual(len(stops), 2)
        self.assertEqual(results, [True])
        self.assertIsNone(r.job)
