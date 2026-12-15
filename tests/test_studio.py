from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import os
from tests.test_worker import app, wait_for
from ui.studio import Studio
from ui.tabs.timeline import Arrange


class StudioTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        w = self.w = Studio()
        self.addCleanup(w.close)
        w.show()
        self.failures = []
        w.runner.failed.connect(self.failures.append)
        w.demo(self.folder)
        wait_for(w.runner)
        self.assertEqual(self.failures, [])
        self.camera, self.q, self.t, self.i = w.tabs.values()

    def test_full_workflow(self):
        w = self.w
        for page in w.tabs.values():
            w.pages.setCurrentWidget(page)
            for index in range(page.views.count()):
                page.views.setCurrentIndex(index)
                app.processEvents()
            page.views.setCurrentIndex(0)
            page.panel.canvas.draw()
            self.assertTrue(page.panel.export.isEnabled())
        self.assertAlmostEqual(self.i.result["eta_corrected"], 0.5824747576199042)
        self.assertIn("Cov(I,B)", self.i.report.toPlainText())
        self.q.widths.setCurrentIndex(23)
        self.q.offsets.setCurrentIndex(2)
        self.assertGreater(self.q.hist.rowCount(), 1)
        self.q.band.click()
        self.t.stack()
        self.assertEqual([a.get_title() for a in self.t.panel.figure.axes], ["Port 2", "Port 5"])
        editor = Arrange(self.t)
        editor.positions[1][1].setValue(4)
        editor.apply()
        self.assertEqual(self.t.panel.style["timeline_layout"], "Custom")
        self.t.errors.click()
        self.q.panel.style["title"] = "Updated"
        self.q.panel.changed.emit()
        self.assertEqual(w.engine.read_passes, 4)
        self.t.bin.setText("0.75")
        self.assertIsNone(self.t.result)
        self.assertIsNotNone(self.i.result)
        self.t.calculate_button.click()
        wait_for(w.runner)
        self.i.mode.setCurrentIndex(2)
        self.i.scale.setText("0.9")
        self.i.calculate_button.click()
        wait_for(w.runner)
        self.assertEqual(self.i.result["alpha"], 0.9)
        self.q.loss[4].setText("0.98")
        self.assertFalse(self.q.csv.isEnabled())
        self.q.calculate_button.click()
        wait_for(w.runner)
        self.assertEqual(w.engine.histogram_passes, 96)
        self.assertEqual(w.engine.read_passes, 4)
        self.assertEqual(self.failures, [])
        for page in [self.t, self.q, self.i]:
            path = self.folder / page.filename
            with patch("ui.widgets.save_path", return_value=str(path)):
                page.csv.click()
                wait_for(w.runner)
            self.assertTrue(path.is_file(), self.failures)
        w.times["in"][0].setText("1.5")
        self.assertIsNotNone(self.q.result)
        self.assertIsNone(self.i.result)
        self.camera.clear()
        self.assertIsNone(self.q.result)

    def test_modified_file(self):
        m = self.w.session.datasets["out"]
        os.utime(m.path, ns=(m.mtime_ns, m.mtime_ns + 1000000))
        self.w.monitor()
        self.assertNotIn("out", self.w.session.datasets)
        self.assertIsNone(self.q.result)
        self.assertFalse(self.t.panel.export.isEnabled())

    def test_preset_and_navigation(self):
        from ui.figure_settings import FigureSettings
        from PyQt6.QtWidgets import QFileDialog

        p = self.q.panel
        d = FigureSettings(p)
        d.title.setPlainText("Custom")
        d.inputs["single_line_style"].setCurrentText("--")
        d.inputs["single_line_color"].edit.setText("navy")
        d.inputs["single_marker"].setCurrentIndex(1)
        d.inputs["legend_size"].setText("12")
        d.inputs["xscale"].setCurrentText("linear")
        d.limits["y"][0].setText("0.1")
        d.limits["y"][1].setText("0.85")
        d.by_cell.setChecked(True)
        d.dimensions[2].setText("8")
        d.dimensions[3].setText("6")
        file = str(self.folder / "preset.json")
        with patch("ui.figure_settings.save_path", return_value=file):
            d.save_preset()
        d.reset()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(file, "")):
            d.load_preset()
        d.apply()
        axis = p.figure.axes[0]
        self.assertEqual(axis.get_ylim(), (0.1, 0.85))
        self.assertEqual(axis.get_xscale(), "linear")
        self.assertEqual(axis.lines[0].get_marker(), "*")
        self.assertEqual(axis.lines[0].get_color(), "navy")
        self.assertEqual(axis.lines[0].get_linestyle(), "--")
        self.assertAlmostEqual(axis.get_position().width * p.figure.get_figwidth(), 8)
        p.toolbar.zoom()
        self.assertTrue(p.toolbar.mode)
        p.toolbar.zoom()
        p.toolbar.pan()
        self.assertTrue(p.toolbar.mode)
        p.toolbar.pan()
        tool = p.toolbar.configure_subplots()
        tool.close()
        self.assertEqual(self.w.engine.histogram_passes, 96)

    def test_cancel_histogram_and_retry(self):
        from PyQt6.QtTest import QTest
        from PyQt6.QtCore import QThread
        from analysis.occupancy import sparse_window_histogram
        from threading import Event

        started = Event()

        def delay(*args):
            started.set()
            QThread.msleep(35)
            return sparse_window_histogram(*args)

        self.q.windows[2].setText("13")
        with patch("analysis.engine.sparse_window_histogram", delay):
            self.q.calculate()
            self.assertTrue(started.wait(2))
            self.w.cancel.click()
            wait_for(self.w.runner)
        self.assertIsNone(self.q.result)
        self.assertFalse(self.q.csv.isEnabled())
        self.q.calculate()
        wait_for(self.w.runner)
        self.assertEqual(len(self.q.result["windows_s"]), 13)
        self.assertEqual(self.failures, [])

    def test_disk_change_during_work(self):
        from threading import Event
        from analysis import engine

        started, go = Event(), Event()
        real = engine.port_histograms

        def delayed(*args):
            started.set()
            go.wait(2)
            return real(*args)

        self.t.bin.setText("0.33")
        with patch("analysis.engine.port_histograms", delayed):
            self.t.calculate()
            self.assertTrue(started.wait(2))
            m = self.w.session.datasets["out"]
            os.utime(m.path, ns=(m.mtime_ns, m.mtime_ns + 1000000))
            go.set()
            wait_for(self.w.runner)
        self.assertIsNone(self.t.result)
        self.assertIn("changed on disk", self.failures[0])
        self.w.monitor()
        self.assertIsNone(self.i.result)
