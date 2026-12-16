import tempfile
from unittest import TestCase
from PyQt6.QtCore import Qt, QPoint
from PyQt6.QtTest import QTest
from tests.test_worker import app, wait_for
from ui.main_window import MainWindow
from ui.tabs.camera import CameraTab
from data_io.demo import write_demo_files


class CameraTests(TestCase):
    def test_real_drag(self):
        w = MainWindow([CameraTab])
        self.addCleanup(w.close)
        w.show()
        with tempfile.TemporaryDirectory() as folder:
            paths, _ = write_demo_files(folder)
            w.load(paths)
            wait_for(w.runner)
            tab = w.tabs["camera"]
            canvas = tab.panel.canvas
            app.processEvents()
            canvas.draw()

            def point(x, y):
                a, b = tab.axes["out"].transData.transform((x, y))
                return QPoint(round(a), canvas.height() - round(b))

            start, end = point(10, 10), point(13, 13)
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
            QTest.mouseMove(canvas, end, 10)
            QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
            self.assertEqual(tab.rois["in"][0], (10, 14, 10, 14))
            tab.shared.setChecked(False)
            tab.cells[0][1].setText("16")
            self.assertEqual(tab.rois["out"][0], (10, 16, 10, 14))
            tab.fixed.setChecked(True)
            start, end = point(30, 30), point(60, 60)
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
            QTest.mouseMove(canvas, end, 10)
            QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
            self.assertEqual(tab.rois["out"][0], (30, 34, 30, 34))
            self.assertEqual(tab.rois["in"][0], (10, 14, 10, 14))
            tab.log.click()
            self.assertEqual(w.engine.read_passes, 2)
            w.times["in"][0].setText("2")
            self.assertFalse(tab.panel.export.isEnabled())
            tab.calculate()
            wait_for(w.runner)
            self.assertEqual(w.engine.read_passes, 3)

    def test_metadata_rounding(self):
        import h5py

        w = MainWindow([CameraTab])
        self.addCleanup(w.close)
        with tempfile.TemporaryDirectory() as d:
            paths, _ = write_demo_files(d)
            end = 8.000000000000002
            with h5py.File(paths["out"], "r+") as f:
                f.attrs["export_time_end_s"] = end
                f["photons/toa_s"][-1] = end
                f["photons/energy_keV"][-1] = 26.5
            w.load(paths)
            wait_for(w.runner)
            tab = w.tabs["camera"]
            self.assertEqual(w.cuts("out").end_s, float(format(end, ".15g")))
            self.assertIn(str(end), w.times["out"][1].toolTip())
            self.assertFalse(tab.panel.export.isEnabled())
            exact = tab.images["out"][1][1]
            tab.calculate()
            wait_for(w.runner)
            self.assertEqual(tab.images["out"][1][1], exact - 1)
            self.assertTrue(tab.panel.export.isEnabled())

    def test_camera_colormap_option(self):
        from plotting.presets import preset_from_dict
        from plotting.styles import default_figure_style

        w = MainWindow([CameraTab])
        self.addCleanup(w.close)
        with tempfile.TemporaryDirectory() as folder:
            paths, _ = write_demo_files(folder)
            w.load(paths)
            wait_for(w.runner)
            tab = w.tabs["camera"]
            reads_before = w.engine.read_passes

            # Default colormap is hot
            self.assertEqual(tab.cmap.currentText(), "hot")
            self.assertEqual(tab.axes["out"].images[0].get_cmap().name, "hot")

            # Changing sidebar dropdown updates both detector images without re-reading HDF5
            tab.cmap.setCurrentText("inferno")
            self.assertEqual(w.engine.read_passes, reads_before)
            self.assertEqual(tab.panel.style["cmap"], "inferno")
            self.assertEqual(tab.axes["out"].images[0].get_cmap().name, "inferno")
            self.assertEqual(tab.axes["in"].images[0].get_cmap().name, "inferno")

            # Live sync with FigureSettings in both directions
            dlg = tab.panel.settings()
            self.assertEqual(dlg.inputs["cmap"].currentText(), "inferno")
            dlg.inputs["cmap"].setCurrentText("plasma")
            self.assertEqual(tab.cmap.currentText(), "plasma")
            self.assertEqual(tab.axes["out"].images[0].get_cmap().name, "plasma")

            tab.cmap.setCurrentText("gray_r")
            self.assertEqual(dlg.inputs["cmap"].currentText(), "gray_r")
            dlg.inputs["xlabel_size"].stepBy(2)
            self.assertEqual(tab.panel.style["cmap"], "gray_r")
            dlg.close()

            # Preset validation and fallback
            legacy = default_figure_style("camera")
            legacy.pop("cmap")
            legacy.update(width_inches=11.0, height_inches=7.0, fit_to_window=True)
            restored, _, _ = preset_from_dict("camera", legacy)
            self.assertEqual(restored["cmap"], "hot")

            bad = dict(legacy, cmap="not_a_real_colormap")
            with self.assertRaises(ValueError):
                preset_from_dict("camera", bad)

    def test_camera_log1p_scale_option(self):
        import numpy as np
        from matplotlib.colors import LogNorm, Normalize
        from plotting.presets import preset_from_dict
        from plotting.styles import default_figure_style

        w = MainWindow([CameraTab])
        self.addCleanup(w.close)
        with tempfile.TemporaryDirectory() as folder:
            paths, _ = write_demo_files(folder)
            w.load(paths)
            wait_for(w.runner)
            tab = w.tabs["camera"]
            reads_before = w.engine.read_passes

            # Default: square pixels on, log10(counts + 1) on, LogNorm off, title & caption hidden
            self.assertTrue(tab.aspect.isChecked())
            self.assertEqual(tab.axes["out"].get_aspect(), 1)
            self.assertTrue(tab.log1p.isChecked())
            self.assertFalse(tab.log.isChecked())
            self.assertTrue(tab.panel.style["log1p_scale"])
            self.assertIsNone(tab.panel.figure._suptitle)
            self.assertIsNone(tab.panel.figure._ifm_footer_text)

            artist = tab.axes["out"].images[0]
            self.assertIsInstance(artist.norm, Normalize)
            self.assertNotIsInstance(artist.norm, LogNorm)
            self.assertEqual(artist.norm.vmin, 0.0)
            raw_img = tab.images["out"][1][0]
            np.testing.assert_allclose(
                np.asarray(artist.get_array()),
                np.log10(np.clip(raw_img, 0, None) + 1.0),
            )
            # Zero pixels are NOT masked (they map to 0.0 -> dark bottom of colormap)
            self.assertFalse(np.ma.is_masked(artist.get_array()))

            # Enabling Logarithmic count scale turns log1p off cleanly without re-reading HDF5
            tab.log.setChecked(True)
            self.assertEqual(w.engine.read_passes, reads_before)
            self.assertFalse(tab.log1p.isChecked())
            self.assertFalse(tab.panel.style["log1p_scale"])
            self.assertIsInstance(tab.axes["out"].images[0].norm, LogNorm)

            # Sync with FigureSettings: re-enable log1p and toggle Show title & Show caption live
            dlg = tab.panel.settings()
            self.assertFalse(dlg.inputs["show_title"].isChecked())
            self.assertFalse(dlg.inputs["show_caption"].isChecked())
            dlg.inputs["log1p_scale"].setChecked(True)
            self.assertTrue(tab.log1p.isChecked())
            self.assertFalse(tab.log.isChecked())
            dlg.inputs["show_title"].setChecked(True)
            dlg.inputs["show_caption"].setChecked(True)
            self.assertIsNotNone(tab.panel.figure._suptitle)
            self.assertIsNotNone(tab.panel.figure._ifm_footer_text)
            self.assertEqual(tab.panel.figure._suptitle.get_text(), "Reconstructed Photon Positions")
            dlg.close()

            legacy = default_figure_style("camera")
            for k in ("log1p_scale", "show_title", "show_caption"):
                legacy.pop(k)
            legacy.update(width_inches=11.0, height_inches=7.0, fit_to_window=True)
            restored, _, _ = preset_from_dict("camera", legacy)
            self.assertTrue(restored["log1p_scale"])
            self.assertFalse(restored["show_title"])
            self.assertFalse(restored["show_caption"])

    def test_camera_roi_and_port_number_visibility_and_style(self):
        from matplotlib.patches import Rectangle
        from matplotlib.text import Text
        from plotting.camera import draw_overlays, _overlay_colors
        from plotting.presets import preset_from_dict
        from plotting.styles import default_figure_style

        w = MainWindow([CameraTab])
        self.addCleanup(w.close)
        with tempfile.TemporaryDirectory() as folder:
            paths, _ = write_demo_files(folder)
            w.load(paths)
            wait_for(w.runner)
            tab = w.tabs["camera"]
            reads_before = w.engine.read_passes

            # Both shown by default: 12 boxes + 12 numbers = 24 artists, white color, 12 pt centered labels
            self.assertTrue(tab.show_rois.isChecked())
            self.assertTrue(tab.show_numbers.isChecked())
            rects = [a for a in tab.artists if isinstance(a, Rectangle)]
            texts = [a for a in tab.artists if isinstance(a, Text)]
            self.assertEqual(len(rects), 12)
            self.assertEqual(len(texts), 12)
            self.assertEqual(texts[0].get_fontsize(), 12.0)
            self.assertEqual(texts[0].get_ha(), "center")
            self.assertEqual(texts[0].get_color(), "#FFFFFF")
            self.assertTrue(texts[0].get_path_effects())
            self.assertTrue(rects[0].get_path_effects())

            # Contrast helper flips outline to white when ROI color is dark
            self.assertEqual(_overlay_colors({"roi_color": "#FFFFFF"}), ("#FFFFFF", "#000000"))
            self.assertEqual(_overlay_colors({"roi_color": "#000000"}), ("#000000", "#FFFFFF"))

            # Uncheck ROI boxes -> only 12 port numbers remain, no HDF5 re-read
            tab.show_rois.setChecked(False)
            self.assertEqual(w.engine.read_passes, reads_before)
            self.assertEqual(sum(isinstance(a, Rectangle) for a in tab.artists), 0)
            self.assertEqual(sum(isinstance(a, Text) for a in tab.artists), 12)

            # Uncheck port numbers too -> 0 overlay artists
            tab.show_numbers.setChecked(False)
            self.assertEqual(len(tab.artists), 0)

            # Re-enable via FigureSettings live + edit port label size & ROI color
            dlg = tab.panel.settings()
            dlg.inputs["show_rois"].setChecked(True)
            dlg.inputs["show_port_numbers"].setChecked(True)
            dlg.inputs["port_label_size"].stepBy(4)  # 12.0 -> 14.0
            dlg.inputs["roi_color"].edit.setText("yellow")
            self.assertTrue(tab.show_rois.isChecked())
            self.assertTrue(tab.show_numbers.isChecked())
            texts = [a for a in tab.artists if isinstance(a, Text)]
            self.assertEqual(len(texts), 12)
            self.assertEqual(texts[0].get_fontsize(), 14.0)
            self.assertEqual(texts[0].get_color(), "yellow")
            dlg.close()

            # Top-edge ROI flips label below the box so it never clips off the top
            top_rois = {"out": [(50, 54, 240, 244)] + [None] * 5, "in": [None] * 6}
            top_artists = draw_overlays(tab.axes, top_rois, 0, tab.panel.style)
            top_text = next(a for a in top_artists if isinstance(a, Text))
            self.assertEqual(top_text.get_va(), "top")
            self.assertLess(top_text.get_position()[1], 240)
            for a in top_artists:
                a.remove()

            # Preset validation rejects bad roi_color and defaults legacy presets cleanly
            legacy = default_figure_style("camera")
            for k in ("show_rois", "show_port_numbers", "roi_color", "port_label_size"):
                legacy.pop(k)
            legacy.update(width_inches=11.0, height_inches=7.0, fit_to_window=True)
            restored, _, _ = preset_from_dict("camera", legacy)
            self.assertTrue(restored["show_rois"])
            self.assertTrue(restored["show_port_numbers"])
            self.assertEqual(restored["roi_color"], "#FFFFFF")
            self.assertEqual(restored["port_label_size"], 12.0)

            with self.assertRaises(ValueError):
                preset_from_dict("camera", dict(legacy, roi_color="not_a_color"))

    def test_camera_port_zoom_inset(self):
        from matplotlib.patches import ConnectionPatch
        from plotting.presets import preset_from_dict
        from plotting.styles import default_figure_style

        w = MainWindow([CameraTab])
        self.addCleanup(w.close)
        with tempfile.TemporaryDirectory() as folder:
            paths, _ = write_demo_files(folder)
            w.load(paths)
            wait_for(w.runner)
            tab = w.tabs["camera"]
            reads_before = w.engine.read_passes

            # Default: zoom enabled on Port 2, 30x30 px crop, 54% box, no title, for both Object Out & In
            self.assertTrue(tab.show_zoom.isChecked())
            self.assertEqual(tab.zoom_port.currentText(), "Port 2")
            self.assertEqual(tab.zoom_size.value(), 30)
            self.assertEqual(tab.zoom_box_size.value(), 54)
            for key in ("out", "in"):
                ax = tab.axes[key]
                zax = ax._ifm_zoom_axis
                self.assertIsNotNone(zax)
                self.assertIn(zax, ax.child_axes)
                self.assertTrue(zax.get_visible())
                x0, x1 = zax.get_xlim()
                y0, y1 = zax.get_ylim()
                self.assertAlmostEqual(x1 - x0, 30.0)
                self.assertAlmostEqual(y1 - y0, 30.0)
                self.assertEqual(zax.get_title(), "")
                self.assertEqual(len(zax.get_xticks()), 0)
                self.assertEqual(len(zax.get_yticks()), 0)
                self.assertTrue(any(isinstance(a, ConnectionPatch) for a in ax._ifm_zoom_artists))

            # Changing zoom port, crop size, and box size updates live without re-reading HDF5
            tab.panel.canvas.draw()
            w_before = tab.axes["out"]._ifm_zoom_axis.get_position().width
            tab.zoom_port.setCurrentIndex(4)   # Port 5
            tab.zoom_size.stepBy(2)            # 30 -> 34
            tab.zoom_box_size.stepBy(-5)       # 54 -> 44%
            self.assertEqual(w.engine.read_passes, reads_before)
            tab.panel.canvas.draw()
            zax_out = tab.axes["out"]._ifm_zoom_axis
            self.assertEqual(zax_out.get_title(), "")
            self.assertAlmostEqual(zax_out.get_xlim()[1] - zax_out.get_xlim()[0], 34.0)
            self.assertAlmostEqual(zax_out.get_ylim()[1] - zax_out.get_ylim()[0], 34.0)
            self.assertLess(zax_out.get_position().width, w_before)

            # Live bi-directional sync with FigureSettings including zoom box size & position
            dlg = tab.panel.settings()
            self.assertEqual(dlg.inputs["zoom_port"].value(), 5)
            self.assertEqual(dlg.inputs["zoom_size"].value(), 34)
            self.assertEqual(dlg.inputs["zoom_box_size"].value(), 44)
            self.assertEqual(dlg.inputs["zoom_position"].currentText(), "Bottom center")
            dlg.inputs["zoom_port"].setText("2")
            dlg.inputs["zoom_size"].setText("30")
            dlg.inputs["zoom_box_size"].setText("66")
            dlg.inputs["zoom_position"].setCurrentText("Bottom right")
            self.assertEqual(tab.zoom_port.currentText(), "Port 2")
            self.assertEqual(tab.zoom_size.value(), 30)
            self.assertEqual(tab.zoom_box_size.value(), 66)
            self.assertEqual(tab.panel.style["zoom_position"], "Bottom right")
            tab.panel.canvas.draw()
            self.assertGreater(tab.axes["out"]._ifm_zoom_axis.get_position().width, w_before)
            dlg.inputs["show_zoom"].setChecked(False)
            self.assertFalse(tab.show_zoom.isChecked())
            self.assertIsNone(tab.axes["out"]._ifm_zoom_axis)
            dlg.inputs["show_zoom"].setChecked(True)
            self.assertTrue(tab.show_zoom.isChecked())
            self.assertIsNotNone(tab.axes["out"]._ifm_zoom_axis)
            dlg.close()

            # Preset validation & fallback
            base = default_figure_style("camera")
            base.update(width_inches=11.0, height_inches=7.0, fit_to_window=True)
            for bad_patch in (
                {"zoom_port": 0},
                {"zoom_port": 7},
                {"zoom_size": 2},
                {"zoom_size": 300},
                {"zoom_box_size": 5},
                {"zoom_box_size": 95},
                {"zoom_position": "Invalid corner"},
            ):
                with self.assertRaises(ValueError):
                    preset_from_dict("camera", {**base, **bad_patch})

    def test_camera_color_scale_contrast_controls(self):
        from matplotlib.colors import LogNorm, Normalize
        from plotting.presets import preset_from_dict
        from plotting.styles import default_figure_style

        w = MainWindow([CameraTab])
        self.addCleanup(w.close)
        with tempfile.TemporaryDirectory() as folder:
            paths, _ = write_demo_files(folder)
            w.load(paths)
            wait_for(w.runner)
            tab = w.tabs["camera"]
            reads_before = w.engine.read_passes

            # Default: auto color limits
            self.assertEqual(tab.panel.style["clim"], [None, None])
            self.assertEqual(tab.cmin.text(), "")
            self.assertEqual(tab.cmax.text(), "")
            self.assertEqual(tab.cmin_slider.value(), 0)
            self.assertEqual(tab.cmax_slider.value(), 1000)

            # Switch to linear scale and play with contrast via boxes, arrows, and sliders
            tab.log1p.setChecked(False)
            self.assertFalse(tab.log.isChecked())
            self.assertFalse(tab.log1p.isChecked())

            # Set explicit linear min/max inside the data range -> updates main images, colorbars, and zoom insets live
            _, data_max = tab._clim_bounds()
            cmin_val = max(1, int(data_max * 0.1))
            cmax_val = max(cmin_val + 2, int(data_max * 0.6))
            tab.cmin.setText(str(cmin_val))
            tab.cmax.setText(str(cmax_val))
            self.assertEqual(w.engine.read_passes, reads_before)
            self.assertEqual(tab.panel.style["clim"], [float(cmin_val), float(cmax_val)])
            for key in ("out", "in"):
                ax = tab.axes[key]
                norm = ax.images[0].norm
                self.assertIsInstance(norm, Normalize)
                self.assertNotIsInstance(norm, LogNorm)
                self.assertEqual(norm.vmin, float(cmin_val))
                self.assertEqual(norm.vmax, float(cmax_val))
                zax = ax._ifm_zoom_axis
                self.assertIsNotNone(zax)
                self.assertEqual(zax.images[0].norm.vmin, float(cmin_val))
                self.assertEqual(zax.images[0].norm.vmax, float(cmax_val))
            self.assertGreater(tab.cmin_slider.value(), 0)
            self.assertLess(tab.cmax_slider.value(), 1000)

            # Arrow stepping works cleanly without re-reading HDF5
            before_step = tab.panel.style["clim"][1]
            tab.cmax.stepBy(3)
            self.assertGreater(tab.panel.style["clim"][1], before_step)
            self.assertEqual(tab.axes["out"].images[0].norm.vmax, tab.panel.style["clim"][1])
            self.assertEqual(w.engine.read_passes, reads_before)

            # Dragging sliders updates boxes and plot contrast live
            tab.cmax_slider.setValue(400)
            self.assertLess(tab.panel.style["clim"][1], data_max)
            self.assertEqual(tab.axes["out"].images[0].norm.vmax, tab.panel.style["clim"][1])
            tab.cmin_slider.setValue(100)
            self.assertGreater(tab.panel.style["clim"][0], 0.0)
            self.assertEqual(tab.axes["out"].images[0].norm.vmin, tab.panel.style["clim"][0])

            # High-dynamic-range linear image (like real detector data up to ~1e8):
            # slider maps log1p-spaced so mid-slider hits ~1e4 instead of 5e7
            import numpy as np

            hdr = np.zeros((256, 512), dtype=float)
            hdr[210, 55] = 8e7
            hdr[209, 115] = 5e3
            saved_images = tab.images
            tab.images = {"out": (saved_images["out"][0], (hdr, int(hdr.sum())))}
            mid_val = tab._slider_to_value(500)
            self.assertGreater(mid_val, 1000.0)
            self.assertLess(mid_val, 50000.0)
            self.assertAlmostEqual(tab._value_to_slider(mid_val), 500, delta=2)
            self.assertEqual(tab._slider_to_value(0), 0.0)
            self.assertEqual(tab._slider_to_value(1000), 8e7)
            tab.images = saved_images

            # Logarithmic count scale preserves raw-count clim and clamps vmin <= 0 safely
            tab.cmin.setText("0")
            tab.cmax.setText("15")
            tab.log.setChecked(True)
            self.assertEqual(tab.panel.style["clim"], [0.0, 15.0])
            log_norm = tab.axes["out"].images[0].norm
            self.assertIsInstance(log_norm, LogNorm)
            self.assertEqual(log_norm.vmin, 1.0)
            self.assertEqual(log_norm.vmax, 15.0)

            # Switching to log1p resets clim to Auto (different colorbar units)
            tab.log1p.setChecked(True)
            self.assertEqual(tab.panel.style["clim"], [None, None])
            self.assertEqual(tab.cmin.text(), "")
            self.assertEqual(tab.cmax.text(), "")

            # Live bi-directional sync with FigureSettings (including Revert & Auto button)
            dlg = tab.panel.settings()
            self.assertEqual(len(dlg.clim_fields), 2)
            dlg.clim_fields[0].setText("0.2")
            dlg.clim_fields[1].setText("1.5")
            self.assertEqual(tab.panel.style["clim"], [0.2, 1.5])
            self.assertEqual(tab.cmin.text(), "0.2")
            self.assertEqual(tab.cmax.text(), "1.5")
            self.assertEqual(tab.axes["out"].images[0].norm.vmin, 0.2)
            self.assertEqual(tab.axes["out"].images[0].norm.vmax, 1.5)

            # Invalid min >= max in FigureSettings shows warning and keeps last valid plot state
            dlg.clim_fields[0].setText("2.0")
            self.assertIn("minimum", dlg.feedback.text().lower())
            self.assertEqual(tab.panel.style["clim"], [0.2, 1.5])

            # Auto button resets both CameraTab and open FigureSettings live
            tab.clim_auto.click()
            self.assertEqual(tab.panel.style["clim"], [None, None])
            self.assertEqual(tab.cmin.text(), "")
            self.assertEqual(tab.cmax.text(), "")
            self.assertEqual(dlg.clim_fields[0].text(), "")
            self.assertEqual(dlg.clim_fields[1].text(), "")
            self.assertEqual(tab.cmin_slider.value(), 0)
            self.assertEqual(tab.cmax_slider.value(), 1000)
            dlg.close()

            # Preset validation and legacy fallback
            base = default_figure_style("camera")
            base.update(width_inches=11.0, height_inches=7.0, fit_to_window=True)
            restored, _, _ = preset_from_dict("camera", {**base, "clim": [5, 500]})
            self.assertEqual(restored["clim"], [5.0, 500.0])
            legacy = dict(base)
            legacy.pop("clim")
            restored_legacy, _, _ = preset_from_dict("camera", legacy)
            self.assertEqual(restored_legacy["clim"], [None, None])
            for bad_clim in ([10, 10], [20, 10], ["a", 10], [True, 10], [0]):
                with self.assertRaises(ValueError):
                    preset_from_dict("camera", {**base, "clim": bad_clim})
