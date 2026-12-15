"""Tests for CSV export functionality in wedge_scan_plot.py."""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def _create_synthetic_npz(path, positions, images, roi_counts=None):
    payload = {
        "positions": np.asarray(positions, dtype=float),
        "images": np.asarray(images, dtype=np.int32),
    }
    if roi_counts is not None:
        payload["roi_counts"] = np.asarray(roi_counts, dtype=float)
    np.savez(path, **payload)


def _run_suite_in_process():
    """Run all wedge_scan_plot CSV tests directly in the current process."""
    import wedge_scan_plot as wsp

    app = wsp.QtWidgets.QApplication.instance() or wsp.QtWidgets.QApplication([])

    class _InnerTests(unittest.TestCase):
        def setUp(self):
            self._tmp = tempfile.TemporaryDirectory()
            self.addCleanup(self._tmp.cleanup)
            self.tmp_dir = Path(self._tmp.name)

            # Build two synthetic scans with slightly different motor encoder positions
            # and different scan lengths, just like real ESRF scans.
            self.pos_abs = np.array([35.5001, 36.0002, 37.0003, 38.0004, 39.5005])
            self.pos_pre = np.array([35.5009, 36.0008, 37.0007, 38.0006])

            # Images shape (N, H=20, W=20):
            # Port 1 ROI [2, 6, 2, 6] (4x4 = 16 px)
            # Port 2 ROI [10, 14, 10, 14] (4x4 = 16 px)
            imgs_abs = np.zeros((len(self.pos_abs), 20, 20), dtype=np.int32)
            for i in range(len(self.pos_abs)):
                imgs_abs[i, 2:6, 2:6] = (i + 1) * 10   # sum = 160, 320, 480, 640, 800
                imgs_abs[i, 10:14, 10:14] = (i + 1) * 5  # sum = 80, 160, 240, 320, 400

            imgs_pre = np.zeros((len(self.pos_pre), 20, 20), dtype=np.int32)
            for i in range(len(self.pos_pre)):
                imgs_pre[i, 2:6, 2:6] = (i + 1) * 3    # sum = 48, 96, 144, 192
                imgs_pre[i, 10:14, 10:14] = (i + 1) * 2  # sum = 32, 64, 96, 128

            self.abs_npz = self.tmp_dir / "absent.npz"
            self.pre_npz = self.tmp_dir / "present.npz"
            _create_synthetic_npz(
                self.abs_npz,
                self.pos_abs,
                imgs_abs,
                roi_counts=[11.5, 22.5, 33.5, 44.5, 55.5],
            )
            _create_synthetic_npz(
                self.pre_npz,
                self.pos_pre,
                imgs_pre,
                roi_counts=[1.25, 2.25, 3.25, 4.25],
            )

        def _make_window(self):
            w = wsp.PortPlotStudio()
            self.addCleanup(w.close)
            w._updating_ui = True
            w.absent_edit.setText(str(self.abs_npz))
            w.present_edit.setText(str(self.pre_npz))
            w.ports = [
                {
                    "name": "Output port 1",
                    "roi": [2, 6, 2, 6],
                    "use_roi": True,
                    "visible": True,
                    "absent_file": "",
                    "present_file": "",
                },
                {
                    "name": "Output port 2",
                    "roi": [10, 14, 10, 14],
                    "use_roi": True,
                    "visible": True,
                    "absent_file": "",
                    "present_file": "",
                },
            ]
            w.auto_x_cb.setChecked(False)
            w.xmin_spin.setValue(35.5)
            w.xmax_spin.setValue(39.0)
            w._updating_ui = False
            w._refresh_port_list(select_index=0)
            w.redraw()
            return w

        def test_write_traces_csv_wide_and_long_unit(self):
            traces = [
                {
                    "port_name": "Port A, 1",
                    "series_label": "Object absent",
                    "positions": np.array([1.123456789, 2.5, 3.75]),
                    "counts": np.array([100.0, 25.5, -4.0]),
                },
                {
                    "port_name": "Port A, 1",
                    "series_label": "Object absent",
                    "positions": np.array([1.2, 2.4]),
                    "counts": np.array([9.0, 16.0]),
                },
                {
                    "port_name": "Port A, 1",
                    "series_label": "Object absent (2)",
                    "positions": np.array([5.0]),
                    "counts": np.array([4.0]),
                },
            ]

            # Wide with Poisson sigma + duplicate header collision check
            wide_path = self.tmp_dir / "wide.csv"
            n_rows = wsp.write_traces_csv(
                wide_path, traces, layout=wsp.CSV_LAYOUT_WIDE, include_err=True
            )
            self.assertEqual(n_rows, 3)
            with wide_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 4)
            header = rows[0]
            self.assertEqual(len(header), len(set(header)))  # all column names unique
            self.assertEqual(
                header,
                [
                    "Port A, 1 - Object absent - position",
                    "Port A, 1 - Object absent - counts",
                    "Port A, 1 - Object absent - poisson_sigma",
                    "Port A, 1 - Object absent (2) - position",
                    "Port A, 1 - Object absent (2) - counts",
                    "Port A, 1 - Object absent (2) - poisson_sigma",
                    "Port A, 1 - Object absent (2) (2) - position",
                    "Port A, 1 - Object absent (2) (2) - counts",
                    "Port A, 1 - Object absent (2) (2) - poisson_sigma",
                ],
            )
            # Row 0: integer counts formatted cleanly, float position exact
            self.assertEqual(rows[1][0], "1.123456789")
            self.assertEqual(rows[1][1], "100")
            self.assertAlmostEqual(float(rows[1][2]), 10.0)
            # Row 1: fractional count preserved, shorter trace 2 padded empty
            self.assertEqual(rows[2][1], "25.5")
            self.assertEqual(rows[2][6:], ["", "", ""])
            # Row 2: negative count clamps Poisson sigma to 0.0; shorter traces padded empty
            self.assertEqual(rows[3][1], "-4")
            self.assertEqual(float(rows[3][2]), 0.0)
            self.assertEqual(rows[3][3:], ["", "", "", "", "", ""])

            # Long without Poisson sigma
            long_path = self.tmp_dir / "long_no_err.csv"
            n_rows = wsp.write_traces_csv(
                long_path, traces[:2], layout=wsp.CSV_LAYOUT_LONG, include_err=False
            )
            self.assertEqual(n_rows, 5)
            with long_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0], ["port", "curve", "position", "counts"])
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[1], ["Port A, 1", "Object absent", "1.123456789", "100"])
            self.assertEqual(rows[5], ["Port A, 1", "Object absent", "2.4", "16"])

        def test_gui_export_current_wide_matches_plotted_lines(self):
            w = self._make_window()
            out_file = self.tmp_dir / "exported_no_ext"
            with patch.object(
                wsp.QtWidgets.QFileDialog,
                "getSaveFileName",
                return_value=(str(out_file), "CSV Files (*.csv)"),
            ):
                w.quick_csv_btn.click()

            expected_path = self.tmp_dir / "exported_no_ext.csv"
            self.assertTrue(expected_path.is_file())

            with expected_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))

            # 2 ports x 2 curves x 3 columns = 12 columns
            self.assertEqual(len(rows[0]), 12)
            # X range [35.5, 39.0] excludes 39.5005 from absent -> 4 points for both absent & present
            self.assertEqual(len(rows) - 1, 4)

            # Verify exact parity with the lines actually plotted in w.fig.axes
            plotted = []
            for ax in w.fig.axes:
                for line in ax.get_lines():
                    plotted.append((np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)))
            self.assertEqual(len(plotted), 4)

            for trace_idx, (xdata, ydata) in enumerate(plotted):
                col = trace_idx * 3
                csv_x = np.array([float(r[col]) for r in rows[1:]])
                csv_y = np.array([float(r[col + 1]) for r in rows[1:]])
                csv_e = np.array([float(r[col + 2]) for r in rows[1:]])
                np.testing.assert_allclose(csv_x, xdata, rtol=0, atol=0)
                np.testing.assert_allclose(csv_y, ydata, rtol=0, atol=0)
                np.testing.assert_allclose(csv_e, np.sqrt(ydata), rtol=1e-12, atol=0)

        def test_gui_single_port_long_roi_counts_and_hidden_curve(self):
            w = self._make_window()
            # Switch to Single Port (Selected) on port 2, disable use_roi, hide curve 1, Auto X
            w.ports[1]["use_roi"] = False
            w.port_list.setCurrentRow(1)
            w.view_mode_combo.setCurrentText("Single Port (Selected)")
            w.auto_x_cb.setChecked(True)
            w.c1["show"].setChecked(False)
            w.leg2_edit.setText("Sample In")
            w.csv_layout_combo.setCurrentText(wsp.CSV_LAYOUT_LONG)
            w.csv_include_err_cb.setChecked(True)

            out_file = self.tmp_dir / "single_long.csv"
            captured_default = {}

            def fake_save(parent, title, default_name, filt):
                captured_default["name"] = default_name
                return str(out_file), "CSV Files (*.csv)"

            with patch.object(wsp.QtWidgets.QFileDialog, "getSaveFileName", side_effect=fake_save):
                w._export_current_csv()

            self.assertEqual(captured_default["name"], "Output_port_2.csv")
            with out_file.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            # Only Curve 2 ("Sample In") with roi_counts [1.25, 2.25, 3.25, 4.25]
            self.assertEqual(len(rows), 4)
            self.assertEqual({r["port"] for r in rows}, {"Output port 2"})
            self.assertEqual({r["curve"] for r in rows}, {"Sample In"})
            np.testing.assert_allclose([float(r["position"]) for r in rows], self.pos_pre)
            np.testing.assert_allclose([float(r["counts"]) for r in rows], [1.25, 2.25, 3.25, 4.25])
            np.testing.assert_allclose(
                [float(r["poisson_sigma"]) for r in rows],
                [math.sqrt(v) for v in [1.25, 2.25, 3.25, 4.25]],
            )

        def test_gui_batch_export_deduplicates_and_skips_hidden_or_empty(self):
            w = self._make_window()
            # Give two visible ports the same name, add a hidden port, and an empty-file port
            w.ports[0]["name"] = "Shared Port"
            w.ports[1]["name"] = "Shared Port"
            w.ports.append({
                "name": "Hidden Port",
                "roi": [2, 6, 2, 6],
                "use_roi": True,
                "visible": False,
                "absent_file": "",
                "present_file": "",
            })
            w.ports.append({
                "name": "Empty Port",
                "roi": [2, 6, 2, 6],
                "use_roi": True,
                "visible": True,
                "absent_file": str(self.tmp_dir / "missing_a.npz"),
                "present_file": str(self.tmp_dir / "missing_b.npz"),
            })
            w._refresh_port_list(select_index=0)
            w.csv_layout_combo.setCurrentText(wsp.CSV_LAYOUT_WIDE)
            w.csv_include_err_cb.setChecked(False)

            batch_dir = self.tmp_dir / "batch_out"
            batch_dir.mkdir()
            info_calls = []

            with (
                patch.object(wsp.QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(batch_dir)),
                patch.object(wsp.QtWidgets.QMessageBox, "information", side_effect=lambda *a: info_calls.append(a)),
            ):
                w._export_all_csv()

            files = sorted(p.name for p in batch_dir.glob("*.csv"))
            self.assertEqual(files, ["Shared_Port.csv", "Shared_Port_2.csv"])
            self.assertEqual(len(info_calls), 1)
            self.assertIn("2 port CSV file(s)", info_calls[0][2])
            self.assertIn("1 port(s) had no data", info_calls[0][2])

            # Check port 1 vs port 2 counts differ as expected
            with (batch_dir / "Shared_Port.csv").open("r", newline="", encoding="utf-8") as f:
                r1 = list(csv.reader(f))
            with (batch_dir / "Shared_Port_2.csv").open("r", newline="", encoding="utf-8") as f:
                r2 = list(csv.reader(f))
            self.assertEqual(len(r1[0]), 4)  # 2 curves x (position, counts) without error
            self.assertEqual(r1[1][1], "160")
            self.assertEqual(r2[1][1], "80")

        def test_gui_warns_when_no_data_without_opening_dialog(self):
            w = self._make_window()
            w.c1["show"].setChecked(False)
            w.c2["show"].setChecked(False)

            warnings = []
            dialog_opened = []
            with (
                patch.object(wsp.QtWidgets.QMessageBox, "warning", side_effect=lambda *a: warnings.append(a)),
                patch.object(wsp.QtWidgets.QFileDialog, "getSaveFileName", side_effect=lambda *a: dialog_opened.append(a)),
            ):
                w._export_current_csv()

            self.assertEqual(len(warnings), 1)
            self.assertEqual(dialog_opened, [])

            warnings.clear()
            with (
                patch.object(wsp.QtWidgets.QMessageBox, "warning", side_effect=lambda *a: warnings.append(a)),
                patch.object(wsp.QtWidgets.QFileDialog, "getExistingDirectory", side_effect=lambda *a: dialog_opened.append(a)),
            ):
                w._export_all_csv()

            self.assertEqual(len(warnings), 1)
            self.assertEqual(dialog_opened, [])

        def test_gui_config_json_roundtrip_and_backwards_compat(self):
            w = self._make_window()
            w.csv_layout_combo.setCurrentText(wsp.CSV_LAYOUT_LONG)
            w.csv_include_err_cb.setChecked(False)

            cfg_path = self.tmp_dir / "style.json"
            with patch.object(
                wsp.QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(cfg_path), "JSON (*.json)")
            ):
                w._save_config_json()

            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["csv_layout"], wsp.CSV_LAYOUT_LONG)
            self.assertFalse(saved["csv_include_err"])

            # Reset widgets, then reload config
            w.csv_layout_combo.setCurrentText(wsp.CSV_LAYOUT_WIDE)
            w.csv_include_err_cb.setChecked(True)
            with patch.object(
                wsp.QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(cfg_path), "JSON (*.json)")
            ):
                w._load_config_json()
            self.assertEqual(w.csv_layout_combo.currentText(), wsp.CSV_LAYOUT_LONG)
            self.assertFalse(w.csv_include_err_cb.isChecked())

            # Legacy config without csv_* keys loads cleanly
            saved.pop("csv_layout")
            saved.pop("csv_include_err")
            legacy_path = self.tmp_dir / "legacy.json"
            legacy_path.write_text(json.dumps(saved), encoding="utf-8")
            with patch.object(
                wsp.QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(legacy_path), "JSON (*.json)")
            ):
                w._load_config_json()
            self.assertTrue(w.csv_include_err_cb.isChecked())

        def test_gui_handles_oserror_on_save(self):
            w = self._make_window()
            bad_path = self.tmp_dir / "nonexistent_dir" / "out.csv"
            crit = []
            with (
                patch.object(
                    wsp.QtWidgets.QFileDialog, "getSaveFileName", return_value=(str(bad_path), "CSV Files (*.csv)")
                ),
                patch.object(wsp.QtWidgets.QMessageBox, "critical", side_effect=lambda *a: crit.append(a)),
            ):
                w._export_current_csv()
            self.assertEqual(len(crit), 1)
            self.assertEqual(crit[0][1], "CSV Export Failed")

        def test_detector_image_rotation_and_roi_alignment(self):
            # Build a raw (N=2, H=512, W=256) archive recorded with rotate_image=True.
            # A pixel at (x=55, y=210) in the standard (256, 512) frame lives at raw
            # row=55, col=255-210=45 before un-rotating with np.rot90(..., k=1).
            raw = np.zeros((2, 512, 256), dtype=np.int32)
            raw[0, 53:57, 256 - 213:256 - 209] = 10   # 4x4 = 16 px -> sum 160
            raw[1, 53:57, 256 - 213:256 - 209] = 25   # 4x4 = 16 px -> sum 400

            rot_npz = self.tmp_dir / "rotated_scan.npz"
            np.savez(
                rot_npz,
                positions=np.array([1.0, 2.0]),
                images=raw,
                rotate_image=np.array(True),
                roi_x1=np.array(43),
                roi_x2=np.array(47),
                roi_y1=np.array(53),
                roi_y2=np.array(57),
            )
            cache = wsp.NpzCache()
            entry = cache.get(str(rot_npz))
            self.assertEqual(entry["images"].shape, (2, 256, 512))
            self.assertEqual(entry["saved_roi"], [53, 57, 209, 213])

            pos, cnt = cache.get_trace(str(rot_npz), use_roi=True, roi=[53, 57, 209, 213])
            np.testing.assert_allclose(pos, [1.0, 2.0])
            np.testing.assert_allclose(cnt, [160.0, 400.0])

            # Missing rotate_image on (N, 512, 256) also restores (N, 256, 512)
            no_flag_npz = self.tmp_dir / "rotated_no_flag.npz"
            np.savez(no_flag_npz, positions=np.array([1.0, 2.0]), images=raw)
            entry2 = cache.get(str(no_flag_npz))
            self.assertEqual(entry2["images"].shape, (2, 256, 512))
            _, cnt2 = cache.get_trace(str(no_flag_npz), use_roi=True, roi=[53, 57, 209, 213])
            np.testing.assert_allclose(cnt2, [160.0, 400.0])

            # Explicit rotate_image=False preserves (N, 256, 512) as-is
            unrot = np.zeros((2, 256, 512), dtype=np.int32)
            unrot[0, 209:213, 53:57] = 7
            unrot[1, 209:213, 53:57] = 9
            unrot_npz = self.tmp_dir / "unrotated.npz"
            np.savez(unrot_npz, positions=np.array([1.0, 2.0]), images=unrot, rotate_image=np.array(False))
            entry3 = cache.get(str(unrot_npz))
            self.assertEqual(entry3["images"].shape, (2, 256, 512))
            _, cnt3 = cache.get_trace(str(unrot_npz), use_roi=True, roi=[53, 57, 209, 213])
            np.testing.assert_allclose(cnt3, [112.0, 144.0])

        def test_default_ports_and_roi_picker_display(self):
            expected_rois = [
                [53, 57, 209, 213],
                [114, 118, 207, 211],
                [174, 178, 205, 209],
                [347, 351, 200, 204],
                [407, 411, 198, 202],
                [468, 472, 196, 200],
            ]
            # Fallback when file missing matches exact 6 ROIs
            fallback_ports = wsp.load_default_ports(self.tmp_dir / "does_not_exist.json")
            self.assertEqual([p["roi"] for p in fallback_ports], expected_rois)

            # Loading from a custom IFM ROI JSON file
            custom_json = self.tmp_dir / "custom_rois.json"
            custom_json.write_text(
                json.dumps({"rois": {"out": [[10, 20, 30, 40], [50, 60, 70, 80]]}}),
                encoding="utf-8",
            )
            loaded = wsp.load_default_ports(custom_json)
            self.assertEqual([p["roi"] for p in loaded], [[10, 20, 30, 40], [50, 60, 70, 80]])

            # Verify ROIPickerDialog matches main IFM display conventions & survives redraws
            img = np.zeros((256, 512), dtype=float)
            img[209:213, 53:57] = 500.0
            dlg = wsp.ROIPickerDialog(img, fallback_ports)
            self.addCleanup(dlg.close)
            dlg.canvas.draw()

            im = dlg.ax.images[0]
            self.assertEqual(im.origin, "lower")
            self.assertEqual(tuple(im.get_extent()), (-0.5, 511.5, -0.5, 255.5))
            self.assertIsInstance(im.norm, wsp.LogNorm)

            # Check first ROI box aligns to pixel edges (x1-0.5, y1-0.5)
            rect0 = dlg.ax.patches[0]
            self.assertEqual(rect0.get_xy(), (52.5, 208.5))
            self.assertEqual((rect0.get_width(), rect0.get_height()), (4, 4))

            # Multiple redraws (log toggle, cmap, remove/clear) stay stable
            pos0 = dlg.ax.get_position().bounds
            dlg.log_cb.setChecked(False)
            dlg.canvas.draw()
            self.assertNotIsInstance(dlg.ax.images[0].norm, wsp.LogNorm)
            dlg.log_cb.setChecked(True)
            dlg.cmap_combo.setCurrentText("plasma")
            dlg._remove_last()
            dlg.canvas.draw()
            self.assertEqual(dlg.ax.get_position().bounds, pos0)

            # Drag snapping matches half-open pixel edges (floor(min+0.5), ceil(max+0.5))
            class _Evt:
                def __init__(self, x, y):
                    self.xdata, self.ydata = x, y

            before = len(dlg.ports)
            dlg._on_select(_Evt(53.0, 209.0), _Evt(56.0, 212.0))
            self.assertEqual(len(dlg.ports), before + 1)
            self.assertEqual(dlg.ports[-1]["roi"], [53, 57, 209, 213])

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_InnerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    app.processEvents()
    return result


class WedgeScanCSVTests(unittest.TestCase):
    def test_wedge_scan_csv_export(self):
        if "PyQt6" in sys.modules:
            # Avoid mixing PyQt6 and PySide6 in the same Qt process during full discovery.
            root = Path(__file__).resolve().parents[1]
            env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "tests.test_wedge_scan_csv", "-v"],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        else:
            result = _run_suite_in_process()
            self.assertTrue(result.wasSuccessful())


if __name__ == "__main__":
    unittest.main()
