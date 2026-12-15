from unittest import TestCase
from tempfile import TemporaryDirectory
from pathlib import Path
import h5py
from tests.test_worker import app, wait_for
from core.models import (
    DEFAULT_ENERGY_RANGE,
    DEFAULT_FILES,
    DEFAULT_PORT_ROIS,
)
from data_io.roi_io import default_rois
from ui.main_window import MainWindow
from ui.tabs.camera import CameraTab
from data_io.demo import write_demo_files
from PyQt6.QtCore import QThread


class ShellTests(TestCase):
    def test_shell(self):
        with TemporaryDirectory() as directory:
            w = MainWindow([])
            w.show()
            paths, _ = write_demo_files(directory)
            w.load(paths)
            wait_for(w.runner)
            self.assertEqual(w.cuts("in").end_s, 8.0)
            self.assertTrue(w.banner.text())
            w.load(paths)
            w.energy[0].setText("20")
            wait_for(w.runner)
            self.assertIn("Discarded", w.status.text())
            self.assertTrue(w.actions[0].isEnabled())
            w.start(lambda cb: QThread.msleep(25), lambda _: self.fail("Delivered after close"))
            w.close()
            wait_for(w.runner)
            app.processEvents()
            self.assertFalse(w.isVisible())

    def test_defaults(self):
        self.assertEqual(
            DEFAULT_FILES["in"],
            "/mnt/data/eldar/Eldar_IFM/ifm_parsed_data/All_data/obj_in_parsed_13kev_32kev_r123.h5",
        )
        self.assertEqual(
            DEFAULT_FILES["out"],
            "/mnt/data/eldar/Eldar_IFM/ifm_parsed_data/All_data/obj_out_parsed_13kev_32kev_r123.h5",
        )
        expected_rois = [
            (53, 57, 209, 213),
            (114, 118, 207, 211),
            (174, 178, 205, 209),
            (347, 351, 200, 204),
            (407, 411, 198, 202),
            (468, 472, 196, 200),
        ]
        self.assertEqual(list(DEFAULT_PORT_ROIS), expected_rois)
        self.assertEqual(DEFAULT_ENERGY_RANGE, (13.0, 32.0))

        with TemporaryDirectory() as directory:
            fallback, shared = default_rois(Path(directory) / "missing.json")
            self.assertTrue(shared)
            self.assertEqual(fallback["out"], expected_rois)
            self.assertEqual(fallback["in"], expected_rois)

            w = MainWindow([CameraTab])
            self.addCleanup(w.close)
            self.assertEqual(w.session.rois["out"], expected_rois)
            self.assertEqual(w.session.rois["in"], expected_rois)
            self.assertEqual(w.energy_values(), (13.0, 32.0, True))
            tab = w.tabs["camera"]
            for row_idx, roi in enumerate(expected_rois):
                self.assertEqual([int(c.text()) for c in tab.cells[row_idx]], list(roi))

            # Missing default files return False gracefully without starting a job
            self.assertFalse(
                w.load_defaults(
                    {"out": str(Path(directory) / "no_out.h5"), "in": str(Path(directory) / "no_in.h5")}
                )
            )
            self.assertIsNone(w.runner.job)

            # Existing files load via load_defaults and full_energy_range reads exported bounds
            paths, _ = write_demo_files(directory)
            for p in paths.values():
                with h5py.File(p, "r+") as f:
                    f.attrs["export_energy_min_keV"] = 10.0
                    f.attrs["export_energy_max_keV"] = 40.0
            self.assertTrue(w.load_defaults(paths))
            wait_for(w.runner)
            self.assertEqual(set(w.session.datasets), {"out", "in"})
            w.full_energy_range()
            self.assertEqual(w.energy_values()[:2], (10.0, 40.0))
