import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import h5py
import numpy as np
import ifm_parsed_analysis as reference
from core.models import Cuts, validate_rois
from data_io import hdf5_reader as reader
from data_io.roi_io import save_rois, load_rois

ROIS = tuple((4 * i, 4 * i + 4, 0, 4) for i in range(6))


class EventFile(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "SYNTHETIC.h5"
        self.columns = dict(
            x=[0, 3, 4, 5, 6, 24, 511, 23, 10, 0],
            y=[0, 3, 0, 0, 4, 1, 255, 3, 2, 0],
            toa_s=[0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            energy_keV=[18.0, 18.0, 30.0, 26.0, 26.0, 26.0, 26.0, 30.0, 31.0, np.nan],
            bad_energy_pixels=[0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        )
        self.write()

    def write(self, **attrs):
        with h5py.File(self.path, "w") as f:
            f.attrs.update(synthetic_demo=True, **attrs)
            p = f.create_group("photons")
            for k, v in self.columns.items():
                p[k] = v

    def chunks(self, cuts=Cuts(1.0, 6.0, 18.0, 30.0)):
        return list(reader.iter_selected_chunks(reader.read_metadata(self.path), cuts))


class ReaderTests(EventFile):
    def test_boundaries(self):
        with patch.object(reader, "READ_CHUNK", 2):
            pieces = self.chunks()
        self.assertEqual(len(pieces), 4)
        t, x, y = map(np.concatenate, zip(*pieces))
        np.testing.assert_array_equal(t, [1, 1, 3, 4, 5, 6])
        np.testing.assert_array_equal(x, [3, 4, 6, 24, 511, 23])
        np.testing.assert_array_equal(y, [3, 0, 4, 1, 255, 3])
        old = reference.read_metadata(self.path)
        self.assertEqual(vars(old), vars(reader.read_metadata(self.path)))
        for a, b in zip((t, x, y), next(reference.iter_selected_chunks(old, Cuts(1, 6, 18, 30)))):
            np.testing.assert_array_equal(a, b)

    def test_quality(self):
        self.assertEqual(len(self.chunks(Cuts(0, 8, 18, 30, False))[0][0]), 8)
        del self.columns["bad_energy_pixels"]
        self.write(format_version="1.9")
        self.assertFalse(reader.read_metadata(self.path).has_quality)
        self.assertEqual(len(self.chunks()[0][0]), 7)

    def test_invalid_metadata(self):
        for attrs in [
            dict(format_version="2.0"),
            dict(export_time_start_s=1),
            dict(export_time_end_s=np.nan),
            dict(export_time_end_s=-1),
        ]:
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                self.write(**attrs)
                self.chunks()
        for name in self.columns:
            original = self.columns[name]
            for bad in [original[:-1], [original]]:
                self.columns[name] = bad
                self.write()
                with self.assertRaises(ValueError):
                    reader.read_metadata(self.path)
            self.columns[name] = original
        with h5py.File(self.path, "w") as f:
            with self.assertRaises(ValueError):
                reader.read_metadata(self.path)
            f.create_group("photons")
            with self.assertRaises(ValueError):
                reader.read_metadata(self.path)

    def test_invalid_values(self):
        for name, value in [
            ("x", 512),
            ("x", -1),
            ("y", 256),
            ("x", 1.5),
            ("y", np.nan),
            ("toa_s", -1),
            ("toa_s", np.nan),
        ]:
            orig = self.columns[name][3]
            self.columns[name][3] = value
            self.write()
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.chunks()
            self.columns[name][3] = orig

    def test_unsampled_reversal_across_chunks(self):
        self.columns = {k: np.zeros(1000) for k in self.columns}
        self.columns["toa_s"] = np.arange(1000.0)
        self.columns["toa_s"][10] = 8
        self.write()
        meta = reader.read_metadata(self.path)
        with patch.object(reader, "READ_CHUNK", 10), self.assertRaisesRegex(ValueError, "Unsorted"):
            list(reader.iter_selected_chunks(meta, Cuts(0, 999, 18, 30)))

    def test_cuts(self):
        for cut in [
            Cuts(-1, 5, 18, 30),
            Cuts(1, 1, 18, 30),
            Cuts(0, 1, 30, 18),
            Cuts(1, 2, 18, np.inf),
        ]:
            with self.assertRaises(ValueError):
                self.chunks(cut)

    def test_roi_validation_and_json(self):
        path = self.path.with_suffix(".json")
        for shared in [True, False]:
            sets = {"out": list(ROIS), "in": list(ROIS) if shared else [None] * 6}
            save_rois(path, sets, shared)
            self.assertEqual(load_rois(path), (sets, shared))
        for bad in [
            None,
            (3, 5, 0, 4),
            (-1, 1, 0, 1),
            (0, 2, 0, 257),
            (0, 513, 0, 1),
            (0, 1.5, 0, 1),
        ]:
            with self.assertRaises(ValueError):
                validate_rois([bad, *ROIS[1:]])
        with self.assertRaises(ValueError):
            save_rois(path, sets, True)
