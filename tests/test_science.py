from unittest import TestCase
from unittest.mock import patch
import math
import os
import h5py
import numpy as np
import ifm_parsed_analysis as old
from core.models import Cuts
from data_io.hdf5_reader import read_metadata
from analysis.engine import AnalysisEngine
from analysis.occupancy import sparse_window_histogram
from analysis.unfolding import corrected_quantum_result, measured_upper_bound, unfold_histogram
from analysis.loss_models import loss_model
from analysis.ifm_efficiency import third_blade_model, calculate_ifm_efficiency
from tests.test_reader import EventFile, ROIS


class SelectionTests(EventFile):
    def setUp(self):
        super().setUp()
        self.e = AnalysisEngine()
        self.meta = read_metadata(self.path)
        self.cut = Cuts(0, 8, 18, 30)

    def test_known_pixels(self):
        im, n = self.e.image(self.meta, self.cut)
        self.assertEqual(n, 7)
        expected = np.zeros((256, 512), dtype=np.int64)
        for x, y in [(0, 0), (3, 3), (4, 0), (6, 4), (24, 1), (511, 255), (23, 3)]:
            expected[y, x] += 1
        np.testing.assert_array_equal(im, expected)
        s = self.e.selection(self.meta, self.cut, ROIS)
        np.testing.assert_array_equal(s.counts, [2, 1, 0, 0, 0, 1])
        self.assertEqual((s.eligible, s.outside), (7, 3))
        np.testing.assert_array_equal(s.times_s, [0, 1, 1, 6])

    def test_aperture(self):
        self.columns = dict(
            x=np.tile(np.arange(5), 5),
            y=np.repeat(np.arange(5), 5),
            toa_s=np.linspace(0, 8, 25),
            energy_keV=np.full(25, 26),
        )
        self.write()
        s = self.e.selection(read_metadata(self.path), self.cut, ROIS)
        self.assertEqual(s.counts[0], 16)
        self.assertEqual(s.outside, 5)

    def test_cache_limits_and_modified_source(self):
        for end in range(1, 9):
            c = Cuts(0, end, 18, 30)
            self.e.image(self.meta, c)
            a = self.e.selection(self.meta, c, ROIS)
            self.e.quantum_histograms(a, 1, 1, 3, 1)
            self.e.timelines(a, a, 0.5)
        self.assertEqual(
            list(
                map(
                    len,
                    (self.e.images, self.e.selections, self.e.quantum_cache, self.e.timeline_cache),
                )
            ),
            [4, 2, 2, 2],
        )
        os.utime(self.path, ns=(self.meta.mtime_ns, self.meta.mtime_ns + 1_000_000))
        for f, args in [
            (self.e.image, (self.meta, c)),
            (self.e.selection, (self.meta, c, ROIS)),
            (self.e.quantum_histograms, (a, 1, 1, 3, 1)),
            (self.e.timelines, (a, a, 0.5)),
        ]:
            with self.assertRaisesRegex(ValueError, "changed"):
                f(*args)

    def test_join(self):
        a = self.e.selection(self.meta, Cuts(0, 6, 18, 30), ROIS)
        b = self.e.selection(self.meta, Cuts(1, 6, 18, 30), ROIS)
        joined = self.e.timelines(a, b, 2)
        np.testing.assert_array_equal(joined["in_edges"] + joined["join_s"], [6, 8, 10, 11])
        for k, s in [("out", a), ("in", b)]:
            np.testing.assert_array_equal(joined[k + "_counts"].sum(axis=1), s.counts)
            self.assertEqual(joined[k + "_counts"][5, -1], 1)
        for width in (0, -1, 1e-9):
            with self.assertRaises(ValueError):
                self.e.timelines(a, b, width)

    def test_reference(self):
        legacy = old.AnalysisEngine()
        for cut in (self.cut, Cuts(1.0, 6.0, 18.0, 30.0, False)):
            a = self.e.selection(self.meta, cut, ROIS)
            b = legacy.selection(old.read_metadata(self.path), old.Cuts(**vars(cut)), ROIS)
            for field in ("counts", "times_s", "ports", "eligible", "outside"):
                np.testing.assert_equal(getattr(a, field), getattr(b, field))
            h = self.e.quantum_histograms(a, 1.5625, 1.0, 9, 3)
            h0 = legacy.quantum_histograms(b, 1.5625, 1.0, 9, 3)
            np.testing.assert_equal(h["histograms"], h0["histograms"])
            q = corrected_quantum_result(h, loss_model(), 0.01)
            q0 = old.corrected_quantum_result(h0, old.loss_model(), 0.01)
            for k in q.keys() - {"selection"}:
                np.testing.assert_equal(q[k], q0[k])


class StatisticsTests(TestCase):
    @patch("analysis.occupancy.READ_CHUNK", 2)
    def test_edges_and_runs(self):
        t = np.array(
            [0.0, 0.125, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.5, 0.75, 1.0, 1.125, 1.24, 1.25]
        )
        for w in [0.125, 0.25, 0.5]:
            for off in [0, 0.25, 0.5, 0.75]:
                h = sparse_window_histogram(t, 1.25, w, off)
                edges = np.arange(math.floor(1.25 / w - off) + 1) * w + w * off
                dense = np.array([sum((t >= lo) & (t < hi)) for lo, hi in zip(edges, edges[1:])])
                np.testing.assert_array_equal(h["counts"], np.bincount(dense, minlength=2))
                self.assertEqual(h["photons"], dense.sum())
        self.assertEqual(
            sparse_window_histogram(np.array([]), 10, 1e-9)["counts"][0], 10_000_000_000
        )

    def test_bounds(self):
        self.assertEqual(measured_upper_bound([1, 0]), 1.0)
        self.assertAlmostEqual(measured_upper_bound([100, 100]), 1 - 0.05**0.01)
        z = 1.6448536269514722
        u = measured_upper_bound([0, 80, 20])
        self.assertAlmostEqual((u - 0.2) ** 2 * 100, z * z * u * (1 - u))
        np.testing.assert_allclose(
            unfold_histogram([50, 80, 20], 1)["sigma"], math.sqrt(0.2 * 0.8 / 100)
        )
        self.assertTrue(math.isnan(unfold_histogram([10, 0], 0.8)["single"]))
        for eta in (0.5, 1.01):
            with self.assertRaises(ValueError):
                unfold_histogram([1, 2], eta)
        with self.assertRaises(ValueError):
            corrected_quantum_result({}, loss_model(), 0.2)

    def test_models(self):
        for kwargs in [
            dict(energy_keV=27),
            dict(beta=0),
            dict(other_transmission=0.5),
            dict(cdte_mm=-1),
        ]:
            with self.assertRaises(ValueError):
                loss_model(**kwargs)
        for kwargs in [
            dict(angle_deg=90),
            dict(thickness_mm=-1),
            dict(beta=np.nan),
            dict(energy_keV=0),
        ]:
            with self.assertRaises(ValueError):
                third_blade_model(**kwargs)
        for mode in ["duration", "raw", "manual"]:
            args = ([1, 20, 3, 4, 180, 6], [1, 30, 3, 4, 50, 6], 2.0, 1.0)
            r = calculate_ifm_efficiency(
                *args, third_blade_model(), normalization=mode, manual_scale=0.6
            )
            np.testing.assert_equal(
                r,
                old.calculate_ifm_efficiency(
                    *args, old.third_blade_model(), normalization=mode, manual_scale=0.6
                ),
            )

    def test_forward_thinning_nonpoisson(self):
        truth = np.array([0.5, 0.25, 0.1, 0.1, 0.05])
        for eta in [0.5001, 0.75, 1.0]:
            measured = [
                sum(
                    p * math.comb(n, m) * eta**m * (1 - eta) ** (n - m)
                    for n, p in enumerate(truth)
                    if n >= m
                )
                for m in range(len(truth))
            ]
            u = unfold_histogram(measured, eta)
            self.assertAlmostEqual(u["raw_single"], truth[1] / (1 - truth[0]), places=13)
            self.assertAlmostEqual(u["raw_multi"], truth[2:].sum() / (1 - truth[0]), places=13)

    def test_offsets_are_not_replicates(self):
        h = dict(counts=np.array([1000, 82, 18]), occupied=100)
        for k in [1, 4, 16]:
            q = corrected_quantum_result({"histograms": [[h] * k]}, dict(eta=1.0))
            sigma = math.sqrt(0.82 * 0.18 / 100.0)
            self.assertAlmostEqual(q["multi_lower"][0], 0.18 - 1.96 * sigma)
            self.assertAlmostEqual(q["multi_upper"][0], 0.18 + 1.96 * sigma)
            self.assertAlmostEqual(q["upper95"][0], measured_upper_bound(h["counts"]))

    def test_covariance_analytic(self):
        out = [2, 100, 3, 4, 900, 5]
        inside = [9, 150, 7, 6, 250, 10]
        r = calculate_ifm_efficiency(out, inside, 2, 1, third_blade_model())
        self.assertEqual(r["n_ifm"], 100)
        self.assertEqual(r["bomb_observed"], 100)
        for label, t in [("raw", 1.0), ("corrected", r["model"]["transmission"])]:
            denom = 100 + 100 / t
            di, db = 100 / t / denom**2, -100 / t / denom**2
            expected = di**2 * 175 + db**2 * 650 - 2 * di * db * 175
            self.assertAlmostEqual(r["eta_" + label + "_sigma"] ** 2, expected, places=14)

    def test_invalid_counts(self):
        for counts in [[1] * 5] + [[1] * 5 + [x] for x in (-1, 1.1, np.nan, np.inf)]:
            with self.assertRaises(ValueError):
                calculate_ifm_efficiency(counts, [1] * 6, 1.0, 1.0, third_blade_model())
