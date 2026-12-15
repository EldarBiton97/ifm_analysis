import csv, json, tempfile, unittest
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import ifm_parsed_analysis as reference
from tests import test_original_checks as studio
from tests.baseline import capture
from plotting.styles import default_figure_style
from plotting.camera import draw_camera, draw_overlays
from plotting.common import save_figure
from plotting.timeline import timeline_layout, draw_timelines
from data_export.results import export_quantum, export_timelines, export_ifm_results


class Outputs(unittest.TestCase):
    def test_frozen_snapshot(self):
        expected = json.loads((Path(__file__).parents[1] / "docs/baseline.json").read_text())
        self.assertEqual(capture(reference), expected)
        actual = capture(studio)
        for k in ["application", "version"]:
            actual["ifm"].pop(k)
            expected["ifm"].pop(k)
        self.assertEqual(actual, expected)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "output.csv"
        files, self.rois = studio.write_demo_files(tmp.name)
        self.engine = studio.AnalysisEngine()
        self.runs = {
            k: self.engine.selection(studio.read_metadata(v), studio.Cuts(1, 6, 18, 30), self.rois)
            for k, v in files.items()
        }
        self.out, self.inside = self.runs.values()
        self.joined = self.engine.timelines(self.out, self.inside, 2)
        self.joined = dict(self.joined, rois=dict.fromkeys(self.runs, self.rois))
        self.fig = Figure(figsize=(10, 7))
        FigureCanvasAgg(self.fig)

    def read(self):
        with open(self.path) as f:
            rows = list(csv.DictReader(f))
        return rows, json.loads(Path(str(self.path) + ".settings.json").read_text())

    def test_export(self):
        q = studio.corrected_quantum_result(
            self.engine.quantum_histograms(self.out, 1.5625, 1.0, 6, 2), studio.loss_model()
        )
        q["rois"] = self.rois
        export_quantum(self.path, q, default_figure_style("quantum"))
        rows, j = self.read()
        self.assertEqual(j["model"], q["model"])
        self.assertEqual(j["cuts"]["out"], vars(self.out.cuts))
        self.assertEqual(len(rows), 6)
        self.assertEqual(float(rows[-1]["raw_p_n1"]), q["raw_single"][-1])
        export_timelines(self.path, self.joined, dict(visible_ports=[False, True] * 3))
        rows, j = self.read()
        self.assertEqual(j["visible_ports"], [2, 4, 6])
        self.assertEqual(len(rows), 36)
        self.assertEqual(float(rows[-1]["joined_end_s"]), 10)
        self.assertEqual(
            sum(int(r["counts"]) for r in rows), self.out.counts.sum() + self.inside.counts.sum()
        )
        r = studio.calculate_ifm_efficiency(
            self.out.counts, self.inside.counts, 5.0, 5.0, studio.third_blade_model()
        )
        r.update(self.runs, rois=self.joined["rois"])
        export_ifm_results(self.path, r)
        other = self.path.with_name("original.csv")
        reference.export_ifm_results(other, r)
        for suffix in ["", ".calculation.txt"]:
            self.assertEqual(
                Path(str(other) + suffix).read_bytes(), Path(str(self.path) + suffix).read_bytes()
            )
        self.assertIn(
            "SYNTHETIC DEMONSTRATION", Path(str(self.path) + ".calculation.txt").read_text()
        )

    def test_layout(self):
        self.assertEqual(
            timeline_layout(dict(timeline_layout="Vertical"), [1, 4]), (2, 1, [(0, 0), (1, 0)])
        )
        st = default_figure_style("timeline")
        st.update(timeline_layout="Custom", visible_ports=[False, True, False, False, True, False])
        st["port_positions"][1] = [1, 4]
        st["port_positions"][4] = [3, 4]
        axes = draw_timelines(self.fig, self.joined, style=st)
        self.assertEqual([a.get_subplotspec().num1 for a in axes], [3, 11])
        st["port_positions"][4] = [1, 1]
        with self.assertRaises(ValueError):
            timeline_layout(st, [1, 4])

    def test_camera(self):
        style = default_figure_style("camera")
        style.update(show_time_range=False, lock_aspect=True)
        images = {k: (v.cuts, self.engine.image(v.meta, v.cuts)) for k, v in self.runs.items()}
        axes = draw_camera(self.fig, images, style)
        artists = draw_overlays(axes, self.joined["rois"], 0, style)
        self.assertEqual(len(artists), 24)
        self.assertEqual(axes["out"].get_aspect(), 1)
        self.assertEqual(axes["out"].get_title(), "Object Out: 18–30 keV")
        for ext in [".png", ".svg", ".pdf"]:
            target = self.path.with_suffix(ext)
            save_figure(self.fig, target)
            self.assertGreater(target.stat().st_size, 1000)

    def test_cancel_export_keeps_previous_files(self):
        from core.models import Cancelled
        from data_export.results import export_bundle

        self.path.write_text("previous")

        def stop(message):
            if message.startswith("Writing"):
                raise Cancelled()

        with self.assertRaises(Cancelled):
            export_bundle("timeline", self.path, self.joined, {}, stop)
        self.assertEqual(self.path.read_text(), "previous")
        self.assertFalse(Path(str(self.path) + ".settings.json").exists())

    def test_all_port_subsets(self):
        from itertools import product
        from plotting.timeline import normalize_visible_ports

        for flags in product([False, True], repeat=6):
            ports = normalize_visible_ports(flags)
            self.assertEqual(ports, [i for i, v in enumerate(flags) if v])
            for mode in ["Automatic", "Vertical", "Custom"]:
                style = default_figure_style("timeline")
                style["timeline_layout"] = mode
                rows, cols, cells = timeline_layout(style, ports)
                self.assertEqual(len(set(cells)), len(ports))
                self.assertTrue(all(0 <= r < rows and 0 <= c < cols for r, c in cells))

    def test_legacy_shading(self):
        q = studio.corrected_quantum_result(
            self.engine.quantum_histograms(self.out, 1.5625, 1.0, 24, 4), studio.loss_model()
        )
        a = studio.draw_quantum(self.fig, q, shade_high=2.0)
        b = reference.draw_quantum(Figure(), q, shade_high=100.0)
        np.testing.assert_array_equal(
            a.collections[0].get_paths()[0].vertices, b.collections[0].get_paths()[0].vertices
        )
