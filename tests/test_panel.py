from unittest import TestCase
from pathlib import Path
from tempfile import TemporaryDirectory
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QAbstractSpinBox
from tests.test_worker import app
from ui.plot_panel import PlotPanel
from ui.figure_settings import FigureSettings
from ui.widgets import Number
from plotting.common import save_figure
from plotting.presets import preset_from_dict
from plotting.styles import default_figure_style
from plotting.quantum import draw_quantum
from plotting.timeline import draw_timelines
from plotting.camera import draw_camera
from core.models import Cuts
from data_io.demo import write_demo_files
from data_io.hdf5_reader import read_metadata
from analysis.engine import AnalysisEngine
from analysis.workflows import quantum, timeline
from core.session import Run, QuantumOptions


class PanelTests(TestCase):
    def test_settings(self):
        for kind in ("camera", "ifm", "timeline", "quantum"):
            p = PlotPanel(kind, lambda: None)
            p.resize(800, 500)
            p.show()
            app.processEvents()
            d = FigureSettings(p)
            d.title.setPlainText("Edited")
            d.fit.setChecked(False)
            d.dimensions[0].setText("18")
            d.dimensions[1].setText("12")
            p.apply(*d.read())
            app.processEvents()
            self.assertEqual(p.style["title"], "Edited")
            for bar in [p.viewport.horizontalScrollBar(), p.viewport.verticalScrollBar()]:
                self.assertGreater(bar.maximum(), 0)
            with TemporaryDirectory() as folder:
                path = Path(folder) / "plot.svg"
                save_figure(p.figure, path)
                self.assertIn('width="1296pt" height="864pt"', path.read_text())
            d.reset()
            self.assertEqual(d.read()[0]["title"], d.candidate["title"])
            d.close()
            p.close()

    def test_nonmodal_live_settings_arrows_and_separate_xy_fonts(self):
        p = PlotPanel("quantum", lambda: None)
        p.show()
        self.addCleanup(p.close)

        # Detached non-modal settings window (never parent-attached on GNOME)
        d = p.settings()
        self.assertIs(p.settings(), d)
        self.assertFalse(d.isModal())
        self.assertIsNone(d.parent())
        self.assertTrue(bool(d.windowFlags() & Qt.WindowType.Window))

        # Every numeric box has UpDownArrows
        for w in [
            *p.dims,
            *d.dimensions,
            *d.margins.values(),
            *d.limits["x"],
            *d.limits["y"],
            d.inputs["title_size"],
            d.inputs["xlabel_size"],
            d.inputs["ylabel_size"],
            d.inputs["xtick_size"],
            d.inputs["ytick_size"],
            d.inputs["single_line_width"],
            d.inputs["single_marker_size"],
        ]:
            self.assertIsInstance(w, QAbstractSpinBox)
            self.assertEqual(w.buttonSymbols(), QAbstractSpinBox.ButtonSymbols.UpDownArrows)

        # Live updates apply immediately without clicking Apply
        d.inputs["xlabel_size"].stepBy(4)   # 11.0 -> 13.0
        d.inputs["ylabel_size"].stepBy(-4)  # 11.0 -> 9.0
        d.inputs["xtick_size"].stepBy(6)    # 9.0 -> 12.0
        d.inputs["ytick_size"].stepBy(-2)   # 9.0 -> 8.0
        self.assertEqual(p.style["xlabel_size"], 13.0)
        self.assertEqual(p.style["ylabel_size"], 9.0)
        self.assertEqual(p.style["xtick_size"], 12.0)
        self.assertEqual(p.style["ytick_size"], 8.0)

        # Margin arrow step has no floating-point noise
        d.margins["left"].stepBy(1)  # 0.10 -> 0.11
        self.assertEqual(d.margins["left"].text(), "0.11")
        self.assertAlmostEqual(p.style["subplot_params"]["left"], 0.11)

        # Invalid intermediate edit updates inline feedback silently without crashing
        d.limits["y"][0].setText("5")
        d.limits["y"][1].setText("2")
        self.assertIn("Check y limits", d.feedback.text())
        d.limits["y"][1].setText("10")
        self.assertEqual(d.feedback.text(), "Changes apply live.")
        self.assertEqual(p.style["ylim"], [5.0, 10.0])

        # Revert restores original snapshot live
        d.revert()
        self.assertEqual(p.style["xlabel_size"], 11.0)
        self.assertEqual(p.style["ylabel_size"], 11.0)
        self.assertEqual(p.style["ylim"], [None, None])

        # Stepping a blank Auto limit box populates a numeric value
        d.limits["y"][0].stepBy(1)
        self.assertNotEqual(d.limits["y"][0].text(), "")

        # Closing panel closes and cleans up detached settings dialog
        p.close()
        app.processEvents()
        self.assertIsNone(p._settings_dialog)

    def test_separate_xy_font_sizes_rendered_and_legacy_preset(self):
        # Legacy preset without xlabel_size/ylabel_size/xtick_size/ytick_size inherits label_size/tick_size
        legacy = default_figure_style("quantum")
        legacy["label_size"] = 15.0
        legacy["tick_size"] = 12.0
        for k in ("xlabel_size", "ylabel_size", "xtick_size", "ytick_size"):
            legacy.pop(k)
        legacy.update(width_inches=11.0, height_inches=7.0, fit_to_window=True)
        restored, _, _ = preset_from_dict("quantum", legacy)
        self.assertEqual(restored["xlabel_size"], 15.0)
        self.assertEqual(restored["ylabel_size"], 15.0)
        self.assertEqual(restored["xtick_size"], 12.0)
        self.assertEqual(restored["ytick_size"], 12.0)

        # Render camera, quantum, and timeline with distinct X/Y label and tick sizes
        with TemporaryDirectory() as folder:
            paths, rois = write_demo_files(folder)
            eng = AnalysisEngine()
            runs = {
                k: Run(read_metadata(v), Cuts(0.0, 8.0, 18.0, 30.0), tuple(rois))
                for k, v in paths.items()
            }
            for kind, draw_fn in [
                (
                    "camera",
                    lambda fig, st: draw_camera(
                        fig,
                        {k: (r.cuts, eng.image(r.meta, r.cuts)) for k, r in runs.items()},
                        st,
                    )["in"],
                ),
                (
                    "quantum",
                    lambda fig, st: draw_quantum(
                        fig, quantum(eng, runs["out"], QuantumOptions()), style=st
                    ),
                ),
                (
                    "timeline",
                    lambda fig, st: draw_timelines(
                        fig, timeline(eng, runs, 2.0), style=st
                    ).ravel()[-1],
                ),
            ]:
                p = PlotPanel(kind, lambda: None)
                self.addCleanup(p.close)
                st = default_figure_style(kind)
                st.update(xlabel_size=17.0, ylabel_size=9.5, xtick_size=13.0, ytick_size=7.5)
                ax = draw_fn(p.figure, st)
                p.canvas.draw()
                self.assertEqual(ax.xaxis.label.get_fontsize(), 17.0)
                self.assertEqual(ax.yaxis.label.get_fontsize(), 9.5)
                self.assertEqual(ax.get_xticklabels()[0].get_fontsize(), 13.0)
                self.assertEqual(ax.get_yticklabels()[0].get_fontsize(), 7.5)

    def test_number_precision_and_bounds(self):
        n = Number("Precise", "8.000000000000002", 0.0, 100.0)
        self.assertEqual(n.text(), "8.000000000000002")
        self.assertEqual(n.value(), 8.000000000000002)
        n_int = Number("Port", 1, 1, 6, integer=True)
        n_int.stepBy(-1)
        self.assertEqual(n_int.value(), 1)  # clamped at low
        n_int.stepBy(10)
        self.assertEqual(n_int.value(), 6)  # clamped at high
