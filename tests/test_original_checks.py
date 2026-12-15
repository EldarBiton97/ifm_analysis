"""Original numerical checks with imports and chunk patch retargeted."""

import csv, json, math, tempfile, unittest
from pathlib import Path
import numpy as np
import h5py
from matplotlib.figure import Figure
from analysis import occupancy
from analysis.engine import AnalysisEngine
from core.models import Cuts, validate_rois
from data_io.hdf5_reader import read_metadata
from data_io.demo import write_demo_files
from analysis.ifm_efficiency import third_blade_model, calculate_ifm_efficiency
from analysis.loss_models import loss_model
from analysis.occupancy import sparse_window_histogram
from analysis.unfolding import measured_upper_bound, unfold_histogram, corrected_quantum_result
from plotting.styles import default_figure_style
from plotting.ifm import draw_ifm_table
from plotting.quantum import draw_quantum
from plotting.timeline import draw_timelines, normalize_visible_ports
from data_export.results import export_ifm_results, ifm_export_payload


def ifm_self_test():
    """Check the physical model, signed differences, scaling, and uncertainty."""
    model = third_blade_model()
    assert abs(model["transmission"] - 0.9238) < 2e-4
    assert third_blade_model(beta=0.0)["transmission"] == 1.0
    assert third_blade_model(thickness_mm=0.0)["transmission"] == 1.0
    np.testing.assert_allclose(
        third_blade_model(angle_deg=60.0)["optical_depth"],
        2 * third_blade_model(angle_deg=0.0)["optical_depth"],
    )
    # Independent analytic fixture: T3=0.8, I=2000, observed deficit=2000.
    thickness = (
        -math.log(0.8) * 10 / (model["mu_cm_inv"] / math.cos(math.radians(model["angle_deg"])))
    )
    known = third_blade_model(thickness_mm=thickness)
    co = np.array([7, 1000, 11, 13, 9000, 17])
    ci = np.array([19, 3000, 23, 29, 5000, 31])
    r = calculate_ifm_efficiency(co, ci, 100.0, 100.0, known)
    np.testing.assert_allclose(
        [r["n_ifm"], r["bomb_observed"], r["n_bomb"], r["eta_raw"], r["eta_corrected"]],
        [2000.0, 2000.0, 2500.0, 0.5, 4 / 9],
    )
    for normalization, scale in (("duration", 1.0), ("manual", 0.5)):
        scaled = calculate_ifm_efficiency(
            co * 2, ci, 200.0, 100.0, known, normalization=normalization, manual_scale=scale
        )
        np.testing.assert_allclose([scaled["alpha"], scaled["eta_corrected"]], [0.5, 4 / 9])
    raw = calculate_ifm_efficiency(co, ci, 200.0, 100.0, known, normalization="raw")
    assert raw["alpha"] == 1.0 and raw["warnings"]
    flat = calculate_ifm_efficiency(co, ci, 100.0, 100.0, third_blade_model(beta=0.0))
    assert flat["eta_raw"] == flat["eta_corrected"]
    other = ci.copy()
    other[[0, 2, 3, 5]] *= 100
    assert (
        calculate_ifm_efficiency(co, other, 100.0, 100.0, known)["eta_corrected"]
        == r["eta_corrected"]
    )
    assert (
        calculate_ifm_efficiency(co, ci, 100.0, 100.0, known, ifm_port=5, paired_port=2)["valid"]
        is False
    )
    empty = calculate_ifm_efficiency(np.zeros(6), np.zeros(6), 1.0, 1.0, known)
    assert empty["eta_corrected"] is None and not empty["valid"]
    no_deficit = ci.copy()
    no_deficit[4] = 7000
    assert calculate_ifm_efficiency(co, no_deficit, 1.0, 1.0, known)["eta_corrected"] == 1.0
    negative = ci.copy()
    negative[4] = 15000
    bad = calculate_ifm_efficiency(co, negative, 1.0, 1.0, known)
    assert bad["bomb_observed"] < 0 and bad["eta_corrected"] is None
    for kwargs in (
        dict(ifm_port=2, paired_port=2),
        dict(out_duration_s=0),
        dict(normalization="manual", manual_scale=-1),
    ):
        params = dict(
            out_counts=co, in_counts=ci, out_duration_s=100.0, in_duration_s=100.0, model=known
        )
        params.update(kwargs)
        try:
            calculate_ifm_efficiency(**params)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid IFM input accepted: {kwargs}")
    # Independent Poisson simulation checks the shared-count covariance.
    rng = np.random.default_rng(10987)
    samples = rng.poisson([1000.0, 9000.0, 3000.0, 5000.0], size=(150000, 4))
    signal = samples[:, 2] - samples[:, 0]
    deficit = samples[:, 0] + samples[:, 1] - samples[:, 2] - samples[:, 3]
    simulations = signal / (signal + deficit / 0.8)
    np.testing.assert_allclose(simulations.std(ddof=1), r["eta_corrected_sigma"], rtol=0.015)
    with tempfile.TemporaryDirectory(prefix="ifm_efficiency_check_") as directory:
        path = Path(directory) / "counts.csv"
        export_ifm_results(path, r)
        with open(path, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 6 and rows[1]["object_out_counts"] == "1000"
        with open(str(path) + ".settings.json", encoding="utf-8") as handle:
            saved = json.load(handle)
        assert saved["eta_corrected"] == r["eta_corrected"]
        report = Path(str(path) + ".calculation.txt").read_text(encoding="utf-8")
        assert "0.186" not in report or known["thickness_mm"] == 0.186
        assert "Cov(I,B)" in report and "2,500" in report
        figure = Figure(figsize=(11, 8))
        draw_ifm_table(figure, r)
        for ext in ("png", "pdf", "svg"):
            figure.savefig(Path(directory) / f"table.{ext}")
        export_ifm_results(path, bad)
        assert "not physically interpretable" in Path(str(path) + ".calculation.txt").read_text(
            encoding="utf-8"
        )
    print(
        "PASS: IFM counts, exposure scaling, third-blade transmission, signed edge cases, Poisson uncertainty and exports."
    )


def numerical_self_test():
    """Behavior checks: thinning inversion, bins, schema, selections, subplot omission, legend, and subplot tool."""
    import warnings
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.widgets import SubplotTool

    eta = 0.8
    # True distribution [0.7,0.2,0.1] -> binomially detected [0.744,0.192,0.064].
    inverted = unfold_histogram(np.array([744.0, 192.0, 64.0]), eta)
    np.testing.assert_allclose([inverted["single"], inverted["multi"]], [2 / 3, 1 / 3], atol=1e-13)
    identity = unfold_histogram(np.array([10, 7, 2, 1]), 1.0)
    np.testing.assert_allclose([identity["single"], identity["multi"]], [0.7, 0.3])
    empty_multi = unfold_histogram(np.array([1000, 7]), 0.82)
    assert empty_multi["multi"] == 0 and measured_upper_bound(np.array([1000, 7])) > 0
    nonphysical = unfold_histogram(np.array([0, 0, 100]), 0.8)
    assert nonphysical["bounded"] and nonphysical["raw_single"] < 0
    for mean in (0.0001, 0.1, 1.0, 5.0, 10.0):
        for efficiency in (0.6, 0.82, 0.99):
            detected_mean = mean * efficiency
            q = np.array(
                [math.exp(-detected_mean) * detected_mean**k / math.factorial(k) for k in range(80)]
            )
            corrected = unfold_histogram(q, efficiency)
            expected = mean * math.exp(-mean) / (-math.expm1(-mean))
            np.testing.assert_allclose(corrected["single"], expected, rtol=1e-9, atol=1e-12)
    model = loss_model()
    np.testing.assert_allclose(model["blade_transmission"], 0.938161, atol=2e-6)
    assert 0.996 < model["cdte_efficiency"] < 0.999
    assert 0.82 < model["eta"] < 0.83

    fixture = np.array([0.1, 0.2, 1.2, 2.2, 2.3, 2.4, 4.0])
    stats = sparse_window_histogram(fixture, 4.0, 1.0)
    np.testing.assert_array_equal(stats["counts"], [1, 1, 1, 1])
    assert stats["total_bins"] == 4 and stats["photons"] == 6
    # Force runs across chunk boundaries, then compare all offsets to dense bins.
    old_chunk = occupancy.READ_CHUNK
    occupancy.READ_CHUNK = 2
    try:
        rng = np.random.default_rng(17)
        for width in (0.13, 0.5, 1.0):
            for offset in (0.0, 0.25, 0.5, 0.75):
                t = np.sort(rng.uniform(0, 4, 81))
                sparse = sparse_window_histogram(t, 4.0, width, offset)
                origin = offset * width
                n = int(math.floor((4 - origin) / width))
                edges = origin + np.arange(n + 1) * width
                included = t[(t >= origin) & (t < edges[-1])]
                dense, _ = np.histogram(included, bins=edges)
                expected = np.bincount(dense)
                length = max(len(expected), len(sparse["counts"]))
                np.testing.assert_array_equal(
                    np.pad(expected, (0, length - len(expected))),
                    np.pad(sparse["counts"], (0, length - len(sparse["counts"]))),
                )
    finally:
        occupancy.READ_CHUNK = old_chunk

    with tempfile.TemporaryDirectory(prefix="ifm_analysis_check_") as folder:
        paths, rois = write_demo_files(folder)
        engine = AnalysisEngine()
        meta = read_metadata(paths["out"])
        cuts = Cuts(1.0, 5.0, 18.0, 30.0, True)
        image, number = engine.image(meta, cuts)
        selected = engine.selection(meta, cuts, tuple(rois))
        assert selected.eligible == number and selected.outside == 0
        assert image.sum() == number and selected.counts.sum() == len(selected.times_s)
        assert np.all(np.diff(selected.times_s) >= 0)
        with h5py.File(paths["out"], "r") as handle:
            t = handle["photons/toa_s"][:]
            e = handle["photons/energy_keV"][:]
        assert number == int(np.count_nonzero((t >= 1.0) & (t <= 5.0) & (e >= 18.0) & (e <= 30.0)))
        reads = engine.read_passes
        assert engine.selection(meta, cuts, tuple(rois)) is selected
        engine.image(meta, cuts)
        assert engine.read_passes == reads
        h = engine.quantum_histograms(selected, 1.5625, 1.0, 6, 2)
        passes = engine.histogram_passes
        q = corrected_quantum_result(h, model)
        assert np.allclose(q["single"] + q["multi"], 1.0)
        assert np.all(q["upper95"] > 0)
        assert engine.quantum_histograms(selected, 1.5625, 1.0, 6, 2) is h
        corrected_quantum_result(h, loss_model(other_transmission=0.98))
        assert engine.histogram_passes == passes
        inmeta = read_metadata(paths["in"])
        inside = engine.selection(inmeta, Cuts(2.0, 7.5, 18.0, 30.0), tuple(rois))
        joined = engine.timelines(selected, inside, 0.5)
        assert joined["join_s"] == 4.0 and joined["in_edges"][-1] == 5.5
        np.testing.assert_array_equal(joined["out_counts"].sum(axis=1), selected.counts)
        np.testing.assert_array_equal(joined["in_counts"].sum(axis=1), inside.counts)
        assert engine.timelines(selected, inside, 0.5) is joined
        q_style = default_figure_style("quantum")
        q_style["legend_size"] = 13.5
        q_style["text_size"] = 12.0
        q_style["legend_loc"] = "lower left"
        fig = Figure(figsize=(10, 6))
        FigureCanvasAgg(fig)
        axis = draw_quantum(fig, q, style=q_style)
        assert axis.get_xlim()[0] < axis.get_xlim()[1]
        assert axis.get_xlim()[0] < q["resolution_ns"] < axis.get_xlim()[1]
        assert abs(axis.get_legend().get_texts()[0].get_fontsize() - 13.5) < 1e-6
        assert abs(fig._ifm_footer_text.get_fontsize() - 12.0) < 1e-6
        # Verify SubplotTool and figure size changes on quantum plot
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tool_fig = Figure(figsize=(6, 3))
            FigureCanvasAgg(tool_fig)
            st = SubplotTool(fig, tool_fig)
            before_bounds = axis.get_position().bounds
            st.sliderleft.set_val(0.22)
            st.sliderright.set_val(0.84)
            assert axis.get_position().bounds != before_bounds
            assert not any("layout engine" in str(w.message) for w in caught)
        fig.savefig(str(Path(folder) / "quantum.png"))
        fig = Figure(figsize=(11, 9))
        FigureCanvasAgg(fig)
        axes = draw_timelines(fig, joined, True)
        assert len(axes.flat) == 6
        # Verify every single port and combinations (including Ports 3 and 6) map consistently
        for p_idx in range(6):
            mask = [i == p_idx for i in range(6)]
            norm_once = normalize_visible_ports(mask)
            norm_twice = normalize_visible_ports(norm_once)
            assert norm_once == [p_idx] and norm_twice == [p_idx]
            sub_axes = draw_timelines(fig, joined, False, visible_ports=norm_once)
            assert len(sub_axes.flat) == 1
            assert sub_axes.flat[0].get_title() == f"Port {p_idx + 1}"
        for mask, expected_titles in (
            ([False, False, True, False, False, True], ["Port 3", "Port 6"]),
            ([True, False, True, False, True, False], ["Port 1", "Port 3", "Port 5"]),
            ([False, True, False, False, True, False], ["Port 2", "Port 5"]),
            ([False, False, False, True, False, False], ["Port 4"]),
            ([False] * 6, []),
        ):
            t_style = default_figure_style("timeline")
            t_style["visible_ports"] = list(mask)
            t_style["legend_size"] = 14.0
            t_style["text_size"] = 11.5
            t_style["legend_loc"] = "outside top"
            active = normalize_visible_ports(style=t_style)
            sub_axes = draw_timelines(fig, joined, False, style=t_style, visible_ports=active)
            assert len(sub_axes.flat) == len(expected_titles)
            assert [ax.get_title() for ax in sub_axes.flat] == expected_titles
            if expected_titles:
                leg = sub_axes.flat[0].get_legend()
                assert leg is not None and abs(leg.get_texts()[0].get_fontsize() - 14.0) < 1e-6
        fig.savefig(str(Path(folder) / "timelines.png"))
        # Adjacent ROI edges are permitted; actual overlaps are rejected.
        validate_rois([(0, 2, 0, 2), (2, 4, 0, 2), None, None, None, None], complete=False)
        try:
            validate_rois([(0, 3, 0, 2), (2, 4, 0, 2), None, None, None, None], complete=False)
        except ValueError:
            pass
        else:
            raise AssertionError("Overlapping ROIs were accepted.")
    print(
        "PASS: HDF5 loading, cuts, ROI counts, sparse bins, loss unfolding, caches, subplot omission, legend controls, and subplot sizing."
    )
    ifm_self_test()


class OriginalChecks(unittest.TestCase):
    def test_original(self):
        numerical_self_test()
