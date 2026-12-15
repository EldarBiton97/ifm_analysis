"""Conditional incident estimates and measured windows for Object Out."""

from functools import partial
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel
from PyQt6.QtCore import QSignalBlocker
from analysis.workflows import quantum
from core.session import QuantumOptions
from data_export.reports import quantum_report
from plotting.quantum import draw_quantum
from ui.widgets import fields, check, combo, note, Report, ResultTable
from .base import ResultTab


class QuantumTab(ResultTab):
    kind = "quantum"
    keys = ("out",)
    title = "Single-Photon Regime"
    figure_title = "Incident probabilities"
    filename = "ifm_single_photon.csv"

    def __init__(self, window):
        super().__init__(window)
        c = self.controls
        c.addWidget(
            note(
                "Object Out · union of all six ports. The detector limit is an assumed resolution."
            )
        )
        self.windows = fields(
            c,
            "Integration windows",
            [
                ("Resolution (ns)", 1.5625, 0.01, 1e6),
                ("Largest (ms)", 1.0, 0.000001, 1e6),
                ("Widths", 24, 2, 100, True),
                ("Offsets", 4, 1, 16, True),
            ],
            self.edited,
        )
        self.loss = fields(
            c,
            "Three blades and detector",
            [
                ("Energy (keV)", 26.5, 20.0, 26.7112),
                ("Si β (×10⁻⁹)", 1.58, 0.00001, 1000.0),
                ("Each blade (µm)", 150.0, 0.001, 1e5),
                ("CdTe (mm)", 1.0, 0.001, 100.0),
                ("Other transmission", 1.0, 0.0001, 1.0),
                ("Tolerance (percentage points)", 0.0, 0.0, 49.0),
            ],
            self.edited,
        )
        self.shade = check("Shade to interpolated P₁ = 0.99", True, self.render)
        self.band = check("Statistical band / efficiency envelope", False, self.render)
        c.addWidget(self.shade)
        self.interval = fields(
            c,
            "Shading",
            [("From (ns)", 1.5625, 0.000001, 1e15), ("Legacy To (ns)", 100.0, 0.000001, 1e15)],
            self.render,
        )
        c.addWidget(
            note("Legacy To is recorded only. The reference computes the upper edge automatically.")
        )
        c.addWidget(self.band)
        self.probabilities = ResultTable(
            [
                "Width (ns)",
                "Measured ≥2 | occupied",
                "Incident 1",
                "Incident ≥2",
                "Raw 1",
                "Raw ≥2",
                "Lower",
                "Upper",
                "Upper 95%",
                "Bounded offsets",
            ]
        )
        self.views.addTab(self.probabilities, "Probability values")
        self.build_measured()
        self.report = Report()
        self.views.addTab(self.report, "Loss model && details")
        self.finish_controls("Calculate corrected probabilities")

    def build_measured(self):
        page = QWidget()
        box = QVBoxLayout(page)
        row = QHBoxLayout()
        self.widths = combo([])
        self.offsets = combo([])
        for text, w in [("Width (ns)", self.widths), ("Offset", self.offsets)]:
            row.addWidget(QLabel(text))
            row.addWidget(w)
            w.currentIndexChanged.connect(self.measured)
        box.addLayout(row)
        self.summary = note("")
        box.addWidget(self.summary)
        self.hist = ResultTable(
            ["Detected m", "Windows Cₘ", "Cₘ / complete", "Cₘ / occupied (m ≥ 1)"]
        )
        box.addWidget(self.hist)
        self.views.addTab(page, "Measured multiplicity")

    def options(self):
        e, b, t, d, a, tol = [w.value() for w in self.loss]
        return QuantumOptions(*(w.value() for w in self.windows), e, b * 1e-9, t, d, a, tol / 100.0)

    def prepare(self, runs):
        return partial(quantum, self.host.engine, runs["out"], self.options())

    def clear_details(self):
        self.widths.clear()
        self.offsets.clear()
        self.probabilities.setRowCount(0)
        self.hist.setRowCount(0)
        self.summary.clear()

    def details(self):
        q = self.result
        self.report.setPlainText(quantum_report(q))
        keys = [
            "measured_multi",
            "single",
            "multi",
            "raw_single",
            "raw_multi",
            "multi_lower",
            "multi_upper",
            "upper95",
            "bounded",
        ]
        self.probabilities.populate(
            [
                [f"{width*1e9:.10g}", *[f"{q[k][i]:.10g}" for k in keys]]
                for i, width in enumerate(q["windows_s"])
            ]
        )
        with QSignalBlocker(self.widths), QSignalBlocker(self.offsets):
            self.widths.clear()
            self.offsets.clear()
            self.widths.addItems([f"{v*1e9:.10g}" for v in q["windows_s"]])
            self.offsets.addItems([f"{i}/{q['offsets']}" for i in range(q["offsets"])])
        self.measured()

    def measured(self):
        i, j = self.widths.currentIndex(), self.offsets.currentIndex()
        if self.result is None or min(i, j) < 0:
            return
        h = self.result["histograms"][i][j]
        n, occ, counts = h["total_bins"], h["occupied"], h["counts"]
        self.summary.setText(
            f"{n:,} complete · {counts[0]:,} empty · {occ:,} occupied · {counts[1]:,} single · {occ-counts[1]:,} multiple · {h['photons']:,} photons. Only populated multiplicities are listed."
        )
        self.hist.populate(
            [
                [
                    m,
                    int(counts[m]),
                    f"{counts[m]/n:.10g}",
                    f"{counts[m]/occ:.10g}" if m and occ else "—",
                ]
                for m in counts.nonzero()[0]
            ]
        )

    def settings(self):
        return dict(
            super().settings(),
            shade_ns=[w.value() for w in self.interval],
            shade=self.shade.isChecked(),
            band=self.band.isChecked(),
            shade_high_method="interpolated 0.99",
        )

    def render(self):
        if self.result is None:
            return
        try:
            opts = self.settings()
        except ValueError as e:
            self.panel.set_valid(False, str(e))
            return
        draw_quantum(
            self.panel.figure,
            self.result,
            *opts["shade_ns"],
            opts["shade"],
            opts["band"],
            self.panel.style,
        )
        self.panel.set_valid(
            True,
            "Incident probabilities conditional on an occupied window. Edit curves in Figure settings.",
        )
        self.panel.canvas.draw_idle()
