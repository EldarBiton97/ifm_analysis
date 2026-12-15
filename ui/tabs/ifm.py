"""Two-port comparison with measured counts and explicit substitutions."""

from functools import partial
from core.session import IFMOptions
from analysis.ifm_efficiency import IFM_NORMALIZATIONS
from analysis.workflows import ifm
from data_export.reports import ifm_efficiency_report
from plotting.ifm import draw_ifm_table
from ui.widgets import fields, combo, Report, note
from .base import ResultTab


class IFMTab(ResultTab):
    kind = "ifm"
    title = "Port Counts && IFM Efficiency"
    figure_title = "Paper table"
    filename = "ifm_efficiency_counts.csv"

    def __init__(self, window):
        super().__init__(window)
        c = self.controls
        self.ports = fields(
            c,
            "Efficiency ports",
            [("Dark", 2, 1, 6, True), ("Companion", 5, 1, 6, True)],
            self.edited,
        )
        self.mode = combo(IFM_NORMALIZATIONS)
        c.addWidget(self.mode)
        (self.scale,) = fields(
            c, "Exposure comparison", [("Manual Out factor", 1.0, 1e-12, 1e12)], self.edited
        )
        self.scale.setEnabled(False)
        self.mode.currentIndexChanged.connect(self.change_mode)
        c.addWidget(
            note(
                "Duration matching assumes stable incident flux. Manual scaling replaces duration matching."
            )
        )
        self.blade = fields(
            c,
            "Third Si blade only",
            [
                ("Energy (keV)", 26.5, 0.001, 1e6),
                ("Si β (×10⁻⁹)", 1.5829974, 0.0, 1e6),
                ("Thickness (mm)", 0.186, 0.0, 100.0),
                ("Angle from normal (°)", 4.279, 0.0, 89.999),
            ],
            self.edited,
        )
        c.addWidget(
            note(
                "Supply β at the chosen energy. Only the inferred deficit is divided by the third-blade transmission."
            )
        )
        self.report = Report()
        self.views.addTab(self.report, "Calculation details")
        self.finish_controls("Calculate counts and efficiency")

    def change_mode(self):
        self.scale.setEnabled(IFM_NORMALIZATIONS[self.mode.currentText()] == "manual")
        self.edited()

    def options(self):
        mode = IFM_NORMALIZATIONS[self.mode.currentText()]
        e, b, t, a = [w.value() for w in self.blade]
        return IFMOptions(
            *(w.value() for w in self.ports),
            mode,
            self.scale.value() if mode == "manual" else 1.0,
            e,
            b * 1e-9,
            t,
            a
        )

    def prepare(self, runs):
        return partial(ifm, self.host.engine, runs, self.options())

    def details(self):
        self.report.setPlainText(ifm_efficiency_report(self.result))

    def render(self):
        if self.result is None:
            return
        draw_ifm_table(self.panel.figure, self.result, self.panel.style)
        warnings = self.result["warnings"]
        self.panel.set_valid(
            True,
            (
                warnings[0] + " See Calculation details."
                if warnings
                else "Measured counts. Counting uncertainties are one standard deviation."
            ),
        )
        self.panel.canvas.draw_idle()
