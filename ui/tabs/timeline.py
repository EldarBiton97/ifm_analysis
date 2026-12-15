"""A display join of two independently binned acquisitions."""

from functools import partial
from PyQt6.QtCore import QSignalBlocker
from PyQt6.QtWidgets import QDialog, QGridLayout, QLabel, QSpinBox, QMessageBox, QHBoxLayout
from analysis.workflows import timeline
from data_export.reports import timeline_report
from plotting.timeline import timeline_layout, normalize_visible_ports, draw_timelines
from ui.widgets import fields, check, combo, button, note, Report
from .base import ResultTab


class Arrange(QDialog):
    def __init__(self, tab):
        super().__init__(tab)
        self.setWindowTitle("Arrange timeline subplots")
        self.tab = tab
        style = tab.panel.style
        grid = QGridLayout(self)
        self.mode = combo(["Automatic", "Vertical", "Custom"], style["timeline_layout"])
        grid.addWidget(self.mode, 0, 0, 1, 3)
        grid.addWidget(
            note(
                "Row 1 is at the top. Column 1 is on the left. Assign a unique cell to each port, including hidden ports."
            ),
            1,
            0,
            1,
            3,
        )
        self.positions = []
        self.visible = []
        for j, text in enumerate(["Show", "Row", "Column"]):
            grid.addWidget(QLabel(text), 2, j)
        for i, cell in enumerate(style["port_positions"]):
            self.positions.append([])
            flag = check(f"Port {i+1}", style["visible_ports"][i])
            self.visible.append(flag)
            grid.addWidget(flag, 3 + i, 0)
            for j, v in enumerate(cell, 1):
                spin = QSpinBox()
                spin.setRange(1, 6)
                spin.setValue(v)
                spin.valueChanged.connect(lambda _: self.mode.setCurrentText("Custom"))
                self.positions[i].append(spin)
                grid.addWidget(spin, i + 3, j)
        grid.addWidget(button("Apply", self.apply), 9, 1)
        grid.addWidget(button("Close", self.reject), 9, 2)

    def apply(self):
        style = dict(
            self.tab.panel.style,
            timeline_layout=self.mode.currentText(),
            visible_ports=[w.isChecked() for w in self.visible],
        )
        if style["timeline_layout"] == "Custom":
            style["port_positions"] = [[w.value() for w in cell] for cell in self.positions]
        try:
            timeline_layout(style, normalize_visible_ports(style=style))
        except ValueError as e:
            QMessageBox.warning(self, "Invalid positions", str(e))
            return
        self.tab.panel.style.update(style)
        self.tab.render()


class TimelineTab(ResultTab):
    kind = "timeline"
    title = "Six Port Timelines"
    figure_title = "Joined display"
    filename = "ifm_port_counts.csv"

    def __init__(self, window):
        super().__init__(window)
        c = self.controls
        c.addWidget(
            note(
                "Separate acquisitions. The dashed line marks the display join. Counts have no flux rescaling."
            )
        )
        (self.bin,) = fields(
            c, "Acquisition bins", [("Bin width (s)", 1.0, 1e-9, 1e9)], self.edited
        )
        self.flags = []
        grid = QGridLayout()
        for i in range(6):
            flag = check(f"Port {i+1}", True, self.toggle)
            grid.addWidget(flag, i // 3, i % 3)
            self.flags.append(flag)
        c.addLayout(grid)
        row = QHBoxLayout()
        for label, on in [("Show all", True), ("Omit all", False)]:
            row.addWidget(button(label, lambda value=on: self.visibility([value] * 6)))
        c.addLayout(row)
        c.addWidget(button("Arrange subplots…", self.arrange))
        c.addWidget(button("Stack ports 2 and 5", self.stack))
        self.errors = check("Show √N counting errors", False, self.render)
        c.addWidget(self.errors)
        self.report = Report()
        self.views.addTab(self.report, "Counts && rates")
        self.finish_controls("Calculate six timelines")

    def prepare(self, runs):
        return partial(timeline, self.host.engine, runs, self.bin.value())

    def arrange(self):
        dialog = Arrange(self)
        dialog.exec()
        dialog.deleteLater()

    def stack(self):
        self.panel.style["timeline_layout"] = "Vertical"
        self.visibility([False, True, False, False, True, False])

    def toggle(self):
        self.visibility([w.isChecked() for w in self.flags])

    def visibility(self, mask):
        self.panel.style["visible_ports"] = mask
        self.render()

    def settings(self):
        return dict(super().settings(), error_bars=self.errors.isChecked())

    def render(self):
        s = self.panel.style
        for w, flag in zip(self.flags, s["visible_ports"]):
            with QSignalBlocker(w):
                w.setChecked(flag)
        if self.result is None:
            return
        draw_timelines(self.panel.figure, self.result, self.errors.isChecked(), s)
        self.report.setPlainText(timeline_report(self.result, normalize_visible_ports(style=s)))
        self.panel.set_valid(True, "Object Out first, then Object In. CSV includes all six ports.")
        self.panel.canvas.draw_idle()
