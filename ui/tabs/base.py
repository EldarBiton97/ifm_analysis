"""Shared split view and controls for one analysis."""

from PyQt6.QtWidgets import QSplitter, QTabWidget
from ui.plot_panel import PlotPanel
from ui.widgets import Sidebar, button


class Tab(QSplitter):
    keys = ("out", "in")

    def __init__(self, window):
        super().__init__()
        self.host = window
        self.setChildrenCollapsible(False)
        self.sidebar = Sidebar()
        self.controls = self.sidebar.body
        self.addWidget(self.sidebar)
        self.panel = PlotPanel(self.kind, lambda: window.check_sources(self.keys))
        self.views = QTabWidget()
        self.views.addTab(self.panel, self.figure_title)
        self.addWidget(self.views)
        self.setStretchFactor(0, 0)
        self.setStretchFactor(1, 1)
        self.setSizes([390, 990])
        self.panel.changed.connect(self.render)

    def action(self, title, callback):
        b = button(title, callback)
        b.setProperty("primary", "true")
        self.controls.addWidget(b)
        self.host.actions.append(b)
        return b

    def render(self):
        raise NotImplementedError


class ResultTab(Tab):
    """Results are published only for the input revision that launched the task."""

    def __init__(self, window):
        super().__init__(window)
        self.result = None

    def finish_controls(self, label):
        self.calculate_button = self.action(label, self.calculate)
        self.csv = button(
            "Export CSV + settings" + (" + calculation" if self.kind == "ifm" else ""), self.export
        )
        self.csv.setEnabled(False)
        self.controls.addWidget(self.csv)
        self.host.runner.busy.connect(
            lambda busy: self.csv.setEnabled(not busy and self.result is not None)
        )
        self.controls.addStretch()
        self.invalidate()

    def edited(self):
        self.host.invalidate(only=self.kind)

    def invalidate(self, key=None):
        self.result = None
        self.csv.setEnabled(False)
        self.panel.set_valid(False, "Calculate to display results for the current inputs.")
        self.panel.figure.clear()
        self.panel.figure._ifm_active_legend = None
        self.panel.canvas.draw_idle()
        self.report.clear()
        self.clear_details()

    def clear_details(self):
        pass

    def calculate(self):
        try:
            work = self.prepare(self.host.runs(self.keys))
            self.host.start(work, self.completed, self.keys)
        except Exception as e:
            self.host.error(e)

    def completed(self, result):
        self.result = result
        self.csv.setEnabled(True)
        self.details()
        self.render()
        self.host.status.setText(self.title.replace("&&", "&") + " updated.")

    def details(self):
        pass

    def settings(self):
        return self.panel.settings_dict()

    def export(self):
        from data_export.results import export_bundle
        from ui.widgets import save_path

        try:
            path = save_path(self, self.filename, "CSV (*.csv)")
            if not path or self.result is None:
                return
            self.host.check_sources(self.keys)
            kind, result, settings = self.kind, self.result, self.settings()
            self.host.start(
                lambda progress: export_bundle(kind, path, result, settings, progress),
                lambda saved: self.host.status.setText(f"Saved {saved} and companion files."),
                self.keys,
            )
        except Exception as e:
            self.host.error(e)
