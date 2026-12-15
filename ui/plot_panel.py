"""QtAgg navigation, scrolling and export, with no access to the analysis engine."""

from copy import deepcopy
from PyQt6.QtCore import Qt, pyqtSignal, QSignalBlocker
from PyQt6.QtWidgets import (
    QWidget,
    QScrollArea,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QMessageBox,
    QToolBar,
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from plotting.common import _refresh_figure_wrapping, save_figure, _bind_subplots_adjust
from plotting.styles import default_figure_style, LEGEND_LOCATIONS
from .widgets import button, combo, Number, note, save_path
from .figure_settings import FigureSettings


class Navigation(NavigationToolbar2QT):
    # Keep edits within the serializable style editor.
    toolitems = [item for item in NavigationToolbar2QT.toolitems if item[-1] != "edit_parameters"]

    def save_figure(self, *args):
        self.parent().save()


class PlotPanel(QWidget):
    changed = pyqtSignal()

    def __init__(self, kind, check_sources):
        super().__init__()
        self.kind = kind
        self.check_sources = check_sources
        self._settings_dialog = None
        self.style = default_figure_style(kind)
        self.initial_size = (11.0, 9.5 if kind == "timeline" else 7.0)
        self.figure = Figure(figsize=self.initial_size, dpi=100, facecolor="white")
        _bind_subplots_adjust(self.figure, self.style)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = Navigation(self.canvas, self)
        self.viewport = QScrollArea()
        self.viewport.setWidget(self.canvas)
        self.viewport.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box = QVBoxLayout(self)
        box.setContentsMargins(2, 2, 2, 2)
        box.addWidget(self.toolbar)
        controls = QToolBar()
        controls.addWidget(QLabel(" W × H (in) "))
        self.dims = []
        for label, v in zip(["Width", "Height"], self.initial_size):
            w = Number(label, v, 2, 40, step=0.5)
            w.setFixedWidth(78)
            w.returnPressed.connect(self.resize_manual)
            w.stepped.connect(lambda _: self.resize_manual(silent=True))
            controls.addWidget(w)
            self.dims.append(w)
        controls.addWidget(button("Resize", self.resize_manual))
        controls.addWidget(
            button("Fit to window", lambda: self.size_canvas(self.initial_size, True))
        )
        controls.addSeparator()
        controls.addWidget(QLabel(" Legend "))
        self.legend = combo(LEGEND_LOCATIONS, self.style["legend_loc"])
        self.legend.currentTextChanged.connect(self.set_legend)
        controls.addWidget(self.legend)
        controls.addWidget(button("Figure settings…", self.settings))
        box.addWidget(controls)
        box.addWidget(self.viewport, 1)
        row = QHBoxLayout()
        self.note = note("Calculate to view and export this figure.")
        row.addWidget(self.note, 1)
        self.export = button("Export PDF / SVG / PNG", self.save)
        row.addWidget(self.export)
        box.addLayout(row)
        self.canvas.mpl_connect("resize_event", lambda _: self.sync())
        self.size_canvas(self.initial_size, True)
        self.set_valid(False)

    def set_valid(self, valid, message=None):
        self.export.setEnabled(valid)
        self.toolbar._actions["save_figure"].setEnabled(valid)
        if message is not None:
            self.note.setText(message)

    def set_legend(self, text):
        self.style.update(legend_loc=text, legend_custom_loc=None)
        self.changed.emit()

    def settings(self):
        if self._settings_dialog is not None:
            self._settings_dialog.show()
            self._settings_dialog.raise_()
            self._settings_dialog.activateWindow()
            return self._settings_dialog
        dialog = FigureSettings(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._settings_dialog = dialog
        dialog.destroyed.connect(self._clear_settings_dialog)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _clear_settings_dialog(self, *_):
        self._settings_dialog = None

    def closeEvent(self, event):
        if self._settings_dialog is not None:
            self._settings_dialog.close()
        super().closeEvent(event)

    def settings_dict(self):
        w, h = map(float, self.figure.get_size_inches())
        return deepcopy(dict(self.style, width_inches=w, height_inches=h, fit_to_window=self.fit))

    def sync(self):
        # A Qt resize event rounds the viewport to whole pixels. Keep the
        # requested physical extent for vector export, even on a hidden tab.
        if not self.fit:
            self.figure.set_size_inches(*self.manual_size, forward=False)
        for widget, v in zip(self.dims, self.figure.get_size_inches()):
            widget.setText(f"{v:.5g}")
        _refresh_figure_wrapping(self.figure)

    def size_canvas(self, size, fit):
        self.manual_size = tuple(size)
        self.fit = fit
        if fit:
            scale = max(
                self.style.get(k, v) / v
                for k, v in [
                    ("title_size", 14),
                    ("label_size", 11),
                    ("xlabel_size", 11),
                    ("ylabel_size", 11),
                    ("tick_size", 9),
                    ("xtick_size", 9),
                    ("ytick_size", 9),
                    ("legend_size", 9.5),
                    ("text_size", 9.5),
                ]
            )
            self.canvas.setMinimumSize(
                round((920 if self.kind == "ifm" else 650) * scale),
                round(dict(camera=565, quantum=550, timeline=690, ifm=680)[self.kind] * scale),
            )
            self.canvas.setMaximumSize(16777215, 16777215)
            self.viewport.setWidgetResizable(True)
            self.viewport.horizontalScrollBar().setValue(0)
            self.viewport.verticalScrollBar().setValue(0)
        else:
            self.viewport.setWidgetResizable(False)
            self.canvas.setFixedSize(*(round(v * 100) for v in size))
            self.figure.set_size_inches(*size, forward=False)
        self.sync()
        self.canvas.draw_idle()

    def resize_manual(self, silent=False):
        try:
            self.apply(self.style, [w.value() for w in self.dims], False)
        except ValueError as e:
            if not silent:
                QMessageBox.warning(self, "Dimensions", str(e))

    def apply(self, style, size, fit):
        if not fit and not all(2 <= v <= 40 for v in size):
            raise ValueError("Use a width and height from 2 to 40 inches.")
        self.style = style
        self.figure._ifm_style = style
        with QSignalBlocker(self.legend):
            self.legend.setCurrentText(style["legend_loc"])
        self.size_canvas(size, fit)
        self.changed.emit()

    def save(self):
        if not self.export.isEnabled():
            return
        try:
            path = save_path(self, f"ifm_{self.kind}.pdf", "PDF (*.pdf);;SVG (*.svg);;PNG (*.png)")
            if path:
                self.check_sources()
                save_figure(self.figure, path)
                self.note.setText(f"Saved {path}")
        except Exception as e:
            QMessageBox.warning(self, "Figure export", str(e))
