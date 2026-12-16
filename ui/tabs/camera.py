"""Camera images and shared or independent six-aperture editor."""

import math
from PyQt6.QtCore import Qt, QSignalBlocker
from PyQt6.QtWidgets import QGridLayout, QLabel, QHBoxLayout, QFileDialog, QSlider
from matplotlib.widgets import RectangleSelector
from core.models import WIDTH, HEIGHT, validate_rois
from data_io.roi_io import save_rois, load_rois
from plotting.camera import camera_data_range, draw_camera, draw_overlays, update_camera_clim
from plotting.styles import CAMERA_COLORMAPS
from ui.widgets import button, combo, check, note, Number, Report, save_path
from .base import Tab

CLIM_SLIDER_STEPS = 1000


def _format_clim(value):
    if value is None:
        return ""
    val = float(value)
    if val == 0.0:
        return "0"
    if abs(val) >= 1.0 and val == round(val) and abs(val) < 1e12:
        return str(int(round(val)))
    return format(val, ".12g")


def _clim_step(current, direction=1, log1p=False):
    if current is None or current == 0:
        return 0.1 if log1p else 1.0
    mag = abs(float(current))
    if direction < 0:
        mag *= 0.999999
    if mag <= 0:
        return 0.1 if log1p else 1.0
    exp = math.floor(math.log10(mag))
    return float(10 ** max(-1 if log1p else 0, exp - 1))


def rectangle(press, release, fixed=None):
    """Include every pixel touched by the drag, snapping at pixel edges."""
    x0 = max(0, math.floor(min(press.xdata, release.xdata) + 0.5))
    y0 = max(0, math.floor(min(press.ydata, release.ydata) + 0.5))
    if fixed:
        return x0, x0 + fixed[0], y0, y0 + fixed[1]
    return (
        x0,
        min(WIDTH, math.ceil(max(press.xdata, release.xdata) + 0.5)),
        y0,
        min(HEIGHT, math.ceil(max(press.ydata, release.ydata) + 0.5)),
    )


class CameraTab(Tab):
    kind = "camera"
    title = "Camera && Port ROIs"
    figure_title = "Detector images"

    def __init__(self, window):
        super().__init__(window)
        self.images = {}
        self.selectors = []
        self.artists = []
        c = self.controls
        c.addWidget(
            note(
                "Select a port and drag on either image with pan and zoom off. Minima included, maxima excluded."
            )
        )
        self.active = combo([f"Port {i}" for i in range(1, 7)])
        self.active.currentIndexChanged.connect(self.overlays)
        self.edit = combo(["Object Out", "Object In"])
        self.edit.currentIndexChanged.connect(self.fill)
        row = QHBoxLayout()
        row.addWidget(self.active)
        row.addWidget(self.edit)
        c.addLayout(row)
        self.shared = check(
            "Share ROIs across measurements",
            getattr(window, "default_shared_rois", True),
            self.toggle,
        )
        c.addWidget(self.shared)
        row = QHBoxLayout()
        self.fixed = check("Fixed drag W × H (px)")
        self.fixed.setToolTip(
            "Anchor at the lower left of the drag. Manual entries always use all four coordinates."
        )
        row.addWidget(self.fixed)
        self.dimensions = [Number("Width", 4, 1, WIDTH, True), Number("Height", 4, 1, HEIGHT, True)]
        for w in self.dimensions:
            row.addWidget(w)
        c.addLayout(row)
        grid = QGridLayout()
        c.addLayout(grid)
        for col, name in enumerate(["Port", "x min", "x max", "y min", "y max"]):
            grid.addWidget(QLabel(name), 0, col)
        roi_names = ["x min", "x max", "y min", "y max"]
        self.cells = []
        for i in range(6):
            self.cells.append([])
            grid.addWidget(QLabel(str(i + 1)), i + 1, 0)
            for j in range(4):
                w = Number(
                    f"Port {i+1} {roi_names[j]}",
                    "",
                    0,
                    WIDTH if j < 2 else HEIGHT,
                    integer=True,
                    step=1,
                    allow_blank=True,
                )
                w.setMinimumWidth(62)
                w.textChanged.connect(lambda _, index=i: self.edited(index))
                grid.addWidget(w, i + 1, j + 1)
                self.cells[i].append(w)
        self.feedback = note("Define all six non-overlapping ports.")
        c.addWidget(self.feedback)
        row = QHBoxLayout()
        for name, fn in [
            ("Clear port", self.clear),
            ("Save ROIs", self.save),
            ("Load ROIs", self.load),
        ]:
            row.addWidget(button(name, fn))
        c.addLayout(row)
        default_log1p = bool(self.panel.style.get("log1p_scale", True))
        self.log = check("Logarithmic count scale", not default_log1p, self.set_log)
        self.log1p = check("log\u2081\u2080(counts + 1) scale", default_log1p, self.set_log1p)
        self.aspect = check(
            "Square pixels (2∶1 sensor)",
            bool(self.panel.style.get("lock_aspect", True)),
            self.set_aspect,
        )
        self.show_rois = check("Show ROI boxes", True, self.set_show_rois)
        self.show_numbers = check("Show port numbers", True, self.set_show_numbers)
        c.addWidget(self.log)
        c.addWidget(self.log1p)
        c.addWidget(self.aspect)
        overlay_row = QHBoxLayout()
        overlay_row.addWidget(self.show_rois)
        overlay_row.addWidget(self.show_numbers)
        c.addLayout(overlay_row)
        cmap_row = QHBoxLayout()
        cmap_row.addWidget(QLabel("Colormap"))
        self.cmap = combo(CAMERA_COLORMAPS, self.panel.style.get("cmap", "hot"))
        self.cmap.currentTextChanged.connect(self.set_cmap)
        cmap_row.addWidget(self.cmap, 1)
        c.addLayout(cmap_row)
        clim = self.panel.style.get("clim", [None, None])
        clim_row = QHBoxLayout()
        clim_row.addWidget(QLabel("Color"))
        self.cmin = Number(
            "Color min",
            _format_clim(clim[0]),
            0.0,
            1e15,
            changed=self.set_clim,
            step=lambda cur, d=1: _clim_step(cur, d, self.log1p.isChecked()),
            allow_blank=True,
            seed=lambda: (self._clim_bounds()[0], None),
        )
        self.cmin.setMinimumWidth(72)
        self.cmin.lineEdit().setPlaceholderText("Auto")
        self.cmax = Number(
            "Color max",
            _format_clim(clim[1]),
            0.0,
            1e15,
            changed=self.set_clim,
            step=lambda cur, d=1: _clim_step(cur, d, self.log1p.isChecked()),
            allow_blank=True,
            seed=lambda: (self._clim_bounds()[1], None),
        )
        self.cmax.setMinimumWidth(72)
        self.cmax.lineEdit().setPlaceholderText("Auto")
        self.clim_auto = button("Auto", self.reset_clim)
        self.clim_auto.setToolTip("Reset color map min and max to automatic range")
        clim_row.addWidget(self.cmin, 1)
        clim_row.addWidget(QLabel("–"))
        clim_row.addWidget(self.cmax, 1)
        clim_row.addWidget(self.clim_auto)
        c.addLayout(clim_row)
        slider_grid = QGridLayout()
        self.cmin_slider = QSlider(Qt.Orientation.Horizontal)
        self.cmin_slider.setRange(0, CLIM_SLIDER_STEPS)
        self.cmin_slider.setValue(0)
        self.cmin_slider.setToolTip("Drag to adjust minimum color scale (contrast floor)")
        self.cmin_slider.valueChanged.connect(lambda pos: self._on_clim_slider(0, pos))
        self.cmax_slider = QSlider(Qt.Orientation.Horizontal)
        self.cmax_slider.setRange(0, CLIM_SLIDER_STEPS)
        self.cmax_slider.setValue(CLIM_SLIDER_STEPS)
        self.cmax_slider.setToolTip("Drag to adjust maximum color scale (contrast ceiling)")
        self.cmax_slider.valueChanged.connect(lambda pos: self._on_clim_slider(1, pos))
        slider_grid.addWidget(QLabel("Min"), 0, 0)
        slider_grid.addWidget(self.cmin_slider, 0, 1)
        slider_grid.addWidget(QLabel("Max"), 1, 0)
        slider_grid.addWidget(self.cmax_slider, 1, 1)
        c.addLayout(slider_grid)
        zoom_row = QHBoxLayout()
        self.show_zoom = check(
            "Port zoom", bool(self.panel.style.get("show_zoom", True)), self.set_show_zoom
        )
        self.zoom_port = combo(
            [f"Port {i}" for i in range(1, 7)],
            f"Port {int(self.panel.style.get('zoom_port', 2))}",
        )
        self.zoom_port.currentIndexChanged.connect(self.set_zoom_port)
        zoom_row.addWidget(self.show_zoom)
        zoom_row.addWidget(self.zoom_port, 1)
        c.addLayout(zoom_row)
        zoom_dims = QHBoxLayout()
        self.zoom_size = Number(
            "Zoom crop (px)",
            int(self.panel.style.get("zoom_size", 30)),
            8,
            HEIGHT,
            integer=True,
            changed=self.set_zoom_size,
            step=2,
        )
        self.zoom_size.setMinimumWidth(68)
        self.zoom_box_size = Number(
            "Zoom box size (%)",
            int(self.panel.style.get("zoom_box_size", 54)),
            15,
            85,
            integer=True,
            changed=self.set_zoom_box_size,
            step=2,
        )
        self.zoom_box_size.setMinimumWidth(68)
        zoom_dims.addWidget(QLabel("Crop"))
        zoom_dims.addWidget(self.zoom_size)
        zoom_dims.addWidget(QLabel("px   Box"))
        zoom_dims.addWidget(self.zoom_box_size)
        zoom_dims.addWidget(QLabel("%"))
        c.addLayout(zoom_dims)
        self.action("Update camera images", self.calculate)
        self.summary = Report()
        c.addWidget(self.summary)
        self.fill()
        self.render()

    @property
    def key(self):
        return self.keys[self.edit.currentIndex()]

    @property
    def rois(self):
        return self.host.session.rois

    def fill(self):
        for row, roi in zip(self.cells, self.rois[self.key]):
            for i, w in enumerate(row):
                with QSignalBlocker(w):
                    w.setText("" if roi is None else str(roi[i]))

    def replace(self, key, port, roi):
        proposed = list(self.rois[key])
        proposed[port] = roi
        validate_rois(proposed, complete=False)
        self.rois[key] = proposed
        self.toggle(self.shared.isChecked(), key)
        self.feedback.setText(
            f"Port {port+1}   {roi}" if roi else "Complete all four coordinates for this port."
        )

    def toggle(self, shared, key=None):
        key = key or self.key
        if shared:
            for run in self.keys:
                self.rois[run] = list(self.rois[key])
        self.host.invalidate(None if shared else key, geometry=True)
        self.overlays()

    def edited(self, port):
        texts = [w.text().strip() for w in self.cells[port]]
        try:
            self.replace(self.key, port, tuple(map(int, texts)) if all(texts) else None)
        except ValueError as e:
            self.replace(self.key, port, None)
            self.feedback.setText(str(e))

    def clear(self):
        self.replace(self.key, self.active.currentIndex(), None)
        self.fill()

    def drawn(self, key, press, release):
        if (
            self.panel.toolbar.mode
            or self.host.runner.job
            or None in (press.xdata, press.ydata, release.xdata, release.ydata)
        ):
            return
        try:
            size = [w.value() for w in self.dimensions] if self.fixed.isChecked() else None
            self.replace(key, self.active.currentIndex(), rectangle(press, release, size))
            self.edit.setCurrentIndex(self.keys.index(key))
            self.fill()
        except ValueError as e:
            self.feedback.setText(str(e))

    def save(self):
        path = save_path(self, "ifm_port_rois.json", "JSON (*.json)")
        if path:
            try:
                save_rois(path, self.rois, self.shared.isChecked())
                self.feedback.setText("Saved ROI definitions.")
            except Exception as e:
                self.host.error(e)

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load port ROIs", "", "JSON (*.json)")
        if path:
            try:
                self.set_rois(*load_rois(path))
            except Exception as e:
                self.host.error(e)

    def set_rois(self, rois, shared):
        self.host.session.rois = rois
        with QSignalBlocker(self.shared):
            self.shared.setChecked(shared)
        self.fill()
        self.overlays()
        self.feedback.setText("ROI definitions loaded.")
        self.host.invalidate(geometry=True)

    def calculate(self):
        try:
            engine = self.host.engine
            inputs = {k: (m, self.host.cuts(k)) for k, m in self.host.session.datasets.items()}
            if not inputs:
                raise ValueError("Load at least one file.")

            def work(progress):
                return {k: (c, engine.image(m, c, progress)) for k, (m, c) in inputs.items()}

            self.host.start(work, self.update_images, inputs)
        except Exception as e:
            self.host.error(e)

    def invalidate(self, key=None):
        if key:
            self.images.pop(key, None)
        else:
            self.images.clear()
        self.render()

    def update_images(self, images):
        self.images.update(images)
        self.render()
        self.host.status.setText("Images updated.")

    def _sync_settings_dialog(self, key, value):
        dlg = getattr(self.panel, "_settings_dialog", None)
        if dlg is None:
            return
        dlg.candidate[key] = value
        widget = dlg.inputs.get(key)
        if widget is None:
            return
        with QSignalBlocker(widget):
            if hasattr(widget, "setCurrentText"):
                text = str(value)
                if widget.findText(text) < 0:
                    widget.insertItem(0, text)
                widget.setCurrentText(text)
            elif hasattr(widget, "setChecked"):
                widget.setChecked(bool(value))
            elif hasattr(widget, "setText"):
                widget.setText(str(value))

    def _sync_settings_dialog_clim(self, clim):
        dlg = getattr(self.panel, "_settings_dialog", None)
        if dlg is None:
            return
        dlg.candidate["clim"] = list(clim)
        fields = getattr(dlg, "clim_fields", None)
        if fields and len(fields) == 2:
            for w, val in zip(fields, clim):
                with QSignalBlocker(w):
                    w.setText(_format_clim(val))

    def _clim_bounds(self):
        return camera_data_range(self.images, self.panel.style, self.log.isChecked())

    def _slider_to_value(self, pos):
        lo, hi = self._clim_bounds()
        t = max(0.0, min(1.0, pos / float(CLIM_SLIDER_STEPS)))
        if pos <= 0:
            return lo
        if pos >= CLIM_SLIDER_STEPS:
            return hi
        if self.panel.style.get("log1p_scale", False):
            val = lo + (hi - lo) * t
            rounded = round(val, 2 if hi >= 2.0 else 3)
            return rounded if rounded > lo else val
        if self.log.isChecked():
            val = lo * ((hi / lo) ** t)
            return float(f"{val:.3g}")
        if hi > 100.0:
            val = ((hi + 1.0) ** t) - 1.0
            if val >= 100.0:
                return float(round(float(f"{val:.3g}")))
            if val >= 10.0:
                return float(round(val))
            if val >= 1.0:
                return round(val, 1)
            return max(0.01, round(val, 2))
        val = lo + (hi - lo) * t
        rounded = round(val, 1 if hi >= 10.0 else 2)
        return rounded if rounded > lo else val

    def _value_to_slider(self, value):
        lo, hi = self._clim_bounds()
        if value <= lo:
            return 0
        if value >= hi:
            return CLIM_SLIDER_STEPS
        if self.panel.style.get("log1p_scale", False):
            t = (value - lo) / max(1e-12, hi - lo)
        elif self.log.isChecked():
            t = math.log(max(value, lo) / lo) / max(1e-12, math.log(hi / lo))
        elif hi > 100.0:
            t = math.log1p(max(0.0, value)) / max(1e-12, math.log1p(hi))
        else:
            t = (value - lo) / max(1e-12, hi - lo)
        return max(0, min(CLIM_SLIDER_STEPS, int(round(t * CLIM_SLIDER_STEPS))))

    def _sync_clim_sliders(self, clim):
        cmin, cmax = clim
        min_pos = 0 if cmin is None else self._value_to_slider(cmin)
        max_pos = CLIM_SLIDER_STEPS if cmax is None else self._value_to_slider(cmax)
        with QSignalBlocker(self.cmin_slider), QSignalBlocker(self.cmax_slider):
            self.cmin_slider.setValue(min_pos)
            self.cmax_slider.setValue(max_pos)

    def _apply_clim_live(self):
        if hasattr(self, "axes") and update_camera_clim(
            self.axes, self.panel.style, self.log.isChecked()
        ):
            self.panel.canvas.draw_idle()
        else:
            self.render()

    def _on_clim_slider(self, which, pos):
        lo, _ = self._clim_bounds()
        clim = list(self.panel.style.get("clim", [None, None]))
        if which == 0:
            max_pos = self.cmax_slider.value()
            if pos >= max_pos:
                pos = max(0, max_pos - 1)
                with QSignalBlocker(self.cmin_slider):
                    self.cmin_slider.setValue(pos)
            val = self._slider_to_value(pos)
            if clim[1] is not None and val >= clim[1]:
                return
            clim[0] = val
            with QSignalBlocker(self.cmin):
                self.cmin.setText(_format_clim(val))
        else:
            min_pos = self.cmin_slider.value()
            if pos <= min_pos:
                pos = min(CLIM_SLIDER_STEPS, min_pos + 1)
                with QSignalBlocker(self.cmax_slider):
                    self.cmax_slider.setValue(pos)
            val = self._slider_to_value(pos)
            floor = lo if clim[0] is None else clim[0]
            if val <= floor:
                return
            clim[1] = val
            with QSignalBlocker(self.cmax):
                self.cmax.setText(_format_clim(val))
        self.panel.style["clim"] = clim
        self._sync_settings_dialog_clim(clim)
        self._apply_clim_live()

    def set_clim(self):
        try:
            cmin = self.cmin.value()
            cmax = self.cmax.value()
        except ValueError:
            return
        if cmin is not None and cmax is not None and cmin >= cmax:
            return
        clim = [
            None if cmin is None else float(cmin),
            None if cmax is None else float(cmax),
        ]
        self.panel.style["clim"] = clim
        self._sync_clim_sliders(clim)
        self._sync_settings_dialog_clim(clim)
        self._apply_clim_live()

    def reset_clim(self):
        clim = [None, None]
        self.panel.style["clim"] = clim
        with QSignalBlocker(self.cmin), QSignalBlocker(self.cmax):
            self.cmin.setText("")
            self.cmax.setText("")
        self._sync_clim_sliders(clim)
        self._sync_settings_dialog_clim(clim)
        self._apply_clim_live()

    def set_log(self, checked):
        if checked and self.panel.style.get("log1p_scale", False):
            self.panel.style["log1p_scale"] = False
            self.panel.style["clim"] = [None, None]
            with QSignalBlocker(self.log1p):
                self.log1p.setChecked(False)
            self._sync_settings_dialog("log1p_scale", False)
            self._sync_settings_dialog_clim([None, None])
        self.render()

    def set_log1p(self, checked):
        prev = bool(self.panel.style.get("log1p_scale", False))
        self.panel.style["log1p_scale"] = bool(checked)
        if checked and self.log.isChecked():
            with QSignalBlocker(self.log):
                self.log.setChecked(False)
        if bool(checked) != prev:
            self.panel.style["clim"] = [None, None]
            self._sync_settings_dialog_clim([None, None])
        self._sync_settings_dialog("log1p_scale", bool(checked))
        self.render()

    def set_aspect(self, locked):
        self.panel.style["lock_aspect"] = locked
        self._sync_settings_dialog("lock_aspect", locked)
        self.render()

    def set_cmap(self, name):
        self.panel.style["cmap"] = name
        self._sync_settings_dialog("cmap", name)
        self.render()

    def set_show_rois(self, visible):
        self.panel.style["show_rois"] = bool(visible)
        self._sync_settings_dialog("show_rois", bool(visible))
        self.overlays()

    def set_show_numbers(self, visible):
        self.panel.style["show_port_numbers"] = bool(visible)
        self._sync_settings_dialog("show_port_numbers", bool(visible))
        self.overlays()

    def set_show_zoom(self, visible):
        self.panel.style["show_zoom"] = bool(visible)
        self._sync_settings_dialog("show_zoom", bool(visible))
        self.overlays()

    def set_zoom_port(self, index):
        port = index + 1
        self.panel.style["zoom_port"] = port
        self._sync_settings_dialog("zoom_port", port)
        self.overlays()

    def set_zoom_size(self):
        try:
            size = self.zoom_size.value()
        except ValueError:
            return
        self.panel.style["zoom_size"] = size
        self._sync_settings_dialog("zoom_size", size)
        self.overlays()

    def set_zoom_box_size(self):
        try:
            pct = self.zoom_box_size.value()
        except ValueError:
            return
        self.panel.style["zoom_box_size"] = pct
        self._sync_settings_dialog("zoom_box_size", pct)
        self.overlays()

    def render(self):
        for selector in self.selectors:
            selector.disconnect_events()
        self.selectors = []
        self.artists = []
        with QSignalBlocker(self.aspect):
            self.aspect.setChecked(self.panel.style["lock_aspect"])
        with QSignalBlocker(self.show_rois):
            self.show_rois.setChecked(bool(self.panel.style.get("show_rois", True)))
        with QSignalBlocker(self.show_numbers):
            self.show_numbers.setChecked(bool(self.panel.style.get("show_port_numbers", True)))
        with QSignalBlocker(self.show_zoom):
            self.show_zoom.setChecked(bool(self.panel.style.get("show_zoom", True)))
        with QSignalBlocker(self.zoom_port):
            self.zoom_port.setCurrentIndex(max(0, min(5, int(self.panel.style.get("zoom_port", 2)) - 1)))
        with QSignalBlocker(self.zoom_size):
            self.zoom_size.setText(str(int(self.panel.style.get("zoom_size", 30))))
        with QSignalBlocker(self.zoom_box_size):
            self.zoom_box_size.setText(str(int(self.panel.style.get("zoom_box_size", 54))))
        log1p_on = bool(self.panel.style.get("log1p_scale", False))
        with QSignalBlocker(self.log1p):
            self.log1p.setChecked(log1p_on)
        if log1p_on and self.log.isChecked():
            with QSignalBlocker(self.log):
                self.log.setChecked(False)
        cmap = self.panel.style.get("cmap", "viridis")
        with QSignalBlocker(self.cmap):
            if self.cmap.findText(cmap) < 0:
                self.cmap.insertItem(0, cmap)
            self.cmap.setCurrentText(cmap)
        clim = self.panel.style.get("clim", [None, None])
        with QSignalBlocker(self.cmin), QSignalBlocker(self.cmax):
            self.cmin.setText(_format_clim(clim[0]))
            self.cmax.setText(_format_clim(clim[1]))
        self._sync_clim_sliders(clim)
        self.axes = draw_camera(
            self.panel.figure,
            self.images,
            self.panel.style,
            self.log.isChecked(),
            any(self.host.session.datasets[k].attrs.get("synthetic_demo") for k in self.images),
        )
        lines = []
        for k, (cuts, (_, n)) in self.images.items():
            meta = self.host.session.datasets[k]
            lines.extend(
                [
                    f"Object {k.title()} · {n:,} / {meta.count:,} photons",
                    f"Exported {meta.start_s:.12g}–{meta.end_s:.12g} s",
                    f"Selected {cuts.start_s:g}–{cuts.end_s:g} s",
                    f"Charge-sharing window: {meta.attrs.get('charge_sharing_window_ns','unknown')} ns",
                    f"Maximum span: {meta.attrs.get('maximum_cluster_span_ns','unknown')} ns",
                    "Quality column: " + ("present" if meta.has_quality else "absent"),
                    "",
                ]
            )
            self.selectors.append(
                RectangleSelector(
                    self.axes[k],
                    lambda press, release, key=k: self.drawn(key, press, release),
                    useblit=True,
                    button=[1],
                    minspanx=0.1,
                    minspany=0.1,
                    spancoords="data",
                    interactive=False,
                    props=dict(facecolor="white", edgecolor="white", alpha=0.25),
                )
            )
        self.summary.setPlainText("\n".join(lines))
        self.overlays()
        valid = bool(self.images) and self.images.keys() == self.host.session.datasets.keys()
        try:
            current = all(cuts == self.host.cuts(k) for k, (cuts, _) in self.images.items())
        except ValueError:
            current = False
        if not current:
            self.panel.set_valid(
                False,
                "Image used exact file bounds. Check rounded time fields and update the images.",
            )
            return
        self.panel.set_valid(
            valid,
            (
                "Drag to set a region. Use the toolbar to inspect pixels."
                if valid
                else "Load data or update the images for the current cuts."
            ),
        )

    def overlays(self):
        for artist in self.artists:
            artist.remove()
        self.artists = draw_overlays(
            self.axes, self.rois, self.active.currentIndex(), self.panel.style
        )
        self.panel.canvas.draw_idle()
