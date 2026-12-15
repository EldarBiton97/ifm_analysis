"""Camera images and shared or independent six-aperture editor."""

import math
from PyQt6.QtCore import QSignalBlocker
from PyQt6.QtWidgets import QGridLayout, QLabel, QHBoxLayout, QFileDialog
from matplotlib.widgets import RectangleSelector
from core.models import WIDTH, HEIGHT, validate_rois
from data_io.roi_io import save_rois, load_rois
from plotting.camera import draw_camera, draw_overlays
from plotting.styles import CAMERA_COLORMAPS
from ui.widgets import button, combo, check, note, Number, Report, save_path
from .base import Tab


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

    def set_log(self, checked):
        if checked and self.panel.style.get("log1p_scale", False):
            self.panel.style["log1p_scale"] = False
            with QSignalBlocker(self.log1p):
                self.log1p.setChecked(False)
            self._sync_settings_dialog("log1p_scale", False)
        self.render()

    def set_log1p(self, checked):
        self.panel.style["log1p_scale"] = bool(checked)
        if checked and self.log.isChecked():
            with QSignalBlocker(self.log):
                self.log.setChecked(False)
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
