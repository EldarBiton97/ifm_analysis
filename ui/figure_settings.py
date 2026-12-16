"""Edit a private copy of display settings. Commit only validated changes."""

from copy import deepcopy
from pathlib import Path
import json
from PyQt6.QtCore import Qt, QSignalBlocker
from PyQt6.QtWidgets import QFileDialog
from plotting.presets import preset_from_dict
from .widgets import save_path
import math
from matplotlib.colors import is_color_like, to_hex
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLineEdit,
    QPlainTextEdit,
    QColorDialog,
    QVBoxLayout,
    QTabWidget,
    QWidget,
    QHBoxLayout,
    QMessageBox,
)
from plotting.styles import (
    CAMERA_COLORMAPS,
    CAMERA_ZOOM_POSITIONS,
    LEGEND_LOCATIONS,
    QUANTUM_MARKERS,
    default_figure_style,
)
from plotting.timeline import timeline_layout, normalize_visible_ports
from .widgets import Sidebar, Number, check, combo, button, note


def cell_scale(style):
    """Fractions of figure width and height spanned by one grid cell."""
    kind = style["kind"]
    rows, cols = (2, 1) if kind == "camera" else (1, 1)
    if kind == "timeline":
        rows, cols, _ = timeline_layout(style, normalize_visible_ports(style=style))
    p = style["subplot_params"]
    return (
        (p["right"] - p["left"]) / (cols + (cols - 1) * p["wspace"]),
        (p["top"] - p["bottom"]) / (rows + (rows - 1) * p["hspace"]),
    )


class ColorField(QWidget):
    def __init__(self, value):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(value)
        self.pick = button("Choose…", self.choose)
        row.addWidget(self.edit)
        row.addWidget(self.pick)
        self.edit.textChanged.connect(self.preview)
        self.preview(value)

    def preview(self, value):
        if is_color_like(value):
            self.pick.setStyleSheet(f"border-left: 18px solid {to_hex(value)}")

    def choose(self):
        color = QColorDialog.getColor(parent=self)
        if color.isValid():
            self.edit.setText(color.name())

    def value(self):
        v = self.edit.text().strip()
        if not is_color_like(v):
            raise ValueError(f"Unknown Matplotlib color {v!r}.")
        return v


class FigureSettings(QDialog):
    def __init__(self, panel):
        # Independent non-modal window so GNOME/Mutter does not attach it to the main window.
        super().__init__(None, Qt.WindowType.Window)
        self.panel = panel
        self._building = False
        self._initial_state = (
            deepcopy(panel.style),
            tuple(float(v) for v in panel.figure.get_size_inches()),
            bool(panel.fit),
        )
        self.setModal(False)
        self.setWindowTitle("Figure settings")
        self.resize(580, 660)
        panel.destroyed.connect(self.close)
        box = QVBoxLayout(self)
        self.pages = QTabWidget()
        box.addWidget(self.pages)
        self.feedback = note("Changes apply live.")
        self.feedback.setStyleSheet("color: #4c5a64;")
        box.addWidget(self.feedback)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        actions.rejected.connect(self.close)
        actions.addButton(
            button("Revert", self.revert), QDialogButtonBox.ButtonRole.ResetRole
        )
        actions.addButton(
            button("Restore defaults", self.reset), QDialogButtonBox.ButtonRole.ResetRole
        )
        for label, fn in [("Load preset…", self.load_preset), ("Save preset…", self.save_preset)]:
            actions.addButton(button(label, fn), QDialogButtonBox.ButtonRole.ActionRole)
        box.addWidget(actions)
        self.build(panel.style, panel.figure.get_size_inches(), panel.fit)

    def page(self, title):
        sidebar = Sidebar()
        self.pages.addTab(sidebar, title)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        sidebar.body.addLayout(form)
        return form

    def _on_live_change(self, *_):
        if self._building:
            return
        self.apply(silent=True)

    def build(self, s, size, fit):
        prev_tab = self.pages.currentIndex()
        self._building = True
        try:
            while self.pages.count():
                w = self.pages.widget(0)
                self.pages.removeTab(0)
                w.deleteLater()
            self.candidate = deepcopy(s)
            self.inputs = {}
            self.clim_fields = []
            kind = s["kind"]
            form = self.page("Labels && fonts")
            vis_row = QHBoxLayout()
            self.inputs["show_title"] = check(
                "Show title", s.get("show_title", True), self._on_live_change
            )
            self.inputs["show_caption"] = check(
                "Show caption", s.get("show_caption", True), self._on_live_change
            )
            vis_row.addWidget(self.inputs["show_title"])
            vis_row.addWidget(self.inputs["show_caption"])
            vis_row.addStretch()
            form.addRow("Show", vis_row)
            self.title = QPlainTextEdit(s["title"])
            self.title.setMaximumHeight(84)
            self.title.textChanged.connect(self._on_live_change)
            form.addRow("Title", self.title)
            form.addRow(note(r"Use \n in single-line fields for a line break. Clear text to hide it."))
            labels = ["Out heading", "In heading"] if kind == "ifm" else ["X label", "Y label"]
            for key, label in zip(("xlabel", "ylabel", "colorbar_label"), [*labels, "Colorbar"]):
                if key in s:
                    edit = QLineEdit(s[key].replace("\n", r"\n"))
                    edit.textChanged.connect(self._on_live_change)
                    form.addRow(label, edit)
                    self.inputs[key] = edit
            self.subtitles = []
            for i, value in enumerate(s["subtitles"]):
                edit = QLineEdit(value.replace("\n", r"\n"))
                edit.textChanged.connect(self._on_live_change)
                form.addRow(("Port" if kind == "ifm" else "Subplot") + f" {i+1}", edit)
                self.subtitles.append(edit)
            if kind == "camera":
                for key, label in [
                    ("show_time_range", "Append time range"),
                    ("show_energy_range", "Append energy range"),
                    ("lock_aspect", "Square pixels"),
                    ("log1p_scale", "log\u2081\u2080(counts + 1) scale"),
                    ("show_rois", "Show ROI boxes"),
                    ("show_port_numbers", "Show port numbers"),
                    ("show_zoom", "Show port zoom inset"),
                ]:
                    self.inputs[key] = check(label, s[key], self._on_live_change)
                    form.addRow(self.inputs[key])
                self.inputs["zoom_port"] = Number(
                    "Zoom port",
                    int(s.get("zoom_port", 2)),
                    1,
                    6,
                    integer=True,
                    changed=self._on_live_change,
                    step=1,
                )
                form.addRow("Zoom port", self.inputs["zoom_port"])
                self.inputs["zoom_size"] = Number(
                    "Zoom crop (px)",
                    int(s.get("zoom_size", 30)),
                    8,
                    256,
                    integer=True,
                    changed=self._on_live_change,
                    step=2,
                )
                form.addRow("Zoom crop (px)", self.inputs["zoom_size"])
                self.inputs["zoom_box_size"] = Number(
                    "Zoom box size (%)",
                    int(s.get("zoom_box_size", 54)),
                    15,
                    85,
                    integer=True,
                    changed=self._on_live_change,
                    step=2,
                )
                form.addRow("Zoom box size (%)", self.inputs["zoom_box_size"])
                self.inputs["zoom_position"] = combo(
                    CAMERA_ZOOM_POSITIONS, s.get("zoom_position", "Bottom center")
                )
                self.inputs["zoom_position"].currentIndexChanged.connect(self._on_live_change)
                form.addRow("Zoom position", self.inputs["zoom_position"])
                cmap_choices = list(CAMERA_COLORMAPS)
                current_cmap = s.get("cmap", "viridis")
                if current_cmap not in cmap_choices:
                    cmap_choices.insert(0, current_cmap)
                self.inputs["cmap"] = combo(cmap_choices, current_cmap)
                self.inputs["cmap"].currentIndexChanged.connect(self._on_live_change)
                form.addRow("Colormap", self.inputs["cmap"])
                clim = s.get("clim", [None, None])
                for idx, (label, v) in enumerate(zip(("Color min", "Color max"), clim)):
                    text = ""
                    if v is not None:
                        fv = float(v)
                        text = (
                            "0"
                            if fv == 0.0
                            else (
                                str(int(round(fv)))
                                if abs(fv) >= 1.0 and fv == round(fv) and abs(fv) < 1e12
                                else format(fv, ".12g")
                            )
                        )
                    edit = Number(
                        label,
                        text,
                        0.0,
                        1e15,
                        changed=self._on_live_change,
                        step=lambda cur, d=1: self._clim_step(cur, d),
                        allow_blank=True,
                        seed=lambda i=idx: self._clim_seed(i),
                    )
                    edit.lineEdit().setPlaceholderText("Auto")
                    form.addRow(label, edit)
                    self.clim_fields.append(edit)
                roi_col = ColorField(s.get("roi_color", "#FFFFFF"))
                roi_col.edit.textChanged.connect(self._on_live_change)
                self.inputs["roi_color"] = roi_col
                form.addRow("ROI & port color", roi_col)
            if kind == "ifm":
                font_specs = [
                    ("title_size", "Headline", s["title_size"]),
                    ("label_size", "Table text", s["label_size"]),
                    ("legend_size", "Legend", s["legend_size"]),
                    ("text_size", "Caption / notes", s["text_size"]),
                ]
            else:
                font_specs = [("title_size", "Headline", s["title_size"])]
                if kind == "camera":
                    font_specs.append(("label_size", "Subtitles / colorbar", s["label_size"]))
                    font_specs.append(
                        ("port_label_size", "Port numbers", s.get("port_label_size", 12.0))
                    )
                elif kind == "timeline":
                    font_specs.append(("label_size", "Subplot titles", s["label_size"]))
                font_specs.extend(
                    [
                        ("xlabel_size", "X-axis label", s.get("xlabel_size", s["label_size"])),
                        ("ylabel_size", "Y-axis label", s.get("ylabel_size", s["label_size"])),
                        ("xtick_size", "X-axis ticks", s.get("xtick_size", s["tick_size"])),
                        ("ytick_size", "Y-axis ticks", s.get("ytick_size", s["tick_size"])),
                        ("legend_size", "Legend", s["legend_size"]),
                        ("text_size", "Caption / notes", s["text_size"]),
                    ]
                )
            for key, label, val in font_specs:
                self.inputs[key] = Number(
                    label, val, 5, 48, changed=self._on_live_change, step=0.5
                )
                form.addRow(label + " (pt)", self.inputs[key])
            self.inputs["legend_loc"] = combo(LEGEND_LOCATIONS, s["legend_loc"])
            self.inputs["legend_loc"].currentIndexChanged.connect(self._on_live_change)
            form.addRow("Legend", self.inputs["legend_loc"])
            self.reset_drag = check("Reset dragged legend", False, self._on_live_change)
            form.addRow(self.reset_drag)
            self.layout_page(s, size, fit)
            if kind != "ifm":
                self.axes_page(s)
            if kind in ("quantum", "timeline"):
                self.curves(s)
            if 0 <= prev_tab < self.pages.count():
                self.pages.setCurrentIndex(prev_tab)
        finally:
            self._building = False

    def layout_page(self, s, size, fit):
        form = self.page("Dimensions")
        self.fit = check("Fit to window", fit, self._on_live_change)
        form.addRow(self.fit)
        self.by_cell = check("Use individual cell size instead of figure size")
        self.by_cell.toggled.connect(self._on_by_cell_toggled)
        self.dimensions = []
        for label, value in zip(
            ("Figure width", "Figure height", "Cell width", "Cell height"),
            [*size, *(v * f for v, f in zip(size, cell_scale(s)))],
        ):
            field = Number(label, float(value), 0.001, 100, step=0.5)
            field.textEdited.connect(
                lambda _, cell=label.startswith("Cell"): self.select_size(cell)
            )
            field.textChanged.connect(self._on_live_change)
            form.addRow(label + " (in)", field)
            self.dimensions.append(field)
        form.addRow(self.by_cell)
        form.addRow(
            note(
                "All cells use the same nominal size. The resulting manual figure must be 2–40 inches per side."
            )
        )
        self.margins = {}
        for k, v in s["subplot_params"].items():
            self.margins[k] = Number(
                k, v, 0, 2 if k.endswith("space") else 1, changed=self._on_live_change, step=0.01
            )
            form.addRow(k, self.margins[k])
        form.addRow(button("Reset margins and dragged legend", self.reset_margins))

    def _on_by_cell_toggled(self, checked):
        if checked and self.fit.isChecked():
            with QSignalBlocker(self.fit):
                self.fit.setChecked(False)
        self._on_live_change()

    def select_size(self, cell):
        with QSignalBlocker(self.by_cell), QSignalBlocker(self.fit):
            self.by_cell.setChecked(cell)
            self.fit.setChecked(False)
        self._on_live_change()

    def reset_margins(self):
        self._building = True
        try:
            for k, v in default_figure_style(self.panel.kind)["subplot_params"].items():
                self.margins[k].setText(str(v))
            self.reset_drag.setChecked(True)
        finally:
            self._building = False
        self._on_live_change()

    def _clim_step(self, current, direction=1):
        log1p = bool(
            self.inputs["log1p_scale"].isChecked()
            if "log1p_scale" in self.inputs
            else self.candidate.get("log1p_scale", False)
        )
        if current is None or current == 0:
            return 0.1 if log1p else 1.0
        mag = abs(float(current))
        if direction < 0:
            mag *= 0.999999
        if mag <= 0:
            return 0.1 if log1p else 1.0
        exp = math.floor(math.log10(mag))
        return float(10 ** max(-1 if log1p else 0, exp - 1))

    def _clim_seed(self, idx):
        axes = [
            a
            for a in self.panel.figure.axes
            if getattr(a, "_ifm_image_artist", None) is not None
        ]
        if not axes:
            return (0.0 if idx == 0 else 1000.0), None
        norms = [a._ifm_image_artist.norm for a in axes]
        lo_vals = [float(n.vmin) for n in norms if n.vmin is not None]
        hi_vals = [float(n.vmax) for n in norms if n.vmax is not None]
        lo = min(lo_vals) if lo_vals else 0.0
        hi = max(hi_vals) if hi_vals else 1000.0
        val = lo if idx == 0 else hi
        return (val if math.isfinite(val) else 0.0), None

    def _axis_limit_seed(self, dim, idx):
        axes = [a for a in self.panel.figure.axes if a.get_label() != "<colorbar>"]
        if not axes:
            return 0.0, 1.0
        lo, hi = getattr(axes[0], f"get_{dim}lim")()
        span = abs(hi - lo)
        if span > 0 and math.isfinite(span):
            step = 10 ** math.floor(math.log10(span / 10.0))
        else:
            step = 1.0
        val = lo if idx == 0 else hi
        return (val if math.isfinite(val) else 0.0), step

    def axes_page(self, s):
        form = self.page("Axes")
        form.addRow(
            note(
                "Blank limits use the plot defaults. Limits apply across panels. Logarithmic axes omit zero and negative values."
            )
        )
        self.limits = {}
        for dim in ("x", "y"):
            if s["kind"] != "camera":
                self.inputs[dim + "scale"] = combo(["linear", "log"], s[dim + "scale"])
                self.inputs[dim + "scale"].currentIndexChanged.connect(self._on_live_change)
                form.addRow(dim + " scale", self.inputs[dim + "scale"])
            self.limits[dim] = []
            for idx, (label, v) in enumerate(zip(["minimum", "maximum"], s[dim + "lim"])):
                edit = Number(
                    f"{dim} {label}",
                    "" if v is None else str(v),
                    -1e15,
                    1e15,
                    changed=self._on_live_change,
                    allow_blank=True,
                    seed=lambda d=dim, i=idx: self._axis_limit_seed(d, i),
                )
                edit.lineEdit().setPlaceholderText("Auto")
                form.addRow(dim + " " + label, edit)
                self.limits[dim].append(edit)

    def curves(self, s):
        form = self.page("Curves")
        quantum = s["kind"] == "quantum"
        self.curve_keys = []
        for prefix, label in (
            [("single", "One photon"), ("multi", "Two or more")]
            if quantum
            else [("out", "Object Out"), ("in", "Object In")]
        ):
            form.addRow(note(label))
            for key, title in [
                ("line_color", "Line color"),
                ("line_width", "Width (pt)"),
                ("line_style", "Style"),
                ("marker", "Marker"),
                ("marker_color", "Point color"),
                ("marker_size", "Point size (pt)"),
            ]:
                name = prefix + "_" + key
                if name not in s:
                    continue
                v = s[name]
                if key.endswith("color"):
                    w = ColorField(v)
                    w.edit.textChanged.connect(self._on_live_change)
                elif key == "marker":
                    w = combo(
                        QUANTUM_MARKERS, next(k for k, code in QUANTUM_MARKERS.items() if code == v)
                    )
                    w.currentIndexChanged.connect(self._on_live_change)
                elif key == "line_style":
                    w = combo(["-", "--", "-.", ":"], v)
                    w.currentIndexChanged.connect(self._on_live_change)
                else:
                    w = Number(
                        title,
                        v,
                        0,
                        12 if key == "line_width" else 25,
                        changed=self._on_live_change,
                        step=0.2 if key == "line_width" else 0.5,
                    )
                form.addRow(title, w)
                self.inputs[name] = w
                self.curve_keys.append(name)
        form.addRow(button("Reset curve and point styles", self.reset_curves))

    def reset_curves(self):
        defaults = default_figure_style(self.panel.kind)
        self._building = True
        try:
            for key in self.curve_keys:
                w, v = self.inputs[key], defaults[key]
                if isinstance(w, ColorField):
                    w.edit.setText(v)
                elif isinstance(w, Number):
                    w.setText(str(v))
                else:
                    w.setCurrentIndex(0)
        finally:
            self._building = False
        self._on_live_change()

    def revert(self):
        self.build(*self._initial_state)
        self.apply(silent=True)

    def reset(self):
        self.build(default_figure_style(self.panel.kind), self.panel.initial_size, True)
        self.apply(silent=True)

    def read(self):
        s = deepcopy(self.candidate)
        s["title"] = self.title.toPlainText()
        s["subtitles"] = [w.text().replace(r"\n", "\n") for w in self.subtitles]
        for k, w in self.inputs.items():
            if isinstance(w, (Number, ColorField)):
                s[k] = w.value()
            elif hasattr(w, "currentText"):
                s[k] = (
                    QUANTUM_MARKERS[w.currentText()] if k.endswith("_marker") else w.currentText()
                )
            elif hasattr(w, "isChecked"):
                s[k] = w.isChecked()
            else:
                s[k] = w.text().replace(r"\n", "\n")
        if "label_size" not in self.inputs and "xlabel_size" in s and "ylabel_size" in s:
            s["label_size"] = max(s["xlabel_size"], s["ylabel_size"])
        if "tick_size" not in self.inputs and "xtick_size" in s and "ytick_size" in s:
            s["tick_size"] = max(s["xtick_size"], s["ytick_size"])
        if self.reset_drag.isChecked() or self.candidate["legend_loc"] != s["legend_loc"]:
            s["legend_custom_loc"] = None
        p = s["subplot_params"] = {k: w.value() for k, w in self.margins.items()}
        if p["right"] - p["left"] <= 0.02 or p["top"] - p["bottom"] <= 0.02:
            raise ValueError("Right and top must exceed left and bottom by more than 0.02.")
        for dim, fields in getattr(self, "limits", {}).items():
            bounds = [w.value() for w in fields]
            if any(
                x is not None and (not math.isfinite(x) or s[dim + "scale"] == "log" and x <= 0)
                for x in bounds
            ) or (None not in bounds and bounds[0] >= bounds[1]):
                raise ValueError(f"Check {dim} limits and scale.")
            s[dim + "lim"] = bounds
        if getattr(self, "clim_fields", None):
            cbounds = [w.value() for w in self.clim_fields]
            if any(x is not None and not math.isfinite(x) for x in cbounds) or (
                None not in cbounds and cbounds[0] >= cbounds[1]
            ):
                raise ValueError("Color scale minimum must be less than maximum.")
            s["clim"] = [None if x is None else float(x) for x in cbounds]
        if self.fit.isChecked():
            size = self.panel.initial_size
        elif self.by_cell.isChecked():
            size = [w.value() / f for w, f in zip(self.dimensions[2:], cell_scale(s))]
        else:
            size = [w.value() for w in self.dimensions[:2]]
        if not self.fit.isChecked() and not all(2 <= v <= 40 for v in size):
            raise ValueError("Use a width and height from 2 to 40 inches.")
        from matplotlib.mathtext import MathTextParser
        from matplotlib.cbook import is_math_text

        for label in [
            s["title"],
            s["xlabel"],
            s["ylabel"],
            s.get("colorbar_label", ""),
            *s["subtitles"],
        ]:
            for line in label.splitlines():
                if is_math_text(line):
                    MathTextParser("path").parse(line)
        return s, size, self.fit.isChecked()

    def save_preset(self):
        try:
            style, (width, height), fit = self.read()
            path = save_path(self, f"{self.panel.kind}_style.json", "JSON (*.json)")
            if path:
                data = dict(style, width_inches=width, height_inches=height, fit_to_window=fit)
                Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        except Exception as e:
            QMessageBox.warning(self, "Preset", str(e))

    def load_preset(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load a figure preset or settings JSON", "", "JSON (*.json)"
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self.build(*preset_from_dict(self.panel.kind, data.get("figure_settings", data)))
            self.apply(silent=True)
        except Exception as e:
            QMessageBox.warning(self, "Preset", str(e))

    def apply(self, silent=False):
        try:
            self.panel.apply(*self.read())
            self.candidate = deepcopy(self.panel.style)
            if self.reset_drag.isChecked():
                with QSignalBlocker(self.reset_drag):
                    self.reset_drag.setChecked(False)
            self.feedback.setText("Changes apply live.")
            self.feedback.setStyleSheet("color: #4c5a64;")
        except Exception as e:
            self.feedback.setText(str(e))
            self.feedback.setStyleSheet("color: #b35f00; font-weight: 600;")
            if not silent:
                QMessageBox.warning(self, "Figure settings", str(e))
