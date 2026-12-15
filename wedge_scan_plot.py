"""
Publication-Ready Multi-Port Scan Plotter
Requires: numpy, matplotlib, and PySide6 (or PyQt6)
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

# Use PySide6 if installed, otherwise fall back to PyQt6
try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:
    from PyQt6 import QtCore, QtGui, QtWidgets

Signal = getattr(QtCore, "Signal", None) or QtCore.pyqtSignal

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.widgets import RectangleSelector

# Embed editable TrueType fonts in exported vector files (PDF / EPS / SVG)
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"

# =============================================================================
# OPTIONAL STARTUP DEFAULTS (you can also load/pick everything inside the GUI)
# =============================================================================
DEFAULT_ABSENT_FILE = "/mnt/data/eldar/Eldar_IFM/esrf_ifm_data/Si(111)_scans_05.07/Scan Be 0507 objout 2 wide range/scan_data.npz"   # e.g., r"C:\data\scan_absent.npz"
DEFAULT_PRESENT_FILE = "/mnt/data/eldar/Eldar_IFM/esrf_ifm_data/Si(111)_scans_05.07/Scan Be 0507 objin 2 wide range/scan_data.npz"  # e.g., r"C:\data\scan_present.npz"
DEFAULT_ROI_FILE = "/mnt/data/eldar/Eldar_IFM/ifm_parsed_data/ifm_port_rois.json"

DEFAULT_PORTS = [
    # Default port ROIs matching ifm_port_rois.json (geometry: 512 wide x 256 tall).
    # Add as many ports as you want here, or add/draw them interactively in the GUI.
    # Set "use_roi": True to integrate images[:, y1:y2, x1:x2] from images.npy.
    # Set "use_roi": False to read roi_counts.npy directly from each port's .npz file.
    {"name": "Output port 1", "roi": [53, 57, 209, 213], "use_roi": True, "visible": True,
     "absent_file": "", "present_file": ""},
    {"name": "Output port 2", "roi": [114, 118, 207, 211], "use_roi": True, "visible": True,
     "absent_file": "", "present_file": ""},
    {"name": "Output port 3", "roi": [174, 178, 205, 209], "use_roi": True, "visible": True,
     "absent_file": "", "present_file": ""},
    {"name": "Output port 4", "roi": [347, 351, 200, 204], "use_roi": True, "visible": True,
     "absent_file": "", "present_file": ""},
    {"name": "Output port 5", "roi": [407, 411, 198, 202], "use_roi": True, "visible": True,
     "absent_file": "", "present_file": ""},
    {"name": "Output port 6", "roi": [468, 472, 196, 200], "use_roi": True, "visible": True,
     "absent_file": "", "present_file": ""},
]

FIGURE_PRESETS = {
    "Reference Wide (7.5 \u00d7 4.1 in)": (7.5, 4.1),
    "Single Column (3.375 \u00d7 2.4 in)": (3.375, 2.4),
    "Double Column (7.0 \u00d7 3.8 in)": (7.0, 3.8),
    "Double Column Stacked (7.0 \u00d7 6.5 in)": (7.0, 6.5),
    "Square (4.5 \u00d7 4.5 in)": (4.5, 4.5),
}

FONT_FAMILIES = [
    "DejaVu Sans", "Arial", "Helvetica", "Times New Roman",
    "DejaVu Serif", "STIXGeneral", "Calibri", "Liberation Sans",
]

MARKERS = ["o", "s", "^", "v", "D", "d", "p", "*", "x", "+", ".", "None"]
LINESTYLES = ["-", "--", "-.", ":", "None"]
TICK_DIRS = ["in", "out", "inout"]

CSV_LAYOUT_WIDE = "Wide (columns per curve)"
CSV_LAYOUT_LONG = "Long (tidy rows)"
CSV_LAYOUTS = [CSV_LAYOUT_WIDE, CSV_LAYOUT_LONG]


# =============================================================================
# DATA CACHE & LOADER
# =============================================================================
def load_default_ports(roi_file=DEFAULT_ROI_FILE):
    """Load default port ROIs from an IFM port ROIs JSON file, falling back to DEFAULT_PORTS."""
    if roi_file:
        try:
            p = Path(roi_file)
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                rois_section = data.get("rois", {})
                raw_rois = rois_section.get("out") or rois_section.get("in")
                if isinstance(raw_rois, list):
                    ports = []
                    for idx, roi in enumerate(raw_rois, start=1):
                        if isinstance(roi, (list, tuple)) and len(roi) == 4:
                            ports.append({
                                "name": f"Output port {idx}",
                                "roi": [int(v) for v in roi],
                                "use_roi": True,
                                "visible": True,
                                "absent_file": "",
                                "present_file": "",
                            })
                    if ports:
                        return ports
        except Exception:
            pass
    return [dict(p, roi=list(p["roi"])) for p in DEFAULT_PORTS]


def normalize_detector_images(images, rotate_image=None):
    """
    Restore scan detector frames to the main IFM analysis coordinate frame
    (HEIGHT=256, WIDTH=512) indexed as image[y, x] (plotted with origin='lower').

    Scan .npz archives saved with rotate_image=True store frames rotated into
    (512, 256); applying np.rot90(..., k=1) (90 deg clockwise in origin='lower'
    display space) restores the standard (256, 512) orientation matching
    ifm_port_rois.json.
    """
    arr = np.asarray(images)
    if arr.ndim == 2:
        should_rotate = (
            bool(rotate_image) if rotate_image is not None else (arr.shape == (512, 256))
        )
        return np.rot90(arr, k=1) if should_rotate else arr
    if arr.ndim == 3:
        should_rotate = (
            bool(rotate_image) if rotate_image is not None else (arr.shape[1:] == (512, 256))
        )
        return np.rot90(arr, k=1, axes=(1, 2)) if should_rotate else arr
    return arr


class NpzCache:
    """Caches loaded .npz archives in memory for instant live redrawing."""

    def __init__(self):
        self._cache = {}

    def get(self, path_str):
        if not path_str:
            return None
        path = str(Path(path_str).resolve())
        if path in self._cache:
            return self._cache[path]

        p = Path(path)
        if not p.is_file():
            return None

        entry = {}
        with np.load(p, allow_pickle=True) as data:
            files = set(data.files)
            rotate_flag = None
            if "rotate_image" in files:
                try:
                    rotate_flag = bool(np.asarray(data["rotate_image"]).item())
                except Exception:
                    rotate_flag = None
            if "positions" in files:
                entry["positions"] = np.asarray(data["positions"], dtype=float).ravel()
            raw_shape = None
            rotated = False
            if "images" in files:
                raw_imgs = np.asarray(data["images"])
                raw_shape = raw_imgs.shape
                imgs = normalize_detector_images(raw_imgs, rotate_image=rotate_flag)
                rotated = (raw_imgs.ndim == 3 and imgs.shape != raw_shape) or (
                    rotate_flag is True and raw_imgs.ndim in (2, 3)
                )
                entry["images"] = imgs
            if "roi_counts" in files:
                entry["roi_counts"] = np.asarray(data["roi_counts"], dtype=float).ravel()
            if "total_counts" in files:
                entry["total_counts"] = np.asarray(data["total_counts"], dtype=float).ravel()
            if {"roi_x1", "roi_x2", "roi_y1", "roi_y2"}.issubset(files):
                try:
                    rx1 = int(np.asarray(data["roi_x1"]).item())
                    rx2 = int(np.asarray(data["roi_x2"]).item())
                    ry1 = int(np.asarray(data["roi_y1"]).item())
                    ry2 = int(np.asarray(data["roi_y2"]).item())
                    if rotated and raw_shape is not None and len(raw_shape) >= 2:
                        raw_w = raw_shape[-1]
                        entry["saved_roi"] = [ry1, ry2, raw_w - rx2, raw_w - rx1]
                    else:
                        entry["saved_roi"] = [rx1, rx2, ry1, ry2]
                except Exception:
                    pass

        self._cache[path] = entry
        return entry

    def get_trace(self, path_str, use_roi=True, roi=None, x_range=None):
        """Return sorted (positions, counts) filtered to x_range."""
        entry = self.get(path_str)
        if entry is None or "positions" not in entry:
            return None, None

        positions = entry["positions"]
        counts = None

        if use_roi and "images" in entry and entry["images"].ndim == 3 and roi is not None:
            imgs = entry["images"]
            h, w = imgs.shape[1], imgs.shape[2]
            x1, x2 = sorted((max(0, min(w, int(roi[0]))), max(0, min(w, int(roi[1])))))
            y1, y2 = sorted((max(0, min(h, int(roi[2]))), max(0, min(h, int(roi[3])))))
            if x2 > x1 and y2 > y1:
                counts = imgs[:, y1:y2, x1:x2].sum(axis=(1, 2), dtype=float)
        elif "roi_counts" in entry:
            counts = entry["roi_counts"]
        elif "total_counts" in entry:
            counts = entry["total_counts"]

        if counts is None or len(counts) != len(positions):
            return None, None

        order = np.argsort(positions)
        positions = positions[order]
        counts = counts[order]

        if x_range is not None:
            x_min, x_max = x_range
            mask = np.ones_like(positions, dtype=bool)
            if x_min is not None:
                mask &= positions >= x_min
            if x_max is not None:
                mask &= positions <= x_max
            positions = positions[mask]
            counts = counts[mask]

        return positions, counts


# =============================================================================
# CSV EXPORT HELPERS
# =============================================================================
def _format_csv_value(value, prefer_int=False):
    """Format numeric value for CSV without losing floating-point precision."""
    v = float(value)
    if prefer_int and math.isfinite(v) and v.is_integer():
        return int(v)
    return v


def _safe_filename(name, fallback="port"):
    """Sanitize a port name into a safe filename stem."""
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in (name or "")).strip("_")
    return safe or fallback


def write_traces_csv(path, traces, layout=CSV_LAYOUT_WIDE, include_err=True):
    """
    Write plotted scan traces to a CSV file.

    Parameters
    ----------
    path : str or Path
        Destination CSV file path.
    traces : list of dict
        Each dict provides 'port_name', 'series_label', 'positions', 'counts',
        and optionally 'poisson_err' and 'series_key'.
    layout : str
        CSV_LAYOUT_WIDE ("wide") or CSV_LAYOUT_LONG ("long").
    include_err : bool
        Whether to include the Poisson sqrt(N) uncertainty column(s).

    Returns
    -------
    int
        Number of data rows written (excluding header).
    """
    is_long = (layout == CSV_LAYOUT_LONG) or (str(layout).strip().lower() == "long")
    out_path = Path(path)

    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if is_long:
            header = ["port", "curve", "position", "counts"]
            if include_err:
                header.append("poisson_sigma")
            writer.writerow(header)

            row_count = 0
            for tr in traces:
                port_name = (tr.get("port_name") or "").strip() or "Port"
                curve_label = (tr.get("series_label") or "").strip() or tr.get("series_key", "series")
                positions = tr["positions"]
                counts = tr["counts"]
                errs = tr.get("poisson_err")
                if include_err and errs is None:
                    errs = np.sqrt(np.clip(counts, 0.0, None))
                for i in range(len(positions)):
                    row = [
                        port_name,
                        curve_label,
                        _format_csv_value(positions[i], prefer_int=False),
                        _format_csv_value(counts[i], prefer_int=True),
                    ]
                    if include_err:
                        row.append(_format_csv_value(errs[i], prefer_int=False))
                    writer.writerow(row)
                    row_count += 1
            return row_count

        # Wide format: side-by-side columns per plotted (port, curve) trace
        header = []
        used_prefixes = set()
        trace_errs = []
        for tr in traces:
            port_name = (tr.get("port_name") or "").strip() or "Port"
            curve_label = (tr.get("series_label") or "").strip() or tr.get("series_key", "series")
            base_prefix = f"{port_name} - {curve_label}"
            prefix = base_prefix
            suffix = 2
            while prefix in used_prefixes:
                prefix = f"{base_prefix} ({suffix})"
                suffix += 1
            used_prefixes.add(prefix)

            header.append(f"{prefix} - position")
            header.append(f"{prefix} - counts")
            if include_err:
                header.append(f"{prefix} - poisson_sigma")
                errs = tr.get("poisson_err")
                if errs is None:
                    errs = np.sqrt(np.clip(tr["counts"], 0.0, None))
                trace_errs.append(errs)
            else:
                trace_errs.append(None)
        writer.writerow(header)

        max_len = max((len(tr["positions"]) for tr in traces), default=0)
        for i in range(max_len):
            row = []
            for tr, errs in zip(traces, trace_errs):
                positions = tr["positions"]
                if i < len(positions):
                    row.append(_format_csv_value(positions[i], prefer_int=False))
                    row.append(_format_csv_value(tr["counts"][i], prefer_int=True))
                    if include_err:
                        row.append(_format_csv_value(errs[i], prefer_int=False))
                else:
                    row.append("")
                    row.append("")
                    if include_err:
                        row.append("")
            writer.writerow(row)
        return max_len


# =============================================================================
# HELPER WIDGETS
# =============================================================================
class ColorButton(QtWidgets.QPushButton):
    """Button displaying a color swatch that opens a QColorDialog on click."""

    colorChanged = Signal(str)

    def __init__(self, initial_color="#1f77b4", parent=None):
        super().__init__(parent)
        self._color = initial_color
        self.setFixedHeight(26)
        self.clicked.connect(self._pick_color)
        self.set_color(initial_color, emit=False)

    def color(self):
        return self._color

    def set_color(self, hex_color, emit=True):
        c = QtGui.QColor(hex_color)
        if not c.isValid():
            return
        self._color = c.name()
        luminance = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
        text_col = "#000000" if luminance > 140 else "#ffffff"
        self.setText(self._color)
        self.setStyleSheet(
            f"background-color: {self._color}; color: {text_col}; "
            f"border: 1px solid #666; border-radius: 3px; font-family: monospace;"
        )
        if emit:
            self.colorChanged.emit(self._color)

    def _pick_color(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(self._color), self, "Select Color")
        if c.isValid():
            self.set_color(c.name(), emit=True)


# =============================================================================
# INTERACTIVE ROI PICKER DIALOG (DRAW ALL PORTS ON DETECTOR IMAGE)
# =============================================================================
class ROIPickerDialog(QtWidgets.QDialog):
    """Click-and-drag on the summed detector image to define ROIs for all ports."""

    def __init__(self, image_2d, existing_ports, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Interactive Port ROI Picker \u2014 Drag Boxes Over Every Port")
        self.resize(960, 620)
        self.image_2d = np.asarray(image_2d, dtype=float)
        self.ports = [dict(p, roi=list(p["roi"])) for p in existing_ports]

        layout = QtWidgets.QVBoxLayout(self)

        # Top controls
        top_bar = QtWidgets.QHBoxLayout()
        self.log_cb = QtWidgets.QCheckBox("Logarithmic count scale (helps see faint ports)")
        self.log_cb.setChecked(True)
        self.log_cb.toggled.connect(self._redraw)
        top_bar.addWidget(self.log_cb)

        top_bar.addWidget(QtWidgets.QLabel("Colormap:"))
        self.cmap_combo = QtWidgets.QComboBox()
        self.cmap_combo.addItems(["viridis", "inferno", "plasma", "magma", "gray", "turbo"])
        self.cmap_combo.currentTextChanged.connect(self._redraw)
        top_bar.addWidget(self.cmap_combo)

        top_bar.addStretch()

        undo_btn = QtWidgets.QPushButton("Remove Last Port")
        undo_btn.clicked.connect(self._remove_last)
        top_bar.addWidget(undo_btn)

        clear_btn = QtWidgets.QPushButton("Clear All Ports")
        clear_btn.clicked.connect(self._clear_all)
        top_bar.addWidget(clear_btn)
        layout.addLayout(top_bar)

        # Matplotlib canvas
        self.fig = Figure(figsize=(9.0, 4.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, stretch=1)

        info = QtWidgets.QLabel(
            "Drag with the left mouse button to add a new output port ROI (minima included, maxima excluded). "
            "Use the toolbar zoom/pan tools to inspect closely (turn them off to draw again)."
        )
        info.setStyleSheet("color: #444; font-style: italic;")
        layout.addWidget(info)

        # Dialog buttons
        btn_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        btn_box.accepted.connect(self.accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

        self.selector = RectangleSelector(
            self.ax,
            self._on_select,
            useblit=True,
            button=[1],
            minspanx=0.1,
            minspany=0.1,
            spancoords="data",
            interactive=False,
            props=dict(facecolor="white", edgecolor="white", alpha=0.25),
        )
        self._cbar = None
        self._redraw()

    def _on_select(self, eclick, erelease):
        if (
            self.toolbar.mode
            or None in (eclick.xdata, eclick.ydata, erelease.xdata, erelease.ydata)
        ):
            return
        h, w = self.image_2d.shape
        x1 = int(max(0, min(w, math.floor(min(eclick.xdata, erelease.xdata) + 0.5))))
        x2 = int(max(0, min(w, math.ceil(max(eclick.xdata, erelease.xdata) + 0.5))))
        y1 = int(max(0, min(h, math.floor(min(eclick.ydata, erelease.ydata) + 0.5))))
        y2 = int(max(0, min(h, math.ceil(max(eclick.ydata, erelease.ydata) + 0.5))))
        if x2 <= x1 or y2 <= y1:
            return

        next_idx = len(self.ports) + 1
        self.ports.append({
            "name": f"Output port {next_idx}",
            "roi": [x1, x2, y1, y2],
            "use_roi": True,
            "visible": True,
            "absent_file": "",
            "present_file": "",
        })
        self._redraw()

    def _remove_last(self):
        if self.ports:
            self.ports.pop()
            self._redraw()

    def _clear_all(self):
        self.ports.clear()
        self._redraw()

    def _redraw(self):
        self.ax.clear()
        h, w = self.image_2d.shape
        if self.log_cb.isChecked():
            display_img = np.ma.masked_less(self.image_2d, 1.0)
            finite_vals = self.image_2d[np.isfinite(self.image_2d)]
            vmax = max(2.0, float(finite_vals.max())) if finite_vals.size else 2.0
            norm = LogNorm(vmin=1.0, vmax=vmax)
            cbar_label = "Summed counts"
        else:
            display_img = self.image_2d
            norm = None
            cbar_label = "Summed counts"

        im = self.ax.imshow(
            display_img,
            origin="lower",
            extent=(-0.5, w - 0.5, -0.5, h - 0.5),
            cmap=self.cmap_combo.currentText(),
            norm=norm,
            interpolation="nearest",
            aspect="equal",
        )
        cax = self.ax.inset_axes([1.015, 0.0, 0.022, 1.0])
        self._cbar = self.fig.colorbar(im, cax=cax, label=cbar_label)

        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        legend_handles = []
        for i, port in enumerate(self.ports):
            if not port.get("use_roi", True):
                continue
            x1, x2, y1, y2 = port["roi"]
            col = colors[i % len(colors)]
            rect = Rectangle(
                (x1 - 0.5, y1 - 0.5),
                x2 - x1,
                y2 - y1,
                linewidth=1.8,
                edgecolor=col,
                facecolor="none",
            )
            self.ax.add_patch(rect)
            self.ax.text(
                x2 + 1.5,
                y2 + 1.5,
                str(i + 1),
                color="white",
                fontsize=8.5,
                fontweight="bold",
                ha="left",
                va="bottom",
                clip_on=True,
                bbox=dict(facecolor=col, alpha=0.85, pad=1.2, edgecolor="none"),
            )
            legend_handles.append(
                Patch(facecolor="none", edgecolor=col, linewidth=1.8, label=f"{i + 1}: {port['name']}")
            )

        self.ax.set_title(f"Summed Detector Image \u2014 {len(self.ports)} port(s) defined")
        self.ax.set_xlabel("X pixel")
        self.ax.set_ylabel("Y pixel")
        if legend_handles:
            self.ax.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.18),
                ncol=min(len(legend_handles), 3),
                frameon=False,
                fontsize=8.5,
                handlelength=1.4,
                columnspacing=1.2,
            )
        self.fig.subplots_adjust(left=0.08, right=0.87, top=0.91, bottom=0.23)
        self.canvas.draw_idle()


# =============================================================================
# MAIN APPLICATION WINDOW
# =============================================================================
class PortPlotStudio(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Publication Plot Studio \u2014 Multi-Port Scan Editor")
        self.resize(1440, 900)

        self.cache = NpzCache()
        self._updating_ui = False
        self.ports = load_default_ports()

        self._build_ui()
        self._refresh_port_list(select_index=0)
        self.redraw()

    # -------------------------------------------------------------------------
    # UI CONSTRUCTION
    # -------------------------------------------------------------------------
    def _build_ui(self):
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # LEFT PANEL: Scrollable Tabbed Editor
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setMinimumWidth(410)
        self.tabs.setMaximumWidth(540)

        self.tabs.addTab(self._wrap_scroll(self._build_data_ports_tab()), "Data & Ports")
        self.tabs.addTab(self._wrap_scroll(self._build_range_layout_tab()), "Range & Layout")
        self.tabs.addTab(self._wrap_scroll(self._build_text_fonts_tab()), "Text & Fonts")
        self.tabs.addTab(self._wrap_scroll(self._build_curves_style_tab()), "Curves & Axes")
        self.tabs.addTab(self._wrap_scroll(self._build_export_tab()), "Export & Style")

        splitter.addWidget(self.tabs)

        # RIGHT PANEL: Matplotlib Toolbar + True-to-Scale Preview Canvas
        right_widget = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 4, 4, 4)

        self.fig = Figure(figsize=(7.5, 4.1), dpi=110)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        # Top bar above canvas (toolbar + quick CSV export + preview zoom)
        bar_row = QtWidgets.QHBoxLayout()
        bar_row.addWidget(self.toolbar, stretch=1)
        self.quick_csv_btn = QtWidgets.QPushButton("Export CSV...")
        self.quick_csv_btn.setToolTip("Export the currently plotted scan data to a CSV file")
        self.quick_csv_btn.clicked.connect(self._export_current_csv)
        bar_row.addWidget(self.quick_csv_btn)
        bar_row.addWidget(QtWidgets.QLabel("Preview Scale:"))
        self.preview_zoom = QtWidgets.QComboBox()
        self.preview_zoom.addItems(["Fit Window", "75%", "100%", "125%", "150%"])
        self.preview_zoom.setCurrentText("100%")
        self.preview_zoom.currentTextChanged.connect(self._update_canvas_size)
        bar_row.addWidget(self.preview_zoom)
        right_layout.addLayout(bar_row)

        self.canvas_scroll = QtWidgets.QScrollArea()
        self.canvas_scroll.setWidgetResizable(True)
        self.canvas_scroll.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.canvas_scroll.setStyleSheet("QScrollArea { background-color: #e5e5e5; }")

        self.canvas_holder = QtWidgets.QWidget()
        self.canvas_holder.setStyleSheet("background-color: #e5e5e5;")
        holder_layout = QtWidgets.QVBoxLayout(self.canvas_holder)
        holder_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        holder_layout.addWidget(self.canvas)
        self.canvas_scroll.setWidget(self.canvas_holder)

        right_layout.addWidget(self.canvas_scroll, stretch=1)
        splitter.addWidget(right_widget)
        splitter.setSizes([450, 990])

    @staticmethod
    def _wrap_scroll(widget):
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(widget)
        return scroll

    def _build_data_ports_tab(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        # --- Global NPZ Files ---
        file_group = QtWidgets.QGroupBox("Default Scan Files (.npz)")
        fg = QtWidgets.QGridLayout(file_group)

        self.absent_edit = QtWidgets.QLineEdit(DEFAULT_ABSENT_FILE)
        self.absent_edit.editingFinished.connect(self.redraw)
        btn_abs = QtWidgets.QPushButton("Browse...")
        btn_abs.clicked.connect(lambda: self._browse_file(self.absent_edit))

        self.present_edit = QtWidgets.QLineEdit(DEFAULT_PRESENT_FILE)
        self.present_edit.editingFinished.connect(self.redraw)
        btn_pre = QtWidgets.QPushButton("Browse...")
        btn_pre.clicked.connect(lambda: self._browse_file(self.present_edit))

        fg.addWidget(QtWidgets.QLabel("Object absent:"), 0, 0)
        fg.addWidget(self.absent_edit, 0, 1)
        fg.addWidget(btn_abs, 0, 2)
        fg.addWidget(QtWidgets.QLabel("Object present:"), 1, 0)
        fg.addWidget(self.present_edit, 1, 1)
        fg.addWidget(btn_pre, 1, 2)
        layout.addWidget(file_group)

        # --- Interactive ROI Picker ---
        pick_btn = QtWidgets.QPushButton("Draw / Edit All Port ROIs on Detector Image...")
        pick_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        pick_btn.clicked.connect(self._open_roi_picker)
        layout.addWidget(pick_btn)

        # --- Ports List ---
        port_group = QtWidgets.QGroupBox("Ports (check boxes to include in multi-port view)")
        pg = QtWidgets.QVBoxLayout(port_group)

        self.port_list = QtWidgets.QListWidget()
        self.port_list.setMinimumHeight(140)
        self.port_list.currentRowChanged.connect(self._on_port_selected)
        self.port_list.itemChanged.connect(self._on_port_item_changed)
        pg.addWidget(self.port_list)

        btn_row = QtWidgets.QHBoxLayout()
        add_btn = QtWidgets.QPushButton("+ Add Port")
        add_btn.clicked.connect(self._add_port)
        dup_btn = QtWidgets.QPushButton("Duplicate")
        dup_btn.clicked.connect(self._duplicate_port)
        rem_btn = QtWidgets.QPushButton("- Remove")
        rem_btn.clicked.connect(self._remove_port)
        up_btn = QtWidgets.QPushButton("Up")
        up_btn.clicked.connect(lambda: self._move_port(-1))
        dn_btn = QtWidgets.QPushButton("Down")
        dn_btn.clicked.connect(lambda: self._move_port(1))
        for b in (add_btn, dup_btn, rem_btn, up_btn, dn_btn):
            btn_row.addWidget(b)
        pg.addLayout(btn_row)
        layout.addWidget(port_group)

        # --- Selected Port Properties ---
        edit_group = QtWidgets.QGroupBox("Selected Port Settings")
        eg = QtWidgets.QGridLayout(edit_group)

        self.port_name_edit = QtWidgets.QLineEdit()
        self.port_name_edit.textChanged.connect(self._apply_port_edits)
        eg.addWidget(QtWidgets.QLabel("Port Title:"), 0, 0)
        eg.addWidget(self.port_name_edit, 0, 1, 1, 3)

        self.port_use_roi_cb = QtWidgets.QCheckBox("Integrate ROI from images.npy (uncheck to use roi_counts.npy)")
        self.port_use_roi_cb.toggled.connect(self._apply_port_edits)
        eg.addWidget(self.port_use_roi_cb, 1, 0, 1, 4)

        self.roi_spins = []
        for idx, lbl in enumerate(("x1", "x2", "y1", "y2")):
            sp = QtWidgets.QSpinBox()
            sp.setRange(0, 100000)
            sp.valueChanged.connect(self._apply_port_edits)
            self.roi_spins.append(sp)
            row = 2 + idx // 2
            col = (idx % 2) * 2
            eg.addWidget(QtWidgets.QLabel(f"{lbl}:"), row, col)
            eg.addWidget(sp, row, col + 1)

        eg.addWidget(QtWidgets.QLabel("Override absent file:"), 4, 0)
        self.port_abs_edit = QtWidgets.QLineEdit()
        self.port_abs_edit.setPlaceholderText("(uses default above)")
        self.port_abs_edit.editingFinished.connect(self._apply_port_edits)
        btn_pa = QtWidgets.QPushButton("...")
        btn_pa.setFixedWidth(32)
        btn_pa.clicked.connect(lambda: self._browse_file(self.port_abs_edit, self._apply_port_edits))
        eg.addWidget(self.port_abs_edit, 4, 1, 1, 2)
        eg.addWidget(btn_pa, 4, 3)

        eg.addWidget(QtWidgets.QLabel("Override present file:"), 5, 0)
        self.port_pre_edit = QtWidgets.QLineEdit()
        self.port_pre_edit.setPlaceholderText("(uses default above)")
        self.port_pre_edit.editingFinished.connect(self._apply_port_edits)
        btn_pp = QtWidgets.QPushButton("...")
        btn_pp.setFixedWidth(32)
        btn_pp.clicked.connect(lambda: self._browse_file(self.port_pre_edit, self._apply_port_edits))
        eg.addWidget(self.port_pre_edit, 5, 1, 1, 2)
        eg.addWidget(btn_pp, 5, 3)

        layout.addWidget(edit_group)
        layout.addStretch()
        return w

    def _build_range_layout_tab(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        # --- Multi-Port Layout ---
        lay_group = QtWidgets.QGroupBox("Multi-Port View & Layout")
        lg = QtWidgets.QGridLayout(lay_group)

        self.view_mode_combo = QtWidgets.QComboBox()
        self.view_mode_combo.addItems([
            "All Ports \u2014 Stacked (1 column)",
            "All Ports \u2014 Grid",
            "Single Port (Selected)",
        ])
        self.view_mode_combo.currentTextChanged.connect(self.redraw)

        self.grid_cols_spin = QtWidgets.QSpinBox()
        self.grid_cols_spin.setRange(1, 6)
        self.grid_cols_spin.setValue(2)
        self.grid_cols_spin.valueChanged.connect(self.redraw)

        self.share_x_cb = QtWidgets.QCheckBox("Share X-axis in stacked/grid view")
        self.share_x_cb.setChecked(True)
        self.share_x_cb.toggled.connect(self.redraw)

        self.share_y_cb = QtWidgets.QCheckBox("Share Y-axis scale across all ports")
        self.share_y_cb.setChecked(False)
        self.share_y_cb.toggled.connect(self.redraw)

        self.panel_labels_cb = QtWidgets.QCheckBox("Add panel labels (a), (b), (c)...")
        self.panel_labels_cb.setChecked(False)
        self.panel_labels_cb.toggled.connect(self.redraw)

        lg.addWidget(QtWidgets.QLabel("Display Mode:"), 0, 0)
        lg.addWidget(self.view_mode_combo, 0, 1)
        lg.addWidget(QtWidgets.QLabel("Grid Columns:"), 1, 0)
        lg.addWidget(self.grid_cols_spin, 1, 1)
        lg.addWidget(self.share_x_cb, 2, 0, 1, 2)
        lg.addWidget(self.share_y_cb, 3, 0, 1, 2)
        lg.addWidget(self.panel_labels_cb, 4, 0, 1, 2)
        layout.addWidget(lay_group)

        # --- X / Y Ranges ---
        rng_group = QtWidgets.QGroupBox("Axis Ranges")
        rg = QtWidgets.QGridLayout(rng_group)

        self.auto_x_cb = QtWidgets.QCheckBox("Auto X range")
        self.auto_x_cb.setChecked(False)
        self.auto_x_cb.toggled.connect(self.redraw)

        self.xmin_spin = self._dspin(-1e6, 1e6, 35.5, 0.1, 4)
        self.xmax_spin = self._dspin(-1e6, 1e6, 39.0, 0.1, 4)

        self.auto_y_cb = QtWidgets.QCheckBox("Auto Y range")
        self.auto_y_cb.setChecked(True)
        self.auto_y_cb.toggled.connect(self.redraw)

        self.ymin_spin = self._dspin(-1e9, 1e9, 0.0, 100.0, 1)
        self.ymax_spin = self._dspin(-1e9, 1e9, 4500.0, 100.0, 1)

        self.x_margin_spin = self._dspin(0.0, 0.25, 0.015, 0.005, 3)

        rg.addWidget(self.auto_x_cb, 0, 0, 1, 4)
        rg.addWidget(QtWidgets.QLabel("X min:"), 1, 0)
        rg.addWidget(self.xmin_spin, 1, 1)
        rg.addWidget(QtWidgets.QLabel("X max:"), 1, 2)
        rg.addWidget(self.xmax_spin, 1, 3)

        rg.addWidget(self.auto_y_cb, 2, 0, 1, 4)
        rg.addWidget(QtWidgets.QLabel("Y min:"), 3, 0)
        rg.addWidget(self.ymin_spin, 3, 1)
        rg.addWidget(QtWidgets.QLabel("Y max:"), 3, 2)
        rg.addWidget(self.ymax_spin, 3, 3)

        rg.addWidget(QtWidgets.QLabel("X padding:"), 4, 0)
        rg.addWidget(self.x_margin_spin, 4, 1)
        layout.addWidget(rng_group)

        # --- Figure Physical Size & Margins ---
        dim_group = QtWidgets.QGroupBox("Figure Dimensions & Spacing")
        dg = QtWidgets.QGridLayout(dim_group)

        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItem("Custom")
        self.preset_combo.addItems(list(FIGURE_PRESETS.keys()))
        self.preset_combo.currentTextChanged.connect(self._apply_preset)

        self.fig_w_spin = self._dspin(1.5, 24.0, 7.5, 0.1, 3)
        self.fig_h_spin = self._dspin(1.5, 24.0, 4.1, 0.1, 3)

        self.margin_left = self._dspin(0.02, 0.45, 0.12, 0.01, 3)
        self.margin_right = self._dspin(0.55, 0.99, 0.97, 0.01, 3)
        self.margin_bottom = self._dspin(0.02, 0.45, 0.15, 0.01, 3)
        self.margin_top = self._dspin(0.50, 0.99, 0.80, 0.01, 3)
        self.hspace_spin = self._dspin(0.0, 1.5, 0.35, 0.02, 2)
        self.wspace_spin = self._dspin(0.0, 1.5, 0.25, 0.02, 2)

        dg.addWidget(QtWidgets.QLabel("Size Preset:"), 0, 0)
        dg.addWidget(self.preset_combo, 0, 1, 1, 3)
        dg.addWidget(QtWidgets.QLabel("Width (in):"), 1, 0)
        dg.addWidget(self.fig_w_spin, 1, 1)
        dg.addWidget(QtWidgets.QLabel("Height (in):"), 1, 2)
        dg.addWidget(self.fig_h_spin, 1, 3)

        dg.addWidget(QtWidgets.QLabel("Left:"), 2, 0)
        dg.addWidget(self.margin_left, 2, 1)
        dg.addWidget(QtWidgets.QLabel("Right:"), 2, 2)
        dg.addWidget(self.margin_right, 2, 3)
        dg.addWidget(QtWidgets.QLabel("Bottom:"), 3, 0)
        dg.addWidget(self.margin_bottom, 3, 1)
        dg.addWidget(QtWidgets.QLabel("Top:"), 3, 2)
        dg.addWidget(self.margin_top, 3, 3)
        dg.addWidget(QtWidgets.QLabel("V-Gap (hspace):"), 4, 0)
        dg.addWidget(self.hspace_spin, 4, 1)
        dg.addWidget(QtWidgets.QLabel("H-Gap (wspace):"), 4, 2)
        dg.addWidget(self.wspace_spin, 4, 3)
        layout.addWidget(dim_group)

        layout.addStretch()
        return w

    def _build_text_fonts_tab(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        # --- Text Strings ---
        txt_group = QtWidgets.QGroupBox("Editable Text (LaTeX math like $I_0$ supported)")
        tg = QtWidgets.QGridLayout(txt_group)

        self.suptitle_edit = QtWidgets.QLineEdit("")
        self.suptitle_edit.setPlaceholderText("Optional overall figure title (leave blank for port titles)")
        self.suptitle_edit.textChanged.connect(self.redraw)

        self.xlabel_edit = QtWidgets.QLineEdit("Beryllium-wedge position (mm)")
        self.xlabel_edit.textChanged.connect(self.redraw)

        self.ylabel_edit = QtWidgets.QLineEdit("Detected photon counts")
        self.ylabel_edit.textChanged.connect(self.redraw)

        self.leg1_edit = QtWidgets.QLineEdit("Object absent")
        self.leg1_edit.textChanged.connect(self.redraw)

        self.leg2_edit = QtWidgets.QLineEdit("Object present")
        self.leg2_edit.textChanged.connect(self.redraw)

        tg.addWidget(QtWidgets.QLabel("Figure Title:"), 0, 0)
        tg.addWidget(self.suptitle_edit, 0, 1)
        tg.addWidget(QtWidgets.QLabel("X-Axis Label:"), 1, 0)
        tg.addWidget(self.xlabel_edit, 1, 1)
        tg.addWidget(QtWidgets.QLabel("Y-Axis Label:"), 2, 0)
        tg.addWidget(self.ylabel_edit, 2, 1)
        tg.addWidget(QtWidgets.QLabel("Curve 1 Label:"), 3, 0)
        tg.addWidget(self.leg1_edit, 3, 1)
        tg.addWidget(QtWidgets.QLabel("Curve 2 Label:"), 4, 0)
        tg.addWidget(self.leg2_edit, 4, 1)
        layout.addWidget(txt_group)

        # --- Fonts & Sizes ---
        font_group = QtWidgets.QGroupBox("Typography & Font Sizes (pt)")
        fg = QtWidgets.QGridLayout(font_group)

        self.font_family_combo = QtWidgets.QComboBox()
        self.font_family_combo.addItems(FONT_FAMILIES)
        self.font_family_combo.currentTextChanged.connect(self.redraw)

        self.title_size_spin = self._dspin(5.0, 36.0, 12.5, 0.5, 1)
        self.title_bold_cb = QtWidgets.QCheckBox("Bold titles")
        self.title_bold_cb.setChecked(True)
        self.title_bold_cb.toggled.connect(self.redraw)

        self.label_size_spin = self._dspin(5.0, 32.0, 11.0, 0.5, 1)
        self.label_bold_cb = QtWidgets.QCheckBox("Bold axis labels")
        self.label_bold_cb.setChecked(False)
        self.label_bold_cb.toggled.connect(self.redraw)

        self.tick_size_spin = self._dspin(5.0, 28.0, 10.0, 0.5, 1)
        self.legend_size_spin = self._dspin(5.0, 28.0, 10.5, 0.5, 1)
        self.title_pad_spin = self._dspin(0.0, 60.0, 24.0, 1.0, 1)

        fg.addWidget(QtWidgets.QLabel("Font Family:"), 0, 0)
        fg.addWidget(self.font_family_combo, 0, 1, 1, 2)
        fg.addWidget(QtWidgets.QLabel("Title Size:"), 1, 0)
        fg.addWidget(self.title_size_spin, 1, 1)
        fg.addWidget(self.title_bold_cb, 1, 2)
        fg.addWidget(QtWidgets.QLabel("Axis Label Size:"), 2, 0)
        fg.addWidget(self.label_size_spin, 2, 1)
        fg.addWidget(self.label_bold_cb, 2, 2)
        fg.addWidget(QtWidgets.QLabel("Tick Size:"), 3, 0)
        fg.addWidget(self.tick_size_spin, 3, 1)
        fg.addWidget(QtWidgets.QLabel("Legend Size:"), 4, 0)
        fg.addWidget(self.legend_size_spin, 4, 1)
        fg.addWidget(QtWidgets.QLabel("Title Pad (pt):"), 5, 0)
        fg.addWidget(self.title_pad_spin, 5, 1)
        layout.addWidget(font_group)

        # --- Legend Controls ---
        leg_group = QtWidgets.QGroupBox("Legend")
        lg = QtWidgets.QGridLayout(leg_group)

        self.show_legend_cb = QtWidgets.QCheckBox("Show Legend")
        self.show_legend_cb.setChecked(True)
        self.show_legend_cb.toggled.connect(self.redraw)

        self.shared_legend_cb = QtWidgets.QCheckBox("Single shared legend at top (multi-port)")
        self.shared_legend_cb.setChecked(True)
        self.shared_legend_cb.toggled.connect(self.redraw)

        self.legend_frame_cb = QtWidgets.QCheckBox("Draw legend box frame")
        self.legend_frame_cb.setChecked(False)
        self.legend_frame_cb.toggled.connect(self.redraw)

        self.legend_ncol_spin = QtWidgets.QSpinBox()
        self.legend_ncol_spin.setRange(1, 4)
        self.legend_ncol_spin.setValue(2)
        self.legend_ncol_spin.valueChanged.connect(self.redraw)

        self.legend_x_spin = self._dspin(-0.5, 1.5, 0.50, 0.02, 2)
        self.legend_y_spin = self._dspin(-0.5, 1.5, 1.03, 0.01, 2)

        lg.addWidget(self.show_legend_cb, 0, 0, 1, 2)
        lg.addWidget(self.shared_legend_cb, 1, 0, 1, 4)
        lg.addWidget(self.legend_frame_cb, 2, 0, 1, 2)
        lg.addWidget(QtWidgets.QLabel("Columns:"), 2, 2)
        lg.addWidget(self.legend_ncol_spin, 2, 3)
        lg.addWidget(QtWidgets.QLabel("Anchor X:"), 3, 0)
        lg.addWidget(self.legend_x_spin, 3, 1)
        lg.addWidget(QtWidgets.QLabel("Anchor Y:"), 3, 2)
        lg.addWidget(self.legend_y_spin, 3, 3)
        layout.addWidget(leg_group)

        layout.addStretch()
        return w

    def _build_curves_style_tab(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        # --- Curve 1 (Object Absent) ---
        self.c1 = self._build_curve_box(
            "Curve 1 (Object absent)", "#1f77b4", "o", "-", 1.2, 3.8
        )
        layout.addWidget(self.c1["box"])

        # --- Curve 2 (Object Present) ---
        self.c2 = self._build_curve_box(
            "Curve 2 (Object present)", "#d95319", "s", "-", 1.2, 3.8
        )
        layout.addWidget(self.c2["box"])

        # --- Error Bars ---
        err_group = QtWidgets.QGroupBox("Error Bars (Poisson \u221aN)")
        eg = QtWidgets.QGridLayout(err_group)
        self.errbar_cb = QtWidgets.QCheckBox("Show Poisson \u221aN error bars")
        self.errbar_cb.setChecked(False)
        self.errbar_cb.toggled.connect(self.redraw)
        self.errcap_spin = self._dspin(0.0, 10.0, 2.0, 0.5, 1)
        eg.addWidget(self.errbar_cb, 0, 0, 1, 2)
        eg.addWidget(QtWidgets.QLabel("Cap size:"), 1, 0)
        eg.addWidget(self.errcap_spin, 1, 1)
        layout.addWidget(err_group)

        # --- Axes, Ticks & Grid ---
        ax_group = QtWidgets.QGroupBox("Axes, Ticks, Spines & Grid")
        ag = QtWidgets.QGridLayout(ax_group)

        self.tick_dir_combo = QtWidgets.QComboBox()
        self.tick_dir_combo.addItems(TICK_DIRS)
        self.tick_dir_combo.currentTextChanged.connect(self.redraw)

        self.top_right_ticks_cb = QtWidgets.QCheckBox("Top & right ticks")
        self.top_right_ticks_cb.setChecked(True)
        self.top_right_ticks_cb.toggled.connect(self.redraw)

        self.minor_ticks_cb = QtWidgets.QCheckBox("Minor ticks")
        self.minor_ticks_cb.setChecked(False)
        self.minor_ticks_cb.toggled.connect(self.redraw)

        self.spine_lw_spin = self._dspin(0.2, 4.0, 0.8, 0.1, 2)
        self.bg_color_btn = ColorButton("#ffffff")
        self.bg_color_btn.colorChanged.connect(self.redraw)

        self.grid_cb = QtWidgets.QCheckBox("Show grid")
        self.grid_cb.setChecked(True)
        self.grid_cb.toggled.connect(self.redraw)

        self.grid_color_btn = ColorButton("#d9d9d9")
        self.grid_color_btn.colorChanged.connect(self.redraw)
        self.grid_lw_spin = self._dspin(0.1, 3.0, 0.6, 0.1, 2)
        self.grid_ls_combo = QtWidgets.QComboBox()
        self.grid_ls_combo.addItems(["-", "--", ":", "-."])
        self.grid_ls_combo.currentTextChanged.connect(self.redraw)

        ag.addWidget(QtWidgets.QLabel("Tick Direction:"), 0, 0)
        ag.addWidget(self.tick_dir_combo, 0, 1)
        ag.addWidget(self.top_right_ticks_cb, 0, 2)
        ag.addWidget(self.minor_ticks_cb, 1, 0)
        ag.addWidget(QtWidgets.QLabel("Spine Width:"), 1, 1)
        ag.addWidget(self.spine_lw_spin, 1, 2)
        ag.addWidget(QtWidgets.QLabel("Axes Background:"), 2, 0)
        ag.addWidget(self.bg_color_btn, 2, 1)
        ag.addWidget(self.grid_cb, 3, 0)
        ag.addWidget(QtWidgets.QLabel("Grid Color:"), 3, 1)
        ag.addWidget(self.grid_color_btn, 3, 2)
        ag.addWidget(QtWidgets.QLabel("Grid Width:"), 4, 0)
        ag.addWidget(self.grid_lw_spin, 4, 1)
        ag.addWidget(self.grid_ls_combo, 4, 2)
        layout.addWidget(ax_group)

        layout.addStretch()
        return w

    def _build_curve_box(self, title, color, marker, linestyle, lw, ms):
        box = QtWidgets.QGroupBox(title)
        g = QtWidgets.QGridLayout(box)

        show_cb = QtWidgets.QCheckBox("Visible")
        show_cb.setChecked(True)
        show_cb.toggled.connect(self.redraw)

        col_btn = ColorButton(color)
        col_btn.colorChanged.connect(self.redraw)

        mk_combo = QtWidgets.QComboBox()
        mk_combo.addItems(MARKERS)
        mk_combo.setCurrentText(marker)
        mk_combo.currentTextChanged.connect(self.redraw)

        ls_combo = QtWidgets.QComboBox()
        ls_combo.addItems(LINESTYLES)
        ls_combo.setCurrentText(linestyle)
        ls_combo.currentTextChanged.connect(self.redraw)

        lw_spin = self._dspin(0.0, 10.0, lw, 0.2, 2)
        ms_spin = self._dspin(0.0, 20.0, ms, 0.3, 2)
        alpha_spin = self._dspin(0.05, 1.0, 1.0, 0.05, 2)

        g.addWidget(show_cb, 0, 0)
        g.addWidget(QtWidgets.QLabel("Color:"), 0, 1)
        g.addWidget(col_btn, 0, 2, 1, 2)

        g.addWidget(QtWidgets.QLabel("Marker:"), 1, 0)
        g.addWidget(mk_combo, 1, 1)
        g.addWidget(QtWidgets.QLabel("Marker Size:"), 1, 2)
        g.addWidget(ms_spin, 1, 3)

        g.addWidget(QtWidgets.QLabel("Line Style:"), 2, 0)
        g.addWidget(ls_combo, 2, 1)
        g.addWidget(QtWidgets.QLabel("Line Width:"), 2, 2)
        g.addWidget(lw_spin, 2, 3)

        g.addWidget(QtWidgets.QLabel("Opacity:"), 3, 0)
        g.addWidget(alpha_spin, 3, 1)

        return {
            "box": box, "show": show_cb, "color": col_btn,
            "marker": mk_combo, "ls": ls_combo,
            "lw": lw_spin, "ms": ms_spin, "alpha": alpha_spin,
        }

    def _build_export_tab(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)

        exp_group = QtWidgets.QGroupBox("Publication Export")
        eg = QtWidgets.QGridLayout(exp_group)

        self.export_dpi_spin = QtWidgets.QSpinBox()
        self.export_dpi_spin.setRange(72, 1200)
        self.export_dpi_spin.setValue(600)

        self.export_fmt_combo = QtWidgets.QComboBox()
        self.export_fmt_combo.addItems(["pdf", "png", "svg", "eps"])

        self.transparent_cb = QtWidgets.QCheckBox("Transparent background")
        self.transparent_cb.setChecked(False)

        save_cur_btn = QtWidgets.QPushButton("Save Current Figure...")
        save_cur_btn.setStyleSheet("font-weight: bold; padding: 7px;")
        save_cur_btn.clicked.connect(self._export_current)

        batch_btn = QtWidgets.QPushButton("Batch Export Every Port Individually...")
        batch_btn.setStyleSheet("padding: 7px;")
        batch_btn.clicked.connect(self._export_all_individually)

        eg.addWidget(QtWidgets.QLabel("Format (Batch):"), 0, 0)
        eg.addWidget(self.export_fmt_combo, 0, 1)
        eg.addWidget(QtWidgets.QLabel("DPI (Raster):"), 1, 0)
        eg.addWidget(self.export_dpi_spin, 1, 1)
        eg.addWidget(self.transparent_cb, 2, 0, 1, 2)
        eg.addWidget(save_cur_btn, 3, 0, 1, 2)
        eg.addWidget(batch_btn, 4, 0, 1, 2)
        layout.addWidget(exp_group)

        # --- Data Export (.csv) ---
        csv_group = QtWidgets.QGroupBox("Data Export (.csv)")
        cg = QtWidgets.QGridLayout(csv_group)

        self.csv_layout_combo = QtWidgets.QComboBox()
        self.csv_layout_combo.addItems(CSV_LAYOUTS)

        self.csv_include_err_cb = QtWidgets.QCheckBox("Include Poisson \u221aN error column")
        self.csv_include_err_cb.setChecked(True)

        self.export_csv_btn = QtWidgets.QPushButton("Export Current Plot Data (.csv)...")
        self.export_csv_btn.setStyleSheet("font-weight: bold; padding: 7px;")
        self.export_csv_btn.clicked.connect(self._export_current_csv)

        self.batch_csv_btn = QtWidgets.QPushButton("Batch Export Every Port (.csv)...")
        self.batch_csv_btn.setStyleSheet("padding: 7px;")
        self.batch_csv_btn.clicked.connect(self._export_all_csv)

        cg.addWidget(QtWidgets.QLabel("CSV Layout:"), 0, 0)
        cg.addWidget(self.csv_layout_combo, 0, 1)
        cg.addWidget(self.csv_include_err_cb, 1, 0, 1, 2)
        cg.addWidget(self.export_csv_btn, 2, 0, 1, 2)
        cg.addWidget(self.batch_csv_btn, 3, 0, 1, 2)
        layout.addWidget(csv_group)

        # --- Save / Load Style Preset ---
        style_group = QtWidgets.QGroupBox("Save / Reuse Style & Ports (.json)")
        sg = QtWidgets.QVBoxLayout(style_group)
        save_json_btn = QtWidgets.QPushButton("Save Current Configuration (.json)...")
        save_json_btn.clicked.connect(self._save_config_json)
        load_json_btn = QtWidgets.QPushButton("Load Configuration (.json)...")
        load_json_btn.clicked.connect(self._load_config_json)
        sg.addWidget(save_json_btn)
        sg.addWidget(load_json_btn)
        layout.addWidget(style_group)

        layout.addStretch()
        return w

    def _dspin(self, mn, mx, val, step, decimals):
        sp = QtWidgets.QDoubleSpinBox()
        sp.setRange(mn, mx)
        sp.setSingleStep(step)
        sp.setDecimals(decimals)
        sp.setValue(val)
        sp.valueChanged.connect(self.redraw)
        return sp

    # -------------------------------------------------------------------------
    # PORT MANAGEMENT
    # -------------------------------------------------------------------------
    def _refresh_port_list(self, select_index=0):
        self._updating_ui = True
        self.port_list.clear()
        for p in self.ports:
            item = QtWidgets.QListWidgetItem(p["name"])
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            state = QtCore.Qt.CheckState.Checked if p.get("visible", True) else QtCore.Qt.CheckState.Unchecked
            item.setCheckState(state)
            self.port_list.addItem(item)
        self._updating_ui = False

        if self.ports:
            idx = max(0, min(select_index, len(self.ports) - 1))
            self.port_list.setCurrentRow(idx)
            self._on_port_selected(idx)

    def _on_port_selected(self, row):
        if row < 0 or row >= len(self.ports):
            return
        self._updating_ui = True
        p = self.ports[row]
        self.port_name_edit.setText(p["name"])
        self.port_use_roi_cb.setChecked(p.get("use_roi", True))
        for sp, val in zip(self.roi_spins, p["roi"]):
            sp.setValue(int(val))
            sp.setEnabled(p.get("use_roi", True))
        self.port_abs_edit.setText(p.get("absent_file", ""))
        self.port_pre_edit.setText(p.get("present_file", ""))
        self._updating_ui = False

        if self.view_mode_combo.currentText().startswith("Single"):
            self.redraw()

    def _on_port_item_changed(self, item):
        if self._updating_ui:
            return
        row = self.port_list.row(item)
        if 0 <= row < len(self.ports):
            self.ports[row]["visible"] = (item.checkState() == QtCore.Qt.CheckState.Checked)
            self.redraw()

    def _apply_port_edits(self):
        if self._updating_ui:
            return
        row = self.port_list.currentRow()
        if row < 0 or row >= len(self.ports):
            return
        p = self.ports[row]
        p["name"] = self.port_name_edit.text()
        p["use_roi"] = self.port_use_roi_cb.isChecked()
        p["roi"] = [sp.value() for sp in self.roi_spins]
        p["absent_file"] = self.port_abs_edit.text().strip()
        p["present_file"] = self.port_pre_edit.text().strip()

        for sp in self.roi_spins:
            sp.setEnabled(p["use_roi"])

        self._updating_ui = True
        self.port_list.item(row).setText(p["name"])
        self._updating_ui = False
        self.redraw()

    def _add_port(self):
        n = len(self.ports) + 1
        self.ports.append({
            "name": f"Output port {n}",
            "roi": [50, 120, 80, 150],
            "use_roi": True,
            "visible": True,
            "absent_file": "",
            "present_file": "",
        })
        self._refresh_port_list(select_index=len(self.ports) - 1)
        self.redraw()

    def _duplicate_port(self):
        row = self.port_list.currentRow()
        if 0 <= row < len(self.ports):
            p = dict(self.ports[row], roi=list(self.ports[row]["roi"]))
            p["name"] = f"Output port {len(self.ports) + 1}"
            self.ports.insert(row + 1, p)
            self._refresh_port_list(select_index=row + 1)
            self.redraw()

    def _remove_port(self):
        row = self.port_list.currentRow()
        if len(self.ports) > 1 and 0 <= row < len(self.ports):
            self.ports.pop(row)
            self._refresh_port_list(select_index=max(0, row - 1))
            self.redraw()

    def _move_port(self, delta):
        row = self.port_list.currentRow()
        new_row = row + delta
        if 0 <= row < len(self.ports) and 0 <= new_row < len(self.ports):
            self.ports[row], self.ports[new_row] = self.ports[new_row], self.ports[row]
            self._refresh_port_list(select_index=new_row)
            self.redraw()

    def _browse_file(self, line_edit, callback=None):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select Scan Archive", "", "NumPy Archives (*.npz);;All Files (*)"
        )
        if path:
            line_edit.setText(path)
            if callback:
                callback()
            else:
                self.redraw()

    def _open_roi_picker(self):
        abs_path = self.absent_edit.text().strip() or self.present_edit.text().strip()
        entry = self.cache.get(abs_path)
        if entry is None or "images" not in entry:
            QtWidgets.QMessageBox.warning(
                self,
                "No Detector Images Loaded",
                "Load an .npz scan file containing 'images.npy' in the Default Scan Files section first.",
            )
            return

        summed = entry["images"].sum(axis=0)
        dlg = ROIPickerDialog(summed, self.ports, parent=self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted and dlg.ports:
            self.ports = dlg.ports
            self._refresh_port_list(select_index=0)
            self.redraw()

    def _apply_preset(self, text):
        if text in FIGURE_PRESETS:
            w, h = FIGURE_PRESETS[text]
            self._updating_ui = True
            self.fig_w_spin.setValue(w)
            self.fig_h_spin.setValue(h)
            self._updating_ui = False
            self.redraw()

    # -------------------------------------------------------------------------
    # PLOTTING ENGINE
    # -------------------------------------------------------------------------
    def _get_x_range(self):
        if self.auto_x_cb.isChecked():
            return None
        return (self.xmin_spin.value(), self.xmax_spin.value())

    def _collect_port_traces(self, port, include_hidden_curves=False):
        """Return plotted traces for a port, shared by both plotting and CSV export."""
        abs_path = port.get("absent_file") or self.absent_edit.text().strip()
        pre_path = port.get("present_file") or self.present_edit.text().strip()
        use_roi = port.get("use_roi", True)
        roi = port.get("roi")
        x_range = self._get_x_range()

        pos_abs, cnt_abs = self.cache.get_trace(abs_path, use_roi=use_roi, roi=roi, x_range=x_range)
        pos_pre, cnt_pre = self.cache.get_trace(pre_path, use_roi=use_roi, roi=roi, x_range=x_range)

        series_specs = [
            ("absent", pos_abs, cnt_abs, self.c1, self.leg1_edit.text(), abs_path),
            ("present", pos_pre, cnt_pre, self.c2, self.leg2_edit.text(), pre_path),
        ]
        port_name = (port.get("name") or "").strip()
        if not port_name:
            try:
                port_idx = self.ports.index(port) + 1
            except ValueError:
                port_idx = 1
            port_name = f"Port {port_idx}"

        traces = []
        for series_key, pos, cnt, cfg, label, source_path in series_specs:
            if pos is None or len(pos) == 0:
                continue
            if not include_hidden_curves and not cfg["show"].isChecked():
                continue
            traces.append({
                "port_name": port_name,
                "series_key": series_key,
                "series_label": label.strip() or series_key,
                "cfg": cfg,
                "label": label,
                "positions": pos,
                "counts": cnt,
                "poisson_err": np.sqrt(np.clip(cnt, 0.0, None)),
                "use_roi": use_roi,
                "roi": list(roi) if roi is not None else None,
                "source_file": source_path,
            })
        return traces

    def _plot_single_axis(self, ax, port, show_xlabel=True, show_ylabel=True,
                          show_legend=True, panel_label=None):
        traces = self._collect_port_traces(port, include_hidden_curves=False)

        font_fam = self.font_family_combo.currentText()
        title_weight = "bold" if self.title_bold_cb.isChecked() else "normal"
        label_weight = "bold" if self.label_bold_cb.isChecked() else "normal"
        use_err = self.errbar_cb.isChecked()
        capsize = self.errcap_spin.value()

        ax.set_facecolor(self.bg_color_btn.color())

        has_any_data = False
        for trace in traces:
            pos = trace["positions"]
            cnt = trace["counts"]
            cfg = trace["cfg"]
            label = trace["label"]
            has_any_data = True
            mk = cfg["marker"].currentText()
            ls = cfg["ls"].currentText()
            kwargs = dict(
                color=cfg["color"].color(),
                marker=None if mk == "None" else mk,
                linestyle="None" if ls == "None" else ls,
                linewidth=cfg["lw"].value(),
                markersize=cfg["ms"].value(),
                alpha=cfg["alpha"].value(),
                label=label,
            )
            if use_err:
                ax.errorbar(pos, cnt, yerr=trace["poisson_err"], capsize=capsize, **kwargs)
            else:
                ax.plot(pos, cnt, **kwargs)

        if not has_any_data:
            ax.text(
                0.5, 0.5,
                "No scan data loaded yet.\nBrowse for your .npz file(s) in 'Data & Ports'.",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=self.label_size_spin.value(), color="#666666",
                fontfamily=font_fam,
            )

        # Port title
        title_text = port["name"]
        if panel_label:
            title_text = f"{panel_label} {title_text}"
        ax.set_title(
            title_text,
            fontsize=self.title_size_spin.value(),
            fontweight=title_weight,
            fontfamily=font_fam,
            pad=self.title_pad_spin.value() if show_legend else 8.0,
        )

        if show_xlabel:
            ax.set_xlabel(
                self.xlabel_edit.text(),
                fontsize=self.label_size_spin.value(),
                fontweight=label_weight,
                fontfamily=font_fam,
            )
        if show_ylabel:
            ax.set_ylabel(
                self.ylabel_edit.text(),
                fontsize=self.label_size_spin.value(),
                fontweight=label_weight,
                fontfamily=font_fam,
            )

        # Ticks, spines & grid
        ax.tick_params(
            direction=self.tick_dir_combo.currentText(),
            top=self.top_right_ticks_cb.isChecked(),
            right=self.top_right_ticks_cb.isChecked(),
            labelsize=self.tick_size_spin.value(),
        )
        for tick_lbl in ax.get_xticklabels() + ax.get_yticklabels():
            tick_lbl.set_fontfamily(font_fam)

        if self.minor_ticks_cb.isChecked():
            ax.minorticks_on()
            ax.tick_params(
                which="minor",
                direction=self.tick_dir_combo.currentText(),
                top=self.top_right_ticks_cb.isChecked(),
                right=self.top_right_ticks_cb.isChecked(),
            )
        else:
            ax.minorticks_off()

        for spine in ax.spines.values():
            spine.set_linewidth(self.spine_lw_spin.value())

        if self.grid_cb.isChecked():
            ax.grid(
                True,
                color=self.grid_color_btn.color(),
                linewidth=self.grid_lw_spin.value(),
                linestyle=self.grid_ls_combo.currentText(),
            )
        else:
            ax.grid(False)

        ax.margins(x=self.x_margin_spin.value())
        if not self.auto_y_cb.isChecked():
            ax.set_ylim(self.ymin_spin.value(), self.ymax_spin.value())

        if show_legend and self.show_legend_cb.isChecked() and has_any_data:
            leg = ax.legend(
                loc="lower center",
                bbox_to_anchor=(self.legend_x_spin.value(), self.legend_y_spin.value()),
                ncol=self.legend_ncol_spin.value(),
                frameon=self.legend_frame_cb.isChecked(),
                fontsize=self.legend_size_spin.value(),
                handlelength=2.4,
                columnspacing=1.8,
            )
            for txt in leg.get_texts():
                txt.set_fontfamily(font_fam)

    def _render_into_figure(self, fig, ports_to_draw, mode):
        fig.clear()
        fig.set_size_inches(self.fig_w_spin.value(), self.fig_h_spin.value(), forward=False)

        n = len(ports_to_draw)
        if n == 0:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Enable at least one port in 'Data & Ports'.",
                    ha="center", va="center")
            ax.axis("off")
            return

        if mode.startswith("Single") or n == 1:
            nrows, ncols = 1, 1
        elif "Stacked" in mode:
            nrows, ncols = n, 1
        else:
            ncols = min(self.grid_cols_spin.value(), n)
            nrows = math.ceil(n / ncols)

        share_x = self.share_x_cb.isChecked() and (nrows > 1)
        share_y = self.share_y_cb.isChecked() and (n > 1)
        use_shared_legend = (
            n > 1 and self.show_legend_cb.isChecked() and self.shared_legend_cb.isChecked()
        )

        axes = fig.subplots(nrows, ncols, sharex=share_x, sharey=share_y, squeeze=False)
        flat_axes = axes.ravel()

        for idx, ax in enumerate(flat_axes):
            if idx >= n:
                ax.set_visible(False)
                continue
            r, c = divmod(idx, ncols)
            is_bottom_row = (r == nrows - 1) or (idx + ncols >= n)
            show_x = True if not share_x else is_bottom_row
            show_y = True if not share_y else (c == 0)
            p_lbl = f"({chr(97 + idx)})" if (self.panel_labels_cb.isChecked() and n > 1) else None
            self._plot_single_axis(
                ax,
                ports_to_draw[idx],
                show_xlabel=show_x,
                show_ylabel=show_y,
                show_legend=(not use_shared_legend),
                panel_label=p_lbl,
            )

        # Shared figure-level legend for multi-port views
        if use_shared_legend:
            handles, labels = [], []
            for ax in flat_axes[:n]:
                h, l = ax.get_legend_handles_labels()
                if h:
                    handles, labels = h, l
                    break
            if handles:
                leg = fig.legend(
                    handles, labels,
                    loc="upper center",
                    bbox_to_anchor=(self.legend_x_spin.value(), min(self.legend_y_spin.value(), 0.99)),
                    ncol=self.legend_ncol_spin.value(),
                    frameon=self.legend_frame_cb.isChecked(),
                    fontsize=self.legend_size_spin.value(),
                    handlelength=2.4,
                    columnspacing=1.8,
                )
                font_fam = self.font_family_combo.currentText()
                for txt in leg.get_texts():
                    txt.set_fontfamily(font_fam)

        # Optional overall figure title
        suptitle = self.suptitle_edit.text().strip()
        if suptitle:
            fig.suptitle(
                suptitle,
                fontsize=self.title_size_spin.value() + 1.0,
                fontweight="bold" if self.title_bold_cb.isChecked() else "normal",
                fontfamily=self.font_family_combo.currentText(),
                y=0.985,
            )

        fig.subplots_adjust(
            left=self.margin_left.value(),
            right=self.margin_right.value(),
            bottom=self.margin_bottom.value(),
            top=self.margin_top.value(),
            hspace=self.hspace_spin.value(),
            wspace=self.wspace_spin.value(),
        )

    def _active_ports_for_view(self):
        mode = self.view_mode_combo.currentText()
        if mode.startswith("Single"):
            row = self.port_list.currentRow()
            if 0 <= row < len(self.ports):
                return [self.ports[row]], mode
            return self.ports[:1], mode
        return [p for p in self.ports if p.get("visible", True)], mode

    def redraw(self):
        if self._updating_ui:
            return
        ports_to_draw, mode = self._active_ports_for_view()
        self._render_into_figure(self.fig, ports_to_draw, mode)
        self._update_canvas_size()
        self.canvas.draw_idle()

    def _update_canvas_size(self):
        zoom_text = self.preview_zoom.currentText()
        if zoom_text == "Fit Window":
            self.canvas.setMinimumSize(200, 200)
            self.canvas.setMaximumSize(16777215, 16777215)
            self.canvas_scroll.setWidgetResizable(True)
        else:
            pct = float(zoom_text.replace("%", "")) / 100.0
            dpi = self.fig.get_dpi()
            w_px = int(self.fig_w_spin.value() * dpi * pct)
            h_px = int(self.fig_h_spin.value() * dpi * pct)
            self.canvas.setFixedSize(w_px, h_px)

    # -------------------------------------------------------------------------
    # EXPORT & JSON STYLE PERSISTENCE
    # -------------------------------------------------------------------------
    def _export_current(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Publication Figure",
            "ports_figure.pdf",
            "PDF Vector (*.pdf);;PNG High-DPI (*.png);;SVG Vector (*.svg);;EPS Vector (*.eps)",
        )
        if not path:
            return
        self.fig.savefig(
            path,
            dpi=self.export_dpi_spin.value(),
            bbox_inches="tight",
            transparent=self.transparent_cb.isChecked(),
        )
        self.statusBar().showMessage(f"Saved figure to {path}", 5000)

    def _export_all_individually(self):
        out_dir = QtWidgets.QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if not out_dir:
            return
        ext = self.export_fmt_combo.currentText()
        dpi = self.export_dpi_spin.value()
        transparent = self.transparent_cb.isChecked()
        visible_ports = [p for p in self.ports if p.get("visible", True)]

        temp_fig = Figure(figsize=(self.fig_w_spin.value(), self.fig_h_spin.value()), dpi=dpi)
        saved = 0
        for p in visible_ports:
            self._render_into_figure(temp_fig, [p], "Single Port (Selected)")
            safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in p["name"]).strip("_")
            out_path = Path(out_dir) / f"{safe_name or 'port'}.{ext}"
            temp_fig.savefig(out_path, dpi=dpi, bbox_inches="tight", transparent=transparent)
            saved += 1

        QtWidgets.QMessageBox.information(
            self, "Batch Export Complete", f"Exported {saved} port figure(s) to:\n{out_dir}"
        )

    def _export_current_csv(self):
        ports_to_export, _ = self._active_ports_for_view()
        traces = []
        for p in ports_to_export:
            traces.extend(self._collect_port_traces(p, include_hidden_curves=False))

        if not traces:
            QtWidgets.QMessageBox.warning(
                self,
                "No Plot Data to Export",
                "There is no plotted data to export for the currently visible port(s), curve(s), and X range.",
            )
            return

        if len(ports_to_export) == 1:
            default_name = f"{_safe_filename(ports_to_export[0]['name'], 'port')}.csv"
        else:
            default_name = "ports_data.csv"

        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Plot Data to CSV",
            default_name,
            "CSV Files (*.csv);;All Files (*)",
        )
        if not path:
            return

        out_path = Path(path)
        if not out_path.suffix:
            out_path = out_path.with_suffix(".csv")

        layout = self.csv_layout_combo.currentText()
        include_err = self.csv_include_err_cb.isChecked()
        try:
            row_count = write_traces_csv(out_path, traces, layout=layout, include_err=include_err)
        except OSError as exc:
            QtWidgets.QMessageBox.critical(
                self, "CSV Export Failed", f"Could not save CSV file:\n{exc}"
            )
            return

        self.statusBar().showMessage(f"Exported CSV data ({row_count} rows) to {out_path}", 5000)

    def _export_all_csv(self):
        visible_ports = [p for p in self.ports if p.get("visible", True)]
        port_traces = [
            (p, self._collect_port_traces(p, include_hidden_curves=False))
            for p in visible_ports
        ]
        non_empty = [(p, tr) for p, tr in port_traces if tr]
        if not non_empty:
            QtWidgets.QMessageBox.warning(
                self,
                "No Plot Data to Export",
                "There is no plotted data to export for the visible port(s), curve(s), and X range.",
            )
            return

        out_dir = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder for CSV Files"
        )
        if not out_dir:
            return

        layout = self.csv_layout_combo.currentText()
        include_err = self.csv_include_err_cb.isChecked()
        used_names = set()
        saved = 0
        try:
            for idx, (p, traces) in enumerate(non_empty):
                base_name = _safe_filename(p["name"], fallback=f"port_{idx + 1}")
                stem = base_name
                suffix = 2
                while stem.lower() in used_names:
                    stem = f"{base_name}_{suffix}"
                    suffix += 1
                used_names.add(stem.lower())
                out_path = Path(out_dir) / f"{stem}.csv"
                write_traces_csv(out_path, traces, layout=layout, include_err=include_err)
                saved += 1
        except OSError as exc:
            QtWidgets.QMessageBox.critical(
                self, "Batch CSV Export Failed", f"Could not save CSV file:\n{exc}"
            )
            return

        skipped = len(port_traces) - len(non_empty)
        msg = f"Exported {saved} port CSV file(s) to:\n{out_dir}"
        if skipped:
            msg += f"\n({skipped} port(s) had no data in the current range and were skipped.)"
        QtWidgets.QMessageBox.information(self, "Batch CSV Export Complete", msg)

    def _collect_config(self):
        def curve_dict(c):
            return {
                "show": c["show"].isChecked(), "color": c["color"].color(),
                "marker": c["marker"].currentText(), "ls": c["ls"].currentText(),
                "lw": c["lw"].value(), "ms": c["ms"].value(), "alpha": c["alpha"].value(),
            }

        return {
            "absent_file": self.absent_edit.text(),
            "present_file": self.present_edit.text(),
            "ports": self.ports,
            "view_mode": self.view_mode_combo.currentText(),
            "grid_cols": self.grid_cols_spin.value(),
            "share_x": self.share_x_cb.isChecked(),
            "share_y": self.share_y_cb.isChecked(),
            "panel_labels": self.panel_labels_cb.isChecked(),
            "auto_x": self.auto_x_cb.isChecked(),
            "xmin": self.xmin_spin.value(), "xmax": self.xmax_spin.value(),
            "auto_y": self.auto_y_cb.isChecked(),
            "ymin": self.ymin_spin.value(), "ymax": self.ymax_spin.value(),
            "x_margin": self.x_margin_spin.value(),
            "fig_w": self.fig_w_spin.value(), "fig_h": self.fig_h_spin.value(),
            "margins": [
                self.margin_left.value(), self.margin_right.value(),
                self.margin_bottom.value(), self.margin_top.value(),
                self.hspace_spin.value(), self.wspace_spin.value(),
            ],
            "suptitle": self.suptitle_edit.text(),
            "xlabel": self.xlabel_edit.text(), "ylabel": self.ylabel_edit.text(),
            "leg1": self.leg1_edit.text(), "leg2": self.leg2_edit.text(),
            "font_family": self.font_family_combo.currentText(),
            "title_size": self.title_size_spin.value(), "title_bold": self.title_bold_cb.isChecked(),
            "label_size": self.label_size_spin.value(), "label_bold": self.label_bold_cb.isChecked(),
            "tick_size": self.tick_size_spin.value(), "legend_size": self.legend_size_spin.value(),
            "title_pad": self.title_pad_spin.value(),
            "show_legend": self.show_legend_cb.isChecked(),
            "shared_legend": self.shared_legend_cb.isChecked(),
            "legend_frame": self.legend_frame_cb.isChecked(),
            "legend_ncol": self.legend_ncol_spin.value(),
            "legend_x": self.legend_x_spin.value(), "legend_y": self.legend_y_spin.value(),
            "c1": curve_dict(self.c1), "c2": curve_dict(self.c2),
            "errbar": self.errbar_cb.isChecked(), "errcap": self.errcap_spin.value(),
            "tick_dir": self.tick_dir_combo.currentText(),
            "top_right_ticks": self.top_right_ticks_cb.isChecked(),
            "minor_ticks": self.minor_ticks_cb.isChecked(),
            "spine_lw": self.spine_lw_spin.value(),
            "bg_color": self.bg_color_btn.color(),
            "grid": self.grid_cb.isChecked(), "grid_color": self.grid_color_btn.color(),
            "grid_lw": self.grid_lw_spin.value(), "grid_ls": self.grid_ls_combo.currentText(),
            "csv_layout": self.csv_layout_combo.currentText(),
            "csv_include_err": self.csv_include_err_cb.isChecked(),
        }

    def _save_config_json(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Style & Port Configuration", "plot_style.json", "JSON (*.json)"
        )
        if path:
            Path(path).write_text(json.dumps(self._collect_config(), indent=2), encoding="utf-8")
            self.statusBar().showMessage(f"Saved configuration to {path}", 4000)

    def _load_config_json(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load Style & Port Configuration", "", "JSON (*.json)"
        )
        if not path:
            return
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        self._updating_ui = True
        try:
            self.absent_edit.setText(cfg.get("absent_file", ""))
            self.present_edit.setText(cfg.get("present_file", ""))
            if "ports" in cfg:
                self.ports = cfg["ports"]
            self.view_mode_combo.setCurrentText(cfg.get("view_mode", self.view_mode_combo.currentText()))
            self.grid_cols_spin.setValue(cfg.get("grid_cols", 2))
            self.share_x_cb.setChecked(cfg.get("share_x", True))
            self.share_y_cb.setChecked(cfg.get("share_y", False))
            self.panel_labels_cb.setChecked(cfg.get("panel_labels", False))
            self.auto_x_cb.setChecked(cfg.get("auto_x", False))
            self.xmin_spin.setValue(cfg.get("xmin", 35.5))
            self.xmax_spin.setValue(cfg.get("xmax", 39.0))
            self.auto_y_cb.setChecked(cfg.get("auto_y", True))
            self.ymin_spin.setValue(cfg.get("ymin", 0.0))
            self.ymax_spin.setValue(cfg.get("ymax", 4500.0))
            self.x_margin_spin.setValue(cfg.get("x_margin", 0.015))
            self.fig_w_spin.setValue(cfg.get("fig_w", 7.5))
            self.fig_h_spin.setValue(cfg.get("fig_h", 4.1))
            if "margins" in cfg and len(cfg["margins"]) == 6:
                for sp, val in zip(
                    (self.margin_left, self.margin_right, self.margin_bottom,
                     self.margin_top, self.hspace_spin, self.wspace_spin),
                    cfg["margins"],
                ):
                    sp.setValue(val)
            self.suptitle_edit.setText(cfg.get("suptitle", ""))
            self.xlabel_edit.setText(cfg.get("xlabel", "Beryllium-wedge position (mm)"))
            self.ylabel_edit.setText(cfg.get("ylabel", "Detected photon counts"))
            self.leg1_edit.setText(cfg.get("leg1", "Object absent"))
            self.leg2_edit.setText(cfg.get("leg2", "Object present"))
            self.font_family_combo.setCurrentText(cfg.get("font_family", "DejaVu Sans"))
            self.title_size_spin.setValue(cfg.get("title_size", 12.5))
            self.title_bold_cb.setChecked(cfg.get("title_bold", True))
            self.label_size_spin.setValue(cfg.get("label_size", 11.0))
            self.label_bold_cb.setChecked(cfg.get("label_bold", False))
            self.tick_size_spin.setValue(cfg.get("tick_size", 10.0))
            self.legend_size_spin.setValue(cfg.get("legend_size", 10.5))
            self.title_pad_spin.setValue(cfg.get("title_pad", 24.0))
            self.show_legend_cb.setChecked(cfg.get("show_legend", True))
            self.shared_legend_cb.setChecked(cfg.get("shared_legend", True))
            self.legend_frame_cb.setChecked(cfg.get("legend_frame", False))
            self.legend_ncol_spin.setValue(cfg.get("legend_ncol", 2))
            self.legend_x_spin.setValue(cfg.get("legend_x", 0.50))
            self.legend_y_spin.setValue(cfg.get("legend_y", 1.03))
            for key, box in (("c1", self.c1), ("c2", self.c2)):
                if key in cfg:
                    d = cfg[key]
                    box["show"].setChecked(d.get("show", True))
                    box["color"].set_color(d.get("color", "#1f77b4"), emit=False)
                    box["marker"].setCurrentText(d.get("marker", "o"))
                    box["ls"].setCurrentText(d.get("ls", "-"))
                    box["lw"].setValue(d.get("lw", 1.2))
                    box["ms"].setValue(d.get("ms", 3.8))
                    box["alpha"].setValue(d.get("alpha", 1.0))
            self.errbar_cb.setChecked(cfg.get("errbar", False))
            self.errcap_spin.setValue(cfg.get("errcap", 2.0))
            self.tick_dir_combo.setCurrentText(cfg.get("tick_dir", "in"))
            self.top_right_ticks_cb.setChecked(cfg.get("top_right_ticks", True))
            self.minor_ticks_cb.setChecked(cfg.get("minor_ticks", False))
            self.spine_lw_spin.setValue(cfg.get("spine_lw", 0.8))
            self.bg_color_btn.set_color(cfg.get("bg_color", "#ffffff"), emit=False)
            self.grid_cb.setChecked(cfg.get("grid", True))
            self.grid_color_btn.set_color(cfg.get("grid_color", "#d9d9d9"), emit=False)
            self.grid_lw_spin.setValue(cfg.get("grid_lw", 0.6))
            self.grid_ls_combo.setCurrentText(cfg.get("grid_ls", "-"))
            if cfg.get("csv_layout") in CSV_LAYOUTS:
                self.csv_layout_combo.setCurrentText(cfg["csv_layout"])
            self.csv_include_err_cb.setChecked(cfg.get("csv_include_err", True))
        finally:
            self._updating_ui = False

        self._refresh_port_list(select_index=0)
        self.redraw()


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = PortPlotStudio()
    window.show()
    sys.exit(app.exec())
