"""Presentation defaults. Each panel owns a fresh style dictionary."""

from collections import OrderedDict

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
OUT_COLOR, IN_COLOR = "#0072B2", "#D55E00"
QUANTUM_MARKERS = OrderedDict(
    [
        ("Circle (o)", "o"),
        ("Star (*)", "*"),
        ("Triangle up (^)", "^"),
        ("Triangle down (v)", "v"),
        ("Square (s)", "s"),
        ("Diamond (D)", "D"),
        ("Pentagon (p)", "p"),
        ("Hexagon (h)", "h"),
        ("Plus (+)", "+"),
        ("Cross (x)", "x"),
        ("None", ""),
    ]
)
SUBPLOT_PARAM_NAMES = ("left", "bottom", "right", "top", "wspace", "hspace")
LEGEND_LOCATIONS = (
    "best",
    "outside top",
    "outside right",
    "outside bottom",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "upper center",
    "lower center",
    "center left",
    "center right",
    "center",
    "hide",
)
CAMERA_COLORMAPS = (
    "viridis",
    "inferno",
    "plasma",
    "magma",
    "cividis",
    "turbo",
    "hot",
    "gray",
    "gray_r",
    "viridis_r",
    "inferno_r",
    "plasma_r",
    "magma_r",
    "Blues",
    "YlOrRd",
    "jet",
)
CAMERA_ZOOM_POSITIONS = (
    "Bottom center",
    "Bottom left",
    "Bottom right",
)


def default_subplot_params(kind="quantum"):
    """Default subplot margins that work directly with subplots_adjust and SubplotTool."""
    defaults = {
        "camera": {
            "left": 0.08,
            "bottom": 0.15,
            "right": 0.88,
            "top": 0.88,
            "wspace": 0.20,
            "hspace": 0.30,
        },
        "quantum": {
            "left": 0.10,
            "bottom": 0.16,
            "right": 0.96,
            "top": 0.87,
            "wspace": 0.20,
            "hspace": 0.25,
        },
        "timeline": {
            "left": 0.08,
            "bottom": 0.15,
            "right": 0.97,
            "top": 0.88,
            "wspace": 0.18,
            "hspace": 0.34,
        },
        "ifm": {
            "left": 0.03,
            "bottom": 0.08,
            "right": 0.97,
            "top": 0.90,
            "wspace": 0.20,
            "hspace": 0.20,
        },
    }
    return dict(defaults.get(kind, defaults["quantum"]))


def default_figure_style(kind):
    """Labels, typography, legend placement/size, text size, subplot visibility, and margins."""
    common = {
        "kind": kind,
        "xlim": [None, None],
        "ylim": [None, None],
        "xscale": "log" if kind == "quantum" else "linear",
        "yscale": "linear",
        "title_size": 14.0,
        "label_size": 11.0,
        "xlabel_size": 11.0,
        "ylabel_size": 11.0,
        "tick_size": 9.0,
        "xtick_size": 9.0,
        "ytick_size": 9.0,
        "legend_size": 9.5,
        "text_size": 9.5,
        "show_title": kind != "camera",
        "show_caption": kind != "camera",
        "legend_loc": "hide" if kind in ("camera", "ifm") else "best",
        "legend_custom_loc": None,
        "subplot_params": default_subplot_params(kind),
    }
    defaults = {
        "camera": {
            "title": "Reconstructed Photon Positions",
            "xlabel": "x (pixel)",
            "ylabel": "y (pixel)",
            "colorbar_label": "Photon counts",
            "subtitles": ["Object Out", "Object In"],
            "show_time_range": True,
            "show_energy_range": True,
            "lock_aspect": True,
            "log1p_scale": True,
            "show_rois": True,
            "show_port_numbers": True,
            "roi_color": "#FFFFFF",
            "port_label_size": 12.0,
            "show_zoom": True,
            "zoom_port": 2,
            "zoom_size": 30,
            "zoom_box_size": 54,
            "zoom_position": "Bottom center",
            "cmap": "hot",
            "clim": [None, None],
        },
        "quantum": {
            "title": "Estimated Single-Photon Regime\nCorrected for Crystal and Detector Losses",
            "xlabel": "Integration time (ns)",
            "ylabel": r"Estimated probability $P(N\mid N\geq1)$",
            "subtitles": [],
            "single_line_style": "-",
            "multi_line_style": "-",
            "single_line_color": OUT_COLOR,
            "single_line_width": 2.0,
            "single_marker": "o",
            "single_marker_size": 3.5,
            "single_marker_color": OUT_COLOR,
            "multi_line_color": IN_COLOR,
            "multi_line_width": 2.0,
            "multi_marker": "o",
            "multi_marker_size": 3.5,
            "multi_marker_color": IN_COLOR,
        },
        "ifm": {
            "title": "Port-resolved photon counts",
            "xlabel": "Bomb out",
            "ylabel": "Bomb in",
            "subtitles": [f"Port {i}" for i in range(1, 7)],
        },
        "timeline": {
            "title": "Port-Resolved Photon Counts Before and After Object Insertion",
            "xlabel": "Joined display time (s)",
            "ylabel": "Photon counts / bin",
            "subtitles": [f"Port {i}" for i in range(1, 7)],
            "visible_ports": [True, True, True, True, True, True],
            "out_line_color": OUT_COLOR,
            "in_line_color": IN_COLOR,
            "out_line_style": "-",
            "in_line_style": "-",
            "out_line_width": 1.2,
            "in_line_width": 1.2,
            "timeline_layout": "Automatic",
            "port_positions": [[i // 2 + 1, i % 2 + 1] for i in range(6)],
        },
    }
    return {**common, **defaults[kind]}
