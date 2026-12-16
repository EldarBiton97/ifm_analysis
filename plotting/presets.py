"""Validate saved presentation presets independently of the editor."""

from math import isfinite
from .styles import (
    CAMERA_ZOOM_POSITIONS,
    default_figure_style,
    QUANTUM_MARKERS,
    SUBPLOT_PARAM_NAMES,
)
from .timeline import timeline_layout, normalize_visible_ports


def preset_from_dict(kind: str, data: dict) -> tuple[dict, tuple, bool]:
    """Read only the current plot's known style keys, never scientific inputs."""

    if data.get("kind") != kind:
        raise ValueError(f"Select a {kind} figure preset.")
    style = default_figure_style(kind)
    for k, default in style.items():
        value = data.get(k, default)
        if isinstance(default, list) and (
            not isinstance(value, list) or len(value) != len(default)
        ):
            raise ValueError(f"Unexpected length for {k}.")
        if isinstance(default, str) and not isinstance(value, str):
            raise ValueError(f"Expected text for {k}.")
        if isinstance(default, bool) and not isinstance(value, bool):
            raise ValueError(f"Expected a switch for {k}.")
        style[k] = value
    for key, fallback in (
        ("xlabel_size", "label_size"),
        ("ylabel_size", "label_size"),
        ("xtick_size", "tick_size"),
        ("ytick_size", "tick_size"),
    ):
        if key not in data and fallback in data:
            style[key] = style[fallback]
    if not all(isinstance(v, str) for v in style["subtitles"]):
        raise ValueError("Subtitles must be strings.")
    if kind == "timeline":
        timeline_layout(dict(style, timeline_layout="Custom"), normalize_visible_ports(style=style))
        if not all(isinstance(v, bool) for v in style["visible_ports"]):
            raise ValueError("Use a six-boolean visibility mask.")
        timeline_layout(style, normalize_visible_ports(style=style))
    drag = style["legend_custom_loc"]
    if drag is not None and (len(drag) != 2 or not all(isfinite(v) for v in drag)):
        raise ValueError("Invalid dragged legend position.")
    for key in ("single_marker", "multi_marker"):
        if key in style and style[key] not in QUANTUM_MARKERS.values():
            raise ValueError("Unknown marker.")
    if "cmap" in style:
        from matplotlib import colormaps

        if style["cmap"] not in colormaps:
            raise ValueError(f"Unknown colormap {style['cmap']!r}.")
    if "clim" in style:
        cmin, cmax = style["clim"]
        for v in (cmin, cmax):
            if v is not None and (
                isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
            ):
                raise ValueError("Color scale limits must be finite numbers or blank.")
        if cmin is not None and cmax is not None and cmin >= cmax:
            raise ValueError("Color scale minimum must be less than maximum.")
        style["clim"] = [
            None if cmin is None else float(cmin),
            None if cmax is None else float(cmax),
        ]
    if "roi_color" in style:
        from matplotlib.colors import is_color_like

        if not is_color_like(style["roi_color"]):
            raise ValueError(f"Unknown ROI color {style['roi_color']!r}.")
    if "zoom_port" in style:
        zp = style["zoom_port"]
        if isinstance(zp, bool) or not isinstance(zp, int) or not 1 <= zp <= 6:
            raise ValueError("Zoom port must be an integer from 1 to 6.")
    if "zoom_size" in style:
        zs = style["zoom_size"]
        if isinstance(zs, bool) or not isinstance(zs, (int, float)) or not 4 <= zs <= 256:
            raise ValueError("Zoom window size must be from 4 to 256 pixels.")
        style["zoom_size"] = int(round(zs))
    if "zoom_box_size" in style:
        zb = style["zoom_box_size"]
        if isinstance(zb, bool) or not isinstance(zb, (int, float)) or not 15 <= zb <= 85:
            raise ValueError("Zoom box size must be from 15 to 85 percent.")
        style["zoom_box_size"] = int(round(zb))
    if "zoom_position" in style and style["zoom_position"] not in CAMERA_ZOOM_POSITIONS:
        raise ValueError(f"Unknown zoom position {style['zoom_position']!r}.")
    params = style["subplot_params"]
    if set(params) != set(SUBPLOT_PARAM_NAMES) or not all(isfinite(v) for v in params.values()):
        raise ValueError("Invalid subplot settings.")
    if min(params["wspace"], params["hspace"]) < 0:
        raise ValueError("Negative subplot spacing.")
    size = float(data["width_inches"]), float(data["height_inches"])
    return style, size, bool(data["fit_to_window"])
