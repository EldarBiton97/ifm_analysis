"""Visibility, cell assignment and side-by-side acquisition display."""

import numpy as np
from .common import _apply_legend, _figure_grid, apply_axes
from .styles import default_figure_style, OUT_COLOR, IN_COLOR


def normalize_visible_ports(visible_ports=None, style=None):
    """Return sorted 0-based port indices (0..5) to display in the timeline figure.

    Idempotent: calling normalize_visible_ports on its own output or on a
    6-element boolean mask always maps Port 1 -> 0, ..., Port 6 -> 5.
    """
    source = visible_ports
    if source is None and isinstance(style, dict):
        source = style.get("visible_ports")
    if source is None:
        return list(range(6))
    if isinstance(source, dict):
        result = []
        for idx in range(6):
            flag = source.get(idx, source.get(f"Port {idx + 1}", True))
            if flag:
                result.append(idx)
        return result
    seq = list(source)
    if not seq:
        return []
    if all(isinstance(v, (bool, np.bool_)) for v in seq):
        if len(seq) != 6:
            raise ValueError("Boolean visible_ports mask must have six entries (Ports 1\u20136).")
        return [idx for idx, flag in enumerate(seq) if bool(flag)]
    deduped = []
    for raw in seq:
        idx = int(raw)
        if not 0 <= idx < 6:
            raise ValueError("Port indices must be 0-based integers in 0..5 (or a 6-boolean mask).")
        if idx not in deduped:
            deduped.append(idx)
    return deduped


def timeline_layout(style, active_ports):
    """Return grid shape and 0-based cells in port order; row 1 is the top."""
    mode = style.get("timeline_layout", "Automatic")
    if mode not in ("Automatic", "Vertical", "Custom"):
        raise ValueError("Choose Automatic, Vertical, or Custom layout.")
    if mode == "Custom":
        positions = style.get("port_positions", [])
        if len(positions) != 6:
            raise ValueError("Enter a row and column for each of the six ports.")
        cells = []
        for port, position in enumerate(positions):
            if len(position) != 2 or any(
                isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 6 for v in position
            ):
                raise ValueError(f"Port {port + 1}: row and column must be integers from 1 to 6.")
            cells.append(tuple(v - 1 for v in position))
        if len(set(cells)) != 6:
            raise ValueError("Give every port a different row/column cell, including hidden ports.")
        cells = [cells[p] for p in active_ports]
    else:
        columns = 1 if mode == "Vertical" or len(active_ports) <= 1 else 2
        cells = [divmod(i, columns) for i in range(len(active_ports))]
    return (
        max((r for r, c in cells), default=0) + 1,
        max((c for r, c in cells), default=0) + 1,
        cells,
    )


def _timeline_grid(figure, style, caption, active_ports):
    rows, columns, cells = timeline_layout(style, active_ports)
    grid = _figure_grid(figure, rows, columns, style, caption, sharex=True)
    occupied = set(cells)
    for row in range(rows):
        for column in range(columns):
            if (row, column) not in occupied:
                figure.delaxes(grid[row, column])
    axes = [grid[row, column] for row, column in cells]
    bottom = [not any(c == column and r > row for r, c in cells) for row, column in cells]
    return grid, axes, bottom


def draw_timelines(figure, result, error_bars=False, style=None, visible_ports=None):
    style = style or default_figure_style("timeline")
    style.setdefault("kind", "timeline")
    active_ports = normalize_visible_ports(visible_ports, style)
    out_color = style.get("out_line_color", OUT_COLOR)
    in_color = style.get("in_line_color", IN_COLOR)
    boundary = result["join_s"]
    total = boundary + result["in_edges"][-1]
    shown_note = (
        f"Ports shown: {', '.join(str(p + 1) for p in active_ports)}."
        if len(active_ports) < 6 and active_ports
        else ""
    )
    caption = (
        f"Separate acquisitions shown consecutively; dashed line at {boundary:g} s. "
        f"Nominal bin width: {result['bin_s']:g} s." + (f" {shown_note}" if shown_note else "")
    )
    if any(result[k].meta.attrs.get("synthetic_demo") for k in ("out", "in")):
        caption = "SYNTHETIC DATA · " + caption
    if not active_ports:
        axes = _figure_grid(figure, 1, 1, style, caption, sharex=False)
        axis = axes[0, 0]
        axis.set_axis_off()
        axis.text(
            0.5,
            0.5,
            "No port subplots selected.\nEnable at least one port to display.",
            ha="center",
            va="center",
            transform=axis.transAxes,
            fontsize=style.get("text_size", style["label_size"]),
        )
        return np.empty((0,), dtype=object)
    count = len(active_ports)
    grid_axes, active_axes, bottom_axes = _timeline_grid(figure, style, caption, active_ports)
    for idx, (port, axis) in enumerate(zip(active_ports, active_axes)):
        axis.axvspan(0, boundary, color=out_color, alpha=0.045)
        axis.axvspan(boundary, total, color=in_color, alpha=0.045)
        axis.stairs(
            result["out_counts"][port],
            result["out_edges"],
            color=out_color,
            linewidth=style.get("out_line_width", 1.2),
            linestyle=style.get("out_line_style", "-"),
            label="Object Out",
        )
        axis.stairs(
            result["in_counts"][port],
            result["in_edges"] + boundary,
            color=in_color,
            linewidth=style.get("in_line_width", 1.2),
            linestyle=style.get("in_line_style", "-"),
            label="Object In",
        )
        if error_bars:
            for prefix, shift, color in (("out", 0, out_color), ("in", boundary, in_color)):
                edges = result[prefix + "_edges"] + shift
                counts = result[prefix + "_counts"][port]
                axis.errorbar(
                    (edges[:-1] + edges[1:]) / 2,
                    counts,
                    yerr=np.sqrt(counts),
                    fmt="none",
                    ecolor=color,
                    alpha=0.3,
                    linewidth=0.5,
                )
        axis.axvline(boundary, color="#333333", linestyle="--", linewidth=1.0)
        axis.set_title(
            style["subtitles"][port], fontweight="bold", fontsize=style["label_size"], pad=8
        )
        axis.set_ylabel(
            style["ylabel"], fontsize=style.get("ylabel_size", style["label_size"]), labelpad=7
        )
        axis.set_xlim(0, total)
        axis.margins(y=0.12)
        axis.set_ylim(bottom=0)
        apply_axes(axis, style)
        axis.grid(True, alpha=0.18)
        has_subplot_below = not bottom_axes[idx]
        axis.tick_params(
            axis="x",
            labelbottom=not has_subplot_below,
            labelsize=style.get("xtick_size", style["tick_size"]),
        )
        axis.tick_params(axis="y", labelsize=style.get("ytick_size", style["tick_size"]))
        if not has_subplot_below:
            axis.set_xlabel(
                style["xlabel"], fontsize=style.get("xlabel_size", style["label_size"]), labelpad=7
            )
    _apply_legend(active_axes[0], style)
    return (
        grid_axes
        if count == 6 and style.get("timeline_layout", "Automatic") == "Automatic"
        else np.asarray(active_axes, dtype=object)
    )
