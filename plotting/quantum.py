"""Conditional incident probabilities against integration width."""

import numpy as np
from matplotlib.colors import is_color_like
from .common import _apply_legend, _figure_grid, apply_axes
from .styles import default_figure_style, OUT_COLOR, IN_COLOR


def _quantum_plot_kwargs(style, prefix, default_color):
    line_color = style.get(f"{prefix}_line_color", default_color)
    if not (isinstance(line_color, str) and is_color_like(line_color)):
        line_color = default_color
    marker_color = style.get(f"{prefix}_marker_color", line_color)
    if not (isinstance(marker_color, str) and is_color_like(marker_color)):
        marker_color = line_color
    try:
        line_width = max(0.0, float(style.get(f"{prefix}_line_width", 2.0)))
    except (TypeError, ValueError):
        line_width = 2.0
    try:
        marker_size = max(0.0, float(style.get(f"{prefix}_marker_size", 3.5)))
    except (TypeError, ValueError):
        marker_size = 3.5
    marker = str(style.get(f"{prefix}_marker", "o") or "")
    kwargs = {
        "color": line_color,
        "linestyle": style.get(f"{prefix}_line_style", "-") if line_width > 0 else "None",
        "linewidth": line_width,
        "marker": marker if (marker and marker_size > 0) else "None",
        "markersize": marker_size,
        "markeredgecolor": marker_color,
    }
    if kwargs["marker"] not in ("None", "+", "x", "|", "_"):
        kwargs["markerfacecolor"] = marker_color
    return kwargs


def draw_quantum(
    figure, result, shade_low=1.5625, shade_high=100.0, shade=True, band=False, style=None
):
    style = style or default_figure_style("quantum")
    style.setdefault("kind", "quantum")
    eta = result["model"]["eta"]
    selected = result["selection"]
    caption = (
        f"Object Out: {selected.cuts.start_s:g}\u2013{selected.cuts.end_s:g} s; "
        f"{selected.cuts.energy_min:g}\u2013{selected.cuts.energy_max:g} keV; "
        f"modeled total efficiency {eta:.5f}"
    )
    if selected.meta.attrs.get("synthetic_demo"):
        caption = "SYNTHETIC DATA · " + caption
    axis = _figure_grid(figure, 1, 1, style, caption)[0, 0]
    widths = result["windows_s"] * 1e9
    single_kwargs = _quantum_plot_kwargs(style, "single", OUT_COLOR)
    multi_kwargs = _quantum_plot_kwargs(style, "multi", IN_COLOR)
    axis.plot(widths, result["single"], label=r"One photon ($N=1$)", **single_kwargs)
    axis.plot(widths, result["multi"], label=r"More than one photon ($N\geq2$)", **multi_kwargs)
    if band:
        axis.fill_between(
            widths,
            result["multi_lower"],
            result["multi_upper"],
            color=multi_kwargs["color"],
            alpha=0.18,
            label="Approx. 95% band / efficiency envelope",
        )
    if shade:
        lo = max(shade_low, widths[0])

        # Automatically find the integration time where P(N=1) drops to 0.99
        # The baseline assumes decreasing single probability, so arrays are reversed for np.interp
        auto_hi = np.interp(0.99, result["single"][::-1], widths[::-1])
        hi = min(auto_hi, widths[-1])

        if hi > lo:
            x = np.unique(np.r_[lo, widths[(widths > lo) & (widths < hi)], hi])
            y = np.interp(np.log10(x), np.log10(widths), result["single"])
            axis.fill_between(
                x,
                0,
                y,
                color="#009E73",
                alpha=0.16,
                label=r"Single-Photon Regime ($P \geq 0.99$)",
                zorder=0,
            )
    axis.axvline(
        result["resolution_ns"],
        color="#222222",
        linestyle="--",
        linewidth=1.5,
        label="Detector limit",
    )
    axis.set_xscale("log")
    axis.set_xlim(widths[0] / 1.7, widths[-1] * 1.12)
    axis.set_ylim(-0.02, 1.02)
    axis.set_xlabel(
        style["xlabel"], fontsize=style.get("xlabel_size", style["label_size"]), labelpad=7
    )
    axis.set_ylabel(
        style["ylabel"], fontsize=style.get("ylabel_size", style["label_size"]), labelpad=9
    )
    apply_axes(axis, style)
    axis.grid(True, which="both", alpha=0.18)
    _apply_legend(axis, style)
    return axis
