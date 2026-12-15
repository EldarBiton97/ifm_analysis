"""Adjustable Matplotlib grids and persistent legends."""

import math
import textwrap
import numpy as np
from matplotlib.figure import Figure
from .styles import LEGEND_LOCATIONS, SUBPLOT_PARAM_NAMES, default_subplot_params


def _apply_legend(axis, style, handles=None, labels=None):
    """Create a movable/draggable legend with configurable location and font size."""
    if not isinstance(style, dict):
        style = {}
    loc_setting = str(style.get("legend_loc", "best")).strip().lower()
    if loc_setting in ("hide", "none", "off", ""):
        existing = axis.get_legend()
        if existing is not None:
            existing.remove()
        return None
    legend_size = float(style.get("legend_size", style.get("tick_size", 9.5)))
    kwargs = {"fontsize": legend_size, "framealpha": 0.88}
    if handles is not None:
        kwargs["handles"] = handles
    if labels is not None:
        kwargs["labels"] = labels
    custom_loc = style.get("legend_custom_loc")
    if (
        isinstance(custom_loc, (tuple, list))
        and len(custom_loc) == 2
        and all(isinstance(v, (int, float, np.floating)) and math.isfinite(v) for v in custom_loc)
    ):
        kwargs["loc"] = (float(custom_loc[0]), float(custom_loc[1]))
    elif loc_setting == "outside top":
        kwargs.update(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, borderaxespad=0.0)
    elif loc_setting == "outside right":
        kwargs.update(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    elif loc_setting == "outside bottom":
        kwargs.update(loc="upper right", bbox_to_anchor=(1.0, -0.18), ncol=2, borderaxespad=0.0)
    elif loc_setting in LEGEND_LOCATIONS:
        kwargs["loc"] = loc_setting
    else:
        kwargs["loc"] = "best"
    legend = axis.legend(**kwargs)
    if legend is not None:
        try:
            legend.set_draggable(True)
        except Exception:
            pass
        figure = axis.figure
        figure._ifm_active_legend = legend
        if getattr(figure, "canvas", None) is not None and not getattr(
            figure, "_ifm_legend_drag_bound", False
        ):

            def _on_release(_event, fig=figure):
                leg = getattr(fig, "_ifm_active_legend", None)
                target_style = getattr(fig, "_ifm_style", None)
                if leg is not None and isinstance(target_style, dict):
                    raw_loc = getattr(leg, "_loc", None)
                    if isinstance(raw_loc, tuple) and len(raw_loc) == 2:
                        target_style["legend_custom_loc"] = [float(raw_loc[0]), float(raw_loc[1])]

            try:
                figure.canvas.mpl_connect("button_release_event", _on_release)
                figure._ifm_legend_drag_bound = True
            except Exception:
                pass
    return legend


def _wrapped_figure_text(text, figure, size, width_fraction=0.93):
    """Keep long headings/captions inside the available physical figure width."""
    # Typical proportional-font character width is about half the point size.
    characters = max(20, int(figure.get_figwidth() * 72 * width_fraction / (size * 0.52)))
    return "\n".join(
        textwrap.fill(line, characters, break_long_words=False, break_on_hyphens=False)
        for line in text.split("\n")
    )


def _bind_subplots_adjust(figure, style=None):
    """Ensure subplots_adjust works with SubplotTool and persists across redraws."""
    if isinstance(style, dict):
        figure._ifm_style = style
    if getattr(figure, "_ifm_adjust_bound", False):
        return
    base_adjust = Figure.subplots_adjust.__get__(figure, Figure)

    def tracked_subplots_adjust(
        left=None, bottom=None, right=None, top=None, wspace=None, hspace=None
    ):
        figure._layout_engine = None
        base_adjust(left=left, bottom=bottom, right=right, top=top, wspace=wspace, hspace=hspace)
        current = {name: float(getattr(figure.subplotpars, name)) for name in SUBPLOT_PARAM_NAMES}
        figure._ifm_subplot_params = dict(current)
        target_style = getattr(figure, "_ifm_style", None)
        if isinstance(target_style, dict):
            target_style["subplot_params"] = dict(current)
        callback = getattr(figure, "_ifm_on_subplot_adjust", None)
        if callable(callback):
            callback(current)

    figure.subplots_adjust = tracked_subplots_adjust
    figure._ifm_adjust_bound = True


def _figure_grid(figure, rows, columns, style, caption, sharex=False, width_ratios=None):
    """Adjustable subplot grid compatible with subplots_adjust and SubplotTool."""
    kind = style.get("kind", "quantum") if isinstance(style, dict) else "quantum"
    saved_params = getattr(figure, "_ifm_subplot_params", None)
    figure.clear()
    figure._ifm_active_legend = None
    figure.set_layout_engine(None)
    figure._layout_engine = None
    _bind_subplots_adjust(figure, style)
    raw_params = (
        (style.get("subplot_params") if isinstance(style, dict) else None)
        or saved_params
        or default_subplot_params(kind)
    )
    params = {
        **default_subplot_params(kind),
        **{k: float(v) for k, v in raw_params.items() if k in SUBPLOT_PARAM_NAMES},
    }
    if params["left"] >= params["right"] - 0.02:
        params["left"], params["right"] = 0.08, 0.94
    if params["bottom"] >= params["top"] - 0.02:
        params["bottom"], params["top"] = 0.11, 0.88
    figure.subplots_adjust(**params)
    figure._ifm_grid_shape = (rows, columns)
    grid = figure.add_gridspec(rows, columns, width_ratios=width_ratios)
    axes = np.empty((rows, columns), dtype=object)
    for row in range(rows):
        for column in range(columns):
            share_col = sharex if isinstance(sharex, bool) else (column in sharex)
            reference = axes[0, column] if share_col and row else None
            axes[row, column] = figure.add_subplot(grid[row, column], sharex=reference)
            axes[row, column].tick_params(
                axis="x", labelsize=style.get("xtick_size", style["tick_size"])
            )
            axes[row, column].tick_params(
                axis="y", labelsize=style.get("ytick_size", style["tick_size"])
            )
            if share_col and row < rows - 1:
                axes[row, column].tick_params(labelbottom=False)
    text_size = float(style.get("text_size", 9.5)) if isinstance(style, dict) else 9.5
    show_caption = bool(style.get("show_caption", True)) if isinstance(style, dict) else True
    show_title = bool(style.get("show_title", True)) if isinstance(style, dict) else True
    figure._ifm_caption = caption
    figure._ifm_title = style["title"]
    if show_caption and caption:
        figure._ifm_footer_text = figure.text(
            0.5,
            0.012,
            _wrapped_figure_text(caption, figure, text_size),
            ha="center",
            va="bottom",
            fontsize=text_size,
        )
    else:
        figure._ifm_footer_text = None
    if show_title and style["title"]:
        figure.suptitle(
            _wrapped_figure_text(style["title"], figure, style["title_size"]),
            y=0.98,
            va="top",
            fontweight="bold",
            fontsize=style["title_size"],
        )
    return axes


def _refresh_figure_wrapping(figure):
    """Resize text only, preserving zoom and all existing data artists."""
    if getattr(figure, "_suptitle", None) is not None and hasattr(figure, "_ifm_title"):
        title = figure._suptitle
        title.set_text(_wrapped_figure_text(figure._ifm_title, figure, title.get_fontsize()))
    footer = getattr(figure, "_ifm_footer_text", None)
    if footer is not None:
        footer.set_text(_wrapped_figure_text(figure._ifm_caption, figure, footer.get_fontsize()))


def apply_axes(axis, style):
    """Apply optional display limits after setting the baseline ranges."""
    for dim in ("x", "y"):
        scale = style.get(dim + "scale", "linear")
        get = getattr(axis, "get_" + dim + "lim")
        set_lim = getattr(axis, "set_" + dim + "lim")
        low, high = style.get(dim + "lim", (None, None))
        if scale == "log":
            if get()[0] <= 0:
                minimum = getattr(axis.dataLim, "minpos" + dim)
                if not math.isfinite(minimum) or minimum >= get()[1]:
                    minimum = get()[1] / 1000
                set_lim(minimum, None)
            getattr(axis, "set_" + dim + "scale")("log")
        else:
            getattr(axis, "set_" + dim + "scale")("linear")
        if low is not None or high is not None:
            set_lim(low, high)


def save_figure(figure, path):
    """Keep ROI callbacks away from temporary vector-export canvases."""
    with figure.canvas.callbacks.blocked(signal="draw_event"):
        figure.savefig(path, dpi=300, facecolor="white")
