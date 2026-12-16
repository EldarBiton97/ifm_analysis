"""Display counts with integer pixel centres and half-open ROI outlines."""

import numpy as np
from matplotlib import colormaps, patheffects as pe
from matplotlib.colors import LogNorm, Normalize, is_color_like, to_rgb
from matplotlib.patches import ConnectionPatch, Patch, Rectangle
from core.models import WIDTH, HEIGHT
from .styles import COLORS, CAMERA_ZOOM_POSITIONS
from .common import _apply_legend, _figure_grid, _wrapped_figure_text, apply_axes

def _zoom_inset_rect(position, box_size_pct):
    bh = max(0.15, min(0.85, float(box_size_pct) / 100.0))
    bw = bh / 2.0
    by0 = min(0.07, max(0.04, 0.96 - bh))
    if position == "Bottom left":
        bx0 = min(0.05, max(0.03, 0.96 - bw))
    elif position == "Bottom right":
        bx0 = max(0.05, 0.95 - bw)
    else:
        bx0 = max(0.05, min(0.95 - bw, 0.515 - bw / 2.0))
    return bx0, by0, bw, bh


def camera_subplot_title(style, index, cuts=None):
    """Optional selection details never prevent clearing a subplot title."""
    label = style["subtitles"][index]
    if not label.strip() or cuts is None:
        return label
    details = []
    if style.get("show_time_range", True):
        details.append(f"{cuts.start_s:g}\u2013{cuts.end_s:g} s")
    if style.get("show_energy_range", True):
        details.append(f"{cuts.energy_min:g}\u2013{cuts.energy_max:g} keV")
    return label + (": " + "; ".join(details) if details else "")


def _parse_clim(style):
    raw = style.get("clim", [None, None])
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None, None
    cmin, cmax = raw
    cmin = None if cmin is None else float(cmin)
    cmax = None if cmax is None else float(cmax)
    if cmin is not None and cmax is not None and cmin >= cmax:
        return None, None
    return cmin, cmax


def _camera_scale(image, style, log=True):
    use_log1p = bool(style.get("log1p_scale", False))
    cmin, cmax = _parse_clim(style)
    if use_log1p:
        shown = np.log10(np.clip(image, 0, None) + 1.0)
        auto_vmin = 0.0
        auto_vmax = max(1.0, float(shown.max())) if shown.size else 1.0
        vmin = auto_vmin if cmin is None else cmin
        vmax = auto_vmax if cmax is None else cmax
        if vmax <= vmin:
            if cmax is None:
                vmax = vmin + 1.0
            elif cmin is None:
                vmin = min(auto_vmin, vmax - 1.0)
            else:
                vmax = vmin + 1e-6
        return shown, Normalize(vmin=vmin, vmax=vmax)
    if log:
        shown = np.ma.masked_less(image, 1)
        auto_vmin = 1.0
        auto_vmax = float(max(2, int(image.max()))) if image.size else 2.0
        vmax = cmax if (cmax is not None and cmax > 0) else auto_vmax
        if cmin is not None and cmin > 0:
            vmin = cmin
        elif cmin is not None:
            vmin = 1.0 if vmax > 1.0 else max(1e-6, vmax / 10.0)
        else:
            vmin = auto_vmin
        if vmax <= vmin:
            if cmax is None:
                vmax = max(vmin * 2.0, vmin + 1.0)
            elif cmin is None:
                vmin = min(auto_vmin, vmax / 2.0)
                if vmin <= 0:
                    vmin = vmax / 10.0
            else:
                vmax = vmin * 2.0
        return shown, LogNorm(vmin=vmin, vmax=vmax)
    shown = image
    data_min = float(image.min()) if image.size else 0.0
    data_max = float(image.max()) if image.size else 0.0
    auto_vmin = min(0.0, data_min)
    auto_vmax = data_max if data_max > auto_vmin else auto_vmin + 1.0
    vmin = auto_vmin if cmin is None else cmin
    vmax = auto_vmax if cmax is None else cmax
    if vmax <= vmin:
        if cmax is None:
            vmax = vmin + 1.0
        elif cmin is None:
            vmin = 0.0 if vmax > 0.0 else vmax - 1.0
        else:
            vmax = vmin + 1e-6
    return shown, Normalize(vmin=vmin, vmax=vmax)


def camera_data_range(images, style, log=True):
    """Return the automatic (vmin, vmax) display range across loaded camera images."""
    use_log1p = bool(style.get("log1p_scale", False))
    if not images:
        if use_log1p:
            return 0.0, 8.0
        return (1.0 if log else 0.0), 1000.0
    max_val = 0.0
    for _, (image, _) in images.values():
        if not image.size:
            continue
        if use_log1p:
            val = float(np.log10(np.clip(image, 0, None) + 1.0).max())
        else:
            val = float(image.max())
        if val > max_val:
            max_val = val
    if use_log1p:
        return 0.0, max(1.0, max_val)
    if log:
        return 1.0, max(2.0, max_val)
    return 0.0, max(1.0, max_val)


def update_camera_clim(camera_axes, style, log=True):
    """Update color normalization live on existing camera images, colorbars, and zoom insets."""
    updated = False
    for axis in camera_axes.values():
        artist = getattr(axis, "_ifm_image_artist", None)
        raw = getattr(axis, "_ifm_raw_image", None)
        render_info = getattr(axis, "_ifm_camera_render", None)
        if artist is None or raw is None or render_info is None:
            continue
        shown, norm = _camera_scale(raw, style, log=log)
        _, cmap, _ = render_info
        artist.set_norm(norm)
        axis._ifm_camera_render = (shown, cmap, norm)
        zax = getattr(axis, "_ifm_zoom_axis", None)
        if zax is not None and zax.images:
            zax.images[0].set_norm(norm)
        updated = True
    return updated


def draw_camera(figure, images, style, log=True, synthetic=False):
    caption = "Reconstructed photons · integer ROI bounds"
    if synthetic:
        caption = "SYNTHETIC DATA · " + caption
    axes = _figure_grid(figure, 2, 1, style, caption, sharex=True)[:, 0]
    camera_axes = {"out": axes[0], "in": axes[1]}
    aspect_mode = "equal" if style.get("lock_aspect", False) else "auto"
    use_log1p = bool(style.get("log1p_scale", False))
    cmap = style.get("cmap", "viridis")
    if cmap not in colormaps:
        cmap = "viridis"
    for key, axis in camera_axes.items():
        index = 0 if key == "out" else 1
        cuts = images[key][0] if key in images else None
        subtitle = camera_subplot_title(style, index, cuts)
        axis.set_title(
            _wrapped_figure_text(subtitle, figure, style["label_size"], 0.75),
            fontsize=style["label_size"],
            fontweight="bold",
            pad=8,
        )
        axis.set_ylabel(
            style["ylabel"],
            fontsize=style.get("ylabel_size", style["label_size"]),
            labelpad=7,
        )
        axis._ifm_zoom_axis = None
        axis._ifm_zoom_artists = []
        axis._ifm_camera_render = None
        axis._ifm_image_artist = None
        axis._ifm_raw_image = None
        axis._ifm_colorbar = None
        if key not in images:
            axis.text(
                0.5,
                0.5,
                "Load this measurement",
                ha="center",
                va="center",
                transform=axis.transAxes,
                fontsize=style.get("text_size", style["label_size"]),
            )
            axis.set_xlim(-0.5, WIDTH - 0.5)
            axis.set_ylim(-0.5, HEIGHT - 0.5)
            continue
        cuts, (image, count) = images[key]
        shown, norm = _camera_scale(image, style, log=log)
        artist = axis.imshow(
            shown,
            origin="lower",
            extent=(-0.5, WIDTH - 0.5, -0.5, HEIGHT - 0.5),
            cmap=cmap,
            norm=norm,
            interpolation="nearest",
            aspect=aspect_mode,
        )
        axis._ifm_image_artist = artist
        axis._ifm_raw_image = image
        axis._ifm_camera_render = (shown, cmap, norm)
        cax = axis.inset_axes([1.015, 0.0, 0.022, 1.0])
        colorbar = figure.colorbar(artist, cax=cax)
        axis._ifm_colorbar = colorbar
        cbar_label = style["colorbar_label"]
        if use_log1p and cbar_label == "Photon counts":
            cbar_label = r"$\log_{10}(\mathrm{counts} + 1)$"
        colorbar.set_label(cbar_label, fontsize=style["label_size"])
        colorbar.ax.tick_params(labelsize=style.get("ytick_size", style["tick_size"]))
        axis.set_anchor("C")
    axes[-1].set_xlabel(
        style["xlabel"],
        fontsize=style.get("xlabel_size", style["label_size"]),
        labelpad=7,
    )

    for axis in axes:
        apply_axes(axis, style)
    return camera_axes


def _overlay_colors(style):
    raw = style.get("roi_color", "#FFFFFF")
    color = raw if isinstance(raw, str) and is_color_like(raw) else "#FFFFFF"
    r, g, b = to_rgb(color)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    outline = "#000000" if luminance >= 0.45 else "#FFFFFF"
    return color, outline


def _zoom_bounds(roi, size):
    x0, x1, y0, y1 = roi
    span_x = min(float(WIDTH), max(2.0, float(size)))
    span_y = min(float(HEIGHT), max(2.0, float(size)))
    cx = (x0 + x1) / 2.0 - 0.5
    cy = (y0 + y1) / 2.0 - 0.5
    zx0 = max(-0.5, min(WIDTH - 0.5 - span_x, cx - span_x / 2.0))
    zy0 = max(-0.5, min(HEIGHT - 0.5 - span_y, cy - span_y / 2.0))
    return zx0, zx0 + span_x, zy0, zy0 + span_y, cy


def draw_overlays(camera_axes, rois, selected, style):
    artists = []
    show_rois = bool(style.get("show_rois", True))
    show_numbers = bool(style.get("show_port_numbers", True))
    show_zoom = bool(style.get("show_zoom", False))
    zoom_port = max(0, min(5, int(style.get("zoom_port", 2)) - 1))
    zoom_size = max(4.0, min(float(HEIGHT), float(style.get("zoom_size", 30))))
    zoom_box_size = float(style.get("zoom_box_size", 54))
    zoom_pos = style.get("zoom_position", "Bottom center")
    if zoom_pos not in CAMERA_ZOOM_POSITIONS:
        zoom_pos = CAMERA_ZOOM_POSITIONS[0]
    color, outline = _overlay_colors(style)
    label_sz = float(style.get("port_label_size", max(12.0, float(style.get("text_size", 10.0)))))
    for key, axis in camera_axes.items():
        for prev in getattr(axis, "_ifm_zoom_artists", ()):
            try:
                prev.remove()
            except Exception:
                pass
        axis._ifm_zoom_artists = []
        axis._ifm_zoom_axis = None

        for port, roi in enumerate(rois[key]):
            if roi is None:
                continue
            x0, x1, y0, y1 = roi
            if show_rois:
                lw = 1.6 if port == selected else 1.15
                box = Rectangle(
                    (x0 - 0.5, y0 - 0.5),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor=color,
                    linewidth=lw,
                    path_effects=[
                        pe.withStroke(linewidth=lw + 1.4, foreground=outline, alpha=0.85),
                        pe.Normal(),
                    ],
                )
                axis.add_patch(box)
                artists.append(box)
            if show_numbers:
                xc = (x0 + x1) / 2.0 - 0.5
                # Place centered neatly above the glowing spot, flipping below if near the top edge.
                if y1 <= HEIGHT - 28:
                    yt, va = y1 + 14.0, "bottom"
                else:
                    yt, va = max(2.0, y0 - 14.0), "top"
                label = axis.text(
                    xc,
                    yt,
                    f"{port + 1}",
                    color=color,
                    fontsize=label_sz,
                    fontweight="bold",
                    ha="center",
                    va=va,
                    clip_on=True,
                    path_effects=[
                        pe.withStroke(linewidth=2.6, foreground=outline, alpha=0.9),
                        pe.Normal(),
                    ],
                )
                artists.append(label)

        render_info = getattr(axis, "_ifm_camera_render", None)
        if show_zoom and render_info is not None:
            zroi = rois[key][zoom_port] if zoom_port < len(rois[key]) else None
            if zroi is not None:
                shown, cmap, norm = render_info
                zx0, zx1, zy0, zy1, cy = _zoom_bounds(zroi, zoom_size)
                cx = (zx0 + zx1) / 2.0
                bx0, by0, bw, bh = _zoom_inset_rect(zoom_pos, zoom_box_size)
                zax = axis.inset_axes([bx0, by0, bw, bh])
                zax.imshow(
                    shown,
                    origin="lower",
                    extent=(-0.5, WIDTH - 0.5, -0.5, HEIGHT - 0.5),
                    cmap=cmap,
                    norm=norm,
                    interpolation="nearest",
                    aspect="equal",
                )
                zax.set_xlim(zx0, zx1)
                zax.set_ylim(zy0, zy1)
                for sp in zax.spines.values():
                    sp.set_edgecolor(color)
                    sp.set_linewidth(1.4)
                    sp.set_path_effects(
                        [pe.withStroke(linewidth=2.4, foreground=outline, alpha=0.8), pe.Normal()]
                    )
                zax.set_xticks([])
                zax.set_yticks([])

                zbox = Rectangle(
                    (zx0, zy0),
                    zx1 - zx0,
                    zy1 - zy0,
                    fill=False,
                    edgecolor=color,
                    linewidth=1.05,
                    linestyle="--",
                    path_effects=[
                        pe.withStroke(linewidth=2.1, foreground=outline, alpha=0.85),
                        pe.Normal(),
                    ],
                )
                axis.add_patch(zbox)
                zoom_artists = [zax, zbox]

                if show_rois:
                    rx0, rx1, ry0, ry1 = zroi
                    inner_box = Rectangle(
                        (rx0 - 0.5, ry0 - 0.5),
                        rx1 - rx0,
                        ry1 - ry0,
                        fill=False,
                        edgecolor=color,
                        linewidth=1.2,
                        path_effects=[
                            pe.withStroke(linewidth=2.3, foreground=outline, alpha=0.85),
                            pe.Normal(),
                        ],
                    )
                    zax.add_patch(inner_box)

                inset_cx = (bx0 + bw / 2.0) * WIDTH
                inset_by0 = by0 * HEIGHT
                xa, xb = (zx1, 0.0) if cx < inset_cx else (zx0, 1.0)
                ya, yb = (zy0, 1.0) if cy >= inset_by0 else (zy1, 0.0)
                connector = ConnectionPatch(
                    xyA=(xa, ya),
                    coordsA="data",
                    axesA=axis,
                    xyB=(xb, yb),
                    coordsB="axes fraction",
                    axesB=zax,
                    color=color,
                    linewidth=1.3,
                    path_effects=[
                        pe.withStroke(linewidth=2.4, foreground=outline, alpha=0.85),
                        pe.Normal(),
                    ],
                    zorder=10,
                )
                axis.figure.add_artist(connector)
                zoom_artists.append(connector)
                axis._ifm_zoom_axis = zax
                axis._ifm_zoom_artists = zoom_artists
    if show_rois or show_numbers:
        handles = [
            Patch(facecolor="none", edgecolor=color, linewidth=1.6, label=f"Port {p + 1}")
            for p in range(6)
            if any(rois[k][p] is not None for k in ("out", "in"))
        ]
        if not handles:
            handles = [
                Patch(facecolor="none", edgecolor=color, linewidth=1.6, label=f"Port {p + 1}")
                for p in range(6)
            ]
        _apply_legend(camera_axes["out"], style, handles=handles)
    else:
        existing = camera_axes["out"].get_legend()
        if existing is not None:
            existing.remove()
    return artists
