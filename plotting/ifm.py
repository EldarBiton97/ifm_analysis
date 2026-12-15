"""Vector port table and efficiency annotations."""

from matplotlib.patches import Patch
from .common import _apply_legend, _figure_grid
from .styles import default_figure_style


def draw_ifm_table(figure, result, style=None):
    """A journal-style table: aligned numbers, restrained rules, vector export."""
    style = style or default_figure_style("ifm")
    style.setdefault("kind", "ifm")
    r = result
    co, ci = r["out_counts"], r["in_counts"]
    out_label, in_label = style["xlabel"], style["ylabel"]
    caption = (
        f"Selected exposures: {out_label} {r['out_duration_s']:g} s; "
        f"{in_label} {r['in_duration_s']:g} s. Raw counts are shown; "
        f"efficiency uses Object Out x {r['alpha']:.6g}. "
        f"IFM / paired ports: {r['ifm_port']} / {r['paired_port']}. "
        f"Third Si blade: {r['model']['thickness_mm']:g} mm; "
        f"T3 = {100*r['model']['transmission']:.3f}%. "
        "Uncertainties: approximate counting-only 1 sigma."
    )
    if "out" in r:
        cuts = r["out"].cuts
        caption += f" Energy selection: {cuts.energy_min:g}\u2013{cuts.energy_max:g} keV."
        if any(bool(r[key].meta.attrs.get("synthetic_demo", False)) for key in ("out", "in")):
            caption = "SYNTHETIC DEMONSTRATION DATA. " + caption
    axis = _figure_grid(figure, 1, 1, style, caption)[0, 0]
    axis.set_axis_off()
    headers = [
        "Port",
        out_label + "\nphotons",
        in_label + "\nphotons",
        out_label + "\nphotons / s",
        in_label + "\nphotons / s",
    ]
    rows = []
    for i in range(6):
        rows.append(
            [
                style["subtitles"][i],
                f"{int(co[i]):,}",
                f"{int(ci[i]):,}",
                f"{co[i]/r['out_duration_s']:,.2f}",
                f"{ci[i]/r['in_duration_s']:,.2f}",
            ]
        )
    sum_out, sum_in = sum(map(int, co)), sum(map(int, ci))
    rows.append(
        [
            "Total",
            f"{sum_out:,}",
            f"{sum_in:,}",
            f"{sum_out/r['out_duration_s']:,.2f}",
            f"{sum_in/r['in_duration_s']:,.2f}",
        ]
    )
    table = axis.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="right",
        colWidths=[0.20, 0.21, 0.21, 0.19, 0.19],
        bbox=[0.015, 0.30, 0.97, 0.68],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(style["label_size"])
    for (row, col), cell in table.get_celld().items():
        cell.PAD = 0.07
        cell.set_edgecolor("#BBC4CB")
        cell.set_linewidth(0.45)
        cell.visible_edges = "B"
        cell.set_facecolor("white")
        cell.get_text().set_color("#263442")
        cell.get_text().set_ha("left" if col == 0 else "right")
        if row == 0:
            cell.visible_edges = "TB"
            cell.set_linewidth(1.1)
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color("#172C3E")
            cell.set_height(cell.get_height() * 1.5)
        elif row == 7:
            cell.visible_edges = "TB"
            cell.set_linewidth(1.0)
            cell.get_text().set_fontweight("bold")
        elif row in (r["ifm_port"], r["paired_port"]):
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color("#006B75")
    text_sz = style.get("text_size", style["tick_size"])
    for x, title, key in (
        (0.02, "Before blade correction", "eta_raw"),
        (0.53, "Third-blade-corrected IFM", "eta_corrected"),
    ):
        axis.text(
            x,
            0.23,
            title,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=text_sz,
            color="#4C5A64",
        )
        if r["valid"]:
            value = f"{100*r[key]:.2f} \u00b1 {100*r[key+'_sigma']:.2f}%"
        else:
            value = "Not physically interpretable"
        axis.text(
            x,
            0.17,
            value,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=style["title_size"] if r["valid"] else style["label_size"],
            fontweight="bold",
            color="#006B75" if r["valid"] else "#9B392B",
        )
    axis.text(
        0.02,
        0.06,
        f"Inferred IFM excess: {r['n_ifm']:,.2f}    |    "
        f"Corrected bomb absorption: {r['n_bomb']:,.2f}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=text_sz,
        color="#4C5A64",
    )
    handles = [
        Patch(
            facecolor="#006B75",
            edgecolor="none",
            label=f"IFM port (Port {r['ifm_port']}) & Companion (Port {r['paired_port']})",
        ),
        Patch(facecolor="#263442", edgecolor="none", label="Other interferometer ports"),
    ]
    _apply_legend(axis, style, handles=handles)
    return table
