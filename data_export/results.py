"""Compatible CSV tables, JSON settings and substituted text."""

import csv
import json
import math
from core.models import APP_TITLE, APP_VERSION
from data_io.hdf5_reader import _plain
from .reports import ifm_efficiency_report


def ifm_export_payload(result, figure_settings=None):
    """JSON-ready inputs, outputs, and assumptions for reproducibility."""
    keys = (
        "out_counts",
        "in_counts",
        "out_duration_s",
        "in_duration_s",
        "normalization",
        "manual_scale",
        "alpha",
        "ifm_port",
        "paired_port",
        "model",
        "n_ifm",
        "bomb_observed",
        "n_bomb",
        "n_ifm_sigma",
        "bomb_observed_sigma",
        "n_bomb_sigma",
        "covariance_ifm_bomb_observed",
        "eta_raw",
        "eta_raw_sigma",
        "eta_corrected",
        "eta_corrected_sigma",
        "valid",
        "warnings",
    )
    payload = {key: _plain(result[key]) for key in keys}
    payload.update(
        application=APP_TITLE,
        version=APP_VERSION,
        analysis="IFM efficiency",
        method="two-port excess/deficit; only bomb deficit divided by third-blade transmission",
        uncertainty="independent Poisson raw counts; alpha and T3 fixed; includes shared-count covariance",
    )
    if "out" in result:
        payload["files"] = {key: result[key].meta.path for key in ("out", "in")}
        payload["input_metadata"] = {key: result[key].meta.attrs for key in ("out", "in")}
        payload["cuts"] = {key: vars(result[key].cuts) for key in ("out", "in")}
        payload["outside_rois"] = {key: result[key].outside for key in ("out", "in")}
        payload["rois"] = result["rois"]
    if figure_settings is not None:
        payload["figure_settings"] = figure_settings
    return payload


def export_ifm_results(path, result, figure_settings=None):
    """Write raw counts, the normalized comparison, and the full derivation."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "port",
                "role",
                "object_out_counts",
                "object_in_counts",
                "object_out_duration_s",
                "object_in_duration_s",
                "object_out_rate_per_s",
                "object_in_rate_per_s",
                "out_scale_factor",
                "scaled_object_out_counts",
                "in_minus_scaled_out",
            ]
        )
        for i, (co, ci) in enumerate(zip(result["out_counts"], result["in_counts"])):
            role = (
                "IFM"
                if i + 1 == result["ifm_port"]
                else ("paired" if i + 1 == result["paired_port"] else "")
            )
            writer.writerow(
                [
                    i + 1,
                    role,
                    int(co),
                    int(ci),
                    result["out_duration_s"],
                    result["in_duration_s"],
                    co / result["out_duration_s"],
                    ci / result["in_duration_s"],
                    result["alpha"],
                    result["alpha"] * co,
                    ci - result["alpha"] * co,
                ]
            )
    with open(str(path) + ".settings.json", "w", encoding="utf-8") as handle:
        json.dump(ifm_export_payload(result, figure_settings), handle, indent=2, allow_nan=False)
    with open(str(path) + ".calculation.txt", "w", encoding="utf-8") as handle:
        handle.write(ifm_efficiency_report(result) + "\n")


def provenance(kind, result, settings):
    keys = ("out",) if kind == "quantum" else ("out", "in")
    selected = (
        {"out": result["selection"]} if kind == "quantum" else {key: result[key] for key in keys}
    )
    payload = {
        "application": APP_TITLE,
        "version": APP_VERSION,
        "analysis": kind,
        "files": {key: selected[key].meta.path for key in keys},
        "input_metadata": {key: selected[key].meta.attrs for key in keys},
        "cuts": {key: vars(selected[key].cuts) for key in keys},
        "rois": result["rois"],
    }
    payload["figure_settings"] = settings
    if kind == "quantum":
        payload.update(
            model=result["model"],
            efficiency_tolerance=result["eta_tolerance"],
            bin_offsets=result["offsets"],
            resolution_ns=result["resolution_ns"],
            conditioning="incident occupied windows",
            loss_method="Bernoulli unfolding",
            complete_windows_only=True,
            shade_ns=settings.get("shade_ns", [1.5625, 100.0]),
            integration_widths_s=result["windows_s"].tolist(),
        )
    else:
        payload.update(
            bin_s=result["bin_s"],
            joined_boundary_s=result["join_s"],
            visible_ports=[
                i + 1 for i, v in enumerate(settings.get("visible_ports", [True] * 6)) if v
            ],
            concatenation="separate acquisitions; Object Out then Object In",
            flux_rescaling=False,
        )
    return payload


def export_quantum(path, result, settings):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "integration_time_ns",
                "p_incident_n1_given_occupied",
                "p_incident_nge2_given_occupied",
                "raw_p_n1",
                "raw_p_nge2",
                "approx_multi_lower",
                "approx_multi_upper",
                "conditional_multi_upper95",
                "measured_multi_given_occupied",
                "bounded_offsets",
            ]
        )
        writer.writerows(
            zip(
                result["windows_s"] * 1e9,
                result["single"],
                result["multi"],
                result["raw_single"],
                result["raw_multi"],
                result["multi_lower"],
                result["multi_upper"],
                result["upper95"],
                result["measured_multi"],
                result["bounded"],
            )
        )
    with open(str(path) + ".settings.json", "w", encoding="utf-8") as handle:
        json.dump(provenance("quantum", result, settings), handle, indent=2)


def export_timelines(path, result, settings, progress=None):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "measurement",
                "port",
                "original_start_s",
                "original_end_s",
                "joined_start_s",
                "joined_end_s",
                "bin_width_s",
                "counts",
                "poisson_sigma",
            ]
        )
        for key in ("out", "in"):
            edges = result[key + "_edges"]
            counts = result[key + "_counts"]
            selected = result[key]
            shift = 0 if key == "out" else result["join_s"]
            label = "Object Out" if key == "out" else "Object In"
            for port in range(6):
                for index, value in enumerate(counts[port]):
                    if progress and index % 5000 == 0:
                        progress(
                            f"Writing {label} port {port+1}, bin {index+1}/{len(counts[port])}"
                        )
                    writer.writerow(
                        [
                            label,
                            port + 1,
                            selected.cuts.start_s + edges[index],
                            selected.cuts.start_s + edges[index + 1],
                            shift + edges[index],
                            shift + edges[index + 1],
                            edges[index + 1] - edges[index],
                            int(value),
                            math.sqrt(value),
                        ]
                    )
    with open(str(path) + ".settings.json", "w", encoding="utf-8") as handle:
        json.dump(provenance("timeline", result, settings), handle, indent=2)


def export_bundle(kind, path, result, settings, progress):
    """Stage a complete bundle before replacing files, including on cancellation."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from data_io.hdf5_reader import check_source_current

    path = Path(path)
    selected = [result["selection"]] if kind == "quantum" else [result[k] for k in ("out", "in")]
    with TemporaryDirectory(dir=path.parent) as folder:
        target = Path(folder) / path.name
        progress("Preparing numerical export…")
        if kind == "timeline":
            export_timelines(target, result, settings, progress)
        elif kind == "quantum":
            export_quantum(target, result, settings)
        elif kind == "ifm":
            export_ifm_results(target, result, settings)
        else:
            raise ValueError("Unknown analysis.")
        for s in selected:
            check_source_current(s.meta)
        progress("Saving completed files…")
        for file in Path(folder).iterdir():
            file.replace(path.parent / file.name)
    return path
