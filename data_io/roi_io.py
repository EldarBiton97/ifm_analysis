"""Version-one six-port JSON, including unfinished layouts."""

import json
from pathlib import Path
from core.models import WIDTH, HEIGHT, DEFAULT_ROI_FILE, DEFAULT_PORT_ROIS, validate_rois


def validate_sets(rois: dict, shared: bool) -> None:
    for key in ("out", "in"):
        validate_rois(rois[key], complete=False)
    if shared and rois["out"] != rois["in"]:
        raise ValueError("Shared ROI sets must match.")


def save_rois(path, rois: dict, shared: bool):
    validate_sets(rois, shared)
    payload = {
        "format": "IFM port ROIs",
        "version": 1,
        "geometry": [WIDTH, HEIGHT],
        "shared": shared,
        "rois": rois,
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_rois(path) -> tuple[dict, bool]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "IFM port ROIs" or payload.get("geometry") != [WIDTH, HEIGHT]:
        raise ValueError(f"Expected a {WIDTH} × {HEIGHT} IFM ROI definition.")
    rois = {
        key: [None if roi is None else tuple(roi) for roi in payload["rois"][key]]
        for key in ("out", "in")
    }
    shared = bool(payload.get("shared", False))
    validate_sets(rois, shared)
    return rois, shared


def default_rois(path=DEFAULT_ROI_FILE) -> tuple[dict, bool]:
    """Load the default six-port ROI JSON if present, falling back to DEFAULT_PORT_ROIS."""
    if path:
        try:
            if Path(path).is_file():
                return load_rois(path)
        except Exception:
            pass
    return {"out": list(DEFAULT_PORT_ROIS), "in": list(DEFAULT_PORT_ROIS)}, True
