"""Photon-event records, validated cuts and common acquisition conventions."""

from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import numpy as np

APP_TITLE = "IFM Analysis Studio"
APP_VERSION = "2.0.0"
WIDTH, HEIGHT = 512, 256
READ_CHUNK = 1_000_000
MAX_TIMELINE_BINS = 100_000
ROI = tuple[int, int, int, int]
Progress = Callable[[str], None]

DEFAULT_OBJECT_OUT_FILE = (
    "/mnt/data/eldar/Eldar_IFM/ifm_parsed_data/All_data/obj_out_parsed_13kev_32kev_r123.h5"
)
DEFAULT_OBJECT_IN_FILE = (
    "/mnt/data/eldar/Eldar_IFM/ifm_parsed_data/All_data/obj_in_parsed_13kev_32kev_r123.h5"
)
DEFAULT_FILES = {
    "out": DEFAULT_OBJECT_OUT_FILE,
    "in": DEFAULT_OBJECT_IN_FILE,
}
DEFAULT_ROI_FILE = "/mnt/data/eldar/Eldar_IFM/ifm_parsed_data/ifm_port_rois.json"
DEFAULT_PORT_ROIS: tuple[ROI, ...] = (
    (53, 57, 209, 213),
    (114, 118, 207, 211),
    (174, 178, 205, 209),
    (347, 351, 200, 204),
    (407, 411, 198, 202),
    (468, 472, 196, 200),
)
DEFAULT_ENERGY_RANGE = (13.0, 32.0)


class Cancelled(Exception):
    pass


def _notify(progress, message):
    if progress is not None:
        progress(message)


@dataclass(frozen=True)
class DatasetMeta:
    path: str
    count: int
    start_s: float
    end_s: float
    attrs: dict
    size: int
    mtime_ns: int
    has_quality: bool

    @property
    def key(self):
        return self.path, self.size, self.mtime_ns


@dataclass(frozen=True)
class Cuts:
    start_s: float
    end_s: float
    energy_min: float
    energy_max: float
    good_energy_only: bool = True

    def validate(self, meta=None):
        if not all(
            math.isfinite(v) for v in (self.start_s, self.end_s, self.energy_min, self.energy_max)
        ):
            raise ValueError("Time and energy bounds must be finite numbers.")
        if self.end_s <= self.start_s:
            raise ValueError("End time must exceed start time.")
        if self.energy_max <= self.energy_min:
            raise ValueError("Energy maximum must exceed energy minimum.")
        if meta is not None:
            tolerance = 1e-8 * max(1.0, abs(meta.end_s), abs(meta.start_s))
            if self.start_s < meta.start_s - tolerance or self.end_s > meta.end_s + tolerance:
                raise ValueError(
                    f"Selected interval is outside {Path(meta.path).name}'s exported "
                    f"range ({meta.start_s:.12g}\u2013{meta.end_s:.12g} s)."
                )


def validate_rois(rois, complete=True):
    if len(rois) != 6:
        raise ValueError("Exactly six port ROIs are required.")
    for index, roi in enumerate(rois):
        if roi is None:
            if complete:
                raise ValueError(f"Draw or enter the ROI for Port {index+1}.")
            continue
        if len(roi) != 4 or any(int(v) != v for v in roi):
            raise ValueError(f"Port {index+1}: bounds must be integer pixel coordinates.")
        x0, x1, y0, y1 = roi
        if not (0 <= x0 < x1 <= WIDTH and 0 <= y0 < y1 <= HEIGHT):
            raise ValueError(f"Port {index+1}: invalid ROI bounds.")
        for other in range(index):
            if rois[other] is None:
                continue
            ox0, ox1, oy0, oy1 = rois[other]
            if max(x0, ox0) < min(x1, ox1) and max(y0, oy0) < min(y1, oy1):
                raise ValueError(f"Port {other+1} and Port {index+1} overlap. Adjust their bounds.")


@dataclass
class Selection:
    key: tuple
    times_s: np.ndarray
    ports: np.ndarray
    counts: np.ndarray
    eligible: int
    outside: int
    cuts: Cuts
    meta: DatasetMeta
