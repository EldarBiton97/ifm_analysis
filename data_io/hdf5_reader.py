"""Read reconstructed events in bounded slices. Timestamps are in seconds."""

import os
from pathlib import Path
import math
import h5py
import numpy as np
from core.models import DatasetMeta, Cuts, WIDTH, HEIGHT, READ_CHUNK, _notify


def _plain(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return _plain(value.item()) if isinstance(value, np.bytes_) else value.item()
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def read_metadata(path: str) -> DatasetMeta:
    path = str(Path(path).resolve())
    stat = os.stat(path)
    with h5py.File(path, "r") as handle:
        if "photons" not in handle:
            raise ValueError("Select a parsed event HDF5 file, not a raw PX5 acquisition.")
        photons = handle["photons"]
        if not isinstance(photons, h5py.Group):
            raise ValueError("Expected a /photons group.")
        for column in ("x", "y", "toa_s", "energy_keV"):
            if (
                column not in photons
                or not isinstance(photons[column], h5py.Dataset)
                or photons[column].ndim != 1
            ):
                raise ValueError(f"Missing one-dimensional /photons/{column} column.")
        count = len(photons["toa_s"])
        if count < 2:
            raise ValueError("The parsed file must contain at least two reconstructed events.")
        if any(len(photons[name]) != count for name in ("x", "y", "energy_keV")):
            raise ValueError("Photon column lengths do not match.")
        has_quality = "bad_energy_pixels" in photons
        if has_quality and (
            photons["bad_energy_pixels"].ndim != 1 or len(photons["bad_energy_pixels"]) != count
        ):
            raise ValueError("bad_energy_pixels has the wrong length.")
        attrs = {name: _plain(value) for name, value in handle.attrs.items()}
        version = str(attrs.get("format_version", "1.0"))
        if not version.startswith("1."):
            raise ValueError(f"Unsupported parsed-event format version: {version}")
        sampled = np.unique(np.linspace(0, count - 1, min(128, count), dtype=np.int64))
        times = photons["toa_s"][sampled]
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
            raise ValueError("Photon ToAs must be finite and sorted; regenerate the parsed file.")
        start = float(attrs.get("export_time_start_s", times[0]))
        end = float(attrs.get("export_time_end_s", times[-1]))
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            raise ValueError("The file has an invalid acquisition time range.")
        if times[0] < start - 1e-8 or times[-1] > end + 1e-8:
            raise ValueError("Exported photon timestamps exceed the file's declared time interval.")
    return DatasetMeta(path, count, start, end, attrs, stat.st_size, stat.st_mtime_ns, has_quality)


def _h5_bound(dataset, value, right=False):
    """Binary search sorted timestamps without loading the entire column."""
    lo, hi = 0, len(dataset)
    while lo < hi:
        mid = (lo + hi) // 2
        current = float(dataset[mid])
        if current < value or (right and current == value):
            lo = mid + 1
        else:
            hi = mid
    return lo


def check_source_current(meta):
    stat = os.stat(meta.path)
    if (stat.st_size, stat.st_mtime_ns) != (meta.size, meta.mtime_ns):
        raise ValueError("This parsed file changed on disk. Load it again to refresh its metadata.")


def iter_selected_chunks(meta: DatasetMeta, cuts: Cuts, progress=None):
    cuts.validate(meta)
    check_source_current(meta)
    with h5py.File(meta.path, "r") as handle:
        photons = handle["photons"]
        first = _h5_bound(photons["toa_s"], cuts.start_s)
        last = _h5_bound(photons["toa_s"], cuts.end_s, right=True)
        previous_time = -np.inf
        for begin in range(first, last, READ_CHUNK):
            stop = min(last, begin + READ_CHUNK)
            _notify(
                progress, f"Reading {Path(meta.path).name}: {(stop-first)/max(1,last-first):.0%}"
            )
            times = photons["toa_s"][begin:stop].astype(np.float64)
            if (
                not np.all(np.isfinite(times))
                or np.any(np.diff(times) < 0)
                or (times.size and times[0] < previous_time)
            ):
                raise ValueError("Unsorted or nonfinite photon timestamps in the parsed file.")
            if times.size:
                previous_time = times[-1]
            energy = photons["energy_keV"][begin:stop]
            accepted = (
                np.isfinite(energy) & (energy >= cuts.energy_min) & (energy <= cuts.energy_max)
            )
            if cuts.good_energy_only and meta.has_quality:
                accepted &= photons["bad_energy_pixels"][begin:stop] == 0
            x, y = photons["x"][begin:stop], photons["y"][begin:stop]
            if any(
                not np.issubdtype(v.dtype, np.integer)
                and (not np.all(np.isfinite(v)) or np.any(v != np.floor(v)))
                for v in (x, y)
            ):
                raise ValueError("Expected finite integer pixel coordinates.")
            if np.any((x < 0) | (x >= WIDTH) | (y < 0) | (y >= HEIGHT)):
                raise ValueError("Pixel coordinates are outside the 512\u00d7256 sensor geometry.")
            yield times[accepted], x[accepted], y[accepted]
