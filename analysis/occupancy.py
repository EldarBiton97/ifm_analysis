"""Complete, offset, sparse integration windows on sorted relative seconds."""

import math
import numpy as np
from core.models import READ_CHUNK, _notify


def sparse_window_histogram(times, duration, width, offset_fraction=0.0, progress=None):
    """Count multiplicities in complete fixed-width bins without empty arrays."""
    origin = offset_fraction * width
    total_bins = int(math.floor((duration - origin) / width))
    if total_bins < 1 or total_bins > np.iinfo(np.int64).max:
        raise ValueError("Integration-window count exceeds the supported range.")
    upper = origin + total_bins * width
    first = int(np.searchsorted(times, origin, side="left"))
    last = int(np.searchsorted(times, upper, side="left"))
    histogram = np.zeros(2, dtype=np.int64)
    pending_bin, pending_count = None, 0

    def add_counts(counts):
        nonlocal histogram
        if not len(counts):
            return
        current = np.bincount(np.asarray(counts, dtype=np.int64))
        if len(current) > len(histogram):
            histogram = np.pad(histogram, (0, len(current) - len(histogram)))
        histogram[: len(current)] += current

    for begin in range(first, last, READ_CHUNK):
        _notify(progress, "Counting sparse photon windows...")
        stop = min(begin + READ_CHUNK, last)
        indices = np.floor((times[begin:stop] - origin) / width).astype(np.int64)
        np.clip(indices, 0, total_bins - 1, out=indices)
        run_starts = np.r_[0, np.flatnonzero(indices[1:] != indices[:-1]) + 1]
        counts = np.diff(np.r_[run_starts, len(indices)])
        if pending_bin is not None:
            if indices[0] == pending_bin:
                counts[0] += pending_count
            else:
                add_counts([pending_count])
        add_counts(counts[:-1])
        pending_bin, pending_count = int(indices[-1]), int(counts[-1])
    if pending_bin is not None:
        add_counts([pending_count])
    occupied = int(histogram[1:].sum())
    histogram[0] = total_bins - occupied
    return {
        "counts": histogram,
        "total_bins": total_bins,
        "occupied": occupied,
        "photons": last - first,
        "duration_s": total_bins * width,
    }
