"""Port counts in local acquisition seconds, including the last partial bin."""

import math
import numpy as np
from core.models import MAX_TIMELINE_BINS, READ_CHUNK, _notify


def port_histograms(selected, bin_s, progress=None):
    duration = selected.cuts.end_s - selected.cuts.start_s
    if not (math.isfinite(bin_s) and bin_s > 0):
        raise ValueError("Timeline bin width must be positive.")
    bins = max(1, int(math.ceil(duration / bin_s)))
    if bins > MAX_TIMELINE_BINS:
        raise ValueError(f"Use larger timeline bins (at most {MAX_TIMELINE_BINS:,} bins per run).")
    edges = np.arange(bins + 1, dtype=np.float64) * bin_s
    edges[-1] = duration
    # Retain the exact per-event expression, accumulating bounded integer blocks.
    counts = np.zeros((6, bins), dtype=np.int64)
    for start in range(0, len(selected.times_s), READ_CHUNK):
        _notify(progress, f"Binning timelines: {start:,} / {len(selected.times_s):,}")
        chunk = slice(start, start + READ_CHUNK)
        relative = selected.times_s[chunk] - selected.cuts.start_s
        indices = np.minimum((relative / bin_s).astype(np.int64), bins - 1)
        encoded = selected.ports[chunk].astype(np.int64) * bins + indices
        counts += np.bincount(encoded, minlength=6 * bins).reshape(6, bins)
    return edges, counts
