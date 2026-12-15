"""Streaming detector counts and six-port assignment."""

import numpy as np
from core.models import WIDTH, HEIGHT, Cuts, Selection, DatasetMeta, validate_rois
from data_io.hdf5_reader import iter_selected_chunks


def count_image(meta: DatasetMeta, cuts: Cuts, progress=None) -> tuple[np.ndarray, int]:
    """Accumulate int64 reconstructed counts, indexed as image[y, x]."""
    image = np.zeros((HEIGHT, WIDTH), dtype=np.int64)
    accepted = 0
    for _, x, y in iter_selected_chunks(meta, cuts, progress):
        index = y.astype(np.int64) * WIDTH + x.astype(np.int64)
        image += np.bincount(index, minlength=HEIGHT * WIDTH).reshape(HEIGHT, WIDTH)
        accepted += len(index)
    return image, accepted


def select_ports(meta: DatasetMeta, cuts: Cuts, rois: tuple, progress=None) -> Selection:
    """Assign eligible photons to validated, disjoint half-open rectangles."""
    validate_rois(rois)
    key = meta.key, cuts, tuple(rois)
    time_parts, port_parts = [], []
    eligible = 0
    for times, x, y in iter_selected_chunks(meta, cuts, progress):
        assigned = np.full(len(times), -1, dtype=np.int8)
        for index, (x0, x1, y0, y1) in enumerate(rois):
            assigned[(x >= x0) & (x < x1) & (y >= y0) & (y < y1)] = index
        chosen = assigned >= 0
        time_parts.append(times[chosen])
        port_parts.append(assigned[chosen])
        eligible += len(times)
    times = np.concatenate(time_parts) if time_parts else np.empty(0, dtype=np.float64)
    ports = np.concatenate(port_parts) if port_parts else np.empty(0, dtype=np.int8)
    result = Selection(
        key,
        times,
        ports,
        np.bincount(ports, minlength=6),
        eligible,
        eligible - len(times),
        cuts,
        meta,
    )
    return result
