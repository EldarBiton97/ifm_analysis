"""Single-worker bounded memoization of expensive passes."""

from collections import OrderedDict
import numpy as np
from core.models import _notify, validate_rois, DatasetMeta, Cuts, Selection, Progress, ROI
from data_io.hdf5_reader import check_source_current
from .occupancy import sparse_window_histogram
from .photon_selection import count_image, select_ports
from .timelines import port_histograms


class AnalysisEngine:
    """Serialized worker-side caches: masks/selections, images and window counts."""

    def __init__(self):
        self.images = OrderedDict()
        self.selections = OrderedDict()
        self.quantum_cache = OrderedDict()
        self.timeline_cache = OrderedDict()
        self.read_passes = 0
        self.histogram_passes = 0

    @staticmethod
    def _remember(cache, key, value, limit=2):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > limit:
            cache.popitem(last=False)
        return value

    def image(
        self, meta: DatasetMeta, cuts: Cuts, progress: Progress | None = None
    ) -> tuple[np.ndarray, int]:
        check_source_current(meta)
        key = meta.key, cuts
        if key in self.images:
            return self.images[key]
        self.read_passes += 1
        image, accepted = count_image(meta, cuts, progress)
        check_source_current(meta)
        return self._remember(self.images, key, (image, accepted), limit=4)

    def selection(
        self, meta: DatasetMeta, cuts: Cuts, rois: tuple[ROI, ...], progress: Progress | None = None
    ) -> Selection:
        check_source_current(meta)
        validate_rois(rois)
        key = meta.key, cuts, tuple(rois)
        if key in self.selections:
            self.selections.move_to_end(key)
            return self.selections[key]
        self.read_passes += 1
        result = select_ports(meta, cuts, rois, progress)
        check_source_current(meta)
        return self._remember(self.selections, key, result)

    def quantum_histograms(
        self,
        selected: Selection,
        resolution_ns: float,
        largest_ms: float,
        points: int,
        offsets: int,
        progress: Progress | None = None,
    ) -> dict:
        check_source_current(selected.meta)
        if len(selected.times_s) < 2:
            raise ValueError("Fewer than two accepted photons lie inside the six port ROIs.")
        duration = selected.cuts.end_s - selected.cuts.start_s
        if not (resolution_ns > 0 and largest_ms * 1e6 > resolution_ns):
            raise ValueError(
                "The largest integration window must exceed the positive timing resolution."
            )
        if largest_ms * 1e-3 > duration / 10:
            raise ValueError(
                "Use a largest window no longer than one tenth of the selected acquisition."
            )
        if not (2 <= points <= 100 and 1 <= offsets <= 16):
            raise ValueError("Use 2\u2013100 integration widths and 1\u201316 bin offsets.")
        key = selected.key, resolution_ns, largest_ms, points, offsets
        if key in self.quantum_cache:
            return self.quantum_cache[key]
        windows = np.geomspace(resolution_ns * 1e-9, largest_ms * 1e-3, points)
        relative = (
            selected.times_s
            if selected.cuts.start_s == 0
            else selected.times_s - selected.cuts.start_s
        )
        histograms = []
        for index, window in enumerate(windows):
            _notify(progress, f"Sparse coincidence windows: {index+1}/{len(windows)}")
            per_offset = []
            for offset in range(offsets):
                per_offset.append(
                    sparse_window_histogram(relative, duration, window, offset / offsets, progress)
                )
                self.histogram_passes += 1
            histograms.append(per_offset)
        result = {
            "windows_s": windows,
            "histograms": histograms,
            "selection": selected,
            "resolution_ns": resolution_ns,
            "offsets": offsets,
        }
        return self._remember(self.quantum_cache, key, result)

    def timelines(
        self, out: Selection, inside: Selection, bin_s: float, progress: Progress | None = None
    ) -> dict:
        check_source_current(out.meta)
        check_source_current(inside.meta)
        key = out.key, inside.key, bin_s
        if key in self.timeline_cache:
            return self.timeline_cache[key]
        _notify(progress, "Binning the six port timelines...")
        out_edges, out_counts = port_histograms(out, bin_s, progress)
        in_edges, in_counts = port_histograms(inside, bin_s, progress)
        result = {
            "out": out,
            "in": inside,
            "bin_s": bin_s,
            "out_edges": out_edges,
            "in_edges": in_edges,
            "out_counts": out_counts,
            "in_counts": in_counts,
            "join_s": out.cuts.end_s - out.cuts.start_s,
        }
        return self._remember(self.timeline_cache, key, result)
