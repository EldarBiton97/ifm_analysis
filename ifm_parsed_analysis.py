"""IFM analysis of reconstructed photon events (standard Tkinter/ttk).

Install: python -m pip install numpy matplotlib h5py
Run:     python ifm_parsed_analysis_tk.py
Demo:    python ifm_parsed_analysis_tk.py --demo
Checks:  python ifm_parsed_analysis_tk.py --self-test

Input: the HDF5 files written by ifm_preprocess_export.py, format version 1.
The program reads /photons/{x,y,toa_s,energy_keV,bad_energy_pixels}.  It never
parses .t3p data, recalibrates ToT, or repeats charge-sharing reconstruction.

Four tabs: camera images and six rectangular port ROIs; a loss-corrected
N=1 / N>=2 plot using Object Out; six joined Object Out -> Object In timelines;
a publication-style port-count table and a detailed IFM-efficiency calculation.

The IFM-efficiency tab uses the supplied two-port count-difference method.
Only the inferred bomb deficit is corrected for the third Si blade (0.186 mm
by default), since the bomb lies between blades 2 and 3. The first two blades
and upstream wedge are common losses. This model is independent of the
three-blade/CdTe model used for the single-photon probability plot.
Exposure normalization is explicit: duration matching (default), raw counts,
or a manual total Out-to-In fluence factor. The tab shows raw integer counts
and count rates, and exports the table plus a full substituted calculation.
Efficiency errors propagate four independent Poisson counts with their
shared-count covariance, treating the scale factor and transmission as fixed.
Negative inferred signals/absorption are retained and marked nonphysical.
Each tab has toolbar size and legend controls, a working Subplot configuration
tool, draggable legends, and Figure settings for editable labels, font sizes
(headline, axis/subplot, tick, legend, and text/caption), legend placement,
subplot margins, width and height.
In the Six Port Timelines tab, each of the six port subplots can be individually
included or omitted from the figure. Use Arrange subplots for Automatic,
Vertical, or Custom row/column positions; Stack ports 2 and 5 displays that
pair vertically. Custom positions use row 1 at the top and column 1 at left.
Camera subplot titles have separate switches for appended time and energy
ranges. Turn both off to use only your title; an empty title hides all its text.
Oversized figures scroll in both directions. Integration time increases rightward.
ROIs use integer pixel bounds [x_min,x_max) and [y_min,y_max). Time cuts are
inclusive at both endpoints; quantum statistics use only complete windows.

The Single-Photon Regime tab's loss correction uses independent Bernoulli detection with efficiency eta.
If Q is the measured photon-number generating function, then
P(z)=Q((z-1+eta)/eta). With a=(eta-1)/eta and measured occupied-bin counts C_m:
  D = sum_{m>=1} C_m (1-a**m)
  P_incident(N=1 | N>=1) = sum m*C_m*a**(m-1)/(eta*D)
  P_incident(N>=2 | N>=1) = 1 - P_incident(N=1 | N>=1).
This is the previous dashboard's correction, evaluated without subtracting
nearly equal probabilities. It uses measured multiplicities, not an assumed
Poisson source or storage-ring filling pattern. It needs a constant, modeled
efficiency greater than 0.5. Three equal Si blades are an explicit approximation;
ROI/energy acceptance and path-weighted wedge losses can be included in an
additional transmission factor. CdTe is an intrinsic interaction efficiency,
not a measured full-energy or event-selection efficiency.

The plotted probability is conditional on an incident occupied time window.
Time windows reach the assumed camera resolution, not the shorter physical
transit time. The shaded interval is selected by the user, not a fitted boundary.
Negative finite-sample unfolding estimates are bounded to [0,1] and counted
in the report; their original values are retained in CSV exports.

The optional band combines an approximate multinomial delta-method statistical
band and the envelope from an editable absolute efficiency tolerance. Offset
repetitions reuse photons, so they do not increase the statistical sample size.
The reported 95% upper bound uses the measured multiphoton-window fraction
divided by eta**2; the zero-count bound is 1-0.05**(1/n_occupied). These statistical
statements assume independent identically distributed windows. No absorption
uncertainty is invented when its tolerance is zero.

Physics sources:
  CdTe: https://physics.nist.gov/PhysRefData/XrayMassCoef/ComTab/telluride.html
  Silicon beta, blade thickness, energy: supplied experimental parameters.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import time
import os
import sys
import tempfile
import threading
import textwrap
import traceback
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import LogNorm, is_color_like, to_hex


APP_TITLE = "IFM Parsed-Data Analysis \u2014 Tkinter"
APP_VERSION = "1.6.0-tk"
WIDTH, HEIGHT = 512, 256
READ_CHUNK = 1_000_000
MAX_TIMELINE_BINS = 100_000
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
OUT_COLOR, IN_COLOR = "#0072B2", "#D55E00"
QUANTUM_MARKERS = OrderedDict([
    ("Circle (o)", "o"),
    ("Star (*)", "*"),
    ("Triangle up (^)", "^"),
    ("Triangle down (v)", "v"),
    ("Square (s)", "s"),
    ("Diamond (D)", "D"),
    ("Pentagon (p)", "p"),
    ("Hexagon (h)", "h"),
    ("Plus (+)", "+"),
    ("Cross (x)", "x"),
    ("None", ""),
])
SUBPLOT_PARAM_NAMES = ("left", "bottom", "right", "top", "wspace", "hspace")
LEGEND_LOCATIONS = (
    "best",
    "outside top",
    "outside right",
    "outside bottom",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "upper center",
    "lower center",
    "center left",
    "center right",
    "center",
    "hide",
)
ROI = tuple[int, int, int, int]
Progress = Callable[[str], None]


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
        if not all(math.isfinite(v) for v in (
            self.start_s, self.end_s, self.energy_min, self.energy_max
        )):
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


def _plain(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def read_metadata(path: str) -> DatasetMeta:
    path = str(Path(path).resolve())
    stat = os.stat(path)
    with h5py.File(path, "r") as handle:
        if "photons" not in handle:
            raise ValueError("Select a parsed event HDF5 file, not a raw PX5 acquisition.")
        photons = handle["photons"]
        for column in ("x", "y", "toa_s", "energy_keV"):
            if column not in photons or photons[column].ndim != 1:
                raise ValueError(f"Missing one-dimensional /photons/{column} column.")
        count = len(photons["toa_s"])
        if count < 2:
            raise ValueError("The parsed file must contain at least two reconstructed events.")
        if any(len(photons[name]) != count for name in ("x", "y", "energy_keV")):
            raise ValueError("Photon column lengths do not match.")
        has_quality = "bad_energy_pixels" in photons
        if has_quality and len(photons["bad_energy_pixels"]) != count:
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
            _notify(progress, f"Reading {Path(meta.path).name}: {(stop-first)/max(1,last-first):.0%}")
            times = photons["toa_s"][begin:stop].astype(np.float64)
            if (not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0)
                    or (times.size and times[0] < previous_time)):
                raise ValueError("Unsorted or nonfinite photon timestamps in the parsed file.")
            if times.size:
                previous_time = times[-1]
            energy = photons["energy_keV"][begin:stop]
            accepted = np.isfinite(energy) & (energy >= cuts.energy_min) & (energy <= cuts.energy_max)
            if cuts.good_energy_only and meta.has_quality:
                accepted &= photons["bad_energy_pixels"][begin:stop] == 0
            x, y = photons["x"][begin:stop], photons["y"][begin:stop]
            if np.any((x < 0) | (x >= WIDTH) | (y < 0) | (y >= HEIGHT)):
                raise ValueError("Pixel coordinates are outside the 512\u00d7256 sensor geometry.")
            yield times[accepted], x[accepted], y[accepted]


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

    def image(self, meta, cuts, progress=None):
        check_source_current(meta)
        key = meta.key, cuts
        if key in self.images:
            return self.images[key]
        image = np.zeros((HEIGHT, WIDTH), dtype=np.int64)
        accepted = 0
        self.read_passes += 1
        for _, x, y in iter_selected_chunks(meta, cuts, progress):
            index = y.astype(np.int64) * WIDTH + x.astype(np.int64)
            image += np.bincount(index, minlength=HEIGHT*WIDTH).reshape(HEIGHT, WIDTH)
            accepted += len(index)
        return self._remember(self.images, key, (image, accepted), limit=4)

    def selection(self, meta, cuts, rois, progress=None):
        check_source_current(meta)
        validate_rois(rois)
        key = meta.key, cuts, tuple(rois)
        if key in self.selections:
            self.selections.move_to_end(key)
            return self.selections[key]
        self.read_passes += 1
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
        result = Selection(key, times, ports, np.bincount(ports, minlength=6),
                           eligible, eligible-len(times), cuts, meta)
        return self._remember(self.selections, key, result)

    def quantum_histograms(self, selected, resolution_ns, largest_ms, points, offsets, progress=None):
        check_source_current(selected.meta)
        if len(selected.times_s) < 2:
            raise ValueError("Fewer than two accepted photons lie inside the six port ROIs.")
        duration = selected.cuts.end_s - selected.cuts.start_s
        if not (resolution_ns > 0 and largest_ms * 1e6 > resolution_ns):
            raise ValueError("The largest integration window must exceed the positive timing resolution.")
        if largest_ms * 1e-3 > duration / 10:
            raise ValueError("Use a largest window no longer than one tenth of the selected acquisition.")
        if not (2 <= points <= 100 and 1 <= offsets <= 16):
            raise ValueError("Use 2\u2013100 integration widths and 1\u201316 bin offsets.")
        key = selected.key, resolution_ns, largest_ms, points, offsets
        if key in self.quantum_cache:
            return self.quantum_cache[key]
        windows = np.geomspace(resolution_ns * 1e-9, largest_ms * 1e-3, points)
        relative = selected.times_s - selected.cuts.start_s
        histograms = []
        for index, window in enumerate(windows):
            _notify(progress, f"Sparse coincidence windows: {index+1}/{len(windows)}")
            per_offset = []
            for offset in range(offsets):
                per_offset.append(sparse_window_histogram(relative, duration, window, offset / offsets, progress))
                self.histogram_passes += 1
            histograms.append(per_offset)
        result = {"windows_s": windows, "histograms": histograms, "selection": selected,
                  "resolution_ns": resolution_ns, "offsets": offsets}
        return self._remember(self.quantum_cache, key, result)

    def timelines(self, out, inside, bin_s, progress=None):
        check_source_current(out.meta)
        check_source_current(inside.meta)
        key = out.key, inside.key, bin_s
        if key in self.timeline_cache:
            return self.timeline_cache[key]
        _notify(progress, "Binning the six port timelines...")
        out_edges, out_counts = port_histograms(out, bin_s)
        in_edges, in_counts = port_histograms(inside, bin_s)
        result = {"out": out, "in": inside, "bin_s": bin_s,
                  "out_edges": out_edges, "in_edges": in_edges,
                  "out_counts": out_counts, "in_counts": in_counts,
                  "join_s": out.cuts.end_s-out.cuts.start_s}
        return self._remember(self.timeline_cache, key, result)


def sparse_window_histogram(times, duration, width, offset_fraction=0.0, progress=None):
    """Count multiplicities in complete fixed-width bins without empty arrays."""
    origin = offset_fraction * width
    total_bins = int(math.floor((duration-origin) / width))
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
            histogram = np.pad(histogram, (0, len(current)-len(histogram)))
        histogram[:len(current)] += current

    for begin in range(first, last, READ_CHUNK):
        _notify(progress, "Counting sparse photon windows...")
        stop = min(begin+READ_CHUNK, last)
        indices = np.floor((times[begin:stop]-origin)/width).astype(np.int64)
        indices = np.clip(indices, 0, total_bins-1)
        run_starts = np.r_[0, np.flatnonzero(indices[1:] != indices[:-1])+1]
        run_bins = indices[run_starts]
        counts = np.diff(np.r_[run_starts, len(indices)])
        if pending_bin is not None:
            if run_bins[0] == pending_bin:
                counts[0] += pending_count
            else:
                add_counts([pending_count])
        add_counts(counts[:-1])
        pending_bin, pending_count = int(run_bins[-1]), int(counts[-1])
    if pending_bin is not None:
        add_counts([pending_count])
    occupied = int(histogram[1:].sum())
    histogram[0] = total_bins-occupied
    return {"counts": histogram, "total_bins": total_bins, "occupied": occupied,
            "photons": last-first, "duration_s": total_bins*width}


def loss_model(energy_keV=26.5, beta=1.58e-9, blade_um=150.0, cdte_mm=1.0,
               other_transmission=1.0):
    # This two-point CdTe interpolation must not cross the 26.7112-keV Cd edge.
    if not (20.0 <= energy_keV <= 26.7112):
        raise ValueError("This CdTe interpolation supports 20\u201326.7112 keV below the Cd K edge.")
    if min(beta, blade_um, cdte_mm) <= 0 or not (0 < other_transmission <= 1):
        raise ValueError("Use positive material parameters and other transmission in (0,1].")
    wavelength_A = 12.398419843320026 / energy_keV
    theta = math.asin(wavelength_A / (2*(5.431020511/math.sqrt(3))))
    silicon_mu = 4*math.pi*beta / (wavelength_A*1e-10)
    blade_transmission = math.exp(-silicon_mu*blade_um*1e-6/math.cos(theta))
    fraction = math.log(energy_keV/20.0)/math.log(26.7112/20.0)
    mu_rho = math.exp(math.log(21.44)+fraction*(math.log(9.834)-math.log(21.44)))
    cdte_efficiency = -math.expm1(-mu_rho*5.85*cdte_mm/10.0)
    eta = blade_transmission**3 * cdte_efficiency * other_transmission
    if not (0.5 < eta <= 1):
        raise ValueError(f"The modeled efficiency is {eta:.5g}; unfolding needs eta > 0.5.")
    return {"eta": eta, "blade_transmission": blade_transmission,
            "crystal_transmission": blade_transmission**3, "cdte_efficiency": cdte_efficiency,
            "other_transmission": other_transmission, "energy_keV": energy_keV,
            "beta": beta, "blade_um": blade_um, "cdte_mm": cdte_mm,
            "bragg_deg": math.degrees(theta)}


def unfold_histogram(histogram, eta):
    if not (0.5 < eta <= 1):
        raise ValueError("Bernoulli loss unfolding requires 0.5 < eta <= 1.")
    counts = np.asarray(histogram[1:], dtype=np.float64)
    occupied = float(counts.sum())
    if occupied == 0:
        return {"single": np.nan, "multi": np.nan, "raw_single": np.nan,
                "raw_multi": np.nan, "sigma": np.nan, "bounded": False}
    m = np.arange(1, len(counts)+1, dtype=np.int64)
    a = (eta-1.0)/eta
    d = 1.0-np.power(a, m)
    s = m*np.power(a, m-1)/eta
    # Use exact equal weights for m=1, removing a source of roundoff error.
    d[0] = s[0] = 1.0/eta
    denominator = float(counts @ d)
    raw_single = float(counts @ s) / denominator
    raw_multi = float(counts @ (d-s)) / denominator
    sigma = math.sqrt(max(0., float(counts @ ((s-raw_single*d)**2)))) / denominator
    single = float(np.clip(raw_single, 0.0, 1.0))
    return {"single": single, "multi": 1.0-single,
            "raw_single": raw_single, "raw_multi": raw_multi, "sigma": sigma,
            "bounded": raw_single < -1e-12 or raw_single > 1.0+1e-12}


def measured_upper_bound(histogram):
    occupied = int(np.sum(histogram[1:]))
    multiple = int(np.sum(histogram[2:]))
    if occupied == 0:
        return 1.0
    if multiple == 0:
        return float(-np.expm1(math.log(0.05)/occupied))
    # One-sided 95% Wilson upper limit; an approximation for independent bins.
    z = 1.6448536269514722
    fraction = multiple/occupied
    denominator = 1.0+z*z/occupied
    center = (fraction+z*z/(2*occupied))/denominator
    half = z/denominator*math.sqrt(fraction*(1-fraction)/occupied+z*z/(4*occupied**2))
    return min(1., center+half)


def corrected_quantum_result(histograms, model, eta_tolerance=0.0):
    eta = model["eta"]
    if eta_tolerance < 0 or eta-eta_tolerance <= 0.5 or eta+eta_tolerance > 1:
        raise ValueError("Efficiency \u00b1 tolerance must remain in (0.5,1]. Tolerance is absolute.")
    grid = np.unique(np.linspace(eta-eta_tolerance, eta+eta_tolerance, 9))
    single, multi, lower, upper, raw_single, raw_multi, bound95, bounded = [], [], [], [], [], [], [], []
    measured_multi = []
    for per_offset in histograms["histograms"]:
        central = [unfold_histogram(h["counts"], eta) for h in per_offset]
        s = float(np.nanmean([v["single"] for v in central]))
        m = float(np.nanmean([v["multi"] for v in central]))
        single.append(s); multi.append(m)
        raw_single.append(float(np.nanmean([v["raw_single"] for v in central])))
        raw_multi.append(float(np.nanmean([v["raw_multi"] for v in central])))
        bounded.append(sum(v["bounded"] for v in central))
        lows, highs = [], []
        for efficiency in grid:
            transformed = [unfold_histogram(h["counts"], float(efficiency)) for h in per_offset]
            estimate = float(np.nanmean([v["multi"] for v in transformed]))
            # Offsets are correlated. Do not divide variance by their count.
            sigma = math.sqrt(float(np.nanmean([v["sigma"]**2 for v in transformed])))
            lows.append(max(0., estimate-1.96*sigma))
            highs.append(min(1., estimate+1.96*sigma))
        lower.append(min(lows)); upper.append(max(highs))
        # Maximum over offsets avoids declaring them independent observations.
        bound95.append(min(1., max(measured_upper_bound(h["counts"]) for h in per_offset)
                              / (eta-eta_tolerance)**2))
        measured_multi.append(float(np.mean([
            h["counts"][2:].sum()/max(1,h["occupied"]) for h in per_offset
        ])))
    return {**histograms, "model": model, "eta_tolerance": eta_tolerance,
            "single": np.asarray(single), "multi": np.asarray(multi),
            "multi_lower": np.asarray(lower), "multi_upper": np.asarray(upper),
            "raw_single": np.asarray(raw_single), "raw_multi": np.asarray(raw_multi),
            "upper95": np.asarray(bound95), "bounded": np.asarray(bounded),
            "measured_multi": np.asarray(measured_multi)}


def port_histograms(selected, bin_s):
    duration = selected.cuts.end_s-selected.cuts.start_s
    if not (math.isfinite(bin_s) and bin_s > 0):
        raise ValueError("Timeline bin width must be positive.")
    bins = max(1, int(math.ceil(duration/bin_s)))
    if bins > MAX_TIMELINE_BINS:
        raise ValueError(f"Use larger timeline bins (at most {MAX_TIMELINE_BINS:,} bins per run).")
    edges = np.arange(bins+1, dtype=np.float64)*bin_s
    edges[-1] = duration
    relative = selected.times_s-selected.cuts.start_s
    indices = np.minimum((relative/bin_s).astype(np.int64), bins-1)
    encoded = selected.ports.astype(np.int64)*bins+indices
    counts = np.bincount(encoded, minlength=6*bins).reshape(6,bins)
    return edges, counts


IFM_NORMALIZATIONS = {
    "Match selected durations": "duration",
    "Raw counts (equal exposures)": "raw",
    "Manual Object Out scale factor": "manual",
}


def third_blade_model(energy_keV=26.5, beta=1.5829974e-9,
                      thickness_mm=0.186, angle_deg=4.279):
    """Beer-Lambert intensity transmission through ONLY the third Si blade.

    angle_deg is measured from the blade surface normal, so the path length
    is thickness / cos(angle). Beta is the supplied value at energy_keV.
    This is separate from the three-blade/detector quantum loss model.
    """
    values = (energy_keV, beta, thickness_mm, angle_deg)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Third-blade parameters must be finite.")
    if energy_keV <= 0 or beta < 0 or thickness_mm < 0 or not 0 <= angle_deg < 90:
        raise ValueError("Use energy > 0, beta and thickness >= 0, and an angle from 0 to <90 degrees.")
    wavelength_cm = 12.398419843320026e-8 / energy_keV
    mu_cm_inv = 4 * math.pi * beta / wavelength_cm
    thickness_cm = thickness_mm / 10.
    path_cm = thickness_cm / math.cos(math.radians(angle_deg))
    optical_depth = mu_cm_inv * path_cm
    if not math.isfinite(optical_depth) or optical_depth > 700:
        raise ValueError("Third-blade transmission is too close to zero for a stable correction.")
    transmission = math.exp(-optical_depth)
    return dict(energy_keV=energy_keV, beta=beta, thickness_mm=thickness_mm,
                angle_deg=angle_deg, wavelength_cm=wavelength_cm,
                mu_cm_inv=mu_cm_inv, thickness_cm=thickness_cm, path_cm=path_cm,
                optical_depth=optical_depth, transmission=transmission,
                absorption_fraction=-math.expm1(-optical_depth))


def calculate_ifm_efficiency(out_counts, in_counts, out_duration_s, in_duration_s,
                             model, ifm_port=2, paired_port=5,
                             normalization="duration", manual_scale=1.):
    """User's two-port count-difference method, with explicit exposure scaling.

    N_IFM = N_dark,in - alpha*N_dark,out
    B = alpha*(N_dark,out + N_pair,out) - (N_dark,in + N_pair,in)
    N_bomb = B/T3; eta = N_IFM/(N_IFM + N_bomb).
    Signed differences are retained. Nonphysical estimates are not clipped.
    """
    counts = []
    for label, values in (("Object Out", out_counts), ("Object In", in_counts)):
        arr = np.asarray(values)
        if arr.shape != (6,) or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"{label} must contain six nonnegative integer port counts.")
        if (not np.all(np.isfinite(arr)) or np.any(arr < 0) or
                np.any(arr != np.floor(arr)) or np.any(arr >= 2**63)):
            raise ValueError(f"{label} must contain six nonnegative integer port counts.")
        counts.append(arr.astype(np.int64, copy=True))
    out_counts, in_counts = counts
    if not all(math.isfinite(v) and v > 0 for v in (out_duration_s, in_duration_s)):
        raise ValueError("Both selected acquisition durations must be positive and finite.")
    if (ifm_port not in range(1, 7) or paired_port not in range(1, 7) or
            int(ifm_port) != ifm_port or int(paired_port) != paired_port or ifm_port == paired_port):
        raise ValueError("Choose two different port numbers from 1 to 6.")
    ifm_port, paired_port = int(ifm_port), int(paired_port)
    if normalization == "duration":
        alpha = in_duration_s / out_duration_s
    elif normalization == "raw":
        alpha = 1.
    elif normalization == "manual":
        if not math.isfinite(manual_scale) or manual_scale <= 0:
            raise ValueError("The manual Object Out scale factor must be positive and finite.")
        alpha = float(manual_scale)
    else:
        raise ValueError("Unknown exposure-normalization method.")
    transmission = model["transmission"]
    if not math.isfinite(alpha) or alpha <= 0 or not 0 < transmission <= 1:
        raise ValueError("Use a finite positive scale factor and transmission in (0, 1].")
    d, p = ifm_port - 1, paired_port - 1
    od, op, idark, ip = (float(out_counts[d]), float(out_counts[p]),
                       float(in_counts[d]), float(in_counts[p]))
    n_ifm = idark - alpha * od
    bomb_observed = alpha * (od + op) - (idark + ip)
    n_bomb = bomb_observed / transmission
    var_ifm = idark + alpha**2 * od
    var_bomb_observed = idark + ip + alpha**2 * (od + op)
    if not all(math.isfinite(v) for v in (n_ifm, bomb_observed, n_bomb, var_ifm, var_bomb_observed)):
        raise ValueError("Counts or scale factors are too large for a finite efficiency estimate.")
    warnings = []
    if normalization == "raw" and not math.isclose(out_duration_s, in_duration_s, rel_tol=1e-6):
        warnings.append("Raw-count mode uses alpha=1 despite unequal selected durations. "
                        "The result requires equal incident fluence; select duration or manual normalization if needed.")
    reasons = []
    if n_ifm < 0:
        reasons.append("The inferred IFM excess is negative.")
    if bomb_observed < 0:
        reasons.append("The inferred bomb absorption is negative.")
    if n_ifm + n_bomb <= 0:
        reasons.append("The corrected efficiency denominator is not positive.")
    valid = not reasons
    warnings.extend(reasons)
    if not valid:
        warnings.append("No physical efficiency is reported. Signed differences remain visible; "
                        "check exposure scaling, counting statistics, port assignments, ROIs, and stability.")
    # I and B share the dark-port counts: Cov(I,B) = -Var(I).
    # Propagate from the FOUR independent observed Poisson counts instead
    # of treating the two derived differences as independent.
    observed = np.array([od, op, idark, ip])
    grad_i = np.array([-alpha, 0., 1., 0.])
    grad_b = np.array([alpha, alpha, -1., -1.])
    def estimate(t):
        denominator = n_ifm + bomb_observed / t
        efficiency = n_ifm / denominator
        gradient = ((1. - efficiency) * grad_i - (efficiency / t) * grad_b) / denominator
        sigma = math.sqrt(float(np.dot(gradient**2, observed)))
        return efficiency, sigma
    eta_raw, sigma_raw = estimate(1.) if valid else (None, None)
    eta_corrected, sigma_corrected = estimate(transmission) if valid else (None, None)
    return dict(out_counts=out_counts, in_counts=in_counts,
                out_duration_s=out_duration_s, in_duration_s=in_duration_s,
                normalization=normalization, manual_scale=manual_scale, alpha=alpha,
                ifm_port=ifm_port, paired_port=paired_port, model=dict(model),
                n_ifm=n_ifm, bomb_observed=bomb_observed, n_bomb=n_bomb,
                n_ifm_sigma=math.sqrt(var_ifm), bomb_observed_sigma=math.sqrt(var_bomb_observed),
                n_bomb_sigma=math.sqrt(var_bomb_observed)/transmission,
                covariance_ifm_bomb_observed=-var_ifm,
                eta_raw=eta_raw, eta_raw_sigma=sigma_raw,
                eta_corrected=eta_corrected, eta_corrected_sigma=sigma_corrected,
                valid=valid, warnings=warnings)


def ifm_efficiency_report(result):
    """A reproducible calculation record with the actual counts substituted."""
    r, m = result, result["model"]
    a, d, p = r["alpha"], r["ifm_port"], r["paired_port"]
    co, ci = r["out_counts"], r["in_counts"]
    od, op, idark, ip = int(co[d-1]), int(co[p-1]), int(ci[d-1]), int(ci[p-1])
    f = lambda v: f"{v:,.10g}"
    lines = [
        "INTERACTION-FREE MEASUREMENT EFFICIENCY",
        "Count-difference method; correction for the third Si blade only.",
        "",
        "1. COUNT THE RECONSTRUCTED PHOTONS",
        "One selected reconstructed photon inside a port ROI contributes one count.",
        "The table uses measured integer counts; it does not use absorption-corrected counts.",
    ]
    if "out" in r:
        for key, label in (("out", "Object Out"), ("in", "Object In")):
            selected = r[key]
            cuts = selected.cuts
            lines += [
                f"{label}: {selected.meta.path}",
                f"  Time: {cuts.start_s:.12g} to {cuts.end_s:.12g} s (inclusive endpoints).",
                f"  Duration: {cuts.end_s-cuts.start_s:.12g} s.",
                f"  Reconstructed energy: {cuts.energy_min:.12g} to {cuts.energy_max:.12g} keV (inclusive).",
                f"  Exclude calibration failures: {cuts.good_energy_only}.",
                f"  Selected outside the six ROIs: {selected.outside:,}.",
            ]
            if not cuts.energy_min <= m["energy_keV"] <= cuts.energy_max:
                lines.append("  NOTE: the supplied absorption-model energy is outside this selected energy interval.")
        lines += ["ROI bounds are [x_min,x_max) and [y_min,y_max); ports do not overlap."]
        if "rois" in r:
            for key in ("out", "in"):
                lines.append(f"{key.capitalize()} ROI bounds: " +
                             "; ".join(f"P{i+1}={tuple(roi)}" for i, roi in enumerate(r["rois"][key])))
        if any(bool(r[key].meta.attrs.get("synthetic_demo", False)) for key in ("out", "in")):
            lines += ["SYNTHETIC DEMONSTRATION DATA \u2014 not experimental results."]
    lines += ["", "Port       Object Out       Object In      Out / s       In / s"]
    for i in range(6):
        lines.append(f"{i+1:>4} {int(co[i]):>16,} {int(ci[i]):>15,} "
                     f"{co[i]/r['out_duration_s']:>12.6g} {ci[i]/r['in_duration_s']:>12.6g}")
    lines += ["", "2. PUT BOTH MEASUREMENTS ON THE SAME EXPOSURE BASIS",
              f"Selected durations: Out = {f(r['out_duration_s'])} s; In = {f(r['in_duration_s'])} s.",
              "alpha multiplies Object Out; Object In is the reference exposure."]
    if r["normalization"] == "duration":
        lines += [f"alpha = duration_in / duration_out = {f(r['in_duration_s'])} / "
                  f"{f(r['out_duration_s'])} = {a:.12g}.",
                  "This assumes the same incident photon rate in both selected intervals."]
    elif r["normalization"] == "raw":
        lines += ["Raw-count mode: alpha = 1. This assumes equal incident fluence."]
    else:
        lines += [f"Manual normalization: alpha = {a:.12g}.",
                  "This is the total Out-to-In exposure/fluence factor. "
                  "No additional duration factor is applied."]
    lines += [
        "Normalization changes only the efficiency calculation; the table retains the raw counts.",
        "",
        f"3. IFM EXCESS AT PORT {d}",
        f"N_IFM = N_{d}^in - alpha N_{d}^out",
        f"      = {idark:,} - ({a:.12g} x {od:,}) = {f(r['n_ifm'])}.",
        f"Approximate counting standard deviation: {f(r['n_ifm_sigma'])}.",
        "",
        f"4. MISSING PHOTONS IN THE PORT-{d}/PORT-{p} PAIR",
        f"B = alpha (N_{d}^out + N_{p}^out) - (N_{d}^in + N_{p}^in)",
        f"  = {a:.12g} x ({od:,} + {op:,}) - ({idark:,} + {ip:,})",
        f"  = {f(a*(od+op))} - {f(idark+ip)} = {f(r['bomb_observed'])}.",
        "B is the observed count deficit before the third-blade correction.",
        "",
        "5. EFFICIENCY BEFORE THE THIRD-BLADE CORRECTION",
        "eta_raw = N_IFM / (N_IFM + B)",
        f"        = {f(r['n_ifm'])} / ({f(r['n_ifm'])} + {f(r['bomb_observed'])}).",
        "",
        "6. TRANSMISSION THROUGH THE THIRD BLADE",
        f"E = {m['energy_keV']:.12g} keV; beta = {m['beta']:.12g}.",
        f"t3 = {m['thickness_mm']:.12g} mm = {m['thickness_cm']:.12g} cm.",
        f"theta = {m['angle_deg']:.12g} degrees from the blade surface normal.",
        "lambda = hc/E, with hc = 1.2398419843320026e-7 keV cm",
        f"       = 1.2398419843320026e-7 / {m['energy_keV']:.12g} = {m['wavelength_cm']:.12g} cm.",
        f"mu = 4 pi beta / lambda = {m['mu_cm_inv']:.12g} cm^-1.",
        f"Path length = t3 / cos(theta) = {m['path_cm']:.12g} cm.",
        f"Optical depth = mu t3 / cos(theta) = {m['optical_depth']:.12g}.",
        f"T3 = exp[-mu t3 / cos(theta)] = {m['transmission']:.12g} = {100*m['transmission']:.6f}%.",
        f"Third-blade absorption = 1 - T3 = {100*m['absorption_fraction']:.6f}%.",
        "The angle is converted to radians before evaluating cos.",
        "Beta is an editable supplied optical constant at the selected model energy; "
        "changing the energy does not automatically update beta.",
        "",
        "7. BOMB ABSORPTION BEFORE THE THIRD BLADE",
        "N_bomb = B / T3",
        f"       = {f(r['bomb_observed'])} / {m['transmission']:.12g} = {f(r['n_bomb'])}.",
        "Only this deficit is divided by T3; N_IFM is left unchanged, following the supplied method.",
        "",
        "8. THIRD-BLADE-CORRECTED IFM EFFICIENCY",
        "eta_IFM = N_IFM / (N_IFM + N_bomb)",
        f"        = {f(r['n_ifm'])} / ({f(r['n_ifm'])} + {f(r['n_bomb'])}).",
    ]
    if r["valid"]:
        lines += [
            f"Before blade correction: {100*r['eta_raw']:.6f}% "
            f"+/- {100*r['eta_raw_sigma']:.6f} percentage points (counting only, 1 sigma).",
            f"With third-blade correction: {100*r['eta_corrected']:.6f}% "
            f"+/- {100*r['eta_corrected_sigma']:.6f} percentage points (counting only, 1 sigma).",
        ]
    else:
        lines += ["Efficiency: not physically interpretable for these signed differences. No value is clipped."]
    lines += [
        "",
        "9. COUNTING UNCERTAINTY",
        "Assume four independent Poisson counts: Out/IFM, Out/paired, In/IFM, In/paired.",
        "The exposure factor and third-blade transmission are treated as fixed.",
        "Var(I) = N_dark,in + alpha^2 N_dark,out.",
        "Var(B) = N_dark,in + N_pair,in + alpha^2 (N_dark,out + N_pair,out).",
        "Cov(I,B) = -Var(I), because I and B share the same dark-port counts.",
        "For eta = I / D, D = I + B/T:",
        "  d eta/dI = (B/T)/D^2; d eta/dB = -I/(T D^2).",
        "  Var(eta) = (d eta/dI)^2 Var(I) + (d eta/dB)^2 Var(B)",
        "             + 2 (d eta/dI)(d eta/dB) Cov(I,B).",
        "Use T=1 for the uncorrected value and T=T3 for the corrected value.",
        "The quoted uncertainty is an approximate standard deviation, not a confidence interval; "
        "near zero counts or physical boundaries it may be unreliable. "
        "It excludes uncertainty in beta, thickness, angle, flux normalization, and detector response.",
        "",
        "10. GEOMETRY AND MODEL ASSUMUMPTIONS",
        "The lead absorber lies between blades 2 and 3. Only third-blade loss changes "
        "which of the missing photons would instead be absorbed by the bomb.",
        "Blades 1 and 2 and the wedge are common upstream losses in both acquisitions. "
        "They are not included in this absorption correction.",
        "The three-blade/CdTe loss model on the Single-Photon Regime tab is not used here.",
        "This calculation assumes the paired-port deficit is attributable to the bomb, "
        "with stable alignment and collection acceptance after the chosen exposure normalization.",
        "Detector response is assumed common to both acquisitions and the paired ports. "
        "No separate detector correction or background subtraction is introduced.",
        "A single effective energy and Beer-Lambert transmission are used, matching the supplied method. "
        "The result is the inferred conditional IFM efficiency under these assumptions.",
    ]
    if r["warnings"]:
        lines += ["", "RESULT NOTES"] + r["warnings"]
    lines += [
        "",
        "Formula references (experimental inputs are supplied by the user):",
        "X-Ray Data Booklet, absorption length lambda/(4 pi beta): https://xdb.lbl.gov/xdb.pdf",
        "IFM figure of merit: https://physics.illinois.edu/people/Kwiat/interaction-free-measurements",
    ]
    return "\n".join(lines)


def draw_ifm_table(figure, result, style=None):
    """A journal-style table: aligned numbers, restrained rules, vector export."""
    style = style or default_figure_style("ifm")
    style.setdefault("kind", "ifm")
    r = result
    co, ci = r["out_counts"], r["in_counts"]
    out_label, in_label = style["xlabel"], style["ylabel"]
    caption = (f"Selected exposures: {out_label} {r['out_duration_s']:g} s; "
               f"{in_label} {r['in_duration_s']:g} s. Raw counts are shown; "
               f"efficiency uses Object Out x {r['alpha']:.6g}. "
               f"IFM / paired ports: {r['ifm_port']} / {r['paired_port']}. "
               f"Third Si blade: {r['model']['thickness_mm']:g} mm; "
               f"T3 = {100*r['model']['transmission']:.3f}%. "
               "Uncertainties: approximate counting-only 1 sigma.")
    if "out" in r:
        cuts = r["out"].cuts
        caption += f" Energy selection: {cuts.energy_min:g}\u2013{cuts.energy_max:g} keV."
        if any(bool(r[key].meta.attrs.get("synthetic_demo", False)) for key in ("out", "in")):
            caption = "SYNTHETIC DEMONSTRATION DATA. " + caption
    axis = _figure_grid(figure, 1, 1, style, caption)[0, 0]
    axis.set_axis_off()
    headers = ["Port", out_label+"\nphotons", in_label+"\nphotons",
               out_label+"\nphotons / s", in_label+"\nphotons / s"]
    rows = []
    for i in range(6):
        rows.append([style["subtitles"][i], f"{int(co[i]):,}", f"{int(ci[i]):,}",
                     f"{co[i]/r['out_duration_s']:,.2f}", f"{ci[i]/r['in_duration_s']:,.2f}"])
    sum_out, sum_in = sum(map(int, co)), sum(map(int, ci))
    rows.append(["Total", f"{sum_out:,}", f"{sum_in:,}",
                 f"{sum_out/r['out_duration_s']:,.2f}", f"{sum_in/r['in_duration_s']:,.2f}"])
    table = axis.table(cellText=rows, colLabels=headers, cellLoc="right",
                       colWidths=[.20,.21,.21,.19,.19], bbox=[.015,.30,.97,.68])
    table.auto_set_font_size(False)
    table.set_fontsize(style["label_size"])
    for (row, col), cell in table.get_celld().items():
        cell.PAD = .07
        cell.set_edgecolor("#BBC4CB")
        cell.set_linewidth(.45)
        cell.visible_edges = "B"
        cell.set_facecolor("white")
        cell.get_text().set_color("#263442")
        cell.get_text().set_ha("left" if col == 0 else "right")
        if row == 0:
            cell.visible_edges = "TB"
            cell.set_linewidth(1.1)
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color("#172C3E")
            cell.set_height(cell.get_height()*1.5)
        elif row == 7:
            cell.visible_edges = "TB"
            cell.set_linewidth(1.)
            cell.get_text().set_fontweight("bold")
        elif row in (r["ifm_port"], r["paired_port"]):
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color("#006B75")
    text_sz = style.get("text_size", style["tick_size"])
    for x, title, key in ((.02,"Before blade correction","eta_raw"),
                          (.53,"Third-blade-corrected IFM","eta_corrected")):
        axis.text(x,.23,title,transform=axis.transAxes,ha="left",va="top",
                  fontsize=text_sz,color="#4C5A64")
        if r["valid"]:
            value = f"{100*r[key]:.2f} \u00b1 {100*r[key+'_sigma']:.2f}%"
        else:
            value = "Not physically interpretable"
        axis.text(x,.17,value,transform=axis.transAxes,ha="left",va="top",
                  fontsize=style["title_size"] if r["valid"] else style["label_size"],
                  fontweight="bold",color="#006B75" if r["valid"] else "#9B392B")
    axis.text(.02,.06,f"Inferred IFM excess: {r['n_ifm']:,.2f}    |    "
              f"Corrected bomb absorption: {r['n_bomb']:,.2f}",
              transform=axis.transAxes,ha="left",va="top",
              fontsize=text_sz,color="#4C5A64")
    handles = [
        Patch(facecolor="#006B75", edgecolor="none", label=f"IFM port (Port {r['ifm_port']}) & Companion (Port {r['paired_port']})"),
        Patch(facecolor="#263442", edgecolor="none", label="Other interferometer ports"),
    ]
    _apply_legend(axis, style, handles=handles)
    return table


def ifm_export_payload(result, figure_settings=None):
    """JSON-ready inputs, outputs, and assumptions for reproducibility."""
    keys = ("out_counts", "in_counts", "out_duration_s", "in_duration_s",
            "normalization", "manual_scale", "alpha", "ifm_port", "paired_port",
            "model", "n_ifm", "bomb_observed", "n_bomb", "n_ifm_sigma",
            "bomb_observed_sigma", "n_bomb_sigma", "covariance_ifm_bomb_observed",
            "eta_raw", "eta_raw_sigma", "eta_corrected", "eta_corrected_sigma", "valid", "warnings")
    payload = {key: _plain(result[key]) for key in keys}
    payload.update(application=APP_TITLE, version=APP_VERSION, analysis="IFM efficiency",
                   method="two-port excess/deficit; only bomb deficit divided by third-blade transmission",
                   uncertainty="independent Poisson raw counts; alpha and T3 fixed; includes shared-count covariance")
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
        writer.writerow(["port", "role", "object_out_counts", "object_in_counts",
                         "object_out_duration_s", "object_in_duration_s",
                         "object_out_rate_per_s", "object_in_rate_per_s",
                         "out_scale_factor", "scaled_object_out_counts", "in_minus_scaled_out"])
        for i, (co, ci) in enumerate(zip(result["out_counts"], result["in_counts"])):
            role = "IFM" if i+1 == result["ifm_port"] else ("paired" if i+1 == result["paired_port"] else "")
            writer.writerow([i+1, role, int(co), int(ci), result["out_duration_s"], result["in_duration_s"],
                             co/result["out_duration_s"], ci/result["in_duration_s"], result["alpha"],
                             result["alpha"]*co, ci-result["alpha"]*co])
    with open(str(path)+".settings.json", "w", encoding="utf-8") as handle:
        json.dump(ifm_export_payload(result, figure_settings), handle, indent=2, allow_nan=False)
    with open(str(path)+".calculation.txt", "w", encoding="utf-8") as handle:
        handle.write(ifm_efficiency_report(result)+"\n")


def default_subplot_params(kind="quantum"):
    """Default subplot margins that work directly with subplots_adjust and SubplotTool."""
    defaults = {
        "camera": {"left": 0.08, "bottom": 0.11, "right": 0.88, "top": 0.88, "wspace": 0.20, "hspace": 0.30},
        "quantum": {"left": 0.10, "bottom": 0.13, "right": 0.96, "top": 0.87, "wspace": 0.20, "hspace": 0.25},
        "timeline": {"left": 0.08, "bottom": 0.11, "right": 0.97, "top": 0.88, "wspace": 0.18, "hspace": 0.34},
        "ifm": {"left": 0.03, "bottom": 0.08, "right": 0.97, "top": 0.90, "wspace": 0.20, "hspace": 0.20},
    }
    return dict(defaults.get(kind, defaults["quantum"]))


def default_figure_style(kind):
    """Labels, typography, legend placement/size, text size, subplot visibility, and margins."""
    common = {
        "kind": kind,
        "title_size": 14.,
        "label_size": 11.,
        "tick_size": 9.,
        "legend_size": 9.5,
        "text_size": 9.5,
        "legend_loc": "hide" if kind in ("camera", "ifm") else "best",
        "legend_custom_loc": None,
        "subplot_params": default_subplot_params(kind),
    }
    defaults = {
        "camera": {"title": "Reconstructed Photon Positions", "xlabel": "x (pixel)",
                   "ylabel": "y (pixel)", "colorbar_label": "Photon counts",
                   "subtitles": ["Object Out", "Object In"],
                   "show_time_range": True, "show_energy_range": True,
                   "lock_aspect": False},
        "quantum": {
            "title": "Estimated Single-Photon Regime\nCorrected for Crystal and Detector Losses",
            "xlabel": "Integration time (ns)",
            "ylabel": r"Estimated probability $P(N\mid N\geq1)$",
            "subtitles": [],
            "single_line_color": OUT_COLOR,
            "single_line_width": 2.0,
            "single_marker": "o",
            "single_marker_size": 3.5,
            "single_marker_color": OUT_COLOR,
            "multi_line_color": IN_COLOR,
            "multi_line_width": 2.0,
            "multi_marker": "o",
            "multi_marker_size": 3.5,
            "multi_marker_color": IN_COLOR,
        },
        "ifm": {"title": "Port-resolved photon counts", "xlabel": "Bomb out", "ylabel": "Bomb in",
                "subtitles": [f"Port {i}" for i in range(1,7)]},
        "timeline": {"title": "Port-Resolved Photon Counts Before and After Object Insertion",
                     "xlabel": "Joined display time (s)", "ylabel": "Photon counts / bin",
                     "subtitles": [f"Port {i}" for i in range(1,7)],
                     "visible_ports": [True, True, True, True, True, True],
                     "timeline_layout": "Automatic",
                     "port_positions": [[i // 2 + 1, i % 2 + 1] for i in range(6)]},
    }
    return {**common, **defaults[kind]}


def normalize_visible_ports(visible_ports=None, style=None):
    """Return sorted 0-based port indices (0..5) to display in the timeline figure.

    Idempotent: calling normalize_visible_ports on its own output or on a
    6-element boolean mask always maps Port 1 -> 0, ..., Port 6 -> 5.
    """
    source = visible_ports
    if source is None and isinstance(style, dict):
        source = style.get("visible_ports")
    if source is None:
        return list(range(6))
    if isinstance(source, dict):
        result = []
        for idx in range(6):
            flag = source.get(idx, source.get(f"Port {idx + 1}", True))
            if flag:
                result.append(idx)
        return result
    seq = list(source)
    if not seq:
        return []
    if all(isinstance(v, (bool, np.bool_)) for v in seq):
        if len(seq) != 6:
            raise ValueError("Boolean visible_ports mask must have six entries (Ports 1\u20136).")
        return [idx for idx, flag in enumerate(seq) if bool(flag)]
    deduped = []
    for raw in seq:
        idx = int(raw)
        if not 0 <= idx < 6:
            raise ValueError("Port indices must be 0-based integers in 0..5 (or a 6-boolean mask).")
        if idx not in deduped:
            deduped.append(idx)
    return deduped


def timeline_layout(style, active_ports):
    """Return grid shape and 0-based cells in port order; row 1 is the top."""
    mode = style.get("timeline_layout", "Automatic")
    if mode not in ("Automatic", "Vertical", "Custom"):
        raise ValueError("Choose Automatic, Vertical, or Custom layout.")
    if mode == "Custom":
        positions = style.get("port_positions", [])
        if len(positions) != 6:
            raise ValueError("Enter a row and column for each of the six ports.")
        cells = []
        for port, position in enumerate(positions):
            if len(position) != 2 or any(
                    isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 6
                    for v in position):
                raise ValueError(f"Port {port + 1}: row and column must be integers from 1 to 6.")
            cells.append(tuple(v - 1 for v in position))
        if len(set(cells)) != 6:
            raise ValueError("Give every port a different row/column cell, including hidden ports.")
        cells = [cells[p] for p in active_ports]
    else:
        columns = 1 if mode == "Vertical" or len(active_ports) <= 1 else 2
        cells = [divmod(i, columns) for i in range(len(active_ports))]
    return (max((r for r, c in cells), default=0) + 1,
            max((c for r, c in cells), default=0) + 1, cells)


def _timeline_grid(figure, style, caption, active_ports):
    rows, columns, cells = timeline_layout(style, active_ports)
    grid = _figure_grid(figure, rows, columns, style, caption, sharex=True)
    occupied = set(cells)
    for row in range(rows):
        for column in range(columns):
            if (row, column) not in occupied:
                figure.delaxes(grid[row, column])
    axes = [grid[row, column] for row, column in cells]
    bottom = [not any(c == column and r > row for r, c in cells)
              for row, column in cells]
    return grid, axes, bottom


def _apply_legend(axis, style, handles=None, labels=None):
    """Create a movable/draggable legend with configurable location and font size."""
    if not isinstance(style, dict):
        style = {}
    loc_setting = str(style.get("legend_loc", "best")).strip().lower()
    if loc_setting in ("hide", "none", "off", ""):
        existing = axis.get_legend()
        if existing is not None:
            existing.remove()
        return None
    legend_size = float(style.get("legend_size", style.get("tick_size", 9.5)))
    kwargs = {"fontsize": legend_size, "framealpha": 0.88}
    if handles is not None:
        kwargs["handles"] = handles
    if labels is not None:
        kwargs["labels"] = labels
    custom_loc = style.get("legend_custom_loc")
    if (isinstance(custom_loc, (tuple, list)) and len(custom_loc) == 2 and
            all( isinstance(v, (int, float, np.floating)) and math.isfinite(v) for v in custom_loc )):
        kwargs["loc"] = (float(custom_loc[0]), float(custom_loc[1]))
    elif loc_setting == "outside top":
        kwargs.update(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, borderaxespad=0.0)
    elif loc_setting == "outside right":
        kwargs.update(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    elif loc_setting == "outside bottom":
        kwargs.update(loc="upper right", bbox_to_anchor=(1.0, -0.18), ncol=2, borderaxespad=0.0)
    elif loc_setting in LEGEND_LOCATIONS:
        kwargs["loc"] = loc_setting
    else:
        kwargs["loc"] = "best"
    legend = axis.legend(**kwargs)
    if legend is not None:
        try:
            legend.set_draggable(True)
        except Exception:
            pass
        figure = axis.figure
        figure._ifm_active_legend = legend
        if getattr(figure, "canvas", None) is not None and not getattr(figure, "_ifm_legend_drag_bound", False):
            def _on_release(_event, fig=figure):
                leg = getattr(fig, "_ifm_active_legend", None)
                target_style = getattr(fig, "_ifm_style", None)
                if leg is not None and isinstance(target_style, dict):
                    raw_loc = getattr(leg, "_loc", None)
                    if isinstance(raw_loc, tuple) and len(raw_loc) == 2:
                        target_style["legend_custom_loc"] = [float(raw_loc[0]), float(raw_loc[1])]
            try:
                figure.canvas.mpl_connect("button_release_event", _on_release)
                figure._ifm_legend_drag_bound = True
            except Exception:
                pass
    return legend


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


def _wrapped_figure_text(text, figure, size, width_fraction=.93):
    """Keep long headings/captions inside the available physical figure width."""
    # Typical proportional-font character width is about half the point size.
    characters = max(20,int(figure.get_figwidth()*72*width_fraction/(size*.52)))
    return "\n".join(textwrap.fill(line,characters,break_long_words=False,
                                  break_on_hyphens=False) for line in text.split("\n"))


def _bind_subplots_adjust(figure, style=None):
    """Ensure subplots_adjust works with SubplotTool and persists across redraws."""
    if isinstance(style, dict):
        figure._ifm_style = style
    if getattr(figure, "_ifm_adjust_bound", False):
        return
    base_adjust = Figure.subplots_adjust.__get__(figure, Figure)

    def tracked_subplots_adjust(left=None, bottom=None, right=None, top=None, wspace=None, hspace=None):
        figure._layout_engine = None
        base_adjust(left=left, bottom=bottom, right=right, top=top, wspace=wspace, hspace=hspace)
        current = {name: float(getattr(figure.subplotpars, name)) for name in SUBPLOT_PARAM_NAMES}
        figure._ifm_subplot_params = dict(current)
        target_style = getattr(figure, "_ifm_style", None)
        if isinstance(target_style, dict):
            target_style["subplot_params"] = dict(current)
        callback = getattr(figure, "_ifm_on_subplot_adjust", None)
        if callable(callback):
            callback(current)

    figure.subplots_adjust = tracked_subplots_adjust
    figure._ifm_adjust_bound = True


def _figure_grid(figure, rows, columns, style, caption, sharex=False):
    """Adjustable subplot grid compatible with subplots_adjust and SubplotTool."""
    kind = style.get("kind", "quantum") if isinstance(style, dict) else "quantum"
    saved_params = getattr(figure, "_ifm_subplot_params", None)
    figure.clear()
    figure._ifm_active_legend = None
    figure.set_layout_engine(None)
    figure._layout_engine = None
    _bind_subplots_adjust(figure, style)
    raw_params = (style.get("subplot_params") if isinstance(style, dict) else None) or saved_params or default_subplot_params(kind)
    params = {**default_subplot_params(kind), **{k: float(v) for k, v in raw_params.items() if k in SUBPLOT_PARAM_NAMES}}
    if params["left"] >= params["right"] - 0.02:
        params["left"], params["right"] = 0.08, 0.94
    if params["bottom"] >= params["top"] - 0.02:
        params["bottom"], params["top"] = 0.11, 0.88
    figure.subplots_adjust(**params)
    figure._ifm_grid_shape = (rows, columns)
    grid = figure.add_gridspec(rows, columns)
    axes = np.empty((rows, columns), dtype=object)
    for row in range(rows):
        for column in range(columns):
            reference = axes[0, column] if sharex and row else None
            axes[row, column] = figure.add_subplot(grid[row, column], sharex=reference)
            axes[row, column].tick_params(labelsize=style["tick_size"])
            if sharex and row < rows - 1:
                axes[row, column].tick_params(labelbottom=False)
    text_size = float(style.get("text_size", 9.5)) if isinstance(style, dict) else 9.5
    figure._ifm_footer_text = figure.text(
        .5, .012, _wrapped_figure_text(caption, figure, text_size),
        ha="center", va="bottom", fontsize=text_size
    )
    figure._ifm_caption = caption
    figure._ifm_title = style["title"]
    if style["title"]:
        figure.suptitle(
            _wrapped_figure_text(style["title"], figure, style["title_size"]),
            y=.98, va="top", fontweight="bold", fontsize=style["title_size"]
        )
    return axes


def _refresh_figure_wrapping(figure):
    """Resize text only, preserving zoom and all existing data artists."""
    if getattr(figure,"_suptitle",None) is not None and hasattr(figure,"_ifm_title"):
        title=figure._suptitle
        title.set_text(_wrapped_figure_text(figure._ifm_title,figure,title.get_fontsize()))
    footer=getattr(figure,"_ifm_footer_text",None)
    if footer is not None:
        footer.set_text(_wrapped_figure_text(figure._ifm_caption,figure,footer.get_fontsize()))


def _quantum_plot_kwargs(style, prefix, default_color):
    line_color = style.get(f"{prefix}_line_color", default_color)
    if not (isinstance(line_color, str) and is_color_like(line_color)):
        line_color = default_color
    marker_color = style.get(f"{prefix}_marker_color", line_color)
    if not (isinstance(marker_color, str) and is_color_like(marker_color)):
        marker_color = line_color
    try:
        line_width = max(0.0, float(style.get(f"{prefix}_line_width", 2.0)))
    except (TypeError, ValueError):
        line_width = 2.0
    try:
        marker_size = max(0.0, float(style.get(f"{prefix}_marker_size", 3.5)))
    except (TypeError, ValueError):
        marker_size = 3.5
    marker = str(style.get(f"{prefix}_marker", "o") or "")
    kwargs = {
        "color": line_color,
        "linestyle": "-" if line_width > 0 else "None",
        "linewidth": line_width,
        "marker": marker if (marker and marker_size > 0) else "None",
        "markersize": marker_size,
        "markeredgecolor": marker_color,
    }
    if kwargs["marker"] not in ("None", "+", "x", "|", "_"):
        kwargs["markerfacecolor"] = marker_color
    return kwargs


def draw_quantum(figure, result, shade_low=1.5625, shade_high=100., shade=True, band=False, style=None):
    style = style or default_figure_style("quantum")
    style.setdefault("kind", "quantum")
    eta = result["model"]["eta"]
    selected = result["selection"]
    caption = (f"Object Out: {selected.cuts.start_s:g}\u2013{selected.cuts.end_s:g} s; "
               f"{selected.cuts.energy_min:g}\u2013{selected.cuts.energy_max:g} keV; "
               f"modeled total efficiency {eta:.5f}")
    axis = _figure_grid(figure, 1, 1, style, caption)[0, 0]
    widths = result["windows_s"] * 1e9
    single_kwargs = _quantum_plot_kwargs(style, "single", OUT_COLOR)
    multi_kwargs = _quantum_plot_kwargs(style, "multi", IN_COLOR)
    axis.plot(widths, result["single"], label=r"One photon ($N=1$)", **single_kwargs)
    axis.plot(widths, result["multi"], label=r"More than one photon ($N\geq2$)", **multi_kwargs)
    if band:
        axis.fill_between(widths, result["multi_lower"], result["multi_upper"],
                          color=multi_kwargs["color"], alpha=.18,
                          label="Approx. 95% band / efficiency envelope")
    if shade:
        lo = max(shade_low, widths[0])

        # Automatically find the integration time where P(N=1) drops to 0.99
        # result["single"] is monotonically decreasing, so arrays are reversed for np.interp
        auto_hi = np.interp(0.99, result["single"][::-1], widths[::-1])
        hi = min(auto_hi, widths[-1])

        if hi > lo:
            x = np.unique(np.r_[lo, widths[(widths > lo) & (widths < hi)], hi])
            y = np.interp(np.log10(x), np.log10(widths), result["single"])
            axis.fill_between(x, 0, y, color="#009E73", alpha=.16,
                              label=r"Single-Photon Regime ($P \geq 0.99$)", zorder=0)
    axis.axvline(result["resolution_ns"], color="#222222", linestyle="--",
                 linewidth=1.5, label="Detector limit")
    axis.set_xscale("log")
    axis.set_xlim(widths[0] / 1.7, widths[-1] * 1.12)
    axis.set_ylim(-.02, 1.02)
    axis.set_xlabel(style["xlabel"], fontsize=style["label_size"], labelpad=7)
    axis.set_ylabel(style["ylabel"], fontsize=style["label_size"], labelpad=9)
    axis.grid(True, which="both", alpha=.18)
    _apply_legend(axis, style)
    return axis


def draw_timelines(figure, result, error_bars=False, style=None, visible_ports=None):
    style = style or default_figure_style("timeline")
    style.setdefault("kind", "timeline")
    active_ports = normalize_visible_ports(visible_ports, style)
    boundary = result["join_s"]
    total = boundary + result["in_edges"][-1]
    shown_note = (f"Ports shown: {', '.join(str(p + 1) for p in active_ports)}."
                  if len(active_ports) < 6 and active_ports else "")
    caption = (f"Separate acquisitions shown consecutively; dashed line at {boundary:g} s. "
               f"Nominal bin width: {result['bin_s']:g} s."
               + (f" {shown_note}" if shown_note else ""))
    if not active_ports:
        axes = _figure_grid(figure, 1, 1, style, caption, sharex=False)
        axis = axes[0, 0]
        axis.set_axis_off()
        axis.text(.5, .5, "No port subplots selected.\nEnable at least one port to display.",
                  ha="center", va="center", transform=axis.transAxes,
                  fontsize=style.get("text_size", style["label_size"]))
        return np.empty((0,), dtype=object)
    count = len(active_ports)
    grid_axes, active_axes, bottom_axes = _timeline_grid(figure, style, caption, active_ports)
    for idx, (port, axis) in enumerate(zip(active_ports, active_axes)):
        axis.axvspan(0, boundary, color=OUT_COLOR, alpha=.045)
        axis.axvspan(boundary, total, color=IN_COLOR, alpha=.045)
        axis.stairs(result["out_counts"][port], result["out_edges"], color=OUT_COLOR,
                    linewidth=1.2, label="Object Out")
        axis.stairs(result["in_counts"][port], result["in_edges"] + boundary, color=IN_COLOR,
                    linewidth=1.2, label="Object In")
        if error_bars:
            for prefix, shift, color in (("out", 0, OUT_COLOR), ("in", boundary, IN_COLOR)):
                edges = result[prefix + "_edges"] + shift
                counts = result[prefix + "_counts"][port]
                axis.errorbar((edges[:-1] + edges[1:]) / 2, counts, yerr=np.sqrt(counts),
                              fmt="none", ecolor=color, alpha=.3, linewidth=.5)
        axis.axvline(boundary, color="#333333", linestyle="--", linewidth=1.)
        axis.set_title(style["subtitles"][port], fontweight="bold", fontsize=style["label_size"], pad=8)
        axis.set_ylabel(style["ylabel"], fontsize=style["label_size"], labelpad=7)
        axis.set_xlim(0, total)
        axis.margins(y=0.12)
        axis.set_ylim(bottom=0)
        axis.grid(True, alpha=.18)
        has_subplot_below = not bottom_axes[idx]
        axis.tick_params(labelbottom=not has_subplot_below, labelsize=style["tick_size"])
        if not has_subplot_below:
            axis.set_xlabel(style["xlabel"], fontsize=style["label_size"], labelpad=7)
    _apply_legend(active_axes[0], style)
    return (grid_axes if count == 6 and style.get("timeline_layout", "Automatic") == "Automatic"
            else np.asarray(active_axes, dtype=object))


def write_demo_files(directory):
    """Generate clearly synthetic input for a quick GUI demonstration."""
    rng=np.random.default_rng(4711)
    rois=[(35,85,45,100),(115,165,45,100),(195,245,45,100),
          (275,325,145,200),(355,405,145,200),(435,485,145,200)]
    rates_out=[120.,3.,140.,110.,100.,150.]
    # A smaller port-5 rate supplies a positive paired-port deficit for the IFM demo.
    rates_in=[118.,48.,134.,62.,30.,75.]
    paths={}
    duration=8.
    for key,rates in (("out",rates_out),("in",rates_in)):
        xs,ys,times,energies=[],[],[],[]
        for roi,rate in zip(rois,rates):
            number=rng.poisson(rate*duration)
            x0,x1,y0,y1=roi
            xs.append(rng.integers(x0+4,x1-4,number,dtype=np.uint16))
            ys.append(rng.integers(y0+4,y1-4,number,dtype=np.uint16))
            times.append(np.sort(rng.uniform(0,duration,number)))
            energies.append(rng.normal(26.5,1.3,number))
        x=np.concatenate(xs); y=np.concatenate(ys); t=np.concatenate(times)
        energy=np.concatenate(energies); order=np.argsort(t,kind="stable")
        path=str(Path(directory)/f"SYNTHETIC_object_{key}_parsed.h5")
        with h5py.File(path,"w") as handle:
            handle.attrs.update(format_name="IFM parsed photon events",format_version="1.0",
                                dataset_label=f"SYNTHETIC Object {key}",export_time_start_s=0.,
                                export_time_end_s=duration,charge_sharing_window_ns=50.,
                                maximum_cluster_span_ns=100.,synthetic_demo=True)
            photons=handle.create_group("photons")
            for name,array in (("x",x[order]),("y",y[order]),("toa_s",t[order]),
                               ("energy_keV",energy[order].astype(np.float32)),
                               ("bad_energy_pixels",np.zeros(len(t),dtype=np.uint16))):
                photons.create_dataset(name,data=array,compression="lzf")
        paths[key]=path
    return paths,rois


def ifm_self_test():
    """Check the physical model, signed differences, scaling, and uncertainty."""
    model = third_blade_model()
    assert abs(model["transmission"]-.9238) < 2e-4
    assert third_blade_model(beta=0.)["transmission"] == 1.
    assert third_blade_model(thickness_mm=0.)["transmission"] == 1.
    np.testing.assert_allclose(third_blade_model(angle_deg=60.)["optical_depth"],
                               2*third_blade_model(angle_deg=0.)["optical_depth"])
    # Independent analytic fixture: T3=0.8, I=2000, observed deficit=2000.
    thickness = -math.log(.8)*10/(model["mu_cm_inv"]/math.cos(math.radians(model["angle_deg"])))
    known = third_blade_model(thickness_mm=thickness)
    co = np.array([7,1000,11,13,9000,17])
    ci = np.array([19,3000,23,29,5000,31])
    r = calculate_ifm_efficiency(co,ci,100.,100.,known)
    np.testing.assert_allclose([r["n_ifm"],r["bomb_observed"],r["n_bomb"],r["eta_raw"],r["eta_corrected"]],
                               [2000.,2000.,2500.,.5,4/9])
    for normalization, scale in (("duration",1.),("manual",.5)):
        scaled = calculate_ifm_efficiency(co*2,ci,200.,100.,known,
                                          normalization=normalization,manual_scale=scale)
        np.testing.assert_allclose([scaled["alpha"],scaled["eta_corrected"]],[.5,4/9])
    raw = calculate_ifm_efficiency(co,ci,200.,100.,known,normalization="raw")
    assert raw["alpha"]==1. and raw["warnings"]
    flat = calculate_ifm_efficiency(co,ci,100.,100.,third_blade_model(beta=0.))
    assert flat["eta_raw"] == flat["eta_corrected"]
    other = ci.copy(); other[[0,2,3,5]] *= 100
    assert calculate_ifm_efficiency(co,other,100.,100.,known)["eta_corrected"] == r["eta_corrected"]
    assert calculate_ifm_efficiency(co,ci,100.,100.,known,ifm_port=5,paired_port=2)["valid"] is False
    empty = calculate_ifm_efficiency(np.zeros(6),np.zeros(6),1.,1.,known)
    assert empty["eta_corrected"] is None and not empty["valid"]
    no_deficit = ci.copy(); no_deficit[4] = 7000
    assert calculate_ifm_efficiency(co,no_deficit,1.,1.,known)["eta_corrected"] == 1.
    negative = ci.copy(); negative[4] = 15000
    bad = calculate_ifm_efficiency(co,negative,1.,1.,known)
    assert bad["bomb_observed"] < 0 and bad["eta_corrected"] is None
    for kwargs in (dict(ifm_port=2,paired_port=2),dict(out_duration_s=0),
                   dict(normalization="manual",manual_scale=-1)):
        params = dict(out_counts=co,in_counts=ci,out_duration_s=100.,in_duration_s=100.,model=known)
        params.update(kwargs)
        try:
            calculate_ifm_efficiency(**params)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid IFM input accepted: {kwargs}")
    # Independent Poisson simulation checks the shared-count covariance.
    rng = np.random.default_rng(10987)
    samples = rng.poisson([1000.,9000.,3000.,5000.],size=(150000,4))
    signal = samples[:,2]-samples[:,0]
    deficit = samples[:,0]+samples[:,1]-samples[:,2]-samples[:,3]
    simulations = signal/(signal+deficit/.8)
    np.testing.assert_allclose(simulations.std(ddof=1),r["eta_corrected_sigma"],rtol=.015)
    with tempfile.TemporaryDirectory(prefix="ifm_efficiency_check_") as directory:
        path = Path(directory)/"counts.csv"
        export_ifm_results(path,r)
        with open(path,encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows)==6 and rows[1]["object_out_counts"]=="1000"
        with open(str(path)+".settings.json",encoding="utf-8") as handle:
            saved = json.load(handle)
        assert saved["eta_corrected"] == r["eta_corrected"]
        report = Path(str(path)+".calculation.txt").read_text(encoding="utf-8")
        assert "0.186" not in report or known["thickness_mm"] == .186
        assert "Cov(I,B)" in report and "2,500" in report
        figure = Figure(figsize=(11,8))
        draw_ifm_table(figure,r)
        for ext in ("png","pdf","svg"):
            figure.savefig(Path(directory)/f"table.{ext}")
        export_ifm_results(path,bad)
        assert "not physically interpretable" in Path(str(path)+".calculation.txt").read_text(encoding="utf-8")
    print("PASS: IFM counts, exposure scaling, third-blade transmission, signed edge cases, Poisson uncertainty and exports.")


def numerical_self_test():
    """Behavior checks: thinning inversion, bins, schema, selections, subplot omission, legend, and subplot tool."""
    import warnings
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.widgets import SubplotTool

    eta=.8
    # True distribution [0.7,0.2,0.1] -> binomially detected [0.744,0.192,0.064].
    inverted=unfold_histogram(np.array([744.,192.,64.]),eta)
    np.testing.assert_allclose([inverted["single"],inverted["multi"]],[2/3,1/3],atol=1e-13)
    identity=unfold_histogram(np.array([10,7,2,1]),1.)
    np.testing.assert_allclose([identity["single"],identity["multi"]],[.7,.3])
    empty_multi=unfold_histogram(np.array([1000,7]),.82)
    assert empty_multi["multi"]==0 and measured_upper_bound(np.array([1000,7]))>0
    nonphysical=unfold_histogram(np.array([0,0,100]),.8)
    assert nonphysical["bounded"] and nonphysical["raw_single"]<0
    for mean in (.0001,.1,1.,5.,10.):
        for efficiency in (.6,.82,.99):
            detected_mean=mean*efficiency
            q=np.array([math.exp(-detected_mean)*detected_mean**k/math.factorial(k) for k in range(80)])
            corrected=unfold_histogram(q,efficiency)
            expected=mean*math.exp(-mean)/(-math.expm1(-mean))
            np.testing.assert_allclose(corrected["single"],expected,rtol=1e-9,atol=1e-12)
    model=loss_model()
    np.testing.assert_allclose(model["blade_transmission"],.938161,atol=2e-6)
    assert .996<model["cdte_efficiency"]<.999
    assert .82<model["eta"]<.83

    fixture=np.array([.1,.2,1.2,2.2,2.3,2.4,4.0])
    stats=sparse_window_histogram(fixture,4.,1.)
    np.testing.assert_array_equal(stats["counts"],[1,1,1,1])
    assert stats["total_bins"]==4 and stats["photons"]==6
    # Force runs across chunk boundaries, then compare all offsets to dense bins.
    global READ_CHUNK
    old_chunk=READ_CHUNK
    READ_CHUNK=2
    try:
        rng=np.random.default_rng(17)
        for width in (.13,.5,1.):
            for offset in (0.,.25,.5,.75):
                t=np.sort(rng.uniform(0,4,81))
                sparse=sparse_window_histogram(t,4.,width,offset)
                origin=offset*width; n=int(math.floor((4-origin)/width))
                edges=origin+np.arange(n+1)*width
                included=t[(t>=origin)&(t<edges[-1])]
                dense,_=np.histogram(included,bins=edges)
                expected=np.bincount(dense)
                length=max(len(expected),len(sparse["counts"]))
                np.testing.assert_array_equal(np.pad(expected,(0,length-len(expected))),
                                               np.pad(sparse["counts"],(0,length-len(sparse["counts"]))))
    finally:
        READ_CHUNK=old_chunk

    with tempfile.TemporaryDirectory(prefix="ifm_analysis_check_") as folder:
        paths,rois=write_demo_files(folder)
        engine=AnalysisEngine()
        meta=read_metadata(paths["out"]); cuts=Cuts(1.,5.,18.,30.,True)
        image,number=engine.image(meta,cuts)
        selected=engine.selection(meta,cuts,tuple(rois))
        assert selected.eligible==number and selected.outside==0
        assert image.sum()==number and selected.counts.sum()==len(selected.times_s)
        assert np.all(np.diff(selected.times_s)>=0)
        with h5py.File(paths["out"],"r") as handle:
            t=handle["photons/toa_s"][:]
            e=handle["photons/energy_keV"][:]
        assert number==int(np.count_nonzero((t>=1.)&(t<=5.)&(e>=18.)&(e<=30.)))
        reads=engine.read_passes
        assert engine.selection(meta,cuts,tuple(rois)) is selected
        engine.image(meta,cuts)
        assert engine.read_passes==reads
        h=engine.quantum_histograms(selected,1.5625,1.,6,2)
        passes=engine.histogram_passes
        q=corrected_quantum_result(h,model)
        assert np.allclose(q["single"]+q["multi"],1.)
        assert np.all(q["upper95"]>0)
        assert engine.quantum_histograms(selected,1.5625,1.,6,2) is h
        corrected_quantum_result(h,loss_model(other_transmission=.98))
        assert engine.histogram_passes==passes
        inmeta=read_metadata(paths["in"])
        inside=engine.selection(inmeta,Cuts(2.,7.5,18.,30.),tuple(rois))
        joined=engine.timelines(selected,inside,.5)
        assert joined["join_s"]==4. and joined["in_edges"][-1]==5.5
        np.testing.assert_array_equal(joined["out_counts"].sum(axis=1),selected.counts)
        np.testing.assert_array_equal(joined["in_counts"].sum(axis=1),inside.counts)
        assert engine.timelines(selected,inside,.5) is joined
        q_style=default_figure_style("quantum")
        q_style["legend_size"]=13.5
        q_style["text_size"]=12.0
        q_style["legend_loc"]="lower left"
        fig=Figure(figsize=(10,6)); FigureCanvasAgg(fig); axis=draw_quantum(fig,q,style=q_style)
        assert axis.get_xlim()[0]<axis.get_xlim()[1]
        assert axis.get_xlim()[0]<q["resolution_ns"]<axis.get_xlim()[1]
        assert abs(axis.get_legend().get_texts()[0].get_fontsize() - 13.5) < 1e-6
        assert abs(fig._ifm_footer_text.get_fontsize() - 12.0) < 1e-6
        # Verify SubplotTool and figure size changes on quantum plot
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tool_fig=Figure(figsize=(6,3)); FigureCanvasAgg(tool_fig)
            st=SubplotTool(fig,tool_fig)
            before_bounds=axis.get_position().bounds
            st.sliderleft.set_val(0.22); st.sliderright.set_val(0.84)
            assert axis.get_position().bounds != before_bounds
            assert not any("layout engine" in str(w.message) for w in caught)
        fig.savefig(str(Path(folder)/"quantum.png"))
        fig=Figure(figsize=(11,9)); FigureCanvasAgg(fig); axes=draw_timelines(fig,joined,True)
        assert len(axes.flat)==6
        # Verify every single port and combinations (including Ports 3 and 6) map consistently
        for p_idx in range(6):
            mask = [i == p_idx for i in range(6)]
            norm_once = normalize_visible_ports(mask)
            norm_twice = normalize_visible_ports(norm_once)
            assert norm_once == [p_idx] and norm_twice == [p_idx]
            sub_axes = draw_timelines(fig, joined, False, visible_ports=norm_once)
            assert len(sub_axes.flat) == 1
            assert sub_axes.flat[0].get_title() == f"Port {p_idx + 1}"
        for mask, expected_titles in (
            ([False, False, True, False, False, True], ["Port 3", "Port 6"]),
            ([True, False, True, False, True, False], ["Port 1", "Port 3", "Port 5"]),
            ([False, True, False, False, True, False], ["Port 2", "Port 5"]),
            ([False, False, False, True, False, False], ["Port 4"]),
            ([False]*6, []),
        ):
            t_style = default_figure_style("timeline")
            t_style["visible_ports"] = list(mask)
            t_style["legend_size"] = 14.0
            t_style["text_size"] = 11.5
            t_style["legend_loc"] = "outside top"
            active = normalize_visible_ports(style=t_style)
            sub_axes = draw_timelines(fig, joined, False, style=t_style, visible_ports=active)
            assert len(sub_axes.flat) == len(expected_titles)
            assert [ax.get_title() for ax in sub_axes.flat] == expected_titles
            if expected_titles:
                leg = sub_axes.flat[0].get_legend()
                assert leg is not None and abs(leg.get_texts()[0].get_fontsize() - 14.0) < 1e-6
        fig.savefig(str(Path(folder)/"timelines.png"))
        # Adjacent ROI edges are permitted; actual overlaps are rejected.
        validate_rois([(0,2,0,2),(2,4,0,2),None,None,None,None],complete=False)
        try:
            validate_rois([(0,3,0,2),(2,4,0,2),None,None,None,None],complete=False)
        except ValueError:
            pass
        else:
            raise AssertionError("Overlapping ROIs were accepted.")
    print("PASS: HDF5 loading, cuts, ROI counts, sparse bins, loss unfolding, caches, subplot omission, legend controls, and subplot sizing.")
    ifm_self_test()


def tkinter_window_class():
    """Standard-library UI. Background jobs communicate only through a queue."""
    import tkinter as tkS
    from tkinter import ttk, filedialog, messagebox, colorchooser
    from tkinter import ttk, filedialog, messagebox
    from tkinter.scrolledtext import ScrolledText
    import matplotlib
    # Override any Qt backend stored in matplotlibrc or MPLBACKEND.
    matplotlib.use("TkAgg", force=True)
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.widgets import RectangleSelector, SubplotTool

    class NumberInput(ttk.Spinbox):
        def __init__(self, parent, name, value, minimum, maximum, integer=False, callback=None):
            self.variable = tk.StringVar(value=str(value))
            self.name, self.minimum, self.maximum, self.integer = name, minimum, maximum, integer
            super().__init__(parent, textvariable=self.variable, from_=minimum, to=maximum,
                             increment=1 if integer else .1, width=14)
            if callback is not None:
                self.variable.trace_add("write", lambda *_: callback())

        def value(self):
            try:
                value = float(self.variable.get())
            except ValueError as exc:
                raise ValueError(f"{self.name}: enter a number.") from exc
            if not math.isfinite(value) or not self.minimum <= value <= self.maximum:
                raise ValueError(f"{self.name}: use a number in [{self.minimum:g}, {self.maximum:g}].")
            if self.integer and int(value) != value:
                raise ValueError(f"{self.name}: enter an integer.")
            return int(value) if self.integer else value

        def set_value(self, value):
            self.variable.set(format(value, ".15g"))

    class TextArea(ScrolledText):
        def __init__(self, parent, height=12):
            super().__init__(parent, height=height, wrap="word", font="TkFixedFont", state="disabled")

        def set_text(self, text):
            self.configure(state="normal")
            self.delete("1.0", "end")
            self.insert("1.0", text)
            self.configure(state="disabled")

    class Sidebar(ttk.Frame):
        def __init__(self, parent):
            super().__init__(parent, width=385)
            self.canvas = tk.Canvas(self, width=375, highlightthickness=0)
            scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
            self.canvas.configure(yscrollcommand=scrollbar.set)
            scrollbar.pack(side="right", fill="y")
            self.canvas.pack(side="left", fill="both", expand=True)
            self.body = ttk.Frame(self.canvas, padding=10)
            self.window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
            self.body.bind("<Configure>", lambda event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
            self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(self.window, width=event.width))

        def wheel(self, event):
            if getattr(event, "num", None) == 4:
                amount = -3
            elif getattr(event, "num", None) == 5:
                amount = 3
            else:
                amount = -int(event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
            self.canvas.yview_scroll(amount, "units")

    class PlotPanel(ttk.Frame):
        def __init__(self, parent, kind):
            super().__init__(parent, padding=4)
            self.kind = kind
            self.style = default_figure_style(kind)
            self.redraw_callback = None
            self.ports_changed_callback = None
            self.aspect_changed_callback = None
            self.fit_to_viewport = True
            self.manual_size = (11., 9.5 if kind == "timeline" else 7.)
            self.settings_dialog = None
            self.subplot_dialog = None
            self._updating_size_vars = False
            self.figure = Figure(figsize=self.manual_size, dpi=100, facecolor="white")
            _bind_subplots_adjust(self.figure, self.style)
            toolbar_row = ttk.Frame(self)
            toolbar_row.pack(side="top", fill="x")
            ttk.Button(toolbar_row, text="Figure settings\u2026", command=self.open_settings).pack(side="right", padx=2)
            ttk.Button(toolbar_row, text="Subplot tool\u2026", command=self.open_subplot_tool).pack(side="right", padx=2)
            ttk.Button(toolbar_row, text="Fit to window", command=self.fit_window).pack(side="right", padx=2)
            legend_bar = ttk.Frame(toolbar_row)
            legend_bar.pack(side="right", padx=3)
            ttk.Label(legend_bar, text="Legend:").pack(side="left", padx=(0, 2))
            self.legend_loc_var = tk.StringVar(value=self.style["legend_loc"])
            legend_combo = ttk.Combobox(
                legend_bar, textvariable=self.legend_loc_var, values=LEGEND_LOCATIONS,
                state="readonly", width=12
            )
            legend_combo.pack(side="left", padx=1)
            legend_combo.bind("<<ComboboxSelected>>", lambda _e: self.apply_toolbar_legend())
            size_bar = ttk.Frame(toolbar_row)
            size_bar.pack(side="right", padx=3)
            ttk.Label(size_bar, text="W\u00d7H (in):").pack(side="left", padx=(0, 2))
            self.width_var = tk.StringVar(value=f"{self.manual_size[0]:g}")
            self.height_var = tk.StringVar(value=f"{self.manual_size[1]:g}")
            self.width_spin = ttk.Spinbox(
                size_bar, textvariable=self.width_var, from_=2.0, to=40.0, increment=0.5, width=5,
                command=self.apply_toolbar_size
            )
            self.width_spin.pack(side="left", padx=1)
            ttk.Label(size_bar, text="\u00d7").pack(side="left", padx=1)
            self.height_spin = ttk.Spinbox(
                size_bar, textvariable=self.height_var, from_=2.0, to=40.0, increment=0.5, width=5,
                command=self.apply_toolbar_size
            )
            self.height_spin.pack(side="left", padx=1)
            self.width_spin.bind("<Return>", lambda event: self.apply_toolbar_size())
            self.height_spin.bind("<Return>", lambda event: self.apply_toolbar_size())
            ttk.Button(size_bar, text="Resize", width=6, command=self.apply_toolbar_size).pack(side="left", padx=(2, 0))
            view = ttk.Frame(self)
            view.rowconfigure(0, weight=1)
            view.columnconfigure(0, weight=1)
            self.viewport = tk.Canvas(view, width=600, height=420, highlightthickness=0, background="white")
            vertical = ttk.Scrollbar(view, orient="vertical", command=self.viewport.yview)
            horizontal = ttk.Scrollbar(view, orient="horizontal", command=self.viewport.xview)
            self.viewport.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
            self.viewport.grid(row=0, column=0, sticky="nsew")
            vertical.grid(row=0, column=1, sticky="ns")
            horizontal.grid(row=1, column=0, sticky="ew")
            self.canvas = FigureCanvasTkAgg(self.figure, master=self.viewport)
            self.figure_window = self.viewport.create_window((0, 0), window=self.canvas.get_tk_widget(), anchor="nw")
            self.viewport.bind("<Configure>", lambda event: self.draw_idle())
            self.canvas.get_tk_widget().bind("<Configure>", self.canvas_resized, add="+")
            self.toolbar = NavigationToolbar2Tk(self.canvas, toolbar_row, pack_toolbar=False)
            self.toolbar.configure_subplots = self.open_subplot_tool
            self.toolbar.update()
            self.toolbar.pack(side="left", fill="x")
            row = ttk.Frame(self)
            row.pack(side="bottom", fill="x")
            self.note = tk.StringVar(value="Load data and update this figure.")
            ttk.Label(row, textvariable=self.note, wraplength=700).pack(side="left", fill="x", expand=True)
            self.save_button = ttk.Button(row, text="Export PDF / SVG / PNG", command=self.save_figure)
            self.save_button.pack(side="right", padx=4, pady=4)
            view.pack(side="top", fill="both", expand=True)
            self.canvas.get_tk_widget().bind("<Map>", lambda event: self.after_idle(self.draw_idle), add="+")
            self.set_valid(False)

        def apply_toolbar_legend(self):
            self.style["legend_loc"] = self.legend_loc_var.get()
            self.style["legend_custom_loc"] = None
            if self.redraw_callback is not None:
                self.redraw_callback()
            self.draw_idle()

        def _sync_size_vars(self):
            self._updating_size_vars = True
            try:
                w_in, h_in = self.figure.get_size_inches()
                self.width_var.set(f"{w_in:.3g}")
                self.height_var.set(f"{h_in:.3g}")
                if hasattr(self, "legend_loc_var"):
                    self.legend_loc_var.set(self.style.get("legend_loc", "best"))
            finally:
                self._updating_size_vars = False

        def _sync_canvas_pixel_size(self, width, height):
            width, height = int(max(60, width)), int(max(60, height))
            tk_widget = self.canvas.get_tk_widget()
            tk_widget.configure(width=width, height=height)
            self.viewport.itemconfigure(self.figure_window, width=width, height=height)
            self.viewport.configure(scrollregion=(0, 0, width, height))
            if hasattr(self.canvas, "_tkphoto"):
                cur_w = int(self.canvas._tkphoto.width())
                cur_h = int(self.canvas._tkphoto.height())
                if (cur_w, cur_h) != (width, height):
                    tk_widget.delete(self.canvas._tkcanvas_image_region)
                    self.canvas._tkphoto.configure(width=width, height=height)
                    self.canvas._tkcanvas_image_region = tk_widget.create_image(
                        width // 2, height // 2, image=self.canvas._tkphoto
                    )

        def draw_idle(self):
            width, height = self.viewport.winfo_width(), self.viewport.winfo_height()
            if self.fit_to_viewport:
                minimum_width, minimum_height = self.minimum_size()
                width = max(width, round(minimum_width * self.figure.dpi))
                height = max(height, round(minimum_height * self.figure.dpi))
            else:
                width, height = (round(inches * self.figure.dpi) for inches in self.manual_size)
            if width > 1 and height > 1:
                self.figure.set_size_inches(width / self.figure.dpi, height / self.figure.dpi, forward=False)
                self._sync_canvas_pixel_size(width, height)
            if not self._updating_size_vars:
                self._sync_size_vars()
            _refresh_figure_wrapping(self.figure)
            self.canvas.draw_idle()

        def minimum_size(self, style=None):
            style = style or self.style
            scale = max(
                style["title_size"]/14.,
                style["label_size"]/11.,
                style["tick_size"]/9.,
                style.get("legend_size", 9.5)/9.5,
                style.get("text_size", 9.5)/9.5,
            )
            return (9.2 if self.kind == "ifm" else 6.5)*scale, {"camera": 5.5, "quantum": 4., "timeline": 6.5, "ifm": 6.5}[self.kind]*scale

        def grid_shape(self):
            shape = getattr(self.figure, "_ifm_grid_shape", None)
            if shape is not None:
                return shape
            if self.kind == "camera":
                return (2, 1)
            if self.kind == "timeline":
                count = len(normalize_visible_ports(style=self.style))
                if count <= 1:
                    return (1, 1)
                return (int(math.ceil(count / 2)), 2)
            return (1, 1)

        def current_subplot_size_inches(self):
            rows, cols = self.grid_shape()
            w_in, h_in = self.figure.get_size_inches()
            sp = self.figure.subplotpars
            denom_w = max(1e-6, cols + (cols - 1) * sp.wspace)
            denom_h = max(1e-6, rows + (rows - 1) * sp.hspace)
            sub_w = w_in * max(0.05, sp.right - sp.left) / denom_w
            sub_h = h_in * max(0.05, sp.top - sp.bottom) / denom_h
            return sub_w, sub_h

        def figure_size_from_subplot_inches(self, sub_w, sub_h):
            rows, cols = self.grid_shape()
            sp = self.figure.subplotpars
            denom_w = cols + (cols - 1) * sp.wspace
            denom_h = rows + (rows - 1) * sp.hspace
            fig_w = sub_w * denom_w / max(0.05, sp.right - sp.left)
            fig_h = sub_h * denom_h / max(0.05, sp.top - sp.bottom)
            return fig_w, fig_h

        def apply_toolbar_size(self):
            if self._updating_size_vars:
                return
            try:
                width = float(self.width_var.get())
                height = float(self.height_var.get())
                self.apply_settings(dict(self.style), width, height, fit=False)
            except Exception as exc:
                messagebox.showerror("Plot size", str(exc), parent=self)

        def canvas_resized(self, event):
            self.viewport.configure(scrollregion=(0, 0, event.width, event.height))
            if not self._updating_size_vars:
                self._sync_size_vars()
            _refresh_figure_wrapping(self.figure)
            self.canvas.draw_idle()

        def fit_window(self):
            self.fit_to_viewport = True
            self.viewport.xview_moveto(0)
            self.viewport.yview_moveto(0)
            self.draw_idle()

        def settings_dict(self):
            return {**self.style, "width_inches": float(self.figure.get_figwidth()),
                    "height_inches": float(self.figure.get_figheight()),
                    "fit_to_window": self.fit_to_viewport}

        def apply_settings(self, style, width, height, fit=False):
            if not all(math.isfinite(value) and 2. <= value <= 40. for value in (width, height)):
                raise ValueError("Figure width and height must be between 2 and 40 inches.")
            for key in ("title_size", "label_size", "tick_size", "legend_size", "text_size"):
                if key in style and (not math.isfinite(style[key]) or not 5. <= style[key] <= 48.):
                    raise ValueError("Font sizes must be between 5 and 48 points.")
            params = dict(style.get("subplot_params") or default_subplot_params(self.kind))
            if not (0. <= params["left"] < params["right"] <= 1. and 0. <= params["bottom"] < params["top"] <= 1.):
                raise ValueError("Subplot margins must satisfy 0 <= left < right <= 1 and 0 <= bottom < top <= 1.")
            if not (0. <= params["wspace"] <= 2. and 0. <= params["hspace"] <= 2.):
                raise ValueError("Subplot wspace and hspace must be between 0 and 2.")
            style["subplot_params"] = params
            self.style = style
            self.figure._ifm_style = self.style
            self.figure._ifm_subplot_params = dict(params)
            self.manual_size = (float(width), float(height))
            self.fit_to_viewport = bool(fit)
            self.draw_idle()
            if self.redraw_callback is not None:
                self.redraw_callback()
            self.figure.subplots_adjust(**params)
            self.draw_idle()
            self.canvas.draw()

        def open_subplot_tool(self, *args):
            """Working Subplot configuration tool: Matplotlib SubplotTool + plot/subplot sizing + legend."""
            if self.subplot_dialog is not None and self.subplot_dialog.winfo_exists():
                self.subplot_dialog.deiconify()
                self.subplot_dialog.lift()
                return getattr(self.toolbar, "subplot_tool", None)
            dialog = tk.Toplevel(self.winfo_toplevel())
            self.subplot_dialog = dialog
            dialog.title("Subplot configuration tool")
            dialog.transient(self.winfo_toplevel())
            dialog.geometry("700x620")
            dialog.minsize(580, 520)
            dialog.resizable(True, True)

            container = ttk.Frame(dialog, padding=8)
            container.pack(fill="both", expand=True)

            # Top section: Matplotlib's native SubplotTool embedded in TkAgg
            mpl_frame = ttk.LabelFrame(
                container,
                text="Subplot margins and spacing (left, bottom, right, top, wspace, hspace)",
                padding=4,
            )
            mpl_frame.pack(fill="both", expand=True, pady=(0, 6))
            tool_fig = Figure(figsize=(6.2, 2.6), dpi=100, facecolor="white")
            tool_canvas = FigureCanvasTkAgg(tool_fig, master=mpl_frame)
            tool_canvas.get_tk_widget().pack(fill="both", expand=True)
            self.figure.set_layout_engine(None)
            self.figure._layout_engine = None
            _bind_subplots_adjust(self.figure, self.style)
            self.toolbar.subplot_tool = SubplotTool(self.figure, tool_fig)
            tool_canvas.draw_idle()

            # Middle section: Figure size & Individual subplot size controls
            size_frame = ttk.LabelFrame(
                container,
                text="Figure and individual subplot size (inches)",
                padding=8,
            )
            size_frame.pack(fill="x", pady=(0, 6))
            size_frame.columnconfigure(2, weight=1)

            w_in, h_in = self.figure.get_size_inches()
            sub_w_in, sub_h_in = self.current_subplot_size_inches()
            fig_w_var = tk.DoubleVar(value=round(float(w_in), 2))
            fig_h_var = tk.DoubleVar(value=round(float(h_in), 2))
            sub_w_var = tk.DoubleVar(value=round(float(sub_w_in), 2))
            sub_h_var = tk.DoubleVar(value=round(float(sub_h_in), 2))
            fit_var = tk.BooleanVar(value=self.fit_to_viewport)
            syncing = False

            def refresh_subplot_size_display(*_):
                nonlocal syncing
                if syncing or not dialog.winfo_exists():
                    return
                syncing = True
                try:
                    fw, fh = self.figure.get_size_inches()
                    sw, sh = self.current_subplot_size_inches()
                    fig_w_var.set(round(float(fw), 2))
                    fig_h_var.set(round(float(fh), 2))
                    sub_w_var.set(round(float(sw), 2))
                    sub_h_var.set(round(float(sh), 2))
                    fit_var.set(self.fit_to_viewport)
                finally:
                    syncing = False

            self.figure._ifm_on_subplot_adjust = refresh_subplot_size_display

            def apply_figure_dimensions(*_):
                nonlocal syncing
                if syncing:
                    return
                try:
                    new_w = max(2.0, min(40.0, float(fig_w_var.get())))
                    new_h = max(2.0, min(40.0, float(fig_h_var.get())))
                except (tk.TclError, ValueError):
                    return
                syncing = True
                try:
                    fit_var.set(False)
                    self.fit_to_viewport = False
                    self.manual_size = (new_w, new_h)
                    self.draw_idle()
                    self.canvas.draw_idle()
                    sw, sh = self.current_subplot_size_inches()
                    sub_w_var.set(round(float(sw), 2))
                    sub_h_var.set(round(float(sh), 2))
                finally:
                    syncing = False

            def apply_subplot_dimensions(*_):
                nonlocal syncing
                if syncing:
                    return
                try:
                    sw = max(0.8, min(35.0, float(sub_w_var.get())))
                    sh = max(0.6, min(35.0, float(sub_h_var.get())))
                except (tk.TclError, ValueError):
                    return
                new_w, new_h = self.figure_size_from_subplot_inches(sw, sh)
                new_w = max(2.0, min(40.0, new_w))
                new_h = max(2.0, min(40.0, new_h))
                syncing = True
                try:
                    fig_w_var.set(round(float(new_w), 2))
                    fig_h_var.set(round(float(new_h), 2))
                    fit_var.set(False)
                    self.fit_to_viewport = False
                    self.manual_size = (new_w, new_h)
                    self.draw_idle()
                    self.canvas.draw_idle()
                finally:
                    syncing = False

            for row_idx, (label_text, var, low, high, cmd) in enumerate((
                ("Figure width (in)", fig_w_var, 2.0, 30.0, apply_figure_dimensions),
                ("Figure height (in)", fig_h_var, 2.0, 30.0, apply_figure_dimensions),
                ("Each subplot width (in)", sub_w_var, 1.0, 25.0, apply_subplot_dimensions),
                ("Each subplot height (in)", sub_h_var, 0.8, 20.0, apply_subplot_dimensions),
            )):
                ttk.Label(size_frame, text=label_text).grid(row=row_idx, column=0, sticky="w", padx=4, pady=2)
                spin = ttk.Spinbox(
                    size_frame, textvariable=var, from_=low, to=high, increment=0.25, width=8, command=cmd
                )
                spin.grid(row=row_idx, column=1, sticky="w", padx=4, pady=2)
                spin.bind("<Return>", cmd)
                scale = tk.Scale(
                    size_frame, variable=var, from_=low, to=high, resolution=0.1,
                    orient="horizontal", showvalue=False, command=cmd
                )
                scale.grid(row=row_idx, column=2, sticky="ew", padx=4, pady=1)

            def toggle_fit():
                if fit_var.get():
                    self.fit_window()
                    refresh_subplot_size_display()
                else:
                    apply_figure_dimensions()

            ttk.Checkbutton(
                size_frame, text="Fit figure to window viewport", variable=fit_var, command=toggle_fit
            ).grid(row=4, column=0, columnspan=2, sticky="w", padx=4, pady=3)

            if self.kind == "camera":
                lock_var = tk.BooleanVar(value=self.style.get("lock_aspect", False))
                def toggle_aspect():
                    self.style["lock_aspect"] = bool(lock_var.get())
                    if self.aspect_changed_callback is not None:
                        self.aspect_changed_callback(self.style["lock_aspect"])
                    elif self.redraw_callback is not None:
                        self.redraw_callback()
                ttk.Checkbutton(
                    size_frame, text="Lock 2:1 square pixel aspect ratio", variable=lock_var, command=toggle_aspect
                ).grid(row=4, column=2, sticky="e", padx=4, pady=3)

            # Legend and text font section
            leg_frame = ttk.LabelFrame(
                container,
                text="Legend placement & font sizes (you can also drag the legend directly on the plot)",
                padding=6,
            )
            leg_frame.pack(fill="x", pady=(0, 6))
            ttk.Label(leg_frame, text="Legend location:").grid(row=0, column=0, sticky="w", padx=4, pady=2)
            sub_leg_loc = tk.StringVar(value=self.style.get("legend_loc", "best"))
            sub_leg_combo = ttk.Combobox(
                leg_frame, textvariable=sub_leg_loc, values=LEGEND_LOCATIONS, state="readonly", width=14
            )
            sub_leg_combo.grid(row=0, column=1, sticky="w", padx=4, pady=2)
            ttk.Label(leg_frame, text="Legend font (pt):").grid(row=0, column=2, sticky="w", padx=4, pady=2)
            sub_leg_sz = tk.DoubleVar(value=float(self.style.get("legend_size", 9.5)))
            sub_leg_spin = ttk.Spinbox(leg_frame, textvariable=sub_leg_sz, from_=5.0, to=36.0, increment=0.5, width=6)
            sub_leg_spin.grid(row=0, column=3, sticky="w", padx=4, pady=2)
            ttk.Label(leg_frame, text="Text font (pt):").grid(row=0, column=4, sticky="w", padx=4, pady=2)
            sub_txt_sz = tk.DoubleVar(value=float(self.style.get("text_size", 9.5)))
            sub_txt_spin = ttk.Spinbox(leg_frame, textvariable=sub_txt_sz, from_=5.0, to=36.0, increment=0.5, width=6)
            sub_txt_spin.grid(row=0, column=5, sticky="w", padx=4, pady=2)

            def apply_legend_and_text(*_):
                try:
                    self.style["legend_loc"] = sub_leg_loc.get()
                    self.style["legend_custom_loc"] = None
                    self.style["legend_size"] = max(5.0, min(48.0, float(sub_leg_sz.get())))
                    self.style["text_size"] = max(5.0, min(48.0, float(sub_txt_sz.get())))
                    self.legend_loc_var.set(self.style["legend_loc"])
                    if self.redraw_callback is not None:
                        self.redraw_callback()
                    self.draw_idle()
                except (tk.TclError, ValueError):
                    pass

            sub_leg_combo.bind("<<ComboboxSelected>>", apply_legend_and_text)
            sub_leg_spin.configure(command=apply_legend_and_text)
            sub_txt_spin.configure(command=apply_legend_and_text)
            sub_leg_spin.bind("<Return>", apply_legend_and_text)
            sub_txt_spin.bind("<Return>", apply_legend_and_text)

            if self.kind == "timeline":
                ports_frame = ttk.LabelFrame(container, text="Included port subplots", padding=6)
                ports_frame.pack(fill="x", pady=(0, 6))
                current_mask = [i in normalize_visible_ports(style=self.style) for i in range(6)]
                port_vars = [tk.BooleanVar(value=current_mask[i]) for i in range(6)]

                def update_ports():
                    self.style["visible_ports"] = [bool(v.get()) for v in port_vars]
                    if self.ports_changed_callback is not None:
                        self.ports_changed_callback(self.style["visible_ports"])
                    elif self.redraw_callback is not None:
                        self.redraw_callback()
                    refresh_subplot_size_display()

                for i in range(6):
                    ttk.Checkbutton(
                        ports_frame, text=f"Port {i + 1}", variable=port_vars[i], command=update_ports
                    ).grid(row=0, column=i, padx=6, pady=2, sticky="w")

            btn_row = ttk.Frame(container)
            btn_row.pack(fill="x")

            def reset_all():
                defaults = default_subplot_params(self.kind)
                self.style["subplot_params"] = dict(defaults)
                self.style["legend_custom_loc"] = None
                self.figure.subplots_adjust(**defaults)
                for slider in self.toolbar.subplot_tool._sliders:
                    name = slider.label.get_text()
                    if name in defaults:
                        slider.set_val(defaults[name])
                if self.redraw_callback is not None:
                    self.redraw_callback()
                tool_canvas.draw_idle()
                self.canvas.draw_idle()
                refresh_subplot_size_display()

            def close_dialog():
                self.figure._ifm_on_subplot_adjust = None
                if hasattr(self.toolbar, "subplot_tool"):
                    delattr(self.toolbar, "subplot_tool")
                dialog.destroy()

            ttk.Button(btn_row, text="Reset margins & legend", command=reset_all).pack(side="left", padx=4)
            ttk.Button(btn_row, text="Fit to window", command=lambda: (fit_var.set(True), toggle_fit())).pack(side="left", padx=4)
            ttk.Button(btn_row, text="Close", command=close_dialog).pack(side="right", padx=4)
            dialog.protocol("WM_DELETE_WINDOW", close_dialog)
            dialog.bind("<Escape>", lambda event: close_dialog())
            return self.toolbar.subplot_tool

        def open_settings(self):
            if self.settings_dialog is not None and self.settings_dialog.winfo_exists():
                self.settings_dialog.lift(); return
            dialog=tk.Toplevel(self)
            self.settings_dialog=dialog
            dialog.title("Figure labels, legend, fonts, and dimensions")
            dialog.transient(self.winfo_toplevel())
            dialog.resizable(True,True)
            frame=ttk.Frame(dialog,padding=12); frame.pack(fill="both",expand=True)
            frame.columnconfigure(1,weight=1)
            ttk.Label(frame,text="Figure title (Enter inserts a new line)").grid(row=0,column=0,sticky="nw",padx=4,pady=4)
            title=tk.Text(frame,height=3,width=48,wrap="word")
            title.insert("1.0",self.style["title"]); title.grid(row=0,column=1,sticky="ew",pady=4)
            fields={}
            def field(row,label,key,value):
                ttk.Label(frame,text=label).grid(row=row,column=0,sticky="w",padx=4,pady=2)
                variable=tk.StringVar(value=str(value)); fields[key]=variable
                ttk.Entry(frame,textvariable=variable,width=45).grid(row=row,column=1,sticky="ew",pady=2)
            row=1
            axis_labels=(("xlabel","Object Out column heading"),("ylabel","Object In column heading")) if self.kind=="ifm" else (
                ("xlabel","Horizontal-axis label"),("ylabel","Vertical-axis label"))
            for key,label in axis_labels:
                field(row,label,key,self.style[key].replace("\n",r"\n")); row+=1
            if self.kind=="camera":
                field(row,"Colorbar label","colorbar_label",self.style["colorbar_label"].replace("\n",r"\n")); row+=1
            for index,subtitle in enumerate(self.style["subtitles"]):
                label=f"Port {index+1} label" if self.kind=="ifm" else f"Subplot {index+1} title"
                field(row,label,f"subtitle_{index}",subtitle.replace("\n",r"\n")); row+=1
            detail_options={}
            if self.kind=="camera":
                for key,label in (("show_time_range","Append time range to subplot titles"),
                                  ("show_energy_range","Append energy range to subplot titles"),
                                  ("lock_aspect","Lock 2:1 square pixel aspect ratio")):
                    variable=tk.BooleanVar(value=self.style.get(key, key != "lock_aspect"))
                    detail_options[key]=variable
                    ttk.Checkbutton(frame,text=label,variable=variable).grid(
                        row=row,column=0,columnspan=2,sticky="w",padx=4,pady=2); row+=1
            timeline_port_vars = []
            if self.kind == "timeline":
                ports_box = ttk.LabelFrame(frame, text="Included port subplots", padding=4)
                ports_box.grid(row=row, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
                active_set = set(normalize_visible_ports(style=self.style))
                for idx in range(6):
                    var = tk.BooleanVar(value=(idx in active_set))
                    timeline_port_vars.append(var)
                    ttk.Checkbutton(ports_box, text=f"Port {idx + 1}", variable=var).grid(
                        row=0, column=idx, padx=5, pady=2, sticky="w"
                    )
                row += 1
            ttk.Label(frame, text="Legend location (or drag legend on plot)").grid(row=row, column=0, sticky="w", padx=4, pady=2)
            legend_loc_var = tk.StringVar(value=self.style.get("legend_loc", "best"))
            legend_loc_row = ttk.Frame(frame)
            legend_loc_row.grid(row=row, column=1, sticky="ew", pady=2)
            ttk.Combobox(
                legend_loc_row, textvariable=legend_loc_var, values=LEGEND_LOCATIONS, state="readonly", width=18
            ).pack(side="left")
            reset_drag_var = tk.BooleanVar(value=False)
            ttk.Checkbutton(
                legend_loc_row, text="Reset dragged position", variable=reset_drag_var
            ).pack(side="left", padx=8)
            row += 1
            for key,label in (("title_size","Headline font (pt)"),
                              ("label_size","Axis/subplot font (pt)"),
                              ("tick_size","Tick font (pt)"),
                              ("legend_size","Legend font (pt)"),
                              ("text_size","Text / caption font (pt)"),
                              ("width","Figure width (in)"),
                              ("height","Figure height (in)")):
                value=self.style[key] if key in self.style else self.figure.get_size_inches()[0 if key=="width" else 1]
                field(row,label,key,format(value,".4g")); row+=1
            margins_box = ttk.LabelFrame(frame, text="Subplot margins & spacing (0\u20131)", padding=4)
            margins_box.grid(row=row, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
            sp_defaults = self.style.get("subplot_params") or default_subplot_params(self.kind)
            margin_vars = {}
            for idx, name in enumerate(SUBPLOT_PARAM_NAMES):
                r_i, c_i = divmod(idx, 3)
                ttk.Label(margins_box, text=name).grid(row=r_i, column=2*c_i, sticky="w", padx=4, pady=2)
                var = tk.StringVar(value=f"{sp_defaults[name]:.3g}")
                margin_vars[name] = var
                ttk.Entry(margins_box, textvariable=var, width=8).grid(row=r_i, column=2*c_i+1, sticky="w", padx=4, pady=2)
            row += 1
            fit=tk.BooleanVar(value=False)
            ttk.Checkbutton(frame,text="Fit to window (uncheck to use custom Figure width and height)",variable=fit).grid(
                row=row,column=0,columnspan=2,sticky="w",pady=4); row+=1
            ttk.Label(frame,text="Apply redraws the figure using cached data. You can also drag any legend directly on the plot.\n"
                      "Dimensions, subplot margins, legend placement, and font sizes are preserved in exported figures.\n"
                      "Leave a title or label empty to hide it. Use \\n for label/subplot-title line breaks.",
                      wraplength=630,justify="left").grid(row=row,column=0,columnspan=2,sticky="w",pady=4); row+=1
            def apply():
                previous=dict(self.style),self.manual_size,self.fit_to_viewport
                try:
                    style=dict(self.style)
                    style["title"]=title.get("1.0","end-1c")
                    for key in ("xlabel","ylabel","colorbar_label"):
                        if key in fields:
                            style[key]=fields[key].get().replace(r"\n","\n")
                    style["subtitles"]=[fields[f"subtitle_{i}"].get().replace(r"\n","\n")
                                        for i in range(len(self.style["subtitles"]))]
                    style.update({key:variable.get() for key,variable in detail_options.items()})
                    new_loc = legend_loc_var.get()
                    if new_loc != style.get("legend_loc") or reset_drag_var.get():
                        style["legend_custom_loc"] = None
                    style["legend_loc"] = new_loc
                    self.legend_loc_var.set(new_loc)
                    if timeline_port_vars:
                        style["visible_ports"] = [bool(v.get()) for v in timeline_port_vars]
                        if self.ports_changed_callback is not None:
                            self.ports_changed_callback(style["visible_ports"])
                    if "lock_aspect" in detail_options and self.aspect_changed_callback is not None:
                        self.aspect_changed_callback(style["lock_aspect"])
                    for key in ("title_size","label_size","tick_size","legend_size","text_size"):
                        style[key]=float(fields[key].get())
                    style["subplot_params"] = {name: float(margin_vars[name].get()) for name in SUBPLOT_PARAM_NAMES}
                    self.apply_settings(style,float(fields["width"].get()),float(fields["height"].get()),fit.get())
                except Exception as exc:
                    self.style,self.manual_size,self.fit_to_viewport=previous
                    if self.redraw_callback is not None:
                        self.redraw_callback()
                    self.draw_idle()
                    messagebox.showerror("Figure settings",str(exc),parent=dialog)
            buttons=ttk.Frame(frame); buttons.grid(row=row,column=0,columnspan=2,sticky="e",pady=4)
            ttk.Button(buttons,text="Apply",command=apply).pack(side="left",padx=4)
            ttk.Button(buttons,text="Subplot tool\u2026",command=self.open_subplot_tool).pack(side="left",padx=4)
            ttk.Button(buttons,text="Close",command=dialog.destroy).pack(side="left",padx=4)
            dialog.bind("<Escape>",lambda event:dialog.destroy())

        def set_valid(self, valid, note=None):
            self.valid = bool(valid)
            self.save_button.configure(state="normal" if valid else "disabled")
            if note is not None:
                self.note.set(note)

        def save_figure(self):
            if not self.valid:
                return
            path = filedialog.asksaveasfilename(parent=self, title="Export figure",
                initialfile="ifm_port_table.pdf" if self.kind=="ifm" else "ifm_figure.pdf", defaultextension=".pdf",
                filetypes=[("PDF figure", "*.pdf"), ("SVG figure", "*.svg"), ("PNG image", "*.png")])
            if not path:
                return
            try:
                # ROI blitting callbacks expect a GUI canvas, while PDF/SVG
                # export temporarily substitutes a non-interactive canvas.
                with self.canvas.callbacks.blocked(signal="draw_event"):
                    self.figure.savefig(path, dpi=300, facecolor="white")
                self.note.set(f"Saved {Path(path).name}")
            except Exception as exc:
                messagebox.showerror("Figure export", str(exc), parent=self)

    class AnalysisWindow(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title(APP_TITLE)
            self.geometry(f"{min(1560,self.winfo_screenwidth()-60)}x{min(1000,self.winfo_screenheight()-80)}")
            self.minsize(1050, 650)
            self.resizable(True,True)
            self.protocol("WM_DELETE_WINDOW", self.on_close)
            style = ttk.Style(self)
            if "clam" in style.theme_names():
                style.theme_use("clam")
            self.engine = AnalysisEngine()
            self.datasets = {"out": None, "in": None}
            self.rois = {"out": [None]*6, "in": [None]*6}
            self.worker = None
            self.job_queue = queue.Queue()
            self.cancel_event = threading.Event()
            self.pending_close = False
            self.suspended = False
            self.quantum_result = self.timeline_result = self.ifm_result = None
            self.image_results = {}
            self.roi_artists, self.selectors = [], []
            self.interactive = []
            self.disabled_states = []
            self.sidebars = []
            self._build_ui()
            self.bind_all("<MouseWheel>", self.mouse_wheel, add=True)
            self.bind_all("<Button-4>", self.mouse_wheel, add=True)
            self.bind_all("<Button-5>", self.mouse_wheel, add=True)
            self.after(100, self.poll_jobs)

        def number(self, parent, name, value, minimum, maximum, integer=False, kind=None):
            widget = NumberInput(parent, name, value, minimum, maximum, integer,
                                 callback=(lambda: self.invalidate(kind)) if kind else None)
            self.interactive.append(widget)
            return widget

        def button(self, parent, label, command, **pack):
            widget = ttk.Button(parent, text=label, command=command)
            widget.pack(fill="x", pady=3, **pack)
            self.interactive.append(widget)
            return widget

        def check(self, parent, label, initial=False, command=None):
            variable = tk.BooleanVar(value=initial)
            widget = ttk.Checkbutton(parent, text=label, variable=variable, command=command)
            widget.pack(anchor="w", pady=3)
            self.interactive.append(widget)
            return variable

        @staticmethod
        def label(parent, text):
            ttk.Label(parent, text=text, wraplength=355, justify="left").pack(fill="x", pady=5)

        def _build_ui(self):
            top = ttk.Frame(self, padding=8)
            top.pack(side="top", fill="x")
            top.columnconfigure(1, weight=1)
            self.file_labels = {}
            for row, (key, label) in enumerate((("out", "Object Out"), ("in", "Object In"))):
                button = ttk.Button(top, text=f"Load {label} parsed HDF5", command=lambda k=key: self.choose_file(k))
                button.grid(row=row, column=0, padx=(0,8), pady=3, sticky="ew")
                self.interactive.append(button)
                self.file_labels[key] = tk.StringVar(value="No file loaded")
                ttk.Label(top, textvariable=self.file_labels[key]).grid(row=row, column=1, sticky="w")
            selection = ttk.LabelFrame(self, text="Shared energy selection and independent acquisition intervals", padding=6)
            selection.pack(side="top", fill="x", padx=8, pady=(0,6))
            self.energy_min = self.number(selection,"Energy minimum (keV)",18.,-1000.,1000.,kind="all")
            self.energy_max = self.number(selection,"Energy maximum (keV)",30.,-1000.,1000.,kind="all")
            ttk.Label(selection,text="Energy min / max (keV)").grid(row=0,column=0,padx=4,sticky="w")
            self.energy_min.grid(row=0,column=1,padx=4); self.energy_max.grid(row=0,column=2,padx=4)
            self.quality = tk.BooleanVar(value=True)
            quality = ttk.Checkbutton(selection,text="Exclude clusters with failed pixel-energy calibration",
                                     variable=self.quality,command=lambda:self.invalidate("all"))
            quality.grid(row=0,column=3,padx=8,sticky="w"); self.interactive.append(quality)
            self.time_controls = {}
            for row,(key,label) in enumerate((("out","Object Out"),("in","Object In")),1):
                start=self.number(selection,label+" start (s)",0.,-1e9,1e9,kind="all")
                end=self.number(selection,label+" end (s)",200.,-1e9,1e9,kind="all")
                self.time_controls[key]=(start,end)
                ttk.Label(selection,text=label+" interval (s)").grid(row=row,column=0,padx=4,sticky="w")
                start.grid(row=row,column=1,padx=4,pady=2); end.grid(row=row,column=2,padx=4,pady=2)
                button=ttk.Button(selection,text="Use exported full interval",command=lambda k=key:self.full_range(k))
                button.grid(row=row,column=3,padx=8,sticky="w"); self.interactive.append(button)
            self.tabs=ttk.Notebook(self)
            self.camera_controls,self.camera_plot=self.new_tab("Camera & Port ROIs","camera")
            self.quantum_controls,self.quantum_plot=self.new_tab("Single-Photon Regime","quantum")
            self.timeline_controls,self.timeline_plot=self.new_tab("Six Port Timelines","timeline")
            self.ifm_controls,self.ifm_plot=self.new_tab("Port Counts & IFM Efficiency","ifm")
            self.build_camera_controls(); self.build_quantum_controls(); self.build_timeline_controls()
            self.build_ifm_controls()
            self.camera_plot.redraw_callback=self.render_images
            self.camera_plot.aspect_changed_callback=self.sync_camera_aspect_from_panel
            self.quantum_plot.redraw_callback=self.render_quantum
            self.timeline_plot.redraw_callback=self.render_timeline
            self.timeline_plot.ports_changed_callback=self.sync_timeline_ports_from_panel
            self.ifm_plot.redraw_callback=self.render_ifm
            bottom=ttk.Frame(self,padding=(8,3))
            bottom.pack(side="bottom",fill="x")
            self.status=tk.StringVar(value="Load both parsed files, then define the six port ROIs.")
            ttk.Label(bottom,textvariable=self.status,wraplength=1200).pack(side="left",fill="x",expand=True)
            self.cancel_button=ttk.Button(bottom,text="Cancel calculation",command=self.cancel_job,state="disabled")
            self.cancel_button.pack(side="right")
            self.tabs.pack(fill="both",expand=True,padx=8,pady=4)
            self.render_images()
            self.render_quantum()
            self.render_timeline()
            self.render_ifm()

        def new_tab(self, title, kind):
            frame=ttk.Frame(self.tabs)
            self.tabs.add(frame,text=title)
            pane=ttk.Panedwindow(frame,orient="horizontal")
            pane.pack(fill="both",expand=True)
            sidebar=Sidebar(pane); self.sidebars.append(sidebar)
            if kind=="ifm":
                views=ttk.Notebook(pane)
                plot=PlotPanel(views,kind)
                views.add(plot,text="Paper table")
                details=ttk.Frame(views,padding=8)
                views.add(details,text="Calculation details")
                self.ifm_report=TextArea(details,height=28)
                self.ifm_report.pack(fill="both",expand=True)
                self.ifm_report.set_text("Load both measurements, define all six ROIs, and calculate the counts and efficiency.")
                pane.add(sidebar,weight=0); pane.add(views,weight=1)
            else:
                plot=PlotPanel(pane,kind)
                pane.add(sidebar,weight=0); pane.add(plot,weight=1)
            return sidebar.body,plot

        def mouse_wheel(self, event):
            widget=event.widget
            while widget is not None:
                for sidebar in self.sidebars:
                    if widget is sidebar or widget is sidebar.body:
                        sidebar.wheel(event); return "break"
                for panel in (self.camera_plot,self.quantum_plot,self.timeline_plot,self.ifm_plot):
                    if widget is panel.viewport:
                        if getattr(event,"num",None)==4:
                            amount=-3
                        elif getattr(event,"num",None)==5:
                            amount=3
                        else:
                            amount=-int(event.delta/120) if abs(event.delta)>=120 else (-1 if event.delta>0 else 1)
                        if event.state & 1:
                            panel.viewport.xview_scroll(amount,"units")
                        else:
                            panel.viewport.yview_scroll(amount,"units")
                        return "break"
                widget=getattr(widget,"master",None)

        def build_camera_controls(self):
            parent=self.camera_controls
            self.label(parent,"Select a port and drag its rectangle on either camera image. "
                       "Turn off toolbar zoom/pan before drawing. ROI bounds include the minimum pixel "
                       "and exclude the maximum.")
            self.active_port=tk.StringVar(value="Port 1")
            combo=ttk.Combobox(parent,textvariable=self.active_port,values=[f"Port {i}" for i in range(1,7)],state="readonly")
            combo.pack(fill="x",pady=3); combo.bind("<<ComboboxSelected>>",lambda e:self.refresh_overlays())
            self.interactive.append(combo)
            self.shared_rois=self.check(parent,"Use the same ROIs for both measurements",True,self.toggle_shared_rois)
            self.edit_run=tk.StringVar(value="Object Out")
            combo=ttk.Combobox(parent,textvariable=self.edit_run,values=["Object Out","Object In"],state="readonly")
            combo.pack(fill="x",pady=3); combo.bind("<<ComboboxSelected>>",lambda e:self.fill_roi_table())
            self.interactive.append(combo)
            grid=ttk.Frame(parent); grid.pack(fill="x",pady=4)
            for column,label in enumerate(("Port","x min","x max","y min","y max")):
                ttk.Label(grid,text=label).grid(row=0,column=column,padx=2,pady=3)
            self.roi_variables=[]
            for port in range(6):
                ttk.Label(grid,text=str(port+1)).grid(row=port+1,column=0,padx=3)
                variables=[]
                for column in range(4):
                    variable=tk.StringVar(); variables.append(variable)
                    entry=ttk.Entry(grid,textvariable=variable,width=7)
                    entry.grid(row=port+1,column=column+1,padx=2,pady=3,sticky="ew")
                    self.interactive.append(entry)
                    variable.trace_add("write",lambda *_,r=port:self.table_changed(r))
                self.roi_variables.append(variables)
            self.roi_note=tk.StringVar(value="Define all six non-overlapping port ROIs.")
            ttk.Label(parent,textvariable=self.roi_note,wraplength=345).pack(fill="x",pady=5)
            self.button(parent,"Clear selected port ROI",self.clear_roi)
            self.button(parent,"Save ROIs",self.save_rois)
            self.button(parent,"Load ROIs",self.load_rois)
            self.button(parent,"Update camera images",self.update_images)
            self.image_log=self.check(parent,"Logarithmic image color scale",True,self.render_images)
            self.camera_lock_aspect=self.check(
                parent,"Lock 2:1 square pixel aspect ratio",False,self.toggle_camera_aspect
            )
            self.camera_summary=TextArea(parent,height=13)
            self.camera_summary.pack(fill="both",expand=True,pady=5)
            self.fill_roi_table()

        def toggle_camera_aspect(self):
            self.camera_plot.style["lock_aspect"] = bool(self.camera_lock_aspect.get())
            self.render_images()

        def sync_camera_aspect_from_panel(self, locked):
            self.camera_lock_aspect.set(bool(locked))
            self.render_images()

        def form_numbers(self, parent, title, rows, kind):
            group=ttk.LabelFrame(parent,text=title,padding=6)
            group.pack(fill="x",pady=5)
            group.columnconfigure(0,weight=1)
            result=[]
            for row,(label,value,minimum,maximum,integer) in enumerate(rows):
                ttk.Label(group,text=label,wraplength=195).grid(row=row,column=0,padx=2,pady=3,sticky="w")
                widget=self.number(group,label,value,minimum,maximum,integer,kind)
                widget.grid(row=row,column=1,padx=2,pady=3,sticky="ew"); result.append(widget)
            return result

        def build_quantum_controls(self):
            parent=self.quantum_controls
            self.label(parent,"Uses Object Out photons in the union of the six port ROIs. "
                       "The two curves estimate incident probabilities, conditional on an occupied window.")
            self.q_resolution,self.q_largest,self.q_points,self.q_offsets=self.form_numbers(parent,"Integration windows",[
                ("Camera resolution (ns)",1.5625,.01,1e6,False),
                ("Largest window (ms)",1.,.000001,1e6,False),
                ("Integration widths",24,2,100,True),("Bin offsets",4,1,16,True)],"quantum")
            self.q_energy,self.q_beta,self.q_blade,self.q_cdte,self.q_other,self.q_tolerance=self.form_numbers(parent,"Loss model",[
                ("Photon energy (keV)",26.5,20.,26.7112,False),
                ("Si beta (\u00d710\u207b\u2079)",1.58,.00001,1000.,False),
                ("Single blade (\u00b5m)",150.,.001,1e5,False),
                ("CdTe sensor (mm)",1.,.001,100.,False),
                ("Other transmission / acceptance",1.,.0001,1.,False),
                ("Efficiency tolerance (absolute points)",0.,0.,49.,False)],"quantum")
            self.label(parent,"Other transmission includes path-weighted wedge, air and event-selection losses. "
                       "Its default value of 1 omits them. Tolerance is absolute percentage points.")
            self.q_shade=self.check(parent,"Shade the selected interval",True,self.render_quantum)
            self.q_shade_min,self.q_shade_max=self.form_numbers(parent,"Shaded interval",[
                ("From (ns)",1.5625,.000001,1e15,False),("To (ns)",100.,.000001,1e15,False)],None)
            for widget in (self.q_shade_min,self.q_shade_max):
                widget.variable.trace_add("write",lambda *_:self.render_quantum())
            self.q_band=self.check(parent,"Show statistical band / efficiency envelope",False,self.render_quantum)
            self._build_quantum_style_controls(parent)
            self.button(parent,"Calculate / update corrected plot",self.run_quantum)
            self.q_csv=self.button(parent,"Export probabilities CSV + settings",self.export_quantum)
            self.q_csv.configure(state="disabled")
            self.quantum_report=TextArea(parent,height=20)
            self.quantum_report.pack(fill="both",expand=True,pady=5)

        def _build_quantum_style_controls(self, parent):
            self._syncing_curve_controls = False
            self.quantum_curve_controls = {}
            marker_labels = list(QUANTUM_MARKERS.keys())
            code_to_label = {code: label for label, code in QUANTUM_MARKERS.items()}
            style = self.quantum_plot.style

            group = ttk.LabelFrame(parent, text="Curve & data-point appearance", padding=6)
            group.pack(fill="x", pady=5)

            for prefix, heading, default_color in (
                    ("single", "One photon (N = 1)", OUT_COLOR),
                    ("multi", "More than one photon (N \u2265 2)", IN_COLOR),
            ):
                box = ttk.LabelFrame(group, text=heading, padding=5)
                box.pack(fill="x", pady=3)
                box.columnconfigure(1, weight=1)

                lw_var = tk.StringVar(value=f"{style.get(f'{prefix}_line_width', 2.0):g}")
                lc_var = tk.StringVar(value=str(style.get(f"{prefix}_line_color", default_color)))
                mk_var = tk.StringVar(value=code_to_label.get(style.get(f"{prefix}_marker", "o"), "Circle (o)"))
                ms_var = tk.StringVar(value=f"{style.get(f'{prefix}_marker_size', 3.5):g}")
                mc_var = tk.StringVar(value=str(style.get(f"{prefix}_marker_color", default_color)))

                ttk.Label(box, text="Curve width (pt)").grid(row=0, column=0, sticky="w", padx=2, pady=2)
                lw_spin = ttk.Spinbox(box, textvariable=lw_var, from_=0.0, to=12.0, increment=0.5, width=10)
                lw_spin.grid(row=0, column=1, sticky="ew", padx=2, pady=2)

                ttk.Label(box, text="Curve color").grid(row=1, column=0, sticky="w", padx=2, pady=2)
                lc_row = ttk.Frame(box)
                lc_row.grid(row=1, column=1, sticky="ew", padx=2, pady=2)
                lc_row.columnconfigure(1, weight=1)
                lc_btn = tk.Button(lc_row, width=3, relief="solid", bd=1,
                                   bg=to_hex(lc_var.get()), activebackground=to_hex(lc_var.get()))
                lc_btn.grid(row=0, column=0, padx=(0, 4))
                lc_entry = ttk.Entry(lc_row, textvariable=lc_var, width=10)
                lc_entry.grid(row=0, column=1, sticky="ew")

                ttk.Label(box, text="Point shape").grid(row=2, column=0, sticky="w", padx=2, pady=2)
                mk_combo = ttk.Combobox(box, textvariable=mk_var, values=marker_labels, state="readonly", width=14)
                mk_combo.grid(row=2, column=1, sticky="ew", padx=2, pady=2)

                ttk.Label(box, text="Point size (pt)").grid(row=3, column=0, sticky="w", padx=2, pady=2)
                ms_spin = ttk.Spinbox(box, textvariable=ms_var, from_=0.0, to=25.0, increment=0.5, width=10)
                ms_spin.grid(row=3, column=1, sticky="ew", padx=2, pady=2)

                ttk.Label(box, text="Point color").grid(row=4, column=0, sticky="w", padx=2, pady=2)
                mc_row = ttk.Frame(box)
                mc_row.grid(row=4, column=1, sticky="ew", padx=2, pady=2)
                mc_row.columnconfigure(1, weight=1)
                mc_btn = tk.Button(mc_row, width=3, relief="solid", bd=1,
                                   bg=to_hex(mc_var.get()), activebackground=to_hex(mc_var.get()))
                mc_btn.grid(row=0, column=0, padx=(0, 4))
                mc_entry = ttk.Entry(mc_row, textvariable=mc_var, width=10)
                mc_entry.grid(row=0, column=1, sticky="ew")

                def pick_color(var, title, fallback):
                    initial = to_hex(var.get()) if is_color_like(var.get()) else to_hex(fallback)
                    chosen = colorchooser.askcolor(color=initial, title=title, parent=self)
                    if chosen and chosen[1]:
                        var.set(chosen[1])

                lc_btn.configure(command=lambda v=lc_var, h=heading, d=default_color:
                pick_color(v, f"{h} \u2014 curve color", d))
                mc_btn.configure(command=lambda v=mc_var, h=heading, d=default_color:
                pick_color(v, f"{h} \u2014 point color", d))

                for var in (lw_var, lc_var, ms_var, mc_var):
                    var.trace_add("write", lambda *_: self.update_quantum_curve_style())
                mk_combo.bind("<<ComboboxSelected>>", lambda _e: self.update_quantum_curve_style())

                self.interactive.extend([lw_spin, lc_btn, lc_entry, mk_combo, ms_spin, mc_btn, mc_entry])
                self.quantum_curve_controls[prefix] = {
                    "line_width": lw_var,
                    "line_color": lc_var,
                    "line_btn": lc_btn,
                    "marker": mk_var,
                    "marker_size": ms_var,
                    "marker_color": mc_var,
                    "marker_btn": mc_btn,
                }

            reset_btn = ttk.Button(group, text="Reset curve & point styles", command=self.reset_quantum_curve_styles)
            reset_btn.pack(fill="x", pady=(4, 0))
            self.interactive.append(reset_btn)

        def update_quantum_curve_style(self):
            if self.suspended or getattr(self, "_syncing_curve_controls", False):
                return
            style = self.quantum_plot.style
            for prefix, controls in self.quantum_curve_controls.items():
                try:
                    lw = float(controls["line_width"].get())
                    if math.isfinite(lw) and 0.0 <= lw <= 12.0:
                        style[f"{prefix}_line_width"] = lw
                except ValueError:
                    pass
                try:
                    ms = float(controls["marker_size"].get())
                    if math.isfinite(ms) and 0.0 <= ms <= 25.0:
                        style[f"{prefix}_marker_size"] = ms
                except ValueError:
                    pass
                lc = controls["line_color"].get().strip()
                if is_color_like(lc):
                    style[f"{prefix}_line_color"] = lc
                    hex_lc = to_hex(lc)
                    controls["line_btn"].configure(bg=hex_lc, activebackground=hex_lc)
                mc = controls["marker_color"].get().strip()
                if is_color_like(mc):
                    style[f"{prefix}_marker_color"] = mc
                    hex_mc = to_hex(mc)
                    controls["marker_btn"].configure(bg=hex_mc, activebackground=hex_mc)
                style[f"{prefix}_marker"] = QUANTUM_MARKERS.get(controls["marker"].get(), "o")
            self.render_quantum()

        def reset_quantum_curve_styles(self):
            defaults = default_figure_style("quantum")
            code_to_label = {code: label for label, code in QUANTUM_MARKERS.items()}
            self._syncing_curve_controls = True
            try:
                for prefix, controls in self.quantum_curve_controls.items():
                    lw = defaults[f"{prefix}_line_width"]
                    lc = defaults[f"{prefix}_line_color"]
                    mk = defaults[f"{prefix}_marker"]
                    ms = defaults[f"{prefix}_marker_size"]
                    mc = defaults[f"{prefix}_marker_color"]
                    controls["line_width"].set(f"{lw:g}")
                    controls["line_color"].set(lc)
                    controls["line_btn"].configure(bg=to_hex(lc), activebackground=to_hex(lc))
                    controls["marker"].set(code_to_label.get(mk, "Circle (o)"))
                    controls["marker_size"].set(f"{ms:g}")
                    controls["marker_color"].set(mc)
                    controls["marker_btn"].configure(bg=to_hex(mc), activebackground=to_hex(mc))
            finally:
                self._syncing_curve_controls = False
            self.update_quantum_curve_style()

        def build_timeline_controls(self):
            parent=self.timeline_controls
            self.label(parent,"The selected Object Out interval comes first. Object In starts at the dashed "
                       "insertion marker. These remain separate acquisitions shown consecutively; "
                       "no interpolation or flux rescaling is applied.")
            self.timeline_bin,=self.form_numbers(parent,"Timeline display",[
                ("Time-bin width (s)",1.,1e-9,1e9,False)],"timeline")
            ports_group = ttk.LabelFrame(parent, text="Included port subplots", padding=6)
            ports_group.pack(fill="x", pady=5)
            for col in range(3):
                ports_group.columnconfigure(col, weight=1)
            self.timeline_port_vars = []
            for port in range(6):
                var = tk.BooleanVar(value=True)
                self.timeline_port_vars.append(var)
                chk = ttk.Checkbutton(
                    ports_group, text=f"Port {port + 1}", variable=var, command=self.toggle_timeline_ports
                )
                chk.grid(row=port // 3, column=port % 3, sticky="w", padx=4, pady=2)
                self.interactive.append(chk)
            btn_row = ttk.Frame(ports_group)
            btn_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
            btn_row.columnconfigure(0, weight=1)
            btn_row.columnconfigure(1, weight=1)
            show_all_btn = ttk.Button(btn_row, text="Show all 6 ports", command=lambda: self.set_all_timeline_ports(True))
            show_all_btn.grid(row=0, column=0, sticky="ew", padx=(0, 2))
            hide_all_btn = ttk.Button(btn_row, text="Omit all ports", command=lambda: self.set_all_timeline_ports(False))
            hide_all_btn.grid(row=0, column=1, sticky="ew", padx=(2, 0))
            self.interactive.extend([show_all_btn, hide_all_btn])
            self.button(parent, "Arrange subplots...", self.arrange_timeline_subplots)
            self.button(parent, "Stack ports 2 and 5", self.stack_interference_ports)
            self.timeline_errors=self.check(parent,"Show \u221aN counting-error bars",False,self.render_timeline)
            self.button(parent,"Calculate / update six port timelines",self.run_timelines)
            self.timeline_csv=self.button(parent,"Export counts CSV + settings",self.export_timelines)
            self.timeline_csv.configure(state="disabled")
            self.timeline_summary=TextArea(parent,height=26)
            self.timeline_summary.pack(fill="both",expand=True,pady=5)

        def stack_interference_ports(self):
            self.timeline_plot.style["timeline_layout"] = "Vertical"
            for port, var in enumerate(self.timeline_port_vars):
                var.set(port in (1, 4))
            self.toggle_timeline_ports()

        def arrange_timeline_subplots(self):
            existing = getattr(self, "timeline_layout_dialog", None)
            if existing is not None and existing.winfo_exists():
                existing.lift()
                return
            dialog = tk.Toplevel(self)
            self.timeline_layout_dialog = dialog
            dialog.title("Arrange timeline subplots")
            dialog.transient(self)
            frame = ttk.Frame(dialog, padding=12)
            frame.pack(fill="both", expand=True)
            style = self.timeline_plot.style
            mode = tk.StringVar(value=style.get("timeline_layout", "Automatic"))
            ttk.Label(frame, text="Layout").grid(row=0, column=0, sticky="w")
            ttk.Combobox(frame, textvariable=mode, state="readonly",
                         values=("Automatic", "Vertical", "Custom"), width=22).grid(
                             row=0, column=1, columnspan=2, sticky="ew")
            ttk.Label(frame, text="Automatic: up to two columns. Vertical: one column.\n"
                      "Custom: choose each port's row and column.\n"
                      "Row 1 is at the top; column 1 is at the left.").grid(
                          row=1, column=0, columnspan=3, sticky="w", pady=8)
            for column, label in enumerate(("Port", "Row", "Column")):
                ttk.Label(frame, text=label).grid(row=2, column=column, padx=6)
            positions = style.get("port_positions", [[i // 2 + 1, i % 2 + 1] for i in range(6)])
            entries = []
            for port, position in enumerate(positions):
                ttk.Label(frame, text=f"Port {port + 1}").grid(row=port + 3, column=0, padx=6)
                variables = [tk.StringVar(value=str(v)) for v in position]
                entries.append(variables)
                for column, variable in enumerate(variables, 1):
                    spin = ttk.Spinbox(frame, from_=1, to=6, width=8, textvariable=variable,
                                       command=lambda: mode.set("Custom"))
                    spin.grid(row=port + 3, column=column, padx=6, pady=3)
                    spin.bind("<KeyRelease>", lambda event: mode.set("Custom"))
            ttk.Label(frame, text="Use a different cell for every port. Hidden ports keep their\n"
                      "positions. Empty cells stay blank in Custom mode.").grid(
                          row=9, column=0, columnspan=3, sticky="w", pady=8)

            def apply_layout():
                try:
                    candidate = dict(self.timeline_plot.style)
                    candidate["timeline_layout"] = mode.get()
                    if mode.get() == "Custom":
                        candidate["port_positions"] = [[int(v.get()) for v in pair] for pair in entries]
                    timeline_layout(candidate, normalize_visible_ports(style=candidate))
                except (ValueError, tk.TclError) as exc:
                    messagebox.showerror("Subplot layout", str(exc), parent=dialog)
                    return
                self.timeline_plot.style.update(candidate)
                self.render_timeline()

            buttons = ttk.Frame(frame)
            buttons.grid(row=10, column=0, columnspan=3, sticky="e", pady=6)
            ttk.Button(buttons, text="Apply", command=apply_layout).pack(side="left", padx=4)
            ttk.Button(buttons, text="Close", command=dialog.destroy).pack(side="left", padx=4)
            dialog.bind("<Escape>", lambda event: dialog.destroy())

        def toggle_timeline_ports(self):
            self.timeline_plot.style["visible_ports"] = [bool(v.get()) for v in self.timeline_port_vars]
            self.render_timeline()

        def set_all_timeline_ports(self, state):
            for var in self.timeline_port_vars:
                var.set(bool(state))
            self.toggle_timeline_ports()

        def sync_timeline_ports_from_panel(self, mask):
            for var, flag in zip(self.timeline_port_vars, mask):
                var.set(bool(flag))
            self.timeline_plot.style["visible_ports"] = [bool(v.get()) for v in self.timeline_port_vars]
            self.render_timeline()

        def build_ifm_controls(self):
            parent = self.ifm_controls
            self.label(parent, "Counts use the six camera ROIs and the shared time/energy selections. "
                       "The efficiency follows the supplied port-excess and paired-port-deficit method.")
            self.ifm_dark_port, self.ifm_pair_port = self.form_numbers(parent, "Efficiency ports", [
                ("IFM / dark port", 2, 1, 6, True),
                ("Companion output port", 5, 1, 6, True)], "ifm")
            group = ttk.LabelFrame(parent, text="Exposure comparison", padding=6)
            group.pack(fill="x", pady=5)
            self.ifm_normalization = tk.StringVar(value="Match selected durations")
            combo = ttk.Combobox(group, textvariable=self.ifm_normalization,
                                 values=list(IFM_NORMALIZATIONS), state="readonly", width=31)
            combo.pack(fill="x", pady=3)
            combo.bind("<<ComboboxSelected>>", lambda event: self.invalidate("ifm"))
            self.interactive.append(combo)
            ttk.Label(group, text="Manual Out scale factor (manual mode only)").pack(anchor="w", pady=(5,2))
            self.ifm_manual_scale = self.number(group, "Manual Object Out scale factor", 1.,
                                                 1e-12, 1e12, kind="ifm")
            self.ifm_manual_scale.pack(fill="x", pady=3)
            self.label(parent, "Duration mode multiplies Out by duration In / duration Out and assumes "
                       "stable incident flux. Manual mode uses your total Out-to-In fluence factor.")
            self.ifm_energy, self.ifm_beta, self.ifm_thickness, self.ifm_angle = self.form_numbers(
                parent, "Third Si blade only", [
                    ("Model photon energy (keV)", 26.5, .001, 1e6, False),
                    ("Si beta (x 10^-9)", 1.5829974, 0., 1e6, False),
                    ("Third-blade thickness (mm)", .186, 0., 100., False),
                    ("Angle from normal (degrees)", 4.279, 0., 89.999, False)], "ifm")
            self.label(parent, "The bomb is between blades 2 and 3. Blades 1 and 2 and the wedge are "
                       "common upstream losses and are omitted here. Beta must match the model energy.")
            self.button(parent, "Calculate / update counts and efficiency", self.run_ifm)
            self.ifm_csv = self.button(parent, "Export counts CSV + calculation + settings", self.export_ifm)
            self.ifm_csv.configure(state="disabled")
            self.label(parent, "The Table view exports to PDF, SVG, or PNG. Open Calculation details "
                       "for all substituted values and assumptions. Figure settings edits the table title, "
                       "measurement headings, port labels, fonts, and size.")

        def run_ifm(self):
            try:
                self.require("out", "in")
                metas = dict(self.datasets)
                cuts = {key: self.cuts(key) for key in metas}
                rois = {key: tuple(self.rois[key]) for key in metas}
                for values in rois.values():
                    validate_rois(values)
                dark, paired = self.ifm_dark_port.value(), self.ifm_pair_port.value()
                if dark == paired:
                    raise ValueError("Choose different IFM and companion ports.")
                mode = IFM_NORMALIZATIONS[self.ifm_normalization.get()]
                scale = self.ifm_manual_scale.value() if mode == "manual" else 1.
                model = third_blade_model(self.ifm_energy.value(), self.ifm_beta.value()*1e-9,
                                          self.ifm_thickness.value(), self.ifm_angle.value())
            except Exception as exc:
                self.message(str(exc)); return
            def work(progress):
                selected = {key: self.engine.selection(meta, cuts[key], rois[key], progress)
                            for key, meta in metas.items()}
                _notify(progress, "Calculating port counts and third-blade-corrected IFM efficiency...")
                result = calculate_ifm_efficiency(
                    selected["out"].counts, selected["in"].counts,
                    cuts["out"].end_s-cuts["out"].start_s, cuts["in"].end_s-cuts["in"].start_s,
                    model, dark, paired, mode, scale)
                result.update(selected)
                result["rois"] = rois
                return result
            self.start_job(work, self.completed_ifm)

        def completed_ifm(self, result):
            self.ifm_result = result
            self.ifm_plot.set_valid(True)
            self.ifm_csv.configure(state="normal")
            self.render_ifm()
            self.status.set("Port counts and IFM efficiency updated." if result["valid"]
                            else "Port counts updated; the inferred efficiency is not physical. See Calculation details.")

        def render_ifm(self):
            if self.suspended:
                return
            style = self.ifm_plot.style
            if self.ifm_result is None or not self.ifm_plot.valid:
                axis = _figure_grid(
                    self.ifm_plot.figure, 1, 1, style,
                    "Load both measurements, define the six ROIs, and calculate counts and efficiency."
                )[0, 0]
                axis.text(.5, .5, "Load parsed files to begin", ha="center", va="center",
                          transform=axis.transAxes, fontsize=style.get("text_size", style["label_size"]))
                self.ifm_plot.draw_idle()
                return
            draw_ifm_table(self.ifm_plot.figure, self.ifm_result, style)
            self.ifm_plot.draw_idle()
            self.ifm_report.set_text(ifm_efficiency_report(self.ifm_result))
            self.ifm_plot.note.set("Measured counts; third-blade correction applied only to the inferred bomb absorption."
                                   if self.ifm_result["valid"] else
                                   "Nonphysical inferred efficiency. Signed differences and explanation are in Calculation details.")

        def export_ifm(self):
            if self.ifm_result is None or not self.ifm_plot.valid:
                return
            path = filedialog.asksaveasfilename(
                parent=self, title="Export port counts and IFM calculation",
                initialfile="ifm_efficiency_counts.csv", defaultextension=".csv",
                filetypes=[("CSV", "*.csv")])
            if not path:
                return
            try:
                export_ifm_results(path, self.ifm_result, self.ifm_plot.settings_dict())
                self.status.set("Saved counts CSV, full calculation text, and reproducible settings JSON.")
            except Exception as exc:
                self.message(str(exc))

        def invalidate(self, kind):
            if self.suspended or kind is None or not hasattr(self,"quantum_plot"):
                return
            if kind in ("all","selection","quantum"):
                self.quantum_plot.set_valid(False,"Settings changed; update the corrected plot before exporting.")
                if hasattr(self,"q_csv"):
                    self.q_csv.configure(state="disabled")
            if kind in ("all","selection","timeline"):
                self.timeline_plot.set_valid(False,"Settings changed; update the timelines before exporting.")
                if hasattr(self,"timeline_csv"):
                    self.timeline_csv.configure(state="disabled")
            if kind in ("all","selection","ifm") and hasattr(self,"ifm_plot"):
                self.ifm_plot.set_valid(False,"Settings changed; update counts and efficiency before exporting.")
                if hasattr(self,"ifm_csv"):
                    self.ifm_csv.configure(state="disabled")
                self.ifm_report.set_text("Settings changed. Calculate / update counts and efficiency to refresh this derivation.")
            if kind=="all":
                self.camera_plot.set_valid(False,"Selection changed; update the camera images.")

        def message(self, text):
            messagebox.showwarning(APP_TITLE,str(text),parent=self)

        def cuts(self, key):
            start,end=self.time_controls[key]
            result=Cuts(start.value(),end.value(),self.energy_min.value(),self.energy_max.value(),self.quality.get())
            result.validate(self.datasets[key])
            return result

        def require(self, *keys):
            for key in keys:
                if self.datasets[key] is None:
                    raise ValueError(f"Load the Object {'Out' if key=='out' else 'In'} parsed HDF5 file first.")

        def start_job(self, function, receiver):
            if self.worker is not None:
                return
            self.cancel_event.clear()
            self.disabled_states=[]
            for widget in self.interactive:
                self.disabled_states.append((widget,str(widget.cget("state"))))
                widget.configure(state="disabled")
            for selector in self.selectors:
                selector.set_active(False)
            self.cancel_button.configure(state="normal")
            self.status.set("Calculation is running in the background...")

            def work():
                last_progress=0.
                def report(text):
                    nonlocal last_progress
                    if self.cancel_event.is_set():
                        raise Cancelled()
                    now=time.monotonic()
                    if now-last_progress>.1:
                        self.job_queue.put(("progress",text)); last_progress=now
                try:
                    result=function(report)
                    if not self.cancel_event.is_set():
                        self.job_queue.put(("result",(receiver,result)))
                except Cancelled:
                    self.job_queue.put(("cancelled",None))
                except Exception:
                    self.job_queue.put(("error",traceback.format_exc()))
                finally:
                    self.job_queue.put(("done",None))
            self.worker=threading.Thread(target=work,daemon=True)
            self.worker.start()

        def poll_jobs(self):
            try:
                while True:
                    kind,value=self.job_queue.get_nowait()
                    if kind=="progress":
                        self.status.set(value)
                    elif kind=="result":
                        receiver,result=value
                        try:
                            receiver(result)
                        except Exception:
                            self.job_error(traceback.format_exc())
                    elif kind=="error":
                        self.job_error(value)
                    elif kind=="cancelled":
                        self.status.set("Calculation cancelled.")
                    elif kind=="done":
                        self.worker=None
                        for widget,state in self.disabled_states:
                            widget.configure(state=state)
                        self.disabled_states=[]
                        self.q_csv.configure(state="normal" if self.quantum_plot.valid else "disabled")
                        self.timeline_csv.configure(state="normal" if self.timeline_plot.valid else "disabled")
                        self.ifm_csv.configure(state="normal" if self.ifm_plot.valid else "disabled")
                        for selector in self.selectors:
                            selector.set_active(True)
                        self.cancel_button.configure(state="disabled")
                        if self.pending_close:
                            self.destroy(); return
            except queue.Empty:
                pass
            self.after(100,self.poll_jobs)

        def job_error(self, details):
            self.status.set("Operation failed; adjust the inputs and retry.")
            dialog=tk.Toplevel(self); dialog.title("Analysis error")
            dialog.geometry("760x420"); dialog.transient(self)
            text=TextArea(dialog,height=18); text.pack(fill="both",expand=True,padx=8,pady=8)
            text.set_text(details)
            ttk.Button(dialog,text="Close",command=dialog.destroy).pack(pady=6)

        def cancel_job(self):
            if self.worker is not None:
                self.cancel_event.set(); self.status.set("Cancelling after the current read/counting step...")

        def on_close(self):
            if self.worker is not None:
                self.pending_close=True; self.cancel_job()
            else:
                self.destroy()

        def choose_file(self, key):
            path=filedialog.askopenfilename(parent=self,title="Choose parsed photon HDF5",
                                           filetypes=[("Parsed HDF5","*.h5 *.hdf5"),("All files","*.*")])
            if path:
                self.load_file(key,path)

        def load_file(self, key, path):
            try:
                energy_min,energy_max,good=self.energy_min.value(),self.energy_max.value(),self.quality.get()
            except ValueError as exc:
                self.message(str(exc)); return
            def work(progress):
                _notify(progress,"Loading parsed-file metadata...")
                meta=read_metadata(path)
                cuts=Cuts(meta.start_s,meta.end_s,energy_min,energy_max,good)
                return key,meta,cuts,self.engine.image(meta,cuts,progress)
            self.start_job(work,self.loaded_file)

        def loaded_file(self, result):
            key,meta,cuts,image=result
            self.datasets[key]=meta
            self.file_labels[key].set(f"{Path(meta.path).name} \u2014 {meta.count:,} reconstructed photons")
            self.suspended=True
            try:
                start,end=self.time_controls[key]
                start.set_value(meta.start_s); end.set_value(meta.end_s)
            finally:
                self.suspended=False
            self.invalidate("selection")
            self.image_results[key]=(cuts,image)
            self.render_images()
            self.status.set("Parsed file loaded. Select the six port ROIs on the camera images.")

        def full_range(self, key):
            if self.datasets[key] is not None:
                start,end=self.time_controls[key]
                start.set_value(self.datasets[key].start_s); end.set_value(self.datasets[key].end_s)

        def update_images(self):
            try:
                metas={key:meta for key,meta in self.datasets.items() if meta is not None}
                if not metas:
                    raise ValueError("Load at least one parsed HDF5 file.")
                cuts={key:self.cuts(key) for key in metas}
            except Exception as exc:
                self.message(str(exc)); return
            def work(progress):
                return {key:(cuts[key],self.engine.image(meta,cuts[key],progress)) for key,meta in metas.items()}
            self.start_job(work,self.updated_images)

        def updated_images(self, result):
            self.image_results.update(result); self.render_images()
            self.status.set("Camera images updated; ROI changes reuse the cached images.")

        def render_images(self):
            if not hasattr(self,"image_log"):
                return
            for selector in self.selectors:
                selector.disconnect_events()
            self.selectors=[]; self.roi_artists=[]
            figure=self.camera_plot.figure; style=self.camera_plot.style
            axes=_figure_grid(figure,2,1,style,"Reconstructed photons; ROI bounds use integer pixel coordinates.",sharex=True)[:,0]
            self.camera_axes={"out":axes[0],"in":axes[1]}
            aspect_mode = "equal" if style.get("lock_aspect", False) else "auto"
            for key,axis in self.camera_axes.items():
                index=0 if key=="out" else 1
                cuts=self.image_results[key][0] if key in self.image_results else None
                subtitle=camera_subplot_title(style,index,cuts)
                axis.set_title(_wrapped_figure_text(subtitle,figure,style["label_size"],.75),
                               fontsize=style["label_size"],fontweight="bold",pad=8)
                axis.set_ylabel(style["ylabel"],fontsize=style["label_size"],labelpad=7)
                if key not in self.image_results:
                    axis.text(.5,.5,"Load this measurement",ha="center",va="center",
                              transform=axis.transAxes,fontsize=style.get("text_size", style["label_size"]))
                    axis.set_xlim(-.5,WIDTH-.5); axis.set_ylim(-.5,HEIGHT-.5)
                    continue
                cuts,(image,count)=self.image_results[key]
                shown=np.ma.masked_less(image,1) if self.image_log.get() else image
                norm=LogNorm(vmin=1,vmax=max(2,int(image.max()))) if self.image_log.get() else None
                artist=axis.imshow(shown,origin="lower",extent=(-.5,WIDTH-.5,-.5,HEIGHT-.5),cmap="viridis",
                                   norm=norm,interpolation="nearest",aspect=aspect_mode)
                cax=axis.inset_axes([1.015, 0.0, 0.022, 1.0])
                colorbar=figure.colorbar(artist,cax=cax)
                colorbar.set_label(style["colorbar_label"],fontsize=style["label_size"])
                colorbar.ax.tick_params(labelsize=style["tick_size"])
                axis.set_anchor("C")
                selector=RectangleSelector(axis,lambda press,release,k=key:self.drawn_roi(k,press,release),
                    useblit=True,button=[1],minspanx=.1,minspany=.1,spancoords="data",interactive=False,
                    props={"facecolor":"white","edgecolor":"white","alpha":.25})
                selector.set_active(self.worker is None)
                self.selectors.append(selector)
            axes[-1].set_xlabel(style["xlabel"],fontsize=style["label_size"],labelpad=7)
            self.refresh_overlays()
            if not self.image_results:
                self.camera_plot.set_valid(False, "Load parsed HDF5 files to view detector images.")
                return
            try:
                current=all(self.image_results[key][0]==self.cuts(key) for key in self.image_results)
            except ValueError:
                current=False
            self.camera_plot.set_valid(current,"Drag to select a port; use toolbar zoom to inspect pixels."
                                       if current else "Camera images use earlier cuts; update them.")
            lines=[]
            for key,meta in self.datasets.items():
                if meta is None:
                    continue
                lines.extend(["Object Out" if key=="out" else "Object In",
                              f"Reconstructed photons: {meta.count:,}",
                              f"Exported interval: {meta.start_s:.9g}\u2013{meta.end_s:.9g} s",
                              f"Charge-sharing window: {meta.attrs.get('charge_sharing_window_ns','unknown')} ns",
                              f"Maximum span: {meta.attrs.get('maximum_cluster_span_ns','unknown')} ns",""])
            self.camera_summary.set_text("\n".join(lines))

        def refresh_overlays(self):
            for artist in self.roi_artists:
                artist.remove()
            self.roi_artists=[]
            if not hasattr(self,"camera_axes"):
                return
            style = self.camera_plot.style
            text_sz = float(style.get("text_size", 10.))
            selected=int(self.active_port.get().split()[-1])-1
            for key,axis in self.camera_axes.items():
                for port,roi in enumerate(self.rois[key]):
                    if roi is None:
                        continue
                    x0,x1,y0,y1=roi
                    box=Rectangle((x0-.5,y0-.5),x1-x0,y1-y0,fill=False,edgecolor=COLORS[port],
                                  linewidth=2.3 if port==selected else 1.3)
                    axis.add_patch(box); self.roi_artists.append(box)
                    label=axis.text(x0,y1-.5,f" {port+1}",color=COLORS[port],fontsize=text_sz,fontweight="bold",
                                    va="bottom",clip_on=True)
                    self.roi_artists.append(label)
            handles = [
                Patch(facecolor="none", edgecolor=COLORS[p], linewidth=1.8, label=f"Port {p + 1}")
                for p in range(6)
                if any(self.rois[k][p] is not None for k in ("out", "in"))
            ]
            if not handles:
                handles = [Patch(facecolor="none", edgecolor=COLORS[p], linewidth=1.8, label=f"Port {p + 1}") for p in range(6)]
            _apply_legend(self.camera_axes["out"], style, handles=handles)
            self.camera_plot.draw_idle()

        def edited_key(self):
            return "out" if self.edit_run.get()=="Object Out" else "in"

        def drawn_roi(self, key, press, release):
            if self.worker is not None or self.camera_plot.toolbar.mode:
                return
            values=(press.xdata,release.xdata,press.ydata,release.ydata)
            if any(v is None for v in values):
                return
            x0=max(0,int(math.floor(min(values[:2])+.5))); x1=min(WIDTH,int(math.ceil(max(values[:2])+.5)))
            y0=max(0,int(math.floor(min(values[2:])+.5))); y1=min(HEIGHT,int(math.ceil(max(values[2:])+.5)))
            if x1<=x0 or y1<=y0:
                return
            port=int(self.active_port.get().split()[-1])-1
            proposed=list(self.rois[key]); proposed[port]=(x0,x1,y0,y1)
            try:
                validate_rois(proposed,complete=False)
            except ValueError as exc:
                self.roi_note.set(str(exc)); return
            self.rois[key]=proposed
            if self.shared_rois.get():
                self.rois["in" if key=="out" else "out"]=list(proposed)
            self.edit_run.set("Object Out" if key=="out" else "Object In")
            self.fill_roi_table(); self.refresh_overlays(); self.invalidate("selection")
            self.roi_note.set(f"Port {port+1}: x [{x0},{x1}), y [{y0},{y1}).")

        def fill_roi_table(self):
            self.suspended=True
            try:
                self.table_key=self.edited_key()
                for row,roi in enumerate(self.rois[self.table_key]):
                    for column,variable in enumerate(self.roi_variables[row]):
                        variable.set("" if roi is None else str(roi[column]))
            finally:
                self.suspended=False

        def table_changed(self, row):
            if self.suspended or not hasattr(self,"roi_note"):
                return
            key=self.table_key
            values=[variable.get().strip() for variable in self.roi_variables[row]]
            try:
                roi=tuple(int(value) for value in values) if all(values) else None
                proposed=list(self.rois[key]); proposed[row]=roi
                validate_rois(proposed,complete=False)
                self.rois[key]=proposed
                if self.shared_rois.get():
                    self.rois["in" if key=="out" else "out"]=list(proposed)
                self.roi_note.set("ROI updated." if roi is not None else "Finish all four bounds for this port.")
            except ValueError as exc:
                self.rois[key][row]=None
                if self.shared_rois.get():
                    self.rois["in" if key=="out" else "out"][row]=None
                self.roi_note.set(str(exc))
            self.refresh_overlays(); self.invalidate("selection")

        def toggle_shared_rois(self):
            if self.shared_rois.get():
                values=list(self.rois[self.edited_key()]); self.rois={"out":list(values),"in":list(values)}
            self.fill_roi_table(); self.refresh_overlays(); self.invalidate("selection")

        def clear_roi(self):
            key=self.edited_key(); port=int(self.active_port.get().split()[-1])-1
            self.rois[key][port]=None
            if self.shared_rois.get():
                self.rois["in" if key=="out" else "out"]=list(self.rois[key])
            self.fill_roi_table(); self.refresh_overlays(); self.invalidate("selection")

        def save_rois(self):
            path=filedialog.asksaveasfilename(parent=self,title="Save port ROIs",initialfile="ifm_port_rois.json",
                                            defaultextension=".json",filetypes=[("JSON","*.json")])
            if not path:
                return
            try:
                for values in self.rois.values():
                    validate_rois(values,complete=False)
                payload={"format":"IFM port ROIs","version":1,"geometry":[WIDTH,HEIGHT],
                         "shared":self.shared_rois.get(),"rois":self.rois}
                with open(path,"w",encoding="utf-8") as handle:
                    json.dump(payload,handle,indent=2)
                self.status.set("ROI definitions saved.")
            except Exception as exc:
                self.message(str(exc))

        def load_rois(self):
            path=filedialog.askopenfilename(parent=self,title="Load port ROIs",filetypes=[("JSON","*.json")])
            if not path:
                return
            try:
                with open(path,encoding="utf-8") as handle:
                    payload=json.load(handle)
                if payload.get("format")!="IFM port ROIs" or payload.get("geometry")!=[WIDTH,HEIGHT]:
                    raise ValueError("This is not a matching 512\u00d7256 IFM ROI definition.")
                rois={key:[None if roi is None else tuple(roi) for roi in payload["rois"][key]] for key in ("out","in")}
                for values in rois.values():
                    validate_rois(values,complete=False)
                shared=bool(payload.get("shared",False))
                if shared and rois["out"]!=rois["in"]:
                    raise ValueError("Shared ROI sets must match.")
                self.shared_rois.set(shared); self.rois=rois
                self.fill_roi_table(); self.refresh_overlays(); self.invalidate("selection")
                self.status.set("ROI definitions loaded; update the analysis plots.")
            except Exception as exc:
                self.message(str(exc))

        def run_quantum(self):
            try:
                self.require("out")
                meta=self.datasets["out"]; cuts=self.cuts("out"); rois=tuple(self.rois["out"])
                validate_rois(rois)
                model=loss_model(self.q_energy.value(),self.q_beta.value()*1e-9,self.q_blade.value(),
                                 self.q_cdte.value(),self.q_other.value())
                tolerance=self.q_tolerance.value()/100.
                if model["eta"]-tolerance<=.5 or model["eta"]+tolerance>1:
                    raise ValueError("Total efficiency \u00b1 tolerance must remain in (0.5,1].")
                resolution,largest=self.q_resolution.value(),self.q_largest.value()
                points,offsets=self.q_points.value(),self.q_offsets.value()
            except Exception as exc:
                self.message(str(exc)); return
            def work(progress):
                selected=self.engine.selection(meta,cuts,rois,progress)
                histograms=self.engine.quantum_histograms(selected,resolution,largest,points,offsets,progress)
                _notify(progress,"Unfolding measured multiplicities for the modeled losses...")
                result=corrected_quantum_result(histograms,model,tolerance); result["rois"]=rois
                return result
            self.start_job(work,self.completed_quantum)

        def completed_quantum(self, result):
            self.quantum_result=result; self.quantum_plot.set_valid(True)
            self.q_csv.configure(state="normal"); self.render_quantum()
            self.status.set("Corrected single-photon plot updated.")

        def render_quantum(self):
            if self.suspended:
                return
            result=self.quantum_result
            if result is None or not self.quantum_plot.valid:
                style = self.quantum_plot.style
                axis = _figure_grid(
                    self.quantum_plot.figure, 1, 1, style,
                    "Load Object Out, define the six ROIs, and calculate the corrected plot."
                )[0, 0]
                axis.set_xlabel(style["xlabel"], fontsize=style["label_size"], labelpad=7)
                axis.set_ylabel(style["ylabel"], fontsize=style["label_size"], labelpad=9)
                axis.text(.5, .5, "Load parsed files to begin", ha="center", va="center",
                          transform=axis.transAxes, fontsize=style.get("text_size", style["label_size"]))
                axis.grid(True, alpha=.18)
                self.quantum_plot.draw_idle()
                return
            try:
                low,high=self.q_shade_min.value(),self.q_shade_max.value()
            except ValueError:
                return
            draw_quantum(self.quantum_plot.figure,result,low,high,self.q_shade.get(),self.q_band.get(),
                         self.quantum_plot.style)
            self.quantum_plot.draw_idle()
            self.quantum_plot.note.set("Integration time increases to the right; camera-resolution line inside the plot.")
            selected=result["selection"]; model=result["model"]
            rate=len(selected.times_s)/(selected.cuts.end_s-selected.cuts.start_s)
            first=result["histograms"][0][0]
            lines=["OBJECT OUT \u2014 SIX-PORT UNION",f"Accepted photons: {len(selected.times_s):,}",
                f"Selected events outside ports: {selected.outside:,}",f"Detected rate: {rate:.6g} photons/s",
                f"Estimated incident rate: {rate/model['eta']:.6g} photons/s", "", "MODELED LOSSES",
                f"One Si blade: T = {model['blade_transmission']:.8f}",
                f"Three blades: T = {model['crystal_transmission']:.8f}",
                f"CdTe intrinsic efficiency: {model['cdte_efficiency']:.8f}",
                f"Other transmission / acceptance: {model['other_transmission']:.6g}",
                f"Total efficiency: {model['eta']:.8f}",
                f"Absolute efficiency tolerance: \u00b1{100*result['eta_tolerance']:g} points", "",
                f"AT {result['resolution_ns']:g} ns",
                f"P_incident(N=1 | occupied): {result['single'][0]:.10f}",
                f"P_incident(N\u22652 | occupied): {result['multi'][0]:.6e}",
                f"Approx. conditional 95% upper bound: {result['upper95'][0]:.6e}",
                f"Zero-offset occupied bins: {first['occupied']:,}",
                f"Zero-offset multiphoton bins: {int(first['counts'][2:].sum()):,}",
                f"Bounded finite-sample estimates: {int(result['bounded'].sum())}", "",
                "Only complete windows are included; offsets are averaged.",
                "The shading marks your selected interval, not a confidence claim.",
                "Loss correction assumes independent detection with constant efficiency.",
                "The 3-blade model and event-selection acceptance are assumptions.",
                "Other transmission=1 omits wedge, air and selection losses.",
                "Charge-sharing may merge nearby photons; no merging/timing correction is added.",
                "95% bounds assume independent windows; offset copies do not add samples.",
                "Below the camera resolution, simultaneous occupancy is unresolved."]
            self.quantum_report.set_text("\n".join(lines))

        def run_timelines(self):
            try:
                self.require("out","in")
                metas=dict(self.datasets); cuts={key:self.cuts(key) for key in metas}
                rois={key:tuple(self.rois[key]) for key in metas}
                for values in rois.values():
                    validate_rois(values)
                bin_s=self.timeline_bin.value()
            except Exception as exc:
                self.message(str(exc)); return
            def work(progress):
                selected={key:self.engine.selection(meta,cuts[key],rois[key],progress) for key,meta in metas.items()}
                result=self.engine.timelines(selected["out"],selected["in"],bin_s,progress)
                result["rois"]=rois
                return result
            self.start_job(work,self.completed_timelines)

        def completed_timelines(self, result):
            self.timeline_result=result; self.timeline_plot.set_valid(True)
            self.timeline_csv.configure(state="normal"); self.render_timeline()
            self.status.set("Six joined port timelines updated.")

        def render_timeline(self):
            if self.suspended:
                return
            style = self.timeline_plot.style
            if hasattr(self, "timeline_port_vars") and len(self.timeline_port_vars) == 6:
                style["visible_ports"] = [bool(v.get()) for v in self.timeline_port_vars]
            active_ports = normalize_visible_ports(style["visible_ports"])
            result = self.timeline_result
            if result is None or not self.timeline_plot.valid:
                caption = "Load both measurements, define the six ROIs, and calculate the port timelines."
                if not active_ports:
                    axes = _figure_grid(self.timeline_plot.figure, 1, 1, style, caption, sharex=False)
                    axis = axes[0, 0]
                    axis.set_axis_off()
                    axis.text(.5, .5, "No port subplots selected.\nEnable at least one port to display.",
                              ha="center", va="center", transform=axis.transAxes,
                              fontsize=style.get("text_size", style["label_size"]))
                else:
                    grid_axes, active_axes, bottom_axes = _timeline_grid(
                        self.timeline_plot.figure, style, caption, active_ports)
                    for idx, (port, axis) in enumerate(zip(active_ports, active_axes)):
                        axis.set_title(style["subtitles"][port], fontweight="bold", fontsize=style["label_size"], pad=8)
                        axis.set_ylabel(style["ylabel"], fontsize=style["label_size"], labelpad=7)
                        axis.text(.5, .5, "Load parsed files to begin", ha="center", va="center",
                                  transform=axis.transAxes, fontsize=style.get("text_size", style["label_size"]))
                        axis.grid(True, alpha=.18)
                        has_below = not bottom_axes[idx]
                        axis.tick_params(labelbottom=not has_below, labelsize=style["tick_size"])
                        if not has_below:
                            axis.set_xlabel(style["xlabel"], fontsize=style["label_size"], labelpad=7)
                self.timeline_plot.draw_idle()
                return
            draw_timelines(
                self.timeline_plot.figure, result, self.timeline_errors.get(),
                style, visible_ports=style["visible_ports"]
            )
            self.timeline_plot.draw_idle()
            shown_str = ", ".join(str(p + 1) for p in active_ports) if active_ports else "none"
            self.timeline_plot.note.set(
                f"Object Out first, Object In second; displaying ports: {shown_str}. Drag the legend to reposition it."
            )
            out,inside=result["out"],result["in"]
            dout=out.cuts.end_s-out.cuts.start_s; din=inside.cuts.end_s-inside.cuts.start_s
            lines=[f"Object Out: {out.cuts.start_s:g}\u2013{out.cuts.end_s:g} s",
                   f"Object In: {inside.cuts.start_s:g}\u2013{inside.cuts.end_s:g} s",
                   f"Insertion marker: {dout:g} s on joined display",
                   f"Energy: {out.cuts.energy_min:g}\u2013{out.cuts.energy_max:g} keV",
                   f"Displayed subplots: {', '.join(f'Port {p+1}' for p in active_ports) or 'None'}", "",
                   "Port     Out counts       In counts   Shown", ""]
            for port in range(6):
                flag = "yes" if port in active_ports else "no"
                lines.append(f" {port+1}   {out.counts[port]:12,d}   {inside.counts[port]:12,d}     {flag}")
            lines.extend(["", "Port     Out rate/s       In rate/s", ""])
            for port in range(6):
                lines.append(f" {port+1}   {out.counts[port]/dout:12.5g}   {inside.counts[port]/din:12.5g}")
            lines.extend(["",f"Outside ROIs: Out {out.outside:,}; In {inside.outside:,}",
                          "Counts are measured; no absorption correction or flux rescaling."])
            partial=any(result[key+"_edges"][-1]-result[key+"_edges"][-2]<result["bin_s"]*(1-1e-9) for key in ("out","in"))
            if partial:
                lines.append("Final partial bins have shorter exposure; widths are recorded in CSV.")
            self.timeline_summary.set_text("\n".join(lines))

        def provenance(self, kind):
            result=self.quantum_result if kind=="quantum" else self.timeline_result
            keys=("out",) if kind=="quantum" else ("out","in")
            selected={"out":result["selection"]} if kind=="quantum" else {key:result[key] for key in keys}
            payload={"application":APP_TITLE,"version":APP_VERSION,"analysis":kind,
                "files":{key:selected[key].meta.path for key in keys},
                "input_metadata":{key:selected[key].meta.attrs for key in keys},
                "cuts":{key:vars(selected[key].cuts) for key in keys},"rois":result["rois"]}
            panel=self.quantum_plot if kind=="quantum" else self.timeline_plot
            payload["figure_settings"]=panel.settings_dict()
            if kind=="quantum":
                payload.update(model=result["model"],efficiency_tolerance=result["eta_tolerance"],
                    bin_offsets=result["offsets"],resolution_ns=result["resolution_ns"],
                    conditioning="incident occupied windows",loss_method="Bernoulli unfolding",
                    complete_windows_only=True,shade_ns=[self.q_shade_min.value(),self.q_shade_max.value()])
            else:
                payload.update(bin_s=result["bin_s"],joined_boundary_s=result["join_s"],
                    visible_ports=[p + 1 for p in normalize_visible_ports(style=self.timeline_plot.style)],
                    concatenation="separate acquisitions; Object Out then Object In",flux_rescaling=False)
            return payload

        def export_quantum(self):
            if self.quantum_result is None or not self.quantum_plot.valid:
                return
            path=filedialog.asksaveasfilename(parent=self,title="Export probabilities",initialfile="ifm_single_photon.csv",
                                            defaultextension=".csv",filetypes=[("CSV","*.csv")])
            if not path:
                return
            try:
                result=self.quantum_result
                with open(path,"w",newline="",encoding="utf-8") as handle:
                    writer=csv.writer(handle)
                    writer.writerow(["integration_time_ns","p_incident_n1_given_occupied","p_incident_nge2_given_occupied",
                        "raw_p_n1","raw_p_nge2","approx_multi_lower","approx_multi_upper","conditional_multi_upper95",
                        "measured_multi_given_occupied","bounded_offsets"])
                    writer.writerows(zip(result["windows_s"]*1e9,result["single"],result["multi"],result["raw_single"],
                        result["raw_multi"],result["multi_lower"],result["multi_upper"],result["upper95"],
                        result["measured_multi"],result["bounded"]))
                with open(path+".settings.json","w",encoding="utf-8") as handle:
                    json.dump(self.provenance("quantum"),handle,indent=2)
                self.status.set("Probability table and analysis settings saved.")
            except Exception as exc:
                self.message(str(exc))

        def export_timelines(self):
            if self.timeline_result is None or not self.timeline_plot.valid:
                return
            path=filedialog.asksaveasfilename(parent=self,title="Export port counts",initialfile="ifm_port_counts.csv",
                                            defaultextension=".csv",filetypes=[("CSV","*.csv")])
            if not path:
                return
            try:
                result=self.timeline_result
                with open(path,"w",newline="",encoding="utf-8") as handle:
                    writer=csv.writer(handle)
                    writer.writerow(["measurement","port","original_start_s","original_end_s","joined_start_s",
                                     "joined_end_s","bin_width_s","counts","poisson_sigma"])
                    for key in ("out","in"):
                        edges=result[key+"_edges"]; counts=result[key+"_counts"]; selected=result[key]
                        shift=0 if key=="out" else result["join_s"]
                        label="Object Out" if key=="out" else "Object In"
                        for port in range(6):
                            for index,value in enumerate(counts[port]):
                                writer.writerow([label,port+1,selected.cuts.start_s+edges[index],
                                    selected.cuts.start_s+edges[index+1],shift+edges[index],shift+edges[index+1],
                                    edges[index+1]-edges[index],int(value),math.sqrt(value)])
                with open(path+".settings.json","w",encoding="utf-8") as handle:
                    json.dump(self.provenance("timeline"),handle,indent=2)
                self.status.set("Port count table and analysis settings saved.")
            except Exception as exc:
                self.message(str(exc))

    return AnalysisWindow


def fill_demo_window(window, paths, rois):
    window.rois={"out":list(rois),"in":list(rois)}
    for key,path in paths.items():
        meta=read_metadata(path)
        cuts=Cuts(meta.start_s,meta.end_s,window.energy_min.value(),window.energy_max.value())
        window.loaded_file((key,meta,cuts,window.engine.image(meta,cuts)))
    window.fill_roi_table(); window.refresh_overlays()
    out=window.engine.selection(window.datasets["out"],window.cuts("out"),tuple(rois))
    inside=window.engine.selection(window.datasets["in"],window.cuts("in"),tuple(rois))
    histograms=window.engine.quantum_histograms(out,1.5625,1.,24,4)
    result=corrected_quantum_result(histograms,loss_model()); result["rois"]=tuple(rois)
    window.completed_quantum(result)
    timelines=window.engine.timelines(out,inside,1.); timelines["rois"]=window.rois.copy()
    window.completed_timelines(timelines)
    efficiency=calculate_ifm_efficiency(out.counts,inside.counts,
        out.cuts.end_s-out.cuts.start_s,inside.cuts.end_s-inside.cuts.start_s,third_blade_model())
    efficiency.update(out=out,**{"in":inside},rois=window.rois.copy())
    window.completed_ifm(efficiency)
    window.title(APP_TITLE+" \u2014 SYNTHETIC DEMO DATA")
    window.status.set("Synthetic demonstration only. Load your parsed files for experimental results.")


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo",action="store_true",help="Open with synthetic example measurements.")
    parser.add_argument("--self-test",action="store_true",help="Check calculations and HDF5/figure exports without opening a GUI.")
    args=parser.parse_args()
    if args.self_test:
        import matplotlib
        matplotlib.use("Agg",force=True)
        numerical_self_test(); return
    try:
        Window=tkinter_window_class()
        window=Window()
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(f"GUI startup failed: {exc}\nCheck Tkinter with: python -m tkinter\n"
                         "Required packages: numpy matplotlib h5py") from exc
    demo_folder=None
    try:
        if args.demo:
            demo_folder=tempfile.TemporaryDirectory(prefix="ifm_synthetic_demo_")
            paths,rois=write_demo_files(demo_folder.name)
            fill_demo_window(window,paths,rois)
        window.mainloop()
    finally:
        if demo_folder is not None:
            demo_folder.cleanup()


if __name__=="__main__":
    main()
