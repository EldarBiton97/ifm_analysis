"""Conditional incident probabilities, statistical bands and efficiency envelope."""

import math
import numpy as np
from core.models import _notify


def unfold_histogram(histogram, eta: float) -> dict:
    """Invert measured C[m] with constant efficiency. Preserve signed estimates."""
    if not (0.5 < eta <= 1):
        raise ValueError("Bernoulli loss unfolding requires 0.5 < eta <= 1.")
    counts = np.asarray(histogram[1:], dtype=np.float64)
    occupied = float(counts.sum())
    if occupied == 0:
        return {
            "single": np.nan,
            "multi": np.nan,
            "raw_single": np.nan,
            "raw_multi": np.nan,
            "sigma": np.nan,
            "bounded": False,
        }
    m = np.arange(1, len(counts) + 1, dtype=np.int64)
    a = (eta - 1.0) / eta
    d = 1.0 - np.power(a, m)
    s = m * np.power(a, m - 1) / eta
    # Use exact equal weights for m=1, removing a source of roundoff error.
    d[0] = s[0] = 1.0 / eta
    denominator = float(counts @ d)
    raw_single = float(counts @ s) / denominator
    raw_multi = float(counts @ (d - s)) / denominator
    sigma = math.sqrt(max(0.0, float(counts @ ((s - raw_single * d) ** 2)))) / denominator
    single = float(np.clip(raw_single, 0.0, 1.0))
    return {
        "single": single,
        "multi": 1.0 - single,
        "raw_single": raw_single,
        "raw_multi": raw_multi,
        "sigma": sigma,
        "bounded": raw_single < -1e-12 or raw_single > 1.0 + 1e-12,
    }


def measured_upper_bound(histogram) -> float:
    """One-sided 95% upper limit for detected multiples among occupied bins."""
    occupied = int(np.sum(histogram[1:]))
    multiple = int(np.sum(histogram[2:]))
    if occupied == 0:
        return 1.0
    if multiple == 0:
        return float(-np.expm1(math.log(0.05) / occupied))
    # One-sided 95% Wilson upper limit; an approximation for independent bins.
    z = 1.6448536269514722
    fraction = multiple / occupied
    denominator = 1.0 + z * z / occupied
    center = (fraction + z * z / (2 * occupied)) / denominator
    half = (
        z
        / denominator
        * math.sqrt(fraction * (1 - fraction) / occupied + z * z / (4 * occupied**2))
    )
    return min(1.0, center + half)


def corrected_quantum_result(histograms, model, eta_tolerance=0.0, progress=None):
    """Average bounded and raw estimates separately. Offsets share photons."""
    eta = model["eta"]
    if eta_tolerance < 0 or eta - eta_tolerance <= 0.5 or eta + eta_tolerance > 1:
        raise ValueError(
            "Efficiency \u00b1 tolerance must remain in (0.5,1]. Tolerance is absolute."
        )
    grid = np.unique(np.linspace(eta - eta_tolerance, eta + eta_tolerance, 9))
    single, multi, lower, upper, raw_single, raw_multi, bound95, bounded = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    measured_multi = []
    for per_offset in histograms["histograms"]:
        _notify(
            progress, f"Unfolding multiplicities: {len(single)+1}/{len(histograms['histograms'])}"
        )
        central = [unfold_histogram(h["counts"], eta) for h in per_offset]
        s = float(np.nanmean([v["single"] for v in central]))
        m = float(np.nanmean([v["multi"] for v in central]))
        single.append(s)
        multi.append(m)
        raw_single.append(float(np.nanmean([v["raw_single"] for v in central])))
        raw_multi.append(float(np.nanmean([v["raw_multi"] for v in central])))
        bounded.append(sum(v["bounded"] for v in central))
        lows, highs = [], []
        for efficiency in grid:
            transformed = [unfold_histogram(h["counts"], float(efficiency)) for h in per_offset]
            estimate = float(np.nanmean([v["multi"] for v in transformed]))
            # Offsets are correlated. Do not divide variance by their count.
            sigma = math.sqrt(float(np.nanmean([v["sigma"] ** 2 for v in transformed])))
            lows.append(max(0.0, estimate - 1.96 * sigma))
            highs.append(min(1.0, estimate + 1.96 * sigma))
        lower.append(min(lows))
        upper.append(max(highs))
        # Maximum over offsets avoids declaring them independent observations.
        bound95.append(
            min(
                1.0,
                max(measured_upper_bound(h["counts"]) for h in per_offset)
                / (eta - eta_tolerance) ** 2,
            )
        )
        measured_multi.append(
            float(np.mean([h["counts"][2:].sum() / max(1, h["occupied"]) for h in per_offset]))
        )
    return {
        **histograms,
        "model": model,
        "eta_tolerance": eta_tolerance,
        "single": np.asarray(single),
        "multi": np.asarray(multi),
        "multi_lower": np.asarray(lower),
        "multi_upper": np.asarray(upper),
        "raw_single": np.asarray(raw_single),
        "raw_multi": np.asarray(raw_multi),
        "upper95": np.asarray(bound95),
        "bounded": np.asarray(bounded),
        "measured_multi": np.asarray(measured_multi),
    }
