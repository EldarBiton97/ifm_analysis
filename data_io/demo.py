"""Seeded synthetic measurements. Use a dedicated empty directory."""

from pathlib import Path
import h5py
import numpy as np


def write_demo_files(directory):
    """Generate clearly synthetic input for a quick GUI demonstration."""
    rng = np.random.default_rng(4711)
    rois = [
        (35, 85, 45, 100),
        (115, 165, 45, 100),
        (195, 245, 45, 100),
        (275, 325, 145, 200),
        (355, 405, 145, 200),
        (435, 485, 145, 200),
    ]
    rates_out = [120.0, 3.0, 140.0, 110.0, 100.0, 150.0]
    # A smaller port-5 rate supplies a positive paired-port deficit for the IFM demo.
    rates_in = [118.0, 48.0, 134.0, 62.0, 30.0, 75.0]
    paths = {}
    duration = 8.0
    for key, rates in (("out", rates_out), ("in", rates_in)):
        xs, ys, times, energies = [], [], [], []
        for roi, rate in zip(rois, rates):
            number = rng.poisson(rate * duration)
            x0, x1, y0, y1 = roi
            xs.append(rng.integers(x0 + 4, x1 - 4, number, dtype=np.uint16))
            ys.append(rng.integers(y0 + 4, y1 - 4, number, dtype=np.uint16))
            times.append(np.sort(rng.uniform(0, duration, number)))
            energies.append(rng.normal(26.5, 1.3, number))
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        t = np.concatenate(times)
        energy = np.concatenate(energies)
        order = np.argsort(t, kind="stable")
        path = str(Path(directory) / f"SYNTHETIC_object_{key}_parsed.h5")
        with h5py.File(path, "x") as handle:
            handle.attrs.update(
                format_name="IFM parsed photon events",
                format_version="1.0",
                dataset_label=f"SYNTHETIC Object {key}",
                export_time_start_s=0.0,
                export_time_end_s=duration,
                charge_sharing_window_ns=50.0,
                maximum_cluster_span_ns=100.0,
                synthetic_demo=True,
            )
            photons = handle.create_group("photons")
            for name, array in (
                ("x", x[order]),
                ("y", y[order]),
                ("toa_s", t[order]),
                ("energy_keV", energy[order].astype(np.float32)),
                ("bad_energy_pixels", np.zeros(len(t), dtype=np.uint16)),
            ):
                photons.create_dataset(name, data=array, compression="lzf")
        paths[key] = path
    return paths, rois
