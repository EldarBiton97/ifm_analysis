"""Reproducible Linux benchmarks. Each timed stack runs in a fresh process."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import h5py
import numpy as np

ROIS = tuple((i * 80, i * 80 + 48, 50, 100) for i in range(6))


def generate(path, n, seed, duration):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "x") as f:
        f.attrs.update(
            format_version="1.0",
            export_time_start_s=0.0,
            export_time_end_s=duration,
            synthetic_demo=True,
        )
        group = f.create_group("photons")
        for name, dtype in zip(
            ("x", "y", "toa_s", "energy_keV", "bad_energy_pixels"), ("u2", "u2", "f8", "f4", "u1")
        ):
            group.create_dataset(name, (n,), dtype=dtype, chunks=(min(n, 65536),))
        for start in range(0, n, 250000):
            stop = min(n, start + 250000)
            size = stop - start
            # One randomly jittered time per stratum, sorted across chunks.
            times = (np.arange(start, stop) + rng.random(size)) * (duration / n)
            x = rng.integers(0, 6, size) * 80 + rng.integers(0, 55, size)
            for col, values in [
                ("x", x),
                ("y", rng.integers(50, 100, size)),
                ("toa_s", times),
                ("energy_keV", rng.normal(26.5, 2, size)),
                ("bad_energy_pixels", rng.random(size) < 0.01),
            ]:
                group[col][start:stop] = values


def measure(version, folder):
    from matplotlib.figure import Figure  # identical Matplotlib import cost for peak RSS

    if version == "original":
        from ifm_parsed_analysis import AnalysisEngine, read_metadata, Cuts
    else:
        from analysis.engine import AnalysisEngine
        from data_io.hdf5_reader import read_metadata
        from core.models import Cuts
    e = AnalysisEngine()
    row = dict(version=version)

    def timed(name, fn, *args):
        start = time.perf_counter()
        value = fn(*args)
        row[name] = time.perf_counter() - start
        return value

    meta = timed("metadata", read_metadata, folder / "out.h5")
    cuts = Cuts(0.0, 100.0, 18.0, 30.0)
    image, n = timed("image", e.image, meta, cuts)
    selected = timed("selection", e.selection, meta, cuts, ROIS)

    # Counts are computed inside selection. Isolate the identical reduction separately.
    def count():
        return np.bincount(selected.ports, minlength=6)

    np.testing.assert_array_equal(timed("port_counts", count), selected.counts)

    def occupancy():
        return e.quantum_histograms(selected, 1.5625, 1.0, 24, 4)

    h = timed("occupancy", occupancy)
    inside = e.selection(read_metadata(folder / "in.h5"), Cuts(0.0, 80.0, 18.0, 30.0), ROIS)
    timeline = timed("timeline", e.timelines, selected, inside, 0.1)

    def warm():
        e.image(meta, cuts)
        e.selection(meta, cuts, ROIS)
        occupancy()
        e.timelines(selected, inside, 0.1)

    repeats = []
    for _ in range(15):
        timed("repeat", warm)
        repeats.append(row["repeat"])
    row["cached"] = float(np.median(repeats))
    del row["repeat"]
    row.update(
        events=meta.count,
        accepted=n,
        inside=int(selected.counts.sum()),
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    digest = hashlib.sha256()
    for a in [
        image,
        selected.counts,
        inside.counts,
        timeline["out_counts"],
        timeline["in_counts"],
        *(v["counts"] for offsets in h["histograms"] for v in offsets),
    ]:
        digest.update(a.tobytes())
    row["digest"] = digest.hexdigest()
    print(json.dumps(row), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child", nargs=2)
    p.add_argument("--sizes", type=int, nargs="+", default=[100000, 1000000, 10000000])
    args = p.parse_args()
    if args.child:
        measure(args.child[0], Path(args.child[1]))
        return
    for n in args.sizes:
        with tempfile.TemporaryDirectory(prefix="ifm_bench_") as folder:
            for k, seed, d in [("out", 931, 100.0), ("in", 932, 80.0)]:
                generate(Path(folder) / (k + ".h5"), n, seed, d)
            results = []
            for version in ("original", "studio", "studio", "original"):
                output = subprocess.check_output(
                    [sys.executable, "-m", "benchmarks.compare", "--child", version, folder],
                    text=True,
                )
                results.append(json.loads(output))
                print(output.strip(), flush=True)
            assert len({r["digest"] for r in results}) == 1


if __name__ == "__main__":
    main()
