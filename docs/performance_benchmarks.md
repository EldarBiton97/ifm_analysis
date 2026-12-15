# Performance and memory · synthetic HDF5 only

Ubuntu 26.04.1 LTS, x86-64, AMD Ryzen 9 7900 (12 cores, 24 logical CPUs), approximately 122 GiB RAM. PyCharm ifm environment, CPython 3.11.18, NumPy 2.4.6, h5py 3.16.0 with HDF5 2.2.0, Matplotlib 3.11.2, PyQt6 6.12.1 installed. CPU execution, no GPU or JIT. Both measured processes import Matplotlib but omit Qt widgets. No attempt was made to fix processor frequency or exclude all other workstation activity.

## Protocol

Run from the project root in the configured environment.

~~~bash
python -m benchmarks.compare --sizes 100000 1000000 10000000 20000000 > /tmp/ifm-benchmark.jsonl
python -c 'from pathlib import Path; from benchmarks.report import report; report(Path("/tmp/ifm-benchmark.jsonl"))'
python -m benchmarks.report
~~~

The last command prints the two archived runs. JSON times are seconds. At each size a temporary directory under /tmp (tmpfs here) contains two files of N events **each**. The largest pair requires about 680 MB payload plus HDF5 overhead. Generator blocks contain at most 250,000 rows. Files use uncompressed chunks of 65,536 rows, uint16 coordinates, float64 seconds, float32 keV and uint8 quality. They are deleted after each size. Out/In seeds 931/932, spans 100/80 s, one uniform jitter per time stratum, six x origins 0,80,…,400 plus uniform integer 0–54, y uniform 50–99. Each ROI spans 48 × 50 pixels. Normal energies have mean 26.5 keV and SD 2 keV. About 1% are flagged. Timing is stratified for reproducible load, unrelated to any physical source model.

Each measurement uses fresh interpreter processes ordered reference, Studio, Studio, reference on the same files. Tables show medians of the two observations per stack. Input generation, imports and process startup are excluded from wall times. HDF5 initialization on first open is included. Files are warm in memory, so do not extrapolate to disk, network, compressed acquisitions or differently clustered arrivals. The first series preceded final schema diagnostics and formatting. The second uses the final reader and is the preferred estimate.

* Metadata times the first Out read_metadata (open, schema, attributes, sample, close). Image includes its own streamed full-span 18–30 keV quality-filtered read. Selection is a separate pass including masks, concatenation and six counts.
* Count isolates a repeat of the identical NumPy bincount on selected port IDs. It is already part of selection. Do not add it to the total. Occupancy is a first call to quantum_histograms with 24 widths from 1.5625 ns to 1 ms and four offsets, before loss correction.
* Join bins both selected arrays at 0.1 s, including edge creation. The separate In selection is outside this time. Warm is the median of 15 calls to the combined cached Out image, Out selection, measured occupancy and join per child. It excludes correction, UI, rendering and export.
* Peak is Linux getrusage(RUSAGE_SELF).ru_maxrss / 1024 in MiB after the passes. It includes interpreter and library overhead and retained arrays. It excludes the generator, tmpfs contents and GUI. JSON logs record each individual peak. A SHA-256 digest covers Out image, both port count arrays, both timeline count matrices and every measured multiplicity histogram. All four digests agreed within each size in each series.
## measurements

Events/file | Stack | Metadata ms | Image ms | Selection ms | Count ms | Occupancy s | Join ms | Warm µs | Peak MiB
---:|---|---:|---:|---:|---:|---:|---:|---:|---:
100,000 | original | 1.795 | 4.523 | 3.475 | 0.074 | 0.093 | 0.680 | 18.715 | 91.701
100,000 | studio | 1.835 | 4.417 | 3.328 | 0.070 | 0.084 | 0.513 | 18.831 | 89.898
1,000,000 | original | 4.688 | 16.006 | 24.344 | 0.831 | 0.480 | 5.123 | 18.921 | 150.812
1,000,000 | studio | 4.751 | 17.437 | 24.742 | 1.055 | 0.467 | 5.315 | 19.061 | 131.150
10,000,000 | original | 10.580 | 104.495 | 218.240 | 9.987 | 3.260 | 84.750 | 18.880 | 528.018
10,000,000 | studio | 10.864 | 105.493 | 217.123 | 9.916 | 2.731 | 49.968 | 18.795 | 394.404
20,000,000 | original | 9.575 | 194.611 | 437.263 | 21.291 | 6.327 | 165.541 | 18.665 | 903.447
20,000,000 | studio | 9.304 | 189.106 | 429.503 | 20.207 | 5.377 | 127.314 | 18.850 | 679.148

## measurements-final

Events/file | Stack | Metadata ms | Image ms | Selection ms | Count ms | Occupancy s | Join ms | Warm µs | Peak MiB
---:|---|---:|---:|---:|---:|---:|---:|---:|---:
100,000 | original | 1.990 | 4.855 | 3.859 | 0.079 | 0.106 | 0.673 | 21.766 | 90.729
100,000 | studio | 1.925 | 4.654 | 3.414 | 0.070 | 0.084 | 0.482 | 18.791 | 89.697
1,000,000 | original | 4.988 | 16.506 | 24.745 | 0.928 | 0.474 | 5.076 | 19.567 | 150.766
1,000,000 | studio | 5.149 | 17.660 | 25.119 | 1.330 | 0.522 | 5.363 | 18.775 | 131.816
10,000,000 | original | 10.458 | 102.034 | 218.738 | 9.906 | 3.261 | 86.102 | 19.066 | 521.639
10,000,000 | studio | 10.673 | 104.468 | 219.591 | 10.100 | 2.697 | 49.542 | 18.985 | 397.793
20,000,000 | original | 9.687 | 194.835 | 432.087 | 19.955 | 6.267 | 167.765 | 18.931 | 871.537
20,000,000 | studio | 10.112 | 195.951 | 431.757 | 19.839 | 5.454 | 101.226 | 18.830 | 676.584

## Interpretation

A preliminary million-event pass had occupancy near 0.5 s versus roughly 25 ms for selection. The implementations still perform the same sparse run counting, phase aggregation and integer reductions. Studio clips temporary indices in place, takes the first and last IDs directly instead of copying every run ID, reuses the selected float64 time array for zero-origin intervals, and accumulates the identical timeline encoding in bounded blocks. Each optimization preserves the numerical definitions. The 10M and 20M cases showed lower peak RSS and shorter occupancy and join times in both series. The small cases vary, including a slower Studio occupancy at 1M in series two. These are descriptive comparisons, with too few repetitions to infer a universal speedup.

Memory remains proportional to selected events and retained cache entries. Nonzero starts require a relative-seconds vector. Highly bunched events can increase the multiplicity vector length. The error-bar and vector-rendering costs of very fine timelines are outside these timings. Large raster export at 300 dpi can require hundreds of MiB. These benchmarks demonstrate synthetic scalability only.
