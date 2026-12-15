# Delivery and verification report · IFM Analysis Studio 2.0.0

## Outcome and scope

The new entry point is `main.py`. The implementation uses the existing PyCharm ifm environment. PyQt6, its Qt6 runtime and sip were installed in that environment. The numerical modules are importable without a GUI. The supplied reference and the separate wedge script remain byte-identical to the starting checksums in [original.sha256](original.sha256). No version-control operation was used. No experimental HDF5 was requested, read, modified or verified.

The [audit](source_audit.md), [inventory](feature_inventory.md), [plan](implementation_plan.md), [developer guide](architecture.md), [checklist](feature_parity.md), [model reference](scientific_models.md), [scientific review](scientific_review.md) and [benchmarks](performance_benchmarks.md) accompany the [operator manual](../README.md). Ordinary stage archives live under `.checkpoints`.

## Executed checks

Run from the project root with the configured interpreter. The full test names and final results are in [test-run.txt](test-run.txt). The final suite ran 38 unittest methods in 7.182 s with zero failures, zero errors and no skipped methods. Some methods execute many parameter combinations or both original self-test groups.

| Command or exercise | Observed result |
|---|---|
| `python ifm_parsed_analysis.py --self-test` | Both groups passed before extraction and again at delivery. [Initial output](baseline-test.txt). |
| `python -m tests.baseline` | Ran the original seeded HDF5 generator, calculated the reference and saved [baseline.json](baseline.json). A repeat compared byte-for-byte equal with cmp. |
| `python main.py --self-test` | Both ported headless groups passed without calling the reference. |
| `QT_QPA_PLATFORM=offscreen python -m unittest discover -v` | 38 passed. Includes the reference-derived checks with imports and the chunk monkeypatch retargeted to the new modules. |
| Normal entry point invoked with a timed offscreen event loop | Opened with four empty tabs, explicitly drew each canvas, closed with exit code zero. |
| Temporary release copy without protected scripts, tests or benchmarks | Generated persistent demo files, imported IFM without Qt/Tk/Matplotlib, ran the demo entry point with a timed offscreen close, drew all canvases and verified no Tk or reference import. |
| README Python examples | Executed in a temporary folder with generated files. Reproduced the six Out counts and corrected efficiency below. |
| `python -m benchmarks.compare --sizes 100000 1000000 10000000 20000000` | Two successful four-size series, each with four processes per size. Every within-size numerical digest matched. |
| `python -m pip check` | No broken requirements. Matplotlib Qt binding query returned PyQt6. |
| `sha256sum -c docs/original.sha256` | Both protected scripts OK. |

During development the offscreen draw initially encountered a native font raster overflow with Qt loaded first. Importing Matplotlib's font extension before Qt resolved the minimal reproduction and the camera test. A preset round-trip initially rounded cell width by 3.6×10⁻⁷ inch. The implementation now retains physical size through resize events and the test passes. An initial profiling harness attempted to take a median of return values from a no-return callback. It was corrected to time the operations and the benchmark was rerun. The offscreen plugin emitted desktop portal and propagateSizeHints diagnostics. These did not prevent the checks from executing.

## Numerical evidence

No approved scientific calculation, physical constant, offset convention, estimator or correction has changed. All compared scientific outputs agree with the original at the tested inputs. This is finite regression evidence rather than a claim of equivalence over every possible file or floating-point platform.

The frozen reference uses seed 4711, both full eight-second intervals, 18–30 keV inclusive, quality on, shared demo ROIs, 24 widths × 4 phases, default loss models and 1 s timeline bins. For the reference and Studio it compares every field of the snapshot exactly on this stack except the intentional application name and version. The snapshot includes two image SHA-256 values, counts, complete timeline matrices, all per-width probability, uncertainty, bound and flag arrays, component transmissions and the numerical IFM payload.

| Quantity | Synthetic reference and Studio |
|---|---|
| File totals Out / In | 5031 / 3727 |
| Eligible counts Out / In | 5010 / 3706 |
| Six Out counts | 928, 25, 1141, 882, 839, 1195 |
| Six In counts | 930, 395, 1052, 476, 224, 629 |
| Occupancy net η | 0.8234047008874996 |
| Shortest-width multiple estimate, upper bound | 0, 0.0008816754563424413 |
| 1 ms inferred single, multiple | 0.6670852148740684, 0.33291478512593164 |
| I, B, B/T₃ | 370, 245, 265.22066005381254 |
| Before third blade correction | 0.6016260162601627 ± 0.046127217108850704 |
| With third blade correction | 0.5824747576199042 ± 0.046805783917521944 |

* Independent event fixtures check inclusive ties, finite-energy filtering, missing and flagged quality, outside events, known pixel locations, 4 × 4 area, partial sets, overlaps, empty ports, invalid metadata and timestamps, chunks and source changes. Reference comparison also includes restricted cuts, quality off, nonzero efficiency tolerance and three normalization modes.
* Integer and histogram comparisons are exact. Direct same-environment floating arrays compare exactly, with matching NaNs where appropriate. Independently derived non-Poisson thinning checks use 13 decimal places, covariance variance uses 14 places, allowing floating arithmetic roundoff. The preserved analytic Poisson-series comparison uses relative 10⁻⁹ and absolute 10⁻¹² to accommodate series truncation and small probabilities. The fixed-seed 150,000-draw standard deviation check uses 1.5% relative tolerance for sampling noise and first-order error propagation.
* Dense histograms and hand calculations exercise repeated timestamps, chunk-spanning runs, complete and partial windows and multiple phases. Ten billion empty bins are represented with a two-entry histogram. The Wilson equation, zero-success bound, identity loss and boundary behavior are checked separately. A legacy interpolation test compares fill vertices with different ignored upper inputs.
* Output checks read numerical values and settings, compare IFM CSV and substituted report byte-for-byte, check cancellation before replacing an export, and render Agg PDF, SVG and PNG. All 64 visibility subsets are checked at layout level with three arrangements. Representative subsets are rendered and checked for actual port titles.
* Offscreen Qt tests load synthetic files, draw real mouse rectangles, exercise shared and independent edits, fixed size, image reuse, cut invalidation, time-field precision, toolbar modes, subplot tool opening, scrollbars, preset reloading, custom axes and physical SVG dimensions. They visit all result views, change model, bin and exposure settings, run exports, confirm cache counters, process worker progress/errors, cancel and retry an in-progress occupancy scan, reject edits and changed disk sources, clean up workers and defer close. Screenshots of all four initial populated tabs were inspected during development.

## Limits and interpretation

The second series measured 676.584 MiB median peak process RSS at 20 million synthetic events per file in Studio versus 871.537 MiB in the reference. Occupancy was 5.454 versus 6.267 seconds. At one million per file Studio's second-series occupancy was slower (0.522 versus 0.474 seconds). See the full conditions and all phases in the benchmark report. The changes bound timeline temporary arrays and avoid redundant occupancy copies. They do not reduce time or count precision.

Native desktop dialogs, real mouse legend dragging, high-DPI devices, window-manager behavior, printer output and extended large-file GUI sessions were not manually validated. Offscreen tests exercise actual widgets and renderers but use temporary paths and substitute dialog selections for automated saving. Very large Matplotlib draws and figure exports can block while artists are rendered. Numerical exports run on the worker. Standard acquisition metadata should be JSON-compatible. Inputs must already be sorted, geometry remains fixed, signatures rely on size and mtime, and the application has no full-session restore. Unusual labels or restrictive dimensions may need manual adjustment.

Studio deliberately retains the automatic 0.99 shading behavior, 15-significant-digit metadata-to-control conversion and separate demo versus interactive beta input paths. The precision test demonstrates that a boundary photon at 8.000000000000002 s is included by the initial exact image and excluded when recalculating with the inherited field value of 8 s. The warning and tooltip expose this distinction. The new reader rejects malformed coordinate or quality arrays more explicitly. These changes and the UI redesign are documented in the parity checklist and scientific review. No experimental compatibility or validity of physical assumptions follows from these tests.

## Workstation handoff

Use `/mnt/data/eldar/conda_envs/ifm/bin/python main.py --demo`, then `/mnt/data/eldar/conda_envs/ifm/bin/python main.py` for a fresh session. Follow [first experimental use](../README.md#10-first-use-with-experimental-files). Compare file roles, timing, event counts, apertures, per-port timeline sums and physical parameters with independent records. Preserve the reference outputs and actual measured settings together. Review any change to acquisition-gap handling, boundary conventions, unequal blade transmission, detector acceptance, normalization, background or uncertainty before adopting a different estimator.
