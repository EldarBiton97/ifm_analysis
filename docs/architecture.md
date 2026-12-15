# Developer guide

## Ownership and dependencies

`main.py` selects normal, temporary demo, persistent fixture generation or the ported headless checks. The UI is imported only for interactive modes. Import the scientific module you need directly. There is no application singleton outside Qt's own event loop and no connection to detector reconstruction.

| Boundary | Responsibility | Dependencies |
|---|---|---|
| `core/models.py` | Geometry and limits, metadata identity, cuts, selection record, progress and ROI validation | Python and NumPy |
| `core/session.py` | Frozen per-run snapshots, quantum and IFM options, mutable dataset/region registry and revision | core models |
| `data_io/hdf5_reader.py` | Metadata normalization, bounds search, identity and streaming | core, h5py, NumPy |
| `data_io/demo.py`, `roi_io.py` | Synthetic files and interoperable aperture JSON | paths, JSON, h5py, core |
| `analysis/photon_selection.py` | Streaming count image and assignment | reader, core |
| `analysis/occupancy.py`, `loss_models.py`, `unfolding.py` | Complete-window counts, total detection probability and phase-wise inversion | core, NumPy, math |
| `analysis/timelines.py`, `ifm_efficiency.py` | Independent binning and two-port inference | core, NumPy, math |
| `analysis/engine.py` | Bounded per-instance caches and input checks | kernels and reader |
| `analysis/workflows.py` | Compose kernels with snapshots, return results including relevant inputs | engine, model functions, core |
| `plotting` | One renderer per output, dictionary defaults and common figure mechanics | Matplotlib, NumPy, core constants |
| `data_export` | CSV, metadata JSON and human-readable reports | result records, scalar normalization, standard library |
| `ui/studio.py` | Tab assembly and temporary demo workflow | UI and workflows |
| `ui/main_window.py`, `workers.py` | Header, revision management, file monitoring, QThread lifecycle | Python, PyQt6 and above layers |
| `ui/tabs` | Specialized controls, result views and display actions | shared Tab/ResultTab, widgets, PlotPanel, renderers |
| `ui/figure_settings.py`, `plot_panel.py`, `widgets.py` | Reusable forms, presets, reports, tables, scrolling and QtAgg | Qt, Matplotlib |
| `tests`, `benchmarks` | Reference, independent and integration tests, fresh-process timing | runnable project, protected reference in selected checks only |

## Data contracts

DatasetMeta and Cuts are frozen. A path is resolved before stat. Cuts carries absolute seconds, two energies in keV and the quality boolean. The streaming iterator yields float64 time plus the stored x and y arrays after selection. A Run requires a validated six-tuple of immutable ROI tuples. The interactive editor can temporarily contain None. It is validated before dispatch. The GUI captures all control values on the main thread. QuantumOptions and IFMOptions take physical beta values, with quantum tolerance as a fraction.

A Selection contains sorted float64 absolute seconds, zero-based int8 port IDs, six integer counts, eligible and outside totals, the input metadata, cuts and key. Keep these arrays read-only by convention. Returned dictionaries retain original names for comparison. Attaching provenance to a cached timeline uses a new shallow dictionary, leaving the recorded join unchanged. Changing a public array in place could corrupt subsequent reuse. Copy explicitly when doing exploratory transformations.

| Cache | Key | Maximum | Hit behavior |
|---|---|---:|---|
| images | meta.key, cuts | 4 | direct return |
| selections | meta.key, cuts, ROI tuple | 2 | promote to newest |
| quantum_cache | selection key, resolution_ns, largest_ms, points, offsets | 2 | direct return |
| timeline_cache | Out key, In key, bin_s | 2 | direct return |

Keys embed path, size and mtime_ns. Check source identity even on hits. An invalidated GUI result is disconnected from its view. Bounded entries remain eligible for a future matching request. An eviction may leave references through active results or derived caches. `read_passes` counts attempted image/selection scans on misses and `histogram_passes` counts completed width/phase passes. A cancelled miss is never published as a partial cached result. Already completed reusable work may remain. The engine is intended for serialized use.

## Event flow

1. An input edit increments Session.revision. An affected result tab clears the table, plot and report and disables export. An ROI edit keeps the camera image. Editing one run skips tabs that do not use it. Presentation switches redraw directly.
2. The caller constructs validated snapshots or file-path work. MainWindow.start captures the revision and delivery checks. Runner rejects simultaneous jobs. Worker closures use local records and the engine, with no access to live Qt widgets.
3. Job.run executes on a QThread. Its progress callback checks interruption on every call and limits status signals to roughly 12.5 per second. NumPy and h5py calls in progress are allowed to finish. Do not call terminate.
4. The thread's finished signal reaches Runner.finish on the owning GUI thread. It joins the finished worker, rejects cancellation and mismatched revisions, routes tracebacks to an error dialog or calls the receiver, releases callbacks and schedules deletion. The receiver checks input signatures again. Closing sets a deferred flag and requests cancellation. A periodic two-second timer checks committed file signatures.
5. The user can still change inputs during work. The global revision conservatively rejects any pending calculation after a scientific edit. This can discard a usable calculation after an unrelated edit. Cached products with compatible keys can be reused on retry. Render-only edits do not increment revision. Numerical export uses the already captured result and settings, with staged files and an interruption point before replacement. Once replacements begin the bundle cannot be rolled back by the job signal.
6. All Matplotlib artists and Qt objects are created and updated on the GUI thread. Dense displays, large figure export and drawing a large number of error bars can still occupy this thread. Native subplot updates are tracked on each Figure. Custom legend positions rely on Matplotlib's draggable legend location representation. Check these integrations when upgrading Matplotlib.

## Extension procedure

For a new analysis write a module in `analysis` and specify units and selection population in its docstring. Define test vectors independently, including degenerate cases, then call it through a small workflow accepting records. Add an engine entry only for a demonstrated expensive reusable pass, with every scientific dependency in its key and a documented limit. Keep plotting options out of that key.

For a result tab subclass `ResultTab`. Set kind, keys, figure_title, title and filename. Build controls with changed callbacks pointing to edited. Provide prepare returning a callable taking progress, details and render to display the result, and clear_details if additional widgets contain scientific values. Register in Studio's constructor. Add defaults and dimensions in plotting/styles and the plot-panel minimum-size mapping. Add an export branch and provenance fields. Cover controls, invalidation, stale delivery, cancellation, export and figure behavior in the offscreen suite. Extend the model reference and manual before publishing.

To adapt geometry, audit WIDTH and HEIGHT, demo fixtures, ROI geometry, help text, tests, aspect assumptions and metadata compatibility together. Geometry is fixed in this release. Changing detector material also requires a justified model change. The current calibration-free event interface does not establish physical equivalence of different detectors.

## Local recovery

Each `.checkpoints/stage-N.tar.gz` contains project work as of that stage. They deliberately exclude both original scripts, IDE configuration, environment packages, experimental data and bytecode. Inspect with `tar -tzf .checkpoints/stage-10.tar.gz`. Restore into a separate empty review folder to avoid overwriting newer work. The historical reference hashes live in `docs/original.sha256`. Neither checkpointing nor runtime uses source-control commands.
