# Parity checklist

The line-level baseline is in [feature_inventory.md](feature_inventory.md). A checked item denotes implemented behavior. Test scope is separately recorded in [verification.md](verification.md). There was no live Tk-versus-Qt visual comparison.

- [x] CLI normal, temporary demo and headless self-test. Additional persistent synthetic fixture command.
- [x] Parsed 1.x HDF5, metadata, binary search, quality switch, closed time/energy limits, independent full intervals, sorted-slice validation, million-row reads and source checks.
- [x] All four bounded caches with reference capacities, keys and counters. Qt job serialization, progress, interruption, exception details, deferred close. Revision and file checks added.
- [x] Count images, stacked axes, centered pixels, viridis log/linear, colorbars, aspect, selection subtitles, active outlines and labels, metadata and counts.
- [x] Six rows, selected port, left drag, manual integer bounds, independent/shared Out and In, partial and complete JSON, clear and overlap rejection. Optional fixed aperture.
- [x] Out union, geometric widths, offsets, complete-window carry, measured distribution, Bernoulli inversion, three equal blades, CdTe, other acceptance, tolerance, raw estimates, clipped display, bands, bounds and rate report.
- [x] Both curve styles including color chooser, line and marker widths/sizes, all markers, independent colors and reset. Moved to Figure settings → Curves, with line patterns added. Legacy shading high remains provenance-only.
- [x] Timeline full and partial bins, separate Out/In stairs, dashed join, √N, counts and rates, visibility per port, all/none, stack, automatic, vertical and custom positions. Visibility is in the sidebar and Arrange editor.
- [x] Dark and companion ports, three normalizations, distinct third-blade inputs, signed and suppressed results, warnings, covariance, measured counts/rates with totals and substituted report.
- [x] Navigation, fit, manually scrollable figures, per-cell sizing, margins and spaces via native Qt subplot tool or Dimensions, labels, caption, five font categories, editable table headings, draggable legend, toolbar legend selector, placement and reset. New optional numeric axes and JSON presets.
- [x] PDF, SVG, 300 dpi PNG, compatible CSVs, JSON provenance, IFM calculation text. Additional settings fields and synthetic figure marking.
- [x] Original checks preserved in the reference and ported into the suite. No runtime dependency on either protected script or upstream software.

## Intentional interface differences

Numeric entries accept scientific notation and validate on use instead of stepping through spinbox increments. Stale views are cleared. Updating one time interval leaves unrelated results usable. The global revision conservatively rejects a pending result on any scientific edit. Some duplicate Tk controls now have one location. Empty analysis views show an instruction until calculation. Summary reports live in subtabs. Default figure bottom margins and fit minima give more room to labels. Extreme typography or manual dimensions can still require manual adjustments. There is no separate Overview or session loader. Use camera summaries, ROI JSON, presets and the numerical sidecars. Detector dimensions remain the source constants.
