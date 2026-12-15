# Implementation plan and gates

1. Inventory every definition, UI setting and dependency in the authoritative script. Record both protected checksums.
2. Run its Agg self-tests and generator. Freeze seeded counts, probabilities, output checksums and IFM results. Compare integer values exactly, same-stack floating results exactly where possible and independent calculations with explicit tolerances.
3. Separate core declarations, HDF5 streaming, ROI JSON and demo. Test malformed schemas, boundaries and independent array masks.
4. Extract kernels without algebra changes. Keep cache keys/capacities. Compare directly with reference and independent dense, analytic and simulation fixtures.
5. Move rendering and numerical exports out of widget handlers. Test with Agg, original self-tests adapted to new imports, CSV and JSON readers.
6. Use one cancellable Qt job at a time with immutable inputs and generation checks. Exercise progress, cancellation, exceptions and shutdown offscreen.
7. Build camera tab and shared/independent editor. Test actual Qt and Matplotlib event dispatch, including drawing.
8. Add occupancy, timeline and IFM tabs with retained settings, tables and derivations. Demo precomputes all views on the worker.
9. Run full synthetic integration suite, benchmark separate fresh processes with identical files, review memory, stale data and release dependencies.
10. Publish operator and developer guides, scientific limitations, parity and verification. Recheck hashes. Archive each milestone locally under .checkpoints, excluding generated caches and data.
