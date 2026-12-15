"""Capture the fixed synthetic reference without importing the new application."""

import hashlib
import json
import tempfile


def capture(api):
    with tempfile.TemporaryDirectory() as folder:
        files, rois = api.write_demo_files(folder)
        engine = api.AnalysisEngine()
        cuts = api.Cuts(0.0, 8.0, 18.0, 30.0)
        snapshot, selections = {}, []
        for key, path in files.items():
            meta = api.read_metadata(path)
            image, n = engine.image(meta, cuts)
            s = engine.selection(meta, cuts, rois)
            selections.append(s)
            snapshot[key] = dict(
                total=meta.count,
                eligible=n,
                counts=s.counts.tolist(),
                outside=s.outside,
                image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            )
        out, inside = selections
        h = engine.quantum_histograms(out, 1.5625, 1.0, 24, 4)
        q = api.corrected_quantum_result(h, api.loss_model())
        t = engine.timelines(out, inside, 1.0)
        r = api.calculate_ifm_efficiency(
            out.counts, inside.counts, 8.0, 8.0, api.third_blade_model()
        )
        snapshot.update(
            quantum={k: v.tolist() for k, v in q.items() if hasattr(v, "tolist")},
            loss=q["model"],
            timeline={k: t[k].tolist() for k in ("out_counts", "in_counts")},
            ifm=api.ifm_export_payload(r),
        )
        return snapshot


if __name__ == "__main__":
    import ifm_parsed_analysis as original

    print(json.dumps(capture(original), indent=2, allow_nan=False))
