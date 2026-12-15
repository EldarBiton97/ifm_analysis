"""Analysis entry points shared by the worker, demonstration and scripts."""

from core.session import Run, QuantumOptions, IFMOptions
from .engine import AnalysisEngine
from .ifm_efficiency import calculate_ifm_efficiency, third_blade_model
from .loss_models import loss_model
from .unfolding import corrected_quantum_result


def quantum(engine: AnalysisEngine, run: Run, options: QuantumOptions, progress=None):
    p = options
    model = loss_model(p.energy_keV, p.beta, p.blade_um, p.cdte_mm, p.other_transmission)
    selected = engine.selection(run.meta, run.cuts, run.rois, progress)
    measured = engine.quantum_histograms(
        selected, p.resolution_ns, p.largest_ms, p.points, p.offsets, progress
    )
    return dict(corrected_quantum_result(measured, model, p.tolerance, progress), rois=run.rois)


def selections(engine, runs, progress):
    return {k: engine.selection(r.meta, r.cuts, r.rois, progress) for k, r in runs.items()}


def timeline(engine: AnalysisEngine, runs: dict[str, Run], bin_s: float, progress=None):
    chosen = selections(engine, runs, progress)
    result = engine.timelines(chosen["out"], chosen["in"], bin_s, progress)
    return dict(result, rois={k: r.rois for k, r in runs.items()})


def ifm(engine: AnalysisEngine, runs: dict[str, Run], options: IFMOptions, progress=None):
    p = options
    model = third_blade_model(p.energy_keV, p.beta, p.thickness_mm, p.angle_deg)
    chosen = selections(engine, runs, progress)
    durations = {k: r.cuts.end_s - r.cuts.start_s for k, r in runs.items()}
    result = calculate_ifm_efficiency(
        chosen["out"].counts,
        chosen["in"].counts,
        durations["out"],
        durations["in"],
        model,
        p.dark,
        p.pair,
        p.normalization,
        p.manual_scale,
    )
    return dict(result, **chosen, rois={k: r.rois for k, r in runs.items()})
