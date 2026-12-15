"""Assemble the four workflows and precompute the seeded demonstration."""

from PyQt6.QtCore import QSignalBlocker
from core.session import Run, QuantumOptions, IFMOptions
from analysis.workflows import quantum, timeline, ifm
from data_io.demo import write_demo_files
from .main_window import MainWindow, read_images
from .tabs.camera import CameraTab
from .tabs.quantum import QuantumTab
from .tabs.timeline import TimelineTab
from .tabs.ifm import IFMTab


def prepare_demo(engine, folder, progress):
    paths, rois = write_demo_files(folder)
    files = read_images(engine, paths, (18.0, 30.0, True), progress)
    runs = {k: Run(meta, cuts, tuple(rois)) for k, (meta, cuts, _) in files.items()}
    results = dict(
        quantum=quantum(engine, runs["out"], QuantumOptions(), progress),
        timeline=timeline(engine, runs, 1.0, progress),
        ifm=ifm(engine, runs, IFMOptions(), progress),
    )
    return files, rois, results


class Studio(MainWindow):
    def __init__(self):
        super().__init__([CameraTab, QuantumTab, TimelineTab, IFMTab])

    def demo(self, folder):
        engine = self.engine
        self.start(lambda progress: prepare_demo(engine, folder, progress), self.show_demo)

    def show_demo(self, payload):
        files, rois, results = payload
        sample_cuts = next(iter(files.values()))[1]
        for w, v in zip(self.energy, (sample_cuts.energy_min, sample_cuts.energy_max)):
            with QSignalBlocker(w):
                w.setText(format(v, ".15g"))
        with QSignalBlocker(self.quality):
            self.quality.setChecked(sample_cuts.good_energy_only)
        self.loaded(files)
        self.tabs["camera"].set_rois({k: list(rois) for k in files}, True)
        for name, result in results.items():
            self.tabs[name].completed(result)
        self.status.setText(
            "Synthetic demonstration only. Load both experimental files and verify the ROIs before analysis."
        )
