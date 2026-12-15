"""Application shell, acquisition cuts, job lifecycle and result invalidation."""

from pathlib import Path
from PyQt6.QtCore import Qt, QTimer, QSignalBlocker
from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QTabWidget,
    QFileDialog,
    QProgressBar,
    QLineEdit,
    QMessageBox,
)
from analysis.engine import AnalysisEngine
from core.models import APP_TITLE, Cuts, DEFAULT_ENERGY_RANGE, DEFAULT_FILES
from core.session import Session, Run
from data_io.hdf5_reader import read_metadata, check_source_current
from data_io.roi_io import default_rois
from .workers import Runner
from .widgets import button, Number, check, note


def read_images(engine, paths, energy, progress):
    result = {}
    for k, path in paths.items():
        progress(f"Reading Object {k.title()} metadata…")
        meta = read_metadata(path)
        cuts = Cuts(meta.start_s, meta.end_s, *energy)
        result[k] = (meta, cuts, engine.image(meta, cuts, progress))
    return result


class MainWindow(QMainWindow):
    def __init__(self, tab_types):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        available = self.screen().availableGeometry()
        self.resize(min(1420, available.width() - 30), min(910, available.height() - 60))
        rois, shared = default_rois()
        self.session = Session(rois=rois)
        self.default_shared_rois = shared
        self.engine = AnalysisEngine()
        self.runner = Runner(self)
        self.closing = False
        self.actions = []
        self.setCentralWidget(QWidget())
        box = QVBoxLayout(self.centralWidget())
        self.header(box)
        self.pages = QTabWidget()
        self.tabs = {}
        for tab in tab_types:
            page = tab(self)
            self.tabs[page.kind] = page
            self.pages.addTab(page, page.title)
        box.addWidget(self.pages, 1)
        row = QHBoxLayout()
        self.status = note("Load reconstructed Object Out and Object In HDF5 files.")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(170)
        self.progress.hide()
        self.cancel = button("Cancel", self.runner.cancel)
        self.cancel.setEnabled(False)
        row.addWidget(self.status, 1)
        row.addWidget(self.progress)
        row.addWidget(self.cancel)
        box.addLayout(row)
        self.runner.busy.connect(self.set_busy)
        self.runner.progress.connect(self.status.setText)
        self.runner.stopped.connect(self.status.setText)
        self.runner.failed.connect(self.error)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.monitor)
        self.timer.start(2000)
        self.setStyleSheet("""
            QGroupBox {font-weight:600; margin-top:10px; padding-top:10px}
            QGroupBox::title {subcontrol-origin:margin; left:8px}
            QPushButton {padding:4px 8px}
            QPushButton[primary="true"] {background:#076779;color:white;border-radius:4px;padding:7px}
            QPushButton[primary="true"]:disabled {background:#728a90}
            QTabBar::tab {padding:7px 13px}
            QLineEdit {padding:3px}
            QAbstractSpinBox QLineEdit {padding:2px 0px 2px 2px}
        """)

    def header(self, box):
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.files = {}
        self.times = {}
        for row, k in enumerate(("out", "in")):
            load = button("Load Object " + k.title() + "…", lambda key=k: self.browse(key))
            self.actions.append(load)
            grid.addWidget(load, row, 0)
            f = self.files[k] = QLineEdit()
            f.setReadOnly(True)
            f.setPlaceholderText("No file loaded")
            grid.addWidget(f, row, 1)
            grid.addWidget(QLabel("Start / end (s)"), row, 2)
            self.times[k] = []
            for col, (label, v) in enumerate([("Start", 0.0), ("End", 200.0)], 3):
                field = Number(
                    k.title() + " " + label,
                    v,
                    -1e9,
                    1e9,
                    changed=lambda key=k: self.invalidate(key),
                    step=1.0,
                )
                self.times[k].append(field)
                grid.addWidget(field, row, col)
            grid.addWidget(button("Full interval", lambda key=k: self.full_range(key)), row, 5)
        box.addLayout(grid)
        row = QHBoxLayout()
        row.addWidget(QLabel("Energy min / max (keV)"))
        self.energy = []
        for label, v in zip(("Minimum", "Maximum"), DEFAULT_ENERGY_RANGE):
            field = Number(
                label + " energy", v, -1000.0, 1000.0, changed=self.invalidate, step=0.5
            )
            self.energy.append(field)
            row.addWidget(field)
        row.addWidget(button("Full range", self.full_energy_range))
        self.quality = check("Exclude flagged energies", True, lambda _: self.invalidate())
        self.quality.setToolTip("Require bad_energy_pixels = 0 where that optional column exists.")
        row.addWidget(self.quality)
        self.banner = QLabel()
        self.banner.setStyleSheet("color:#b35f00;font-weight:bold")
        row.addWidget(self.banner)
        row.addStretch()
        box.addLayout(row)

    def energy_values(self):
        return (*(w.value() for w in self.energy), self.quality.isChecked())

    def cuts(self, k):
        if k not in self.session.datasets:
            raise ValueError(f"Load Object {k.title()} first.")
        cuts = Cuts(*(w.value() for w in self.times[k]), *self.energy_values())
        cuts.validate(self.session.datasets[k])
        return cuts

    def runs(self, keys):
        runs = {}
        for k in keys:
            cuts = self.cuts(k)
            runs[k] = Run(self.session.datasets[k], cuts, tuple(self.session.rois[k]))
        return runs

    @staticmethod
    def set_endpoint(widget, value):
        # Match NumberInput.set_value in the reference, including rounding.
        text = format(value, ".15g")
        widget.setText(text)
        rounded = float(text) != value
        widget.setToolTip(
            f"{widget.label} (s) · exported value {value!r}"
            + (" · field rounded to 15 significant digits" if rounded else "")
        )
        widget.setStyleSheet("border: 1px solid #b35f00" if rounded else "")

    def full_range(self, k):
        meta = self.session.datasets.get(k)
        if meta:
            for w, v in zip(self.times[k], (meta.start_s, meta.end_s)):
                self.set_endpoint(w, v)

    def full_energy_range(self):
        mins, maxs = [], []
        for meta in self.session.datasets.values():
            lo = meta.attrs.get("export_energy_min_keV")
            hi = meta.attrs.get("export_energy_max_keV")
            if lo is not None and hi is not None:
                mins.append(float(lo))
                maxs.append(float(hi))
        lo, hi = (min(mins), max(maxs)) if mins else DEFAULT_ENERGY_RANGE
        for w, v in zip(self.energy, (lo, hi)):
            w.setText(format(v, ".15g"))

    def invalidate(self, key=None, geometry=False, only=None):
        self.session.revision += 1
        for kind, page in self.tabs.items():
            if only and only != kind:
                continue
            if key and key not in page.keys:
                continue
            if geometry and kind == "camera":
                continue
            page.invalidate(key)
        self.status.setText("Inputs changed. Update the affected results.")

    def set_busy(self, busy):
        for b in self.actions:
            b.setEnabled(not busy)
        self.cancel.setEnabled(busy)
        self.progress.setVisible(busy)
        if self.closing and not busy:
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        if self.runner.job:
            event.ignore()
            self.closing = True
            self.runner.cancel()
        else:
            for page in self.tabs.values():
                if getattr(page.panel, "_settings_dialog", None) is not None:
                    page.panel._settings_dialog.close()
            self.timer.stop()
            event.accept()

    def error(self, details):
        self.status.setText("Operation failed. Check the inputs and retry.")
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Analysis error")
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setText((str(details).strip() or "Unknown error").splitlines()[-1])
        dialog.setDetailedText(str(details))
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def monitor(self):
        for k, m in list(self.session.datasets.items()):
            try:
                check_source_current(m)
            except (OSError, ValueError):
                del self.session.datasets[k]
                self.files[k].setText("Changed or missing — reload this file")
                self.invalidate(k)
                self.update_banner()
                self.status.setText(f"Object {k.title()} changed on disk. Load it again.")

    def check_sources(self, keys):
        for k in keys:
            if k in self.session.datasets:
                check_source_current(self.session.datasets[k])

    def start(self, work, receive, keys=()):
        revision = self.session.revision

        def accept(value):
            self.check_sources(keys)
            receive(value)

        self.runner.start(work, accept, lambda: revision == self.session.revision)
        self.status.setText("Working…")

    def browse(self, k):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open reconstructed photons", "", "HDF5 (*.h5 *.hdf5);;All files (*)"
        )
        if path:
            self.load({k: path})

    def load_defaults(self, paths=None):
        """Load default Object Out and Object In HDF5 files when available on disk."""
        candidates = DEFAULT_FILES if paths is None else paths
        existing = {k: str(p) for k, p in candidates.items() if p and Path(p).is_file()}
        if not existing:
            return False
        self.load(existing)
        return True

    def load(self, paths):
        try:
            energy = self.energy_values()
            engine = self.engine
            self.start(lambda progress: read_images(engine, paths, energy, progress), self.loaded)
        except Exception as e:
            self.error(e)

    def loaded(self, results):
        for m, _, _ in results.values():
            check_source_current(m)
        for k, (m, cuts, image) in results.items():
            self.session.datasets[k] = m
            self.files[k].setText(f"{Path(m.path).name}   ·   {m.count:,} photons")
            self.files[k].setToolTip(m.path)
            for w, v in zip(self.times[k], (m.start_s, m.end_s)):
                with QSignalBlocker(w):
                    self.set_endpoint(w, v)
            self.invalidate(k)
        self.update_banner()
        if "camera" in self.tabs:
            self.tabs["camera"].update_images({k: (c, im) for k, (_, c, im) in results.items()})
        self.status.setText("Loaded. Check the six port regions and selected intervals.")

    def update_banner(self):
        synthetic = any(
            m.attrs.get("synthetic_demo", False) for m in self.session.datasets.values()
        )
        self.banner.setText("SYNTHETIC DATA" if synthetic else "")
        self.setWindowTitle(APP_TITLE + (" — SYNTHETIC DATA" if synthetic else ""))
