"""Prove the entry point can run without either original local script."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase


class Standalone(TestCase):
    def test_release_copy(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as d:
            for folder in ("analysis", "core", "plotting", "ui", "data_export", "data_io"):
                shutil.copytree(
                    root / folder, Path(d) / folder, ignore=shutil.ignore_patterns("__pycache__")
                )
            shutil.copy(root / "main.py", d)
            env = dict(os.environ, PYTHONPATH="", QT_QPA_PLATFORM="offscreen")

            def execute(*args):
                p = subprocess.run(
                    [sys.executable, *args],
                    cwd=d,
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertNotIn("Traceback", p.stderr)

            execute("main.py", "--write-demo", "fixtures")
            self.assertEqual(len(list((Path(d) / "fixtures").glob("*.h5"))), 2)
            execute(
                "-c",
                """from analysis.ifm_efficiency import calculate_ifm_efficiency
import sys
assert not {'matplotlib','tkinter','PyQt6'} & sys.modules.keys()
""",
            )
            execute(
                "-c",
                """import sys
from ui.studio import Studio
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
from main import main
orig=QApplication.exec
def smoke():
    def finish():
        window=next(w for w in QApplication.topLevelWidgets() if isinstance(w,Studio))
        if window.runner.job is not None:
            QTimer.singleShot(25,finish)
            return
        if window.tabs['ifm'].result is None:
            QApplication.exit(5)
            return
        for tab in window.tabs.values():
            tab.panel.canvas.draw()
        window.close()
    QTimer.singleShot(25,finish)
    return orig()
QApplication.exec=staticmethod(smoke)
sys.argv=['main.py','--demo']
assert main()==0
assert 'ifm_parsed_analysis' not in sys.modules and 'tkinter' not in sys.modules
""",
            )
