"""IFM Analysis Studio · reconstructed photon statistics."""

import argparse
from pathlib import Path
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Precompute synthetic measurements in a temporary directory.",
    )
    mode.add_argument(
        "--write-demo",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="Write synthetic HDF5 and ROI files without opening Qt.",
    )
    mode.add_argument(
        "--self-test", action="store_true", help="Run the ported reference checks with Agg."
    )
    args = parser.parse_args()
    if args.write_demo:
        from data_io.demo import write_demo_files
        from data_io.roi_io import save_rois

        args.write_demo.mkdir(parents=True, exist_ok=False)
        paths, rois = write_demo_files(args.write_demo)
        save_rois(args.write_demo / "SYNTHETIC_rois.json", {k: list(rois) for k in paths}, True)
        print("Synthetic files written to", args.write_demo)
        return 0
    if args.self_test:
        from tests.test_original_checks import numerical_self_test

        numerical_self_test()
        return 0
    from ui.studio import Studio
    from PyQt6.QtWidgets import QApplication

    app = QApplication([])
    app.setApplicationName("IFM Analysis Studio")
    w = Studio()
    w.show()
    if args.demo:
        with tempfile.TemporaryDirectory(prefix="ifm_synthetic_") as directory:
            w.demo(directory)
            return app.exec()
    w.load_defaults()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
