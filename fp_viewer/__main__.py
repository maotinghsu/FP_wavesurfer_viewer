"""Launch with the rig interpreter: python -m fp_viewer [--mode preview|infusion|gonogo] [data folder, H5, or dataset JSON]."""
import argparse
import logging
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Offline WaveSurfer FP viewer")
    parser.add_argument("data", nargs="?", type=Path, help="Initial data folder, H5 file, or infusion dataset JSON")
    parser.add_argument(
        "--mode",
        choices=("preview", "infusion", "gonogo"),
        default="preview",
        help="Start in single-recording preview, infusion multi-comparison, or Go/NoGo multi-comparison mode",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    (root / "logs").mkdir(exist_ok=True)
    logging.basicConfig(filename=root / "logs/fp_viewer.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
        from .gui import MainWindow
    except ImportError as exc:
        print(f"Missing viewer dependency: {exc}\nUse the rig environment. Install SciPy with: python -m pip install --no-deps scipy==1.15.3", file=sys.stderr)
        return 1
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("FP Viewer")
    app.setOrganizationName("SippyLab")
    app.setFont(QtGui.QFont("Segoe UI", 10))

    def exception_hook(kind, value, tb):
        logging.error("Unhandled GUI exception", exc_info=(kind, value, tb))
        sys.__excepthook__(kind, value, tb)

    sys.excepthook = exception_hook
    window = MainWindow(
        args.data if args.mode == "preview" else None,
        auto_discover=(args.mode == "preview"),
        initial_mode=args.mode,
    )
    window.show()
    if args.mode == "infusion" and args.data is not None:
        target = Path(args.data)
        if target.is_file() and target.suffix.lower() == ".json":
            QtCore.QTimer.singleShot(0, lambda: window.load_multi_dataset(target))
        elif target.is_file() and target.suffix.lower() == ".h5":
            QtCore.QTimer.singleShot(0, lambda: window.add_multi_files([target]))
        elif target.is_dir():
            QtCore.QTimer.singleShot(0, lambda: window.scan_multi_folder(target))
    elif args.mode == "gonogo" and args.data is not None:
        target = Path(args.data)
        if target.is_file() and target.suffix.lower() == ".json":
            QtCore.QTimer.singleShot(0, lambda: window.load_gonogo_dataset(target))
        elif target.is_file() and target.suffix.lower() == ".h5":
            QtCore.QTimer.singleShot(0, lambda: window.add_gonogo_files([target]))
        elif target.is_dir():
            QtCore.QTimer.singleShot(0, lambda: window.scan_gonogo_folder(target))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
