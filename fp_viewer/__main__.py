"""Launch with the rig interpreter: python -m fp_viewer [data folder or H5]."""
import argparse
import logging
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Offline WaveSurfer FP viewer")
    parser.add_argument("data", nargs="?", type=Path, help="Initial data folder or H5 file")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    (root / "logs").mkdir(exist_ok=True)
    logging.basicConfig(filename=root / "logs/fp_viewer.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")
    try:
        from PySide6 import QtWidgets, QtGui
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
    window = MainWindow(args.data)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
