"""Render the real viewer with example data for reproducible visual QA.

Uses an offscreen Qt window, real analysis and real OpenCV decoding. Does not
automate the user's desktop. Run: python -m fp_viewer.visual_check
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import time

from pathlib import Path
from PySide6 import QtWidgets, QtTest, QtGui

from .gui import MainWindow
from .settings import PROJECT_ROOT


def wait_for(predicate, timeout=30):
    end = time.monotonic() + timeout
    while not predicate() and time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        # Yield the Python GIL to numerical/export workers between UI updates.
        time.sleep(.01)
    if not predicate():
        raise RuntimeError("Visual QA timed out")


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # Offscreen Windows Qt does not enumerate system fonts automatically.
    for font in ("segoeui.ttf", "segoeuib.ttf", "seguisym.ttf"):
        QtGui.QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font))
    app.setFont(QtGui.QFont("Segoe UI", 10))
    output = PROJECT_ROOT / "logs" / "qa" / "event_bleaching_20261110" / "recordings"
    output.mkdir(parents=True, exist_ok=True)
    window = MainWindow(PROJECT_ROOT / "MTH171", settings_path=output / "qa_settings.json", auto_discover=False)
    window.show()
    findings = []
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        for index in (1, 2):
            window.recording_box.setCurrentIndex(index)
            window.apply()
            wait_for(lambda: window.job is None)
            if window.preview is None:
                raise RuntimeError(window.diagnostics.toPlainText())
            wait_for(lambda: all(p.original is not None for p in window.video_panels.values()))
            window.seek(100)
            wait_for(lambda: window.displayed_video_token == window.video_token)
            window.resize(1380, 940)
            QtTest.QTest.qWait(150)
            window.grab().save(str(output / f"recording_{index}_normal.png"))
            window.resize(900, 700)
            QtTest.QTest.qWait(150)
            window.grab().save(str(output / f"recording_{index}_compact.png"))
            window.toggle_play()
            QtTest.QTest.qWait(500)
            window.pause()
            assert window.current_time > 100.3
            window.seek(window.preview.raw.duration + 1)
            wait_for(lambda: window.displayed_video_token == window.video_token)
            assert all(p.original is None for p in window.video_panels.values())
            window.seek(120)
            wait_for(lambda: window.displayed_video_token == window.video_token)
            assert all(p.original is not None for p in window.video_panels.values())
            findings.append({"recording": window.preview.raw.recording.path.name,
                             "video_frames": [l.text() for l in window.frame_labels.values()],
                             "alignment": window.preview.alignment.metadata()})
        # Reapply a demodulation parameter and exercise the real GUI Export action.
        window.lowpass.setValue(8)
        window.apply()
        wait_for(lambda: window.job is None)
        assert window.preview.params.lowpass_hz == 8
        window.lowpass.setValue(10)
        window.apply()
        wait_for(lambda: window.job is None)
        window.export()
        wait_for(lambda: window.job is None)
        assert window.status_label.text().startswith("Export saved:"), window.status_label.text()
        findings.append({"export": window.status_label.text()})
        print(json.dumps(findings, indent=2))
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())


if __name__ == "__main__":
    main()
