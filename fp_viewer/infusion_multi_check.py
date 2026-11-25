"""Read-only offscreen QA for the isolated Infusion Multi-Comparison mode on real recordings."""
from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
from pathlib import Path
import time

from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from fp_viewer.gui import MainWindow
from fp_viewer.infusion_multi import suggest_mouse_and_drug
from fp_viewer.reward_check import snapshot
from fp_viewer.settings import PROJECT_ROOT
from fp_viewer.visual_check import wait_for


def _setup_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setQuitOnLastWindowClosed(False)
    for font in ("segoeui.ttf", "segoeuib.ttf", "seguisym.ttf"):
        QtGui.QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font))
    app.setFont(QtGui.QFont("Segoe UI", 10))
    return app


def main():
    output = PROJECT_ROOT / "logs" / "qa" / "infusion_multi_20261124"
    output.mkdir(parents=True, exist_ok=True)
    app = _setup_app()

    ws_root = PROJECT_ROOT.parent / "Data" / "Wavesurfer"
    candidates = [
        ws_root / "MTH171" / "MTH171_Saline_FPOnly_0001.h5",
        ws_root / "MTH171" / "MTH171_Cocaine0125_FPOnly_0001.h5",
        ws_root / "MTH171" / "MTH171_Meth0100_FPOnly_0001.h5",
        ws_root / "MTH175" / "MTH175_Saline_FPOnly_0001.h5",
        ws_root / "MTH175" / "MTH175_Cocaine0125_FPOnly_0001.h5",
        ws_root / "MTH175" / "MTH175_Meth0100_FPOnly_0001.h5",
    ]
    sources = [p for p in candidates if p.exists()]
    if len(sources) < 2:
        raise FileNotFoundError(f"Expected multi-mouse infusion H5 files under {ws_root}, found {len(sources)}")

    before = snapshot(sources)
    settings_path = output / "qa_settings.json"
    settings_path.write_text("{}", encoding="utf-8")

    window = MainWindow(settings_path=settings_path, auto_discover=False, initial_mode="infusion")
    window.show()
    try:
        window.add_multi_files(sources)
        wait_for(lambda: window.job is None, timeout=60)
        mp = window.infusion_multi_panel
        assert mp.table.rowCount() == len(sources)

        mp.reference_drug.setCurrentIndex(mp.reference_drug.findData("Saline"))
        mp.smooth.setValue(10.0)

        t0 = time.perf_counter()
        mp.run_button.click()
        wait_for(lambda: window.job is None, timeout=180)
        cold_s = round(time.perf_counter() - t0, 4)
        assert mp.result is not None, mp.within_summary.text()

        # Warm cached refit with Linear model
        mp.model.setCurrentIndex(mp.model.findData("linear"))
        t1 = time.perf_counter()
        mp.run_button.click()
        wait_for(lambda: window.job is None, timeout=60)
        warm_linear_s = round(time.perf_counter() - t1, 4)
        assert mp.result is not None

        # Warm cached refit back to Double exp + offset
        mp.model.setCurrentIndex(mp.model.findData("exp2_offset"))
        t2 = time.perf_counter()
        mp.run_button.click()
        wait_for(lambda: window.job is None, timeout=120)
        warm_exp2_s = round(time.perf_counter() - t2, 4)
        assert mp.result is not None

        # Render Within-Mouse (Smoothed normal + compact, plus Before smoothing normal without refitting)
        mp.view_tabs.setCurrentIndex(0)
        mp.within_trace_mode.setCurrentIndex(mp.within_trace_mode.findData("smoothed"))
        for fname, (w, h) in (("within_normal.png", (1380, 940)), ("within_compact.png", (900, 700))):
            window.resize(w, h)
            QtTest.QTest.qWait(150)
            assert window.grab().save(str(output / fname))

        mp.within_trace_mode.setCurrentIndex(mp.within_trace_mode.findData("raw"))
        window.resize(1380, 940)
        QtTest.QTest.qWait(150)
        assert window.grab().save(str(output / "within_raw_normal.png"))
        mp.within_trace_mode.setCurrentIndex(mp.within_trace_mode.findData("smoothed"))

        # Render Across-Mice + Subtracted Across-Mice (normal + compact)
        mp.view_tabs.setCurrentIndex(1)
        mp.across_subtract_check.setChecked(False)
        window.resize(1380, 940)
        QtTest.QTest.qWait(150)
        assert window.grab().save(str(output / "across_normal.png"))

        window.resize(900, 700)
        QtTest.QTest.qWait(150)
        assert window.grab().save(str(output / "across_compact.png"))

        mp.across_subtract_check.setChecked(True)
        window.resize(1380, 940)
        QtTest.QTest.qWait(150)
        assert window.grab().save(str(output / "across_subtracted_normal.png"))

        # Export bundle
        mp.export_button.click()
        wait_for(lambda: window.job is None, timeout=120)
        status = window.status_label.text()
        assert status.startswith("Multi-comparison export saved: "), status
        exported = Path(status.split(": ", 1)[1])

        after = snapshot(sources)
        assert before == after, "Source H5 files changed!"

        report = {
            "files": [{"path": str(p), "suggested": suggest_mouse_and_drug(p)} for p in sources],
            "cold_exp2_s": cold_s,
            "warm_linear_s": warm_linear_s,
            "warm_exp2_s": warm_exp2_s,
            "mice": mp.result.mice,
            "drugs": mp.result.drugs,
            "warnings": mp.result.warnings,
            "export_dir": str(exported),
            "source_files_unchanged": True,
        }
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    main()
