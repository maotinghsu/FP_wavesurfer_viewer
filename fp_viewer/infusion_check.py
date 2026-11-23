"""Offscreen verification of the supplied cocaine and saline recordings."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PySide6 import QtGui, QtTest, QtWidgets

from .gui import MainWindow
from .reward_check import snapshot
from .settings import PROJECT_ROOT
from .visual_check import wait_for


def main():
    drug = PROJECT_ROOT / "Example" / "MTH171_4_0005.h5"
    rig_data = PROJECT_ROOT.parent / "Data"
    sham = rig_data / "Wavesurfer" / "MTH171" / "MTH166_FP_2_0001.h5"
    sessions = (drug.parent / "MTH171_FPOnly_Cocaine0125_2026-11-09T13-44-28",
                rig_data / "Videos" / "MTH171" / "MTH171_FPOnly_Saline_2026-11-05T09-56-08")
    sources = [drug, sham, *(p for folder in sessions for p in folder.iterdir() if p.is_file())]
    original = snapshot(sources)
    output = PROJECT_ROOT / "logs" / "qa" / "event_bleaching_20261110"
    output.mkdir(parents=True, exist_ok=True)
    settings = output / "infusion_settings.json"
    settings.write_text("{}", encoding="utf-8")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    for font in ("segoeui.ttf", "segoeuib.ttf", "seguisym.ttf"):
        QtGui.QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font))
    app.setFont(QtGui.QFont("Segoe UI", 10))
    window = MainWindow(drug, settings_path=settings, auto_discover=False)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None, timeout=90)
        assert window.preview is not None, window.diagnostics.toPlainText()
        panel = window.infusion_panel
        panel.baseline_mode.setCurrentIndex(panel.baseline_mode.findData("linear"))
        window.plot_tabs.setCurrentWidget(panel)
        panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert list(panel.result.conditions) == ["drug"]
        with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(sham), "WaveSurfer (*.h5)")):
            panel.browse.click()
        wait_for(lambda: window.job is None)
        assert panel.sham.path == sham and panel.result is None
        panel.apply_button.click()
        assert window.job is not None
        window.cancel_button.click()
        wait_for(lambda: window.job is None, timeout=90)
        assert panel.result is None and "cancelled" in panel.summary.text()
        panel.apply_button.click()
        wait_for(lambda: window.job is None, timeout=90)
        result = panel.result
        assert result is not None, panel.summary.text()
        for (key, expected, onsets) in (
            ("drug", 3, [65.9041, 417.2650, 771.9742]),
            ("sham", 5, [79.1772, 425.1485, 775.2869, 1112.5494, 1445.8026]),
        ):
            condition = result.conditions[key]
            assert len(condition.events) == expected == len(condition.dff.numbers), condition.events
            assert np.allclose([r["onset_s"] for r in condition.events], onsets, atol=1e-4, rtol=0)
            for row, trace in zip(condition.events, condition.dff.trials):
                source = condition.source.fp
                relative = source.time_s - row["onset_s"]
                pre = (relative >= -60) & (relative < 0)
                slope, intercept = np.polyfit(relative[pre], source.envelope[pre], 1)
                f0 = intercept + slope * result.time_s
                values = np.interp(result.time_s, relative, source.envelope)
                assert np.allclose(trace, 100 * (values - f0) / f0)
        for (width, height), label, selected in (((1380, 940), "normal", 0), ((900, 700), "compact", 3)):
            window.resize(width, height)
            panel.events.setCurrentIndex(selected)
            QtTest.QTest.qWait(150)
            assert (window.width(), window.height()) == (width, height)
            assert panel.apply_button.isVisible() and panel.events.isVisible()
            assert len(panel.envelope.xData) and np.all(np.isfinite(panel.f0.yData))
            assert panel.mean_plot.height() > 40 and panel.fit_plot.height() > 40
            assert window.grab().save(str(output / f"infusion_{label}.png"))
        window.export()
        wait_for(lambda: window.job is None, timeout=90)
        status = window.status_label.text()
        assert status.startswith("Export saved: "), status
        exported = Path(status.split(": ", 1)[1])
        means = np.genfromtxt(exported / "infusion_average.csv", delimiter=",", names=True)
        for key, condition in result.conditions.items():
            assert np.all(means[f"{key}_n_events"] == len(condition.events))
            assert np.allclose(means[f"{key}_mean_dff_percent"], condition.dff.mean)
            assert np.allclose(means[f"{key}_sem_dff_percent"], condition.dff.sem)
        with (exported / "infusion_events.csv").open(newline="", encoding="utf-8") as stream:
            assert len(list(csv.DictReader(stream))) == 8
        metadata = json.loads((exported / "metadata.json").read_text(encoding="utf-8"))
        assert metadata["infusion_analysis"]["conditions"]["sham"]["source_h5"] == str(sham)
        envelope = np.genfromtxt(exported / "infusion_sham_envelope.csv", delimiter=",", names=True)
        assert np.allclose(envelope["envelope"], result.conditions["sham"].source.fp.envelope)
        panel.clear_sham.click()
        assert panel.result is None and panel.events.count() == 0
        assert snapshot(sources) == original
        report = {"export": str(exported), "source_files_unchanged": True, **result.metadata()}
        (output / "infusion_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Verified 3 drug and 5 sham events. Export: {exported}")
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())


if __name__ == "__main__":
    main()
