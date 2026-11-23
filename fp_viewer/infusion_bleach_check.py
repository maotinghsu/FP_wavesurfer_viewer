"""Offscreen verification of the Infusion bleaching tab on real completed recordings."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtTest, QtWidgets

from .gui import MainWindow
from .reward_check import snapshot
from .settings import PROJECT_ROOT
from .visual_check import wait_for


def _setup_app():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setQuitOnLastWindowClosed(False)
    for font in ("segoeui.ttf", "segoeuib.ttf", "seguisym.ttf"):
        QtGui.QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font))
    app.setFont(QtGui.QFont("Segoe UI", 10))
    return app


def main():
    output = PROJECT_ROOT / "logs" / "qa" / "infusion_bleach_20261123"
    output.mkdir(parents=True, exist_ok=True)
    app = _setup_app()

    saline_h5 = PROJECT_ROOT.parent / "Data" / "Wavesurfer" / "MTH171" / "MTH171_Saline_FPOnly_0001.h5"
    cocaine_h5 = PROJECT_ROOT / "Example" / "MTH171_4_0005.h5"
    cocaine_session = cocaine_h5.parent / "MTH171_FPOnly_Cocaine0125_2026-11-09T13-44-28"
    sources = [cocaine_h5, *(p for p in cocaine_session.iterdir() if p.is_file())]
    if saline_h5.exists():
        sources.append(saline_h5)
    before = snapshot(sources)

    report = {"source_files_unchanged": False, "recordings": {}}

    if saline_h5.exists():
        print(f"Checking 1-hour saline sweep: {saline_h5.name}", flush=True)
        saline_settings = output / "saline_settings.json"
        saline_settings.write_text("{}", encoding="utf-8")
        window = MainWindow(saline_h5, settings_path=saline_settings, auto_discover=False)
        window.show()
        try:
            window.scan()
            wait_for(lambda: window.job is None)
            window.apply()
            wait_for(lambda: window.job is None, timeout=120)
            assert window.preview is not None, window.diagnostics.toPlainText()
            panel = window.bleach_panel
            window.plot_tabs.setCurrentWidget(panel)

            model_stats = {}
            for model in ("exp2_offset", "linear", "mean"):
                panel.model.setCurrentIndex(panel.model.findData(model))
                panel.smooth.setValue(5.0 if model == "exp2_offset" else 0.0)
                t0 = time.perf_counter()
                panel.apply_button.click()
                wait_for(lambda: window.job is None, timeout=60)
                elapsed = time.perf_counter() - t0
                res = panel.result
                assert res is not None, panel.summary.text()
                post = (res.time_s >= res.fit_end_s) & (res.time_s <= res.duration_s - res.edge_margin_s)
                post_dff = res.dff[post]
                model_stats[model] = {
                    "elapsed_s": round(elapsed, 4),
                    "fit_start_s": res.fit_start_s,
                    "fit_end_s": res.fit_end_s,
                    "fit_samples": res.fit_samples,
                    "fit_rmse": res.fit_rmse,
                    "fit_r2": res.fit_r2,
                    "post_dff_mean_percent": float(np.nanmean(post_dff)),
                    "end_60s_dff_mean_percent": float(np.nanmean(post_dff[-int(round(60 * res.output_hz)):])),
                    "metadata": res.metadata(),
                }
                assert elapsed < 5.0, f"{model} took too long: {elapsed:.2f}s"

            assert abs(model_stats["exp2_offset"]["post_dff_mean_percent"]) < 5.0

            # Render normal and compact screenshots using smoothed exp2_offset.
            panel.model.setCurrentIndex(panel.model.findData("exp2_offset"))
            panel.smooth.setValue(5.0)
            panel.apply_button.click()
            wait_for(lambda: window.job is None, timeout=60)
            assert len(panel.corrected_smooth_curve.yData) > 0

            for (width, height), label in (((1380, 940), "saline_normal"), ((900, 700), "saline_compact")):
                window.resize(width, height)
                QtTest.QTest.qWait(150)
                assert (window.width(), window.height()) == (width, height)
                assert panel.apply_button.isVisible()
                assert panel.fit_plot.height() > 40 and panel.corrected_plot.height() > 40
                assert window.grab().save(str(output / f"{label}.png"))

            window.export()
            wait_for(lambda: window.job is None, timeout=120)
            status = window.status_label.text()
            assert status.startswith("Export saved: "), status
            exported = Path(status.split(": ", 1)[1])
            assert (exported / "infusion_bleach_trace.csv").is_file()
            assert (exported / "infusion_bleach_summary.png").is_file()
            meta = json.loads((exported / "metadata.json").read_text(encoding="utf-8"))
            assert meta["infusion_bleach_analysis"]["parameters"]["model"] == "exp2_offset"
            report["recordings"]["saline_1hr"] = {"export": str(exported), "models": model_stats}
            print(
                f"Saline 1h OK: exp2_offset post mean={model_stats['exp2_offset']['post_dff_mean_percent']:+.2f}% "
                f"({model_stats['exp2_offset']['elapsed_s']*1000:.0f} ms), "
                f"mean post mean={model_stats['mean']['post_dff_mean_percent']:+.2f}%. Export: {exported}",
                flush=True,
            )
        finally:
            window.close()
            wait_for(lambda: not window.isVisible())
            window.deleteLater()
            app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)

    print(f"Checking cocaine + dual-camera sweep: {cocaine_h5.name}", flush=True)
    cocaine_settings = output / "cocaine_settings.json"
    cocaine_settings.write_text("{}", encoding="utf-8")
    window = MainWindow(cocaine_h5, settings_path=cocaine_settings, auto_discover=False)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None, timeout=90)
        assert window.preview is not None and window.preview.alignment.usable, window.diagnostics.toPlainText()
        panel = window.bleach_panel
        window.plot_tabs.setCurrentWidget(panel)
        panel.time_axis.setCurrentIndex(panel.time_axis.findData("infusion"))
        panel.smooth.setValue(2.0)
        panel.apply_button.click()
        wait_for(lambda: window.job is None, timeout=60)
        res = panel.result
        assert res is not None and abs(res.first_infusion_s - 65.9041) < 1e-3

        # Verify click-to-seek updates cursor and both camera panels.
        target_t = res.first_infusion_s + 5.0
        panel.seek_requested.emit(target_t)
        wait_for(lambda: window.displayed_video_token == window.video_token)
        assert abs(window.current_time - target_t) < 1e-6
        assert abs(panel.cursors[0].value() - 5.0) < 1e-6
        assert all(v.original is not None for v in window.video_panels.values())

        for (width, height), label in (((1380, 940), "cocaine_normal"), ((900, 700), "cocaine_compact")):
            window.resize(width, height)
            QtTest.QTest.qWait(150)
            assert panel.fit_plot.height() > 40 and panel.corrected_plot.height() > 40
            assert window.grab().save(str(output / f"{label}.png"))

        report["recordings"]["cocaine_example"] = res.metadata()
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)

    assert snapshot(sources) == before, "Original source files were modified!"
    report["source_files_unchanged"] = True
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Infusion bleaching QA passed.", flush=True)


if __name__ == "__main__":
    main()
