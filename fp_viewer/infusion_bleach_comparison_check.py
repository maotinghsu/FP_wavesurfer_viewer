"""Offscreen verification of Drug vs. Sham bleaching comparison on real completed recordings."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import time
from pathlib import Path
from unittest.mock import patch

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


def _post_stats(analysis, array: np.ndarray, time_axis: np.ndarray, fit_end_rel: float) -> dict[str, float]:
    mask = (time_axis >= fit_end_rel) & np.isfinite(array)
    vals = array[mask]
    tail_n = max(1, int(round(60.0 * analysis.output_hz)))
    return {
        "post_mean_percent": float(np.mean(vals)) if len(vals) else float("nan"),
        "end_60s_mean_percent": float(np.mean(vals[-tail_n:])) if len(vals) else float("nan"),
    }


def main():
    output = PROJECT_ROOT / "logs" / "qa" / "infusion_bleach_comparison_20261123"
    output.mkdir(parents=True, exist_ok=True)
    app = _setup_app()

    drug_1hr = PROJECT_ROOT.parent / "Data" / "Wavesurfer" / "MTH171" / "MTH171_Cocaine0125_FPOnly_0001.h5"
    sham_1hr = PROJECT_ROOT.parent / "Data" / "Wavesurfer" / "MTH171" / "MTH171_Saline_FPOnly_0001.h5"
    cocaine_ex = PROJECT_ROOT / "Example" / "MTH171_4_0005.h5"
    cocaine_session = cocaine_ex.parent / "MTH171_FPOnly_Cocaine0125_2026-11-09T13-44-28"
    sources = [cocaine_ex, *(p for p in cocaine_session.iterdir() if p.is_file())]
    for path in (drug_1hr, sham_1hr):
        if path.exists():
            sources.append(path)
    before = snapshot(sources)

    report: dict = {"source_files_unchanged": False, "pair_1hr": None, "cocaine_camera_seek": None}

    if drug_1hr.exists() and sham_1hr.exists():
        print(f"Checking 1-hour Drug vs. Sham pair: {drug_1hr.name} vs {sham_1hr.name}", flush=True)
        pair_settings = output / "pair_settings.json"
        pair_settings.write_text("{}", encoding="utf-8")
        window = MainWindow(drug_1hr, settings_path=pair_settings, auto_discover=False)
        window.show()
        try:
            window.scan()
            wait_for(lambda: window.job is None)
            window.apply()
            wait_for(lambda: window.job is None, timeout=120)
            assert window.preview is not None, window.diagnostics.toPlainText()

            inf_panel = window.infusion_panel
            comp_panel = inf_panel.bleach_comparison
            window.plot_tabs.setCurrentWidget(inf_panel)
            with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(sham_1hr), "WaveSurfer (*.h5)")):
                inf_panel.browse.click()
            wait_for(lambda: window.job is None)
            assert inf_panel.sham is not None and inf_panel.sham.path == sham_1hr

            inf_panel.sub_tabs.setCurrentWidget(comp_panel)
            model_stats = {}
            for model in ("exp2_offset", "linear", "mean"):
                comp_panel.model.setCurrentIndex(comp_panel.model.findData(model))
                comp_panel.smooth.setValue(5.0 if model == "exp2_offset" else 0.0)
                t0 = time.perf_counter()
                comp_panel.apply_button.click()
                wait_for(lambda: window.job is None, timeout=120)
                elapsed = time.perf_counter() - t0
                res = comp_panel.result
                assert res is not None, comp_panel.summary.text()
                assert set(res.conditions) == {"drug", "sham"}
                assert res.time_axis_effective == "infusion"
                assert res.difference is not None
                drug_c, sham_c, diff = res.conditions["drug"], res.conditions["sham"], res.difference
                drug_rel = drug_c.time_s - drug_c.time_origin_s
                sham_rel = sham_c.time_s - sham_c.time_origin_s
                model_stats[model] = {
                    "elapsed_s": round(elapsed, 4),
                    "drug": _post_stats(drug_c, drug_c.dff, drug_rel, drug_c.fit_end_s - drug_c.time_origin_s),
                    "sham": _post_stats(sham_c, sham_c.dff, sham_rel, sham_c.fit_end_s - sham_c.time_origin_s),
                    "difference_post": _post_stats(drug_c, diff.dff_diff, diff.time_s, 0.0),
                    "metadata": res.metadata(),
                }
                if model != "exp2_offset":
                    assert elapsed < 10.0, f"Cached {model} refit too slow: {elapsed:.2f}s"

            # Re-run smoothed exp2_offset (now warm-cached) and enable Drug - Sham overlay.
            comp_panel.model.setCurrentIndex(comp_panel.model.findData("exp2_offset"))
            comp_panel.smooth.setValue(5.0)
            t_cached = time.perf_counter()
            comp_panel.apply_button.click()
            wait_for(lambda: window.job is None, timeout=60)
            cached_exp2_s = round(time.perf_counter() - t_cached, 4)
            assert comp_panel.result is not None
            assert cached_exp2_s < model_stats["exp2_offset"]["elapsed_s"], (
                f"Expected sham cache speedup: cold={model_stats['exp2_offset']['elapsed_s']}s, warm={cached_exp2_s}s"
            )

            comp_panel.show_difference.setChecked(True)
            assert len(comp_panel.diff_smooth_curve.xData) > 0

            # Normal and compact screenshots with Inspect fit = Drug, then Inspect fit = Both.
            for mode, fname, (width, height) in (
                ("drug", "bleach_comp_normal.png", (1380, 940)),
                ("drug", "bleach_comp_compact.png", (900, 700)),
                ("both", "bleach_comp_both_normal.png", (1380, 940)),
            ):
                comp_panel.inspect_box.setCurrentIndex(comp_panel.inspect_box.findData(mode))
                window.resize(width, height)
                QtTest.QTest.qWait(150)
                assert (window.width(), window.height()) == (width, height)
                assert comp_panel.apply_button.isVisible()
                assert comp_panel.corrected_plot.height() > 40 and comp_panel.fit_plot.height() > 40
                assert window.grab().save(str(output / fname))

            # Export complete comparison (CSV + PNG + metadata).
            window.export()
            wait_for(lambda: window.job is None, timeout=120)
            status = window.status_label.text()
            assert status.startswith("Export saved: "), status
            exported = Path(status.split(": ", 1)[1])
            for fname in (
                "infusion_bleach_comparison_drug.csv",
                "infusion_bleach_comparison_sham.csv",
                "infusion_bleach_comparison_difference.csv",
                "infusion_bleach_comparison_summary.png",
            ):
                assert (exported / fname).is_file(), fname
            meta = json.loads((exported / "metadata.json").read_text(encoding="utf-8"))
            assert meta["infusion_bleach_comparison"]["parameters"]["model"] == "exp2_offset"
            assert meta["infusion_bleach_comparison"]["parameters"]["show_difference"] is True

            # Verify Epoch comparison sub-tab renders cleanly at compact 900x700 using default exp2_offset.
            inf_panel.sub_tabs.setCurrentIndex(0)
            inf_panel.apply_button.click()
            wait_for(lambda: window.job is None, timeout=60)
            assert inf_panel.result is not None and set(inf_panel.result.conditions) == {"drug", "sham"}
            assert inf_panel.result.params.baseline_mode == "exp2_offset"
            window.resize(900, 700)
            QtTest.QTest.qWait(150)
            assert inf_panel.apply_button.isVisible() and inf_panel.events.isVisible()
            assert inf_panel.mean_plot.height() > 40 and inf_panel.fit_plot.height() > 40
            assert window.grab().save(str(output / "epoch_comp_compact.png"))

            # Verify cancellation during exp2_offset bleaching comparison.
            inf_panel.sub_tabs.setCurrentWidget(comp_panel)
            comp_panel.apply_button.click()
            assert window.job is not None
            window.cancel_button.click()
            wait_for(lambda: window.job is None, timeout=60)
            assert comp_panel.result is None and "cancelled" in comp_panel.summary.text().lower()

            report["pair_1hr"] = {
                "cold_exp2_offset_s": model_stats["exp2_offset"]["elapsed_s"],
                "warm_exp2_offset_s": cached_exp2_s,
                "models": model_stats,
                "export": str(exported),
            }
            print(
                f"1h Drug vs. Sham OK: cold={model_stats['exp2_offset']['elapsed_s']:.2f}s, "
                f"warm={cached_exp2_s:.2f}s, "
                f"Drug-Sham post mean ({model_stats['exp2_offset']['difference_post']['post_mean_percent']:+.2f}%). "
                f"Export: {exported}",
                flush=True,
            )
        finally:
            window.close()
            wait_for(lambda: not window.isVisible())
            window.deleteLater()
            app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)

    print(f"Checking dual-camera seek integration: {cocaine_ex.name}", flush=True)
    cam_settings = output / "cam_settings.json"
    cam_settings.write_text("{}", encoding="utf-8")
    window = MainWindow(cocaine_ex, settings_path=cam_settings, auto_discover=False)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None, timeout=90)
        assert window.preview is not None and window.preview.alignment.usable

        inf_panel = window.infusion_panel
        comp_panel = inf_panel.bleach_comparison
        window.plot_tabs.setCurrentWidget(inf_panel)
        inf_panel.sub_tabs.setCurrentWidget(comp_panel)
        comp_panel.apply_button.click()
        wait_for(lambda: window.job is None, timeout=60)
        res = comp_panel.result
        assert res is not None and abs(res.conditions["drug"].first_infusion_s - 65.9041) < 1e-3

        target_t = res.conditions["drug"].first_infusion_s + 5.0
        comp_panel.seek_requested.emit(target_t)
        wait_for(lambda: window.displayed_video_token == window.video_token)
        assert abs(window.current_time - target_t) < 1e-6
        assert abs(comp_panel.cursors[0].value() - 5.0) < 1e-6
        assert all(v.original is not None for v in window.video_panels.values())
        report["cocaine_camera_seek"] = res.metadata()
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)

    assert snapshot(sources) == before, "Original source files were modified!"
    report["source_files_unchanged"] = True
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Infusion bleaching comparison QA passed.", flush=True)


if __name__ == "__main__":
    main()
