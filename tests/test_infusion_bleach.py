import json
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from fp_viewer.data import RawRecording, Recording, SessionData, Sweep, inspect_h5
from fp_viewer.infusions import InfusionParameters, InfusionSweep, ShamSweepCache, compare_infusions
from fp_viewer.infusion_bleach import (
    InfusionBleachComparisonParameters,
    InfusionBleachParameters,
    _interp_masked,
    analyze_infusion_bleach,
    compare_infusion_bleach,
    evaluate_bleach_curve,
    smooth_trace,
)
from fp_viewer.pipeline import Pipeline, Preview
from fp_viewer.processing import Cancelled, Parameters, Processed
from fp_viewer.settings import load_infusion_bleach_comparison_settings, load_infusion_bleach_settings
from fp_viewer.sync import Alignment
from fp_viewer.gui import MainWindow
from test_gui import wait_for


def _synthetic_preview(times, envelope, syringe_intervals, output_hz=10.0, edge_margin_s=0.3,
                       green_envelope=None, duration=None):
    dur = float(duration if duration is not None else len(times) / output_hz)
    rec = Recording(
        path=Path("synthetic.h5"),
        fs=20000.0,
        names=["Cell", "LFP", "Harp", "Syringe", "FP_Red", "FP_Green"],
        units=["mV", "mV", "V", "V", "V", "V"],
        active=[0, 1, 2, 3, 4, 5],
        clock=None,
        sweeps=[Sweep("sweep_0001", int(round(dur * 20000.0)), 0.0, True)],
    )
    params = Parameters(green_enabled=green_envelope is not None)
    raw = RawRecording(
        recording=rec,
        sweep=rec.sweeps[0],
        fp=np.empty(0),
        alignment_intervals=np.empty((0, 2)),
        alignment_rises=np.empty(0),
        syringe_intervals=np.asarray(syringe_intervals, dtype=float).reshape(-1, 2),
        params=params,
        warnings=[],
        green_fp=np.empty(0) if green_envelope is not None else None,
    )
    proc = Processed(np.asarray(times, dtype=float), np.asarray(envelope, dtype=float), output_hz, edge_margin_s)
    green_proc = (Processed(np.asarray(times, dtype=float), np.asarray(green_envelope, dtype=float), output_hz, edge_margin_s)
                  if green_envelope is not None else None)
    return Preview(raw, SessionData(None), proc, params, Alignment("none", 0.0, 1.0, False, "none"), green_proc)


def test_bleach_models_recover_parameters_and_preserve_response():
    rate, duration, onset = 10.0, 3000.0, 900.0
    times = np.arange(int(duration * rate)) / rate
    t0 = 0.3
    u = times - t0
    response = np.where((times >= 950.0) & (times <= 1800.0), 0.12, 0.0)

    # 1. Double exp + offset recovers both components in canonical tau1 <= tau2 order and preserves response.
    f0_double = 0.3 * np.exp(-u / 40.0) + 0.5 * np.exp(-u / 500.0) + 1.0
    prev_double = _synthetic_preview(
        times, f0_double * (1.0 + response), [[onset, onset + 3.0]],
        output_hz=rate, edge_margin_s=t0, duration=duration,
    )
    res2 = analyze_infusion_bleach(prev_double, InfusionBleachParameters())
    assert res2.params.model == "exp2_offset"
    assert res2.fit_start_s == pytest.approx(t0)
    assert res2.fit_end_s == pytest.approx(onset)
    assert res2.fit_params["tau1_s"] <= res2.fit_params["tau2_s"]
    assert res2.fit_params["A1"] == pytest.approx(0.3, rel=2e-2)
    assert res2.fit_params["tau1_s"] == pytest.approx(40.0, rel=5e-2)
    assert res2.fit_params["A2"] == pytest.approx(0.5, rel=2e-2)
    assert res2.fit_params["tau2_s"] == pytest.approx(500.0, rel=2e-2)
    assert res2.fit_params["C"] == pytest.approx(1.0, rel=1e-2)
    assert res2.fit_rmse < 1e-4
    assert res2.fit_r2 > 0.99999
    assert np.allclose(res2.dff[(times >= t0) & (times < onset)], 0.0, atol=0.05)
    assert np.allclose(res2.dff[(times >= 950.0) & (times <= 1800.0)], 12.0, atol=0.05)
    assert np.allclose(res2.dff[(times > 1800.0) & (times <= duration - t0)], 0.0, atol=0.05)

    # 2. Standard OLS linear fit recovers exact intercept and slope and masks extrapolation <= 0.
    f0_lin = 3.0 - 0.0005 * u
    prev_lin = _synthetic_preview(
        times, f0_lin * (1.0 + response), [[onset, onset + 3.0]],
        output_hz=rate, edge_margin_s=t0, duration=duration,
    )
    res_lin = analyze_infusion_bleach(prev_lin, InfusionBleachParameters(model="linear"))
    assert res_lin.fit_params["intercept"] == pytest.approx(3.0, rel=1e-6)
    assert res_lin.fit_params["slope_per_s"] == pytest.approx(-0.0005, rel=1e-6)
    assert res_lin.fit_rmse < 1e-10
    assert np.allclose(res_lin.dff[(times >= 950.0) & (times <= 1800.0)], 12.0, atol=1e-4)

    # Steep downward OLS linear fit masks extrapolated F0 <= 0 cleanly with warning.
    steep_times = np.arange(int(200.0 * rate)) / rate
    steep_f0 = 2.0 - 0.02 * (steep_times - t0)
    prev_steep = _synthetic_preview(steep_times, np.maximum(steep_f0, 0.2), [[60.0, 63.0]],
                                    output_hz=rate, edge_margin_s=t0, duration=200.0)
    res_steep = analyze_infusion_bleach(prev_steep, InfusionBleachParameters(model="linear"))
    assert np.all(np.isnan(res_steep.dff[steep_times > 105.0]))
    assert any("near-zero or overflowed" in w for w in res_steep.warnings)

    # 3. Constant baseline mean recovers exact mean on linear drift and exact response on flat baseline.
    res_mean = analyze_infusion_bleach(prev_lin, InfusionBleachParameters(model="mean"))
    expected_mean = float(np.mean(f0_lin[(times >= t0) & (times < onset)]))
    assert res_mean.fit_params["mean"] == pytest.approx(expected_mean, rel=1e-9)
    assert np.all(res_mean.predicted_f0 == pytest.approx(expected_mean))
    valid_mean = np.isfinite(res_mean.dff)
    assert np.any(valid_mean)
    assert np.allclose(res_mean.dff[valid_mean], 100.0 * (res_mean.envelope[valid_mean] - expected_mean) / expected_mean, atol=1e-9)

    prev_flat = _synthetic_preview(
        times, 2.5 * (1.0 + response), [[onset, onset + 3.0]],
        output_hz=rate, edge_margin_s=t0, duration=duration,
    )
    res_flat = analyze_infusion_bleach(prev_flat, InfusionBleachParameters(model="mean"))
    assert res_flat.fit_params["mean"] == pytest.approx(2.5, rel=1e-9)
    assert np.allclose(res_flat.dff[(times >= t0) & (times < onset)], 0.0, atol=1e-9)
    assert np.allclose(res_flat.dff[(times >= 950.0) & (times <= 1800.0)], 12.0, atol=1e-9)


def test_edge_cases_validation_smoothing_and_cancellation():
    rate, duration, onset = 10.0, 200.0, 60.0
    times = np.arange(int(duration * rate)) / rate

    # Flat baseline across all three models: zero-variance Z exclusion and JSON-safe metadata.
    flat = _synthetic_preview(times, np.full_like(times, 2.5), [[onset, onset + 3.0]], output_hz=rate, edge_margin_s=0.3)
    for model in ("exp2_offset", "linear", "mean"):
        res = analyze_infusion_bleach(flat, InfusionBleachParameters(model=model, signal="z"))
        assert res.z_status == "zero_baseline_variance"
        assert np.all(np.isnan(res.z_score))
        assert np.allclose(res.dff[times >= 0.3], 0.0, atol=1e-9)
        encoded = json.dumps(res.metadata(), allow_nan=False)
        assert "Infinity" not in encoded and "NaN" not in encoded

    # Legacy single-exp keys are rejected by infusion parameter validation and evaluate_bleach_curve.
    for old_model in ("exp1_offset", "exp1", "bleach", "unknown"):
        with pytest.raises(ValueError, match="Unknown bleaching model"):
            InfusionBleachParameters(model=old_model).validate()
        with pytest.raises(ValueError, match="Unknown bleaching model"):
            InfusionBleachComparisonParameters(model=old_model).validate()
        with pytest.raises(ValueError, match="Unknown bleaching model"):
            evaluate_bleach_curve(old_model, {}, times, 0.0)

    # Upward-drifting baseline: exp2_offset clamps non-increasing, while standard OLS linear follows slope.
    rising = _synthetic_preview(times, 2.0 + 0.002 * times, [[onset, onset + 3.0]], output_hz=rate, edge_margin_s=0.3)
    res_up_exp = analyze_infusion_bleach(rising, InfusionBleachParameters(model="exp2_offset"))
    assert res_up_exp.fit_params["k1_per_s"] == 0.0 and res_up_exp.fit_params["k2_per_s"] == 0.0
    assert np.isinf(res_up_exp.fit_params["tau1_s"])
    assert res_up_exp.dff[-1] > 0.0
    res_up_lin = analyze_infusion_bleach(rising, InfusionBleachParameters(model="linear"))
    assert res_up_lin.fit_params["slope_per_s"] == pytest.approx(0.002, rel=1e-6)
    assert np.allclose(res_up_lin.dff[times >= 0.3], 0.0, atol=1e-7)

    # Missing syringe pulses: auto fails, manual succeeds and infusion time_axis falls back with warning.
    no_syringe = _synthetic_preview(times, 1.5 * np.exp(-times / 120.0) + 0.5, [], output_hz=rate, edge_margin_s=0.3)
    with pytest.raises(ValueError, match="No usable syringe"):
        analyze_infusion_bleach(no_syringe, InfusionBleachParameters(baseline_window="auto_pre_infusion"))
    res_manual = analyze_infusion_bleach(
        no_syringe,
        InfusionBleachParameters(baseline_window="manual", baseline_start_s=0.0, baseline_end_s=50.0, time_axis="infusion"),
    )
    assert res_manual.fit_start_s == pytest.approx(0.3)
    assert res_manual.time_origin_s == 0.0
    assert any("Clamped manual baseline" in w for w in res_manual.warnings)
    assert any("sweep time" in w for w in res_manual.warnings)

    # Green disabled error, nonfinite baseline error, insufficient samples error.
    with pytest.raises(ValueError, match="Process green FP"):
        analyze_infusion_bleach(flat, InfusionBleachParameters(fp_color="green"))
    bad_env = np.full_like(times, 2.0)
    bad_env[100] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        analyze_infusion_bleach(
            _synthetic_preview(times, bad_env, [[onset, onset + 3.0]], output_hz=rate),
            InfusionBleachParameters(),
        )
    with pytest.raises(ValueError, match="Need at least"):
        analyze_infusion_bleach(
            flat,
            InfusionBleachParameters(model="exp2_offset", baseline_window="manual", baseline_start_s=1.0, baseline_end_s=1.5),
        )

    # Zero-phase centered smoothing preserves symmetry and NaNs without changing fit.
    sym = np.exp(-((np.arange(101) - 50.0) ** 2) / 18.0)
    sym[10] = np.nan
    smoothed = smooth_trace(sym, output_hz=10.0, smooth_s=0.5)
    assert np.isnan(smoothed[10])
    assert np.argmax(np.nan_to_num(smoothed, nan=-1.0)) == 50
    assert smoothed[44] == pytest.approx(smoothed[56])

    res_unsmoothed = analyze_infusion_bleach(rising, InfusionBleachParameters(smooth_s=0.0))
    res_smoothed = analyze_infusion_bleach(rising, InfusionBleachParameters(smooth_s=5.0))
    assert res_unsmoothed.fit_params == res_smoothed.fit_params
    assert np.array_equal(res_unsmoothed.predicted_f0, res_smoothed.predicted_f0)
    assert res_smoothed.smoothed_dff is not None

    # Cancellation raises Cancelled.
    with pytest.raises(Cancelled):
        analyze_infusion_bleach(flat, InfusionBleachParameters(), cancel=lambda: True)

    # Evaluate helper rejects unknown model.
    with pytest.raises(ValueError, match="Unknown bleaching model"):
        evaluate_bleach_curve("unknown", {}, times, 0.0)


def test_infusion_bleach_tab_gui_export_and_seek(app, example, tmp_path, monkeypatch):
    h5, _, _, _ = example
    before_stamp = (h5.stat().st_size, h5.stat().st_mtime_ns)
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    settings_path = tmp_path / "settings.json"
    window = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    try:
        window.show()
        assert window.plot_tabs.tabText(7) == "Infusion bleaching"
        assert window.plot_tabs.indexOf(window.bleach_panel) == 7

        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)
        assert window.preview is not None

        panel = window.bleach_panel
        assert [panel.model.itemData(i) for i in range(panel.model.count())] == ["exp2_offset", "linear", "mean"]
        assert panel.model.currentData() == "exp2_offset"
        # Non-infusion tabs retain their existing baseline modes.
        assert [window.reward_panel.baseline_mode.itemData(i)
                for i in range(window.reward_panel.baseline_mode.count())] == ["linear", "mean", "bleach"]
        assert [window.tone_panel.baseline_mode.itemData(i)
                for i in range(window.tone_panel.baseline_mode.count())] == ["linear", "mean", "bleach"]

        window.plot_tabs.setCurrentWidget(panel)
        assert panel.isVisible()
        assert not panel.baseline_end.isEnabled()

        # Fit default double exp + offset.
        panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert panel.result is not None
        assert panel.result.params.model == "exp2_offset"
        assert panel.result.first_infusion_s == pytest.approx(4.0)
        assert panel.result.fit_start_s == pytest.approx(0.3)
        assert panel.result.fit_end_s == pytest.approx(4.0)
        assert len(panel.envelope_curve.xData) > 0
        assert len(panel.f0_curve.yData) > 0

        # Switch to linear, then mean, then back to double exp + offset with Z-score, smoothing, and infusion X axis.
        panel.model.setCurrentIndex(panel.model.findData("linear"))
        assert panel.result is None  # Stale result cleared on parameter edit.
        panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert panel.result.params.model == "linear"

        panel.model.setCurrentIndex(panel.model.findData("mean"))
        panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert panel.result.params.model == "mean"

        panel.model.setCurrentIndex(panel.model.findData("exp2_offset"))
        panel.signal.setCurrentIndex(panel.signal.findData("z"))
        panel.smooth.setValue(0.5)
        panel.time_axis.setCurrentIndex(panel.time_axis.findData("infusion"))
        panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert panel.result is not None
        assert panel.result.params.model == "exp2_offset"
        assert panel.result.params.signal == "z"
        assert panel.result.time_origin_s == pytest.approx(4.0)
        assert len(panel.corrected_smooth_curve.yData) > 0

        # Seeking in infusion-aligned mode shifts cursor to relative seconds (t - 4.0) and preserves seek_requested.
        window.seek(5.5)
        assert panel.cursors[0].value() == pytest.approx(1.5)
        panel.seek_requested.emit(2.25)
        assert window.current_time == pytest.approx(2.25)
        assert panel.cursors[0].value() == pytest.approx(-1.75)

        # Manual baseline toggles End spinbox and persists across settings reload.
        panel.baseline_window.setCurrentIndex(panel.baseline_window.findData("manual"))
        assert panel.baseline_end.isEnabled()
        panel.baseline_start.setValue(0.5)
        panel.baseline_end.setValue(3.5)
        panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert panel.result.fit_start_s == pytest.approx(0.5)
        assert panel.result.fit_end_s == pytest.approx(3.5)
        assert load_infusion_bleach_settings(settings_path) == panel.parameters()

        # Export writes infusion_bleach_trace.csv, infusion_bleach_summary.png, and JSON metadata.
        window.export()
        wait_for(lambda: window.job is None)
        export_dir, = (tmp_path / "exports").iterdir()
        csv_data = np.genfromtxt(export_dir / "infusion_bleach_trace.csv", delimiter=",", names=True)
        assert csv_data.dtype.names == (
            "time_s", "relative_to_infusion_s", "envelope", "predicted_f0", "dff_percent",
            "z_score", "smoothed_dff_percent", "smoothed_z_score", "syringe_high", "filter_edge",
        )
        assert len(csv_data) == len(panel.result.time_s)
        assert (export_dir / "infusion_bleach_summary.png").stat().st_size > 1000
        meta = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["infusion_bleach_analysis"]["parameters"]["model"] == "exp2_offset"
        assert meta["infusion_bleach_analysis"]["fit_start_s"] == pytest.approx(0.5)
        assert (h5.stat().st_size, h5.stat().st_mtime_ns) == before_stamp
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def _write_dual_h5(path: Path, red_env, green_env, syringe_onset_s: float | None, fs: float = 4000.0):
    duration = len(red_env) / fs
    t = np.arange(len(red_env)) / fs
    signals = np.zeros((6, len(t)))
    signals[4] = 2.0 + red_env * np.cos(2.0 * np.pi * 531.0 * t + 0.41)
    signals[5] = 1.5 + green_env * np.cos(2.0 * np.pi * 331.0 * t + 0.87)
    if syringe_onset_s is not None:
        signals[3, (t >= syringe_onset_s) & (t < syringe_onset_s + 0.5)] = 5.0
    with h5py.File(path, "w") as f:
        h = f.create_group("header")
        h["AcquisitionSampleRate"] = [[fs]]
        h["AIChannelNames"] = np.asarray([b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red", b"FP_Green"])
        h["AIChannelUnits"] = np.asarray([b"mV", b"mV", b"V", b"V", b"V", b"V"])
        h["IsAIChannelActive"] = np.ones((6, 1))
        h["AIScalingCoefficients"] = np.tile([0.0, 0.001, 0.0, 0.0], (6, 1))
        h["AIChannelScales"] = np.ones((6, 1))
        h["ClockAtRunStart"] = np.asarray([[2026], [11], [20], [10], [0], [0]])
        s = f.create_group("sweep_0001")
        s["analogScans"] = np.rint(signals / 0.001).astype(np.int16)
        s["timestamp"] = [[0.0]]
    return duration


def test_bleach_comparison_independent_fits_alignment_difference_and_cache(tmp_path, monkeypatch):
    # 1. Exact noiseless Drug vs. Sham parameter recovery, infusion alignment, and Drug - Sham difference.
    rate = 10.0
    t_drug = np.arange(int(1800.0 * rate)) / rate
    t_sham = np.arange(int(1600.0 * rate)) / rate
    t0 = 0.3
    drug_onset, sham_onset = 600.0, 520.0
    f0_drug = 0.25 * np.exp(-(t_drug - t0) / 45.0) + 0.55 * np.exp(-(t_drug - t0) / 300.0) + 1.4
    f0_sham = 0.15 * np.exp(-(t_sham - t0) / 50.0) + 0.30 * np.exp(-(t_sham - t0) / 450.0) + 0.9
    drug_resp = np.where(t_drug >= drug_onset + 40.0, 0.15, 0.0)
    drug_env = f0_drug * (1.0 + drug_resp)
    sham_env = f0_sham.copy()

    drug_preview = _synthetic_preview(t_drug, drug_env, [[drug_onset, drug_onset + 3.0]], output_hz=rate, edge_margin_s=t0)
    sham_rec = Recording(
        path=tmp_path / "sham_virtual.h5",
        fs=20000.0,
        names=["Cell", "LFP", "Harp", "Syringe", "FP_Red", "FP_Green"],
        units=["mV", "mV", "V", "V", "V", "V"],
        active=[0, 1, 2, 3, 4, 5],
        clock=None,
        sweeps=[Sweep("sweep_0001", int(round(1600.0 * 20000.0)), 0.0, True)],
    )
    sham_sweep_obj = InfusionSweep(
        sham_rec,
        sham_rec.sweeps[0],
        Processed(t_sham, sham_env, rate, t0),
        np.array([[sham_onset, sham_onset + 3.0]]),
        5,
        4,
        [],
    )

    monkeypatch.setattr("fp_viewer.infusion_bleach.load_infusion_sweep", lambda *a, **k: sham_sweep_obj)
    res = compare_infusion_bleach(
        drug_preview,
        InfusionBleachComparisonParameters(model="exp2_offset", time_axis="infusion", show_difference=True),
        (sham_rec, sham_rec.sweeps[0]),
    )
    assert res.time_axis_effective == "infusion"
    assert set(res.conditions) == {"drug", "sham"}
    assert res.conditions["drug"].fit_params["A1"] == pytest.approx(0.25, rel=3e-2)
    assert res.conditions["drug"].fit_params["A2"] == pytest.approx(0.55, rel=3e-2)
    assert res.conditions["drug"].fit_params["C"] == pytest.approx(1.4, rel=1e-2)
    assert res.conditions["sham"].fit_params["C"] == pytest.approx(0.9, rel=1e-2)
    assert res.conditions["drug"].time_origin_s == pytest.approx(drug_onset)
    assert res.conditions["sham"].time_origin_s == pytest.approx(sham_onset)

    diff = res.difference
    assert diff is not None
    assert diff.time_s[0] == pytest.approx(max(-drug_onset, -sham_onset), abs=0.2)
    assert diff.time_s[-1] == pytest.approx(min(1800.0 - 0.1 - drug_onset, 1600.0 - 0.1 - sham_onset), abs=0.2)
    pre_mask = (diff.time_s >= -500.0) & (diff.time_s < 0.0)
    post_mask = (diff.time_s >= 50.0) & (diff.time_s <= 900.0)
    assert np.allclose(diff.dff_diff[pre_mask], 0.0, atol=0.05)
    assert np.allclose(diff.dff_diff[post_mask], 15.0, atol=0.05)
    encoded = json.dumps(res.metadata(), allow_nan=False)
    assert "Infinity" not in encoded and "NaN" not in encoded

    # Linear and Constant mean also run cleanly in Drug vs. Sham comparison.
    lin_res = compare_infusion_bleach(
        drug_preview,
        InfusionBleachComparisonParameters(model="linear"),
        (sham_rec, sham_rec.sweeps[0]),
    )
    assert "slope_per_s" in lin_res.conditions["drug"].fit_params
    mean_res = compare_infusion_bleach(
        drug_preview,
        InfusionBleachComparisonParameters(model="mean"),
        (sham_rec, sham_rec.sweeps[0]),
    )
    assert "mean" in mean_res.conditions["sham"].fit_params

    # Drug-only comparison works when sham is None.
    drug_only = compare_infusion_bleach(drug_preview, InfusionBleachComparisonParameters())
    assert list(drug_only.conditions) == ["drug"]
    assert drug_only.difference is None

    # NaN-safe interpolation masks non-finite brackets rather than bridging across NaNs.
    x_src = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y_src = np.array([10.0, np.nan, 30.0, 40.0, 50.0])
    interp = _interp_masked(np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 4.0, 4.5]), x_src, y_src)
    assert np.isnan(interp[0]) and interp[1] == pytest.approx(10.0)
    assert np.all(np.isnan(interp[2:5]))
    assert interp[5] == pytest.approx(30.0) and interp[6] == pytest.approx(35.0)
    assert interp[7] == pytest.approx(50.0) and np.isnan(interp[8])

    # Zero baseline variance in sham disables difference Z-score cleanly without crashing.
    flat_sham = InfusionSweep(
        sham_rec,
        sham_rec.sweeps[0],
        Processed(t_sham, np.full_like(t_sham, 2.0), rate, t0),
        np.array([[sham_onset, sham_onset + 3.0]]),
        5,
        4,
        [],
    )
    monkeypatch.setattr("fp_viewer.infusion_bleach.load_infusion_sweep", lambda *a, **k: flat_sham)
    z_res = compare_infusion_bleach(
        drug_preview,
        InfusionBleachComparisonParameters(signal="z"),
        (sham_rec, sham_rec.sweeps[0]),
    )
    assert z_res.conditions["sham"].z_status == "zero_baseline_variance"
    assert z_res.difference is not None
    assert z_res.difference.z_status == "zero_baseline_variance"
    assert np.all(np.isnan(z_res.difference.z_diff))
    assert z_res.difference.smoothed_display("z") is None
    assert "Infinity" not in json.dumps(z_res.metadata(), allow_nan=False)

    # 2. Real synthetic dual-color H5 files: ShamSweepCache hit/invalidation, green FP, same-sweep error, fallback.
    monkeypatch.undo()
    fs = 4000.0
    n_pts = int(14.0 * fs)
    t_raw = np.arange(n_pts) / fs
    drug_h5 = tmp_path / "drug_dual.h5"
    sham_h5 = tmp_path / "sham_dual.h5"
    sham_nosyr_h5 = tmp_path / "sham_nosyr.h5"

    drug_red = 0.6 * np.exp(-t_raw / 6.0) + 1.5 + np.where(t_raw >= 8.5, 0.25, 0.0)
    drug_grn = 0.5 * np.exp(-t_raw / 5.0) + 1.2 + np.where(t_raw >= 8.5, 0.20, 0.0)
    sham_red = 0.4 * np.exp(-t_raw / 7.0) + 1.1
    sham_grn = 0.3 * np.exp(-t_raw / 6.0) + 1.0
    _write_dual_h5(drug_h5, drug_red, drug_grn, syringe_onset_s=7.0, fs=fs)
    _write_dual_h5(sham_h5, sham_red, sham_grn, syringe_onset_s=5.5, fs=fs)
    _write_dual_h5(sham_nosyr_h5, sham_red, sham_grn, syringe_onset_s=None, fs=fs)

    proc_params = Parameters(green_enabled=True, output_hz=50.0)
    drug_rec = inspect_h5(drug_h5)
    sham_real_rec = inspect_h5(sham_h5)
    sham_nosyr_rec = inspect_h5(sham_nosyr_h5)
    real_preview = Pipeline().run(drug_rec, "sweep_0001", None, proc_params)

    # Same file + sweep is rejected.
    with pytest.raises(ValueError, match="different sweep"):
        compare_infusion_bleach(real_preview, InfusionBleachComparisonParameters(), (drug_rec, drug_rec.sweeps[0]))

    # Cancellation raises Cancelled.
    with pytest.raises(Cancelled):
        compare_infusion_bleach(
            real_preview, InfusionBleachComparisonParameters(), (sham_real_rec, sham_real_rec.sweeps[0]), cancel=lambda: True
        )

    # ShamSweepCache caches across model changes & Epoch comparison, and invalidates on fp_color change.
    import fp_viewer.infusions as infusions_mod
    load_calls = []
    orig_load = infusions_mod.load_infusion_sweep

    def counted_load(*args, **kwargs):
        load_calls.append(args[3])
        return orig_load(*args, **kwargs)

    monkeypatch.setattr("fp_viewer.infusions.load_infusion_sweep", counted_load)
    cache = ShamSweepCache()
    r1 = compare_infusion_bleach(
        real_preview,
        InfusionBleachComparisonParameters(model="exp2_offset", fp_color="red"),
        (sham_real_rec, sham_real_rec.sweeps[0]),
        sham_cache=cache,
    )
    assert load_calls == ["red"]
    r2 = compare_infusion_bleach(
        real_preview,
        InfusionBleachComparisonParameters(model="linear", fp_color="red", smooth_s=0.4),
        (sham_real_rec, sham_real_rec.sweeps[0]),
        sham_cache=cache,
    )
    assert load_calls == ["red"]
    assert "intercept" in r2.conditions["sham"].fit_params
    r3 = compare_infusion_bleach(
        real_preview,
        InfusionBleachComparisonParameters(model="mean", fp_color="red"),
        (sham_real_rec, sham_real_rec.sweeps[0]),
        sham_cache=cache,
    )
    assert load_calls == ["red"]
    assert r3.conditions["sham"].fit_params["mean"] > 0.0
    ep = compare_infusions(real_preview, InfusionParameters(1.0, 1.0, "red"),
                           (sham_real_rec, sham_real_rec.sweeps[0]), sham_cache=cache)
    assert load_calls == ["red"] and ep.conditions["sham"].dff.numbers == [1]

    # Switching to green misses cache cleanly and recovers the green response.
    r_green = compare_infusion_bleach(
        real_preview,
        InfusionBleachComparisonParameters(model="exp2_offset", fp_color="green"),
        (sham_real_rec, sham_real_rec.sweeps[0]),
        sham_cache=cache,
    )
    assert load_calls == ["red", "green"]
    assert r_green.conditions["drug"].fp_channel == 6 and r_green.conditions["sham"].fp_channel == 6
    assert r_green.difference is not None
    assert np.mean(r_green.difference.dff_diff[(r_green.difference.time_s >= 2.0) & (r_green.difference.time_s <= 5.0)]) > 10.0

    # If sham has no syringe pulse in manual mode, both sweeps fall back together to sweep time.
    fb = compare_infusion_bleach(
        real_preview,
        InfusionBleachComparisonParameters(
            baseline_window="manual", baseline_start_s=0.5, baseline_end_s=5.0, time_axis="infusion"
        ),
        (sham_nosyr_rec, sham_nosyr_rec.sweeps[0]),
        sham_cache=cache,
    )
    assert fb.time_axis_effective == "sweep"
    assert fb.conditions["drug"].time_origin_s == 0.0
    assert fb.conditions["sham"].time_origin_s == 0.0
    assert any("Both sweeps require a usable syringe" in w for w in fb.warnings)


    # Legacy single-exponential preferences migrate cleanly to exp2_offset while preserving other fields.
    legacy_path = tmp_path / "legacy_bleach.json"
    legacy_path.write_text(
        json.dumps({
            "infusion_bleach_analysis": {"model": "exp1_offset", "smooth_s": 12.0},
            "infusion_bleach_comparison": {"model": "exp1", "smooth_s": 15.0, "show_difference": True},
        }),
        encoding="utf-8",
    )
    migrated_single = load_infusion_bleach_settings(legacy_path)
    migrated_comp = load_infusion_bleach_comparison_settings(legacy_path)
    assert migrated_single.model == "exp2_offset" and migrated_single.smooth_s == 12.0
    assert migrated_comp.model == "exp2_offset" and migrated_comp.smooth_s == 15.0 and migrated_comp.show_difference is True


def test_infusion_comparison_bleach_subtab_gui_and_export(app, example, tmp_path, monkeypatch):
    drug_h5, _, signals, fs = example
    sham_h5 = tmp_path / "sham_gui.h5"
    copyfile(drug_h5, sham_h5)
    t = np.arange(signals.shape[1]) / fs
    with h5py.File(sham_h5, "r+") as handle:
        # Distinct sham infusion onset (2.5 s) and lower carrier amplitude.
        pulses = (t >= 2.5) & (t < 3.0)
        handle["sweep_0001/analogScans"][3] = pulses.astype(np.int16) * 5000
        handle["sweep_0001/analogScans"][4] = np.rint(
            (1.5 + 0.8 * np.cos(2.0 * np.pi * 531.0 * t + 0.2)) / 0.001
        ).astype(np.int16)

    before_stamps = [(p.stat().st_size, p.stat().st_mtime_ns) for p in (drug_h5, sham_h5)]
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    settings_path = tmp_path / "settings.json"
    window = MainWindow(drug_h5, settings_path=settings_path, auto_discover=False)
    try:
        window.show()
        assert window.plot_tabs.tabText(6) == "Infusion comparison"
        assert window.plot_tabs.tabText(7) == "Infusion bleaching"
        assert window.plot_tabs.indexOf(window.bleach_panel) == 7

        inf_panel = window.infusion_panel
        assert inf_panel.sub_tabs.tabText(0) == "Epoch comparison"
        assert inf_panel.sub_tabs.tabText(1) == "Bleaching comparison"
        comp_panel = inf_panel.bleach_comparison
        assert [inf_panel.baseline_mode.itemData(i)
                for i in range(inf_panel.baseline_mode.count())] == ["exp2_offset", "linear", "mean"]
        assert inf_panel.baseline_mode.currentData() == "exp2_offset"
        assert [comp_panel.model.itemData(i)
                for i in range(comp_panel.model.count())] == ["exp2_offset", "linear", "mean"]
        assert comp_panel.model.currentData() == "exp2_offset"

        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)
        assert window.preview is not None

        window.plot_tabs.setCurrentWidget(inf_panel)
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            lambda *a, **k: (str(sham_h5), "WaveSurfer (*.h5)"),
        )
        inf_panel.browse.click()
        wait_for(lambda: window.job is None)
        assert inf_panel.sham is not None and inf_panel.sham.path == sham_h5

        # Run Epoch comparison first with shared sham.
        inf_panel.pre.setValue(1.0)
        inf_panel.post.setValue(1.0)
        inf_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert inf_panel.result is not None and set(inf_panel.result.conditions) == {"drug", "sham"}

        # Switch to Bleaching comparison and fit Drug + Sham.
        inf_panel.sub_tabs.setCurrentWidget(comp_panel)
        assert comp_panel.isVisible()
        comp_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        res = comp_panel.result
        assert res is not None
        assert set(res.conditions) == {"drug", "sham"}
        assert res.conditions["drug"].first_infusion_s == pytest.approx(4.0)
        assert res.conditions["sham"].first_infusion_s == pytest.approx(2.5)
        assert res.time_axis_effective == "infusion"
        assert len(comp_panel.drug_raw_curve.xData) > 0
        assert len(comp_panel.sham_raw_curve.xData) > 0
        assert len(comp_panel.diff_raw_curve.xData or []) == 0

        # Non-refitting toggles: Show Drug - Sham and Inspect fit (Drug / Sham / Both).
        comp_panel.show_difference.setChecked(True)
        assert comp_panel.result is res
        assert comp_panel.result.params.show_difference is True
        assert len(comp_panel.diff_raw_curve.xData) > 0

        comp_panel.inspect_box.setCurrentIndex(comp_panel.inspect_box.findData("sham"))
        assert comp_panel.result is res
        assert len(comp_panel.sham_env_curve.xData) > 0
        assert len(comp_panel.drug_env_curve.xData or []) == 0

        comp_panel.inspect_box.setCurrentIndex(comp_panel.inspect_box.findData("both"))
        assert comp_panel.result is res
        assert len(comp_panel.drug_env_curve.xData) > 0
        assert len(comp_panel.sham_env_curve.xData) > 0

        # Cursor & click-to-seek track Drug infusion origin (4.0 s).
        window.seek(5.25)
        assert comp_panel.cursors[0].value() == pytest.approx(1.25)
        comp_panel.seek_requested.emit(2.75)
        assert window.current_time == pytest.approx(2.75)
        assert comp_panel.cursors[0].value() == pytest.approx(-1.25)

        assert load_infusion_bleach_comparison_settings(settings_path) == comp_panel.parameters()

        # Export writes all comparison CSVs, PNG, and metadata.json section.
        window.export()
        wait_for(lambda: window.job is None)
        export_dir, = (tmp_path / "exports").iterdir()
        for fname in (
            "infusion_bleach_comparison_drug.csv",
            "infusion_bleach_comparison_sham.csv",
            "infusion_bleach_comparison_difference.csv",
        ):
            assert (export_dir / fname).is_file(), fname
        drug_csv = np.genfromtxt(export_dir / "infusion_bleach_comparison_drug.csv", delimiter=",", names=True)
        assert len(drug_csv) == len(res.conditions["drug"].time_s)
        diff_csv = np.genfromtxt(export_dir / "infusion_bleach_comparison_difference.csv", delimiter=",", names=True)
        assert diff_csv.dtype.names == (
            "comparison_time_s", "drug_dff_percent", "sham_dff_percent", "dff_diff_percent",
            "drug_z_score", "sham_z_score", "z_diff", "smoothed_dff_diff_percent", "smoothed_z_diff", "filter_edge",
        )
        assert len(diff_csv) == len(res.difference.time_s)
        assert (export_dir / "infusion_bleach_comparison_summary.png").stat().st_size > 1000
        meta = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
        comp_meta = meta["infusion_bleach_comparison"]
        assert comp_meta["parameters"]["model"] == "exp2_offset"
        assert comp_meta["parameters"]["show_difference"] is True
        assert comp_meta["conditions"]["sham"]["source_h5"] == str(sham_h5)

        # Verify Linear and Mean models run inside Bleaching comparison too.
        for model in ("linear", "mean"):
            comp_panel.model.setCurrentIndex(comp_panel.model.findData(model))
            assert comp_panel.result is None
            comp_panel.apply_button.click()
            wait_for(lambda: window.job is None)
            assert comp_panel.result is not None and comp_panel.result.params.model == model

        # Changing a bleaching input clears Bleaching comparison only; clearing sham clears both sub-tabs.
        comp_panel.smooth.setValue(0.4)
        assert comp_panel.result is None and inf_panel.result is not None
        inf_panel.clear_sham.click()
        assert inf_panel.result is None and inf_panel.events.count() == 0
        assert comp_panel.result is None
        assert [(p.stat().st_size, p.stat().st_mtime_ns) for p in (drug_h5, sham_h5)] == before_stamps
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
