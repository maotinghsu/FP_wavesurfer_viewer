from dataclasses import replace
import json
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
from PySide6 import QtCore
import pytest

from fp_viewer.data import RawRecording, Recording, SessionData, Sweep, inspect_h5
from fp_viewer.epochs import epoch_grid, evaluate_f0, fit_epoch, fit_sweep_bleach_detrend
from fp_viewer.export import export_result
from fp_viewer.gui import MainWindow
from fp_viewer.infusions import (
    InfusionParameters,
    SweepMultiInfusionParameters,
    analyze_infusions,
    analyze_sweep_multi_infusions,
    compare_infusions,
    evaluate_infusion_f0,
    fit_infusion_epoch,
)
from fp_viewer.pipeline import Pipeline, Preview
from fp_viewer.processing import Cancelled, Parameters, Processed
from fp_viewer.settings import load_infusion_settings, load_multi_infusion_settings
from fp_viewer.sync import Alignment
from test_gui import wait_for


def test_linear_baseline_preserves_slow_response_and_uses_saved_pre_event_samples():
    rate, onset = 10., 80.037
    times = np.arange(3500) / rate
    f0 = 4 - .004 * (times - onset)
    response = lambda relative: np.where(relative > 0, 20 * np.sin(np.pi * relative / 240) ** 2, 0)
    relative = epoch_grid(60, 240, rate, 1, "Infusion")
    reference = Processed(times, f0, rate, .3)
    with_response = replace(reference, envelope=f0 * (1 + response(times - onset) / 100))
    base_row, signal_row = {}, {}
    base_dff = fit_epoch(reference, relative, onset, 60, 240, 350, base_row)
    signal_dff = fit_epoch(with_response, relative, onset, 60, 240, 350, signal_row)
    assert np.allclose(base_dff, 0, atol=1e-11)
    assert base_row == signal_row
    assert signal_row["fit_samples"] == 600
    assert signal_row["f0_at_onset"] == pytest.approx(4.)
    assert signal_row["f0_slope_per_s"] == pytest.approx(-.004)
    assert np.allclose(signal_dff, response(relative), atol=2e-5)


@pytest.mark.parametrize(("values", "pre", "onset", "status"), [
    (lambda t: 5 + t, 2, 2, "window_outside_valid_FP"),
    (lambda t: 5 + t, .1, 5, "insufficient_baseline_samples"),
    (lambda t: np.where(t == 5.2, np.nan, 5 + t), 2, 5, "nonfinite_FP"),
    (lambda t: 8 - t, 2, 5, "invalid_predicted_F0"),
    (lambda t: np.zeros_like(t), 2, 5, "invalid_predicted_F0"),
])
def test_fit_exclusions(values, pre, onset, status):
    times = np.arange(120) / 10
    processed = Processed(times, values(times), 10, .3)
    row = {}
    result = fit_epoch(processed, epoch_grid(pre, 3, 10, 1, "Test"), onset, pre, 3, 12, row)
    assert row["fp_status"] == status
    assert result is None


def test_infusion_comparison_independent_counts_overlaps_and_exports(example, tmp_path):
    drug_path, _, signals, fs = example
    sham_path = tmp_path / "saline.h5"
    copyfile(drug_path, sham_path)
    times = np.arange(signals.shape[1]) / fs
    with h5py.File(sham_path, "r+") as handle:
        pulses = ((times >= 2) & (times < 2.5)) | ((times >= 5) & (times < 5.5))
        handle["sweep_0001/analogScans"][3] = pulses.astype(np.int16) * 5000
    stamps = [(p.stat().st_size, p.stat().st_mtime_ns) for p in (drug_path, sham_path)]
    drug, sham = inspect_h5(drug_path), inspect_h5(sham_path)
    processing = Parameters()
    preview = Pipeline().run(drug, drug.sweeps[0].name, None, processing)
    params = InfusionParameters(1, 1)
    selection = (sham, sham.sweeps[0])
    result = compare_infusions(preview, params, selection)
    drug_result, sham_result = result.conditions.values()
    assert drug_result.source.fp is preview.processed
    assert [r["onset_s"] for r in drug_result.events] == [4.]
    assert [r["onset_s"] for r in sham_result.events] == [2., 5.]
    assert drug_result.dff.numbers == [1] and sham_result.dff.numbers == [1, 2]
    assert np.all(np.isnan(drug_result.dff.sem))
    assert np.allclose(sham_result.dff.sem, sham_result.dff.trials.std(axis=0, ddof=1) / np.sqrt(2))
    assert list(compare_infusions(preview, params).conditions) == ["drug"]
    with pytest.raises(ValueError, match="different sweep"):
        compare_infusions(preview, params, (drug, drug.sweeps[0]))
    with pytest.raises(Cancelled):
        compare_infusions(preview, params, selection, cancel=lambda: True)

    overlap = replace(params, pre_s=1, post_s=3)
    source = sham_result.source
    overlap_result = analyze_infusions(source, overlap, epoch_grid(1, 3, 100, 2, "Infusion"))
    assert [row["fp_status"] for row in overlap_result.events] == [
        "response_reaches_next_infusion", "baseline_overlaps_previous_response"]
    assert not overlap_result.dff.numbers
    touching = analyze_infusions(source, replace(params, post_s=2), epoch_grid(1, 2, 100, 2, "Infusion"))
    assert touching.events[1]["fp_status"] == "baseline_overlaps_previous_response"
    boundary = analyze_infusions(replace(source, intervals=np.array([[0., .1]])), params, result.time_s)
    assert boundary.events[0]["fp_status"] == "no_measured_rise"
    assert "No usable syringe rising edges" in boundary.message

    exported = export_result(tmp_path / "exports", preview.raw, preview.session, preview.processed,
                             processing, preview.alignment, infusion=result)
    metadata = json.loads((exported / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["infusion_analysis"]["conditions"]["sham"]["source_h5"] == str(sham.path)
    means = np.genfromtxt(exported / "infusion_average.csv", delimiter=",", names=True)
    assert np.allclose(means["sham_mean_dff_percent"], sham_result.dff.mean)
    assert np.all(means["drug_n_events"] == 1) and np.all(means["sham_n_events"] == 2)
    trials = np.genfromtxt(exported / "infusion_sham_trials.csv", delimiter=",", names=True)
    assert np.allclose(trials["dff_percent"], 100 * (trials["envelope"] - trials["f0"]) / trials["f0"], atol=1e-7)
    envelope = np.genfromtxt(exported / "infusion_sham_envelope.csv", delimiter=",", names=True)
    assert np.allclose(envelope["envelope"], sham_result.source.fp.envelope)
    assert (exported / "infusion_summary.png").stat().st_size > 1000
    assert [(p.stat().st_size, p.stat().st_mtime_ns) for p in (drug_path, sham_path)] == stamps


def test_constant_mean_and_exponential_bleach_baselines_and_cumulative_infusions(example, tmp_path):
    rate, onset = 10., 120.
    times = np.arange(10500) / rate
    # Pure exponential bleaching where linear extrapolation crosses zero before +900 s.
    f0 = 1.2 * np.exp(-(times - onset) / 180.)
    relative = epoch_grid(60, 900, rate, 1, "Infusion")
    base_proc = Processed(times, f0, rate, .3)

    linear_row = {}
    assert fit_epoch(base_proc, relative, onset, 60, 900, 1050, linear_row, "linear") is None
    assert linear_row["fp_status"] == "invalid_predicted_F0"

    bleach_row, signal_row = {}, {}
    base_dff = fit_epoch(base_proc, relative, onset, 60, 900, 1050, bleach_row, "bleach")
    assert bleach_row["fp_status"] == "included"
    assert np.allclose(base_dff, 0., atol=1e-9)

    response = np.where(times >= onset, 0.15, 0.0)
    with_resp = replace(base_proc, envelope=f0 * (1. + response))
    resp_dff = fit_epoch(with_resp, relative, onset, 60, 900, 1050, signal_row, "bleach")
    assert signal_row["fp_status"] == "included"
    assert np.allclose(resp_dff[relative >= 0], 15., atol=1e-4)

    # Positive pre-event drift is clamped in bleach mode and ignored in mean mode.
    upward = Processed(times[:2000], 2.0 + 0.01 * (times[:2000] - 80.), rate, .3)
    short_rel = epoch_grid(20, 40, rate, 1, "Test")
    up_bleach, up_mean = {}, {}
    fit_epoch(upward, short_rel, 80., 20, 40, 200., up_bleach, "bleach")
    mean_dff = fit_epoch(upward, short_rel, 80., 20, 40, 200., up_mean, "mean")
    assert up_bleach["f0_slope_per_s"] == 0. and up_mean["f0_slope_per_s"] == 0.
    assert up_mean["f0_at_onset"] == pytest.approx(np.mean(upward.envelope[(times[:2000] >= 60) & (times[:2000] < 80)]))
    assert mean_dff[-1] > 0.

    drug_path, _, signals, fs = example
    sham_path = tmp_path / "saline_multi.h5"
    copyfile(drug_path, sham_path)
    raw_times = np.arange(signals.shape[1]) / fs
    with h5py.File(sham_path, "r+") as handle:
        pulses = ((raw_times >= 2) & (raw_times < 2.5)) | ((raw_times >= 5) & (raw_times < 5.5))
        handle["sweep_0001/analogScans"][3] = pulses.astype(np.int16) * 5000
    drug, sham = inspect_h5(drug_path), inspect_h5(sham_path)
    processing = Parameters()
    preview = Pipeline().run(drug, drug.sweeps[0].name, None, processing)

    assert InfusionParameters().baseline_mode == "exp2_offset"
    for bad_mode in ("bleach", "exp1_offset", "exp1"):
        with pytest.raises(ValueError, match="Unknown infusion baseline mode"):
            InfusionParameters(baseline_mode=bad_mode).validate()

    # Double exp + offset recovers a bi-exponential baseline and preserves a +15% post-infusion response.
    f0_bi = 0.25 * np.exp(-(times - onset) / 30.0) + 0.45 * np.exp(-(times - onset) / 300.0) + 0.9
    bi_proc = replace(base_proc, envelope=f0_bi * (1.0 + response))
    bi_row = {}
    bi_dff = fit_infusion_epoch(bi_proc, relative, onset, 60, 900, 1050, bi_row, "exp2_offset")
    assert bi_row["fp_status"] == "included"
    assert bi_row["fit_params"]["C"] == pytest.approx(0.9, rel=2e-2)
    assert np.allclose(bi_dff[relative < 0], 0.0, atol=0.05)
    assert np.allclose(bi_dff[relative >= 0], 15.0, atol=0.05)

    overlap_any = compare_infusions(preview, InfusionParameters(1, 2, "red", "linear", "per_infusion_any"),
                                    (sham, sham.sweeps[0]))
    assert overlap_any.conditions["sham"].dff.numbers == [1, 2]

    cumulative = compare_infusions(preview, InfusionParameters(1, 3, "red", "exp2_offset", "cumulative"),
                                   (sham, sham.sweeps[0]))
    sham_cond = cumulative.conditions["sham"]
    assert sham_cond.dff.numbers == [1]
    assert [r["fp_status"] for r in sham_cond.events] == ["included", "within_cumulative_window"]

    exported = export_result(tmp_path / "exports_bleach", preview.raw, preview.session, preview.processed,
                             processing, preview.alignment, infusion=cumulative)
    trials = np.genfromtxt(exported / "infusion_sham_trials.csv", delimiter=",", names=True)
    row = sham_cond.events[0]
    expected_f0 = evaluate_infusion_f0(row, cumulative.time_s, "exp2_offset")
    assert np.allclose(trials["f0"], expected_f0, atol=1e-7)
    assert np.allclose(trials["dff_percent"], 100 * (trials["envelope"] - trials["f0"]) / trials["f0"], atol=1e-7)
    events_header = (exported / "infusion_events.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "A1,tau1_s,A2,tau2_s,C" in events_header
    meta_json = json.loads((exported / "metadata.json").read_text(encoding="utf-8"))
    assert meta_json["infusion_analysis"]["parameters"]["baseline_mode"] == "exp2_offset"

    legacy = tmp_path / "legacy_infusion.json"
    legacy.write_text(json.dumps({"infusion_analysis": {"pre_s": 900.0, "post_s": 1500.0, "baseline_mode": "bleach"}}),
                      encoding="utf-8")
    migrated = load_infusion_settings(legacy)
    assert migrated.baseline_mode == "exp2_offset"
    assert migrated.pre_s == 900.0 and migrated.post_s == 1500.0


def _synthetic_multi_preview(times, envelope, syringe_intervals, output_hz=5.0, edge_margin_s=0.3,
                             duration=None, green_envelope=None, with_sweep_bleach=False):
    dur = float(duration if duration is not None else len(times) / output_hz)
    rec = Recording(
        path=Path("multi_synth.h5"),
        fs=20000.0,
        names=["Cell", "LFP", "Harp", "Syringe", "FP_Red", "FP_Green"],
        units=["mV", "mV", "V", "V", "V", "V"],
        active=[0, 1, 2, 3, 4, 5],
        clock=None,
        sweeps=[Sweep("sweep_0001", int(round(dur * 20000.0)), 0.0, True)],
    )
    params = Parameters(green_enabled=green_envelope is not None, bleach_detrend=with_sweep_bleach)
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
    if with_sweep_bleach:
        proc = replace(proc, sweep_bleach=fit_sweep_bleach_detrend(proc, dur))
    green_proc = None
    if green_envelope is not None:
        green_proc = Processed(np.asarray(times, dtype=float), np.asarray(green_envelope, dtype=float), output_hz, edge_margin_s)
        if with_sweep_bleach:
            green_proc = replace(green_proc, sweep_bleach=fit_sweep_bleach_detrend(green_proc, dur))
    return Preview(raw, SessionData(None), proc, params, Alignment("none", 0.0, 1.0, False, "none"), green_proc)


def test_sweep_multi_infusions_defaults_overlap_bleach_zscore_smoothing_and_cancellation():
    defaults = SweepMultiInfusionParameters()
    assert defaults.pre_s == pytest.approx(60.0)
    assert defaults.post_s == pytest.approx(600.0)
    assert defaults.allow_overlap is True
    assert defaults.baseline_mode == "mean"
    assert defaults.signal == "dff"
    assert defaults.show_individual is True

    # 5 infusions spaced 603 s apart (3 s pump pulse + 600 s ITI): baseline (60 s) overlaps prior 600 s recording.
    rate = 5.0
    duration = 3700.0
    times = np.arange(int(duration * rate)) / rate
    onsets = np.array([600.0, 1203.0, 1806.0, 2409.0, 3012.0])
    intervals = np.column_stack((onsets, onsets + 3.0))

    bleach = 0.4 * np.exp(-times / 120.0) + 0.5 * np.exp(-times / 1600.0) + 1.2
    amps = [10.0, 12.0, 14.0, 16.0, 18.0]
    mod = np.ones_like(times)
    for onset, amp in zip(onsets, amps):
        mod[(times >= onset + 20.0) & (times <= onset + 120.0)] = 1.0 + amp / 100.0
    rng = np.random.default_rng(42)
    noisy_env = bleach * mod * (1.0 + rng.normal(0.0, 0.002, len(times)))

    # 1. With whole-sweep bleach detrending + default 60 s / 600 s + allow_overlap=True -> all 5 included.
    prev_bleach = _synthetic_multi_preview(times, bleach * mod, intervals, output_hz=rate, duration=duration, with_sweep_bleach=True)
    res = analyze_sweep_multi_infusions(prev_bleach, defaults)
    assert res.sweep_bleach_detrend is True
    assert res.effective_baseline_mode == "mean"
    assert res.dff.numbers == [1, 2, 3, 4, 5]
    assert [ev["overlaps_prev_recording"] for ev in res.events] == [False, True, True, True, True]
    assert [ev["overlaps_next_baseline"] for ev in res.events] == [True, True, True, True, False]
    assert [ev["contains_next_onset"] for ev in res.events] == [False, False, False, False, False]

    resp_mask = (res.time_s >= 25.0) & (res.time_s <= 115.0)
    pre_mask = res.time_s < -1.0
    assert np.mean(res.dff.mean[pre_mask]) == pytest.approx(0.0, abs=0.25)
    assert np.mean(res.dff.mean[resp_mask]) == pytest.approx(np.mean(amps), abs=0.45)
    expected_sem = float(np.std(amps, ddof=1) / np.sqrt(len(amps)))
    assert np.mean(res.dff.sem[resp_mask]) == pytest.approx(expected_sem, abs=0.25)
    assert res.time_s[0] == pytest.approx(-60.0) and res.time_s[-1] == pytest.approx(600.0)

    # 2. Disallowing overlap excludes infusions 2..5 because their 60 s baseline overlaps the previous 600 s recording.
    res_no_ov = analyze_sweep_multi_infusions(prev_bleach, replace(defaults, allow_overlap=False))
    assert res_no_ov.dff.numbers == [1]
    assert [ev["fp_status"] for ev in res_no_ov.events] == [
        "included",
        "baseline_overlaps_previous_response",
        "baseline_overlaps_previous_response",
        "baseline_overlaps_previous_response",
        "baseline_overlaps_previous_response",
    ]

    # 3. Recording extending past the next infusion onset is still included when allow_overlap=True.
    res_long = analyze_sweep_multi_infusions(prev_bleach, replace(defaults, post_s=650.0, allow_overlap=True))
    assert res_long.dff.numbers == [1, 2, 3, 4, 5]
    assert [ev["contains_next_onset"] for ev in res_long.events] == [True, True, True, True, False]
    res_long_no_ov = analyze_sweep_multi_infusions(prev_bleach, replace(defaults, post_s=650.0, allow_overlap=False))
    assert res_long_no_ov.dff.numbers == []
    assert res_long_no_ov.events[0]["fp_status"] == "response_reaches_next_infusion"

    # 4. Z-score normalizes each infusion to its own pre-infusion baseline mean & sample SD (ddof=1) before averaging.
    prev_noisy = _synthetic_multi_preview(times, noisy_env, intervals, output_hz=rate, duration=duration, with_sweep_bleach=True)
    res_z = analyze_sweep_multi_infusions(prev_noisy, SweepMultiInfusionParameters(signal="z", smooth_s=10.0))
    assert res_z.z is not None and res_z.z.numbers == [1, 2, 3, 4, 5]
    for row_idx in range(5):
        z_tr = res_z.z.trials[row_idx]
        pre_z = z_tr[res_z.time_s < 0.0]
        assert np.mean(pre_z) == pytest.approx(0.0, abs=1e-9)
        assert np.std(pre_z, ddof=1) == pytest.approx(1.0, abs=1e-9)
    assert res_z.smoothed_dff is not None and res_z.smoothed_z is not None
    assert np.allclose(res_z.smoothed_z.mean, np.mean(res_z.smoothed_z.trials, axis=0), atol=1e-12)
    assert np.mean(res_z.z.mean[res_z.time_s < 0.0]) == pytest.approx(0.0, abs=1e-9)
    assert float(np.mean(res_z.z.mean[resp_mask])) > 20.0

    # Zero baseline variance excludes cleanly in Z-score mode and produces JSON-safe metadata.
    flat_prev = _synthetic_multi_preview(times[:1000], np.full(1000, 2.0), [[100.0, 102.0]], output_hz=rate, duration=200.0)
    flat_z = analyze_sweep_multi_infusions(flat_prev, SweepMultiInfusionParameters(pre_s=20.0, post_s=40.0, signal="z"))
    assert flat_z.dff.numbers == [1]
    assert flat_z.z is not None and flat_z.z.numbers == []
    assert flat_z.events[0]["z_status"] == "zero_baseline_variance"
    encoded = json.dumps(flat_z.metadata(), allow_nan=False)
    assert "Infinity" not in encoded and "NaN" not in encoded

    # 5. Per-infusion baseline modes (linear, exp2_offset) work when whole-sweep bleach detrending is off.
    short_t = np.arange(int(300.0 * rate)) / rate
    f0_lin = 3.0 - 0.002 * short_t
    lin_prev = _synthetic_multi_preview(short_t, f0_lin, [[80.0, 82.0]], output_hz=rate, duration=300.0, with_sweep_bleach=False)
    res_lin = analyze_sweep_multi_infusions(lin_prev, SweepMultiInfusionParameters(pre_s=30.0, post_s=100.0, baseline_mode="linear"))
    assert res_lin.sweep_bleach_detrend is False and res_lin.effective_baseline_mode == "linear"
    assert np.allclose(res_lin.dff.mean, 0.0, atol=1e-7)
    ins_t, ins_env, ins_f0 = res_lin.inspection(res_lin.events[0])
    assert len(ins_t) > 0 and np.allclose(ins_env, ins_f0, atol=1e-7)

    # 6. Validation, disabled color, no measured rise, and cancellation.
    with pytest.raises(ValueError, match="Enable Green FP"):
        analyze_sweep_multi_infusions(lin_prev, SweepMultiInfusionParameters(fp_color="green"))
    with pytest.raises(ValueError, match="between 0.01 and 7200"):
        SweepMultiInfusionParameters(pre_s=0.0).validate()
    with pytest.raises(Cancelled):
        analyze_sweep_multi_infusions(prev_bleach, defaults, cancel=lambda: True)
    rise0_prev = _synthetic_multi_preview(short_t, np.full_like(short_t, 2.0), [[0.0, 1.0]], output_hz=rate, duration=300.0)
    rise0_res = analyze_sweep_multi_infusions(rise0_prev, SweepMultiInfusionParameters(pre_s=10.0, post_s=20.0))
    assert rise0_res.events[0]["fp_status"] == "no_measured_rise"
    assert "No usable syringe rising edges" in rise0_res.message


def test_sweep_multi_infusion_tab_gui_persistence_seek_and_export(app, tmp_path, monkeypatch):
    # Create a synthetic 16 s recording with 3 overlapping syringe infusions (t = 4.0, 7.5, 11.0 s).
    fs = 4000.0
    duration = 16.0
    t = np.arange(int(duration * fs)) / fs
    onsets = (4.0, 7.5, 11.0)
    syringe = np.zeros_like(t)
    response = np.ones_like(t)
    for idx, on in enumerate(onsets):
        syringe[(t >= on) & (t < on + 0.4)] = 5.0
        response[(t >= on + 0.6) & (t <= on + 1.6)] = 1.0 + (0.12 + 0.04 * idx)
    bleach = 0.5 * np.exp(-t / 10.0) + 1.5
    rng = np.random.default_rng(7)
    red_env = bleach * response * (1.0 + rng.normal(0.0, 0.002, len(t)))
    signals = np.zeros((5, len(t)))
    signals[3] = syringe
    signals[4] = 2.0 + red_env * np.cos(2.0 * np.pi * 531.0 * t + 0.3)

    h5 = tmp_path / "multi_infusion_gui.h5"
    with h5py.File(h5, "w") as handle:
        h = handle.create_group("header")
        h["AcquisitionSampleRate"] = [[fs]]
        h["AIChannelNames"] = np.asarray([b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig"])
        h["AIChannelUnits"] = np.asarray([b"mV", b"mV", b"V", b"V", b"V"])
        h["IsAIChannelActive"] = np.ones((5, 1))
        h["AIScalingCoefficients"] = np.tile([0.0, 0.001, 0.0, 0.0], (5, 1))
        h["AIChannelScales"] = np.ones((5, 1))
        h["ClockAtRunStart"] = np.asarray([[2026], [12], [13], [12], [0], [0]])
        s = handle.create_group("sweep_0001")
        s["analogScans"] = np.rint(signals / 0.001).astype(np.int16)
        s["timestamp"] = [[0.0]]

    before_stamp = (h5.stat().st_size, h5.stat().st_mtime_ns)
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    settings_path = tmp_path / "settings.json"
    window = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    try:
        window.show()
        assert window.plot_tabs.count() == 8
        assert window.plot_tabs.tabText(7) == "Multiple infusions"
        assert window.plot_tabs.indexOf(window.multi_infusion_panel) == 7

        panel = window.multi_infusion_panel
        assert panel.pre.value() == pytest.approx(60.0)
        assert panel.post.value() == pytest.approx(600.0)
        assert panel.allow_overlap.isChecked() is True
        assert panel.show_individual.isChecked() is True

        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)
        assert window.preview is not None
        # Auto-ran on load because syringe pulses are present; whole-sweep bleach locks per-trial baseline dropdown.
        assert panel.result is not None
        assert not panel.baseline_mode.isEnabled()

        # Configure overlapping 1 s baseline / 4 s recording window, Z-score, and 0.2 s smoothing.
        window.plot_tabs.setCurrentWidget(panel)
        panel.pre.setValue(1.0)
        panel.post.setValue(4.0)
        panel.signal.setCurrentIndex(panel.signal.findData("z"))
        panel.smooth.setValue(0.2)
        assert panel.result is None  # Stale result cleared on edit.
        panel.apply_button.click()
        wait_for(lambda: window.job is None)

        res = panel.result
        assert res is not None
        assert res.dff.numbers == [1, 2, 3]
        assert res.z is not None and res.z.numbers == [1, 2, 3]
        assert res.smoothed_z is not None
        assert len(panel._individual_curves) == 3
        assert not panel.band.path().isEmpty()
        assert panel.trace_mode.isEnabled() and panel.events.count() == 3

        # Non-refitting toggles preserve panel.result object identity.
        panel.show_individual.setChecked(False)
        assert panel.result is res and len(panel._individual_curves) == 0
        panel.show_individual.setChecked(True)
        assert panel.result is res and len(panel._individual_curves) == 3
        panel.trace_mode.setCurrentIndex(panel.trace_mode.findData("both"))
        assert panel.result is res and len(panel.raw_mean_curve.yData) > 0
        panel.trace_mode.setCurrentIndex(panel.trace_mode.findData("smoothed"))
        assert panel.result is res

        # Inspecting Inf 2 and clicking Seek onset jumps Recording Preview cursor to ~7.5 s.
        panel.events.setCurrentIndex(1)
        panel.seek_button.click()
        assert window.current_time == pytest.approx(7.5, abs=0.02)
        assert panel.cursors[1].value() == pytest.approx(0.0, abs=0.02)

        # Unchecking Allow overlap excludes all 3 infusions (each overlaps its neighbor under 1s/4s vs 3.5s ITI).
        panel.allow_overlap.setChecked(False)
        panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert panel.result.dff.numbers == []

        # Re-enable Allow overlap and verify settings persistence + full bundle export.
        panel.allow_overlap.setChecked(True)
        panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert panel.result.dff.numbers == [1, 2, 3]
        assert load_multi_infusion_settings(settings_path) == panel.parameters()

        window.export()
        wait_for(lambda: window.job is None)
        export_dir, = (tmp_path / "exports").iterdir()
        for fname in (
            "multi_infusion_events.csv",
            "multi_infusion_average.csv",
            "multi_infusion_fp_trials.csv",
            "multi_infusion_average_z.csv",
            "multi_infusion_fp_trials_z.csv",
            "multi_infusion_average_smoothed.csv",
            "multi_infusion_average_smoothed_z.csv",
            "multi_infusion_summary.png",
        ):
            assert (export_dir / fname).is_file(), fname
        assert (export_dir / "multi_infusion_summary.png").stat().st_size > 1000
        meta = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["multi_infusion_analysis"]["included_dff_events"] == [1, 2, 3]
        assert meta["multi_infusion_analysis"]["included_z_events"] == [1, 2, 3]
        assert meta["multi_infusion_analysis"]["parameters"]["allow_overlap"] is True

        # Unchecking whole-sweep bleach detrending unlocks Baseline fit selector.
        window.bleach_detrend_check.setChecked(False)
        window.apply()
        wait_for(lambda: window.job is None)
        assert panel.baseline_mode.isEnabled()
        assert panel.result is not None and panel.result.sweep_bleach_detrend is False
        assert (h5.stat().st_size, h5.stat().st_mtime_ns) == before_stamp
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
