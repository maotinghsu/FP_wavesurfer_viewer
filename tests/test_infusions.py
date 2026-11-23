from dataclasses import replace
import json
from shutil import copyfile

import h5py
import numpy as np
import pytest

from fp_viewer.data import inspect_h5
from fp_viewer.epochs import epoch_grid, evaluate_f0, fit_epoch
from fp_viewer.export import export_result
from fp_viewer.infusions import (
    InfusionParameters,
    analyze_infusions,
    compare_infusions,
    evaluate_infusion_f0,
    fit_infusion_epoch,
)
from fp_viewer.pipeline import Pipeline
from fp_viewer.processing import Cancelled, Parameters, Processed
from fp_viewer.settings import load_infusion_settings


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
