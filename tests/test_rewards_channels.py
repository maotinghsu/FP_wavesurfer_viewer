import csv
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from fp_viewer.channels import read_channel_traces
from fp_viewer.data import RawRecording, Recording, SessionData, Sweep, inspect_h5, load_session
from fp_viewer.export import export_licks, export_rewards
from fp_viewer.licks import LickParameters, analyze_licks
from fp_viewer.processing import Cancelled, Parameters, Processed
from fp_viewer.rewards import RewardParameters, analyze_rewards, reward_onsets
from fp_viewer.settings import load_lick_settings, load_view_settings, save_settings
from fp_viewer.sync import Alignment


@pytest.fixture
def reward_data():
    rate, duration = 10., 40.
    t = np.arange(int(duration * rate)) / rate
    values = np.zeros(len(t))
    onsets = np.array([10., 20., 30.])
    shape = np.r_[np.tile([-1., 1., 1., -1.], 5), np.full(31, 3.)]
    for onset, offset, gain in zip(onsets, [4., 15., -10.], [2., 5., .5]):
        start = int((onset - 2) * rate)
        values[start:start + len(shape)] = offset + gain * shape
    sweep = Sweep("sweep_0001", 40000, 0, True)
    recording = Recording(Path("fixture.h5"), 1000, ["Cell", "LFP", "Harp", "Syringe", "FP"],
                          ["mV", "mV", "V", "V", "V"], [0, 1, 2, 3, 4], None, [sweep])
    raw = RawRecording(recording, sweep, np.empty(0), np.column_stack((onsets, onsets + .04)),
                       onsets, np.empty((0, 2)), Parameters())
    processed = Processed(t, 100 + values, rate, .3)
    piezo_t = np.arange(40000) / 1000 - 2
    voltage = np.zeros(len(piezo_t))
    voltage[10123] = .05  # WS time = session time + 2.
    voltage[10200] = .8
    voltage[30300] = .07
    session = SessionData(None, do3_host=onsets - 2, piezo_time=piezo_t, piezo_voltage=voltage,
                          p0_host=onsets - 2, p0_log_present=True)
    alignment = Alignment("automatic", 2, 1, 3)
    params = RewardParameters(pre_s=2, post_s=3, bin_s=.25)
    return raw, session, processed, alignment, params


def test_per_trial_zscore_before_average_and_first_lick_threshold(reward_data):
    *inputs, params = reward_data
    result = analyze_rewards(*inputs, replace(params, signal="z"))
    assert result.dff.numbers == result.z.numbers == [1, 2, 3]
    baseline = result.z.trials[:, result.time_s < 0]
    assert np.allclose(baseline.mean(axis=1), 0, atol=1e-12)
    assert np.allclose(baseline.std(axis=1, ddof=1), 1)
    assert np.allclose(result.z.mean[result.time_s >= 0], 3 / np.sqrt(20 / 19))
    assert np.allclose(result.z.trials[0], result.z.trials[1])
    assert np.nanmax(abs(result.z.sem)) < 1e-12
    assert result.trials[0]["first_lick_latency_s"] == pytest.approx(.123)
    assert result.trials[1]["lick_status"] == "no_lick"
    assert result.trials[2]["first_lick_latency_s"] == pytest.approx(.3)
    assert result.lick_counts.sum() == 2
    assert result.lick_counts[0] == 1 and result.lick_counts[1] == 1
    assert "NI edges" in result.source_label


def test_auto_does_not_treat_periodic_alignment_as_reward(reward_data):
    raw, session, processed, alignment, params = reward_data
    no_p0 = replace(session, p0_host=np.empty(0), p0_log_present=False)
    empty = analyze_rewards(raw, no_p0, processed, alignment, params)
    assert not empty.trials and "No P0" in empty.message
    explicit = analyze_rewards(raw, no_p0, processed, alignment, replace(params, source="alignment"))
    assert len(explicit.trials) == 3
    unresolved = analyze_rewards(raw, session, processed, Alignment("unresolved"), params)
    assert not unresolved.trials and "unresolved" in unresolved.message


def test_p0_subset_of_alignment_and_host_fallback(reward_data):
    raw, session, _, alignment, params = reward_data
    subset = replace(session, p0_host=session.p0_host[[0, 2]])
    onsets, label, _ = reward_onsets(raw, subset, alignment, params)
    assert np.allclose(onsets, [10, 30]) and "NI edges" in label
    offset = replace(session, p0_host=session.p0_host + .01)
    onsets, label, _ = reward_onsets(raw, offset, alignment, params)
    assert np.allclose(onsets, [10.01, 20.01, 30.01]) and "host" in label


def test_zero_variance_and_incomplete_fp_do_not_fabricate_zscore(reward_data):
    raw, session, processed, alignment, params = reward_data
    changed = processed.envelope.copy()
    changed[(processed.time_s >= 8) & (processed.time_s < 10)] = 7
    result = analyze_rewards(raw, session, replace(processed, envelope=changed), alignment, replace(params, signal="z"))
    assert result.trials[0]["fp_status"] == "included"
    assert result.trials[0]["z_status"] == "zero_baseline_variance"
    assert result.dff.numbers == [1, 2, 3]
    assert result.z.numbers == [2, 3]
    assert result.trials[0]["lick_status"] == "detected"  # Behavioral eligibility is independent.
    edge_raw = replace(raw, alignment_rises=np.array([1., 39.]))
    result = analyze_rewards(edge_raw, session, processed, alignment, replace(params, source="alignment"))
    assert all(t["fp_status"] == "window_outside_valid_FP" for t in result.trials)
    assert np.all(np.isnan(result.dff.mean))


def test_missing_piezo_gaps_and_already_high_at_reward(reward_data):
    raw, session, processed, alignment, params = reward_data
    absent = replace(session, piezo_time=np.empty(0), piezo_voltage=np.empty(0))
    result = analyze_rewards(raw, absent, processed, alignment, params)
    assert result.lick_counts.sum() == 0
    assert all(t["lick_status"] == "unavailable" for t in result.trials)
    keep = (session.piezo_time < 8.02) | (session.piezo_time > 8.08)
    missing = replace(session, piezo_time=session.piezo_time[keep], piezo_voltage=session.piezo_voltage[keep])
    result = analyze_rewards(raw, missing, processed, alignment, params)
    assert result.trials[0]["lick_status"] == "piezo_gap"
    voltage = session.piezo_voltage.copy()
    voltage[9995:10010] = .05
    result = analyze_rewards(raw, replace(session, piezo_voltage=voltage), processed, alignment, params)
    assert result.trials[0]["first_lick_latency_s"] == 0


def test_first_lick_cannot_be_reused_across_next_reward(reward_data):
    raw, session, processed, alignment, params = reward_data
    raw = replace(raw, alignment_rises=np.array([10., 11.]))
    volts = np.zeros(len(session.piezo_voltage))
    volts[11100] = .05
    result = analyze_rewards(raw, replace(session, piezo_voltage=volts), processed, alignment,
                             replace(params, source="alignment"))
    assert result.trials[0]["lick_status"] == "no_lick_before_next_reward"
    assert result.trials[1]["first_lick_latency_s"] == pytest.approx(.1)
    assert result.lick_counts.sum() == 1


def test_reward_export_and_persisted_preferences(reward_data, tmp_path):
    *inputs, params = reward_data
    result = analyze_rewards(*inputs, replace(params, signal="z"))
    export_rewards(tmp_path, result)
    exported = np.genfromtxt(tmp_path / "reward_average.csv", delimiter=",", names=True)
    assert np.allclose(exported["mean_dff_percent"], result.dff.mean)
    z = np.genfromtxt(tmp_path / "reward_average_z.csv", delimiter=",", names=True)
    assert np.allclose(z["mean_z"], result.z.mean)
    assert (tmp_path / "reward_summary.png").stat().st_size > 1000
    assert len((tmp_path / "reward_trials.csv").read_text().splitlines()) == 4
    preferences = tmp_path / "settings.json"
    save_settings(Parameters(), tmp_path, preferences, reward=result.params, channels=[1, 2, 4])
    assert load_view_settings(preferences) == (result.params, [1, 2, 4])
    save_settings(Parameters(), tmp_path, preferences)
    assert load_view_settings(preferences) == (result.params, [1, 2, 4])


def test_lick_epochs_use_native_timestamp_and_independent_fp_eligibility(reward_data, tmp_path):
    raw, session, processed, alignment, params = reward_data
    processed = replace(processed, envelope=7 + 2 * processed.time_s, edge_margin_s=9.05)
    reward = analyze_rewards(raw, session, processed, alignment, params)
    assert reward.trials[0]["fp_status"] == "window_outside_valid_FP"
    lick = analyze_licks(raw, session, processed, alignment, reward, LickParameters())
    first = lick.groups["reward_first_lick"]
    assert first.events[0]["onset_s"] == float(alignment.to_ws(session.piezo_time[10123]))
    assert first.events[1]["fp_status"] == "no_lick"
    assert first.events[2]["fp_status"] == "window_outside_valid_FP"
    assert first.dff.numbers == [1]
    assert np.allclose(first.dff.mean, 0, atol=1e-12)
    assert np.all(np.isnan(first.dff.sem))

    export_licks(tmp_path, lick)
    with (tmp_path / "reward_first_lick_average.csv").open(newline="") as stream:
        average = list(csv.DictReader(stream))
    assert all(np.isnan(float(row["sem_dff_percent"])) and row["n_events"] == "1" for row in average)
    with (tmp_path / "lick_events.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[0]["onset_s"]) == first.events[0]["onset_s"] and rows[0]["reward_trial"] == "1"
    assert rows[1]["onset_s"] == "" and rows[1]["fp_status"] == "no_lick"
    assert (tmp_path / "lick_summary.png").stat().st_size > 1000
    assert (tmp_path / "voluntary_bout_average.csv").is_file()
    assert (tmp_path / "voluntary_bout_fp_trials.csv").is_file()
    assert (tmp_path / "reward_first_lick_fp_trials.csv").read_text().splitlines()[0] == "relative_time_s,event_1_dff_percent"
    assert lick.metadata()["timing_source"].endswith("(automatic)")


def test_voluntary_bout_requires_observed_quiet_within_sweep(reward_data, tmp_path):
    raw, session, processed, alignment, params = reward_data
    ticks = np.arange(-1000, 40000)
    voltage = np.zeros(len(ticks))
    for start, end in ((0, 100), (900, 1000), (2001, 2500), (2900, 3000),
                       (3700, 3800), (5000, 5100), (6101, 6200)):
        voltage[(ticks >= start) & (ticks <= end)] = .05
    voltage[ticks == 4400] = np.inf
    keep = (ticks < 3400) | (ticks > 3600)
    np.savetxt(tmp_path / "PiezoTrace.csv", np.column_stack((ticks[keep] / 1000 - 2, voltage[keep])),
               delimiter=",", header="harp_elapsed_s,voltage_v", comments="")
    session = load_session(tmp_path)
    assert np.isnan(session.piezo_voltage).sum() == 1
    assert any("invalid voltage" in warning for warning in session.warnings)
    reward = analyze_rewards(raw, session, processed, alignment, params)
    lick = analyze_licks(raw, session, processed, alignment, reward, LickParameters())
    assert "Reward times unavailable" in lick.groups["voluntary_bout"].message
    assert lick.groups["voluntary_bout"].detected == 0
    reward = analyze_rewards(raw, session, processed, alignment, replace(params, source="none"))
    lick = analyze_licks(raw, session, processed, alignment, reward, LickParameters())
    assert np.allclose([e["onset_s"] for e in lick.groups["voluntary_bout"].events], [2.001, 6.101])
    assert lick.reward_mask_s == []
    assert lick.metadata()["reward_source_mode"] == "none"
    shorter = analyze_licks(raw, session, processed, alignment, reward, LickParameters(quiet_s=.5))
    assert np.allclose([e["onset_s"] for e in shorter.groups["voluntary_bout"].events],
                       [.9, 2.001, 5., 6.101])
    unresolved = analyze_licks(raw, session, processed, Alignment("unresolved"), reward, LickParameters())
    assert all("timing is unresolved" in g.message for g in unresolved.groups.values())


def test_voluntary_reward_mask_excludes_whole_epoch_and_keeps_bouts_intact(reward_data):
    raw, session, processed, alignment, params = reward_data
    raw = replace(raw, alignment_rises=np.array([10., 12.]))
    voltage = np.zeros(len(session.piezo_voltage))
    voltage[[4000, 6000, 7200, 16000, 17200, 19000]] = .05
    voltage[14000:14900] = .05  # A bout inside the mask.
    voltage[15000:15200] = .05  # A continuation after the mask endpoint.
    session = replace(session, piezo_voltage=voltage)
    processed = replace(processed, envelope=10 + processed.time_s)
    reward = analyze_rewards(raw, session, processed, alignment, replace(params, source="alignment"))
    lick = analyze_licks(raw, session, processed, alignment, reward, LickParameters(post_s=2))
    assert lick.reward_mask_s == [[8., 15.]]
    events = lick.groups["voluntary_bout"].events
    assert [e["onset_s"] for e in events] == pytest.approx([4, 6, 7.2, 14, 17.2, 19])
    assert [e["fp_status"] for e in events] == [
        "included", "reward_window_overlap", "reward_window_overlap",
        "reward_window_overlap", "included", "included",
    ]
    # The candidate at 16 was suppressed by the preceding activity, independent of the reward mask.
    voltage[15000:15200] = 0
    clean = analyze_licks(raw, session, processed, alignment, reward, LickParameters(post_s=2))
    touching = next(e for e in clean.groups["voluntary_bout"].events if e["onset_s"] == 16)
    assert touching["fp_status"] == "reward_window_overlap"


def test_lick_trial_budget_validation_cancellation_and_legacy_settings(reward_data, tmp_path, monkeypatch):
    raw, session, processed, alignment, params = reward_data
    reward = analyze_rewards(*reward_data)
    args = (raw, session, processed, alignment, reward)
    short = analyze_licks(*args, LickParameters(pre_s=.01))
    assert short.groups["reward_first_lick"].events[0]["fp_status"] == "insufficient_baseline_samples"
    with pytest.raises(ValueError, match="quiet duration"):
        analyze_licks(*args, LickParameters(quiet_s=float("nan")))
    cancelled = False

    def progress(message):
        nonlocal cancelled
        if message.startswith("Analyzing first lick"):
            cancelled = True

    with pytest.raises(Cancelled):
        analyze_licks(*args, LickParameters(), cancel=lambda: cancelled, progress=progress)
    monkeypatch.setattr("fp_viewer.epochs.MAX_TRIAL_SAMPLES", 100)
    with pytest.raises(ValueError, match="Lick windows are too large"):
        analyze_licks(*args, LickParameters())
    path = tmp_path / "preferences.json"
    save_settings(Parameters(), tmp_path, path, reward=params)
    assert load_lick_settings(path) == LickParameters()
    edited = LickParameters(.5, 2, 1.25, "z")
    save_settings(Parameters(), tmp_path, path, reward=replace(params, source="none"), lick=edited)
    assert load_lick_settings(path) == edited
    assert load_view_settings(path)[0] == params
    path.write_text('{"lick_analysis":{"pre_s":0.5,"post_s":2.0,"quiet_s":1.25}}')
    assert load_lick_settings(path) == LickParameters(.5, 2., 1.25, "dff")


def test_lick_signal_independent_of_reward_signal_and_exports_zscore(reward_data, tmp_path):
    raw, session, processed, alignment, params = reward_data
    reward_z = analyze_rewards(raw, session, processed, alignment, replace(params, signal="z"))
    lick_dff = analyze_licks(raw, session, processed, alignment, reward_z, LickParameters(pre_s=1., post_s=2., signal="dff"))
    assert reward_z.z is not None
    assert lick_dff.groups["reward_first_lick"].z is None
    assert lick_dff.metadata()["fp_signal"] == "dff"

    reward_dff = analyze_rewards(raw, session, processed, alignment, replace(params, signal="dff"))
    lick_z = analyze_licks(raw, session, processed, alignment, reward_dff, LickParameters(pre_s=1., post_s=2., signal="z"))
    assert reward_dff.z is None
    first = lick_z.groups["reward_first_lick"]
    assert first.z is not None and first.z.numbers == [1, 3]
    assert lick_z.metadata()["fp_signal"] == "z"
    baseline = first.z.trials[:, lick_z.time_s < 0]
    assert np.allclose(baseline.mean(axis=1), 0, atol=1e-12)
    assert np.allclose(baseline.std(axis=1, ddof=1), 1)
    assert np.allclose(first.display.mean, first.z.mean)

    export_licks(tmp_path, lick_z)
    z_avg = np.genfromtxt(tmp_path / "reward_first_lick_average_z.csv", delimiter=",", names=True)
    assert np.allclose(z_avg["mean_z"], first.z.mean)
    assert (tmp_path / "reward_first_lick_fp_trials_z.csv").read_text().splitlines()[0] == (
        "relative_time_s,event_1_z,event_3_z"
    )
    assert (tmp_path / "lick_summary.png").stat().st_size > 1000

    with pytest.raises(ValueError, match="FP signal"):
        LickParameters(signal="bad").validate()


def test_channel_display_preserves_native_spikes_scaling_and_zoom(example):
    h5, _, _, _ = example
    with h5py.File(h5, "a") as handle:
        handle["header/AIScalingCoefficients"][0] = [0, .01, 0, 0]
        handle["sweep_0001/analogScans"][0, :] = -6500
        handle["sweep_0001/analogScans"][0, 12345] = 5000
    recording = inspect_h5(h5)
    sweep = recording.sweeps[0]
    overview = read_channel_traces(recording, sweep, [1, 2, 3, 4, 5], 0, 8, max_points=100)
    assert set(overview) == {1, 2, 3, 4, 5}
    vm = overview[1]
    assert vm.label == "Ch 1 · Vm" and vm.unit == "mV"
    assert len(vm.values) <= 102
    assert np.max(vm.values) == 50 and np.min(vm.values) == -65
    assert vm.time_s[np.argmax(vm.values)] == pytest.approx(12345 / 4000)
    zoom = read_channel_traces(recording, sweep, [1], 3.08, 3.10)[1]
    assert np.allclose(np.diff(zoom.time_s), 1 / 4000)
    assert len(zoom.values) == 81
    assert np.max(zoom.values) == 50
    with pytest.raises(Cancelled):
        read_channel_traces(recording, sweep, [1], 0, 8, cancel=lambda: True)


@pytest.mark.parametrize("changes", [{"pre_s": 0}, {"post_s": -1}, {"bin_s": 0},
                                    {"bin_s": 20}, {"lick_threshold_v": float("nan")}])
def test_invalid_reward_parameters(changes):
    with pytest.raises(ValueError):
        replace(RewardParameters(), **changes).validate()
