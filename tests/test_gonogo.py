"""Unit, integration, export, and offscreen GUI tests for Go/NoGo behavioral FP analysis."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np
from PySide6 import QtCore
import pytest

from fp_viewer.data import inspect_h5, load_recording, load_session
from fp_viewer.export import export_result
from fp_viewer.gonogo import GoNoGoParameters, analyze_gonogo
from fp_viewer.gonogo_multi import (
    ALL_PHASES_KEY,
    GoNoGoEntry,
    GoNoGoSweepCache,
    MultiGoNoGoParameters,
    auto_pair_gonogo_sessions,
    compute_multi_gonogo,
    load_gonogo_dataset,
    save_gonogo_dataset,
    suggest_mouse_and_phase,
)
from fp_viewer.gonogo_multi_export import export_gonogo_multi
from fp_viewer.gui import MainWindow
from fp_viewer.processing import Parameters, demodulate
from fp_viewer.sync import align_sweep


def _make_gonogo_fixture(
    root: Path,
    name: str,
    *,
    fs: float = 2000.0,
    duration_s: float = 80.0,
    carrier_hz: float = 231.0,
    offset_s: float = 5.0,
    include_fa: bool = True,
    hit_amp: float = 0.25,
    miss_amp: float = 0.04,
    fa_amp: float = 0.15,
    cr_amp: float = -0.05,
    rr_amp: float = 0.30,
    vol_amp: float = 0.18,
    extra_leading_ws_pulse: bool = True,
) -> tuple[Path, Path]:
    """Create a synthetic WaveSurfer H5 + Go/NoGo session folder with known responses."""
    h5_dir = root / "Wavesurfer"
    sess_dir = root / "Go_NoGo" / name
    h5_dir.mkdir(parents=True, exist_ok=True)
    sess_dir.mkdir(parents=True, exist_ok=True)

    t = np.arange(int(duration_s * fs)) / fs
    envelope = np.full_like(t, 2.0)

    def _add_bump(center_ws_s: float, amp: float, sigma_s: float = 0.25) -> None:
        nonlocal envelope
        envelope = envelope + amp * np.exp(-0.5 * ((t - (center_ws_s + 0.5)) / sigma_s) ** 2)

    # Trial schedule in host time (offset_s maps host -> WS):
    # Trial 1: Go Hit (stim 5.0 -> WS 10.0, resp 5.3 -> WS 10.3)
    # Trial 2: Go Miss (stim 15.0 -> WS 20.0)
    # Trial 3: NoGo FalseAlarm (stim 25.0 -> WS 30.0, resp 25.25 -> WS 30.25) [if include_fa]
    # Trial 4: NoGo CorrectRejection (stim 35.0 -> WS 40.0)
    # Trial 5: CatchHit (stim 45.0 -> WS 50.0, is_catch=1) -> must be excluded from Hit/Miss/FA/CR
    trials_spec = [
        (1, "Go", 0, "Hit", 0.30, 5.0, 5.30, 4.5, 5.5),
        (2, "Go", 0, "Miss", None, 15.0, None, 14.5, 16.0),
    ]
    if include_fa:
        trials_spec.append((3, "NoGo", 0, "FalseAlarm", 0.25, 25.0, 25.25, 24.5, 26.0))
    else:
        trials_spec.append((3, "NoGo", 0, "CorrectRejection", None, 25.0, None, 24.5, 26.0))
    trials_spec.extend([
        (4, "NoGo", 0, "CorrectRejection", None, 35.0, None, 34.5, 36.0),
        (5, "Go", 1, "CatchHit", 0.20, 45.0, 45.20, 44.5, 45.5),
    ])

    for num, _, is_catch, resp, _, stim_h, _, _, _ in trials_spec:
        ws_stim = stim_h + offset_s
        if is_catch:
            _add_bump(ws_stim, 0.8)  # Large catch response; must NOT affect Hit/Miss/FA/CR!
        elif resp == "Hit":
            _add_bump(ws_stim, hit_amp)
        elif resp == "Miss":
            _add_bump(ws_stim, miss_amp)
        elif resp == "FalseAlarm":
            _add_bump(ws_stim, fa_amp)
        elif resp == "CorrectRejection":
            _add_bump(ws_stim, cr_amp)

    # Voluntary lick bouts in WS time:
    # - 60.0 s (host 55.0 s): well outside all trials/rewards -> INCLUDED
    # - 11.0 s (host 6.0 s): inside Trial 1 / P0 reward window -> EXCLUDED (trial_window_overlap)
    _add_bump(60.0, vol_amp)

    # Random reward (ManualReward at host 62.0 s -> WS 67.0 s, first lick at host 63.2 s -> WS 68.2 s):
    # Bump is centered at +0.5 s after the FIRST LICK (68.20 s), NOT the delivery pulse (67.00 s).
    _add_bump(68.20, rr_amp)

    fp_signal = envelope * np.sin(2.0 * np.pi * carrier_hz * t)
    do3_host = np.array([2.0, 5.3, 15.0, 25.25 if include_fa else 25.0, 35.0, 45.0, 55.0, 62.0])
    do3_ws = do3_host + offset_s
    ws_pulses = np.r_[1.0, do3_ws] if extra_leading_ws_pulse else do3_ws

    align_trace = np.zeros_like(t)
    for pulse_t in ws_pulses:
        align_trace[(t >= pulse_t) & (t < pulse_t + 0.04)] = 5.0

    scans = np.zeros((5, len(t)), dtype=np.int16)
    scans[2] = np.round(align_trace * 1000.0).astype(np.int16)
    scans[4] = np.round(fp_signal * 1000.0).astype(np.int16)

    h5_path = h5_dir / f"{name}.h5"
    with h5py.File(h5_path, "w") as f:
        h = f.create_group("header")
        h["AcquisitionSampleRate"] = [[fs]]
        h["AIChannelNames"] = [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig"]
        h["AIChannelUnits"] = [b"mV", b"mV", b"V", b"V", b"V"]
        h["IsAIChannelActive"] = np.ones((5, 1), dtype=np.uint8)
        h["AIScalingCoefficients"] = np.tile([0.0, 0.001, 0.0, 0.0], (5, 1))
        h["AIChannelScales"] = np.ones((5, 1), dtype=float)
        sw = f.create_group("sweep_0001")
        sw["analogScans"] = scans
        sw["timestamp"] = [[0.0]]

    # Write session files
    with (sess_dir / "DO3Pulses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pulse_type", "rising_host_elapsed_s", "falling_host_elapsed_s", "actual_width_ms"])
        for x in do3_host:
            w.writerow(["single", f"{x:.6f}", f"{x + 0.04:.6f}", "40.000"])

    with (sess_dir / "P0Pulses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pulse_type", "rising_host_elapsed_s", "falling_host_elapsed_s", "actual_width_ms"])
        w.writerow(["single", "2.000000", "2.040000", "40.000"])  # unlicked prime/manual pulse
        w.writerow(["single", "5.300000", "5.340000", "40.000"])  # licked reward delivery
        w.writerow(["single", "62.000000", "62.040000", "40.000"])  # licked manual reward delivery

    with (sess_dir / "ResponseStat.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["trial", "trial_type", "is_catch", "response", "reaction_time_s", "iti_s", "penalty_s", "timestamp_s"])
        for num, ttype, is_catch, resp, rt, stim_h, _, _, _ in trials_spec:
            w.writerow([num, ttype, is_catch, resp, "" if rt is None else f"{rt:.4f}", "2.000", "0.000", f"{stim_h:.4f}"])

    with (sess_dir / "GoTone_StateTransitions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["trial", "state_id", "elapsed_time_s", "harp_elapsed_s"])
        for num, ttype, is_catch, resp, _, stim_h, resp_h, t_start, t_end in trials_spec:
            w.writerow([num, "ITI", f"{t_start:.6f}", f"{t_start:.6f}"])
            w.writerow([num, "CatchTrial" if is_catch else ttype, f"{stim_h:.6f}", f"{stim_h:.6f}"])
            if resp_h is not None:
                w.writerow([num, "Lick", f"{resp_h:.6f}", f"{resp_h:.6f}"])
            w.writerow([num, resp, f"{(resp_h or t_end):.6f}", f"{(resp_h or t_end):.6f}"])
        # ManualReward rows are logged with trial=0 ~41 ms after the 40 ms TTL rising edge
        w.writerow([0, "ManualReward", "2.041000", "2.041000"])
        w.writerow([0, "ManualReward", "62.041000", "62.041000"])

    with (sess_dir / "Trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["start_host_elapsed_s", "end_host_elapsed_s", "preceding_iti_s", "status"])
        for _, _, _, _, _, _, _, t_start, t_end in trials_spec:
            w.writerow([f"{t_start:.6f}", f"{t_end:.6f}", "2.000", "completed"])

    # PiezoTrace.csv at 1000 Hz in host/harp time (t_ws - offset_s):
    # - host 5.31s: lick confirming P0 reward delivery at host 5.30s (WS 10.30s)
    # - host 6.00s (WS 11.0s): overlaps Trial 1/P0 window -> excluded from voluntary bouts
    # - host 55.00s (WS 60.0s): voluntary bout outside all trials/rewards -> included
    # - host 63.20s (WS 68.2s): first lick 1.20 s after ManualReward at host 62.00s (WS 67.0s)
    piezo_host = np.arange(0.5, duration_s - offset_s - 1.0, 0.001)
    piezo_v = np.full_like(piezo_host, 0.005)
    piezo_v[(piezo_host >= 5.31) & (piezo_host < 5.34)] = 0.35
    piezo_v[(piezo_host >= 6.0) & (piezo_host < 6.04)] = 0.35
    piezo_v[(piezo_host >= 55.0) & (piezo_host < 55.04)] = 0.40
    piezo_v[(piezo_host >= 63.20) & (piezo_host < 63.24)] = 0.38
    np.savetxt(
        sess_dir / "PiezoTrace.csv",
        np.column_stack((piezo_host, piezo_v)),
        delimiter=",",
        header="harp_elapsed_s,voltage_v",
        comments="",
        fmt="%.6f",
    )

    (sess_dir / "recording_summary.json").write_text(
        json.dumps({"program": "gonogo", "duration_s": duration_s - offset_s - 0.5}),
        encoding="utf-8",
    )
    return h5_path, sess_dir


def test_gonogo_categories_anchor_voluntary_mask_and_export(tmp_path):
    h5_path, sess_dir = _make_gonogo_fixture(tmp_path, "M1_PhaseA_0001")
    rec = inspect_h5(h5_path)
    params = Parameters(carrier_hz=231.0, lowpass_hz=10.0, output_hz=50.0, bleach_detrend=False)
    raw = load_recording(rec, "sweep_0001", params)
    sess = load_session(sess_dir)
    assert len(sess.gonogo_trials) == 5
    assert len(sess.manual_reward_host) == 2

    alignment = align_sweep(raw.alignment_rises, sess.do3_host, raw.duration, session_duration=sess.duration_s)
    assert alignment.usable and alignment.first_ws_index == 1

    processed = demodulate(raw.fp, rec.fs, params)
    gn_params = GoNoGoParameters(pre_s=1.5, post_s=3.0, signal="dff", lick_threshold_v=0.1, quiet_s=1.0)
    res = analyze_gonogo(raw, sess, processed, alignment, gn_params)

    assert res.behavior_summary["hits"] == 1
    assert res.behavior_summary["misses"] == 1
    assert res.behavior_summary["false_alarms"] == 1
    assert res.behavior_summary["correct_rejections"] == 1
    assert res.behavior_summary["n_catch"] == 1
    assert res.behavior_summary["hit_rate_pct"] == pytest.approx(50.0)
    assert res.behavior_summary["false_alarm_rate_pct"] == pytest.approx(50.0)

    # Behavioral categories always align strictly to tone onset (Hit onset = 10.0s -> peak at +0.5s)
    hit_row = next(r for r in res.trials if r["response"] == "Hit")
    assert hit_row["anchor_type"] == "tone_onset"
    assert hit_row["onset_s"] == pytest.approx(10.0)
    idx_peak = int(np.argmin(np.abs(res.time_s - 0.5)))
    assert res.groups["Hit"].dff.numbers == [1]
    assert res.groups["Hit"].dff.mean[idx_peak] == pytest.approx(12.5, abs=1.2)
    assert res.groups["Miss"].dff.mean[idx_peak] == pytest.approx(2.0, abs=0.6)
    assert res.groups["FalseAlarm"].dff.mean[idx_peak] == pytest.approx(7.5, abs=1.0)
    assert res.groups["CorrectRejection"].dff.mean[idx_peak] == pytest.approx(-2.5, abs=0.6)

    # Catch trial must be excluded from all 4 categories
    catch_row = next(r for r in res.trials if r["is_catch"])
    assert catch_row["fp_status"] == "excluded_catch_trial"

    # RewardDelivery aligns to Harp TTL (WS 10.3s, WS 67.0s) and excludes unlicked prime at WS 7.0s
    assert len(res.reward_events) == 3
    assert res.reward_events[0]["fp_status"] == "no_lick"
    assert res.reward_events[1]["fp_status"] == "included"
    assert res.reward_events[1]["onset_s"] == pytest.approx(10.3)
    assert res.reward_events[2]["fp_status"] == "included"
    assert res.groups["RewardDelivery"].dff.numbers == [2, 3]
    idx_rw_peak = int(np.argmin(np.abs(res.time_s - 0.2)))
    assert res.groups["RewardDelivery"].dff.mean[idx_rw_peak] > res.groups["RewardDelivery"].dff.mean[idx_peak]

    # RandomReward aligns strictly to first lick (WS 68.2s, NOT manual pulse 67.0s) & excludes unlicked manual #1
    assert len(res.random_reward_events) == 2
    assert res.random_reward_events[0]["fp_status"] == "no_lick"
    assert res.random_reward_events[0]["onset_s"] is None
    assert res.random_reward_events[1]["fp_status"] == "included"
    assert res.random_reward_events[1]["manual_reward_onset_s"] == pytest.approx(67.0)
    assert res.random_reward_events[1]["onset_s"] == pytest.approx(68.20, abs=0.002)
    assert res.random_reward_events[1]["first_lick_latency_s"] == pytest.approx(1.20, abs=0.002)
    assert res.groups["RandomReward"].dff.numbers == [2]
    assert res.groups["RandomReward"].detected == 2
    assert res.groups["RandomReward"].dff.mean[idx_peak] == pytest.approx(15.0, abs=1.2)

    # Voluntary lick at 11.0s and random-reward lick at 68.2s overlap reward windows; only 60.0s is included
    assert len(res.voluntary_events) == 3
    assert res.voluntary_events[0]["fp_status"] == "trial_window_overlap"
    assert res.voluntary_events[1]["fp_status"] == "included"
    assert res.voluntary_events[2]["fp_status"] == "trial_window_overlap"
    assert res.groups["VoluntaryLick"].dff.numbers == [2]
    assert res.groups["VoluntaryLick"].dff.mean[idx_peak] == pytest.approx(9.0, abs=1.0)

    # Z-score display check + single-session export check
    res_z = analyze_gonogo(
        raw, sess, processed, alignment,
        GoNoGoParameters(pre_s=1.5, post_s=3.0, signal="z", lick_threshold_v=0.1, quiet_s=1.0),
    )
    assert res_z.groups["Hit"].display is res_z.groups["Hit"].z
    assert res_z.groups["RewardDelivery"].display is res_z.groups["RewardDelivery"].z
    assert res_z.groups["RandomReward"].display is res_z.groups["RandomReward"].z

    out = export_result(tmp_path / "exports", raw, sess, processed, params, alignment, gonogo=res_z)
    for fname in (
        "gonogo_trials.csv",
        "gonogo_reward_deliveries.csv",
        "gonogo_random_rewards.csv",
        "gonogo_voluntary_licks.csv",
        "gonogo_hit_average.csv",
        "gonogo_hit_average_z.csv",
        "gonogo_rewarddelivery_average.csv",
        "gonogo_rewarddelivery_average_z.csv",
        "gonogo_randomreward_average.csv",
        "gonogo_randomreward_average_z.csv",
        "gonogo_voluntarylick_average.csv",
        "gonogo_summary.png",
        "metadata.json",
    ):
        assert (out / fname).is_file(), fname
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["gonogo_analysis"]["behavior_summary"]["hits"] == 1
    assert meta["gonogo_analysis"]["groups"]["RewardDelivery"]["included_dff"] == [2, 3]
    assert meta["gonogo_analysis"]["groups"]["RandomReward"]["included_dff"] == [2]


def test_gonogo_multi_hierarchy_cache_dataset_and_export(tmp_path):
    # Mouse 1 has 2 sessions in PhaseA (equal weight per mouse vs Mouse 2 with 1 session)
    h5_1a, s_1a = _make_gonogo_fixture(tmp_path / "m1a", "M1_PhaseA_1", hit_amp=0.20, include_fa=True)
    h5_1b, s_1b = _make_gonogo_fixture(tmp_path / "m1b", "M1_PhaseA_2", hit_amp=0.40, include_fa=False)
    h5_2a, s_2a = _make_gonogo_fixture(tmp_path / "m2a", "M2_PhaseA_1", hit_amp=0.60, include_fa=True)

    # Check suggest_mouse_and_phase with recording_settings.json
    (s_1a / "recording_settings.json").write_text(
        json.dumps({"gonogo": {"subject_id": "M1", "experiment_name": "PhaseA"}}),
        encoding="utf-8",
    )
    assert suggest_mouse_and_phase(h5_1a, s_1a) == ("M1", "PhaseA")

    entries = [
        GoNoGoEntry("e1", h5_1a, "sweep_0001", s_1a, "M1", "PhaseA", True),
        GoNoGoEntry("e2", h5_1b, "sweep_0001", s_1b, "M1", "PhaseA", True),
        GoNoGoEntry("e3", h5_2a, "sweep_0001", s_2a, "M2", "PhaseA", True),
    ]
    proc = Parameters(carrier_hz=231.0, lowpass_hz=10.0, output_hz=50.0, bleach_detrend=False)
    mparams = MultiGoNoGoParameters(
        fp_color="red", signal="dff", pre_s=1.5, post_s=3.0,
        lick_threshold_v=0.1, quiet_s=1.0, smooth_s=0.2,
    )
    cache = GoNoGoSweepCache()
    res = compute_multi_gonogo(entries, proc, mparams, cache=cache)
    assert len(cache) == 3
    assert res.mice == ["M1", "M2"]
    assert res.phases == ["PhaseA"]

    # Within-mouse M1 Hit average = mean(session1, session2); M2 Hit = 2x M1; Cohort Hit = mean(M1, M2)
    idx_peak = int(np.argmin(np.abs(res.time_s - 0.5)))
    m1_hit = res.within_mouse[("M1", ALL_PHASES_KEY, "Hit")]
    m2_hit = res.within_mouse[("M2", ALL_PHASES_KEY, "Hit")]
    assert m1_hit.session_count == 2
    assert m1_hit.dff[idx_peak] == pytest.approx(15.0, abs=1.2)
    assert m2_hit.dff[idx_peak] == pytest.approx(2.0 * m1_hit.dff[idx_peak], abs=0.2)

    cohort_hit = res.cohort[(ALL_PHASES_KEY, "Hit")]
    assert cohort_hit.n_mice("dff") == 2
    assert cohort_hit.mean_dff[idx_peak] == pytest.approx(0.5 * (m1_hit.dff[idx_peak] + m2_hit.dff[idx_peak]), abs=1e-6)
    assert cohort_hit.smoothed_mean_dff is not None
    assert res.cohort[(ALL_PHASES_KEY, "RewardDelivery")].n_mice("dff") == 2
    assert res.cohort[(ALL_PHASES_KEY, "RandomReward")].n_mice("dff") == 2

    # Cache hit on refit with changed window/smooth
    mparams2 = MultiGoNoGoParameters(
        fp_color="red", signal="z", pre_s=1.0, post_s=2.5,
        lick_threshold_v=0.1, quiet_s=1.0, smooth_s=0.0,
    )
    res2 = compute_multi_gonogo(entries, proc, mparams2, cache=cache)
    assert len(cache) == 3
    assert res2.cohort[(ALL_PHASES_KEY, "Hit")].n_mice("z") == 2

    # Dataset JSON round-trip
    ds_path = tmp_path / "gonogo_ds.json"
    save_gonogo_dataset(ds_path, entries, mparams, proc)
    loaded_entries, loaded_params, loaded_proc, warns = load_gonogo_dataset(ds_path)
    assert not warns
    assert len(loaded_entries) == 3
    assert loaded_params == mparams
    assert loaded_proc.carrier_hz == proc.carrier_hz

    # Multi-comparison export
    out_dir = export_gonogo_multi(tmp_path / "exports", res)
    for fname in (
        "entry_diagnostics.csv",
        "cohort_all_categories.csv",
        "cohort_hit.csv",
        "cohort_rewarddelivery.csv",
        "cohort_randomreward.csv",
        "within_mouse/M1__hit.csv",
        "summary_across_mice.png",
        "summary_within_mice.png",
        "metadata.json",
    ):
        assert (out_dir / fname).is_file(), fname
    assert not (out_dir / "INCOMPLETE.txt").exists()


def test_gonogo_gui_single_and_multi_workflows(app, tmp_path):
    h5_1, s_1 = _make_gonogo_fixture(tmp_path / "g1", "M1_PhaseA_1")
    h5_2, s_2 = _make_gonogo_fixture(tmp_path / "g2", "M2_PhaseA_1")

    def wait_for(predicate, timeout_s=10.0):
        deadline = QtCore.QElapsedTimer()
        deadline.start()
        while not predicate():
            app.processEvents()
            if deadline.elapsed() > timeout_s * 1000:
                raise TimeoutError("Timed out waiting for Qt state")

    window = MainWindow(h5_1, settings_path=tmp_path / "settings.json", auto_discover=False)
    try:
        window.show()
        assert window.plot_tabs.count() == 8
        assert window.plot_tabs.tabText(6) == "Go/NoGo"

        # Single-session preview mode
        rec = inspect_h5(h5_1)
        window._discovered(type(window.discovery)([rec], [type(window.discovery.sessions[0])(s_1) if window.discovery.sessions else __import__("fp_viewer.data").data.inspect_session(s_1)], []))
        window.recording_box.setCurrentIndex(1)
        window.session_box.setCurrentIndex(1)
        window.carrier.setValue(231.0)
        window.output_rate.setValue(50.0)
        window.apply()
        wait_for(lambda: window.job is None and window.gonogo_panel.result is not None)

        gn_panel = window.gonogo_panel
        assert gn_panel.result.behavior_summary["hits"] == 1
        assert "overlay" in gn_panel.plots

        # Switch to Split panels without recomputing (all 7 categories)
        gn_panel.layout_mode.setCurrentIndex(gn_panel.layout_mode.findData("split"))
        app.processEvents()
        assert len(gn_panel.plots) == 7

        # Switch to Go/NoGo Multi-Comparison mode
        window.set_mode("gonogo")
        assert window.mode_stack.currentWidget() is window.gonogo_multi_panel
        gmp = window.gonogo_multi_panel
        rec2 = inspect_h5(h5_2)
        gmp.add_recordings([
            (rec, "sweep_0001", s_1, "M1", "PhaseA"),
            (rec2, "sweep_0001", s_2, "M2", "PhaseA"),
        ])
        gmp.carrier_hz.setValue(231.0)
        gmp.output_hz.setValue(50.0)
        gmp.smooth_s.setValue(0.2)
        window.compute_gonogo_multi()
        wait_for(lambda: window.job is None and gmp.result is not None)

        assert len(gmp.result.mice) == 2
        assert gmp.within_trace_mode.isEnabled()
        gmp.across_layout_mode.setCurrentIndex(gmp.across_layout_mode.findData("split"))
        app.processEvents()
        assert len(gmp.across_plots) == 7
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_gonogo_pure_do3_markers_empty_p0_never_misclassifies_markers_as_rewards(tmp_path):
    """Empty P0Pulses.csv + pure DO3 markers must yield zero RewardDelivery events even with +35 ms offset."""
    fs = 2000.0
    duration_s = 12.0
    carrier_hz = 231.0
    offset_ws_minus_harp = 4.0
    host_to_harp_shift = 0.035
    h5_dir = tmp_path / "Wavesurfer"
    sess_dir = tmp_path / "Go_NoGo" / "M9_Harp_0001"
    h5_dir.mkdir(parents=True)
    sess_dir.mkdir(parents=True)

    t = np.arange(int(duration_s * fs)) / fs
    envelope = np.full_like(t, 2.0)
    envelope += 0.3 * np.exp(-0.5 * ((t - 6.5) / 0.25) ** 2)
    fp_signal = envelope * np.sin(2.0 * np.pi * carrier_hz * t)
    marker_harp = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    align_trace = np.zeros_like(t)
    for mp in marker_harp + offset_ws_minus_harp:
        align_trace[(t >= mp) & (t < mp + 0.1)] = 5.0
    scans = np.zeros((5, len(t)), dtype=np.int16)
    scans[2] = np.round(align_trace * 1000.0).astype(np.int16)
    scans[4] = np.round(fp_signal * 1000.0).astype(np.int16)
    h5_path = h5_dir / "M9_Harp_0001.h5"
    with h5py.File(h5_path, "w") as f:
        h = f.create_group("header")
        h["AcquisitionSampleRate"] = [[fs]]
        h["AIChannelNames"] = [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig"]
        h["AIChannelUnits"] = [b"mV", b"mV", b"V", b"V", b"V"]
        h["IsAIChannelActive"] = np.ones((5, 1), dtype=np.uint8)
        h["AIScalingCoefficients"] = np.tile([0.0, 0.001, 0.0, 0.0], (5, 1))
        h["AIChannelScales"] = np.ones((5, 1), dtype=float)
        sw = f.create_group("sweep_0001")
        sw["analogScans"] = scans
        sw["timestamp"] = [[0.0]]

    with (sess_dir / "DO3Pulses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "pulse_type", "rising_host_elapsed_s", "falling_host_elapsed_s",
            "actual_width_ms", "rising_harp_elapsed_s", "falling_harp_elapsed_s",
        ])
        for idx, mh in enumerate(marker_harp):
            w.writerow([
                "start" if idx == 0 else "periodic",
                f"{mh - host_to_harp_shift:.6f}",
                f"{mh - host_to_harp_shift + 0.1:.6f}",
                "100.000",
                f"{mh:.6f}",
                f"{mh + 0.1:.6f}",
            ])

    # Header-only P0Pulses.csv (zero rewards)
    (sess_dir / "P0Pulses.csv").write_text(
        "pulse_type,rising_host_elapsed_s,falling_host_elapsed_s,actual_width_ms,rising_harp_elapsed_s,falling_harp_elapsed_s\n",
        encoding="utf-8",
    )
    # Stimulus at harp = 2.000 (host = 1.965) -> WS onset MUST be 2.0 + 4.0 = 6.000 (using harp_elapsed_s!)
    with (sess_dir / "ResponseStat.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "trial", "trial_type", "is_catch", "response",
            "reaction_time_s", "iti_s", "penalty_s", "timestamp_s", "harp_elapsed_s",
        ])
        w.writerow([1, "NoGo", 0, "CorrectRejection", "", "1.000", "0.000", f"{2.0 - host_to_harp_shift:.4f}", "2.000000"])
    with (sess_dir / "GoTone_StateTransitions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["trial", "state_id", "elapsed_time_s", "harp_elapsed_s"])
        w.writerow([1, "ITI", f"{1.2 - host_to_harp_shift:.6f}", "1.200000"])
        w.writerow([1, "NoGo", f"{2.0 - host_to_harp_shift:.6f}", "2.000000"])
        w.writerow([1, "CorrectRejection", f"{3.0 - host_to_harp_shift:.6f}", "3.000000"])
    with (sess_dir / "Trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["start_host_elapsed_s", "end_host_elapsed_s", "preceding_iti_s", "status", "start_harp_elapsed_s", "end_harp_elapsed_s"])
        w.writerow([f"{1.2 - host_to_harp_shift:.6f}", f"{3.0 - host_to_harp_shift:.6f}", "1.000", "completed", "1.200000", "3.000000"])

    piezo_t = np.arange(0.5, 7.5, 0.001)
    np.savetxt(
        sess_dir / "PiezoTrace.csv",
        np.column_stack((piezo_t, np.full_like(piezo_t, 0.005))),
        delimiter=",",
        header="harp_elapsed_s,voltage_v",
        comments="",
    )
    (sess_dir / "recording_summary.json").write_text(
        json.dumps({"program": "gonogo", "duration_s": 7.5, "do3": {"enabled": True, "marker_mode": True}}),
        encoding="utf-8",
    )

    rec = inspect_h5(h5_path)
    params = Parameters(carrier_hz=carrier_hz, lowpass_hz=10.0, output_hz=50.0, bleach_detrend=False)
    raw = load_recording(rec, "sweep_0001", params)
    sess = load_session(sess_dir)
    assert sess.clock_domain == "harp"
    assert sess.do3_is_pure_markers is True
    alignment = align_sweep(raw.alignment_rises, sess.do3_host, raw.duration, session_duration=sess.duration_s)
    assert alignment.usable
    processed = demodulate(raw.fp, rec.fs, params)
    res = analyze_gonogo(raw, sess, processed, alignment, GoNoGoParameters(pre_s=1.5, post_s=2.0, signal="dff"))
    assert len(res.reward_events) == 0
    assert res.groups["CorrectRejection"].detected == 1
    assert res.trials[0]["onset_s"] == pytest.approx(6.0, abs=1e-4)

