"""Tests for whole-sweep double-exponential bleach detrending before event alignment."""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
from PySide6 import QtCore, QtWidgets
import pytest

from fp_viewer.data import RawRecording, Recording, SessionData, SoundTrial, Sweep
from fp_viewer.epochs import fit_sweep_bleach_detrend
from fp_viewer.export import export_result
from fp_viewer.gui import MainWindow
from fp_viewer.licks import LickParameters, analyze_licks
from fp_viewer.pipeline import Pipeline
from fp_viewer.processing import Cancelled, Parameters, Processed
from fp_viewer.rewards import RewardParameters, analyze_rewards
from fp_viewer.settings import load_settings, save_settings
from fp_viewer.sync import align_sound_sweep, manual_alignment
from fp_viewer.tones import ToneParameters, analyze_tones
from test_gui import wait_for
from test_interleaved_ttl import _make_pulse_train, _write_ttl_h5


def test_sweep_bleach_detrend_recovers_events_and_handles_edge_cases():
    rate = 50.0
    duration_s = 300.0
    times = np.arange(int(duration_s * rate)) / rate

    # Ground-truth bi-exponential bleaching dropping >55% from t=0 to t=260 s.
    bleach_true = 1.2 * np.exp(-times / 18.0) + 0.8 * np.exp(-times / 180.0) + 1.0
    event_onsets = np.array([20.0, 260.0])
    modulation = np.ones_like(times)
    for onset in event_onsets:
        active = (times >= onset) & (times < onset + 3.0)
        modulation[active] = 1.15
    envelope = bleach_true * modulation

    processed_raw = Processed(times, envelope, rate, edge_margin_s=0.5)
    sb = fit_sweep_bleach_detrend(processed_raw, duration_s)
    assert sb is not None
    assert sb.fit_r2 > 0.99
    assert sb.fit_params["C"] == pytest.approx(1.0, abs=0.15)
    interior = (times >= 0.5) & (times <= duration_s - 0.5)
    # Detrended trace restores constant baseline across early and late sweep times.
    pre_early = sb.detrended_envelope[(times >= 10.0) & (times < 19.5)]
    pre_late = sb.detrended_envelope[(times >= 250.0) & (times < 259.5)]
    assert np.median(pre_early) == pytest.approx(sb.reference_f0, rel=0.015)
    assert np.median(pre_late) == pytest.approx(sb.reference_f0, rel=0.015)

    encoded = json.dumps(sb.metadata(), allow_nan=False)
    assert "exp2_offset" in encoded

    detrended_proc = replace(processed_raw, sweep_bleach=sb)
    recording = Recording(
        path=pytest.importorskip("pathlib").Path("synthetic.h5"),
        fs=20_000.0,
        names=["Cell", "LFP", "Harp", "Syringe", "FP"],
        units=["mV", "mV", "V", "V", "V"],
        active=[0, 1, 2, 3, 4],
        clock=None,
        sweeps=[Sweep("sweep_0001", int(duration_s * 20_000), 0.0, False)],
    )
    raw = RawRecording(
        recording=recording,
        sweep=recording.sweeps[0],
        fp=np.empty(0),
        alignment_intervals=np.column_stack((event_onsets, event_onsets + 0.1)),
        alignment_rises=event_onsets,
        syringe_intervals=np.empty((0, 2)),
        params=Parameters(),
    )
    piezo_t = np.arange(0.0, duration_s, 0.01)
    piezo_v = np.where((np.abs(piezo_t - 20.5) < 0.05) | (np.abs(piezo_t - 260.5) < 0.05), 0.2, 0.0)
    session = SessionData(
        path=None,
        do3_host=event_onsets,
        do3_fall_host=event_onsets + 5.0,
        piezo_time=piezo_t,
        piezo_voltage=piezo_v,
        sound_trials=[
            SoundTrial(1, 10, 20.0, 25.0, "completed"),
            SoundTrial(2, 11, 260.0, 265.0, "completed"),
        ],
    )
    alignment = manual_alignment(0.0, 0.0)

    reward = analyze_rewards(
        raw, session, detrended_proc, alignment,
        RewardParameters(source="alignment", pre_s=5.0, post_s=6.0, bin_s=1.0),
    )
    assert reward.sweep_bleach_detrend is True
    assert reward.metadata()["sweep_bleach_detrend"] is True
    assert reward.dff.numbers == [1, 2]
    assert np.allclose(reward.dff.mean[reward.time_s < -0.1], 0.0, atol=0.3)
    assert float(np.max(reward.dff.mean[(reward.time_s >= 0.5) & (reward.time_s <= 2.5)])) == pytest.approx(15.0, abs=0.4)

    lick = analyze_licks(raw, session, detrended_proc, alignment, reward, LickParameters(pre_s=1.0, post_s=3.0))
    assert lick.sweep_bleach_detrend is True
    assert lick.metadata()["sweep_bleach_detrend"] is True
    assert lick.groups["reward_first_lick"].dff.numbers == [1, 2]

    tones = analyze_tones(
        raw, session, detrended_proc, alignment,
        ToneParameters(pre_s=5.0, post_s=6.0, fp_color="red"),
    )
    assert tones.sweep_bleach_detrend is True
    assert tones.metadata()["sweep_bleach_detrend"] is True
    assert tones.groups[10].numbers == [1]
    assert tones.groups[11].numbers == [2]
    assert float(np.max(tones.groups[10].mean[(tones.time_s >= 0.5) & (tones.time_s <= 2.5)])) == pytest.approx(15.0, abs=0.4)
    assert float(np.max(tones.groups[11].mean[(tones.time_s >= 0.5) & (tones.time_s <= 2.5)])) == pytest.approx(15.0, abs=0.4)

    # Edge cases: flat non-bleaching signal -> constant asymptote (no amplification of noise)
    flat_proc = Processed(times, np.full_like(times, 2.5), rate, 0.5)
    flat_sb = fit_sweep_bleach_detrend(flat_proc, duration_s)
    assert flat_sb is not None
    assert flat_sb.fit_params["A1"] == 0.0 and flat_sb.fit_params["A2"] == 0.0
    assert np.allclose(flat_sb.detrended_envelope, 2.5)
    encoded_flat = json.dumps(flat_sb.metadata(), allow_nan=False)
    assert "null" in encoded_flat  # tau1_s / tau2_s = inf serialized safely as null

    # Non-positive signal -> None; short signal -> None; cancellation -> Cancelled
    assert fit_sweep_bleach_detrend(Processed(times, np.full_like(times, -0.5), rate, 0.0), duration_s) is None
    assert fit_sweep_bleach_detrend(Processed(times[:5], np.ones(5), rate, 0.0), 0.1) is None
    with pytest.raises(Cancelled):
        fit_sweep_bleach_detrend(processed_raw, duration_s, cancel=lambda: True)


def test_pipeline_gui_overview_and_export_with_sweep_bleach_detrend(app, tmp_path, monkeypatch):
    fs = 10_000.0
    duration_s = 30.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs

    green_on = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=0.0) > 2.5
    bleach = 1.5 * np.exp(-t / 12.0) + 1.0
    event = np.where((t >= 12.0) & (t < 13.5), 1.25, 1.0)
    green_fp = np.where(green_on, 0.2 + bleach * event, 0.2)

    harp = np.zeros(n_samples)
    harp[(t >= 12.0) & (t < 12.1)] = 5.0
    syringe = np.zeros(n_samples)
    syringe[(t >= 12.0) & (t < 13.0)] = 5.0

    signals = np.vstack([np.zeros(n_samples), np.zeros(n_samples), harp, syringe, green_fp])
    h5 = _write_ttl_h5(
        tmp_path / "bleach_detrend_green.h5",
        fs,
        [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Green_Sig"],
        [b"mV", b"mV", b"V", b"V", b"V"],
        signals,
    )
    settings_path = tmp_path / "settings.json"
    params = Parameters(
        red_enabled=False,
        green_enabled=True,
        processing_mode="interleaved_ttl",
        green_channel=5,
        green_ttl_channel=0,
        ttl_period_ms=20.0,
        ttl_pulse_ms=5.0,
        green_ttl_delay_ms=0.0,
        ttl_skip_ms=2.0,
        ttl_avg_ms=3.0,
        ttl_dark_skip_ms=2.0,
        ttl_dark_avg_ms=3.0,
        ttl_subtract_dark=True,
        bleach_detrend=True,
    )
    save_settings(params, h5, settings_path)
    assert load_settings(settings_path)[0].bleach_detrend is True

    # Pipeline caching & isolation between bleach_detrend True/False
    rec = pytest.importorskip("fp_viewer.data").inspect_h5(h5)
    pipe = Pipeline()
    p1 = pipe.run(rec, "sweep_0001", None, params)
    assert p1.green_processed.sweep_bleach is not None
    p2 = pipe.run(rec, "sweep_0001", None, replace(params, vm_channel=2))
    assert p2.green_processed is p1.green_processed
    p_off = pipe.run(rec, "sweep_0001", None, replace(params, bleach_detrend=False))
    assert p_off.green_processed.sweep_bleach is None

    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    window = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    window.resize(1380, 940)
    window.show()
    try:
        assert window.bleach_detrend_check.isChecked()
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)

        # Overview plots dashed bleach fit curve while keeping raw un-detrended green_envelope
        assert window.curves["bleach_green"].isVisible()
        bx, by = window.curves["bleach_green"].getData()
        assert len(bx) == len(window.preview.green_processed.time_s)
        assert np.allclose(by, window.preview.green_processed.sweep_bleach.bleach_curve)
        assert "sweep bleach fit" in window.diagnostics.toPlainText().lower()

        # Per-tab baseline_mode is locked when sweep bleach detrending is active
        assert not window.reward_panel.baseline_mode.isEnabled()
        assert not window.tone_panel.baseline_mode.isEnabled()

        # Run Reward analysis with Alignment events -> uses sweep bleach detrending
        window.reward_panel.source.setCurrentIndex(window.reward_panel.source.findData("alignment"))
        window.reward_panel.pre.setValue(3.0)
        window.reward_panel.post.setValue(4.0)
        window.reward_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert window.reward_result is not None
        assert window.reward_result.sweep_bleach_detrend is True
        peak = float(np.max(window.reward_result.dff.mean[(window.reward_result.time_s >= 0.3) & (window.reward_result.time_s <= 1.3)]))
        assert peak == pytest.approx(25.0, abs=1.5)

        # Infusion bleaching stays pre-infusion only (fitted on un-detrended green_processed.envelope)
        window.bleach_panel.color.setCurrentIndex(window.bleach_panel.color.findData("green"))
        window.bleach_panel.model.setCurrentIndex(window.bleach_panel.model.findData("exp2_offset"))
        window.bleach_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert window.bleach_panel.result is not None
        assert np.allclose(window.bleach_panel.result.envelope, window.preview.green_processed.envelope)
        assert window.bleach_panel.result.fit_end_s <= 12.05

        # Export writes sweep_bleach metadata and summary plots
        window.export()
        wait_for(lambda: window.job is None)
        export_dir, = (tmp_path / "exports").iterdir()
        meta = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["parameters"]["bleach_detrend"] is True
        assert meta["fp_channels"]["green"]["sweep_bleach"]["model"] == "exp2_offset"
        assert meta["reward_analysis"]["sweep_bleach_detrend"] is True
        assert (export_dir / "green_preview.png").stat().st_size > 1000
        assert (export_dir / "reward_summary.png").stat().st_size > 1000

        # Unchecking bleach_detrend_check and applying clears overlay and restores per-trial baseline controls
        window.bleach_detrend_check.setChecked(False)
        assert window.dirty
        window.apply()
        wait_for(lambda: window.job is None)
        assert not window.curves["bleach_green"].isVisible()
        assert window.reward_panel.baseline_mode.isEnabled()
        assert window.tone_panel.baseline_mode.isEnabled()
        window.reward_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert window.reward_result is not None
        assert window.reward_result.sweep_bleach_detrend is False
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
