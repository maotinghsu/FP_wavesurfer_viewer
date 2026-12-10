"""Comprehensive numerical, pipeline, GUI, multi-infusion, and export tests for Interleaved TTL FP."""
from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path

import h5py
import numpy as np
from PySide6 import QtCore, QtWidgets
from pyqtgraph.exporters import ImageExporter, MatplotlibExporter, SVGExporter
import pytest

from fp_viewer.data import inspect_h5
from fp_viewer.export import export_result
from fp_viewer.gui import MainWindow
from fp_viewer.plot_export import install_plot_export_fixes
from fp_viewer.infusion_bleach import InfusionBleachParameters, analyze_infusion_bleach
from fp_viewer.infusion_multi import (
    InfusionEntry,
    MultiInfusionParameters,
    MultiSweepCache,
    compute_multi_infusions,
    load_dataset,
    save_dataset,
)
from fp_viewer.infusion_multi_export import export_infusion_multi
from fp_viewer.infusion_multi_view import InfusionMultiPanel
from fp_viewer.pipeline import Pipeline
from fp_viewer.processing import Cancelled, Parameters, extract_interleaved_ttl
from fp_viewer.rewards import RewardParameters, analyze_rewards
from fp_viewer.settings import load_settings, save_settings
from fp_viewer.visual_check import wait_for


def _write_ttl_h5(
    path: Path,
    fs: float,
    channel_names: list[bytes],
    channel_units: list[bytes],
    signals: np.ndarray,
    *,
    sweep_name: str = "sweep_0001",
    scale: float = 0.001,
) -> Path:
    n_ch = len(channel_names)
    assert signals.shape[0] == n_ch
    with h5py.File(path, "w") as f:
        h = f.create_group("header")
        h["AcquisitionSampleRate"] = [[fs]]
        h["AIChannelNames"] = np.asarray(channel_names)
        h["AIChannelUnits"] = np.asarray(channel_units)
        h["IsAIChannelActive"] = np.ones((n_ch, 1))
        h["AIScalingCoefficients"] = np.tile([0.0, scale, 0.0, 0.0], (n_ch, 1))
        h["AIChannelScales"] = np.ones((n_ch, 1))
        h["ClockAtRunStart"] = np.asarray([[2026], [12], [6], [10], [0], [0]])
        s = f.create_group(sweep_name)
        s["analogScans"] = np.rint(signals / scale).astype(np.int32)
        s["timestamp"] = [[0.0]]
    return path


def _make_pulse_train(
    n_samples: int,
    fs: float,
    period_ms: float,
    width_ms: float,
    offset_ms: float = 0.0,
    high_v: float = 5.0,
) -> np.ndarray:
    period_n = int(round(period_ms * 1e-3 * fs))
    width_n = int(round(width_ms * 1e-3 * fs))
    offset_n = int(round(offset_ms * 1e-3 * fs))
    ttl = np.zeros(n_samples, dtype=float)
    for start in range(offset_n, n_samples, period_n):
        ttl[start:min(n_samples, start + width_n)] = high_v
    return ttl


def test_ao_schedule_50hz_25pct_skip_2ms_avg_3ms_and_dark_noise():
    fs = 20_000.0
    duration_s = 6.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs

    # 50 Hz (20 ms period), 25% duty cycle (5 ms ON) starting directly at t = 0 ms.
    dark_offset = 0.35
    rng = np.random.default_rng(7)
    dark_noise_sd = 0.02
    values = dark_offset + rng.normal(0.0, dark_noise_sd, n_samples)

    true_fluo = 2.4 + 0.35 * np.sin(2.0 * np.pi * 0.5 * t)
    period_n = int(round(0.020 * fs))
    skip_n = int(round(0.002 * fs))
    width_n = int(round(0.005 * fs))
    for start in range(0, n_samples, period_n):
        if start + width_n > n_samples:
            break
        spike_t = np.arange(skip_n) / fs
        values[start:start + skip_n] += 5.0 * np.exp(-spike_t / 0.0003)
        values[start + skip_n:start + width_n] += true_fluo[start + skip_n:start + width_n]

    params = Parameters(
        red_enabled=False,
        green_enabled=True,
        processing_mode="interleaved_ttl",
        green_channel=6,
        green_ttl_channel=0,  # AO schedule (same channel as FP modulation)
        ttl_period_ms=20.0,
        ttl_pulse_ms=5.0,
        green_ttl_delay_ms=0.0,
        ttl_skip_ms=2.0,
        ttl_avg_ms=3.0,
        ttl_dark_skip_ms=2.0,
        ttl_dark_avg_ms=3.0,
        ttl_subtract_dark=True,
    )
    res_sub = extract_interleaved_ttl(values, None, fs, params, color="green")
    assert res_sub.edge_margin_s == 0.0
    assert res_sub.output_hz == pytest.approx(50.0, rel=1e-6)
    assert res_sub.on_windows_s is not None and res_sub.on_windows_s.shape == (300, 2)
    assert res_sub.dark_windows_s is not None and res_sub.dark_windows_s.shape == (300, 2)
    assert np.allclose(res_sub.on_windows_s[:2], [[0.002, 0.005], [0.022, 0.025]], atol=1e-12)
    assert np.allclose(res_sub.dark_windows_s[:2], [[0.007, 0.010], [0.027, 0.030]], atol=1e-12)
    assert res_sub.ttl_info is not None
    ti = res_sub.ttl_info
    assert ti.timing_source == "ao_schedule"
    assert ti.pulse_count == 300
    assert ti.median_pulse_rate_hz == pytest.approx(50.0, rel=1e-6)
    assert ti.median_pulse_width_ms == pytest.approx(5.0, rel=1e-6)
    assert ti.median_duty_cycle_pct == pytest.approx(25.0, rel=1e-6)
    assert ti.dark_subtracted is True
    assert ti.dark_mean == pytest.approx(dark_offset, abs=0.005)
    assert ti.dark_sample_sd == pytest.approx(dark_noise_sd, abs=0.003)
    assert ti.dark_cycle_sd == pytest.approx(dark_noise_sd / np.sqrt(60.0), abs=0.0015)

    expected_on = 2.4 + 0.35 * np.sin(2.0 * np.pi * 0.5 * res_sub.time_s)
    assert np.sqrt(np.mean((res_sub.envelope - expected_on) ** 2)) < 0.005

    res_raw = extract_interleaved_ttl(
        values, None, fs, replace(params, ttl_subtract_dark=False), color="green"
    )
    assert res_raw.ttl_info.dark_subtracted is False
    assert np.allclose(res_raw.envelope, res_raw.raw_on)
    assert np.allclose(res_raw.envelope - res_sub.envelope, res_raw.dark_mean)


def test_dual_ao_schedule_immune_to_crosstalk_and_excludes_partner_from_dark():
    fs = 20_000.0
    duration_s = 2.0
    n_samples = int(fs * duration_s)

    green_mask = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=0.0) > 2.5
    red_mask = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=10.0) > 2.5

    green_dark = 0.25
    red_dark = 0.40
    green_sig = np.full(n_samples, green_dark)
    green_sig[green_mask] += 3.0
    green_sig[red_mask] += 1.8  # Cross-talk during Red LED ON

    red_sig = np.full(n_samples, red_dark)
    red_sig[red_mask] += 2.0
    red_sig[green_mask] += 7.0  # Strong Green bleed-through onto Red detector!

    params = Parameters(
        red_enabled=True,
        green_enabled=True,
        processing_mode="interleaved_ttl",
        fp_channel=5,
        green_channel=6,
        red_ttl_channel=0,
        green_ttl_channel=0,
        ttl_period_ms=20.0,
        ttl_pulse_ms=5.0,
        green_ttl_delay_ms=0.0,
        red_ttl_delay_ms=10.0,
        ttl_skip_ms=2.0,
        ttl_avg_ms=3.0,
        ttl_dark_skip_ms=2.0,
        ttl_dark_avg_ms=3.0,
        ttl_subtract_dark=True,
    )
    green_out = extract_interleaved_ttl(green_sig, None, fs, params, color="green", other_delays_ms=(10.0,))
    red_out = extract_interleaved_ttl(red_sig, None, fs, params, color="red", other_delays_ms=(0.0,))

    assert green_out.ttl_info.dark_mean == pytest.approx(green_dark, abs=1e-9)
    assert np.allclose(green_out.envelope, 3.0)
    assert np.allclose(green_out.on_windows_s[0], [0.002, 0.005], atol=1e-12)
    assert np.allclose(green_out.dark_windows_s[0], [0.007, 0.010], atol=1e-12)
    assert red_out.ttl_info.dark_mean == pytest.approx(red_dark, abs=1e-9)
    assert np.allclose(red_out.envelope, 2.0)
    assert np.allclose(red_out.on_windows_s[0], [0.012, 0.015], atol=1e-12)
    assert np.allclose(red_out.dark_windows_s[0], [0.017, 0.020], atol=1e-12)

    # Setting red_ttl_channel == fp_channel (5) and green_ttl_channel == green_channel (6)
    # explicitly also validates and runs in AO schedule mode.
    same_ch_params = replace(params, red_ttl_channel=5, green_ttl_channel=6)
    same_ch_params.validate(fs)
    red_same = extract_interleaved_ttl(red_sig, None, fs, same_ch_params, color="red", other_delays_ms=(0.0,))
    assert red_same.ttl_info.timing_source == "ao_schedule"
    assert np.allclose(red_same.envelope, 2.0)


def test_external_ttl_channel_and_custom_periods_and_edge_cases():
    fs = 10_000.0
    n_samples = int(fs * 2.0)
    # Optional external AI TTL channel at 25 Hz (40 ms period), 10 ms ON pulse starting at 2 ms.
    ttl = _make_pulse_train(n_samples, fs, period_ms=40.0, width_ms=10.0, offset_ms=2.0)
    ttl[:50] = 5.0  # Startup boundary-high dropped in external TTL mode
    ttl[-40:] = 5.0  # Truncated tail pulse dropped

    values = np.full(n_samples, 0.5)
    period_n = int(round(0.040 * fs))
    offset_n = int(round(0.002 * fs))
    for start in range(offset_n, n_samples - 100, period_n):
        values[start:start + 30] = 9.0
        values[start + 30:start + 90] = 2.0

    params = Parameters(
        red_enabled=False,
        green_enabled=True,
        processing_mode="interleaved_ttl",
        green_channel=5,
        green_ttl_channel=6,
        ttl_period_ms=40.0,
        ttl_pulse_ms=10.0,
        ttl_skip_ms=3.0,
        ttl_avg_ms=6.0,
        ttl_dark_skip_ms=4.0,
        ttl_dark_avg_ms=0.0,  # Full dark
        ttl_subtract_dark=True,
    )
    out = extract_interleaved_ttl(values, ttl, fs, params, color="green")
    assert out.ttl_info.timing_source == "external_ttl"
    assert out.output_hz == pytest.approx(25.0, rel=1e-4)
    assert out.ttl_info.dropped_pulses >= 2
    assert out.ttl_info.dark_mean == pytest.approx(0.5, abs=1e-9)
    assert np.allclose(out.envelope, 1.5)
    assert np.allclose(out.on_windows_s[0], [0.045, 0.051], atol=1e-12)
    assert np.allclose(out.dark_windows_s[0], [0.056, 0.082], atol=1e-12)

    # Validation & error cases
    with pytest.raises(ValueError, match="Enable at least one FP channel"):
        Parameters(red_enabled=False, green_enabled=False).validate(fs)
    with pytest.raises(ValueError, match="separate header channel"):
        Parameters(red_enabled=False, green_enabled=True, processing_mode="interleaved_ttl",
                   green_channel=5, green_ttl_channel=3).validate(fs)
    with pytest.raises(ValueError, match="Skip after rise"):
        Parameters(red_enabled=False, green_enabled=True, processing_mode="interleaved_ttl",
                   ttl_pulse_ms=5.0, ttl_skip_ms=5.0).validate(fs)
    with pytest.raises(ValueError, match="non-finite"):
        bad = values.copy()
        bad[100] = np.nan
        extract_interleaved_ttl(bad, None, fs, replace(params, green_ttl_channel=0), color="green")
    with pytest.raises(ValueError, match="No dark intervals"):
        extract_interleaved_ttl(values, np.r_[0.0, np.full(n_samples - 1, 5.0)], fs, params, color="green")
    unsub = extract_interleaved_ttl(
        values, np.r_[0.0, np.full(n_samples - 1, 5.0)], fs,
        replace(params, ttl_subtract_dark=False), color="green",
    )
    assert np.all(np.isnan(unsub.dark_mean))
    encoded_unsub = json.dumps(unsub.ttl_info.metadata(), allow_nan=False)
    assert "NaN" not in encoded_unsub and "Infinity" not in encoded_unsub
    with pytest.raises(Cancelled):
        extract_interleaved_ttl(values, None, fs, replace(params, green_ttl_channel=0), color="green", cancel=lambda: True)


def test_green_only_5ch_ao_schedule_pipeline_gui_analyses_and_export(app, tmp_path, monkeypatch):
    fs = 20_000.0
    duration_s = 12.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs

    # 5-channel H5 (same layout as rig without Red or external TTL):
    # 1=Cell, 2=LFP, 3=Harp, 4=Syringe, 5=FP_Green_Sig
    green_on = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=0.0) > 2.5
    true_trace = 0.2 + 2.0 * np.exp(-t / 40.0) + 0.5 * np.exp(-((t - 5.2) ** 2) / 0.15)
    green_fp = np.full(n_samples, 0.2)
    green_fp[green_on] = true_trace[green_on]

    harp = np.zeros(n_samples)
    harp[(t >= 5.0) & (t < 5.1)] = 5.0
    syringe = np.zeros(n_samples)
    syringe[(t >= 5.0) & (t < 6.0)] = 5.0

    signals = np.vstack([
        0.1 * np.sin(2 * np.pi * 10 * t),
        0.05 * np.cos(2 * np.pi * 4 * t),
        harp,
        syringe,
        green_fp,
    ])
    h5 = _write_ttl_h5(
        tmp_path / "green_only_ao.h5",
        fs,
        [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Green_Sig"],
        [b"mV", b"mV", b"V", b"V", b"V"],
        signals,
    )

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
    )
    settings_path = tmp_path / "settings.json"
    save_settings(params, h5, settings_path)
    loaded_params, _ = load_settings(settings_path)
    assert loaded_params == params

    rec = inspect_h5(h5)
    preview = Pipeline().run(rec, "sweep_0001", None, params)
    assert preview.processed is None
    assert preview.green_processed is not None
    assert preview.primary_processed() is preview.green_processed

    rew = analyze_rewards(
        preview.raw, preview.session, preview.green_processed, preview.alignment,
        RewardParameters(source="alignment", pre_s=2.0, post_s=3.0, fp_color="green"),
    )
    assert rew.dff.numbers == [1]
    assert np.max(rew.dff.mean[rew.time_s > 0]) > 15.0

    bleach = analyze_infusion_bleach(
        preview,
        InfusionBleachParameters(model="linear", fp_color="green", baseline_window="auto_pre_infusion"),
    )
    assert np.max(bleach.dff) > 15.0

    export_dir = export_result(
        tmp_path / "exports", preview.raw, preview.session, preview.processed,
        preview.params, preview.alignment, green=preview.green_processed,
        reward=rew, infusion_bleach=bleach,
    )
    assert not (export_dir / "processed.csv").exists()
    assert (export_dir / "processed_green.csv").exists()
    assert (export_dir / "green_preview.png").exists()
    with (export_dir / "processed_green.csv").open("r", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    assert header == ["time_s", "envelope", "raw_on", "dark_mean", "dark_sd", "syringe_high", "piezo_v", "filter_edge"]
    meta = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["processing_mode"] == "interleaved_ttl"
    assert meta["fp_channels"]["red"] is None
    assert meta["fp_channels"]["green"]["ttl_source"] == "ao_schedule"
    assert meta["fp_channels"]["green"]["ttl_channel"] is None
    assert meta["fp_channels"]["green"]["ttl_diagnostics"]["pulse_count"] == 600

    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    window = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        assert window.processing_mode.currentData() == "interleaved_ttl"
        assert not window.red_enabled.isChecked()
        assert window.green_enabled.isChecked()
        # Setting Green TTL equal to Green FP (5) also keeps AO schedule enabled and applies cleanly.
        window.extra_channels["green_ttl_channel"].setValue(5)
        assert window.ttl_period_ms.isEnabled()
        assert not window.ttl_threshold.isEnabled()
        window.extra_channels["green_ttl_channel"].setValue(0)
        window.apply()
        wait_for(lambda: window.job is None)
        assert window.preview is not None
        assert window.preview.processed is None
        assert window.preview.green_processed is not None
        assert window.reward_panel.fp_color.currentData() == "green"
        assert window.tone_panel.color.currentData() == "green"
        assert window.bleach_panel.color.currentData() == "green"
        window.overview_checks["dark"].setChecked(True)
        assert window.plots["dark"].isVisible()
        assert not window.plots["envelope"].isVisible()
        assert window.plots["green_envelope"].isVisible()
        window.raw_check.setChecked(True)
        window.fit_traces()
        assert "ao schedule" in window.diagnostics.toPlainText().lower()
        assert "50 Hz" in window.diagnostics.toPlainText()
        window.export()
        wait_for(lambda: window.job is None)
        assert "Export saved" in window.status_label.text()
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_infusion_multi_interleaved_ttl_cache_roundtrip_and_ui(app, tmp_path):
    fs = 10_000.0
    duration_s = 15.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs
    green_on = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=0.0) > 2.5
    syringe = np.zeros(n_samples)
    syringe[(t >= 6.0) & (t < 7.0)] = 5.0

    def make_file(name: str, amp: float) -> Path:
        fp = np.full(n_samples, 0.3)
        base = 2.0 * np.exp(-t / 80.0) + amp * (t >= 6.0)
        fp[green_on] = 0.3 + base[green_on]
        sig = np.vstack([np.zeros(n_samples), np.zeros(n_samples), np.zeros(n_samples), syringe, fp])
        return _write_ttl_h5(
            tmp_path / name,
            fs,
            [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Green_Sig"],
            [b"mV", b"mV", b"V", b"V", b"V"],
            sig,
        )

    drug_h5 = make_file("M1_Cocaine.h5", 0.8)
    sham_h5 = make_file("M1_Saline.h5", 0.0)

    proc = Parameters(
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
    )
    mp = MultiInfusionParameters(
        analysis_mode="bleach",
        fp_color="green",
        model="linear",
        baseline_window="auto_pre_infusion",
        reference_drug="Saline",
        show_subtracted=True,
    )
    entries = [
        InfusionEntry("e1", drug_h5, "sweep_0001", "M1", "Cocaine", True),
        InfusionEntry("e2", sham_h5, "sweep_0001", "M1", "Saline", True),
    ]
    cache = MultiSweepCache()
    res = compute_multi_infusions(entries, proc, mp, cache=cache)
    assert len(cache) == 2
    assert all(er.status == "included" and er.ttl_info is not None for er in res.entries)
    assert res.subtracted_summaries["Cocaine"].mean_dff[-1] > 30.0

    res2 = compute_multi_infusions(entries, replace(proc, ttl_skip_ms=1.0), mp, cache=cache)
    assert len(cache) == 4
    assert res2.entries[0].ttl_info.skip_ms == 1.0

    ds_path = tmp_path / "ttl_dataset.json"
    save_dataset(ds_path, entries, mp, proc)
    loaded_entries, loaded_mp, loaded_proc, warnings = load_dataset(ds_path)
    assert not warnings
    assert loaded_proc == proc
    assert loaded_mp == mp
    assert len(loaded_entries) == 2

    out_dir = export_infusion_multi(tmp_path / "multi_exports", res)
    with (out_dir / "entry_fit_diagnostics.csv").open("r", encoding="utf-8") as handle:
        diag_header = next(csv.reader(handle))
    assert "ttl_pulse_rate_hz" in diag_header
    assert "ttl_dark_mean" in diag_header
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["entries"][0]["ttl_diagnostics"]["timing_source"] == "ao_schedule"

    panel = InfusionMultiPanel(proc, mp)
    panel.show()
    try:
        assert panel.processing_mode.currentData() == "interleaved_ttl"
        assert panel.ttl_period_ms.isVisible()
        assert not panel.carrier_hz.isVisible()
        assert panel.processing_parameters() == proc
        panel.processing_mode.setCurrentIndex(panel.processing_mode.findData("demodulation"))
        assert not panel.ttl_period_ms.isVisible()
        assert panel.carrier_hz.isVisible()
    finally:
        panel.close()
        panel.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_mainwindow_startup_with_saved_same_channel_ttl_settings(app, tmp_path, capsys):
    settings_path = tmp_path / "settings.json"
    saved_params = Parameters(
        red_enabled=True,
        green_enabled=True,
        processing_mode="interleaved_ttl",
        fp_channel=5,
        green_channel=6,
        red_ttl_channel=5,
        green_ttl_channel=6,
    )
    save_settings(saved_params, tmp_path, settings_path)
    window = MainWindow(tmp_path, settings_path=settings_path, auto_discover=False)
    try:
        captured = capsys.readouterr()
        assert "KeyError" not in captured.err
        assert window.ttl_period_ms.isEnabled()
        assert not window.ttl_threshold.isEnabled()
        assert window.params() == saved_params
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_overview_plot_geometry_not_squished_when_red_unchecked_at_1600x1000(app, tmp_path):
    fs = 10_000.0
    duration_s = 10.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs
    g_on = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=0.0) > 2.5
    r_on = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=10.0) > 2.5
    g_fp = np.where(g_on, 0.65, 0.0)
    r_fp = np.where(r_on, 0.55, 0.0)
    harp = np.zeros(n_samples)
    harp[(t >= 2.0) & (t < 2.1)] = 5.0
    signals = np.vstack([np.zeros(n_samples), np.zeros(n_samples), harp, np.zeros(n_samples), r_fp, g_fp])
    h5 = _write_ttl_h5(
        tmp_path / "dual_1600x1000.h5", fs,
        [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig", b"FP_Green_Sig"],
        [b"mV", b"mV", b"V", b"V", b"V", b"V"],
        signals,
    )
    settings_path = tmp_path / "settings.json"
    save_settings(
        Parameters(
            red_enabled=True, green_enabled=True, processing_mode="interleaved_ttl",
            fp_channel=5, green_channel=6, red_ttl_channel=5, green_ttl_channel=6,
        ),
        h5, settings_path,
        overview={"red": False, "green": True, "dark": False, "syringe": False, "piezo": False},
        overview_native=[3],
    )
    window = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    window.resize(1600, 1000)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)
        wait_for(lambda: window.graphics.ci.geometry().width() >= window.graphics.width() - 4)
        assert window.plots["green_envelope"].isVisible()
        assert window.plots["green_envelope"].geometry().width() > 500
        assert window.plots["green_envelope"].geometry().height() > 100
        assert window.overview_native.plots[3].geometry().width() > 500
        assert window.overview_native.plots[3].geometry().height() > 100
        assert window.plots["green_envelope"].viewRange()[0][0] <= 0.1
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_wavesurfer_channels_tab_visualizes_ttl_avg_and_dark_windows(app, tmp_path):
    install_plot_export_fixes()
    fs = 10_000.0
    duration_s = 6.0
    n_samples = int(fs * duration_s)
    t = np.arange(n_samples) / fs
    g_on = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=0.0) > 2.5
    r_on = _make_pulse_train(n_samples, fs, period_ms=20.0, width_ms=5.0, offset_ms=10.0) > 2.5
    g_fp = np.where(g_on, 0.65, 0.10)
    r_fp = np.full(n_samples, 0.15)
    r_fp[r_on] = 0.55
    r_fp[g_on] = 0.40  # Green optical bleed-through onto Red channel
    harp = np.zeros(n_samples)
    harp[(t >= 1.0) & (t < 1.1)] = 5.0
    signals = np.vstack([np.zeros(n_samples), np.zeros(n_samples), harp, np.zeros(n_samples), r_fp, g_fp])
    h5 = _write_ttl_h5(
        tmp_path / "dual_ttl_viz.h5", fs,
        [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig", b"FP_Green_Sig"],
        [b"mV", b"mV", b"V", b"V", b"V", b"V"],
        signals,
    )
    settings_path = tmp_path / "settings.json"
    save_settings(
        Parameters(
            red_enabled=True, green_enabled=True, processing_mode="interleaved_ttl",
            fp_channel=5, green_channel=6, red_ttl_channel=5, green_ttl_channel=6,
            ttl_period_ms=20.0, ttl_pulse_ms=5.0, green_ttl_delay_ms=0.0, red_ttl_delay_ms=10.0,
            ttl_skip_ms=2.0, ttl_avg_ms=3.0, ttl_dark_skip_ms=2.0, ttl_dark_avg_ms=3.0,
        ),
        h5, settings_path,
    )
    window = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    window.resize(1380, 940)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)

        ch = window.channel_panel
        assert not ch.ttl_bar.isHidden()
        window.plot_tabs.setCurrentWidget(ch)
        QtWidgets.QApplication.processEvents()
        assert ch.ttl_bar.isVisible()
        # Initially only Vm/LFP [1, 2] are checked, so hint prompts enabling an FP channel.
        assert "Check Ch 5" in ch.ttl_hint.text()
        # With an FP channel checked over the full 6 s sweep (300 cycles > 80), hint prompts zooming in.
        ch.checks[6].setChecked(True)
        QtWidgets.QApplication.processEvents()
        assert "Zoom in to" in ch.ttl_hint.text()
        assert all(not r.isVisible() for regions in ch._ttl_on_regions.values() for r in regions)
        assert all(not r.isVisible() for regions in ch._ttl_dark_regions.values() for r in regions)
        assert all(len(c.getData()[0] or []) == 0 for c in ch._ttl_on_means.values())
        ch.checks[6].setChecked(False)
        QtWidgets.QApplication.processEvents()

        # Clicking "Zoom to TTL cycles" checks active FP channels and zooms to ~5 cycles.
        ch.zoom_to_ttl_cycles()
        wait_for(lambda: ch.worker is None and not ch.pending and 5 in ch.plots and 6 in ch.plots)
        QtWidgets.QApplication.processEvents()

        assert ch.checks[5].isChecked() and ch.checks[6].isChecked()
        for pos, expected_on, expected_dark, expected_raw_val, expected_dk_val in (
            (5, [0.012, 0.015], [0.017, 0.020], 0.55, 0.15),
            (6, [0.002, 0.005], [0.007, 0.010], 0.65, 0.10),
        ):
            on_vis = [r.getRegion() for r in ch._ttl_on_regions[pos] if r.isVisible()]
            dk_vis = [r.getRegion() for r in ch._ttl_dark_regions[pos] if r.isVisible()]
            assert 1 <= len(on_vis) <= 10
            assert 1 <= len(dk_vis) <= 10
            assert np.allclose(on_vis[0], expected_on, atol=1e-9)
            assert np.allclose(dk_vis[0], expected_dark, atol=1e-9)

            x_on, y_on = ch._ttl_on_means[pos].getData()
            x_dk, y_dk = ch._ttl_dark_means[pos].getData()
            assert np.allclose(y_on[np.isfinite(y_on)], expected_raw_val, atol=1e-9)
            assert np.allclose(y_dk[np.isfinite(y_dk)], expected_dk_val, atol=1e-9)
            assert len(x_on) > 0 and len(x_dk) > 0

        # Toggling the overlay checkbox hides and restores regions and mean bars.
        ch.ttl_overlay_check.setChecked(False)
        QtWidgets.QApplication.processEvents()
        assert all(not r.isVisible() for regions in ch._ttl_on_regions.values() for r in regions)
        assert all(not r.isVisible() for regions in ch._ttl_dark_regions.values() for r in regions)
        assert all(len(c.getData()[0] or []) == 0 for c in ch._ttl_on_means.values())
        ch.ttl_overlay_check.setChecked(True)
        QtWidgets.QApplication.processEvents()
        assert any(r.isVisible() for r in ch._ttl_on_regions[6])

        # Verify figure exports with TTL overlays active.
        svg_path = tmp_path / "channels_ttl.svg"
        png_path = tmp_path / "channels_ttl.png"
        SVGExporter(ch.graphics.scene()).export(str(svg_path))
        ImageExporter(ch.graphics.scene()).export(str(png_path))
        MatplotlibExporter(ch.graphics.scene()).export()
        assert svg_path.stat().st_size > 100 and png_path.stat().st_size > 100
        assert MatplotlibExporter.windows
        mpw = MatplotlibExporter.windows[-1]
        assert len(mpw.getFigure().axes) == len(ch.plots)
        mpw.close()

        # Switching back to Carrier demodulation hides the TTL overlay bar.
        window.processing_mode.setCurrentIndex(window.processing_mode.findData("demodulation"))
        window.apply()
        wait_for(lambda: window.job is None)
        assert not ch.ttl_bar.isVisible()
        assert ch.ttl_overlays == {}
    finally:
        for mpw in list(MatplotlibExporter.windows):
            mpw.close()
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
