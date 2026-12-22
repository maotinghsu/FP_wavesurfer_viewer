"""Tests for optional post-extraction Butterworth and Gaussian low-pass FP filters."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from PySide6 import QtCore

from fp_viewer.data import inspect_h5
from fp_viewer.export import export_result
from fp_viewer.gonogo_multi import (
    GoNoGoEntry,
    GoNoGoSweepCache,
    MultiGoNoGoParameters,
    compute_multi_gonogo,
    load_gonogo_dataset,
    save_gonogo_dataset,
)
from fp_viewer.gonogo_multi_export import export_gonogo_multi
from fp_viewer.gui import MainWindow
from fp_viewer.infusion_multi import (
    InfusionEntry,
    MultiInfusionParameters,
    MultiSweepCache,
    compute_multi_infusions,
    load_dataset,
    save_dataset,
)
from fp_viewer.infusion_multi_export import export_infusion_multi
from fp_viewer.pipeline import Pipeline
from fp_viewer.processing import (
    Cancelled,
    Parameters,
    Processed,
    apply_post_filter,
    gaussian_sigma_s,
    post_filter_cache_key,
)
from fp_viewer.settings import load_settings, save_settings
from test_gonogo import _make_gonogo_fixture
from test_gui import wait_for


def _sine_amplitude(values: np.ndarray, time_s: np.ndarray, freq_hz: float, margin_s: float) -> float:
    interior = (time_s >= margin_s) & (time_s <= time_s[-1] - margin_s)
    t = time_s[interior]
    y = values[interior] - np.mean(values[interior])
    c = 2.0 * np.mean(y * np.cos(2.0 * np.pi * freq_hz * t))
    s = 2.0 * np.mean(y * np.sin(2.0 * np.pi * freq_hz * t))
    return float(np.hypot(c, s))


@pytest.mark.parametrize("fs", [50.0, 100.0])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_butterworth_exact_3db_cutoff_passband_and_stopband(fs, order):
    duration_s = 20.0
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=float) / fs
    fc = 10.0

    def _run(freq_hz: float) -> float:
        x = 2.0 + np.sin(2.0 * np.pi * freq_hz * t)
        proc = Processed(time_s=t, envelope=x, output_hz=fs, edge_margin_s=0.0)
        out = apply_post_filter(
            proc,
            Parameters(post_filter="butterworth", post_filter_hz=fc, post_filter_order=order),
        )
        assert out.post_filter is not None
        assert out.post_filter.filter_type == "butterworth"
        assert out.post_filter.order == order
        assert out.post_filter.effective_order == 2 * order
        assert np.isclose(out.edge_margin_s, 3.0 / fc)
        return _sine_amplitude(out.envelope, out.time_s, freq_hz, margin_s=1.5)

    gain_pass = _run(1.0)
    gain_cutoff = _run(fc)
    gain_stop = _run(20.0)

    assert gain_pass > 0.995
    # Exact discrete-time -3 dB (1/sqrt(2) ~= 0.7071) at post_filter_hz
    assert np.isclose(gain_cutoff, 1.0 / np.sqrt(2.0), atol=0.005)
    # Match exact analytical discrete-time zero-phase Butterworth stopband gain at 20 Hz
    ratio = np.tan(np.pi * 20.0 / fs) / np.tan(np.pi * fc / fs)
    expected_stop = 1.0 / (1.0 + (np.sqrt(2.0) - 1.0) * (ratio ** (2 * order)))
    assert np.isclose(gain_stop, expected_stop, atol=0.005)


@pytest.mark.parametrize("fs", [50.0, 100.0])
def test_gaussian_3db_cutoff_and_gentler_rolloff_than_butterworth(fs):
    duration_s = 20.0
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=float) / fs
    fc = 10.0

    def _gain(ftype: str, freq_hz: float) -> float:
        x = 2.0 + np.sin(2.0 * np.pi * freq_hz * t)
        proc = Processed(time_s=t, envelope=x, output_hz=fs, edge_margin_s=0.0)
        out = apply_post_filter(proc, Parameters(post_filter=ftype, post_filter_hz=fc, post_filter_order=2))
        if ftype == "gaussian":
            assert out.post_filter is not None
            assert out.post_filter.filter_type == "gaussian"
            assert out.post_filter.order is None
            assert np.isclose(out.post_filter.sigma_ms, gaussian_sigma_s(fc) * 1e3)
            assert np.isclose(out.edge_margin_s, 3.0 * gaussian_sigma_s(fc))
        return _sine_amplitude(out.envelope, out.time_s, freq_hz, margin_s=1.0)

    g_pass = _gain("gaussian", 1.0)
    g_cut = _gain("gaussian", fc)
    g_stop = _gain("gaussian", 20.0)
    b_stop = _gain("butterworth", 20.0)

    assert g_pass > 0.99
    # Discrete sampling shifts Gaussian slightly at fs=50 Hz (sigma=0.663 samples), still close to 1/sqrt(2)
    assert np.isclose(g_cut, 1.0 / np.sqrt(2.0), atol=0.03)
    assert g_stop < 0.30
    # 2nd-order zero-phase Butterworth rejects 20 Hz more strongly than Gaussian at same -3 dB cutoff
    assert b_stop < g_stop


def test_zero_phase_and_gaussian_zero_ringing_on_step():
    fs = 100.0
    t = np.arange(1000, dtype=float) / fs
    step_idx = 500
    step = np.where(np.arange(len(t)) >= step_idx, 1.0, 0.0)
    proc = Processed(time_s=t, envelope=step, output_hz=fs, edge_margin_s=0.0)

    g_out = apply_post_filter(proc, Parameters(post_filter="gaussian", post_filter_hz=4.0))
    b2_out = apply_post_filter(proc, Parameters(post_filter="butterworth", post_filter_hz=4.0, post_filter_order=2))
    b4_out = apply_post_filter(proc, Parameters(post_filter="butterworth", post_filter_hz=4.0, post_filter_order=4))

    # Gaussian strictly preserves [0, 1] bounds (zero overshoot / undershoot / pre-onset ringing)
    assert float(np.min(g_out.envelope)) >= -1e-12
    assert float(np.max(g_out.envelope)) <= 1.0 + 1e-12
    # Butterworth exhibits small symmetric ringing around a sharp step, stronger at higher order
    b2_overshoot = float(np.max(b2_out.envelope) - 1.0)
    b4_overshoot = float(np.max(b4_out.envelope) - 1.0)
    assert b2_overshoot > 0.01
    assert b4_overshoot > b2_overshoot

    # Zero-phase symmetry: midpoint crossing stays centered at step transition (~4.995 s)
    for out in (g_out, b2_out, b4_out):
        cross = int(np.argmin(np.abs(out.envelope - 0.5)))
        assert abs(cross - step_idx) <= 1


def test_post_filter_nan_handling_edge_margin_and_validation():
    fs = 50.0
    t = np.arange(500, dtype=float) / fs
    vals = 1.5 + 0.2 * np.sin(2.0 * np.pi * 1.0 * t)
    vals[250] = np.nan
    proc = Processed(time_s=t, envelope=vals, output_hz=fs, edge_margin_s=0.1)

    # Off returns identical object
    same = apply_post_filter(proc, Parameters(post_filter="none"))
    assert same is proc

    # Butterworth bridges isolated NaN cleanly and restores NaN at index 250
    b_out = apply_post_filter(proc, Parameters(post_filter="butterworth", post_filter_hz=10.0, post_filter_order=2))
    assert np.isnan(b_out.envelope[250])
    assert np.all(np.isfinite(np.delete(b_out.envelope, 250)))
    assert b_out.post_filter is not None and any("bridged 1" in w for w in b_out.post_filter.warnings)
    assert np.isclose(b_out.edge_margin_s, 0.3)

    # Gaussian normalizes around isolated NaN cleanly and preserves larger existing edge margin
    g_out = apply_post_filter(proc, Parameters(post_filter="gaussian", post_filter_hz=10.0))
    assert np.isnan(g_out.envelope[250])
    assert np.all(np.isfinite(np.delete(g_out.envelope, 250)))
    assert g_out.post_filter is not None and any("normalized around 1" in w for w in g_out.post_filter.warnings)
    assert np.isclose(g_out.edge_margin_s, 0.1)  # max(0.1, 3*0.01325 ~= 0.04)

    # Validation checks
    for bad in (
        {"post_filter": "chebyshev"},
        {"post_filter_hz": 0.0},
        {"post_filter_hz": -5.0},
        {"post_filter_hz": float("nan")},
        {"post_filter_order": 0},
        {"post_filter_order": 9},
        {"post_filter_order": 2.5},
        {"post_filter": "butterworth", "post_filter_hz": 50.0, "output_hz": 100.0},
        {"post_filter": "gaussian", "post_filter_hz": 55.0, "output_hz": 100.0},
    ):
        with pytest.raises(ValueError):
            replace(Parameters(), **bad).validate(4000.0)

    # Runtime Nyquist check for interleaved TTL rate (fs = 50 Hz -> Nyquist = 25 Hz)
    with pytest.raises(ValueError, match="Nyquist"):
        apply_post_filter(proc, Parameters(post_filter="butterworth", post_filter_hz=25.0))
    with pytest.raises(ValueError, match="Nyquist"):
        apply_post_filter(proc, Parameters(post_filter="gaussian", post_filter_hz=30.0))

    # Cancellation
    with pytest.raises(Cancelled):
        apply_post_filter(proc, Parameters(post_filter="butterworth", post_filter_hz=10.0), cancel=lambda: True)

    # Cache keys distinguish filter changes
    k_none = post_filter_cache_key(Parameters(post_filter="none", post_filter_hz=10.0))
    k_b2 = post_filter_cache_key(Parameters(post_filter="butterworth", post_filter_hz=10.0, post_filter_order=2))
    k_b4 = post_filter_cache_key(Parameters(post_filter="butterworth", post_filter_hz=10.0, post_filter_order=4))
    k_g = post_filter_cache_key(Parameters(post_filter="gaussian", post_filter_hz=10.0))
    assert len({k_none, k_b2, k_b4, k_g}) == 4


def _write_interleaved_h5(path: Path, *, duration_s: float = 10.0, fs: float = 4000.0, onset_s: float = 4.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_channels = 6
    names = [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig", b"FP_Green_Sig"]
    units = [b"mV", b"mV", b"V", b"V", b"V", b"V"]
    scale = 0.001
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=float) / fs
    period_ms, pulse_ms = 20.0, 5.0
    led_on = ((t * 1000.0) % period_ms) < pulse_ms
    # 1 Hz biological signal + 20 Hz high-frequency noise (50 Hz TTL sample rate)
    signal_on = 1.6 + 0.12 * np.sin(2.0 * np.pi * 1.0 * t) + 0.15 * np.sin(2.0 * np.pi * 20.0 * t)
    sig = np.zeros((n_channels, n), dtype=float)
    sig[3, (t >= onset_s) & (t < onset_s + 0.3)] = 5.0
    sig[5] = np.where(led_on, signal_on, 0.10)

    with h5py.File(path, "w") as f:
        h = f.create_group("header")
        h["AcquisitionSampleRate"] = [[fs]]
        h["AIChannelNames"] = np.asarray(names)
        h["AIChannelUnits"] = np.asarray(units)
        h["IsAIChannelActive"] = np.ones(n_channels, dtype=np.uint8)
        h["AIScalingCoefficients"] = np.column_stack([np.zeros(n_channels), np.full(n_channels, scale)])
        h["AIChannelScales"] = np.ones(n_channels)
        grp = f.create_group("sweep_0001")
        grp["timestamp"] = [[0.0]]
        grp["analogScans"] = np.rint(sig / scale).astype(np.int16)
    return path


def test_pipeline_ttl_filtering_cache_reuse_settings_and_exports(tmp_path):
    h5_path = _write_interleaved_h5(tmp_path / "M1_Saline_ttl.h5")
    rec = inspect_h5(h5_path)
    base_params = Parameters(
        processing_mode="interleaved_ttl",
        red_enabled=False,
        green_enabled=True,
        green_channel=6,
        ttl_period_ms=20.0,
        ttl_pulse_ms=5.0,
        green_ttl_delay_ms=0.0,
        ttl_skip_ms=2.0,
        ttl_avg_ms=2.5,
        ttl_dark_skip_ms=2.0,
        ttl_dark_avg_ms=2.5,
        ttl_subtract_dark=True,
        bleach_detrend=False,
    )
    pipe = Pipeline()
    prev_none = pipe.run(rec, "sweep_0001", None, base_params)
    raw_obj = prev_none.raw
    assert prev_none.green_processed is not None
    assert prev_none.green_processed.post_filter is None
    assert prev_none.green_processed.edge_margin_s == 0.0

    # Switching to Butterworth 10 Hz reuses raw H5 object and strongly attenuates 20 Hz noise
    p_butt = replace(base_params, post_filter="butterworth", post_filter_hz=10.0, post_filter_order=2)
    prev_butt = pipe.run(rec, "sweep_0001", None, p_butt)
    assert prev_butt.raw is raw_obj
    assert prev_butt.green_processed is not None
    assert prev_butt.green_processed.post_filter is not None
    assert prev_butt.green_processed.post_filter.filter_type == "butterworth"
    assert np.isclose(prev_butt.green_processed.edge_margin_s, 0.3)

    # Switching to Gaussian 10 Hz also reuses raw H5 object and attenuates 20 Hz noise
    p_gaus = replace(base_params, post_filter="gaussian", post_filter_hz=10.0)
    prev_gaus = pipe.run(rec, "sweep_0001", None, p_gaus)
    assert prev_gaus.raw is raw_obj
    assert prev_gaus.green_processed is not None
    assert prev_gaus.green_processed.post_filter is not None
    assert prev_gaus.green_processed.post_filter.filter_type == "gaussian"

    a_none_20 = _sine_amplitude(prev_none.green_processed.envelope, prev_none.green_processed.time_s, 20.0, 1.0)
    a_butt_20 = _sine_amplitude(prev_butt.green_processed.envelope, prev_butt.green_processed.time_s, 20.0, 1.0)
    a_gaus_20 = _sine_amplitude(prev_gaus.green_processed.envelope, prev_gaus.green_processed.time_s, 20.0, 1.0)
    assert a_none_20 > 0.12
    assert a_butt_20 < 0.015
    assert a_gaus_20 < 0.05
    assert a_butt_20 < a_gaus_20 < a_none_20

    # Single-recording export includes post_filter metadata
    exp_dir = export_result(
        tmp_path / "exports",
        prev_butt.raw,
        prev_butt.session,
        prev_butt.processed,
        prev_butt.params,
        prev_butt.alignment,
        green=prev_butt.green_processed,
    )
    meta = json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["parameters"]["post_filter"] == "butterworth"
    assert meta["parameters"]["post_filter_hz"] == 10.0
    assert meta["parameters"]["post_filter_order"] == 2
    assert meta["fp_channels"]["green"]["post_filter"]["filter_type"] == "butterworth"
    assert meta["fp_channels"]["green"]["post_filter"]["effective_order"] == 4
    assert np.isclose(meta["filter_edge_margin_s"], 0.3)

    # Settings persistence & legacy fallback
    settings_file = tmp_path / "settings.json"
    save_settings(p_gaus, tmp_path, settings_file)
    loaded_params, _ = load_settings(settings_file)
    assert loaded_params.post_filter == "gaussian"
    assert loaded_params.post_filter_hz == 10.0

    legacy_file = tmp_path / "legacy_settings.json"
    raw_cfg = json.loads(settings_file.read_text(encoding="utf-8"))
    for k in ("post_filter", "post_filter_hz", "post_filter_order"):
        raw_cfg["parameters"].pop(k, None)
    legacy_file.write_text(json.dumps(raw_cfg), encoding="utf-8")
    legacy_params, _ = load_settings(legacy_file)
    assert legacy_params.post_filter == "none"
    assert legacy_params.post_filter_hz == 10.0
    assert legacy_params.post_filter_order == 2


def test_multi_infusion_and_multi_gonogo_post_filter_datasets_and_exports(tmp_path):
    # 1. Infusion Multi-Comparison with Butterworth post-filter
    h5_inf = _write_interleaved_h5(tmp_path / "M1_Saline_inf.h5", duration_s=12.0, onset_s=5.0)
    entries = [InfusionEntry("e1", h5_inf, "sweep_0001", "M1", "Saline", True)]
    proc_butt = Parameters(
        processing_mode="interleaved_ttl",
        red_enabled=False,
        green_enabled=True,
        green_channel=6,
        ttl_period_ms=20.0,
        ttl_pulse_ms=5.0,
        green_ttl_delay_ms=0.0,
        ttl_skip_ms=2.0,
        ttl_avg_ms=2.5,
        ttl_dark_skip_ms=2.0,
        ttl_dark_avg_ms=2.5,
        ttl_subtract_dark=True,
        post_filter="butterworth",
        post_filter_hz=8.0,
        post_filter_order=3,
    )
    inf_params = MultiInfusionParameters(
        analysis_mode="bleach",
        fp_color="green",
        model="mean",
        baseline_window="auto_pre_infusion",
        smooth_s=0.0,
    )
    cache = MultiSweepCache()
    res_butt = compute_multi_infusions(entries, proc_butt, inf_params, cache=cache)
    res_none = compute_multi_infusions(entries, replace(proc_butt, post_filter="none"), inf_params, cache=cache)
    assert len(cache) == 2
    assert res_butt.entries[0].status == "included"
    assert np.isclose(res_butt.entries[0].edge_margin_s, 3.0 / 8.0)
    # Filtered trace has lower high-frequency RMS than unfiltered trace
    m_butt = res_butt.mouse_drug_traces[("M1", "Saline")].dff
    m_none = res_none.mouse_drug_traces[("M1", "Saline")].dff
    assert float(np.nanstd(m_butt)) < float(np.nanstd(m_none))

    ds_path = tmp_path / "inf_ds.json"
    save_dataset(ds_path, entries, inf_params, proc_butt)
    _, _, loaded_proc, warns = load_dataset(ds_path)
    assert not warns
    assert loaded_proc.post_filter == "butterworth"
    assert loaded_proc.post_filter_hz == 8.0
    assert loaded_proc.post_filter_order == 3

    inf_exp = export_infusion_multi(tmp_path / "inf_exports", res_butt)
    inf_meta = json.loads((inf_exp / "metadata.json").read_text(encoding="utf-8"))
    assert inf_meta["processing"]["post_filter"] == "butterworth"
    assert "Butterworth LP 8 Hz" in (inf_meta["post_filter_description"] or "")

    # 2. Go/NoGo Multi-Comparison with Gaussian post-filter
    h5_gn, sess_gn = _make_gonogo_fixture(tmp_path / "gn_m1", "M1_GoTone_D1", fs=2000.0, carrier_hz=231.0)
    gn_entries = [GoNoGoEntry("g1", h5_gn, "sweep_0001", sess_gn, "M1", "Pretraining", True)]
    gn_proc = Parameters(
        processing_mode="demodulation",
        carrier_hz=231.0,
        red_enabled=True,
        green_enabled=False,
        post_filter="gaussian",
        post_filter_hz=10.0,
    )
    gn_params = MultiGoNoGoParameters(fp_color="red", pre_s=1.0, post_s=2.0, smooth_s=0.0)
    gn_cache = GoNoGoSweepCache()
    gn_res = compute_multi_gonogo(gn_entries, gn_proc, gn_params, cache=gn_cache)
    assert gn_res.entries[0].status == "included"

    gn_ds = tmp_path / "gn_ds.json"
    save_gonogo_dataset(gn_ds, gn_entries, gn_params, gn_proc)
    _, _, loaded_gn_proc, gn_warns = load_gonogo_dataset(gn_ds)
    assert not gn_warns
    assert loaded_gn_proc.post_filter == "gaussian"
    assert loaded_gn_proc.post_filter_hz == 10.0

    gn_exp = export_gonogo_multi(tmp_path / "gn_exports", gn_res)
    gn_meta = json.loads((gn_exp / "metadata.json").read_text(encoding="utf-8"))
    assert gn_meta["processing"]["post_filter"] == "gaussian"
    assert "Gaussian LP 10 Hz" in (gn_meta["post_filter_description"] or "")


def test_gui_post_filter_controls_across_all_three_workspaces(tmp_path, app):
    h5_path = _write_interleaved_h5(tmp_path / "M1_gui_ttl.h5", duration_s=8.0, onset_s=4.0)
    settings_file = tmp_path / "gui_settings.json"
    win = MainWindow(data_root=tmp_path, settings_path=settings_file, auto_discover=False)
    try:
        win.show()
        app.processEvents()

        # 1. Recording Preview selector defaults to Off
        pf = win.post_filter_selector
        assert pf.filter_type() == "none"
        assert not pf.params_row_widget.isVisible()

        # Switch to Butterworth -> shows cutoff + order, hides sigma label
        pf.filter_combo.setCurrentIndex(pf.filter_combo.findData("butterworth"))
        app.processEvents()
        assert pf.params_row_widget.isVisible()
        assert pf.order_spin.isVisible()
        assert not pf.sigma_label.isVisible()
        pf.cutoff_spin.setValue(10.0)
        pf.order_spin.setValue(3)
        p = win.params()
        assert p.post_filter == "butterworth"
        assert p.post_filter_hz == 10.0
        assert p.post_filter_order == 3

        # Switch to Gaussian -> shows cutoff + live sigma readout, hides order
        pf.filter_combo.setCurrentIndex(pf.filter_combo.findData("gaussian"))
        app.processEvents()
        assert pf.params_row_widget.isVisible()
        assert not pf.order_spin.isVisible()
        assert pf.sigma_label.isVisible()
        assert "13.3 ms" in pf.sigma_label.text()

        # Load and apply in Interleaved TTL mode with Butterworth 10 Hz
        win.scan()
        wait_for(lambda: win.job is None and win.recording_box.count() >= 2)
        win.recording_box.setCurrentIndex(1)
        win.processing_mode.setCurrentIndex(win.processing_mode.findData("interleaved_ttl"))
        win.red_enabled.setChecked(False)
        win.green_enabled.setChecked(True)
        pf.set_values("butterworth", 10.0, 2)
        win.apply()
        wait_for(lambda: win.job is None and win.preview is not None)
        assert win.preview.green_processed is not None
        assert win.preview.green_processed.post_filter is not None
        assert "Butterworth LP 10 Hz" in win.diagnostics.toPlainText()

        # 2. Infusion Multi-Comparison selector
        win.set_mode("infusion")
        app.processEvents()
        imp = win.infusion_multi_panel.post_filter_selector
        imp.set_values("gaussian", 5.0, 2)
        app.processEvents()
        iproc = win.infusion_multi_panel.processing_parameters()
        assert iproc.post_filter == "gaussian"
        assert iproc.post_filter_hz == 5.0
        assert "26.5 ms" in imp.sigma_label.text()

        # 3. Go/NoGo Multi-Comparison selector
        win.set_mode("gonogo")
        app.processEvents()
        gmp = win.gonogo_multi_panel.post_filter_selector
        gmp.set_values("butterworth", 12.0, 4)
        app.processEvents()
        gproc = win.gonogo_multi_panel.processing_parameters()
        assert gproc.post_filter == "butterworth"
        assert gproc.post_filter_hz == 12.0
        assert gproc.post_filter_order == 4
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
