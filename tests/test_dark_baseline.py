"""Tests for dark-environment baseline H5 subtraction across all modes and workspaces."""
from __future__ import annotations

import json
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
from fp_viewer.pipeline import Pipeline, clear_dark_baseline_cache, resolve_dark_baseline
from fp_viewer.processing import Parameters
from fp_viewer.settings import load_settings, save_settings
from test_gonogo import _make_gonogo_fixture
from test_gui import wait_for


def _write_demod_h5(
    path: Path,
    *,
    duration_s: float = 12.0,
    fs: float = 4000.0,
    red_env_fn,
    green_env_fn=None,
    red_carrier_hz: float = 531.0,
    onsets_s: list[float] = (),
    sweeps: list[str] | None = None,
    fp_units: bytes = b"V",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_channels = 6 if green_env_fn is not None else 5
    names = [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig"]
    if green_env_fn is not None:
        names.append(b"FP_Green_Sig")
    units = [b"mV", b"mV", b"V", b"V"] + [fp_units] * (n_channels - 4)
    scale = 0.001
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs

    with h5py.File(path, "w") as f:
        h = f.create_group("header")
        h["AcquisitionSampleRate"] = [[fs]]
        h["AIChannelNames"] = np.asarray(names)
        h["AIChannelUnits"] = np.asarray(units)
        h["IsAIChannelActive"] = np.ones(n_channels, dtype=np.uint8)
        h["AIScalingCoefficients"] = np.column_stack([np.zeros(n_channels), np.full(n_channels, scale)])
        h["AIChannelScales"] = np.ones(n_channels)
        for idx, sw_name in enumerate(sweeps or ["sweep_0001"]):
            sig = np.zeros((n_channels, n), dtype=float)
            for onset in onsets_s:
                sig[3, (t >= onset) & (t < onset + 0.4)] = 5.0
            sig[4] = 1.5 + red_env_fn(t, idx) * np.cos(2.0 * np.pi * red_carrier_hz * t + 0.3)
            if green_env_fn is not None:
                sig[5] = 1.1 + green_env_fn(t, idx) * np.cos(2.0 * np.pi * 331.0 * t + 0.8)
            grp = f.create_group(sw_name)
            grp["timestamp"] = [[float(idx * duration_s)]]
            grp["analogScans"] = np.rint(sig / scale).astype(np.int16)
    return path


def _write_ttl_h5(
    path: Path,
    *,
    duration_s: float = 4.0,
    fs: float = 4000.0,
    green_on_fn,
    dark_level: float = 0.10,
    period_ms: float = 20.0,
    pulse_ms: float = 5.0,
    delay_ms: float = 0.0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_channels = 6
    names = [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig", b"FP_Green_Sig"]
    units = [b"mV", b"mV", b"V", b"V", b"V", b"V"]
    scale = 0.001
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs
    phase_ms = ((t * 1000.0) - delay_ms) % period_ms
    led_on = (t * 1000.0 >= delay_ms) & (phase_ms < pulse_ms)
    sig = np.zeros((n_channels, n), dtype=float)
    sig[5] = np.where(led_on, green_on_fn(t), dark_level)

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


def test_dark_baseline_demodulation_preview_export_and_validation(tmp_path):
    clear_dark_baseline_cache()
    # Experiment: true biological baseline = 1.0 V with +0.20 V step (+20% dF/F0),
    # plus 0.50 V red / 0.30 V green fiber autofluorescence offset.
    exp_h5 = _write_demod_h5(
        tmp_path / "exp_0001.h5",
        duration_s=10.0,
        red_env_fn=lambda t, _: 0.50 + np.where(t >= 5.0, 1.20, 1.00),
        green_env_fn=lambda t, _: 0.30 + np.where(t >= 5.0, 0.90, 0.75),
    )
    # Multi-sweep dark-env baseline: sweep_0001 has 0.50 V red / 0.30 V green; sweep_0002 has 0.25 V red / 0.15 V green
    dark_h5 = _write_demod_h5(
        tmp_path / "dark_env_0001.h5",
        duration_s=4.0,
        red_env_fn=lambda t, idx: np.full_like(t, 0.50 if idx == 0 else 0.25),
        green_env_fn=lambda t, idx: np.full_like(t, 0.30 if idx == 0 else 0.15),
        sweeps=["sweep_0001", "sweep_0002"],
    )

    rec = inspect_h5(exp_h5)
    pipe = Pipeline()

    p_off = Parameters(lowpass_hz=5.0, output_hz=40.0, red_enabled=True, green_enabled=True, bleach_detrend=False)
    prev_off = pipe.run(rec, "sweep_0001", None, p_off)
    assert prev_off.processed is not None and prev_off.green_processed is not None
    assert prev_off.processed.dark_baseline is None

    t = prev_off.processed.time_s
    pre = (t >= 1.0) & (t <= 4.0)
    post = (t >= 6.0) & (t <= 9.0)
    # Without dark subtraction: 0.20 / 1.50 = +13.33%
    dff_off = 100.0 * (np.mean(prev_off.processed.envelope[post]) - np.mean(prev_off.processed.envelope[pre])) / np.mean(prev_off.processed.envelope[pre])
    assert dff_off == pytest.approx(13.333, abs=0.2)

    # With dark subtraction (sweep_0001): recovers 1.00 V baseline and true +20.0% dF/F0 for both Red and Green!
    p_on = Parameters(
        lowpass_hz=5.0, output_hz=40.0, red_enabled=True, green_enabled=True, bleach_detrend=False,
        dark_baseline_enabled=True, dark_baseline_path=str(dark_h5), dark_baseline_sweep="sweep_0001",
    )
    prev_on = pipe.run(rec, "sweep_0001", None, p_on)
    assert prev_on.processed is not None and prev_on.green_processed is not None
    assert prev_on.processed.dark_baseline is not None
    assert prev_on.green_processed.dark_baseline is not None
    assert prev_on.processed.dark_baseline.mean == pytest.approx(0.50, abs=0.005)
    assert prev_on.green_processed.dark_baseline.mean == pytest.approx(0.30, abs=0.005)
    assert float(np.mean(prev_on.processed.envelope[pre])) == pytest.approx(1.00, abs=0.01)
    assert float(np.mean(prev_on.green_processed.envelope[pre])) == pytest.approx(0.75, abs=0.01)
    dff_on = 100.0 * (np.mean(prev_on.processed.envelope[post]) - np.mean(prev_on.processed.envelope[pre])) / np.mean(prev_on.processed.envelope[pre])
    assert dff_on == pytest.approx(20.0, abs=0.3)

    # Selecting sweep_0002 invalidates pipeline cache and subtracts 0.25 V instead of 0.50 V
    p_sw2 = Parameters(
        lowpass_hz=5.0, output_hz=40.0, red_enabled=True, green_enabled=True, bleach_detrend=False,
        dark_baseline_enabled=True, dark_baseline_path=str(dark_h5), dark_baseline_sweep="sweep_0002",
    )
    prev_sw2 = pipe.run(rec, "sweep_0001", None, p_sw2)
    assert prev_sw2.processed.dark_baseline.sweep_name == "sweep_0002"
    assert prev_sw2.processed.dark_baseline.mean == pytest.approx(0.25, abs=0.005)
    assert float(np.mean(prev_sw2.processed.envelope[pre])) == pytest.approx(1.25, abs=0.01)

    # Export provenance records dark_baseline under fp_channels
    out_dir = export_result(
        tmp_path / "exports",
        prev_on.raw,
        prev_on.session,
        prev_on.processed,
        prev_on.params,
        prev_on.alignment,
        green=prev_on.green_processed,
    )
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["fp_channels"]["red"]["dark_baseline"]["mean"] == pytest.approx(0.50, abs=0.005)
    assert meta["fp_channels"]["green"]["dark_baseline"]["mean"] == pytest.approx(0.30, abs=0.005)
    assert meta["parameters"]["dark_baseline_enabled"] is True

    # Validation & error cases
    with pytest.raises(ValueError, match="dark-environment baseline H5 file"):
        Parameters(dark_baseline_enabled=True, dark_baseline_path="").validate(4000.0)
    with pytest.raises(ValueError, match="not found"):
        resolve_dark_baseline(
            Parameters(dark_baseline_enabled=True, dark_baseline_path=str(tmp_path / "missing.h5")),
            "red",
        )
    # Unit mismatch check
    mv_dark = _write_demod_h5(
        tmp_path / "dark_mv.h5", duration_s=3.0, red_env_fn=lambda t, _: np.full_like(t, 0.50), fp_units=b"mV",
    )
    with pytest.raises(ValueError, match="units"):
        resolve_dark_baseline(
            Parameters(lowpass_hz=5.0, output_hz=40.0, dark_baseline_enabled=True, dark_baseline_path=str(mv_dark)),
            "red",
            expected_units="V",
        )
    # Bright dark file leaving non-positive envelope emits explicit warning
    bright_dark = _write_demod_h5(
        tmp_path / "bright.h5", duration_s=3.0, red_env_fn=lambda t, _: np.full_like(t, 3.0),
    )
    p_bright = Parameters(
        lowpass_hz=5.0, output_hz=40.0, red_enabled=True, green_enabled=False, bleach_detrend=False,
        dark_baseline_enabled=True, dark_baseline_path=str(bright_dark),
    )
    prev_bright = pipe.run(rec, "sweep_0001", None, p_bright)
    assert any("non-positive median" in w for w in prev_bright.processed.dark_baseline.warnings)


def test_dark_baseline_interleaved_ttl_subtraction(tmp_path):
    clear_dark_baseline_cache()
    # Experiment: raw_on = 1.60 V (steps to 1.80 V at t=2s), LED-OFF dark = 0.10 V -> on-dark = 1.50 V (step +0.20 V)
    exp_h5 = _write_ttl_h5(
        tmp_path / "ttl_exp.h5",
        duration_s=4.0,
        green_on_fn=lambda t: np.where(t >= 2.0, 1.80, 1.60),
        dark_level=0.10,
    )
    # Dark-env H5 (LED ON in dark box): raw_on = 0.60 V, LED-OFF dark = 0.10 V -> autofluorescence = 0.50 V
    dark_h5 = _write_ttl_h5(
        tmp_path / "ttl_dark.h5",
        duration_s=2.0,
        green_on_fn=lambda t: np.full_like(t, 0.60),
        dark_level=0.10,
    )
    rec = inspect_h5(exp_h5)
    pipe = Pipeline()
    params = Parameters(
        processing_mode="interleaved_ttl",
        red_enabled=False,
        green_enabled=True,
        green_channel=6,
        green_ttl_channel=6,
        ttl_period_ms=20.0,
        ttl_pulse_ms=5.0,
        green_ttl_delay_ms=0.0,
        ttl_skip_ms=1.0,
        ttl_avg_ms=3.0,
        ttl_dark_skip_ms=2.0,
        ttl_dark_avg_ms=5.0,
        ttl_subtract_dark=True,
        bleach_detrend=False,
        dark_baseline_enabled=True,
        dark_baseline_path=str(dark_h5),
    )
    prev = pipe.run(rec, "sweep_0001", None, params)
    gp = prev.green_processed
    assert gp is not None and gp.dark_baseline is not None
    assert gp.dark_baseline.mean == pytest.approx(0.50, abs=0.005)
    # Envelope is 1.50 - 0.50 = 1.00 V pre, 1.20 V post -> +20% true biological dF/F0
    pre = (gp.time_s >= 0.2) & (gp.time_s <= 1.8)
    post = (gp.time_s >= 2.2) & (gp.time_s <= 3.8)
    assert float(np.mean(gp.envelope[pre])) == pytest.approx(1.00, abs=0.005)
    assert float(np.mean(gp.envelope[post])) == pytest.approx(1.20, abs=0.005)
    # Raw LED-OFF per-cycle dark_mean remains untouched at 0.10 V
    assert gp.dark_mean is not None
    assert float(np.nanmean(gp.dark_mean)) == pytest.approx(0.10, abs=0.005)


def test_dark_baseline_infusion_multi_cache_dataset_and_export(tmp_path):
    clear_dark_baseline_cache()
    autofluor = 0.45

    def bleach_fn(t):
        return 0.10 * np.exp(-t / 6.0) + 1.00

    sal_h5 = _write_demod_h5(
        tmp_path / "M1" / "M1_Saline_0001.h5",
        duration_s=30.0,
        onsets_s=[10.0],
        red_env_fn=lambda t, _: autofluor + bleach_fn(t),
    )
    drug_h5 = _write_demod_h5(
        tmp_path / "M1" / "M1_Cocaine_0001.h5",
        duration_s=30.0,
        onsets_s=[10.0],
        red_env_fn=lambda t, _: autofluor + bleach_fn(t) * np.where(t >= 12.0, 1.15, 1.00),
    )
    dark_h5 = _write_demod_h5(
        tmp_path / "dark_env.h5",
        duration_s=4.0,
        red_env_fn=lambda t, _: np.full_like(t, autofluor),
    )
    entries = [
        InfusionEntry("sal", sal_h5, "sweep_0001", "M1", "Saline", True),
        InfusionEntry("coc", drug_h5, "sweep_0001", "M1", "Cocaine", True),
    ]
    multi_p = MultiInfusionParameters(
        analysis_mode="bleach",
        reference_drug="Saline",
        detrend_with_control=True,
        control_scaling="proportional",
        signal="dff",
    )
    cache = MultiSweepCache()
    proc_off = Parameters(lowpass_hz=5.0, output_hz=20.0, dark_baseline_enabled=False)
    proc_on = Parameters(
        lowpass_hz=5.0, output_hz=20.0,
        dark_baseline_enabled=True, dark_baseline_path=str(dark_h5),
    )
    res_off = compute_multi_infusions(entries, proc_off, multi_p, cache=cache)
    res_on = compute_multi_infusions(entries, proc_on, multi_p, cache=cache)

    assert res_off.dark_baseline is None
    assert res_on.dark_baseline is not None
    assert res_on.dark_baseline.mean == pytest.approx(autofluor, abs=0.005)
    coc_off = next(er for er in res_off.entries if er.entry.entry_id == "coc")
    coc_on = next(er for er in res_on.entries if er.entry.entry_id == "coc")
    post = (coc_on.rel_time_s >= 4.0) & (coc_on.rel_time_s <= 16.0)
    # Without dark subtraction, +15% biological step is diluted by 0.45 V autofluorescence to ~10.4%
    assert float(np.nanmean(coc_off.dff[post])) == pytest.approx(10.4, abs=0.6)
    # With dark subtraction, exact +15.0% biological response is restored!
    assert float(np.nanmean(coc_on.dff[post])) == pytest.approx(15.0, abs=0.6)

    # Dataset JSON round-trip & missing dark file warning on reload
    ds_path = tmp_path / "infusion_dark_ds.json"
    save_dataset(ds_path, entries, multi_p, proc_on)
    _, _, loaded_proc, warns = load_dataset(ds_path)
    assert loaded_proc.dark_baseline_enabled is True
    assert Path(loaded_proc.dark_baseline_path) == dark_h5
    assert not warns

    missing_proc = Parameters(lowpass_hz=5.0, output_hz=20.0, dark_baseline_enabled=True, dark_baseline_path=str(tmp_path / "gone.h5"))
    save_dataset(ds_path, entries, multi_p, missing_proc)
    _, _, _, warns_missing = load_dataset(ds_path)
    assert any("Missing dark-environment baseline file" in w for w in warns_missing)

    # Export provenance
    out_dir = export_infusion_multi(tmp_path / "exports_inf", res_on)
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["dark_baseline"]["mean"] == pytest.approx(autofluor, abs=0.005)


def test_dark_baseline_gonogo_multi_dataset_and_export(tmp_path):
    clear_dark_baseline_cache()
    h5_path, sess_dir = _make_gonogo_fixture(
        tmp_path / "M1_GN",
        "M1_GoTone_D1",
        fs=2000.0,
        carrier_hz=231.0,
        hit_amp=0.25,
    )
    # Dark-env baseline H5 with 0.50 V red autofluorescence on ch 5 (matching carrier_hz=231 Hz, fs=2000 Hz)
    dark_h5 = _write_demod_h5(
        tmp_path / "gn_dark.h5",
        duration_s=4.0,
        fs=2000.0,
        red_carrier_hz=231.0,
        red_env_fn=lambda t, _: np.full_like(t, 0.50),
    )
    entries = [GoNoGoEntry("gn_1", h5_path, "sweep_0001", sess_dir, "M1", "GoTone_D1", True)]
    gn_p = MultiGoNoGoParameters(fp_color="red", signal="dff", pre_s=1.0, post_s=2.0)
    cache = GoNoGoSweepCache()
    proc_off = Parameters(carrier_hz=231.0, lowpass_hz=5.0, output_hz=40.0, bleach_detrend=False, dark_baseline_enabled=False)
    proc_on = Parameters(
        carrier_hz=231.0, lowpass_hz=5.0, output_hz=40.0, bleach_detrend=False,
        dark_baseline_enabled=True, dark_baseline_path=str(dark_h5),
    )
    res_off = compute_multi_gonogo(entries, proc_off, gn_p, cache=cache)
    res_on = compute_multi_gonogo(entries, proc_on, gn_p, cache=cache)

    assert res_off.dark_baseline is None
    assert res_on.dark_baseline is not None
    assert res_on.dark_baseline.mean == pytest.approx(0.50, abs=0.01)
    hit_off = res_off.cohort[("__all__", "Hit")]
    hit_on = res_on.cohort[("__all__", "Hit")]
    # Subtracting 0.50 V from the 2.0 V baseline raises Hit peak dF/F0 from ~12.5% to ~16.7% (+4.2% boost)
    assert float(np.nanmax(hit_on.mean_dff)) > float(np.nanmax(hit_off.mean_dff)) + 3.0

    # Dataset JSON round-trip & export provenance
    ds_path = tmp_path / "gn_dark_ds.json"
    save_gonogo_dataset(ds_path, entries, gn_p, proc_on)
    _, _, loaded_proc, warns = load_gonogo_dataset(ds_path)
    assert loaded_proc.dark_baseline_enabled is True
    assert Path(loaded_proc.dark_baseline_path) == dark_h5
    assert not warns

    out_dir = export_gonogo_multi(tmp_path / "exports_gn", res_on)
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["dark_baseline"]["mean"] == pytest.approx(0.50, abs=0.01)


def test_dark_baseline_gui_and_settings_across_workspaces(app, tmp_path, monkeypatch):
    clear_dark_baseline_cache()
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)

    dark_h5 = _write_demod_h5(
        tmp_path / "dark_ref.h5",
        duration_s=3.0,
        red_env_fn=lambda t, idx: np.full_like(t, 0.40 if idx == 0 else 0.20),
        sweeps=["sweep_0001", "sweep_0002"],
    )
    exp_h5 = _write_demod_h5(
        tmp_path / "exp_inf.h5",
        duration_s=16.0,
        onsets_s=[6.0],
        red_env_fn=lambda t, _: 0.40 + np.where(t >= 7.0, 1.20, 1.00),
    )
    settings_file = tmp_path / "settings.json"
    save_settings(
        Parameters(
            lowpass_hz=5.0, output_hz=20.0,
            dark_baseline_enabled=True, dark_baseline_path=str(dark_h5), dark_baseline_sweep="sweep_0002",
        ),
        tmp_path,
        settings_file,
    )
    loaded_p, _ = load_settings(settings_file)
    assert loaded_p.dark_baseline_enabled is True
    assert loaded_p.dark_baseline_sweep == "sweep_0002"

    window = MainWindow(settings_path=settings_file, auto_discover=False, initial_mode="infusion")
    try:
        # All three workspaces loaded the persisted dark baseline state
        for sel in (
            window.dark_baseline_selector,
            window.infusion_multi_panel.dark_baseline_selector,
            window.gonogo_multi_panel.dark_baseline_selector,
        ):
            assert sel.is_enabled() is True
            assert Path(sel.file_path()) == dark_h5
            assert sel.sweep_name() == "sweep_0002"
            assert not sel.sweep_combo.isHidden()

        # Run Infusion Multi-Comparison with dark_ref sweep_0001 (0.40 V)
        mp = window.infusion_multi_panel
        mp.dark_baseline_selector.set_file(dark_h5, enable=True, sweep="sweep_0001")
        window.add_multi_files([exp_h5])
        wait_for(lambda: window.job is None)
        mp.run_button.click()
        wait_for(lambda: window.job is None and mp.result is not None, seconds=25)
        assert mp.result.dark_baseline is not None
        assert mp.result.dark_baseline.mean == pytest.approx(0.40, abs=0.01)
        assert "Subtracted:" in mp.dark_baseline_selector.status_label.text()
        assert "Dark env" in mp.within_summary.text()

        # Clearing resets selector cleanly
        mp.dark_baseline_selector.clear()
        assert mp.dark_baseline_selector.is_enabled() is False
        assert mp.dark_baseline_selector.file_path() == ""
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
