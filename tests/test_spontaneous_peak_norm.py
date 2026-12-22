"""Tests for top-P% baseline spontaneous-peak normalization across all FP Viewer workspaces."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from PySide6 import QtCore

from fp_viewer.data import inspect_h5
from fp_viewer.epochs import (
    SpontaneousPeakInfo,
    detect_spontaneous_peaks,
    sweep_spontaneous_peak_info,
    validate_spont_params,
)
from fp_viewer.export import export_result
from fp_viewer.gonogo import GoNoGoParameters, analyze_gonogo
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
from fp_viewer.infusions import SweepMultiInfusionParameters, analyze_sweep_multi_infusions
from fp_viewer.licks import LickParameters, analyze_licks, apply_lick_qc
from fp_viewer.pipeline import Pipeline
from fp_viewer.processing import Parameters, Processed
from fp_viewer.rewards import LickQCEdit, RewardParameters, analyze_rewards, apply_reward_qc
from fp_viewer.settings import (
    load_gonogo_multi_settings,
    load_gonogo_settings,
    load_infusion_bleach_settings,
    load_infusion_multi_settings,
    load_lick_settings,
    load_multi_infusion_settings,
    load_tone_settings,
    load_view_settings,
    save_settings,
)
from fp_viewer.tones import ToneParameters, analyze_tones
from test_gonogo import _make_gonogo_fixture
from test_gui import wait_for


def _add_gauss_peak(arr: np.ndarray, t: np.ndarray, center_s: float, amp: float, sigma_s: float = 0.08) -> None:
    arr += amp * np.exp(-0.5 * ((t - center_s) / sigma_s) ** 2)


def test_detect_spontaneous_peaks_exact_top10_distance_nan_and_mask():
    fs = 100.0
    t = np.arange(int(60.0 * fs), dtype=float) / fs
    dff = np.zeros_like(t)

    # 18 baseline peaks from 0.3% to 2.0%, plus 2 top-10% peaks at 3.0% and 4.0% (mean = 3.5%)
    amps = list(np.linspace(0.3, 2.0, 18)) + [3.0, 4.0]
    for idx, amp in enumerate(amps):
        _add_gauss_peak(dff, t, 2.0 + idx * 2.5, amp, sigma_s=0.06)

    # Sub-threshold ripples (< 0.2%) should be ignored
    for center in (1.0, 3.2, 5.7, 8.2):
        _add_gauss_peak(dff, t, center, 0.12, sigma_s=0.05)

    # NaN gap inside baseline must not corrupt peak detection
    dff[1500:1510] = np.nan

    info = detect_spontaneous_peaks(
        t, dff, fs,
        min_height_pct=0.2,
        top_pct=10.0,
        min_distance_s=0.2,
        baseline_source="Synthetic baseline",
    )
    assert info.status == "included"
    assert info.usable
    assert info.n_peaks == 20
    assert info.n_top_peaks == 2
    assert np.isclose(info.a_ref_pct, 3.5, atol=0.02)
    assert int(np.count_nonzero(info.top_mask)) == 2
    assert np.allclose(np.sort(info.peak_values_pct[info.top_mask]), [3.0, 4.0], atol=0.02)

    # Minimum distance deduplication: twin peaks 0.10 s apart collapse to 1 when min_distance_s=0.20
    t2 = np.arange(1000, dtype=float) / fs
    y2 = np.zeros_like(t2)
    _add_gauss_peak(y2, t2, 5.00, 1.0, sigma_s=0.02)
    _add_gauss_peak(y2, t2, 5.10, 1.8, sigma_s=0.02)
    info_dist = detect_spontaneous_peaks(t2, y2, fs, min_height_pct=0.2, top_pct=100.0, min_distance_s=0.2)
    info_nodist = detect_spontaneous_peaks(t2, y2, fs, min_height_pct=0.2, top_pct=100.0, min_distance_s=0.0)
    assert info_dist.n_peaks == 1
    assert np.isclose(info_dist.a_ref_pct, 1.8, atol=0.02)
    assert info_nodist.n_peaks == 2
    assert np.isclose(info_nodist.a_ref_pct, 1.4, atol=0.03)

    # Event masking [-5 s, +30 s]: huge 15% response inside event window is ignored
    t3 = np.arange(int(100.0 * fs), dtype=float) / fs
    env3 = np.full_like(t3, 2.0)
    # Baseline spontaneous peaks at 5, 10, 15, 20 s (amp = 2% ΔF/F₀ -> 0.04 V on 2.0 V)
    for c in (5.0, 10.0, 15.0, 20.0):
        _add_gauss_peak(env3, t3, c, 0.04, sigma_s=0.08)
    # Imposed external event at t=40 s -> masks [35, 70] s, containing huge +15% peak at t=42 s
    _add_gauss_peak(env3, t3, 42.0, 0.30, sigma_s=0.15)
    proc3 = Processed(time_s=t3, envelope=env3, output_hz=fs, edge_margin_s=0.5)
    info_masked = sweep_spontaneous_peak_info(
        proc3, 100.0, min_height_pct=0.2, top_pct=25.0, min_distance_s=0.2, event_onsets_s=np.array([40.0])
    )
    assert info_masked.usable
    assert info_masked.n_peaks == 4
    assert np.isclose(info_masked.a_ref_pct, 2.0, atol=0.15)
    assert all(pt < 35.0 or pt > 70.0 for pt in info_masked.peak_times_s)

    # Edge cases: no peaks, empty unmasked baseline, invalid parameters
    info_zero = detect_spontaneous_peaks(t2, np.zeros_like(t2), fs, min_height_pct=0.2)
    assert info_zero.status == "no_spontaneous_peaks" and not info_zero.usable

    info_empty = detect_spontaneous_peaks(t2, y2, fs, baseline_mask=np.zeros(len(t2), dtype=bool))
    assert info_empty.status == "no_unmasked_baseline" and not info_empty.usable

    for bad in ((0.0, 10.0, 0.2), (0.2, 0.0, 0.2), (0.2, 101.0, 0.2), (0.2, 10.0, -0.1), (float("nan"), 10.0, 0.2)):
        with pytest.raises(ValueError):
            validate_spont_params(*bad)


def _write_gain_scaled_infusion_h5(
    path: Path,
    *,
    gain: float,
    duration_s: float = 30.0,
    onset_s: float = 18.0,
    fs: float = 2000.0,
) -> Path:
    """Create a synthetic interleaved TTL infusion H5 whose spontaneous peaks & drug step scale by `gain`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_channels = 6
    names = [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig", b"FP_Green_Sig"]
    units = [b"mV", b"mV", b"V", b"V", b"V", b"V"]
    scale = 0.001
    n = int(round(duration_s * fs))
    t = np.arange(n, dtype=float) / fs

    # Constant baseline F0 = 2.0 V
    dff = np.zeros_like(t)
    # 10 spontaneous baseline peaks between 2 s and 16 s; 9 small (0.5*gain %) and 1 top-10% peak (2.0*gain %)
    for idx, center in enumerate(np.linspace(2.0, 15.5, 10)):
        amp_pct = (2.0 if idx == 9 else 0.5) * gain
        _add_gauss_peak(dff, t, center, amp_pct, sigma_s=0.10)
    # Post-infusion drug step = 4.0 * gain % ΔF/F₀ -> exactly 2.0 × A_spont regardless of gain!
    dff += np.where(t >= onset_s + 0.5, 4.0 * gain, 0.0)

    f_on = 2.0 * (1.0 + dff / 100.0)
    led_on = ((t * 1000.0) % 20.0) < 5.0
    sig = np.zeros((n_channels, n), dtype=float)
    sig[3, (t >= onset_s) & (t < onset_s + 0.4)] = 5.0
    sig[5] = np.where(led_on, f_on + 0.1, 0.1)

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


def test_infusion_bleach_multi_infusion_scale_invariance_and_exports(tmp_path):
    # Mouse 1 has 1.0x gain (A_spont = 2%, drug step = 4% ΔF/F₀ -> 2.0 × A_spont)
    # Mouse 2 has 2.5x gain (A_spont = 5%, drug step = 10% ΔF/F₀ -> 2.0 × A_spont)
    h5_m1 = _write_gain_scaled_infusion_h5(tmp_path / "M1_Cocaine.h5", gain=1.0)
    h5_m2 = _write_gain_scaled_infusion_h5(tmp_path / "M2_Cocaine.h5", gain=2.5)
    proc = Parameters(
        processing_mode="interleaved_ttl",
        red_enabled=False,
        green_enabled=True,
        green_channel=6,
        ttl_period_ms=20.0,
        ttl_pulse_ms=5.0,
        green_ttl_delay_ms=0.0,
        ttl_skip_ms=1.5,
        ttl_avg_ms=2.5,
        ttl_dark_skip_ms=1.5,
        ttl_dark_avg_ms=2.5,
        ttl_subtract_dark=True,
        bleach_detrend=False,
    )

    # 1. Single-recording Infusion bleaching + Multiple infusions + export
    pipe = Pipeline()
    rec1 = inspect_h5(h5_m1)
    prev1 = pipe.run(rec1, "sweep_0001", None, proc)
    bleach_params = InfusionBleachParameters(
        model="mean",
        baseline_window="auto_pre_infusion",
        fp_color="green",
        signal="spont_peak",
        time_axis="infusion",
        smooth_s=0.0,
        spont_min_height_pct=0.2,
        spont_top_pct=10.0,
        spont_min_distance_s=0.2,
    )
    b_res = analyze_infusion_bleach(prev1, bleach_params)
    assert b_res.spont_status == "included"
    assert b_res.spont_info is not None
    assert b_res.spont_info.n_peaks == 10
    assert b_res.spont_info.n_top_peaks == 1
    assert np.isclose(b_res.spont_info.a_ref_pct, 2.0, atol=0.15)
    post = b_res.time_s >= 20.0
    assert np.isclose(float(np.nanmedian(b_res.display_values[post])), 2.0, atol=0.15)

    mi_params = SweepMultiInfusionParameters(
        pre_s=4.0,
        post_s=8.0,
        fp_color="green",
        signal="spont_peak",
        baseline_mode="mean",
    )
    mi_res = analyze_sweep_multi_infusions(prev1, mi_params)
    assert mi_res.spont is not None and mi_res.spont_info is not None and mi_res.spont_info.usable
    assert np.isclose(float(np.nanmedian(mi_res.display.mean[mi_res.time_s >= 2.0])), 2.0, atol=0.15)

    exp_dir = export_result(
        tmp_path / "single_exports",
        prev1.raw,
        prev1.session,
        prev1.processed,
        prev1.params,
        prev1.alignment,
        green=prev1.green_processed,
        infusion_bleach=b_res,
        multi_infusion=mi_res,
    )
    meta = json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["infusion_bleach_analysis"]["spont_status"] == "included"
    assert meta["infusion_bleach_analysis"]["spontaneous_peak_norm"]["n_peaks"] == 10
    assert meta["multi_infusion_analysis"]["spontaneous_peak_norm"]["status"] == "included"
    assert (exp_dir / "multi_infusion_average_spont.csv").is_file()

    # 2. Infusion Multi-Comparison across M1 (1x) and M2 (2.5x): raw ΔF/F₀ differs 2.5x, spont_peak aligns to ~2.0!
    entries = [
        InfusionEntry("e1", h5_m1, "sweep_0001", "M1", "Cocaine", True),
        InfusionEntry("e2", h5_m2, "sweep_0001", "M2", "Cocaine", True),
    ]
    multi_params = MultiInfusionParameters(
        analysis_mode="bleach",
        fp_color="green",
        model="mean",
        signal="spont_peak",
        baseline_window="auto_pre_infusion",
        smooth_s=0.0,
        spont_min_height_pct=0.2,
        spont_top_pct=10.0,
        spont_min_distance_s=0.2,
    )
    res_multi = compute_multi_infusions(entries, proc, multi_params, cache=MultiSweepCache())
    grp = res_multi.drug_summaries["Cocaine"]
    post_m = grp.time_s >= 2.0
    # Raw ΔF/F₀ has huge SEM (~3.0%) because M1=4% and M2=10%
    assert float(np.nanmedian(grp.sem_dff[post_m])) > 2.5
    # Spontaneous-peak normalized mean is ~2.0 with near-zero across-mouse SEM!
    assert np.isclose(float(np.nanmedian(grp.mean_spont[post_m])), 2.0, atol=0.15)
    assert float(np.nanmedian(grp.sem_spont[post_m])) < 0.15

    # Epoch mode in Infusion Multi-Comparison also computes spont_peak cleanly
    res_epoch = compute_multi_infusions(
        entries,
        proc,
        replace(multi_params, analysis_mode="epoch", epoch_pre_s=3.0, epoch_post_s=6.0),
        cache=MultiSweepCache(),
    )
    ep_grp = res_epoch.drug_summaries["Cocaine"]
    assert np.isclose(float(np.nanmedian(ep_grp.mean_spont[ep_grp.time_s >= 2.0])), 2.0, atol=0.2)

    # Dataset JSON & export round-trip
    ds_path = tmp_path / "inf_spont.json"
    save_dataset(ds_path, entries, multi_params, proc)
    _, loaded_p, _, warns = load_dataset(ds_path)
    assert not warns
    assert loaded_p.signal == "spont_peak"
    assert loaded_p.spont_min_height_pct == 0.2
    assert loaded_p.spont_top_pct == 10.0
    assert loaded_p.spont_min_distance_s == 0.2

    m_exp = export_infusion_multi(tmp_path / "inf_multi_exp", res_multi)
    m_meta = json.loads((m_exp / "metadata.json").read_text(encoding="utf-8"))
    assert m_meta["parameters"]["signal"] == "spont_peak"
    assert m_meta["entries"][0]["spont_status"] == "included"
    diag_csv = (m_exp / "entry_fit_diagnostics.csv").read_text(encoding="utf-8")
    assert "spont_a_ref_pct" in diag_csv


def test_behavioral_events_gonogo_multi_qc_and_settings(tmp_path):
    # Create a GoNoGo session with pre-task baseline spontaneous peaks before the first trial
    h5_gn, sess_gn = _make_gonogo_fixture(tmp_path / "M1_GN", "M1_GoTone_D1", fs=2000.0, carrier_hz=231.0, hit_amp=0.25)
    proc = Parameters(processing_mode="demodulation", carrier_hz=231.0, red_enabled=True, green_enabled=False)
    pipe = Pipeline()
    rec = inspect_h5(h5_gn)
    prev = pipe.run(rec, "sweep_0001", sess_gn, proc)
    assert prev.processed is not None

    # Inject clear baseline spontaneous peaks inside the unmasked pre-task window [0.3, 2.0) s
    # (first fixture trial starts at 7.0 s, so the -5/+30 s event mask begins at 2.0 s).
    t = prev.processed.time_s
    env = prev.processed.envelope.copy()
    f0_med = float(np.median(env))
    for c, pct in ((0.55, 1.0), (0.90, 1.5), (1.25, 2.0), (1.65, 4.0)):
        _add_gauss_peak(env, t, c, f0_med * pct / 100.0, sigma_s=0.04)
    proc_sp = replace(prev.processed, envelope=env, sweep_bleach=None)

    # GoNoGo single-session
    gn_params = GoNoGoParameters(
        pre_s=1.0, post_s=2.0, fp_color="red", baseline_mode="mean", signal="spont_peak",
        spont_min_height_pct=0.2, spont_top_pct=25.0, spont_min_distance_s=0.2,
    )
    gn_res = analyze_gonogo(prev.raw, prev.session, proc_sp, prev.alignment, gn_params)
    assert gn_res.spont_info is not None and gn_res.spont_info.usable
    assert gn_res.spont_info.n_peaks >= 4
    assert gn_res.groups["Hit"].spont is not None
    assert gn_res.groups["Hit"].display is gn_res.groups["Hit"].spont
    assert np.allclose(
        gn_res.groups["Hit"].spont.mean,
        gn_res.groups["Hit"].dff.mean / gn_res.spont_info.a_ref_pct,
        equal_nan=True,
    )

    # Reward + Lick + QC exclusion preservation
    rw_params = RewardParameters(source="p0", signal="spont_peak", pre_s=1.0, post_s=2.0, fp_color="red", baseline_mode="mean")
    rw_res = analyze_rewards(prev.raw, prev.session, proc_sp, prev.alignment, rw_params)
    assert rw_res.spont is not None and rw_res.spont_info is not None and rw_res.spont_info.usable
    assert rw_res.display is rw_res.spont
    if rw_res.trials:
        first_t = rw_res.trials[0]
        from fp_viewer.rewards import lick_event_key
        key = lick_event_key("reward_first_lick", {"reward_onset_s": first_t["onset_s"], "event": first_t["trial"]})
        rw_qc = apply_reward_qc(rw_res, {key: LickQCEdit(exclude_reward=True)})
        assert rw_qc.spont is not None
        assert len(rw_qc.spont.numbers) == max(0, len(rw_res.spont.numbers) - 1)

    lk_params = LickParameters(pre_s=0.5, post_s=1.0, quiet_s=0.5, signal="spont_peak")
    lk_res = analyze_licks(prev.raw, prev.session, proc_sp, prev.alignment, rw_res, lk_params)
    assert lk_res.spont_info is not None and lk_res.spont_info.usable
    lk_qc = apply_lick_qc(lk_res, {})
    assert lk_qc.groups["reward_first_lick"].spont is not None

    # Tone single-session
    tn_params = ToneParameters(pre_s=1.0, post_s=2.0, fp_color="red", baseline_mode="mean", signal="spont_peak")
    tn_res = analyze_tones(prev.raw, prev.session, proc_sp, prev.alignment, tn_params)
    assert tn_res.spont_groups is not None and tn_res.spont_info is not None and tn_res.spont_info.usable

    # Export single-recording GoNoGo + Reward + Lick + Tone with spont_peak
    exp_dir = export_result(
        tmp_path / "ev_exports",
        prev.raw, prev.session, proc_sp, prev.params, prev.alignment,
        reward=rw_res, lick=lk_res, tone=tn_res, gonogo=gn_res,
    )
    meta = json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["gonogo_analysis"]["spontaneous_peak_norm"]["status"] == "included"
    assert meta["reward_analysis"]["spontaneous_peak_norm"]["status"] == "included"
    assert (exp_dir / "gonogo_hit_average_spont.csv").is_file()
    assert (exp_dir / "reward_average_spont.csv").is_file()

    # Go/NoGo Multi-Comparison dataset round-trip + export
    gn_entries = [GoNoGoEntry("g1", h5_gn, "sweep_0001", sess_gn, "M1", "Pretraining", True)]
    gn_multi_params = MultiGoNoGoParameters(
        fp_color="red", signal="spont_peak", pre_s=1.0, post_s=2.0, smooth_s=0.0,
        spont_min_height_pct=0.2, spont_top_pct=10.0, spont_min_distance_s=0.2,
    )
    gn_multi_res = compute_multi_gonogo(gn_entries, proc, gn_multi_params, cache=GoNoGoSweepCache())
    gn_ds = tmp_path / "gn_spont.json"
    save_gonogo_dataset(gn_ds, gn_entries, gn_multi_params, proc)
    _, loaded_gn_p, _, gn_warns = load_gonogo_dataset(gn_ds)
    assert not gn_warns
    assert loaded_gn_p.signal == "spont_peak"
    assert loaded_gn_p.spont_min_height_pct == 0.2

    gn_exp = export_gonogo_multi(tmp_path / "gn_multi_exp", gn_multi_res)
    assert "spont_a_ref_pct" in (gn_exp / "entry_diagnostics.csv").read_text(encoding="utf-8")

    # Settings persistence for all panels
    cfg_path = tmp_path / "settings.json"
    save_settings(
        proc, tmp_path, cfg_path,
        reward=rw_params,
        lick=lk_params,
        tone=tn_params,
        infusion_bleach=InfusionBleachParameters(signal="spont_peak", spont_min_height_pct=0.35, spont_top_pct=15.0, spont_min_distance_s=0.25),
        infusion_multi=MultiInfusionParameters(signal="spont_peak", spont_min_height_pct=0.3, spont_top_pct=12.0, spont_min_distance_s=0.15),
        gonogo=gn_params,
        gonogo_multi=gn_multi_params,
        multi_infusion=SweepMultiInfusionParameters(signal="spont_peak", spont_min_height_pct=0.25),
    )
    rw_ld, _ = load_view_settings(cfg_path)
    assert rw_ld.signal == "spont_peak"
    assert load_lick_settings(cfg_path).signal == "spont_peak"
    assert load_tone_settings(cfg_path).signal == "spont_peak"
    assert load_infusion_bleach_settings(cfg_path).spont_min_height_pct == 0.35
    assert load_infusion_multi_settings(cfg_path).spont_top_pct == 12.0
    assert load_gonogo_settings(cfg_path).signal == "spont_peak"
    assert load_gonogo_multi_settings(cfg_path).signal == "spont_peak"
    assert load_multi_infusion_settings(cfg_path).spont_min_height_pct == 0.25


def test_gui_spont_peak_controls_and_visual_peak_markers(tmp_path, app):
    h5_m1 = _write_gain_scaled_infusion_h5(tmp_path / "M1_Cocaine.h5", gain=1.0)
    settings_file = tmp_path / "gui_spont_settings.json"
    win = MainWindow(data_root=tmp_path, settings_path=settings_file, auto_discover=False)
    try:
        win.show()
        app.processEvents()

        # 1. Recording Preview -> Infusion bleaching tab: SpontPeakConfigRow toggles & peak markers appear
        bp = win.bleach_panel
        win.plot_tabs.setCurrentWidget(bp)
        app.processEvents()
        assert not bp.spont_config.isVisible()
        bp.signal.setCurrentIndex(bp.signal.findData("spont_peak"))
        app.processEvents()
        assert bp.spont_config.isVisible()

        win.scan()
        wait_for(lambda: win.job is None and win.recording_box.count() >= 2)
        win.recording_box.setCurrentIndex(1)
        win.processing_mode.setCurrentIndex(win.processing_mode.findData("interleaved_ttl"))
        win.red_enabled.setChecked(False)
        win.green_enabled.setChecked(True)
        win.bleach_detrend_check.setChecked(False)
        win.apply()
        wait_for(lambda: win.job is None and win.preview is not None)

        bp.model.setCurrentIndex(bp.model.findData("mean"))
        bp.color.setCurrentIndex(bp.color.findData("green"))
        bp.signal.setCurrentIndex(bp.signal.findData("spont_peak"))
        bp.spont_config.set_values(0.2, 10.0, 0.2)
        win.compute_infusion_bleach()
        wait_for(lambda: win.job is None and bp.result is not None)
        app.processEvents()
        assert bp.result.spont_status == "included"
        # Verify visual peak markers + reference line were added to fit_plot and corrected_plot
        assert len(bp._peak_items) >= 3
        assert "A_spont=" in bp.summary.text()

        # 2. Infusion Multi-Comparison: SpontPeakConfigRow visibility + Fit QC markers
        win.set_mode("infusion")
        app.processEvents()
        imp = win.infusion_multi_panel
        assert not imp.spont_config.isVisible()
        imp.signal.setCurrentIndex(imp.signal.findData("spont_peak"))
        app.processEvents()
        assert imp.spont_config.isVisible()
        imp.spont_config.set_values(0.25, 10.0, 0.2)
        assert imp.parameters().signal == "spont_peak"
        assert imp.parameters().spont_min_height_pct == 0.25

        # 3. Go/NoGo Multi-Comparison: SpontPeakConfigRow visibility
        win.set_mode("gonogo")
        app.processEvents()
        gmp = win.gonogo_multi_panel
        assert not gmp.spont_config.isVisible()
        gmp.signal.setCurrentIndex(gmp.signal.findData("spont_peak"))
        app.processEvents()
        assert gmp.spont_config.isVisible()
        assert gmp.parameters().signal == "spont_peak"
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()
