import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from fp_viewer.data import inspect_h5
from fp_viewer.gui import MainWindow
from fp_viewer.infusion_multi import (
    InfusionEntry,
    MultiInfusionParameters,
    MultiSweepCache,
    assign_drug_colors,
    compute_multi_infusions,
    is_likely_infusion_filename,
    load_dataset,
    save_dataset,
    suggest_mouse_and_drug,
)
from fp_viewer.infusion_multi_export import export_infusion_multi
from fp_viewer.processing import Cancelled, Parameters
from fp_viewer.settings import load_infusion_multi_settings
from test_gui import wait_for


def _write_synth_infusion_h5(
    path: Path,
    *,
    duration_s: float = 16.0,
    fs: float = 4000.0,
    onsets_s: list[float],
    red_env_fn,
    green_env_fn=None,
    red_phase: float = 0.2,
    green_phase: float = 0.7,
    sweeps: list[str] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_channels = 6 if green_env_fn is not None else 5
    names = [b"Cell", b"LFP", b"Harp", b"Syringe", b"FP_Red_Sig"]
    if green_env_fn is not None:
        names.append(b"FP_Green_Sig")
    units = [b"mV", b"mV", b"V", b"V"] + [b"V"] * (n_channels - 4)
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

        for idx, sweep_name in enumerate(sweeps or ["sweep_0001"]):
            signals = np.zeros((n_channels, n), dtype=float)
            for onset in onsets_s:
                signals[3, (t >= onset) & (t < onset + 0.4)] = 5.0
            red_env = red_env_fn(t, idx)
            signals[4] = 1.5 + red_env * np.cos(2.0 * np.pi * 531.0 * t + red_phase + idx * 0.3)
            if green_env_fn is not None:
                green_env = green_env_fn(t, idx)
                signals[5] = 1.2 + green_env * np.cos(2.0 * np.pi * 331.0 * t + green_phase + idx * 0.3)
            grp = f.create_group(sweep_name)
            grp["timestamp"] = [[float(idx * duration_s)]]
            grp["analogScans"] = np.rint(signals / scale).astype(np.int16)
    return path


def test_auto_suggestion_colors_and_dataset_roundtrip(tmp_path):
    assert suggest_mouse_and_drug(Path("Data/Wavesurfer/MTH171/MTH171_Cocaine0125_FPOnly_0001.h5")) == ("MTH171", "Cocaine0125")
    assert suggest_mouse_and_drug(Path("Data/Wavesurfer/MTH175/MTH175_Saline_FPOnly_0001.h5")) == ("MTH175", "Saline")
    assert suggest_mouse_and_drug(Path("Data/Wavesurfer/MTH171/MTH166_FP_2_0001.h5")) == ("MTH171", "2")
    assert suggest_mouse_and_drug(Path("Example/MTH171_4_0005.h5")) == ("MTH171", "4")

    assert is_likely_infusion_filename("MTH171_Cocaine0125_FPOnly_0001.h5") is True
    assert is_likely_infusion_filename("MTH175_Saline_FPOnly_0001.h5") is True
    assert is_likely_infusion_filename("MTH171_RW_FPOnly_0001.h5") is False
    assert is_likely_infusion_filename("MTH175_Tone_FPOnly_0001.h5") is False

    colors = assign_drug_colors(["Meth", "Saline", "Cocaine"], reference_drug="Saline")
    assert colors["Saline"] == "#1c7585"
    assert len(set(colors.values())) == 3

    existing_h5 = _write_synth_infusion_h5(
        tmp_path / "M1" / "M1_Saline_0001.h5",
        onsets_s=[4.0],
        red_env_fn=lambda t, _: np.full_like(t, 1.0),
    )
    missing_h5 = tmp_path / "M2" / "M2_Missing_0001.h5"
    entries = [
        InfusionEntry("e1", existing_h5, "sweep_0001", "M1", "Saline", True),
        InfusionEntry("e2", missing_h5, "sweep_0001", "M2", "Cocaine", True),
    ]
    params = MultiInfusionParameters(model="linear", reference_drug="Saline", show_subtracted=True, trace_display="raw")
    with pytest.raises(ValueError, match="Unknown trace display mode"):
        MultiInfusionParameters(trace_display="invalid").validate()
    proc = Parameters(output_hz=20.0, lowpass_hz=5.0)
    ds_path = tmp_path / "dataset.json"
    save_dataset(ds_path, entries, params, proc)

    loaded_entries, loaded_params, loaded_proc, warnings = load_dataset(ds_path)
    assert len(loaded_entries) == 1
    assert loaded_entries[0].path == existing_h5.resolve()
    assert loaded_entries[0].mouse == "M1" and loaded_entries[0].drug == "Saline"
    assert loaded_params == params
    assert loaded_proc.output_hz == 20.0
    assert len(warnings) == 1 and "Missing file skipped" in warnings[0]


def test_within_mouse_across_mice_hierarchical_and_subtraction_accuracy(tmp_path):
    # Synthetic 2-mouse x 3-drug cohort with distinct infusion onsets and bi-exponential bleaching.
    # M1: Saline=0%, Cocaine=+10%, Meth=+20%
    # M2: Saline=0%, Cocaine=+14%, Meth=+24%
    # Plus extra Saline sweep for M1 (+0%) to verify hierarchical averaging keeps n=2 mice (not 3 sweeps).
    def make_env(onset: float, step_frac: float, a1: float, tau1: float, a2: float, tau2: float, c: float):
        def fn(t, idx):
            u = t - 0.3
            f0 = a1 * np.exp(-u / tau1) + a2 * np.exp(-u / tau2) + c
            resp = np.where((t >= onset + 2.0) & (t <= onset + 7.0), step_frac, 0.0)
            return f0 * (1.0 + resp)
        return fn

    files = [
        ("e1", "M1", "Saline", _write_synth_infusion_h5(
            tmp_path / "M1" / "M1_Saline_0001.h5", duration_s=30.0, onsets_s=[16.0],
            red_env_fn=make_env(16.0, 0.00, 0.25, 1.2, 0.40, 5.0, 1.0),
        )),
        ("e2", "M1", "Saline", _write_synth_infusion_h5(
            tmp_path / "M1" / "M1_Saline_0002.h5", duration_s=30.0, onsets_s=[17.0],
            red_env_fn=make_env(17.0, 0.00, 0.20, 1.4, 0.35, 5.5, 1.1),
        )),
        ("e3", "M1", "Cocaine", _write_synth_infusion_h5(
            tmp_path / "M1" / "M1_Cocaine_0001.h5", duration_s=30.0, onsets_s=[16.5],
            red_env_fn=make_env(16.5, 0.10, 0.30, 1.1, 0.35, 4.8, 0.9),
        )),
        ("e4", "M1", "Meth", _write_synth_infusion_h5(
            tmp_path / "M1" / "M1_Meth_0001.h5", duration_s=30.0, onsets_s=[15.8],
            red_env_fn=make_env(15.8, 0.20, 0.28, 1.3, 0.45, 5.2, 1.05),
        )),
        ("e5", "M2", "Saline", _write_synth_infusion_h5(
            tmp_path / "M2" / "M2_Saline_0001.h5", duration_s=30.0, onsets_s=[17.2],
            red_env_fn=make_env(17.2, 0.00, 0.22, 1.5, 0.50, 6.0, 1.2),
        )),
        ("e6", "M2", "Cocaine", _write_synth_infusion_h5(
            tmp_path / "M2" / "M2_Cocaine_0001.h5", duration_s=30.0, onsets_s=[15.6],
            red_env_fn=make_env(15.6, 0.14, 0.32, 1.2, 0.40, 4.6, 0.95),
        )),
        ("e7", "M2", "Meth", _write_synth_infusion_h5(
            tmp_path / "M2" / "M2_Meth_0001.h5", duration_s=30.0, onsets_s=[16.8],
            red_env_fn=make_env(16.8, 0.24, 0.26, 1.3, 0.38, 5.4, 1.0),
        )),
    ]
    entries = [InfusionEntry(eid, p, "sweep_0001", m, d, True) for eid, m, d, p in files]
    proc = Parameters(lowpass_hz=5.0, output_hz=20.0)
    params = MultiInfusionParameters(
        analysis_mode="bleach",
        model="exp2_offset",
        signal="dff",
        reference_drug="Saline",
        show_subtracted=True,
        smooth_s=0.0,
    )
    cache = MultiSweepCache()
    res = compute_multi_infusions(entries, proc, params, cache=cache)
    assert len(cache) == 7
    assert res.mice == ["M1", "M2"]
    assert res.drugs == ["Cocaine", "Meth", "Saline"]
    assert res.mouse_drug_traces[("M1", "Saline")].sweep_count == 2

    # Check infusion-onset alignment and exact response recovery in across-mice summaries.
    coc_grp = res.drug_summaries["Cocaine"]
    meth_grp = res.drug_summaries["Meth"]
    sal_grp = res.drug_summaries["Saline"]
    assert coc_grp.mice == ["M1", "M2"]
    assert meth_grp.mice == ["M1", "M2"]
    assert sal_grp.mice == ["M1", "M2"]
    assert np.all(sal_grp.n_dff == 2)  # Hierarchical mouse-level n=2, NOT 3 sweeps!

    resp_mask = (coc_grp.time_s >= 2.5) & (coc_grp.time_s <= 6.5)
    base_mask = (coc_grp.time_s >= -2.5) & (coc_grp.time_s <= -0.5)
    assert np.mean(coc_grp.mean_dff[base_mask]) == pytest.approx(0.0, abs=0.2)
    assert np.mean(coc_grp.mean_dff[resp_mask]) == pytest.approx(12.0, abs=0.3)
    assert np.mean(coc_grp.sem_dff[resp_mask]) == pytest.approx(2.0, abs=0.2)

    meth_resp = (meth_grp.time_s >= 2.5) & (meth_grp.time_s <= 6.5)
    assert np.mean(meth_grp.mean_dff[meth_resp]) == pytest.approx(22.0, abs=0.3)
    assert np.mean(meth_grp.sem_dff[meth_resp]) == pytest.approx(2.0, abs=0.2)

    # Paired Drug - Saline subtraction
    sub_coc = res.subtracted_summaries["Cocaine"]
    sub_resp = (sub_coc.time_s >= 2.5) & (sub_coc.time_s <= 6.5)
    assert np.mean(sub_coc.mean_dff[sub_resp]) == pytest.approx(12.0, abs=0.3)

    # Warm cache hit on model change without re-reading H5
    res_lin = compute_multi_infusions(entries, proc, MultiInfusionParameters(model="linear"), cache=cache)
    assert res_lin.drug_summaries["Cocaine"].mice == ["M1", "M2"]

    # Mouse missing reference drug is excluded from Drug - Saline cohort summary cleanly
    m3_coc = _write_synth_infusion_h5(
        tmp_path / "M3" / "M3_Cocaine_0001.h5", duration_s=30.0, onsets_s=[16.0],
        red_env_fn=make_env(16.0, 0.30, 0.25, 1.2, 0.40, 5.0, 1.0),
    )
    entries_with_m3 = entries + [InfusionEntry("e8", m3_coc, "sweep_0001", "M3", "Cocaine", True)]
    res_m3 = compute_multi_infusions(entries_with_m3, proc, params, cache=cache)
    assert res_m3.drug_summaries["Cocaine"].mice == ["M1", "M2", "M3"]
    assert res_m3.subtracted_summaries["Cocaine"].mice == ["M1", "M2"]
    assert "M3" in res_m3.subtracted_summaries["Cocaine"].excluded_mice
    assert any("M3" in w for w in res_m3.warnings)

    # Multi-infusion epoch workflow + custom grid + Z-score + cancellation
    res_ep = compute_multi_infusions(
        entries,
        proc,
        MultiInfusionParameters(
            analysis_mode="epoch",
            model="mean",
            signal="z",
            epoch_pre_s=1.0,
            epoch_post_s=2.0,
            epoch_mode="cumulative",
        ),
        cache=cache,
    )
    assert res_ep.drug_summaries["Cocaine"].mice == ["M1", "M2"]
    assert len(res_ep.drug_summaries["Cocaine"].time_s) > 0

    with pytest.raises(Cancelled):
        compute_multi_infusions(entries, proc, params, cache=cache, cancel=lambda: True)


def test_mixed_red_green_and_no_syringe_graceful_exclusion(tmp_path):
    red_only = _write_synth_infusion_h5(
        tmp_path / "M1" / "M1_Saline_0001.h5", onsets_s=[4.0],
        red_env_fn=lambda t, _: 1.0 + 0.2 * np.exp(-t / 10.0),
    )
    dual_color = _write_synth_infusion_h5(
        tmp_path / "M1" / "M1_Cocaine_0001.h5", onsets_s=[4.0],
        red_env_fn=lambda t, _: 1.0 + 0.2 * np.exp(-t / 10.0),
        green_env_fn=lambda t, _: (1.0 + 0.2 * np.exp(-t / 10.0)) * np.where(t >= 6.0, 1.15, 1.0),
    )
    no_pulse = _write_synth_infusion_h5(
        tmp_path / "M2" / "M2_Cocaine_0001.h5", onsets_s=[],
        red_env_fn=lambda t, _: np.full_like(t, 1.0),
        green_env_fn=lambda t, _: np.full_like(t, 1.0),
    )
    entries = [
        InfusionEntry("e1", red_only, "sweep_0001", "M1", "Saline", True),
        InfusionEntry("e2", dual_color, "sweep_0001", "M1", "Cocaine", True),
        InfusionEntry("e3", no_pulse, "sweep_0001", "M2", "Cocaine", True),
    ]
    res = compute_multi_infusions(
        entries,
        Parameters(lowpass_hz=5.0, output_hz=20.0),
        MultiInfusionParameters(fp_color="green", model="linear"),
    )
    by_id = {er.entry.entry_id: er for er in res.entries}
    assert by_id["e1"].status == "excluded"
    assert by_id["e2"].status == "included"
    assert by_id["e3"].status == "excluded"
    assert res.drugs == ["Cocaine"]


def test_gui_isolated_infusion_multi_mode_and_export(app, tmp_path, monkeypatch):
    def make_h5(name: str, mouse: str, onset: float, boost: float):
        return _write_synth_infusion_h5(
            tmp_path / "data" / mouse / name,
            onsets_s=[onset],
            red_env_fn=lambda t, _: (1.2 + 0.3 * np.exp(-t / 15.0)) * np.where(t >= onset + 1.5, 1.0 + boost, 1.0),
        )

    paths = [
        make_h5("M1_Saline_0001.h5", "M1", 4.0, 0.0),
        make_h5("M1_Cocaine_0001.h5", "M1", 4.5, 0.12),
        make_h5("M2_Saline_0001.h5", "M2", 3.5, 0.0),
        make_h5("M2_Cocaine_0001.h5", "M2", 5.0, 0.16),
    ]
    before_stamps = [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]

    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    settings_path = tmp_path / "settings.json"
    window = MainWindow(settings_path=settings_path, auto_discover=False, initial_mode="infusion")
    try:
        window.show()
        assert window.mode_stack.currentWidget() is window.infusion_multi_panel
        assert window.infusion_mode_button.isChecked()
        assert not window.video_panels[0].isVisible()

        # Switch to preview and back to verify isolation & mode switcher.
        window.preview_mode_button.click()
        assert window.mode_stack.currentIndex() == 0
        window.infusion_mode_button.click()
        assert window.mode_stack.currentIndex() == 1

        mp = window.infusion_multi_panel
        mp.output_hz.setValue(20.0)
        mp.lowpass_hz.setValue(5.0)
        window.add_multi_files(paths)
        wait_for(lambda: window.job is None)
        assert mp.table.rowCount() == 4

        mp.reference_drug.setCurrentIndex(mp.reference_drug.findData("Saline"))
        mp.smooth.setValue(0.5)
        mp.run_button.click()
        wait_for(lambda: window.job is None, seconds=25)
        assert mp.result is not None
        assert mp.export_button.isEnabled()
        assert mp.mouse_box.count() == 2

        # Within-mouse view: verify separate Smoothed / Before smoothing / Overlay both modes without refitting.
        res_obj = mp.result
        assert mp.within_trace_mode.isEnabled() and mp.within_trace_mode.currentData() == "smoothed"
        assert len(mp._within_drug_curves) == 2  # Smoothed only: 1 curve per drug
        mp.within_trace_mode.setCurrentIndex(mp.within_trace_mode.findData("raw"))
        assert mp.result is res_obj
        assert mp.across_trace_mode.currentData() == "raw"
        assert len(mp._within_drug_curves) == 2  # Before smoothing only: 1 curve per drug
        raw_y = mp._within_drug_curves[0].yData
        assert np.allclose(raw_y, res_obj.mouse_drug_traces[("M1", "Cocaine")].dff, equal_nan=True)
        mp.within_trace_mode.setCurrentIndex(mp.within_trace_mode.findData("both"))
        assert len(mp._within_drug_curves) == 4  # Overlay both: 2 curves per drug
        mp.within_trace_mode.setCurrentIndex(mp.within_trace_mode.findData("smoothed"))
        mp.mouse_box.setCurrentIndex(1)
        mp.within_subtract_check.setChecked(True)
        assert mp.result is res_obj

        # Across-mice view: verify SEM FillBetweenItem paths, trace_display switch, individual mice, drug checkboxes.
        mp.view_tabs.setCurrentIndex(1)
        assert mp.across_subtract_check.isChecked()
        mp.across_subtract_check.setChecked(False)
        mp.across_trace_mode.setCurrentIndex(mp.across_trace_mode.findData("raw"))
        assert mp.within_trace_mode.currentData() == "raw"
        assert np.allclose(mp._across_items[5].yData, res_obj.drug_summaries["Cocaine"].mean_dff, equal_nan=True)
        mp.across_trace_mode.setCurrentIndex(mp.across_trace_mode.findData("smoothed"))
        assert np.allclose(mp._across_items[5].yData, res_obj.drug_summaries["Cocaine"].smoothed_mean_dff, equal_nan=True)
        mp.show_mice_check.setChecked(False)
        mp.show_mice_check.setChecked(True)
        assert set(mp.drug_checks) == {"Cocaine", "Saline"}
        mp.drug_checks["Saline"].setChecked(False)
        mp.drug_checks["Saline"].setChecked(True)
        assert len(mp.across_qc_env.xData) > 0

        # Export bundle + JSON provenance
        mp.export_button.click()
        wait_for(lambda: window.job is None, seconds=25)
        export_dir, = (tmp_path / "exports").iterdir()
        for fname in (
            "entry_fit_diagnostics.csv",
            "cohort_drug_summary.csv",
            "cohort_drug_subtracted_summary.csv",
            "summary_across_mice.png",
            "summary_within_mice.png",
            "metadata.json",
        ):
            assert (export_dir / fname).is_file(), fname
        meta = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["mice"] == ["M1", "M2"]
        assert meta["drugs"] == ["Cocaine", "Saline"]
        assert (export_dir / "mouse_traces" / "M1__Cocaine.csv").is_file()

        saved_multi = load_infusion_multi_settings(settings_path)
        assert saved_multi.reference_drug == "Saline"
        assert saved_multi.trace_display == "smoothed"
        assert [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths] == before_stamps
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_control_full_sweep_bleach_detrending_accuracy_scaling_alignment_and_exclusion(app, tmp_path, monkeypatch):
    # Long slow tau2 (= 45 s >> 10 s pre-infusion baseline), different raw baselines,
    # shifted infusion onsets (t_inf = 10 s vs 13 s) to prove infusion-aligned transfer,
    # multi-control sweep averaging (M2 has 2 Saline sweeps at 1.0x and 0.6x),
    # and missing-control exclusion (M3 has Cocaine only).
    def bleach_shape_inf_aligned(t_rel: np.ndarray, a1: float, tau1: float, a2: float, tau2: float, c: float) -> np.ndarray:
        # Decay starts well before infusion so t_rel = -9 s is finite & well-conditioned
        u = t_rel + 12.0
        return a1 * np.exp(-u / tau1) + a2 * np.exp(-u / tau2) + c

    def make_env(onset: float, scale: float, step_frac: float, a1: float, tau1: float, a2: float, tau2: float, c: float):
        def fn(t, _idx):
            t_rel = t - onset
            base = scale * bleach_shape_inf_aligned(t_rel, a1, tau1, a2, tau2, c)
            resp = np.where((t_rel >= 2.0) & (t_rel <= 20.0), step_frac, 0.0)
            return base * (1.0 + resp)
        return fn

    files = [
        ("m1_sal", "M1", "Saline", _write_synth_infusion_h5(
            tmp_path / "M1" / "M1_Saline_0001.h5", duration_s=50.0, onsets_s=[10.0],
            red_env_fn=make_env(10.0, 1.00, 0.00, 0.35, 3.0, 0.80, 45.0, 0.60),
        )),
        ("m1_coc", "M1", "Cocaine", _write_synth_infusion_h5(
            tmp_path / "M1" / "M1_Cocaine_0001.h5", duration_s=50.0, onsets_s=[13.0],
            red_env_fn=make_env(13.0, 0.75, 0.15, 0.35, 3.0, 0.80, 45.0, 0.60),
        )),
        ("m2_sal1", "M2", "Saline", _write_synth_infusion_h5(
            tmp_path / "M2" / "M2_Saline_0001.h5", duration_s=50.0, onsets_s=[10.0],
            red_env_fn=make_env(10.0, 1.00, 0.00, 0.30, 2.5, 0.90, 50.0, 0.55),
        )),
        ("m2_sal2", "M2", "Saline", _write_synth_infusion_h5(
            tmp_path / "M2" / "M2_Saline_0002.h5", duration_s=50.0, onsets_s=[11.0],
            red_env_fn=make_env(11.0, 0.60, 0.00, 0.30, 2.5, 0.90, 50.0, 0.55),
        )),
        ("m2_coc", "M2", "Cocaine", _write_synth_infusion_h5(
            tmp_path / "M2" / "M2_Cocaine_0001.h5", duration_s=50.0, onsets_s=[12.0],
            red_env_fn=make_env(12.0, 1.35, 0.25, 0.30, 2.5, 0.90, 50.0, 0.55),
        )),
        ("m3_coc", "M3", "Cocaine", _write_synth_infusion_h5(
            tmp_path / "M3" / "M3_Cocaine_0001.h5", duration_s=50.0, onsets_s=[10.5],
            red_env_fn=make_env(10.5, 1.00, 0.30, 0.30, 3.0, 0.70, 40.0, 0.50),
        )),
    ]
    entries = [InfusionEntry(eid, p, "sweep_0001", m, d, True) for eid, m, d, p in files]
    proc = Parameters(lowpass_hz=5.0, output_hz=20.0)

    # Validation: empty reference_drug raises explicit ValueError
    with pytest.raises(ValueError, match="Reference / Control"):
        compute_multi_infusions(
            entries, proc,
            MultiInfusionParameters(analysis_mode="bleach", reference_drug="", detrend_with_control=True),
        )

    params = MultiInfusionParameters(
        analysis_mode="bleach",
        reference_drug="Saline",
        detrend_with_control=True,
        control_align="infusion",
        signal="dff",
        smooth_s=0.0,
    )
    res = compute_multi_infusions(entries, proc, params)
    by_id = {er.entry.entry_id: er for er in res.entries}

    # Missing control mouse M3 excluded with explicit error; cohort Cocaine has M1 and M2 only
    assert by_id["m3_coc"].status == "excluded"
    assert "Missing valid 'Saline' control sweep" in by_id["m3_coc"].error
    assert res.drug_summaries["Cocaine"].mice == ["M1", "M2"]
    assert res.drug_summaries["Saline"].mice == ["M1", "M2"]

    # M1 Cocaine: exact 0.75x proportional scale + infusion-aligned recovery of 0% pre and +15% post
    m1_coc = by_id["m1_coc"]
    assert m1_coc.status == "included" and m1_coc.bleach is not None
    assert m1_coc.bleach.control_detrended is True
    assert m1_coc.bleach.control_scale == pytest.approx(0.75, rel=0.03)
    pre_m1 = (m1_coc.rel_time_s >= -8.0) & (m1_coc.rel_time_s <= -0.5)
    post_m1 = (m1_coc.rel_time_s >= 5.0) & (m1_coc.rel_time_s <= 17.0)
    assert float(np.nanmean(m1_coc.dff[pre_m1])) == pytest.approx(0.0, abs=0.4)
    assert float(np.nanmean(m1_coc.dff[post_m1])) == pytest.approx(15.0, abs=0.8)
    assert "Ctrl ×" in m1_coc.summary_tag()
    assert "Ctrl fit" in by_id["m1_sal"].summary_tag()

    # M2 Cocaine (averaged across 2 Saline sweeps with different raw intensities): +25% post
    m2_coc = by_id["m2_coc"]
    assert m2_coc.status == "included" and m2_coc.bleach is not None
    assert "2 sweeps averaged" in m2_coc.bleach.control_source
    pre_m2 = (m2_coc.rel_time_s >= -8.0) & (m2_coc.rel_time_s <= -0.5)
    post_m2 = (m2_coc.rel_time_s >= 5.0) & (m2_coc.rel_time_s <= 17.0)
    assert float(np.nanmean(m2_coc.dff[pre_m2])) == pytest.approx(0.0, abs=0.4)
    assert float(np.nanmean(m2_coc.dff[post_m2])) == pytest.approx(25.0, abs=0.8)

    # Cohort Cocaine = mean(15%, 25%) = +20%, Saline stays near 0%
    coh_coc = res.drug_summaries["Cocaine"]
    coh_sal = res.drug_summaries["Saline"]
    post_coh = (coh_coc.time_s >= 5.0) & (coh_coc.time_s <= 17.0)
    assert float(np.nanmean(coh_coc.mean_dff[post_coh])) == pytest.approx(20.0, abs=0.8)
    assert float(np.nanmean(coh_sal.mean_dff[post_coh])) == pytest.approx(0.0, abs=0.4)

    # Dataset JSON round-trip preserves detrend_with_control
    ds_path = tmp_path / "ctrl_bleach_ds.json"
    save_dataset(ds_path, entries, params, proc)
    _, loaded_p, _, _ = load_dataset(ds_path)
    assert loaded_p.detrend_with_control is True

    # Export writes control_detrended / control_source / control_scale columns and metadata
    out_dir = export_infusion_multi(tmp_path / "exports_ctrl", res)
    with (out_dir / "entry_fit_diagnostics.csv").open("r", encoding="utf-8") as fh:
        diag_rows = list(csv.DictReader(fh))
    by_diag = {r["entry_id"]: r for r in diag_rows}
    assert by_diag["m1_coc"]["control_detrended"] == "1"
    assert float(by_diag["m1_coc"]["control_scale"]) == pytest.approx(0.75, rel=0.03)
    assert "Saline" in by_diag["m1_coc"]["control_source"]
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["parameters"]["detrend_with_control"] is True
    assert "Control full-sweep Double exp" in meta["model_label"]

    # GUI workflow test: checkbox enablement, model lock, execution & Fit QC legend
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    window = MainWindow(settings_path=tmp_path / "ctrl_settings.json", auto_discover=False, initial_mode="infusion")
    try:
        mp = window.infusion_multi_panel
        mp.output_hz.setValue(20.0)
        mp.lowpass_hz.setValue(5.0)
        window.add_multi_files([p for _, _, _, p in files[:2]])
        wait_for(lambda: window.job is None)

        mp.reference_drug.setCurrentIndex(0)  # None
        assert not mp.detrend_with_control.isEnabled()
        assert mp.model.isEnabled()

        mp.reference_drug.setCurrentIndex(mp.reference_drug.findData("Saline"))
        assert mp.detrend_with_control.isEnabled()
        mp.detrend_with_control.setChecked(True)
        assert not mp.model.isEnabled()

        mp.run_button.click()
        wait_for(lambda: window.job is None and mp.result is not None, seconds=25)
        assert "Control double-exp (Saline)" in mp.across_summary.text()
        coc_idx = next(
            i for i in range(mp.across_qc_box.count())
            if "Cocaine" in mp.across_qc_box.itemText(i)
        )
        mp.across_qc_box.setCurrentIndex(coc_idx)
        legend_labels = [lbl.text for _, lbl in mp.across_qc_plot.legend.items]
        assert any("Scaled Saline F₀" in txt for txt in legend_labels), legend_labels
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_control_bleach_constrained_affine_recovery_clamping_and_gui(app, tmp_path, monkeypatch):
    from fp_viewer.infusion_bleach import _fit_constrained_affine

    # 1. Pure KKT unit tests for _fit_constrained_affine
    b_vec = np.linspace(1.30, 1.00, 100)
    # Interior feasible: a = 0.70, c = +0.40 with b_min = 0.85
    a, c, clamped = _fit_constrained_affine(b_vec, 0.70 * b_vec + 0.40, b_min=0.85, min_f0=1e-4)
    assert clamped is None
    assert a == pytest.approx(0.70, abs=1e-9)
    assert c == pytest.approx(0.40, abs=1e-9)

    # Interior feasible with negative c (faster-bleaching sweep) while positive at sweep end b_min=0.90
    # (a*b_min + c = 1.75*0.90 - 0.95 = 0.625 > min_f0, even though C_asymp at t->inf would be negative)
    a, c, clamped = _fit_constrained_affine(b_vec, 1.75 * b_vec - 0.95, b_min=0.90, min_f0=1e-4)
    assert clamped is None
    assert a == pytest.approx(1.75, abs=1e-9)
    assert c == pytest.approx(-0.95, abs=1e-9)

    # Rising baseline (negative OLS slope) -> clamped to a = 0, c = mean(y)
    y_rising = 1.50 - 0.30 * (b_vec - 1.0)
    a, c, clamped = _fit_constrained_affine(b_vec, y_rising, b_min=0.85, min_f0=1e-4)
    assert clamped == "slope"
    assert a == 0.0
    assert c == pytest.approx(float(np.mean(y_rising)), abs=1e-9)

    # Excessive negative sweep-end F0 -> clamped onto a*b_min + c = min_f0
    y_steep = 2.0 * b_vec - 1.20  # unconstrained at b_min=0.40 is 0.8 - 1.2 = -0.4 < min_f0
    a, c, clamped = _fit_constrained_affine(b_vec, y_steep, b_min=0.40, min_f0=1e-3)
    assert clamped == "floor"
    assert a > 0.0
    assert a * 0.40 + c == pytest.approx(1e-3, abs=1e-12)

    # Flat control curve (var_b == 0) -> constant baseline mean
    a, c, clamped = _fit_constrained_affine(np.ones(50), np.full(50, 1.25), b_min=1.0, min_f0=1e-4)
    assert clamped == "slope"
    assert a == 0.0
    assert c == pytest.approx(1.25, abs=1e-9)

    # Validation rejects unknown control_scaling mode
    with pytest.raises(ValueError, match="control scaling"):
        MultiInfusionParameters(control_scaling="unconstrained").validate()

    # 2. End-to-end synthetic multi-infusion comparison with extra non-bleaching constant floor c_true = +0.55 V
    # Physical LED-onset bleaching (t = 0 at WaveSurfer start) despite shifted infusion onsets (10 s vs 12 s)
    def bleach_shape_sweep_aligned(t: np.ndarray) -> np.ndarray:
        return 0.45 * np.exp(-t / 3.5) + 0.95 * np.exp(-t / 45.0) + 0.35

    def make_affine_env(onset: float, a_true: float, c_true: float, step_frac: float):
        def fn(t, _idx):
            t_rel = t - onset
            base = a_true * bleach_shape_sweep_aligned(t) + c_true
            resp = np.where((t_rel >= 2.0) & (t_rel <= 25.0), step_frac, 0.0)
            return base * (1.0 + resp)
        return fn

    def make_rising_pre_env(onset: float):
        def fn(t, _idx):
            t_rel = t - onset
            # Gently rising pre-infusion baseline -> must clamp slope a = 0 in constrained affine mode
            return np.where(t_rel < 0.0, 1.20 + 0.01 * (t_rel + 10.0), 1.30)
        return fn

    sal_h5 = _write_synth_infusion_h5(
        tmp_path / "M1" / "M1_Saline_0001.h5", duration_s=55.0, onsets_s=[10.0],
        red_env_fn=make_affine_env(10.0, 1.0, 0.0, 0.0),
    )
    drug_h5 = _write_synth_infusion_h5(
        tmp_path / "M1" / "M1_DrugA_0001.h5", duration_s=55.0, onsets_s=[12.0],
        red_env_fn=make_affine_env(12.0, 0.65, 0.55, 0.18),
    )
    rising_h5 = _write_synth_infusion_h5(
        tmp_path / "M1" / "M1_DrugB_0001.h5", duration_s=55.0, onsets_s=[11.0],
        red_env_fn=make_rising_pre_env(11.0),
    )
    entries = [
        InfusionEntry("m1_sal", sal_h5, "sweep_0001", "M1", "Saline", True),
        InfusionEntry("m1_da", drug_h5, "sweep_0001", "M1", "DrugA", True),
        InfusionEntry("m1_db", rising_h5, "sweep_0001", "M1", "DrugB", True),
    ]
    proc = Parameters(lowpass_hz=5.0, output_hz=20.0)

    p_prop = MultiInfusionParameters(
        analysis_mode="bleach", reference_drug="Saline",
        detrend_with_control=True, control_scaling="proportional", signal="dff",
    )
    p_aff = MultiInfusionParameters(
        analysis_mode="bleach", reference_drug="Saline",
        detrend_with_control=True, control_scaling="affine", signal="dff",
    )
    res_prop = compute_multi_infusions(entries, proc, p_prop)
    res_aff = compute_multi_infusions(entries, proc, p_aff)

    da_prop = next(er for er in res_prop.entries if er.entry.entry_id == "m1_da")
    da_aff = next(er for er in res_aff.entries if er.entry.entry_id == "m1_da")
    db_aff = next(er for er in res_aff.entries if er.entry.entry_id == "m1_db")

    assert da_aff.status == "included" and da_aff.bleach is not None
    assert da_aff.bleach.control_scaling == "affine"
    assert da_aff.bleach.control_scale == pytest.approx(0.65, rel=0.05)
    assert da_aff.bleach.control_offset == pytest.approx(0.55, abs=0.06)
    post = (da_aff.rel_time_s >= 5.0) & (da_aff.rel_time_s <= 22.0)
    pre = (da_aff.rel_time_s >= -8.0) & (da_aff.rel_time_s <= -0.5)
    assert float(np.nanmean(da_aff.dff[pre])) == pytest.approx(0.0, abs=0.4)
    assert float(np.nanmean(da_aff.dff[post])) == pytest.approx(18.0, abs=0.9)
    # Affine beats proportional substantially when c_true = +0.55 V is present
    err_aff = abs(float(np.nanmean(da_aff.dff[post])) - 18.0)
    err_prop = abs(float(np.nanmean(da_prop.dff[post])) - 18.0)
    assert err_aff < err_prop - 1.5
    assert "B+" in da_aff.summary_tag()

    # Rising pre-infusion baseline triggers slope=0 clamp with warning and stays strictly positive
    assert db_aff.status == "included" and db_aff.bleach is not None
    assert db_aff.bleach.control_scale == 0.0
    assert any("clamped slope a=0" in w for w in db_aff.warnings)

    # 3. Dataset JSON round-trip preserves control_scaling="affine"
    ds_path = tmp_path / "affine_ds.json"
    save_dataset(ds_path, entries, p_aff, proc)
    _, loaded_p, _, _ = load_dataset(ds_path)
    assert loaded_p.detrend_with_control is True
    assert loaded_p.control_scaling == "affine"

    # 4. Export writes control_scaling and control_offset columns + affine metadata
    out_dir = export_infusion_multi(tmp_path / "exports_aff", res_aff)
    with (out_dir / "entry_fit_diagnostics.csv").open("r", encoding="utf-8") as fh:
        by_diag = {r["entry_id"]: r for r in csv.DictReader(fh)}
    assert by_diag["m1_da"]["control_scaling"] == "affine"
    assert float(by_diag["m1_da"]["control_scale"]) == pytest.approx(0.65, rel=0.05)
    assert float(by_diag["m1_da"]["control_offset"]) == pytest.approx(0.55, abs=0.06)
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["parameters"]["control_scaling"] == "affine"
    assert "constrained affine" in meta["model_label"]

    # 5. GUI test: control_scaling combo visibility, selection, summary & Fit QC legend
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    window = MainWindow(settings_path=tmp_path / "aff_settings.json", auto_discover=False, initial_mode="infusion")
    try:
        mp = window.infusion_multi_panel
        mp.output_hz.setValue(20.0)
        mp.lowpass_hz.setValue(5.0)
        window.add_multi_files([sal_h5, drug_h5])
        wait_for(lambda: window.job is None)

        mp.reference_drug.setCurrentIndex(mp.reference_drug.findData("Saline"))
        assert mp.control_scaling.isHidden()
        mp.detrend_with_control.setChecked(True)
        assert (not mp.control_scaling.isHidden()) and mp.control_scaling.isEnabled()
        mp.control_scaling.setCurrentIndex(mp.control_scaling.findData("affine"))

        mp.run_button.click()
        wait_for(lambda: window.job is None and mp.result is not None, seconds=25)
        assert "Control double-exp (Saline, affine)" in mp.across_summary.text()
        da_idx = next(i for i in range(mp.across_qc_box.count()) if "DrugA" in mp.across_qc_box.itemText(i))
        mp.across_qc_box.setCurrentIndex(da_idx)
        legend_labels = [lbl.text for _, lbl in mp.across_qc_plot.legend.items]
        assert any("Affine Saline F₀" in txt for txt in legend_labels), legend_labels

        # 6. Control Fit (Step 3) tab: within-mouse scatter, projection, equations & compare toggle
        assert mp.view_tabs.count() == 3
        assert "Control Fit" in mp.view_tabs.tabText(2)
        mp.view_tabs.setCurrentIndex(2)
        app.processEvents()
        assert mp.ctrl_mouse_box.currentData() == "M1"
        assert mp.ctrl_entry_box.count() == 1
        assert "DrugA" in mp.ctrl_entry_box.currentText()
        eq_txt = mp.ctrl_equation_label.text()
        assert "B(t) =" in eq_txt
        assert "Proportional:" in eq_txt
        assert "Constrained affine [Active]:" in eq_txt
        assert "ΔF/F₀(t)" in eq_txt
        assert mp._ctrl_diag is not None
        assert mp._ctrl_diag.aff_scale == pytest.approx(0.65, rel=0.05)
        assert mp._ctrl_diag.aff_offset == pytest.approx(0.55, abs=0.06)
        assert mp._ctrl_diag.aff_r2 > mp._ctrl_diag.prop_r2
        assert len(mp.ctrl_scatter_item.data) > 10
        assert len(mp.ctrl_prop_line.getData()[0]) == 2
        assert len(mp.ctrl_aff_line.getData()[0]) == 2
        # Unchecking Compare both fits hides the inactive proportional line while keeping active affine line
        mp.ctrl_compare_check.setChecked(False)
        app.processEvents()
        prop_x, _ = mp.ctrl_prop_line.getData()
        aff_x, _ = mp.ctrl_aff_line.getData()
        assert prop_x is None or len(prop_x) == 0
        assert aff_x is not None and len(aff_x) == 2
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_control_bleach_affine_zero_asymptote_faster_treatment(tmp_path):
    """When control double-exp fits C=0 with slow tau2, faster-bleaching treatment (a>1, c<0) must not clamp to proportional."""
    from fp_viewer.infusion_bleach import compute_control_fit_diagnostic

    def slow_zero_c_bleach(t_rel: np.ndarray) -> np.ndarray:
        u = np.maximum(0.0, t_rel + 12.0)
        return 0.09 * np.exp(-u / 4.0) + 1.50 * np.exp(-u / 600.0)

    def make_env(onset: float, a_true: float, c_true: float, step_frac: float):
        def fn(t, _idx):
            t_rel = t - onset
            base = a_true * slow_zero_c_bleach(t_rel) + c_true
            resp = np.where((t_rel >= 2.0) & (t_rel <= 20.0), step_frac, 0.0)
            return base * (1.0 + resp)
        return fn

    sal_h5 = _write_synth_infusion_h5(
        tmp_path / "M2" / "M2_Saline_0001.h5", duration_s=55.0, onsets_s=[12.0],
        red_env_fn=make_env(12.0, 1.0, 0.0, 0.0),
    )
    coc_h5 = _write_synth_infusion_h5(
        tmp_path / "M2" / "M2_Cocaine_0001.h5", duration_s=55.0, onsets_s=[12.0],
        red_env_fn=make_env(12.0, 1.75, -0.95, 0.08),
    )
    entries = [
        InfusionEntry("m2_sal", sal_h5, "sweep_0001", "M2", "Saline", True),
        InfusionEntry("m2_coc", coc_h5, "sweep_0001", "M2", "Cocaine", True),
    ]
    proc = Parameters(lowpass_hz=5.0, output_hz=20.0)
    p_prop = MultiInfusionParameters(
        analysis_mode="bleach", reference_drug="Saline",
        detrend_with_control=True, control_scaling="proportional", signal="dff",
    )
    p_aff = MultiInfusionParameters(
        analysis_mode="bleach", reference_drug="Saline",
        detrend_with_control=True, control_scaling="affine", signal="dff",
    )
    res_prop = compute_multi_infusions(entries, proc, p_prop)
    res_aff = compute_multi_infusions(entries, proc, p_aff)

    sal_aff = next(er for er in res_aff.entries if er.entry.entry_id == "m2_sal")
    coc_aff = next(er for er in res_aff.entries if er.entry.entry_id == "m2_coc")
    coc_prop = next(er for er in res_prop.entries if er.entry.entry_id == "m2_coc")

    assert coc_aff.status == "included" and coc_aff.bleach is not None
    assert not any("clamped" in w for w in coc_aff.warnings), coc_aff.warnings
    assert coc_aff.bleach.control_scale == pytest.approx(1.75, rel=0.06)
    assert coc_aff.bleach.control_offset == pytest.approx(-0.95, abs=0.10)
    assert float(np.nanmin(coc_aff.bleach.predicted_f0)) > 1.0
    # Algebraic consistency: fit_params["C"] matches ctrl.C * scale + offset (not clamped at 0)
    assert coc_aff.bleach.fit_params["C"] == pytest.approx(
        sal_aff.bleach.fit_params["C"] * coc_aff.bleach.control_scale + coc_aff.bleach.control_offset,
        abs=1e-9,
    )
    post = (coc_aff.rel_time_s >= 4.0) & (coc_aff.rel_time_s <= 18.0)
    tail = (coc_aff.rel_time_s >= 24.0) & (coc_aff.rel_time_s <= 38.0)
    assert float(np.nanmean(coc_aff.dff[post])) == pytest.approx(8.0, abs=0.8)
    assert float(np.nanmean(coc_aff.dff[tail])) == pytest.approx(0.0, abs=0.8)
    assert abs(float(np.nanmean(coc_aff.dff[tail]))) < abs(float(np.nanmean(coc_prop.dff[tail]))) - 2.0

    # Step 3 diagnostic matches exact scale/offset and reports no clamp
    diag = compute_control_fit_diagnostic(coc_aff.bleach, [sal_aff.bleach], control_label="Saline")
    assert diag.aff_clamped is None
    assert diag.aff_scale == pytest.approx(coc_aff.bleach.control_scale, rel=1e-9)
    assert diag.aff_offset == pytest.approx(coc_aff.bleach.control_offset, abs=1e-9)
    assert "[clamped" not in diag.affine_equation


def test_control_bleach_before_infusion_relative_baseline_window_and_gui(app, tmp_path, monkeypatch):
    """Before 1st infusion (rel) selects a pre-infusion period relative to each sweep's 1st infusion for Saline linear fit."""
    from fp_viewer.infusion_bleach import compute_control_fit_diagnostic
    from fp_viewer.settings import load_infusion_multi_settings

    def true_bleach(t: np.ndarray) -> np.ndarray:
        return 0.70 * np.exp(-t / 5.0) + 0.50 * np.exp(-t / 45.0) + 0.80

    def make_drug_env(onset: float, a_true: float, c_true: float, step_frac: float, startup_bump: bool):
        def fn(t, _idx):
            t_rel = t - onset
            base = a_true * true_bleach(t) + c_true
            if startup_bump:
                # Large early artifact in [0, 3.5) s that corrupts a [0, onset) fit but lies outside [-7, -1) s
                base = base + np.where(t < 3.5, 0.75, 0.0)
            resp = np.where((t_rel >= 2.0) & (t_rel <= 20.0), step_frac, 0.0)
            return base * (1.0 + resp)
        return fn

    sal_h5 = _write_synth_infusion_h5(
        tmp_path / "M3" / "M3_Saline_0001.h5", duration_s=55.0, onsets_s=[14.0],
        red_env_fn=make_drug_env(14.0, 1.0, 0.0, 0.0, startup_bump=False),
    )
    drug1_h5 = _write_synth_infusion_h5(
        tmp_path / "M3" / "M3_Cocaine_0001.h5", duration_s=55.0, onsets_s=[12.0],
        red_env_fn=make_drug_env(12.0, 0.70, 0.40, 0.15, startup_bump=True),
    )
    drug2_h5 = _write_synth_infusion_h5(
        tmp_path / "M3" / "M3_CocaineShort_0001.h5", duration_s=55.0, onsets_s=[5.0],
        red_env_fn=make_drug_env(5.0, 0.70, 0.40, 0.15, startup_bump=False),
    )
    entries = [
        InfusionEntry("m3_sal", sal_h5, "sweep_0001", "M3", "Saline", True),
        InfusionEntry("m3_coc", drug1_h5, "sweep_0001", "M3", "Cocaine", True),
        InfusionEntry("m3_short", drug2_h5, "sweep_0001", "M3", "CocaineShort", True),
    ]
    proc = Parameters(lowpass_hz=5.0, output_hz=20.0)

    # Validation checks on relative pre-infusion window bounds
    for bad in (
        MultiInfusionParameters(baseline_window="before_infusion", baseline_rel_start_s=-5.0, baseline_rel_end_s=-5.0),
        MultiInfusionParameters(baseline_window="before_infusion", baseline_rel_start_s=-2.0, baseline_rel_end_s=-5.0),
        MultiInfusionParameters(baseline_window="before_infusion", baseline_rel_start_s=0.0, baseline_rel_end_s=0.0),
        MultiInfusionParameters(baseline_window="before_infusion", baseline_rel_start_s=-5.0, baseline_rel_end_s=1.0),
    ):
        with pytest.raises(ValueError, match="Pre-infusion baseline"):
            bad.validate()

    p_auto = MultiInfusionParameters(
        analysis_mode="bleach", reference_drug="Saline",
        detrend_with_control=True, control_scaling="affine", signal="dff",
        baseline_window="auto_pre_infusion",
    )
    p_rel = MultiInfusionParameters(
        analysis_mode="bleach", reference_drug="Saline",
        detrend_with_control=True, control_scaling="affine", signal="dff",
        baseline_window="before_infusion",
        baseline_rel_start_s=-7.0,
        baseline_rel_end_s=-1.0,
    )
    res_auto = compute_multi_infusions(entries, proc, p_auto)
    res_rel = compute_multi_infusions(entries, proc, p_rel)

    sal_rel = next(er for er in res_rel.entries if er.entry.entry_id == "m3_sal")
    coc_auto = next(er for er in res_auto.entries if er.entry.entry_id == "m3_coc")
    coc_rel = next(er for er in res_rel.entries if er.entry.entry_id == "m3_coc")
    short_rel = next(er for er in res_rel.entries if er.entry.entry_id == "m3_short")

    # Cocaine (1st inf at 12.0 s) resolves strictly to [5.0, 11.0) s = [-7.0, -1.0) s rel, avoiding [0, 3.5) s startup artifact
    assert coc_rel.status == "included" and coc_rel.bleach is not None
    assert coc_rel.bleach.fit_start_s == pytest.approx(5.0, abs=0.02)
    assert coc_rel.bleach.fit_end_s == pytest.approx(11.0, abs=0.02)
    assert coc_rel.bleach.control_scale == pytest.approx(0.70, rel=0.05)
    assert coc_rel.bleach.control_offset == pytest.approx(0.40, abs=0.06)
    assert coc_rel.bleach.fit_r2 > 0.99
    post = (coc_rel.rel_time_s >= 4.0) & (coc_rel.rel_time_s <= 18.0)
    assert float(np.nanmean(coc_rel.dff[post])) == pytest.approx(15.0, abs=0.8)
    # Selecting [-7, -1) s beats [0, 12) s auto_pre_infusion which was corrupted by the startup bump
    assert abs(float(np.nanmean(coc_rel.dff[post])) - 15.0) < abs(float(np.nanmean(coc_auto.dff[post])) - 15.0) - 3.0

    # Shorter pre-infusion sweep (1st inf at 5.0 s) clamps [-7, -1) s cleanly to [margin, 4.0) s with warning
    assert short_rel.status == "included" and short_rel.bleach is not None
    assert short_rel.bleach.fit_start_s == pytest.approx(short_rel.edge_margin_s, abs=0.02)
    assert short_rel.bleach.fit_end_s == pytest.approx(4.0, abs=0.02)
    assert any("Clamped pre-infusion baseline" in w for w in short_rel.warnings)

    # Step 3 diagnostic scatter points lie strictly inside [-7.0, -1.0) s
    diag = compute_control_fit_diagnostic(coc_rel.bleach, [sal_rel.bleach], control_label="Saline")
    assert float(np.min(diag.scatter_rel_t)) >= -7.05
    assert float(np.max(diag.scatter_rel_t)) <= -0.95
    assert diag.aff_scale == pytest.approx(coc_rel.bleach.control_scale, rel=1e-9)

    # Dataset JSON round-trip preserves before_infusion and rel start/end
    ds_path = tmp_path / "rel_base_ds.json"
    save_dataset(ds_path, entries, p_rel, proc)
    _, loaded_p, _, _ = load_dataset(ds_path)
    assert loaded_p.baseline_window == "before_infusion"
    assert loaded_p.baseline_rel_start_s == pytest.approx(-7.0)
    assert loaded_p.baseline_rel_end_s == pytest.approx(-1.0)

    # GUI integration: switching Baseline toggles Pre-inf (s) spinboxes, persists settings, and updates Step 3 card
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    settings_path = tmp_path / "rel_settings.json"
    window = MainWindow(settings_path=settings_path, auto_discover=False, initial_mode="infusion")
    try:
        window.show()
        mp = window.infusion_multi_panel
        mp.output_hz.setValue(20.0)
        mp.lowpass_hz.setValue(5.0)
        window.add_multi_files([sal_h5, drug1_h5])
        wait_for(lambda: window.job is None)

        mp.reference_drug.setCurrentIndex(mp.reference_drug.findData("Saline"))
        mp.detrend_with_control.setChecked(True)
        mp.control_scaling.setCurrentIndex(mp.control_scaling.findData("affine"))
        assert mp._rel_base_widget.isHidden() and not mp._sweep_base_widget.isHidden()

        mp.baseline_window.setCurrentIndex(mp.baseline_window.findData("before_infusion"))
        assert not mp._rel_base_widget.isHidden() and mp._sweep_base_widget.isHidden()
        mp.baseline_rel_start.setValue(-7.0)
        mp.baseline_rel_end.setValue(-1.0)

        mp.run_button.click()
        wait_for(lambda: window.job is None and mp.result is not None, seconds=25)
        mp.view_tabs.setCurrentIndex(2)
        app.processEvents()
        eq_txt = mp.ctrl_equation_label.text()
        assert "-7.0 to -1.0 s rel" in eq_txt, eq_txt
        assert "sweep 5.0–11.0 s" in eq_txt, eq_txt

        saved_multi = load_infusion_multi_settings(settings_path)
        assert saved_multi.baseline_window == "before_infusion"
        assert saved_multi.baseline_rel_start_s == pytest.approx(-7.0)
        assert saved_multi.baseline_rel_end_s == pytest.approx(-1.0)
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_control_bleach_sweep_onset_alignment_different_infusion_delays(app, tmp_path, monkeypatch):
    """WaveSurfer-onset (t = 0) control alignment matches LED bleaching across experiments with different infusion delays."""
    from fp_viewer.infusion_bleach import compute_control_fit_diagnostic
    from fp_viewer.settings import load_infusion_multi_settings

    # Validation rejects unknown control_align
    with pytest.raises(ValueError, match="control alignment"):
        MultiInfusionParameters(control_align="midnight").validate()

    # Physical bleaching starts at WaveSurfer onset t = 0 even though Saline infuses at 15 s and Cocaine at 10 s
    def led_bleach(t: np.ndarray) -> np.ndarray:
        return 0.65 * np.exp(-t / 4.0) + 0.80 * np.exp(-t / 50.0) + 0.45

    def make_env(onset: float, a_true: float, c_true: float, step_frac: float):
        def fn(t, _idx):
            t_rel = t - onset
            base = a_true * led_bleach(t) + c_true
            resp = np.where((t_rel >= 2.0) & (t_rel <= 22.0), step_frac, 0.0)
            return base * (1.0 + resp)
        return fn

    sal_h5 = _write_synth_infusion_h5(
        tmp_path / "M4" / "M4_Saline_0001.h5", duration_s=60.0, onsets_s=[15.0],
        red_env_fn=make_env(15.0, 1.0, 0.0, 0.0),
    )
    coc_h5 = _write_synth_infusion_h5(
        tmp_path / "M4" / "M4_Cocaine_0001.h5", duration_s=60.0, onsets_s=[10.0],
        red_env_fn=make_env(10.0, 1.60, -0.60, 0.15),
    )
    entries = [
        InfusionEntry("m4_sal", sal_h5, "sweep_0001", "M4", "Saline", True),
        InfusionEntry("m4_coc", coc_h5, "sweep_0001", "M4", "Cocaine", True),
    ]
    proc = Parameters(lowpass_hz=5.0, output_hz=20.0)

    # Fit on identical WaveSurfer data-onset baseline [0, 9] s (analogous to 0-10 min before earliest infusion)
    p_sweep = MultiInfusionParameters(
        analysis_mode="bleach",
        reference_drug="Saline",
        detrend_with_control=True,
        control_scaling="affine",
        control_align="sweep",
        baseline_window="manual",
        baseline_start_s=0.0,
        baseline_end_s=9.0,
        signal="dff",
    )
    p_inf = MultiInfusionParameters(
        analysis_mode="bleach",
        reference_drug="Saline",
        detrend_with_control=True,
        control_scaling="affine",
        control_align="infusion",
        baseline_window="manual",
        baseline_start_s=0.0,
        baseline_end_s=9.0,
        signal="dff",
    )
    res_sweep = compute_multi_infusions(entries, proc, p_sweep)
    res_inf = compute_multi_infusions(entries, proc, p_inf)

    sal_sw = next(er for er in res_sweep.entries if er.entry.entry_id == "m4_sal")
    coc_sw = next(er for er in res_sweep.entries if er.entry.entry_id == "m4_coc")
    coc_inf = next(er for er in res_inf.entries if er.entry.entry_id == "m4_coc")

    # WaveSurfer-onset alignment recovers exact affine parameters, R^2 ~ 1, +15% post-infusion step, and flat 0% tail
    assert coc_sw.status == "included" and coc_sw.bleach is not None
    assert coc_sw.bleach.control_align == "sweep"
    assert coc_sw.bleach.fit_start_s == pytest.approx(coc_sw.edge_margin_s, abs=0.02)
    assert coc_sw.bleach.fit_end_s == pytest.approx(9.0, abs=0.02)
    assert coc_sw.bleach.control_scale == pytest.approx(1.60, rel=0.05)
    assert coc_sw.bleach.control_offset == pytest.approx(-0.60, abs=0.08)
    assert coc_sw.bleach.fit_r2 > 0.995
    # Output traces are STILL aligned to 1st infusion onset (t_rel = 0 at 10 s for Cocaine, 15 s for Saline)
    pre_sw = (coc_sw.rel_time_s >= -8.0) & (coc_sw.rel_time_s <= -1.2)
    post_sw = (coc_sw.rel_time_s >= 4.0) & (coc_sw.rel_time_s <= 20.0)
    tail_sw = (coc_sw.rel_time_s >= 28.0) & (coc_sw.rel_time_s <= 45.0)
    assert float(np.nanmean(coc_sw.dff[pre_sw])) == pytest.approx(0.0, abs=0.4)
    assert float(np.nanmean(coc_sw.dff[post_sw])) == pytest.approx(15.0, abs=0.8)
    assert float(np.nanmean(coc_sw.dff[tail_sw])) == pytest.approx(0.0, abs=0.8)

    # Infusion-aligned B(t) compares Cocaine 0-9 s against Saline 5-14 s -> worse fit & large fake tail drift
    assert coc_inf.bleach is not None and coc_inf.bleach.control_align == "infusion"
    assert coc_sw.bleach.fit_r2 > coc_inf.bleach.fit_r2 + 0.02
    assert abs(float(np.nanmean(coc_sw.dff[tail_sw]))) < abs(float(np.nanmean(coc_inf.dff[tail_sw]))) - 3.0

    # Diagnostic reproduces exact sweep-aligned fit
    diag = compute_control_fit_diagnostic(coc_sw.bleach, [sal_sw.bleach], control_label="Saline")
    assert diag.control_align == "sweep"
    assert diag.aff_scale == pytest.approx(coc_sw.bleach.control_scale, rel=1e-9)
    assert diag.aff_offset == pytest.approx(coc_sw.bleach.control_offset, abs=1e-9)

    # Manual baseline extending past 1st infusion emits explicit safety warning
    p_past = MultiInfusionParameters(
        analysis_mode="bleach",
        reference_drug="Saline",
        detrend_with_control=True,
        control_scaling="affine",
        control_align="sweep",
        baseline_window="manual",
        baseline_start_s=0.0,
        baseline_end_s=12.0,
    )
    res_past = compute_multi_infusions(entries, proc, p_past)
    coc_past = next(er for er in res_past.entries if er.entry.entry_id == "m4_coc")
    assert any("extends past 1st infusion onset" in w for w in coc_past.warnings), coc_past.warnings

    # Dataset JSON round-trip & export CSV/JSON record control_align
    ds_path = tmp_path / "sweep_align_ds.json"
    save_dataset(ds_path, entries, p_sweep, proc)
    _, loaded_p, _, _ = load_dataset(ds_path)
    assert loaded_p.control_align == "sweep"

    out_dir = export_infusion_multi(tmp_path / "exports_sw", res_sweep)
    with (out_dir / "entry_fit_diagnostics.csv").open("r", encoding="utf-8") as fh:
        by_diag = {r["entry_id"]: r for r in csv.DictReader(fh)}
    assert by_diag["m4_sal"]["control_align"] == "sweep"
    assert by_diag["m4_coc"]["control_align"] == "sweep"
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["parameters"]["control_align"] == "sweep"
    assert "WaveSurfer onset t=0" in meta["model_label"]

    # GUI integration: Control align combo visibility, default sweep, switching to infusion, Step 3 card & persistence
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    settings_path = tmp_path / "sweep_align_settings.json"
    window = MainWindow(settings_path=settings_path, auto_discover=False, initial_mode="infusion")
    try:
        window.show()
        mp = window.infusion_multi_panel
        mp.output_hz.setValue(20.0)
        mp.lowpass_hz.setValue(5.0)
        window.add_multi_files([sal_h5, coc_h5])
        wait_for(lambda: window.job is None)

        mp.reference_drug.setCurrentIndex(mp.reference_drug.findData("Saline"))
        assert mp.control_align.isHidden()
        mp.detrend_with_control.setChecked(True)
        assert (not mp.control_align.isHidden()) and mp.control_align.isEnabled()
        assert mp.control_align.currentData() == "sweep"
        mp.control_scaling.setCurrentIndex(mp.control_scaling.findData("affine"))
        mp.baseline_window.setCurrentIndex(mp.baseline_window.findData("manual"))
        mp.baseline_start.setValue(0.0)
        mp.baseline_end.setValue(9.0)

        mp.run_button.click()
        wait_for(lambda: window.job is None and mp.result is not None, seconds=25)
        assert "[t=0]" in mp.across_summary.text()
        mp.view_tabs.setCurrentIndex(2)
        app.processEvents()
        eq_txt = mp.ctrl_equation_label.text()
        assert "aligned at WaveSurfer onset t=0" in eq_txt, eq_txt
        assert mp._ctrl_diag is not None
        assert mp._ctrl_diag.control_align == "sweep"
        assert mp._ctrl_diag.aff_r2 > 0.995

        # Switch to 1st infusion onset, re-run, verify card and settings persistence
        mp.control_align.setCurrentIndex(mp.control_align.findData("infusion"))
        mp.run_button.click()
        wait_for(lambda: window.job is None and mp.result is not None, seconds=25)
        assert "[1st inf]" in mp.across_summary.text()
        assert "aligned at 1st infusion" in mp.ctrl_equation_label.text()

        saved_multi = load_infusion_multi_settings(settings_path)
        assert saved_multi.control_align == "infusion"
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
