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
