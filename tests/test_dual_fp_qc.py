import csv
from dataclasses import replace
import json
from shutil import copyfile
import threading

import h5py
import numpy as np
import pytest
from PySide6 import QtCore

from fp_viewer.channels import read_channel_traces
from fp_viewer.data import inspect_h5
from fp_viewer.export import export_licks, export_result, export_rewards
from fp_viewer.gui import MainWindow
from fp_viewer.infusions import InfusionParameters, compare_infusions
from fp_viewer.lick_qc import event_trace
from fp_viewer.licks import LickParameters, LickQCEdit, analyze_licks, apply_lick_qc, lick_event_key
from fp_viewer.pipeline import Pipeline
from fp_viewer.processing import Parameters, Cancelled, checkpoint
from fp_viewer.rewards import RewardParameters, analyze_rewards, apply_reward_qc
from fp_viewer.settings import (
    load_lick_qc_notes,
    load_overview_native_settings,
    load_overview_settings,
    load_settings,
    load_view_settings,
    save_lick_qc_notes,
    save_settings,
)
from fp_viewer.visual_check import wait_for


@pytest.fixture
def dual_example(example):
    path, folder, signals, fs = example
    times = np.arange(signals.shape[1]) / fs
    green = 1.8 + .3 * np.cos(2 * np.pi * .7 * times)
    native_piezo = np.zeros(len(times))
    for onset in (1.125, 3.125, 5.125, 7.125):
        native_piezo[(times >= onset) & (times < onset + .1)] = .08
    signals = np.vstack((signals, 3 + green * np.cos(2 * np.pi * 331 * times + 1.31), native_piezo))
    with h5py.File(path, "r+") as f:
        header = f["header"]
        fields = dict(AIChannelNames=[b"Cell", b"LFP", b"Harp", b"Syringe", b"Red", b"Green", b"Piezo"],
                      AIChannelUnits=[b"mV", b"mV", b"V", b"V", b"V", b"V", b"V"],
                      IsAIChannelActive=np.ones((7, 1)), AIScalingCoefficients=np.tile([0., .001, 0., 0.], (7, 1)),
                      AIChannelScales=np.ones((7, 1)))
        for key, value in fields.items():
            del header[key]
            header[key] = np.asarray(value)
        del f["sweep_0001/analogScans"]
        f["sweep_0001/analogScans"] = np.rint(signals / .001).astype(np.int16)
    return path, folder, fs


def test_independent_carriers_mapping_cache_and_native_piezo(dual_example):
    path, folder, fs = dual_example
    stamp = (path.stat().st_size, path.stat().st_mtime_ns)
    pipeline = Pipeline()
    params = Parameters(green_enabled=True, piezo_channel=7)
    preview = pipeline.run(inspect_h5(path), "sweep_0001", None, params)
    red, green = preview.processed, preview.green_processed
    use = (red.time_s > 1) & (red.time_s < 7)
    assert np.max(abs(red.envelope[use] - (1 + .15 * np.sin(2 * np.pi * red.time_s[use])))) < .002
    assert np.max(abs(green.envelope[use] - (1.8 + .3 * np.cos(2 * np.pi * .7 * green.time_s[use])))) < .002
    assert not preview.alignment.usable
    reward = analyze_rewards(preview.raw, preview.session, green, preview.alignment,
                             RewardParameters(source="alignment", pre_s=.3, post_s=.5, bin_s=.1, fp_color="green"))
    assert list(reward.first_lick_times_s.values()) == [1.125, 3.125, 5.125, 7.125]
    lick = analyze_licks(preview.raw, preview.session, green, preview.alignment, reward, LickParameters(.2, .4))
    assert lick.groups["reward_first_lick"].dff.numbers == [1, 2, 3, 4]
    assert "Native WaveSurfer" in lick.metadata()["timing_source"]
    assert all(e["fp_status"] == "reward_window_overlap" for e in lick.groups["voluntary_bout"].events)
    changed = pipeline.run(preview.raw.recording, "sweep_0001", None, replace(params, vm_channel=2))
    assert changed.processed.envelope is red.envelope
    assert changed.green_processed.envelope is green.envelope
    assert changed.green_processed is green
    swapped = pipeline.run(preview.raw.recording, "sweep_0001", None,
                           replace(params, fp_channel=6, green_channel=5, carrier_hz=331, green_carrier_hz=531))
    assert np.allclose(swapped.processed.envelope, green.envelope)
    assert np.allclose(swapped.green_processed.envelope, red.envelope)
    sham_path = path.with_name("green_sham.h5")
    copyfile(path, sham_path)
    sham = inspect_h5(sham_path)
    infusion = compare_infusions(preview, InfusionParameters(1, 1, "green"), (sham, sham.sweeps[0]))
    assert infusion.conditions["drug"].source.fp is green
    assert infusion.conditions["sham"].source.fp_position == 6
    assert np.allclose(infusion.conditions["sham"].source.fp.envelope, green.envelope)
    traces = read_channel_traces(preview.raw.recording, preview.raw.sweep, [1, 2], 1, 1.1, roles={1: "LFP", 2: "Vm"})
    assert "LFP" in traces[1].label and "Vm" in traces[2].label
    assert (path.stat().st_size, path.stat().st_mtime_ns) == stamp


def test_dual_export_and_preferences(dual_example, tmp_path):
    path, folder, _ = dual_example
    params = Parameters(green_enabled=True, piezo_channel=7)
    p = Pipeline().run(inspect_h5(path), "sweep_0001", folder, params)
    rp = RewardParameters(source="alignment", fp_color="green", pre_s=.3, post_s=.5, bin_s=.1)
    reward = analyze_rewards(p.raw, p.session, p.green_processed, p.alignment, rp)
    lick = analyze_licks(p.raw, p.session, p.green_processed, p.alignment, reward, LickParameters(.2, .4))
    folder = export_result(tmp_path / "exports", p.raw, p.session, p.processed, params, p.alignment,
                           reward=reward, lick=lick, green=p.green_processed)
    red = np.genfromtxt(folder / "processed.csv", delimiter=",", names=True)
    green = np.genfromtxt(folder / "processed_green.csv", delimiter=",", names=True)
    assert red.dtype.names == green.dtype.names
    assert np.allclose(green["envelope"], p.green_processed.envelope)
    assert np.allclose(red["piezo_v"], green["piezo_v"], equal_nan=True)
    assert green["piezo_v"].max() == pytest.approx(.08)
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["fp_channels"]["green"]["carrier_hz"] == 331
    assert meta["reward_analysis"]["parameters"]["fp_color"] == "green"
    assert "channel 7" in meta["piezo_source"]
    assert (folder / "green_preview.png").stat().st_size > 1000
    assert not (folder / "INCOMPLETE.txt").exists()
    preferences = tmp_path / "preferences.json"
    save_settings(params, tmp_path, preferences, reward=rp, overview={"red": False, "green": True}, overview_native=[1, 7])
    assert load_settings(preferences)[0] == params
    assert load_view_settings(preferences)[0] == rp
    assert not load_overview_settings(preferences)["red"]
    assert load_overview_native_settings(preferences) == [1, 7]
    preferences.write_text('{"parameters":{"carrier_hz":531}}')
    assert not load_settings(preferences)[0].green_enabled
    assert load_settings(preferences)[0].green_carrier_hz == 331
    assert load_view_settings(preferences)[0].fp_color == "red"


def test_qc_native_timing_gaps_and_cancellation(dual_example):
    path, folder, fs = dual_example
    p = Pipeline().run(inspect_h5(path), "sweep_0001", folder, Parameters(green_enabled=True, piezo_channel=7))
    x, y, signals, hit = event_trace(p, 3.125, .1, .2)
    assert hit == pytest.approx(.08)
    assert y[np.flatnonzero(x == 0)[0]] == hit
    assert np.allclose(np.diff(x), 1 / fs)
    assert set(signals) == {"red", "green"}
    p.raw.piezo_voltage = None
    p.session.piezo_time = np.array([1., 1.001, 1.002, 1.1, 1.101])
    p.session.piezo_voltage = np.array([0., 0., .1, .2, .3])
    center = float(p.alignment.to_ws(1.002))
    x, y, _, hit = event_trace(p, center, .1, .2)
    assert np.isnan(x).sum() == 1
    assert np.array_equal(y[np.isfinite(y)], p.session.piezo_voltage)
    assert hit == .1
    with pytest.raises(Cancelled):
        event_trace(p, center, .1, .2, lambda: True)


def test_green_validation_missing_channel_and_cancellation(example):
    path, folder, _, fs = example
    recording = inspect_h5(path)
    pipeline = Pipeline()
    assert pipeline.run(recording, "sweep_0001", folder, Parameters()).green_processed is None
    with pytest.raises(ValueError, match="channel|Channel"):
        pipeline.run(recording, "sweep_0001", folder, Parameters(green_enabled=True))
    with pytest.raises(ValueError, match="bandwidth"):
        Parameters(green_enabled=True, green_carrier_hz=fs / 2).validate(fs)
    with pytest.raises(ValueError, match="separate"):
        Parameters(green_enabled=True, green_channel=5).validate(fs)
    with pytest.raises(Cancelled):
        pipeline.run(recording, "sweep_0001", folder, Parameters(), cancel=lambda: True)


def test_native_piezo_voltage_units(dual_example):
    path, folder, fs = dual_example
    with h5py.File(path, "r+") as f:
        units = [b"mV", b"mV", b"V", b"V", b"V", b"V", b"mV"]
        del f["header/AIChannelUnits"]
        f["header/AIChannelUnits"] = np.asarray(units)
    p = Pipeline().run(inspect_h5(path), "sweep_0001", folder, Parameters(piezo_channel=7))
    assert p.raw.piezo_voltage.max() == pytest.approx(.00008)


def test_dual_gui_qc_visibility_playback_and_stale_clear(app, dual_example, tmp_path, monkeypatch):
    path, _, _ = dual_example
    window = MainWindow(path, settings_path=tmp_path / "settings.json", auto_discover=False)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        window.green_enabled.setChecked(True)
        window.extra_channels["piezo_channel"].setValue(7)
        window.extra_channels["vm_channel"].setValue(2)
        window.extra_channels["lfp_channel"].setValue(1)
        rp = window.reward_panel
        rp.source.setCurrentIndex(rp.source.findData("alignment"))
        rp.pre.setValue(.3)
        rp.post.setValue(.5)
        rp.bin_width.setValue(.1)
        rp.fp_color.setCurrentIndex(rp.fp_color.findData("green"))
        window.lick_panel.pre.setValue(.2)
        window.lick_panel.post.setValue(.4)
        window.apply()
        wait_for(lambda: window.job is None)
        assert window.preview.green_processed is not None, window.diagnostics.toPlainText()
        assert window.reward_result.params.fp_color == "green"
        assert len(window.reward_result.dff.numbers) == 4
        window.overview_checks["red"].setChecked(False)
        assert not window.plots["envelope"].isVisible()
        assert window.plots["green_envelope"].isVisible()
        window.overview_checks["green"].setChecked(False)
        assert not window.plots["green_envelope"].isVisible()
        assert "Vm" in window.channel_panel.checks[2].text()
        native = window.overview_native
        window.native_toggle.setChecked(True)
        assert len(native.checks) == 7 and "Vm" in native.checks[2].text()
        for box in native.checks.values():
            box.setChecked(True)
        wait_for(lambda: native.worker is None and not native.pending and len(native.traces) == 7)
        assert len(native.plots) == 7
        window.plots["envelope"].setXRange(3, 3.1, padding=0)
        wait_for(lambda: native.worker is None and not native.pending)
        assert np.allclose(np.diff(native.traces[7].time_s), 1 / window.preview.raw.recording.fs)
        assert native.traces[7].values.max() == 0
        for box in native.checks.values():
            box.setChecked(False)
        wait_for(lambda: native.worker is None)
        assert not native.plots
        window.native_toggle.setChecked(False)
        qc = window.qc_panel
        window.plot_tabs.setCurrentWidget(window.lick_workspace)
        assert window.current_time == 1.125
        qc.event_box.setCurrentIndex(1)
        wait_for(lambda: window.job is None)
        assert window.current_time == 3.125
        assert qc.hit.xData[0] == 0 and qc.hit.yData[0] == pytest.approx(.08)
        assert all(len(curve.xData) for curve in qc.fp_curves.values())
        qc.group.setCurrentIndex(1)
        wait_for(lambda: window.job is None)
        assert len(qc.events) == 4
        assert all(e["status"] == "reward_window_overlap" for e in qc.events)
        qc.before.setValue(.05)
        qc.after.setValue(.05)
        wait_for(lambda: window.job is None)
        end = qc.center + .05
        qc._play()
        wait_for(lambda: not window.playing)
        assert window.current_time == pytest.approx(end)
        for width, height in ((1380, 940), (900, 700)):
            window.resize(width, height)
            app.processEvents()
            assert qc.play.isVisible() and window.play_button.isVisible()
        entered, release = threading.Event(), threading.Event()
        original = event_trace
        def slow(*args):
            entered.set()
            release.wait(5)
            checkpoint(args[-1])
            return original(*args)
        monkeypatch.setattr("fp_viewer.gui.event_trace", slow)
        qc.event_box.setCurrentIndex(1)
        wait_for(entered.is_set)
        window._clear_licks("Inputs changed")
        release.set()
        wait_for(lambda: window.job is None)
        assert qc.center is None and qc.reward is None
        assert qc.piezo_curve.xData is None or not len(qc.piezo_curve.xData)
        assert window.lick_result is None
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_qc_filtering_recomputes_averages_and_preserves_auto_exclusions(dual_example):
    path, folder, _ = dual_example
    p = Pipeline().run(inspect_h5(path), "sweep_0001", folder, Parameters(green_enabled=True, piezo_channel=7))
    rp = RewardParameters(source="alignment", signal="z", pre_s=.3, post_s=.5, bin_s=.1, fp_color="green")
    base_reward = analyze_rewards(p.raw, p.session, p.green_processed, p.alignment, rp)
    base_lick = analyze_licks(p.raw, p.session, p.green_processed, p.alignment, base_reward,
                              LickParameters(.2, .4, signal="z"))

    assert base_lick.groups["reward_first_lick"].dff.numbers == [1, 2, 3, 4]
    ev2 = base_lick.groups["reward_first_lick"].events[1]
    key2 = lick_event_key("reward_first_lick", ev2)

    # Voluntary bouts here are all auto-excluded by reward_window_overlap.
    v_ev1 = base_lick.groups["voluntary_bout"].events[0]
    v_key1 = lick_event_key("voluntary_bout", v_ev1)

    annotations = {
        key2: LickQCEdit(exclude_lick=True, exclude_reward=True, note="grooming\nartifact"),
        v_key1: LickQCEdit(exclude_lick=True, note="auto-excluded bout note"),
    }
    filtered_lick = apply_lick_qc(base_lick, annotations)
    filtered_reward = apply_reward_qc(base_reward, annotations)

    # Base objects are untouched.
    assert base_lick.groups["reward_first_lick"].dff.numbers == [1, 2, 3, 4]
    assert base_reward.dff.numbers == [1, 2, 3, 4]

    # Lick averages exclude event 2 for both dff and z.
    fg = filtered_lick.groups["reward_first_lick"]
    assert fg.dff.numbers == [1, 3, 4]
    assert fg.z.numbers == [1, 3, 4]
    assert fg.events[1]["fp_status"] == "qc_excluded"
    assert fg.events[1]["auto_fp_status"] == "included"
    assert fg.events[1]["qc_excluded"] is True
    assert fg.events[1]["qc_note"] == "grooming artifact"
    expected_mean = base_lick.groups["reward_first_lick"].dff.trials[[0, 2, 3]].mean(axis=0)
    expected_sem = base_lick.groups["reward_first_lick"].dff.trials[[0, 2, 3]].std(axis=0, ddof=1) / np.sqrt(3)
    assert np.allclose(fg.dff.mean, expected_mean)
    assert np.allclose(fg.dff.sem, expected_sem)

    # Auto-excluded events keep their auto status while recording note/flag.
    vg = filtered_lick.groups["voluntary_bout"]
    assert vg.events[0]["fp_status"] == "reward_window_overlap"
    assert vg.events[0]["auto_fp_status"] == "reward_window_overlap"
    assert vg.events[0]["qc_excluded"] is True
    assert vg.events[0]["qc_note"] == "auto-excluded bout note"

    # Reward analysis excludes trial 2 from FP average and first-lick histogram.
    assert filtered_reward.dff.numbers == [1, 3, 4]
    assert filtered_reward.z.numbers == [1, 3, 4]
    assert filtered_reward.trials[1]["fp_status"] == "qc_excluded"
    assert filtered_reward.trials[1]["lick_status"] == "qc_excluded"
    assert filtered_reward.trials[1]["auto_lick_status"] == "detected"
    assert int(filtered_reward.lick_counts.sum()) == 3
    assert set(filtered_reward.first_lick_times_s) == {1, 2, 3, 4}

    # Physical reward mask in analyze_licks remains intact even if base_reward is checked.
    assert len(base_lick.reward_mask_s) == len(base_reward.trials)

    # Re-including restores exact original arrays; excluding all yields NaNs.
    restored_lick = apply_lick_qc(base_lick, {})
    assert np.allclose(restored_lick.groups["reward_first_lick"].dff.mean, base_lick.groups["reward_first_lick"].dff.mean)
    all_excl = {
        lick_event_key("reward_first_lick", e): LickQCEdit(exclude_lick=True)
        for e in base_lick.groups["reward_first_lick"].events
    }
    empty_lick = apply_lick_qc(base_lick, all_excl)
    assert empty_lick.groups["reward_first_lick"].dff.numbers == []
    assert np.all(np.isnan(empty_lick.groups["reward_first_lick"].dff.mean))
    assert np.all(np.isnan(empty_lick.groups["reward_first_lick"].dff.sem))


def test_qc_notes_persistence_isolation_and_exports(dual_example, tmp_path):
    path, folder, _ = dual_example
    settings_path = tmp_path / "settings.json"
    other_h5 = path.with_name("other.h5")
    copyfile(path, other_h5)

    notes_s1 = {"reward_first_lick|t:1.000000": LickQCEdit(exclude_lick=True, note="bad lick, \"quoted\"")}
    notes_s2 = {"reward_first_lick|t:3.000000": LickQCEdit(exclude_reward=True, note="sweep 2 note")}
    save_lick_qc_notes(path, "sweep_0001", notes_s1, settings_path)
    save_lick_qc_notes(path, "sweep_0002", notes_s2, settings_path)
    save_lick_qc_notes(other_h5, "sweep_0001", {"reward_first_lick|t:5.000000": LickQCEdit(note="other")}, settings_path)

    assert load_lick_qc_notes(path, "sweep_0001", settings_path) == notes_s1
    assert load_lick_qc_notes(path, "sweep_0002", settings_path) == notes_s2
    assert load_lick_qc_notes(other_h5, "sweep_0001", settings_path) == {
        "reward_first_lick|t:5.000000": LickQCEdit(note="other")
    }

    # Pruning empty entries and corrupt store recovery.
    save_lick_qc_notes(path, "sweep_0001", {"x": LickQCEdit()}, settings_path)
    assert load_lick_qc_notes(path, "sweep_0001", settings_path) == {}
    assert load_lick_qc_notes(path, "sweep_0002", settings_path) == notes_s2
    store = settings_path.with_name(f"{settings_path.stem}_lick_qc.json")
    store.write_text("{broken json", encoding="utf-8")
    assert load_lick_qc_notes(path, "sweep_0002", settings_path) == {}

    # Export CSV / PNG / metadata provenance with QC columns and commas/quotes in notes.
    p = Pipeline().run(inspect_h5(path), "sweep_0001", folder, Parameters(green_enabled=True, piezo_channel=7))
    rp = RewardParameters(source="alignment", pre_s=.3, post_s=.5, bin_s=.1, fp_color="green")
    base_reward = analyze_rewards(p.raw, p.session, p.green_processed, p.alignment, rp)
    base_lick = analyze_licks(p.raw, p.session, p.green_processed, p.alignment, base_reward, LickParameters(.2, .4))
    k1 = lick_event_key("reward_first_lick", base_lick.groups["reward_first_lick"].events[0])
    edits = {k1: LickQCEdit(exclude_lick=True, exclude_reward=True, note='grooming, "artifact"')}
    f_reward = apply_reward_qc(base_reward, edits)
    f_lick = apply_lick_qc(base_lick, edits)

    out = export_result(
        tmp_path / "exports",
        p.raw,
        p.session,
        p.processed,
        p.params,
        p.alignment,
        reward=f_reward,
        lick=f_lick,
        green=p.green_processed,
    )
    with (out / "lick_events.csv").open(newline="", encoding="utf-8") as stream:
        lick_rows = list(csv.DictReader(stream))
    assert lick_rows[0]["fp_status"] == "qc_excluded"
    assert lick_rows[0]["auto_fp_status"] == "included"
    assert lick_rows[0]["qc_excluded"] == "True"
    assert lick_rows[0]["qc_note"] == 'grooming, "artifact"'
    with (out / "reward_trials.csv").open(newline="", encoding="utf-8") as stream:
        reward_rows = list(csv.DictReader(stream))
    assert reward_rows[0]["fp_status"] == "qc_excluded"
    assert reward_rows[0]["lick_status"] == "qc_excluded"
    assert reward_rows[0]["auto_lick_status"] == "detected"
    assert reward_rows[0]["qc_note"] == 'grooming, "artifact"'
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["reward_analysis"]["qc_excluded_trials"] == [1]
    assert meta["lick_analysis"]["groups"]["reward_first_lick"]["qc_excluded_events"] == [1]
    assert (out / "lick_summary.png").stat().st_size > 1000
    assert (out / "reward_summary.png").stat().st_size > 1000


def test_integrated_tab_qc_exclude_note_and_reload_persistence(app, dual_example, tmp_path):
    path, _, _ = dual_example
    stamp = (path.stat().st_size, path.stat().st_mtime_ns)
    settings_path = tmp_path / "settings.json"
    window = MainWindow(path, settings_path=settings_path, auto_discover=False)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        window.green_enabled.setChecked(True)
        window.extra_channels["piezo_channel"].setValue(7)
        rp = window.reward_panel
        rp.source.setCurrentIndex(rp.source.findData("alignment"))
        rp.pre.setValue(.3)
        rp.post.setValue(.5)
        rp.bin_width.setValue(.1)
        rp.fp_color.setCurrentIndex(rp.fp_color.findData("green"))
        window.lick_panel.pre.setValue(.2)
        window.lick_panel.post.setValue(.4)
        window.apply()
        wait_for(lambda: window.job is None)

        # Single integrated tab instead of separate Lick-aligned FP and Lick QC tabs, plus Go/NoGo & Multiple infusions tabs.
        assert window.plot_tabs.count() == 8
        window.plot_tabs.setCurrentWidget(window.lick_workspace)
        assert window.lick_panel.isVisible() and window.qc_panel.isVisible()

        qc = window.qc_panel
        qc.event_box.setCurrentIndex(1)
        wait_for(lambda: window.job is None)
        assert qc.exclude_reward_check.isVisible()

        # Toggling exclusion updates averages immediately without resetting event selection or trace.
        qc.exclude_lick_check.setChecked(True)
        assert window.lick_result.groups["reward_first_lick"].dff.numbers == [1, 3, 4]
        assert window.reward_result.dff.numbers == [1, 2, 3, 4]
        assert qc.event_box.currentIndex() == 1
        assert "[EXCL: lick]" in qc.event_box.itemText(1)
        assert len(qc.piezo_curve.xData) > 0

        qc.exclude_reward_check.setChecked(True)
        assert window.reward_result.dff.numbers == [1, 3, 4]
        assert int(window.reward_result.lick_counts.sum()) == 3
        assert "[EXCL: lick+reward]" in qc.event_box.itemText(1)

        qc.note_edit.setText("false trigger")
        qc.note_edit.editingFinished.emit()
        assert "1 excluded · 1 note" in qc.qc_badge.text()

        # Voluntary group hides reward exclusion checkbox.
        qc.group.setCurrentIndex(1)
        wait_for(lambda: window.job is None)
        assert not qc.exclude_reward_check.isVisible()
        qc.group.setCurrentIndex(0)
        wait_for(lambda: window.job is None)

        # Changing lick window preserves annotations.
        window.lick_panel.pre.setValue(.25)
        window.lick_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert window.lick_result.groups["reward_first_lick"].dff.numbers == [1, 3, 4]

        # Normal and compact sizes keep both panes visible.
        for width, height in ((1380, 940), (900, 700)):
            window.resize(width, height)
            app.processEvents()
            assert window.lick_panel.isVisible() and qc.isVisible()
            assert qc.exclude_lick_check.isVisible() and qc.note_edit.isVisible() and qc.play.isVisible()
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)

    # Reopen MainWindow with same settings_path and verify auto-saved QC notes reload automatically.
    reopened = MainWindow(path, settings_path=settings_path, auto_discover=False)
    reopened.show()
    try:
        reopened.scan()
        wait_for(lambda: reopened.job is None)
        reopened.apply()
        wait_for(lambda: reopened.job is None)
        assert reopened.lick_result.groups["reward_first_lick"].dff.numbers == [1, 3, 4]
        assert reopened.reward_result.dff.numbers == [1, 3, 4]
        reopened.plot_tabs.setCurrentWidget(reopened.lick_workspace)
        reopened.qc_panel.event_box.setCurrentIndex(1)
        wait_for(lambda: reopened.job is None)
        assert reopened.qc_panel.exclude_lick_check.isChecked()
        assert reopened.qc_panel.exclude_reward_check.isChecked()
        assert reopened.qc_panel.note_edit.text() == "false trigger"

        # Reset clears exclusion and note and restores all 4 trials.
        reopened.qc_panel.reset_qc_button.click()
        assert reopened.lick_result.groups["reward_first_lick"].dff.numbers == [1, 2, 3, 4]
        assert reopened.reward_result.dff.numbers == [1, 2, 3, 4]
        assert reopened.qc_panel.note_edit.text() == ""
    finally:
        reopened.close()
        wait_for(lambda: not reopened.isVisible())
        reopened.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        assert (path.stat().st_size, path.stat().st_mtime_ns) == stamp
