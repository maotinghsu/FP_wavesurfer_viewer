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
from fp_viewer.export import export_result
from fp_viewer.gui import MainWindow
from fp_viewer.infusions import InfusionParameters, compare_infusions
from fp_viewer.lick_qc import event_trace
from fp_viewer.licks import analyze_licks, LickParameters
from fp_viewer.pipeline import Pipeline
from fp_viewer.processing import Parameters, Cancelled, checkpoint
from fp_viewer.rewards import analyze_rewards, RewardParameters
from fp_viewer.settings import load_settings, load_view_settings, load_overview_settings, load_overview_native_settings, save_settings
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
        window.plot_tabs.setCurrentWidget(qc)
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
