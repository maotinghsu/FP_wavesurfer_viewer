import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6 import QtCore

from fp_viewer.data import SessionData, SoundTrial, load_session
from fp_viewer.gui import MainWindow
from fp_viewer.processing import Processed
from fp_viewer.settings import load_tone_settings
from fp_viewer.sync import align, align_sound_sweep, manual_alignment
from fp_viewer.tones import ToneParameters, analyze_tones
from test_gui import wait_for


def test_tone_alignment_and_baseline_are_independent_for_each_sound():
    host = np.array([10., 31., 53., 70., 90.])
    rises = 2 + host[:4] * 1.0001 + np.array([.0002, -.0003, .0002, -.0003])
    raw = SimpleNamespace(alignment_rises=rises, duration=84.)
    session = SessionData(None, do3_host=host, do3_fall_host=host + 5)
    session.sound_trials = [SoundTrial(i, sid, start - .004, start + 4.996, "completed_no_infusion")
                            for i, (sid, start) in enumerate(zip([11, 10, 11, 10, 10], host), 1)]
    session.sound_trials += [SoundTrial(6, 11, 72., 73., "aborted_no_infusion"),
                             SoundTrial(7, 11, None, None, "completed"),
                             SoundTrial(8, 12, 75., 80., "completed")]
    times = np.arange(8400) / 100.
    baseline = 3 - .005 * times
    envelope = baseline.copy()
    for onset, response in zip(rises, [.2, .1, .3, .14]):
        active = (times >= onset) & (times < onset + 5)
        envelope[active] *= 1 + response
    processed = Processed(times, envelope, 100., .5)
    params = ToneParameters(pre_s=2., post_s=7.)
    alignment = align_sound_sweep(rises, host, raw.duration)
    assert alignment.status == "automatic" and alignment.matched == 4
    result = analyze_tones(raw, session, processed, alignment, params)
    assert result.groups[10].numbers == [2, 4]
    assert result.groups[11].numbers == [1, 3]
    at_two_seconds = np.searchsorted(result.time_s, 2.)
    assert result.groups[10].mean[at_two_seconds] == pytest.approx(12.)
    assert result.groups[11].mean[at_two_seconds] == pytest.approx(25.)
    assert result.groups[10].sem[at_two_seconds] == pytest.approx(2.)
    assert result.groups[11].sem[at_two_seconds] == pytest.approx(5.)
    assert [row["onset_s"] for row in result.trials[:4]] == rises[:4].tolist()
    assert [row["fp_status"] for row in result.trials[4:]] == ["outside_selected_sweep", "trial_not_completed",
                                                              "invalid_sound_timestamps"]

    session.do3_fall_host[0] -= 4.9  # A short coincident marker is not a playback pulse.
    fallback = analyze_tones(raw, session, processed, alignment, params)
    assert fallback.trials[0]["timing_source"] == "mapped_sound_start"
    assert fallback.trials[0]["onset_s"] == pytest.approx(alignment.to_ws(host[0] - .004))
    manual = analyze_tones(raw, session, processed, manual_alignment(2, 100), params)
    assert all(row["timing_source"] == "mapped_sound_start" for row in manual.trials[:5])


def test_partial_sound_sweep_requires_a_unique_match_and_no_missing_in_sweep_pulses():
    host = np.array([1., 20., 36., 54., 78.])
    rises = host[1:4] - 16
    alignment = align_sound_sweep(rises, host, 42)
    assert alignment.status == "automatic" and alignment.first_host_index == 1
    assert not align_sound_sweep(rises, host, 63).usable
    assert not align_sound_sweep(np.array([3., 13., 23.]), np.arange(5) * 10., 25).usable
    assert not align(rises, host).usable


def test_tone_tab_loads_sound_csv_and_exports_groups(app, example, tmp_path, monkeypatch):
    h5, folder, _, _ = example
    path = folder / "Trials.csv"
    path.write_text("sound_id,start_host_elapsed_s,sound_start_host_elapsed_s,sound_stop_host_elapsed_s,status\n"
                    "11,0,0,0.1,completed_no_infusion\n"
                    "10,1.5,2,2.1,completed_with_infusion\n"
                    "11,4,4,4.1,completed_no_infusion\n"
                    "10,6,6,6.1,completed_no_infusion\n")
    assert [trial.sound_id for trial in load_session(folder).sound_trials] == [11, 10, 11, 10]
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    window = MainWindow(h5, settings_path=tmp_path / "settings.json", auto_discover=False)
    try:
        window.show()
        window.tone_panel.pre.setValue(.5)
        window.tone_panel.post.setValue(.5)
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)
        window.plot_tabs.setCurrentWidget(window.tone_panel)
        tone = window.tone_panel.result
        assert tone.groups[10].numbers == [2, 4]
        assert tone.groups[11].numbers == [1, 3]
        assert tone.trials[1]["onset_s"] == 3.
        assert window.reward_result.trials == []
        window.export()
        wait_for(lambda: window.job is None)
        export, = (tmp_path / "exports").iterdir()
        assert (export / "tone_summary.png").is_file()
        with (export / "tone_trials.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["sound_id"] for row in rows] == ["11", "10", "11", "10"]
        meta = json.loads((export / "metadata.json").read_text())["tone_analysis"]
        for sid, numbers in [(10, [2, 4]), (11, [1, 3])]:
            assert meta["groups"][str(sid)]["included_trials"] == numbers
            assert (export / f"tone_{sid}_fp_trials.csv").is_file()
        window.tone_panel.pre.setValue(.6)
        assert window.tone_panel.result is None
        window.tone_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert window.tone_panel.result.params.pre_s == .6
        window.session_box.setCurrentIndex(0)
        assert window.tone_panel.result is None
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_tone_zscore_math_zero_variance_and_exports(app, example, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="FP signal"):
        ToneParameters(signal="bad").validate()

    # Synthetic pre-tone z-scoring with heterogeneous offsets/gains and one flat-baseline trial.
    rate, duration = 10., 60.
    times = np.arange(int(duration * rate)) / rate
    envelope = np.full(len(times), 100.)
    onsets = np.array([10., 25., 40.])
    shape = np.r_[np.tile([-1., 1., 1., -1.], 5), np.full(31, 3.)]
    for onset, offset, gain in zip(onsets[:2], [4., 15.], [2., 5.]):
        start = int((onset - 2) * rate)
        envelope[start:start + len(shape)] = 100. + offset + gain * shape
    raw = SimpleNamespace(alignment_rises=onsets, duration=duration)
    session = SessionData(None, do3_host=onsets - 2., do3_fall_host=onsets + 3.)
    session.sound_trials = [SoundTrial(i, 10, start - 2., start + 3., "completed") for i, start in enumerate(onsets, 1)]
    processed = Processed(times, envelope, rate, .3)
    alignment = align_sound_sweep(onsets, onsets - 2., duration)

    res = analyze_tones(raw, session, processed, alignment, ToneParameters(pre_s=2., post_s=3., signal="z"))
    assert res.groups[10].numbers == [1, 2, 3]
    assert res.z_groups is not None
    assert res.z_groups[10].numbers == [1, 2]
    assert res.trials[2]["fp_status"] == "included"
    assert res.trials[2]["z_status"] == "zero_baseline_variance"
    baseline = res.z_groups[10].trials[:, res.time_s < 0]
    assert np.allclose(baseline.mean(axis=1), 0, atol=1e-12)
    assert np.allclose(baseline.std(axis=1, ddof=1), 1)
    assert np.allclose(res.z_groups[10].mean[res.time_s >= 0], 3 / np.sqrt(20 / 19))
    assert np.nanmax(np.abs(res.z_groups[10].sem)) < 1e-12
    assert res.display_groups is res.z_groups

    # Legacy settings fallback and GUI z-score selection + export.
    settings_path = tmp_path / "settings.json"
    settings_path.write_text('{"tone_analysis":{"pre_s":0.5,"post_s":0.5}}', encoding="utf-8")
    assert load_tone_settings(settings_path) == ToneParameters(pre_s=0.5, post_s=0.5, signal="dff")

    h5, folder, _, _ = example
    (folder / "Trials.csv").write_text(
        "sound_id,start_host_elapsed_s,sound_start_host_elapsed_s,sound_stop_host_elapsed_s,status\n"
        "11,0,0,0.1,completed_no_infusion\n"
        "10,1.5,2,2.1,completed_with_infusion\n"
        "11,4,4,4.1,completed_no_infusion\n"
        "10,6,6,6.1,completed_no_infusion\n"
    )
    monkeypatch.setattr("fp_viewer.gui.PROJECT_ROOT", tmp_path)
    window = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    try:
        window.show()
        tp = window.tone_panel
        tp.signal.setCurrentIndex(tp.signal.findData("z"))
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)
        assert tp.result is not None and tp.result.z_groups is not None
        assert "FP z-score" in tp.plots[10].getAxis("left").labelText
        assert "FP z-score" in tp.summary.text()
        window.export()
        wait_for(lambda: window.job is None)
        export_dir, = (tmp_path / "exports").iterdir()
        for sid in (10, 11):
            assert (export_dir / f"tone_{sid}_average.csv").is_file()
            assert (export_dir / f"tone_{sid}_average_z.csv").is_file()
            assert (export_dir / f"tone_{sid}_fp_trials_z.csv").is_file()
        with (export_dir / "tone_trials.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert all(row["z_status"] == "included" for row in rows)
        meta = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))["tone_analysis"]
        assert meta["parameters"]["signal"] == "z"
        assert meta["groups"]["10"]["included_z_trials"] == [2, 4]
        assert load_tone_settings(settings_path).signal == "z"
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
