import time
import cv2
import numpy as np

from PySide6 import QtCore, QtWidgets, QtTest
import pytest

from fp_viewer.gui import MainWindow, Job
from fp_viewer.processing import checkpoint
from fp_viewer.data import Camera
from fp_viewer.sync import manual_alignment
from fp_viewer.video import VideoDecoder


def wait_for(predicate, seconds=15):
    end = time.monotonic() + seconds
    while not predicate() and time.monotonic() < end:
        QtWidgets.QApplication.processEvents()
        time.sleep(.01)
    assert predicate(), "GUI operation timed out"


def test_gui_load_change_seek_and_close(app, example, tmp_path):
    h5, _, _, _ = example
    window = MainWindow(h5.parent, settings_path=tmp_path / "settings.json", auto_discover=False)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        assert window.recording_box.currentData() is None  # User chooses first.
        window.recording_box.setCurrentIndex(1)
        window.apply()
        wait_for(lambda: window.job is None)
        assert window.preview is not None, window.diagnostics.toPlainText()
        assert window.preview.alignment.status == "automatic"
        window.seek(4.2)
        assert window.time_spin.value() == pytest.approx(4.2)
        window.toggle_play()
        QtTest.QTest.qWait(100)
        window.pause()
        assert window.current_time > 4.2
        window.lowpass.setValue(8)
        assert window.dirty and not window.export_button.isEnabled()
        window.apply()
        wait_for(lambda: window.job is None)
        assert not window.dirty
        assert window.preview.params.lowpass_hz == 8
        assert np.array_equal(window.curves["envelope"].yData, window.preview.processed.envelope)
        window.timing_mode.setCurrentIndex(1)
        window.offset.setValue(2)
        window.drift.setValue(-50)
        window.apply_timing()
        assert window.preview.alignment.offset_s == 2
        window.raw_check.setChecked(True)
        window.sync_check.setChecked(True)
        window.resize(900, 700)
        QtTest.QTest.qWait(50)
        assert window.status_label.isVisible()
        assert window.play_button.isVisible()
        assert len(window.curves["raw"].xData) > 0
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_background_cancellation(app):
    def work(cancel, progress):
        while True:
            checkpoint(cancel)
            time.sleep(.005)
    job = Job(work)
    outcomes = []
    job.cancelled.connect(lambda: outcomes.append("cancelled"))
    job.succeeded.connect(lambda _: outcomes.append("unexpected success"))
    job.start()
    job.requestInterruption()
    wait_for(lambda: not job.isRunning())
    QtTest.QTest.qWait(10)
    assert outcomes == ["cancelled"]


def test_video_decoder_seeks_and_reports_missing_frames(app, tmp_path):
    path = tmp_path / "test_cam0.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    assert writer.isOpened()
    for index in range(40):
        writer.write(np.full((48, 64, 3), index * 5, dtype=np.uint8))
    writer.release()
    camera = Camera(0, path, .1 + np.arange(60) / 20, 56)
    decoder = VideoDecoder([camera], manual_alignment(1, 0))
    results, diagnostics = [], []
    decoder.frames.connect(lambda token, frames: results.append((token, frames)))
    decoder.diagnostic.connect(diagnostics.append)
    decoder.start()
    try:
        decoder.request(1, 2.1)
        wait_for(lambda: bool(results))
        assert results[-1][0] == 1
        assert results[-1][1][0][1] == 20
        image = results[-1][1][0][2]
        assert image is not None and abs(image.pixelColor(0, 0).red() - 100) <= 2
        decoder.request(2, 1.2)
        wait_for(lambda: results[-1][0] == 2)
        assert results[-1][1][0][1] in (1, 2)
        decoder.request(3, 3.7)
        wait_for(lambda: results[-1][0] == 3)
        assert results[-1][1][0][2] is None
        assert results[-1][1][0][3] == "Video frame unavailable"
        decoder.request(4, 0)
        wait_for(lambda: results[-1][0] == 4)
        assert results[-1][1][0][3] == "Outside video time range"
        assert any("common range" in d for d in diagnostics)
    finally:
        decoder.stop()
        wait_for(lambda: not decoder.isRunning())


def test_video_decoder_decodes_mp4(app, tmp_path):
    path = tmp_path / "test_cam0.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    assert writer.isOpened()
    for index in range(30):
        writer.write(np.full((48, 64, 3), min(255, index * 8), dtype=np.uint8))
    writer.release()
    camera = Camera(0, path, .1 + np.arange(30) / 20, None)
    decoder = VideoDecoder([camera], manual_alignment(1, 0))
    results = []
    decoder.frames.connect(lambda token, frames: results.append((token, frames)))
    decoder.start()
    try:
        decoder.request(1, 2.1)
        wait_for(lambda: bool(results))
        assert results[-1][0] == 1
        assert results[-1][1][0][1] == 20
        image = results[-1][1][0][2]
        assert image is not None and abs(image.pixelColor(0, 0).red() - 160) <= 10
    finally:
        decoder.stop()
        wait_for(lambda: not decoder.isRunning())


def test_reward_tab_and_selectable_channels(app, example, tmp_path):
    h5, _, _, _ = example
    window = MainWindow(h5, settings_path=tmp_path / "view_settings.json", auto_discover=False)
    window.show()
    try:
        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)
        assert window.reward_result is not None
        assert not window.reward_result.trials  # Periodic markers are not automatic rewards.
        panel = window.reward_panel
        panel.source.setCurrentIndex(panel.source.findData("alignment"))
        panel.pre.setValue(.5)
        panel.post.setValue(.5)
        window.compute_rewards()
        wait_for(lambda: window.job is None)
        assert len(window.reward_result.trials) == 4
        assert window.reward_result.dff.trials.shape[0] == 4
        window.plot_tabs.setCurrentIndex(1)
        assert panel.isVisible()
        assert not panel.band.path().isEmpty()
        lick_panel = window.lick_panel
        window.plot_tabs.setCurrentWidget(window.lick_workspace)
        assert lick_panel.isVisible() and window.lick_result is not None
        reward = window.reward_result
        lick_panel.pre.setValue(.01)
        assert window.lick_result is None and window.reward_result is reward
        assert lick_panel.curves["reward_first_lick"][0].getData() == (None, None)
        lick_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert window.reward_result is reward and window.lick_result is not None
        assert not window.lick_result.groups["reward_first_lick"].dff.numbers
        lick_panel.pre.setValue(.5)
        lick_panel.apply_button.click()
        wait_for(lambda: window.job is None)
        assert window.lick_result.params.pre_s == .5
        panel.threshold.setValue(.1)
        assert window.lick_result is None and window.reward_result is None
        panel.source.setCurrentIndex(panel.source.findData("none"))
        window.compute_rewards()
        wait_for(lambda: window.job is None)
        assert window.lick_result.reward_params.source == "none"
        assert not window.lick_result.reward_mask_s
        channels = window.channel_panel
        window.plot_tabs.setCurrentIndex(2)
        wait_for(lambda: channels.worker is None and not channels.pending and bool(channels.traces))
        assert set(channels.traces) == {1, 2}
        channels.checks[1].setChecked(False)
        channels.checks[3].setChecked(True)
        channels.checks[4].setChecked(True)
        channels.checks[5].setChecked(True)
        wait_for(lambda: channels.worker is None and not channels.pending and set(channels.traces) == {2, 3, 4, 5})
        window.seek(4.3)
        assert all(cursor.value() == pytest.approx(4.3) for cursor in channels.cursors.values())
        channels.plots[2].setXRange(4, 4.1, padding=0)
        wait_for(lambda: channels.worker is None and not channels.pending)
        assert len(channels.traces[2].values) > 100
        window.resize(900, 700)
        QtTest.QTest.qWait(50)
        window.session_box.setCurrentIndex(0)
        assert window.lick_result is None and panel.source.currentData() == "alignment"
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_independent_signal_options_across_preview_tabs(app, example, tmp_path):
    h5, folder, _, _ = example
    (folder / "Trials.csv").write_text(
        "sound_id,start_host_elapsed_s,sound_start_host_elapsed_s,sound_stop_host_elapsed_s,status\n"
        "11,0,0,0.1,completed_no_infusion\n"
        "10,1.5,2,2.1,completed_with_infusion\n"
        "11,4,4,4.1,completed_no_infusion\n"
        "10,6,6,6.1,completed_no_infusion\n"
    )
    settings_path = tmp_path / "settings.json"
    window = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    window.show()
    try:
        rp, tp, lp, bp = window.reward_panel, window.tone_panel, window.lick_panel, window.bleach_panel
        rp.source.setCurrentIndex(rp.source.findData("alignment"))
        rp.pre.setValue(.5)
        rp.post.setValue(.5)
        rp.signal.setCurrentIndex(rp.signal.findData("z"))
        lp.pre.setValue(.3)
        lp.post.setValue(.4)
        lp.signal.setCurrentIndex(lp.signal.findData("dff"))
        tp.pre.setValue(.5)
        tp.post.setValue(.5)
        tp.signal.setCurrentIndex(tp.signal.findData("z"))
        bp.signal.setCurrentIndex(bp.signal.findData("dff"))
        bp.baseline_window.setCurrentIndex(bp.baseline_window.findData("manual"))
        bp.baseline_start.setValue(1.)
        bp.baseline_end.setValue(3.)
        bp.model.setCurrentIndex(bp.model.findData("linear"))

        window.scan()
        wait_for(lambda: window.job is None)
        window.apply()
        wait_for(lambda: window.job is None)
        bp.apply_button.click()
        wait_for(lambda: window.job is None)

        assert window.reward_result.z is not None
        assert window.lick_result.groups["reward_first_lick"].z is None
        assert tp.result.z_groups is not None
        assert bp.result.params.signal == "dff"
        assert "FP z-score" in rp.fp_plot.getAxis("left").labelText
        assert "ΔF/F" in lp.plots["reward_first_lick"].getAxis("left").labelText
        assert "FP z-score" in tp.plots[10].getAxis("left").labelText
        assert "ΔF/F" in bp.corrected_plot.getAxis("left").labelText

        # Flipping Lick to Z-score does not alter Reward result.
        reward_ref = window.reward_result
        lp.signal.setCurrentIndex(lp.signal.findData("z"))
        assert window.reward_result is reward_ref and window.lick_result is None
        lp.apply_button.click()
        wait_for(lambda: window.job is None)
        assert window.reward_result is reward_ref
        assert window.lick_result.groups["reward_first_lick"].z is not None
        assert "FP z-score" in lp.plots["reward_first_lick"].getAxis("left").labelText

        # Verify visibility at both normal and compact sizes across Lick and Tone tabs.
        for tab, controls in ((window.lick_workspace, (lp.pre, lp.post, lp.quiet, lp.signal, lp.apply_button)),
                              (tp, (tp.pre, tp.post, tp.color, tp.signal, tp.baseline_mode, tp.apply_button))):
            window.plot_tabs.setCurrentWidget(tab)
            for size in ((1380, 940), (900, 700)):
                window.resize(*size)
                app.processEvents()
                assert all(c.isVisible() for c in controls)
    finally:
        window.close()
        wait_for(lambda: not window.isVisible())
        window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)

    reopened = MainWindow(h5, settings_path=settings_path, auto_discover=False)
    try:
        assert reopened.reward_panel.signal.currentData() == "z"
        assert reopened.lick_panel.signal.currentData() == "z"
        assert reopened.tone_panel.signal.currentData() == "z"
        assert reopened.bleach_panel.signal.currentData() == "dff"
    finally:
        reopened.close()
        wait_for(lambda: not reopened.isVisible())
        reopened.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
