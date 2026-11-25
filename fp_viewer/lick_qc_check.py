"""Read-only offscreen lick-QC checks on the completed P0 and tone sessions.

Run: python -m fp_viewer.lick_qc_check [recording.h5 ...]
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .data import discover, pairing_candidates, piezo_samples
from .gui import MainWindow
from .reward_check import snapshot
from .settings import PROJECT_ROOT
from .video import frame_index
from .visual_check import wait_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="*", type=Path)
    args = parser.parse_args()
    root = PROJECT_ROOT.parent / "Data" / "Wavesurfer" / "MTH171"
    paths = args.recordings or [root / f"MTH171_{suffix}.h5" for suffix in ("3_0001", "3_0002", "4_0001")]
    output = PROJECT_ROOT / "logs" / "qa" / "lick_qc_integrated_20261125"
    output.mkdir(parents=True, exist_ok=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setQuitOnLastWindowClosed(False)
    for font in ("segoeui.ttf", "segoeuib.ttf", "seguisym.ttf"):
        QtGui.QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font))
    app.setFont(QtGui.QFont("Segoe UI", 10))
    reports = []
    for path in paths:
        print(f"Checking lick QC: {path.name}", flush=True)
        found = discover(path)
        matches = pairing_candidates(found.recordings[0], found.sessions)
        assert len(matches) == 1
        originals = [path, *[p for p in matches[0].path.iterdir() if p.is_file()]]
        before = snapshot(originals)
        preferences = output / f"{path.stem}_settings.json"
        preferences.write_text("{}", encoding="utf-8")
        window = MainWindow(path, settings_path=preferences, auto_discover=False)
        window.show()
        try:
            window.scan()
            wait_for(lambda: window.job is None)
            window.apply()
            wait_for(lambda: window.job is None, timeout=90)
            assert window.preview and window.lick_result is not None, window.diagnostics.toPlainText()
            p = window.preview
            native = window.overview_native
            window.native_toggle.setChecked(True)
            for box in native.checks.values():
                if box.isEnabled():
                    box.setChecked(True)
            wait_for(lambda: native.worker is None and not native.pending)
            assert len(native.traces) == len(p.raw.recording.active)
            for key, box in window.overview_checks.items():
                box.setChecked(False)
            start = window.reward_result.trials[0]["onset_s"] if window.reward_result.trials else 50.
            window.plots["envelope"].setXRange(start, start + .1, padding=0)
            wait_for(lambda: native.worker is None and not native.pending)
            assert all(np.allclose(np.diff(trace.time_s), 1 / p.raw.recording.fs) for trace in native.traces.values())
            for size, label in (((1380, 940), "normal"), ((900, 700), "compact")):
                window.resize(*size)
                for _ in range(10):
                    app.processEvents()
                    time.sleep(.01)
                wait_for(lambda: native.worker is None and not native.pending)
                window.grab().save(str(output / f"{path.stem}_overview_native_{label}.png"))
            for box in native.checks.values():
                box.setChecked(False)
            window.native_toggle.setChecked(False)
            for box in window.overview_checks.values():
                box.setChecked(True)
            window.fit_traces()
            qc = window.qc_panel
            window.plot_tabs.setCurrentWidget(window.lick_workspace)
            if not window.reward_result.trials:
                assert "Reward times unavailable" in window.lick_result.groups["voluntary_bout"].message
                source = window.reward_panel.source
                source.setCurrentIndex(source.findData("none"))
                window.compute_rewards()
                wait_for(lambda: window.job is None)
                assert window.lick_result.reward_mask_s == []
            times, voltage = piezo_samples(p.raw, p.session, p.alignment)
            counts, checked = {}, []
            for group in (0, 1):
                qc.group.setCurrentIndex(group)
                wait_for(lambda: window.job is None)
                counts[str(group)] = len(qc.events)
                indexes = range(len(qc.events)) if group == 0 else sorted(set([0, len(qc.events) // 2, len(qc.events) - 1]))
                for index in indexes:
                    if not qc.events:
                        break
                    qc.event_box.setCurrentIndex(index)
                    wait_for(lambda: window.job is None)
                    assert window.current_time == qc.center
                    event = qc.selected()
                    if event["onset_s"] is not None:
                        native = np.searchsorted(times, event["onset_s"])
                        assert times[native] == event["onset_s"]
                        assert qc.hit.xData[0] == 0 and qc.hit.yData[0] == voltage[native]
                    wait_for(lambda: window.displayed_video_token == window.video_token)
                    for camera in p.session.cameras:
                        expected = frame_index(camera.host_times, float(p.alignment.to_session(qc.center)))
                        if expected is not None:
                            assert window.video_panels[camera.channel].original is not None
                            assert f"{expected + 1:,}" in window.frame_labels[camera.channel].text()
                    checked.append({"group": group, "event": event, "center": qc.center})
                for size, label in (((1380, 940), "normal"), ((900, 700), "compact")):
                    window.resize(*size)
                    for _ in range(10):
                        app.processEvents()
                        time.sleep(.01)
                    assert window.width() == size[0] and window.height() == size[1]
                    window.grab().save(str(output / f"{path.stem}_group{group}_{label}.png"))
            if qc.events and window.reward_result.trials:
                qc.group.setCurrentIndex(0)
                wait_for(lambda: window.job is None)
                qc.event_box.setCurrentIndex(0)
                wait_for(lambda: window.job is None)
                before_n = len(window.lick_result.groups["reward_first_lick"].dff.numbers)
                qc.exclude_lick_check.setChecked(True)
                qc.note_edit.setText("QA sample exclusion")
                qc.note_edit.editingFinished.emit()
                after_n = len(window.lick_result.groups["reward_first_lick"].dff.numbers)
                assert after_n == max(0, before_n - 1)
                for size, label in (((1380, 940), "normal"), ((900, 700), "compact")):
                    window.resize(*size)
                    for _ in range(10):
                        app.processEvents()
                        time.sleep(.01)
                    window.grab().save(str(output / f"{path.stem}_qc_excl_{label}.png"))
                qc.reset_qc_button.click()
                assert len(window.lick_result.groups["reward_first_lick"].dff.numbers) == before_n
            if qc.events:
                qc.before.setValue(.2)
                qc.after.setValue(.2)
                wait_for(lambda: window.job is None)
                end = qc.center + .2
                qc._play()
                wait_for(lambda: not window.playing)
                assert abs(window.current_time - end) < 1e-9
                wait_for(lambda: window.displayed_video_token == window.video_token)
            report = {"path": str(path), "counts": counts, "checked": checked,
                      "green_available": p.green_processed is not None}
            if window.reward_result.trials:
                # Missing licks remain selectable, anchored to reward with no detection dot.
                window.reward_panel.threshold.setValue(100)
                assert window.lick_result is None and qc.center is None
                window.compute_rewards()
                wait_for(lambda: window.job is None)
                qc.group.setCurrentIndex(0)
                wait_for(lambda: window.job is None)
                assert qc.selected()["onset_s"] is None
                assert qc.center == qc.selected()["reward_onset_s"]
                assert qc.hit.xData is None or not len(qc.hit.xData)
                report["missing_lick_qc"] = True
            assert snapshot(originals) == before, "Source file changed"
            report["source_files_unchanged"] = True
            reports.append(report)
            print(f"Passed: {counts}", flush=True)
        finally:
            window.close()
            wait_for(lambda: not window.isVisible())
            window.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    (output / "report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
