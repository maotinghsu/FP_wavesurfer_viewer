"""Read-only, offscreen GUI QA for completed P0 recordings on this rig.

Run: python -m fp_viewer.reward_check [one.h5 two.h5 ...]
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import argparse
import json
from pathlib import Path

import numpy as np
from PySide6 import QtGui, QtTest, QtWidgets

from .data import discover, pairing_candidates
from .gui import MainWindow
from .settings import PROJECT_ROOT
from .visual_check import wait_for


def snapshot(paths):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.recordings or [PROJECT_ROOT.parent / "Data" / "Wavesurfer" / "MTH171" /
                               f"MTH171_3_{i:04d}.h5" for i in (1, 2)]
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setQuitOnLastWindowClosed(False)
    for font in ("segoeui.ttf", "segoeuib.ttf", "seguisym.ttf"):
        QtGui.QFontDatabase.addApplicationFont(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font))
    app.setFont(QtGui.QFont("Segoe UI", 10))
    output = PROJECT_ROOT / "logs" / "qa" / "event_bleaching_20261110" / "rewards"
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, path in enumerate(paths, 1):
        print(f"Checking {path.name}", flush=True)
        found = discover(path)
        matches = pairing_candidates(found.recordings[0], found.sessions)
        assert len(matches) == 1
        originals = [path, *[p for p in matches[0].path.iterdir() if p.is_file()]]
        before = snapshot(originals)
        preferences = output / f"settings_{index}.json"
        preferences.write_text("{}", encoding="utf-8")
        window = MainWindow(path, settings_path=preferences, auto_discover=False)
        window.show()
        try:
            window.scan()
            wait_for(lambda: window.job is None)
            window.apply()
            wait_for(lambda: window.job is None, timeout=60)
            assert window.preview, window.diagnostics.toPlainText()
            p, result = window.preview, window.reward_result
            assert p.alignment.status == "automatic", p.alignment.reason
            assert result and len(result.trials) == len(p.session.p0_host) > 0
            assert "NI edges" in result.source_label
            assert np.allclose([r["onset_s"] for r in result.trials], p.raw.alignment_rises)
            assert result.z is None and result.dff.numbers
            assert np.allclose(result.dff.mean, result.dff.trials.mean(axis=0))
            for number, trace in zip(result.dff.numbers, result.dff.trials):
                row = result.trials[number - 1]
                t = p.processed.time_s - row["onset_s"]
                pre = (t >= -result.params.pre_s) & (t < 0)
                slope, intercept = np.polyfit(t[pre], p.processed.envelope[pre], 1)
                f0 = intercept + slope * result.time_s
                values = np.interp(result.time_s, t, p.processed.envelope)
                assert np.allclose(trace, 100 * (values - f0) / f0)
            # Independently select the first saved sample at/above threshold.
            times = p.alignment.to_ws(p.session.piezo_time)
            for row in result.trials:
                if row["lick_status"] == "detected":
                    eligible = (times >= row["onset_s"]) & (times <= row["onset_s"] + 10)
                    hits = times[eligible & (p.session.piezo_voltage >= .05)]
                    assert abs(hits[0] - row["onset_s"] - row["first_lick_latency_s"]) < 1e-10
            for row in result.trials:
                window.seek(row["onset_s"])
                wait_for(lambda: window.displayed_video_token == window.video_token)
                assert all(panel.original is not None for panel in window.video_panels.values())
            window.seek(result.trials[0]["onset_s"])
            window.toggle_play()
            QtTest.QTest.qWait(400)
            window.pause()
            assert window.current_time > result.trials[0]["onset_s"] + .2
            window.plot_tabs.setCurrentIndex(1)
            for size, name in (((1380, 940), "normal"), ((900, 700), "compact")):
                window.resize(*size)
                QtTest.QTest.qWait(200)
                assert window.size().width() == size[0] and window.size().height() == size[1]
                window.grab().save(str(output / f"reward_{index}_{name}.png"))
            # Edits invalidate the old analysis, then recompute independently of demodulation.
            window.reward_panel.pre.setValue(3)
            assert window.reward_result is None
            window.compute_rewards()
            wait_for(lambda: window.job is None)
            assert window.reward_result.params.pre_s == 3
            window.reward_panel.pre.setValue(5)
            window.compute_rewards()
            wait_for(lambda: window.job is None)
            window.export()
            wait_for(lambda: window.job is None, timeout=60)
            assert window.status_label.text().startswith("Export saved:"), window.status_label.text()
            exported = Path(window.status_label.text().split(": ", 1)[1])
            metadata = json.loads((exported / "metadata.json").read_text(encoding="utf-8"))
            assert metadata["reward_analysis"]["parameters"]["pre_s"] == 5
            assert (exported / "reward_summary.png").is_file()
            assert not (exported / "INCOMPLETE.txt").exists()
            window.plot_tabs.setCurrentIndex(2)
            channels = window.channel_panel
            for box in channels.checks.values():
                if box.isEnabled():
                    box.setChecked(True)
            wait_for(lambda: channels.worker is None and not channels.pending and len(channels.traces) == 5)
            window.resize(1380, 940)
            QtTest.QTest.qWait(150)
            window.grab().save(str(output / f"channels_{index}_all.png"))
            for pos, box in channels.checks.items():
                box.setChecked(pos in (1, 2))
            start = result.trials[0]["onset_s"]
            channels.plots[1].setXRange(start, start + .1, padding=0)
            wait_for(lambda: channels.worker is None and not channels.pending)
            assert all(len(t.values) >= 2000 for t in channels.traces.values())
            assert np.allclose(np.diff(channels.traces[1].time_s), 1 / p.raw.recording.fs)
            window.resize(900, 700)
            QtTest.QTest.qWait(150)
            window.grab().save(str(output / f"channels_{index}_zoom.png"))
            assert snapshot(originals) == before, "Source recording changed during QA"
            print(f"Passed: {len(result.trials)} rewards, {int(result.lick_counts.sum())} first licks; {exported}", flush=True)
            reports.append({"h5": str(path), "session": str(p.session.path),
                            "duration_s": p.raw.duration, "alignment": p.alignment.metadata(),
                            "reward": result.metadata(), "histogram_count": int(result.lick_counts.sum()),
                            "export": str(exported), "source_files_unchanged": True})
        finally:
            window.close()
            wait_for(lambda: not window.isVisible())
            window.deleteLater()
            app.processEvents()
    (output / "report.json").write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps([{k: r[k] for k in ("h5", "duration_s", "histogram_count", "export")} for r in reports], indent=2))


if __name__ == "__main__":
    main()
