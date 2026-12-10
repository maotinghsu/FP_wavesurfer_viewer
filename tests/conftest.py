import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import gc
import json

import h5py
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _flush_qt_gc():
    yield
    from PySide6 import QtCore, QtWidgets
    application = QtWidgets.QApplication.instance()
    if application is not None:
        application.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        application.processEvents()
        gc.collect()
        application.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
        application.processEvents()


@pytest.fixture(scope="session")
def app():
    from PySide6 import QtWidgets
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    application.setQuitOnLastWindowClosed(False)
    return application


@pytest.fixture
def example(tmp_path):
    """Known synthetic experiment with a 1-second session-to-sweep offset."""
    fs, duration = 4000., 8.
    t = np.arange(int(fs * duration)) / fs
    signals = np.zeros((5, len(t)))
    signals[4] = 2 + (1 + .15 * np.sin(2 * np.pi * t)) * np.cos(2 * np.pi * 531 * t + .71)
    for start in (1, 3, 5, 7):
        signals[2, (t >= start) & (t < start + .1)] = 5
    signals[3, (t >= 4) & (t < 4.5)] = 5
    h5 = tmp_path / "experiment.h5"
    with h5py.File(h5, "w") as f:
        h = f.create_group("header")
        h["AcquisitionSampleRate"] = [[fs]]
        h["AIChannelNames"] = np.asarray([b"Cell", b"LFP", b"Harp", b"Syringe", b"FP"])
        h["AIChannelUnits"] = np.asarray([b"mV", b"mV", b"V", b"V", b"V"])
        h["IsAIChannelActive"] = np.ones((5, 1))
        h["AIScalingCoefficients"] = np.tile([0., .001, 0., 0.], (5, 1))
        h["AIChannelScales"] = np.ones((5, 1))
        h["ClockAtRunStart"] = np.asarray([[2026], [11], [4], [12], [0], [0]])
        s = f.create_group("sweep_0001")
        s["analogScans"] = np.rint(signals / .001).astype(np.int16)
        s["timestamp"] = [[0.]]
    folder = tmp_path / "session"
    folder.mkdir()
    (folder / "recording_summary.json").write_text(json.dumps({"started_at": "2026-11-04T12:00:01", "ended_at": "2026-11-04T12:00:08"}))
    (folder / "DO3Pulses.csv").write_text("pulse_type,rising_host_elapsed_s,falling_host_elapsed_s,actual_width_ms\n" +
        "\n".join(f"periodic,{s},{s+.1},100" for s in (0, 2, 4, 6)))
    piezo_t = np.arange(0, 7, .001)
    np.savetxt(folder / "PiezoTrace.csv", np.column_stack((piezo_t, .1 * np.sin(piezo_t))), delimiter=",", header="harp_elapsed_s,voltage_v", comments="")
    return h5, folder, signals, fs
