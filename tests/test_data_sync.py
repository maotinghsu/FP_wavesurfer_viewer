from dataclasses import replace
import json
import shutil

import cv2
import h5py
import numpy as np
import pytest

from fp_viewer.data import SoundTrial, discover, inspect_h5, inspect_session, load_recording, load_session, pairing_candidates
from fp_viewer.processing import Parameters
from fp_viewer.rewards import RewardParameters, reward_onsets
from fp_viewer.sync import align, align_sweep, manual_alignment
from fp_viewer.tones import mirrored_edges
from fp_viewer.video import frame_index


def test_scaled_loading_and_session_pairing(example):
    h5, folder, expected, fs = example
    discovered = discover(h5.parent)
    recording = discovered.recordings[0]
    assert recording.fs == fs
    assert pairing_candidates(recording, discovered.sessions) == discovered.sessions
    raw = load_recording(recording, "sweep_0001", Parameters())
    assert np.max(abs(raw.fp - expected[4])) <= .00051
    assert np.allclose(raw.alignment_rises, [1, 3, 5, 7])
    assert np.allclose(raw.syringe_intervals, [[4, 4.5]])
    session = load_session(folder)
    aligned = align(raw.alignment_rises, session.do3_host)
    assert aligned.usable
    assert aligned.offset_s == pytest.approx(1)
    assert len(session.piezo_time) == 7000


def test_active_channels_polynomial_scaling_and_transposed_sweep(example):
    h5, _, _, _ = example
    with h5py.File(h5, "a") as f:
        f["header/IsAIChannelActive"][...] = [[0], [0], [1], [1], [1]]
        f["header/AIScalingCoefficients"][4] = [1, .01, .0001, 0]
        f["header/AIChannelScales"][4] = [2]
        del f["sweep_0001/analogScans"]
        f["sweep_0001/analogScans"] = np.full((3, 1000), 10, dtype=np.int16)
        second = f.create_group("sweep_0002")
        second["analogScans"] = np.full((2000, 3), 20, dtype=np.int16)
        second["timestamp"] = [[10.]]
    recording = inspect_h5(h5)
    assert len(recording.sweeps) == 2
    first = load_recording(recording, "sweep_0001", Parameters())
    second = load_recording(recording, "sweep_0002", Parameters())
    assert np.allclose(first.fp, (1 + .01 * 10 + .0001 * 100) / 2)
    assert np.allclose(second.fp, (1 + .01 * 20 + .0001 * 400) / 2)
    assert len(second.fp) == 2000


def test_ambiguous_and_missing_sessions(example):
    h5, folder, _, _ = example
    recording = inspect_h5(h5)
    a = inspect_session(folder)
    b = replace(a, path=folder.parent / "other_session")
    assert len(pairing_candidates(recording, [a, b])) == 2
    assert not load_session(None).cameras
    missing = load_session(folder / "missing")
    assert len(missing.warnings) >= 3
    assert not align(np.array([1, 3, 5]), missing.do3_host).usable


def test_timestamp_index_is_independent_of_pulse_count(example):
    _, folder, _, _ = example
    video = cv2.VideoWriter(str(folder / "session_cam0.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    assert video.isOpened()
    for i in range(60):
        video.write(np.full((48, 64, 3), i * 3, dtype=np.uint8))
    video.release()
    times = .1 + np.arange(60) / 20
    np.savetxt(folder / "VideoTimestamps_cam0.csv", times[:, None], header="host_elapsed_s", comments="")
    np.savetxt(folder / "CameraPulses_cam0.csv", times[:-4, None], header="harp_elapsed_s", comments="")
    session = load_session(folder)
    assert len(session.cameras[0].host_times) == 60
    assert session.cameras[0].pulse_count == 56
    assert frame_index(times, 1.12) == 20
    assert frame_index(times, 0) is None
    assert frame_index(times, 4) is None
    assert any("using frame timestamps" in w for w in session.warnings)


def test_drift_alignment_and_rejection():
    host = np.arange(42) * 10.
    ws = .999944 * host + 7.3824
    result = align(ws, host)
    assert result.scale == pytest.approx(.999944)
    assert result.offset_s == pytest.approx(7.3824)
    assert np.max(abs(result.to_ws(host) - ws)) < 1e-10
    assert np.allclose(result.to_session(ws), host)
    assert not align(ws[:-1], host).usable
    assert not align(ws[:2], host[:2]).usable
    broken = ws.copy()
    broken[12] += .1
    assert not align(broken, host).usable
    assert not align(host * 1.1, host).usable
    manual = manual_alignment(4, -60)
    assert manual.to_ws(100) == pytest.approx(103.994)
    with pytest.raises(ValueError):
        manual_alignment(0, -1000000)


def test_discovery_finds_separate_rig_video_tree(example, tmp_path):
    h5, folder, _, _ = example
    data_root = tmp_path / "Data"
    ws_root = data_root / "Wavesurfer" / "MTH171"
    videos_root = data_root / "Videos" / "MTH171"
    ws_root.mkdir(parents=True)
    videos_root.mkdir(parents=True)
    # The filename's subject need not match its actual subject folder.
    copied_h5 = ws_root / "MTH166_FP_2_0001.h5"
    shutil.copy2(h5, copied_h5)
    copied_session = videos_root / "MTH171_FPOnly_Saline"
    shutil.copytree(folder, copied_session)
    unrelated = data_root / "Videos" / "MTH999" / "other_session"
    shutil.copytree(folder, unrelated)
    for chosen in (copied_h5, ws_root):
        found = discover(chosen)
        assert len(found.recordings) == 1
        assert [s.path for s in found.sessions] == [copied_session.resolve()]
        assert pairing_candidates(found.recordings[0], found.sessions) == found.sessions
        session = load_session(found.sessions[0].path)
        raw = load_recording(found.recordings[0], "sweep_0001", Parameters())
        assert align(raw.alignment_rises, session.do3_host).usable
    # Selecting the shared parent still includes all local sessions once.
    all_data = discover(data_root)
    assert len(all_data.sessions) == 2
    # Existing local sessions remain discoverable alongside the mapped tree.
    shutil.copytree(folder, ws_root / "local_session")
    assert len(discover(copied_h5).sessions) == 2


def test_random_infusion_mirrored_pulses_need_no_periodic_markers():
    host = np.array([61.352249, 407.341977, 757.500639, 1094.781916, 1428.053970])
    measured = np.array([79.1772, 425.1485, 775.2869, 1112.54935, 1445.80255])
    result = align(measured, host)
    assert result.status == "automatic" and result.matched == 5
    assert result.offset_s == pytest.approx(17.8287954989)
    assert result.max_ms < .6
    assert result.scale == pytest.approx(.9999439246)


def test_missing_do3_log_explains_folder_selection():
    result = align(np.array([79., 425., 775., 1112., 1445.]), np.empty(0))
    assert not result.usable
    assert "session folder" in result.reason
    assert "No DO3 pulse times were loaded" in result.reason


def test_single_and_two_pulse_width_verified_alignment():
    single = align(np.array([124.20155]), np.array([121.372153]),
                   np.array([127.20155]), np.array([124.373189]))
    assert single.status == "automatic" and single.matched == 1
    assert single.scale == pytest.approx(1.)
    assert single.offset_s == pytest.approx(124.20155 - 121.372153)

    bad_width = align(np.array([124.20155]), np.array([121.372153]),
                      np.array([127.25]), np.array([124.373189]))
    assert not bad_width.usable

    host = np.array([60., 360.])
    ws = host * .99995 + 4.5
    two = align(ws, host, ws + 3., host + 3.)
    assert two.status == "automatic" and two.matched == 2
    assert two.scale == pytest.approx(.99995)
    assert two.offset_s == pytest.approx(4.5)


def test_load_session_supports_mp4_and_rejects_ambiguous_videos(example):
    _, folder, _, _ = example
    mp4 = folder / "session_cam0.mp4"
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    assert writer.isOpened()
    for i in range(20):
        writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    writer.release()
    times = .1 + np.arange(20) / 20
    np.savetxt(folder / "VideoTimestamps_cam0.csv", times[:, None], header="host_elapsed_s", comments="")

    session = load_session(folder)
    assert len(session.cameras) == 1
    assert session.cameras[0].channel == 0
    assert session.cameras[0].path == mp4.resolve()

    # Having both .avi and .mp4 for the same camera in one folder is treated as ambiguous.
    avi = folder / "session_cam0.avi"
    avi.write_bytes(b"")
    ambiguous = load_session(folder)
    assert not ambiguous.cameras
    assert any("expected one video (.avi/.mp4), found 2" in w for w in ambiguous.warnings)


def test_gonogo_discovery_subsequence_alignment_and_resilient_piezo(example, tmp_path):
    h5, folder, _, _ = example
    data_root = tmp_path / "Data"
    ws_dir = data_root / "Wavesurfer" / "MTH171"
    gn_dir = data_root / "Go_NoGo" / "MTH" / "Pretraining" / "MTH171_Pretraining_sess"
    ws_dir.mkdir(parents=True)
    gn_dir.parent.mkdir(parents=True)
    copied_h5 = ws_dir / "MTH171_Pretraining_0001.h5"
    shutil.copy2(h5, copied_h5)
    shutil.copytree(folder, gn_dir)

    # Corrupt one Harp timestamp backward in PiezoTrace.csv to verify resilient filtering + warning.
    piezo_path = gn_dir / "PiezoTrace.csv"
    lines = piezo_path.read_text(encoding="utf-8").splitlines()
    t_bad, v_bad = lines[100].split(",")
    lines[100] = f"{float(t_bad) - 0.5:.6f},{v_bad}"
    piezo_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    found = discover(copied_h5)
    assert [s.path for s in found.sessions] == [gn_dir.resolve()]
    sess = load_session(gn_dir)
    assert len(sess.piezo_time) == 6999
    assert any("dropped 1 out-of-order" in w for w in sess.warnings)

    # Extra leading & trailing WaveSurfer pulses outside the session boundaries.
    host = np.array([4.5, 7.5, 8.1, 9.6, 11.2])
    offset, scale = 53.0, 0.99995
    ws_match = host * scale + offset
    ws_extra = np.r_[15.0, ws_match, 95.0]
    aligned = align_sweep(ws_extra, host, duration=100.0, session_duration=15.0)
    assert aligned.status == "automatic"
    assert aligned.matched == len(host)
    assert aligned.first_ws_index == 1
    assert aligned.offset_s == pytest.approx(offset, abs=1e-6)
    assert aligned.scale == pytest.approx(scale, abs=1e-8)

    # Periodic pulses remain rejected as ambiguous when shifted matches are valid.
    periodic_host = np.array([10.0, 20.0, 30.0, 40.0])
    periodic_ws = np.array([5.0, 15.0, 25.0, 35.0, 45.0, 55.0])
    assert not align_sweep(periodic_ws, periodic_host, duration=60.0, session_duration=42.0).usable

    # Mirrored NI reward and tone edge recovery must respect alignment.first_ws_index.
    raw = load_recording(found.recordings[0], "sweep_0001", Parameters())
    raw_extra = type(raw)(
        recording=raw.recording,
        sweep=raw.sweep,
        fp=raw.fp,
        alignment_intervals=np.column_stack((ws_extra, ws_extra + 0.04)),
        alignment_rises=ws_extra,
        syringe_intervals=raw.syringe_intervals,
        params=raw.params,
    )
    sess.do3_host = host
    sess.do3_fall_host = host + 0.04
    sess.p0_host = np.array([4.5, 9.6])
    onsets, label, _ = reward_onsets(raw_extra, sess, aligned, RewardParameters(source="auto"))
    assert "NI edges" in label
    assert np.allclose(onsets, ws_match[[0, 3]])

    edges = mirrored_edges(
        [SoundTrial(1, 10, 7.5, 7.54, "completed")],
        sess,
        raw_extra,
        aligned,
        cancel=None,
    )
    assert edges == {1: pytest.approx(float(ws_match[1]))}


def test_b1_harp_clock_domain_and_pure_do3_markers(tmp_path):
    """B1 Harp columns take precedence over host columns and pure DO3 markers disable mirroring."""
    import csv

    from fp_viewer.tones import analyze_tones

    folder = tmp_path / "M1_Harp_2026-12-16"
    folder.mkdir()
    host_shift = 0.035  # Distinct 35 ms host-vs-Harp offset to verify Harp axis selection

    # Pure 1 Hz DO3 markers with both host and B1 Harp columns
    with (folder / "DO3Pulses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "pulse_type", "rising_host_elapsed_s", "falling_host_elapsed_s",
            "actual_width_ms", "rising_harp_elapsed_s", "falling_harp_elapsed_s",
        ])
        w.writerow(["start", "1.000000", "1.100000", "100.000", "1.035000", "1.135000"])
        for t_h in (2.0, 3.0, 4.0, 5.0):
            w.writerow(["periodic", f"{t_h:.6f}", f"{t_h + 0.1:.6f}", "100.000", f"{t_h + host_shift:.6f}", f"{t_h + host_shift + 0.1:.6f}"])

    with (folder / "P0Pulses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "pulse_type", "rising_host_elapsed_s", "falling_host_elapsed_s",
            "actual_width_ms", "rising_harp_elapsed_s", "falling_harp_elapsed_s",
        ])
        w.writerow(["single", "2.000000", "2.400000", "400.000", "2.035000", "2.435000"])

    with (folder / "Trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "sound_id", "status", "sound_start_host_elapsed_s", "sound_stop_host_elapsed_s",
            "sound_start_harp_elapsed_s", "sound_stop_harp_elapsed_s",
        ])
        w.writerow([10, "completed_no_infusion", "3.000000", "3.050000", "3.035000", "3.085000"])

    piezo_t = np.arange(0.5, 6.0, 0.001)
    np.savetxt(
        folder / "PiezoTrace.csv",
        np.column_stack((piezo_t, np.zeros_like(piezo_t))),
        delimiter=",",
        header="harp_elapsed_s,voltage_v",
        comments="",
    )

    video = cv2.VideoWriter(str(folder / "M1_cam0.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    assert video.isOpened()
    for i in range(5):
        video.write(np.full((24, 32, 3), i * 10, dtype=np.uint8))
    video.release()
    with (folder / "VideoTimestamps_cam0.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["host_elapsed_s", "camera_timestamp_ns", "harp_elapsed_s"])
        for i in range(5):
            w.writerow([f"{1.0 + i * 0.1:.6f}", str(1000 + i * 100), f"{1.0 + host_shift + i * 0.1:.6f}"])
    with (folder / "CameraPulses_cam0.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["harp_elapsed_s"])
        for i in range(5):
            w.writerow([f"{1.0 + host_shift + i * 0.1:.6f}"])

    (folder / "recording_summary.json").write_text(
        json.dumps({
            "duration_s": 6.0,
            "do3": {"enabled": True, "marker_mode": True},
            "clock_alignment": {"mode": "b1_only", "reference_clock": "B1_harp_elapsed_s", "warning": ""},
        }),
        encoding="utf-8",
    )

    sess = load_session(folder)
    assert sess.clock_domain == "harp"
    assert sess.do3_is_pure_markers is True
    assert np.allclose(sess.do3_host, np.array([1.0, 2.0, 3.0, 4.0, 5.0]) + host_shift)
    assert np.allclose(sess.p0_host, [2.035])
    assert sess.sound_trials[0].start_host_s == pytest.approx(3.035)
    assert np.allclose(sess.cameras[0].host_times[:2], [1.035, 1.135])

    ws_rises = sess.do3_host + 5.0  # Exact WS = harp + 5.0 s
    aligned = align(ws_rises, sess.do3_host)
    assert aligned.usable
    raw = type("RawStub", (), {"alignment_rises": ws_rises, "syringe_intervals": np.empty((0, 2)), "duration": 12.0})()
    onsets, label, msg = reward_onsets(raw, sess, aligned, RewardParameters(source="auto"))
    assert "B1 Harp clock" in label
    assert msg == ""
    assert np.allclose(onsets, [7.035])  # Even when t=2.035 coincided with a 1 Hz DO3 marker, uses Harp clock!
    assert mirrored_edges(sess.sound_trials, sess, raw, aligned, cancel=None) == {}

