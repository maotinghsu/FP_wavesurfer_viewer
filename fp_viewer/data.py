"""Read-only data access for WaveSurfer H5 and TwoCamera session folders."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import h5py
import numpy as np

from .processing import Parameters, checkpoint, pulse_intervals

VIDEO_EXTENSIONS = (".avi", ".mp4")


def strings(dataset) -> list[str]:
    return [x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
            for x in np.asarray(dataset).ravel()]


@dataclass
class Sweep:
    name: str
    samples: int
    timestamp: float
    channels_first: bool


@dataclass
class Recording:
    path: Path
    fs: float
    names: list[str]
    units: list[str]
    active: list[int]
    clock: datetime | None
    sweeps: list[Sweep]

    def bounds(self) -> tuple[datetime, datetime] | None:
        if self.clock is None or not self.sweeps:
            return None
        return (self.clock + timedelta(seconds=min(s.timestamp for s in self.sweeps)),
                self.clock + timedelta(seconds=max(s.timestamp + s.samples / self.fs for s in self.sweeps)))


@dataclass
class Session:
    path: Path
    start: datetime | None = None
    end: datetime | None = None


@dataclass
class Discovery:
    recordings: list[Recording]
    sessions: list[Session]
    warnings: list[str]


@dataclass
class RawRecording:
    recording: Recording
    sweep: Sweep
    fp: np.ndarray
    alignment_intervals: np.ndarray
    alignment_rises: np.ndarray
    syringe_intervals: np.ndarray
    params: Parameters
    warnings: list[str] = field(default_factory=list)
    green_fp: np.ndarray | None = None
    piezo_voltage: np.ndarray | None = None
    piezo_time_s: np.ndarray | None = None

    @property
    def duration(self) -> float:
        return self.sweep.samples / self.recording.fs

    @property
    def unit(self) -> str:
        return self.recording.units[self.params.fp_channel - 1]


@dataclass
class Camera:
    channel: int
    path: Path
    host_times: np.ndarray
    pulse_count: int | None


@dataclass(frozen=True)
class SoundTrial:
    number: int
    sound_id: int
    start_host_s: float | None
    stop_host_s: float | None
    status: str


@dataclass
class SessionData:
    path: Path | None
    do3_host: np.ndarray = field(default_factory=lambda: np.empty(0))
    piezo_time: np.ndarray = field(default_factory=lambda: np.empty(0))
    piezo_voltage: np.ndarray = field(default_factory=lambda: np.empty(0))
    cameras: list[Camera] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    p0_host: np.ndarray = field(default_factory=lambda: np.empty(0))
    p0_log_present: bool = False
    sound_trials: list[SoundTrial] = field(default_factory=list)
    do3_fall_host: np.ndarray = field(default_factory=lambda: np.empty(0))


def inspect_h5(path: Path) -> Recording:
    path = Path(path).resolve()
    with h5py.File(path, "r") as f:
        h = f["header"]
        fs = float(np.asarray(h["AcquisitionSampleRate"]).ravel()[0])
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Invalid acquisition sample rate")
        names = strings(h["AIChannelNames"])
        units = strings(h["AIChannelUnits"]) if "AIChannelUnits" in h else ["native units"] * len(names)
        flags = np.asarray(h["IsAIChannelActive"]).ravel().astype(bool) if "IsAIChannelActive" in h else np.ones(len(names), bool)
        if len(flags) != len(names) or len(units) != len(names):
            raise ValueError("Inconsistent WaveSurfer channel metadata")
        active = np.flatnonzero(flags).tolist()
        sweeps = []
        for name in sorted(k for k in f if k.startswith("sweep_")):
            group = f[name]
            if "analogScans" not in group:
                continue
            shape = group["analogScans"].shape
            if len(shape) != 2 or len(active) not in shape:
                raise ValueError(f"{name}: analogScans shape {shape} does not match active channels")
            channels_first = shape[0] == len(active)
            samples = shape[1] if channels_first else shape[0]
            if samples == 0:
                continue
            ts = float(np.asarray(group["timestamp"]).ravel()[0]) if "timestamp" in group else 0.
            sweeps.append(Sweep(name, samples, ts, channels_first))
        if not sweeps:
            raise ValueError("No non-empty analog sweeps found")
        clock = None
        if "ClockAtRunStart" in h:
            try:
                parts = np.asarray(h["ClockAtRunStart"]).ravel()
                clock = datetime(*map(int, parts[:5]), 0) + timedelta(seconds=float(parts[5]))
            except (ValueError, TypeError, OverflowError):
                pass
        return Recording(path, fs, names, units, active, clock, sweeps)


def inspect_session(path: Path) -> Session:
    result = Session(Path(path).resolve())
    try:
        summary = json.loads((result.path / "recording_summary.json").read_text(encoding="utf-8"))
        result.start = datetime.fromisoformat(summary["started_at"])
        result.end = datetime.fromisoformat(summary["ended_at"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return result


def session_search_roots(scan_root: Path) -> list[Path]:
    """Search local sessions plus the corresponding TwoCamera Videos subtree.

    The rig saves Data/Wavesurfer/<subject> and Data/Videos/<subject>
    separately. Keep the subject-relative scope instead of searching the whole
    drive or deriving a subject ID from a potentially stale H5 filename.
    """
    scan_root = scan_root.resolve()
    roots = [scan_root]
    for ancestor in (scan_root, *scan_root.parents):
        if ancestor.name.casefold() != "wavesurfer":
            continue
        relative = scan_root.relative_to(ancestor)
        for sibling in ancestor.parent.iterdir():
            if sibling.name.casefold() == "videos" and sibling.is_dir():
                counterpart = sibling / relative
                if counterpart.is_dir() and counterpart not in roots:
                    roots.append(counterpart)
        break
    return roots


def discover(root: Path, cancel=None, progress=lambda _: None) -> Discovery:
    root = Path(root)
    if not root.exists():
        raise ValueError(f"Data folder does not exist: {root}")
    files = [root] if root.is_file() else sorted(root.rglob("*.h5"))
    scan_root = root.parent if root.is_file() else root
    recordings, warnings = [], []
    for path in files:
        checkpoint(cancel)
        progress(f"Inspecting {path.name}…")
        try:
            recordings.append(inspect_h5(path))
        except (OSError, ValueError, KeyError) as exc:
            warnings.append(f"{path.name}: {exc}")
    folders = set()
    for session_root in session_search_roots(scan_root):
        progress(f"Finding TwoCamera sessions in {session_root}…")
        for pattern in ("recording_summary.json", "recording_settings.json", "DO3Pulses.csv", "VideoTimestamps_cam*.csv"):
            checkpoint(cancel)
            folders.update(p.parent for p in session_root.rglob(pattern))
    sessions = [inspect_session(p) for p in sorted(folders)]
    return Discovery(recordings, sessions, warnings)


def pairing_candidates(recording: Recording, sessions: list[Session]) -> list[Session]:
    """Return plausible overlaps. Only a unique candidate may be proposed automatically."""
    bounds = recording.bounds()
    if bounds is None:
        return []
    result = []
    for session in sessions:
        if session.start is None or session.end is None:
            continue
        try:
            overlap = (min(bounds[1], session.end) - max(bounds[0], session.start)).total_seconds()
            shorter = min((bounds[1] - bounds[0]).total_seconds(), (session.end - session.start).total_seconds())
            if shorter > 0 and overlap / shorter > .5:
                result.append(session)
        except TypeError:
            # Mixed timezone metadata cannot be matched without guessing.
            continue
    return result


def _channel(f, recording: Recording, sweep: Sweep, position: int,
             sample_slice: slice = slice(None)) -> np.ndarray:
    index = position - 1
    if index not in recording.active:
        raise ValueError(f"Channel {position} is missing or inactive")
    row = recording.active.index(index)
    ds = f[sweep.name]["analogScans"]
    counts = np.asarray(ds[row, sample_slice] if sweep.channels_first else ds[sample_slice, row], dtype=float)
    coefficients = np.asarray(f["header/AIScalingCoefficients"], dtype=float)
    if coefficients.ndim != 2:
        raise ValueError("Expected a two-dimensional AIScalingCoefficients table")
    n = len(recording.active)
    if coefficients.shape[0] in (len(recording.names), n):
        ci = index if coefficients.shape[0] == len(recording.names) else row
        coeff = coefficients[ci]
    elif coefficients.shape[1] in (len(recording.names), n):
        ci = index if coefficients.shape[1] == len(recording.names) else row
        coeff = coefficients[:, ci]
    else:
        raise ValueError("Scaling coefficient dimensions do not match channels")
    scales = np.asarray(f["header/AIChannelScales"], dtype=float).ravel()
    scale = scales[index] if len(scales) == len(recording.names) else scales[row]
    if not np.isfinite(scale) or scale == 0 or not np.all(np.isfinite(coeff)):
        raise ValueError(f"Invalid scale for channel {position}")
    return np.polynomial.polynomial.polyval(counts, coeff) / scale


def load_recording(recording: Recording, sweep_name: str, params: Parameters,
                   cancel=None, progress=lambda _: None) -> RawRecording:
    params.validate(recording.fs)
    sweep = next(s for s in recording.sweeps if s.name == sweep_name)
    intervals = []
    warnings = []
    with h5py.File(recording.path, "r") as f:
        checkpoint(cancel)
        progress("Reading and scaling FP channel…")
        fp = _channel(f, recording, sweep, params.fp_channel)
        for label, position in (("alignment", params.alignment_channel), ("syringe", params.syringe_channel)):
            checkpoint(cancel)
            progress(f"Detecting {label} pulses at {recording.fs:g} Hz…")
            intervals.append(_read_pulses(f, recording, sweep, position, params.pulse_threshold_v, label, warnings))
    rises = intervals[0][:, 0]
    rises = rises[rises > 0]  # Boundary-high samples are not measured rising edges.
    green = piezo = piezo_time = None
    with h5py.File(recording.path, "r") as f:
        if params.green_enabled:
            checkpoint(cancel)
            progress("Reading and scaling green FP…")
            green = _channel(f, recording, sweep, params.green_channel)
        if params.piezo_channel:
            checkpoint(cancel)
            progress("Reading native WaveSurfer piezo…")
            piezo = _channel(f, recording, sweep, params.piezo_channel)
            unit = recording.units[params.piezo_channel - 1].strip().lower().replace("µ", "u").replace("μ", "u")
            voltage_scales = {"v": 1., "mv": .001, "uv": .000001}
            if unit not in voltage_scales:
                raise ValueError("The mapped piezo channel must have voltage units: V, mV or µV.")
            piezo *= voltage_scales[unit]
            piezo_time = np.arange(len(piezo)) / recording.fs
    return RawRecording(recording, sweep, fp, intervals[0], rises, intervals[1], params, warnings,
                        green, piezo, piezo_time)


def _read_pulses(f, recording, sweep, position, threshold, label, warnings):
    if position - 1 not in recording.active:
        warnings.append(f"No active {label} channel {position}.")
        return np.empty((0, 2))
    values = _channel(f, recording, sweep, position)
    if not np.all(np.isfinite(values)):
        warnings.append(f"Non-finite {label} samples; affected events may be missing.")
    return pulse_intervals(values, recording.fs, threshold)


def read_infusion_channels(recording, sweep, fp_position, syringe_position, threshold, cancel=None):
    """Read only the two native channels needed by a sham comparison."""
    warnings = []
    with h5py.File(recording.path, "r") as f:
        checkpoint(cancel)
        fp = _channel(f, recording, sweep, fp_position)
        checkpoint(cancel)
        intervals = _read_pulses(f, recording, sweep, syringe_position, threshold, "syringe", warnings)
    return fp, intervals, warnings


def piezo_samples(raw, session, alignment):
    """Native piezo samples on the selected sweep timeline."""
    if raw.piezo_voltage is not None:
        return raw.piezo_time_s, raw.piezo_voltage
    if alignment.usable:
        return alignment.to_ws(session.piezo_time), session.piezo_voltage
    return np.empty(0), np.empty(0)


def numeric_csv(path: Path, columns: tuple[str, ...], *, allow_nonfinite_values=False) -> np.ndarray:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle))
    indexes = [header.index(c) for c in columns]
    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=indexes, ndmin=2, encoding="utf-8-sig")
    if data.size == 0:
        return np.empty((0, len(columns)))
    checked = data[:, 0] if allow_nonfinite_values else data
    if not np.all(np.isfinite(checked)):
        raise ValueError(f"Non-finite values in {path.name}")
    if len(data) > 1 and np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"Timestamps are not strictly increasing in {path.name}")
    return data


def read_sound_trials(path: Path, cancel=None) -> list[SoundTrial]:
    def timestamp(value):
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return None
        return seconds if np.isfinite(seconds) and seconds >= 0 else None

    trials = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        if "sound_id" not in columns:
            return trials
        if not {"sound_start_host_elapsed_s", "sound_stop_host_elapsed_s", "status"}.issubset(columns):
            raise ValueError("Trials.csv is missing sound playback timestamps or status")
        for number, row in enumerate(reader, 1):
            checkpoint(cancel)
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Incomplete Trials.csv row for trial {number}")
            trials.append(SoundTrial(number, int(row["sound_id"]), timestamp(row["sound_start_host_elapsed_s"]),
                                     timestamp(row["sound_stop_host_elapsed_s"]), row["status"].strip()))
    return trials


def load_session(path: Path | None, cancel=None, progress=lambda _: None) -> SessionData:
    result = SessionData(Path(path).resolve() if path is not None else None)
    if path is None:
        result.warnings.append("No TwoCamera folder selected. FP remains available without video or piezo.")
        return result
    path = Path(path)
    progress("Reading TwoCamera timestamps and traces…")
    checkpoint(cancel)
    try:
        result.do3_host = numeric_csv(path / "DO3Pulses.csv", ("rising_host_elapsed_s",))[:, 0]
    except (OSError, ValueError, StopIteration) as exc:
        result.warnings.append(f"DO3 alignment log unavailable: {exc}")
    result.p0_log_present = (path / "P0Pulses.csv").exists()
    if result.p0_log_present:
        try:
            result.p0_host = numeric_csv(path / "P0Pulses.csv", ("rising_host_elapsed_s",))[:, 0]
        except (OSError, ValueError, StopIteration) as exc:
            result.warnings.append(f"P0 reward log unavailable: {exc}")
    trials_path = path / "Trials.csv"
    if trials_path.is_file():
        try:
            result.sound_trials = read_sound_trials(trials_path, cancel)
        except (OSError, ValueError, csv.Error) as exc:
            result.warnings.append(f"Sound trials unavailable: {exc}")
    if len(result.do3_host):
        try:
            do3 = numeric_csv(path / "DO3Pulses.csv", ("rising_host_elapsed_s", "falling_host_elapsed_s"))
            if np.array_equal(do3[:, 0], result.do3_host):
                result.do3_fall_host = do3[:, 1]
        except (OSError, ValueError, StopIteration) as exc:
            if result.sound_trials:
                result.warnings.append(f"DO3 falling times unavailable for sound matching: {exc}")
    checkpoint(cancel)
    try:
        piezo = numeric_csv(path / "PiezoTrace.csv", ("harp_elapsed_s", "voltage_v"),
                            allow_nonfinite_values=True)
        result.piezo_time, result.piezo_voltage = piezo[:, 0], piezo[:, 1]
        invalid = ~np.isfinite(result.piezo_voltage)
        if np.any(invalid):
            result.piezo_voltage[invalid] = np.nan
            result.warnings.append(f"Piezo contains {np.count_nonzero(invalid):,} invalid voltage samples.")
    except (OSError, ValueError, StopIteration) as exc:
        result.warnings.append(f"Piezo unavailable: {exc}")
    for channel in (0, 1):
        checkpoint(cancel)
        videos = (
            sorted(
                p for p in path.iterdir()
                if p.is_file()
                and p.stem.lower().endswith(f"_cam{channel}")
                and p.suffix.lower() in VIDEO_EXTENSIONS
            )
            if path.is_dir()
            else []
        )
        if len(videos) != 1:
            result.warnings.append(f"Camera {channel}: expected one video (.avi/.mp4), found {len(videos)}.")
            continue
        try:
            timestamps = numeric_csv(path / f"VideoTimestamps_cam{channel}.csv", ("host_elapsed_s",))[:, 0]
            if not len(timestamps):
                raise ValueError("Empty frame timestamp log")
        except (OSError, ValueError, StopIteration) as exc:
            result.warnings.append(f"Camera {channel}: timestamps unavailable ({exc}); video synchronization disabled.")
            continue
        pulse_count = None
        pulse_path = path / f"CameraPulses_cam{channel}.csv"
        if pulse_path.exists():
            try:
                pulse_count = len(numeric_csv(pulse_path, ("harp_elapsed_s",)))
                if pulse_count != len(timestamps):
                    result.warnings.append(f"Camera {channel}: {len(timestamps):,} frame timestamps vs {pulse_count:,} Harp pulses; using frame timestamps.")
            except (OSError, ValueError, StopIteration) as exc:
                result.warnings.append(f"Camera {channel}: pulse log unreadable ({exc}).")
        result.cameras.append(Camera(channel, videos[0], timestamps, pulse_count))
    return result
