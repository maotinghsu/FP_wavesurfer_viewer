"""Read-only data access for WaveSurfer H5 and TwoCamera session folders."""
from __future__ import annotations

import csv
import json
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import h5py
import numpy as np

from .processing import Parameters, checkpoint, pulse_intervals, uses_ao_schedule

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
    interleave_schedule: dict | None = None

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
    fp: np.ndarray | None
    alignment_intervals: np.ndarray
    alignment_rises: np.ndarray
    syringe_intervals: np.ndarray
    params: Parameters
    warnings: list[str] = field(default_factory=list)
    green_fp: np.ndarray | None = None
    piezo_voltage: np.ndarray | None = None
    piezo_time_s: np.ndarray | None = None
    red_ttl: np.ndarray | None = None
    green_ttl: np.ndarray | None = None

    @property
    def duration(self) -> float:
        return self.sweep.samples / self.recording.fs

    def channel_unit(self, color: str) -> str:
        pos = self.params.green_channel if color == "green" else self.params.fp_channel
        if 0 <= pos - 1 < len(self.recording.units):
            return self.recording.units[pos - 1]
        return ""

    @property
    def unit(self) -> str:
        if self.params.red_enabled or not self.params.green_enabled:
            return self.channel_unit("red")
        return self.channel_unit("green")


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


@dataclass(frozen=True)
class GoNoGoTrial:
    number: int
    trial_type: str
    is_catch: bool
    response: str
    reaction_time_s: float | None
    iti_s: float | None
    penalty_s: float | None
    stimulus_host_s: float | None
    response_host_s: float | None
    trial_start_host_s: float | None
    trial_end_host_s: float | None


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
    gonogo_trials: list[GoNoGoTrial] = field(default_factory=list)
    manual_reward_host: np.ndarray = field(default_factory=lambda: np.empty(0))
    duration_s: float | None = None
    clock_domain: str = "host"
    do3_is_pure_markers: bool = False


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
        schedule = _inspect_stimulus_schedule(h)
        return Recording(path, fs, names, units, active, clock, sweeps, schedule)


def _inspect_stimulus_schedule(h) -> dict | None:
    """Read WaveSurfer AO SquarePulseTrain interleave timing when present."""
    try:
        if "IsStimulationEnabled" not in h or not bool(np.asarray(h["IsStimulationEnabled"]).ravel()[0]):
            return None
        if "StimulationUsesAcquisitionTrigger" in h and not bool(np.asarray(h["StimulationUsesAcquisitionTrigger"]).ravel()[0]):
            return None
        lib = h.get("StimulusLibrary")
        if lib is None or "Maps" not in lib or "Stimuli" not in lib:
            return None
        cls_name = strings(lib["SelectedOutputableClassName"])[0] if "SelectedOutputableClassName" in lib else ""
        if "StimulusMap" not in cls_name or "SelectedOutputableIndex" not in lib:
            return None
        map_idx = int(np.asarray(lib["SelectedOutputableIndex"]).ravel()[0])
        m = lib["Maps"].get(f"element{map_idx}")
        if m is None or "ChannelName" not in m or "IndexOfEachStimulusInLibrary" not in m:
            return None
        ch_names = strings(m["ChannelName"])
        idx_group = m["IndexOfEachStimulusInLibrary"]
        result: dict = {}
        if "Name" in m:
            result["map_name"] = strings(m["Name"])[0]
        for i, ch_name in enumerate(ch_names, 1):
            el = idx_group.get(f"element{i}")
            if el is None:
                continue
            stim_idx = int(np.asarray(el).ravel()[0])
            stim = lib["Stimuli"].get(f"element{stim_idx}")
            if stim is None:
                continue
            dlg = stim["Delegate"] if "Delegate" in stim else stim
            type_str = strings(dlg["TypeString"])[0] if "TypeString" in dlg else ""
            if type_str != "SquarePulseTrain":
                continue
            period_s = float(strings(dlg["Period"])[0])
            pulse_s = float(strings(dlg["PulseDuration"])[0])
            delay_s = float(strings(dlg["Delay"])[0]) if "Delay" in dlg else 0.0
            if not (np.isfinite(period_s) and np.isfinite(pulse_s) and np.isfinite(delay_s)) or period_s <= 0 or pulse_s <= 0:
                continue
            lower = ch_name.lower()
            color = "green" if "green" in lower else ("red" if "red" in lower else None)
            if color is not None:
                result[color] = {
                    "period_ms": period_s * 1000.0,
                    "pulse_ms": pulse_s * 1000.0,
                    "delay_ms": delay_s * 1000.0,
                }
        return result if ("green" in result or "red" in result) else None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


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
    """Search local sessions plus the corresponding TwoCamera Videos/Go_NoGo/Aud_response subtrees.

    The rig saves Data/Wavesurfer/<subject>, Data/Videos/<subject>,
    Data/Go_NoGo/<experimenter>/<experiment>, and Data/Aud_response/...
    separately. Keep the subject-relative scope for Videos instead of searching
    the whole drive, and include sibling Go_NoGo / Aud_response roots when present.
    """
    scan_root = scan_root.resolve()
    roots = [scan_root]
    for ancestor in (scan_root, *scan_root.parents):
        if ancestor.name.casefold() != "wavesurfer":
            continue
        relative = scan_root.relative_to(ancestor)
        for sibling in ancestor.parent.iterdir():
            if not sibling.is_dir():
                continue
            folded = sibling.name.casefold()
            if folded == "videos":
                counterpart = sibling / relative
                if counterpart.is_dir() and counterpart not in roots:
                    roots.append(counterpart)
            elif folded in ("go_nogo", "go_nogo_task", "aud_response") and sibling not in roots:
                roots.append(sibling)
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
        for pattern in ("recording_summary.json", "recording_settings.json", "DO3Pulses.csv",
                        "PiezoTrace.csv", "VideoTimestamps_cam*.csv"):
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
    fp = green = red_ttl = green_ttl = piezo = piezo_time = None
    with h5py.File(recording.path, "r") as f:
        if params.red_enabled:
            checkpoint(cancel)
            progress("Reading and scaling red FP channel…")
            fp = _channel(f, recording, sweep, params.fp_channel)
        for label, position in (("alignment", params.alignment_channel), ("syringe", params.syringe_channel)):
            checkpoint(cancel)
            progress(f"Detecting {label} pulses at {recording.fs:g} Hz…")
            intervals.append(_read_pulses(f, recording, sweep, position, params.pulse_threshold_v, label, warnings))
        if params.green_enabled:
            checkpoint(cancel)
            progress("Reading and scaling green FP…")
            green = _channel(f, recording, sweep, params.green_channel)
        if params.processing_mode == "interleaved_ttl":
            if params.red_enabled and not uses_ao_schedule(params.fp_channel, params.red_ttl_channel):
                checkpoint(cancel)
                progress("Reading red LED TTL channel…")
                red_ttl = _channel(f, recording, sweep, params.red_ttl_channel)
            if params.green_enabled and not uses_ao_schedule(params.green_channel, params.green_ttl_channel):
                checkpoint(cancel)
                progress("Reading green LED TTL channel…")
                green_ttl = _channel(f, recording, sweep, params.green_ttl_channel)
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
    rises = intervals[0][:, 0]
    rises = rises[rises > 0]  # Boundary-high samples are not measured rising edges.
    return RawRecording(recording, sweep, fp, intervals[0], rises, intervals[1], params, warnings,
                        green, piezo, piezo_time, red_ttl, green_ttl)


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


def read_infusion_ttl_channels(recording, sweep, fp_position, ttl_position, syringe_position,
                               threshold, other_ttl_position=None, cancel=None):
    """Read FP, optional LED TTL, optional partner LED TTL, and syringe channels for TTL infusion processing."""
    warnings = []
    with h5py.File(recording.path, "r") as f:
        checkpoint(cancel)
        fp = _channel(f, recording, sweep, fp_position)
        ttl = None
        if ttl_position is not None and not uses_ao_schedule(fp_position, ttl_position):
            checkpoint(cancel)
            ttl = _channel(f, recording, sweep, ttl_position)
        other_ttl = None
        if other_ttl_position is not None and other_ttl_position > 0:
            checkpoint(cancel)
            other_ttl = _channel(f, recording, sweep, other_ttl_position)
        checkpoint(cancel)
        intervals = _read_pulses(f, recording, sweep, syringe_position, threshold, "syringe", warnings)
    return fp, ttl, other_ttl, intervals, warnings


def read_dark_baseline_channels(
    recording: Recording,
    sweep: Sweep,
    fp_position: int,
    ttl_position: int | None = None,
    other_ttl_position: int | None = None,
    cancel=None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Read only the FP channel (and optional external TTL channels) from a dark-environment H5 sweep."""
    with h5py.File(recording.path, "r") as f:
        checkpoint(cancel)
        fp = _channel(f, recording, sweep, fp_position)
        ttl = None
        if ttl_position is not None and not uses_ao_schedule(fp_position, ttl_position):
            checkpoint(cancel)
            ttl = _channel(f, recording, sweep, ttl_position)
        other_ttl = None
        if other_ttl_position is not None and other_ttl_position > 0:
            checkpoint(cancel)
            other_ttl = _channel(f, recording, sweep, other_ttl_position)
    return fp, ttl, other_ttl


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=indexes, ndmin=2, encoding="utf-8-sig")
    if data.size == 0:
        return np.empty((0, len(columns)))
    checked = data[:, 0] if allow_nonfinite_values else data
    if not np.all(np.isfinite(checked)):
        raise ValueError(f"Non-finite values in {path.name}")
    if len(data) > 1 and np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"Timestamps are not strictly increasing in {path.name}")
    return data


def _optional_float(value) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


def _load_piezo_csv(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Read PiezoTrace.csv, dropping rare backward/duplicate Harp timestamp packets if needed."""
    try:
        piezo = numeric_csv(path, ("harp_elapsed_s", "voltage_v"), allow_nonfinite_values=True)
        return piezo[:, 0], piezo[:, 1], 0
    except ValueError as exc:
        if "Timestamps are not strictly increasing" not in str(exc):
            raise
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle))
    indexes = [header.index("harp_elapsed_s"), header.index("voltage_v")]
    data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=indexes, ndmin=2, encoding="utf-8-sig")
    if data.size == 0:
        return np.empty(0), np.empty(0), 0
    times, volts = data[:, 0], data[:, 1]
    if not np.all(np.isfinite(times)):
        raise ValueError(f"Non-finite values in {path.name}")
    keep = np.zeros(len(times), dtype=bool)
    max_t = -np.inf
    for i, t in enumerate(times):
        if t > max_t:
            keep[i] = True
            max_t = t
    dropped = int(len(times) - np.count_nonzero(keep))
    return times[keep], volts[keep], dropped


def _csv_columns(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return set(next(csv.reader(handle), ()))
    except (OSError, csv.Error):
        return set()


def _detect_do3_marker_mode(do3_path: Path, summary: dict | None) -> bool:
    if isinstance(summary, dict):
        do3_info = summary.get("do3")
        if isinstance(do3_info, dict) and "marker_mode" in do3_info:
            return bool(do3_info["marker_mode"])
    if not do3_path.is_file():
        return False
    try:
        with do3_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if "pulse_type" not in (reader.fieldnames or ()):
                return False
            for row in reader:
                if (row.get("pulse_type") or "").strip() in ("start", "periodic"):
                    return True
    except (OSError, csv.Error):
        return False
    return False


def read_gonogo_trials(folder: Path, cancel=None, *, use_harp: bool = False) -> list[GoNoGoTrial]:
    """Read Go/NoGo behavioral trials from ResponseStat.csv + GoTone_StateTransitions.csv + Trials.csv."""
    resp_path = folder / "ResponseStat.csv"
    if not resp_path.is_file():
        return []

    transitions: dict[int, dict[str, float]] = {}
    trans_path = folder / "GoTone_StateTransitions.csv"
    if trans_path.is_file():
        with trans_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            cols = set(reader.fieldnames or ())
            if {"trial", "state_id", "elapsed_time_s"}.issubset(cols):
                for row in reader:
                    checkpoint(cancel)
                    try:
                        trial_num = int(row["trial"])
                    except (TypeError, ValueError):
                        continue
                    if trial_num <= 0:
                        continue
                    t_val = _optional_float(row.get("harp_elapsed_s")) if use_harp else None
                    if t_val is None:
                        t_val = _optional_float(row.get("elapsed_time_s"))
                    state = (row.get("state_id") or "").strip()
                    if t_val is not None and state:
                        bucket = transitions.setdefault(trial_num, {})
                        bucket.setdefault(state, t_val)

    trial_bounds: dict[int, tuple[float | None, float | None]] = {}
    trials_path = folder / "Trials.csv"
    if trials_path.is_file():
        with trials_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            cols = set(reader.fieldnames or ())
            if {"start_host_elapsed_s", "end_host_elapsed_s"}.issubset(cols):
                for idx, row in enumerate(reader, 1):
                    checkpoint(cancel)
                    s_val = _optional_float(row.get("start_harp_elapsed_s")) if use_harp else None
                    if s_val is None:
                        s_val = _optional_float(row.get("start_host_elapsed_s"))
                    e_val = _optional_float(row.get("end_harp_elapsed_s")) if use_harp else None
                    if e_val is None:
                        e_val = _optional_float(row.get("end_host_elapsed_s"))
                    trial_bounds[idx] = (s_val, e_val)

    result: list[GoNoGoTrial] = []
    with resp_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        cols = set(reader.fieldnames or ())
        required = {"trial", "trial_type", "is_catch", "response", "timestamp_s"}
        if not required.issubset(cols):
            raise ValueError("ResponseStat.csv is missing required Go/NoGo columns")
        for row in reader:
            checkpoint(cancel)
            trial_num = int(row["trial"])
            trial_type = (row["trial_type"] or "").strip()
            is_catch = bool(int(row["is_catch"]))
            response = (row["response"] or "").strip()
            rt = _optional_float(row.get("reaction_time_s"))
            iti = _optional_float(row.get("iti_s"))
            penalty = _optional_float(row.get("penalty_s"))
            ts = _optional_float(row.get("harp_elapsed_s")) if use_harp else None
            if ts is None:
                ts = _optional_float(row.get("timestamp_s"))

            trans = transitions.get(trial_num, {})
            stim_trans = None
            for state_key in ("CatchTrial", "Go", "NoGo"):
                if state_key in trans:
                    stim_trans = trans[state_key]
                    break
            if stim_trans is not None and (ts is None or abs(stim_trans - ts) <= 0.02):
                stimulus_host_s = stim_trans
            else:
                stimulus_host_s = ts

            response_host_s = None
            if response in ("Hit", "FalseAlarm", "CatchHit"):
                if response in trans:
                    response_host_s = trans[response]
                elif stimulus_host_s is not None and rt is not None and rt >= 0:
                    response_host_s = stimulus_host_s + rt

            bounds = trial_bounds.get(trial_num, (None, None))
            trial_start_host_s = bounds[0] if bounds[0] is not None else trans.get("ITI", stimulus_host_s)
            outcome_trans = trans.get(response)
            trial_end_host_s = bounds[1] if bounds[1] is not None else (
                outcome_trans if outcome_trans is not None else (
                    response_host_s if response_host_s is not None else stimulus_host_s
                )
            )
            result.append(GoNoGoTrial(
                number=trial_num,
                trial_type=trial_type,
                is_catch=is_catch,
                response=response,
                reaction_time_s=rt,
                iti_s=iti,
                penalty_s=penalty,
                stimulus_host_s=stimulus_host_s,
                response_host_s=response_host_s,
                trial_start_host_s=trial_start_host_s,
                trial_end_host_s=trial_end_host_s,
            ))
    return result


def read_manual_rewards(folder: Path, cancel=None, *, use_harp: bool = False) -> np.ndarray:
    """Read ManualReward timestamps from GoTone_StateTransitions.csv."""
    trans_path = folder / "GoTone_StateTransitions.csv"
    if not trans_path.is_file():
        return np.empty(0, dtype=float)
    times: list[float] = []
    with trans_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        cols = set(reader.fieldnames or ())
        if not {"state_id", "elapsed_time_s"}.issubset(cols):
            raise ValueError("GoTone_StateTransitions.csv is missing state_id or elapsed_time_s")
        for row in reader:
            checkpoint(cancel)
            if (row.get("state_id") or "").strip() != "ManualReward":
                continue
            t_val = _optional_float(row.get("harp_elapsed_s")) if use_harp else None
            if t_val is None:
                t_val = _optional_float(row.get("elapsed_time_s"))
            if t_val is not None:
                times.append(t_val)
    if not times:
        return np.empty(0, dtype=float)
    return np.sort(np.asarray(times, dtype=float))


def read_sound_trials(path: Path, cancel=None, *, use_harp: bool = False) -> list[SoundTrial]:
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
            start = (
                timestamp(row.get("sound_start_harp_elapsed_s"))
                if use_harp and "sound_start_harp_elapsed_s" in columns
                else None
            )
            if start is None:
                start = timestamp(row["sound_start_host_elapsed_s"])
            stop = (
                timestamp(row.get("sound_stop_harp_elapsed_s"))
                if use_harp and "sound_stop_harp_elapsed_s" in columns
                else None
            )
            if stop is None:
                stop = timestamp(row["sound_stop_host_elapsed_s"])
            trials.append(SoundTrial(number, int(row["sound_id"]), start, stop, row["status"].strip()))
    return trials


def load_session(path: Path | None, cancel=None, progress=lambda _: None) -> SessionData:
    result = SessionData(Path(path).resolve() if path is not None else None)
    if path is None:
        result.warnings.append("No TwoCamera folder selected. FP remains available without video or piezo.")
        return result
    path = Path(path)
    progress("Reading TwoCamera timestamps and traces…")
    checkpoint(cancel)
    summary_data: dict | None = None
    summary_path = path / "recording_summary.json"
    if summary_path.is_file():
        try:
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            dur = _optional_float(summary_data.get("duration_s"))
            if dur is not None and dur > 0:
                result.duration_s = dur
            align_meta = summary_data.get("clock_alignment")
            if isinstance(align_meta, dict) and align_meta.get("warning"):
                result.warnings.append(str(align_meta["warning"]))
        except (OSError, ValueError, TypeError):
            summary_data = None

    do3_path = path / "DO3Pulses.csv"
    do3_cols = _csv_columns(do3_path)
    result.do3_is_pure_markers = _detect_do3_marker_mode(do3_path, summary_data)
    loaded_do3 = False
    if "rising_harp_elapsed_s" in do3_cols:
        try:
            harp_rises = numeric_csv(do3_path, ("rising_harp_elapsed_s",))[:, 0]
            if len(harp_rises):
                result.do3_host = harp_rises
                result.clock_domain = "harp"
                loaded_do3 = True
        except (OSError, ValueError, StopIteration):
            loaded_do3 = False
    if not loaded_do3:
        try:
            result.do3_host = numeric_csv(do3_path, ("rising_host_elapsed_s",))[:, 0]
            result.clock_domain = "host"
        except (OSError, ValueError, StopIteration) as exc:
            result.warnings.append(f"DO3 alignment log unavailable: {exc}")

    use_harp = result.clock_domain == "harp"
    p0_path = path / "P0Pulses.csv"
    result.p0_log_present = p0_path.exists()
    if result.p0_log_present:
        loaded_p0 = False
        if use_harp and "rising_harp_elapsed_s" in _csv_columns(p0_path):
            try:
                p0_harp = numeric_csv(p0_path, ("rising_harp_elapsed_s",))[:, 0]
                if len(p0_harp):
                    result.p0_host = p0_harp
                    loaded_p0 = True
            except (OSError, ValueError, StopIteration):
                loaded_p0 = False
        if not loaded_p0:
            try:
                result.p0_host = numeric_csv(p0_path, ("rising_host_elapsed_s",))[:, 0]
            except (OSError, ValueError, StopIteration) as exc:
                result.warnings.append(f"P0 reward log unavailable: {exc}")

    trials_path = path / "Trials.csv"
    if trials_path.is_file():
        try:
            result.sound_trials = read_sound_trials(trials_path, cancel, use_harp=use_harp)
        except (OSError, ValueError, csv.Error) as exc:
            result.warnings.append(f"Sound trials unavailable: {exc}")
    if (path / "ResponseStat.csv").is_file():
        try:
            result.gonogo_trials = read_gonogo_trials(path, cancel, use_harp=use_harp)
        except (OSError, ValueError, csv.Error) as exc:
            result.warnings.append(f"Go/NoGo trials unavailable: {exc}")
    if (path / "GoTone_StateTransitions.csv").is_file():
        try:
            result.manual_reward_host = read_manual_rewards(path, cancel, use_harp=use_harp)
        except (OSError, ValueError, csv.Error) as exc:
            result.warnings.append(f"Manual reward timestamps unavailable: {exc}")
    if len(result.do3_host):
        pair_cols = (
            ("rising_harp_elapsed_s", "falling_harp_elapsed_s")
            if use_harp
            else ("rising_host_elapsed_s", "falling_host_elapsed_s")
        )
        try:
            do3 = numeric_csv(do3_path, pair_cols)
            if np.array_equal(do3[:, 0], result.do3_host):
                result.do3_fall_host = do3[:, 1]
        except (OSError, ValueError, StopIteration) as exc:
            if result.sound_trials:
                result.warnings.append(f"DO3 falling times unavailable for sound matching: {exc}")
    checkpoint(cancel)
    try:
        piezo_time, piezo_voltage, dropped = _load_piezo_csv(path / "PiezoTrace.csv")
        result.piezo_time, result.piezo_voltage = piezo_time, piezo_voltage
        if dropped > 0:
            result.warnings.append(f"Piezo: dropped {dropped:,} out-of-order or duplicate timestamp row(s).")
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
        video_ts_path = path / f"VideoTimestamps_cam{channel}.csv"
        vcols = _csv_columns(video_ts_path)
        timestamps = None
        used_video_harp = False
        if use_harp and "harp_elapsed_s" in vcols:
            try:
                candidate_ts = numeric_csv(video_ts_path, ("harp_elapsed_s",))[:, 0]
                if len(candidate_ts):
                    timestamps = candidate_ts
                    used_video_harp = True
            except (OSError, ValueError, StopIteration):
                timestamps = None
        if timestamps is None:
            try:
                timestamps = numeric_csv(video_ts_path, ("host_elapsed_s",))[:, 0]
                if not len(timestamps):
                    raise ValueError("Empty frame timestamp log")
            except (OSError, ValueError, StopIteration) as exc:
                result.warnings.append(f"Camera {channel}: timestamps unavailable ({exc}); video synchronization disabled.")
                continue
        pulse_count = None
        pulse_path = path / f"CameraPulses_cam{channel}.csv"
        if pulse_path.exists():
            try:
                pulse_times = numeric_csv(pulse_path, ("harp_elapsed_s",))[:, 0]
                pulse_count = len(pulse_times)
                if pulse_count != len(timestamps):
                    result.warnings.append(f"Camera {channel}: {len(timestamps):,} frame timestamps vs {pulse_count:,} Harp pulses; using frame timestamps.")
                elif use_harp and not used_video_harp:
                    timestamps = pulse_times
            except (OSError, ValueError, StopIteration) as exc:
                result.warnings.append(f"Camera {channel}: pulse log unreadable ({exc}).")
        result.cameras.append(Camera(channel, videos[0], timestamps, pulse_count))
    return result
