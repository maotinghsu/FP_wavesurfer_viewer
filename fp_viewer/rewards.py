"""Reward-triggered fluorescence and first-lick latency analysis."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .data import RawRecording, SessionData, piezo_samples
from .epochs import (
    BASELINE_DESCRIPTIONS,
    VALID_FP_SIGNALS,
    Average,
    SpontaneousPeakInfo,
    add_trial,
    average,
    collect_session_event_onsets,
    epoch_grid,
    prepare_event_processed,
    scale_average_by_spont,
    sweep_spontaneous_peak_info,
    validate_spont_params,
)
from .processing import Processed, checkpoint
from .sync import Alignment


@dataclass(frozen=True)
class LickQCEdit:
    exclude_lick: bool = False
    exclude_reward: bool = False
    note: str = ""

    def normalized(self) -> "LickQCEdit":
        clean_note = " ".join(self.note.splitlines()).strip()
        return LickQCEdit(bool(self.exclude_lick), bool(self.exclude_reward), clean_note)

    def is_empty(self) -> bool:
        return not self.exclude_lick and not self.exclude_reward and not self.note.strip()


def lick_event_key(group: str, event: dict) -> str:
    if group == "reward_first_lick":
        anchor = event.get("reward_onset_s")
        if anchor is not None:
            return f"{group}|t:{float(anchor):.6f}"
        return f"{group}|n:{event['event']}"
    onset = event.get("onset_s")
    if onset is not None:
        return f"{group}|t:{float(onset):.6f}"
    return f"{group}|n:{event['event']}"

@dataclass(frozen=True)
class RewardParameters:
    source: str = "auto"
    signal: str = "dff"
    pre_s: float = 5.
    post_s: float = 10.
    lick_threshold_v: float = .05
    bin_s: float = .25
    fp_color: str = "red"
    baseline_mode: str = "linear"
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

    def validate(self):
        if self.source not in ("auto", "alignment", "p0", "syringe", "none"):
            raise ValueError("Unknown reward event source")
        if self.signal not in VALID_FP_SIGNALS:
            raise ValueError("Unknown FP signal")
        if self.fp_color not in ("red", "green"):
            raise ValueError("Unknown FP color")
        if self.baseline_mode not in BASELINE_DESCRIPTIONS:
            raise ValueError("Unknown baseline mode")
        if not np.all(np.isfinite([self.pre_s, self.post_s, self.lick_threshold_v, self.bin_s])):
            raise ValueError("Reward analysis parameters must be finite")
        if not (0 < self.pre_s <= 3600 and 0 < self.post_s <= 3600):
            raise ValueError("Reward windows must be positive and no longer than 3600 seconds")
        if not 0 < self.bin_s <= self.post_s or self.post_s / self.bin_s > 10000:
            raise ValueError("Histogram bin width must be positive, no longer than the response window, and produce at most 10,000 bins")
        validate_spont_params(self.spont_min_height_pct, self.spont_top_pct, self.spont_min_distance_s)


@dataclass
class RewardAnalysis:
    params: RewardParameters
    source_label: str
    message: str
    time_s: np.ndarray
    dff: Average
    z: Average | None
    trials: list[dict]
    bin_edges_s: np.ndarray
    lick_counts: np.ndarray
    first_lick_times_s: dict[int, float] = field(default_factory=dict)
    sweep_bleach_detrend: bool = False
    baseline_method: str = ""
    spont: Average | None = None
    spont_info: SpontaneousPeakInfo | None = None

    @property
    def display(self):
        if self.params.signal == "z" and self.z is not None:
            return self.z
        if self.params.signal == "spont_peak" and self.spont is not None:
            return self.spont
        return self.dff

    def metadata(self):
        return {"parameters": asdict(self.params),
                "baseline_method": self.baseline_method or BASELINE_DESCRIPTIONS[self.params.baseline_mode],
                "sweep_bleach_detrend": bool(self.sweep_bleach_detrend),
                "source": self.source_label,
                "message": self.message, "trials": self.trials,
                "included_fp_trials": self.dff.numbers,
                "included_z_trials": self.z.numbers if self.z is not None else None,
                "included_spont_trials": self.spont.numbers if self.spont is not None else None,
                "spontaneous_peak_norm": self.spont_info.metadata() if self.spont_info is not None else None,
                "qc_excluded_trials": [t["trial"] for t in self.trials if t.get("qc_excluded")],
                "qc_notes_count": sum(1 for t in self.trials if t.get("qc_note")),
                "zscore": "Optional; each corrected trial uses its own pre-event mean and sample SD (ddof=1)",
                "lick_rule": "First native piezo sample >= threshold at/after reward, before the next reward and within the post window; no interpolation",
                "histogram_unit": "Trial count; at most one first lick per reward",
                "sem": "Sample SD across included trials divided by sqrt(n); unavailable for n < 2"}


def _has_periodic_do3_spacing(session) -> bool:
    if not getattr(session, "do3_is_pure_markers", False):
        return False
    rises = getattr(session, "do3_host", ())
    if len(rises) < 3:
        return True
    diffs = np.diff(np.asarray(rises, dtype=float))
    return float(np.ptp(diffs)) <= 0.05


def reward_onsets(raw: RawRecording, session: SessionData, alignment: Alignment,
                  params: RewardParameters) -> tuple[np.ndarray, str, str]:
    if params.source == "none":
        return np.empty(0), "No rewards (confirmed for this sweep)", ""
    if params.source == "alignment":
        return raw.alignment_rises.copy(), "Alignment-channel rising edges (selected as rewards)", ""
    if params.source == "syringe":
        return raw.syringe_intervals[:, 0].copy(), "Syringe-channel rising edges", ""
    if not len(session.p0_host):
        message = ("P0 log contains no usable reward events." if session.p0_log_present else
                   "No P0 reward log found. Select Alignment pulses only if those pulses represent reward delivery.")
        return np.empty(0), "P0 rewards", message
    if not alignment.usable:
        return np.empty(0), "P0 rewards", "Session timing is unresolved. Resolve timing, or explicitly select measured alignment-channel reward pulses."
    # Prefer measured NI edges when the P0 command also generated a DO3 edge
    # (legacy mirrored mode; skipped when DO3 is strictly pure periodic markers).
    if not _has_periodic_do3_spacing(session) and alignment.status == "automatic" and alignment.matched > 0:
        ws_slice = raw.alignment_rises[alignment.first_ws_index : alignment.first_ws_index + alignment.matched]
        do3_slice = session.do3_host[alignment.first_host_index : alignment.first_host_index + alignment.matched]
        if len(ws_slice) == alignment.matched and len(do3_slice) == alignment.matched:
            indexes = np.searchsorted(do3_slice, session.p0_host)
            indexes = np.clip(indexes, 0, max(0, len(do3_slice) - 1))
            previous = np.maximum(0, indexes - 1)
            indexes = np.where(np.abs(do3_slice[previous] - session.p0_host) <
                               np.abs(do3_slice[indexes] - session.p0_host), previous, indexes)
            if len(np.unique(indexes)) == len(indexes) and np.all(np.abs(do3_slice[indexes] - session.p0_host) <= .002):
                return ws_slice[indexes].copy(), "P0 rewards mirrored on the alignment channel (NI edges)", ""
    if session.clock_domain == "harp":
        return alignment.to_ws(session.p0_host), "P0 rewards aligned via B1 Harp clock", ""
    return alignment.to_ws(session.p0_host), "P0 rewards mapped from host timestamps", "Reward times use the session clock fit; direct mirrored NI edges were not identified."


def _first_lick(times, volts, onset, end, threshold, next_reward, gap_starts, gap_ends, tolerance):
    if not len(times):
        return None, "unavailable"
    # Exclude the next reward boundary so one observed lick cannot serve two rewards.
    stop = min(end, next_reward)
    a = np.searchsorted(times, onset, side="left")
    b = np.searchsorted(times, stop, side="left" if next_reward <= end else "right")
    candidates = np.flatnonzero(np.isfinite(volts[a:b]) & (volts[a:b] >= threshold))
    hit = float(times[a + candidates[0]]) if len(candidates) else None
    observed_end = hit if hit is not None else stop
    if times[0] > onset + tolerance or times[-1] < observed_end - tolerance:
        return None, "incomplete_coverage"
    if np.any((gap_starts < observed_end) & (gap_ends > onset)):
        return None, "piezo_gap"
    examined = volts[a:(a + candidates[0] + 1) if hit is not None else b]
    if not len(examined) or not np.all(np.isfinite(examined)):
        return None, "invalid_piezo"
    if hit is not None:
        return hit, "detected"
    return None, "no_lick_before_next_reward" if next_reward < end else "no_lick"


def piezo_intervals(times):
    intervals = np.diff(times)
    dt = float(np.median(intervals)) if len(intervals) else .001
    return intervals, dt, max(.01, 5 * dt)


def analyze_rewards(raw: RawRecording, session: SessionData, processed: Processed,
                    alignment: Alignment, params: RewardParameters,
                    cancel=None, progress=lambda _: None) -> RewardAnalysis:
    params.validate()
    checkpoint(cancel)
    aligned_fp, eff_mode, baseline_desc, used_bleach = prepare_event_processed(processed, params.baseline_mode)
    onsets, source_label, message = reward_onsets(raw, session, alignment, params)
    onsets = np.sort(np.asarray(onsets, dtype=float))
    relative = epoch_grid(params.pre_s, params.post_s, aligned_fp.output_hz,
                          len(onsets) * (2 if params.signal == "z" else 1), "Reward")
    piezo_time, piezo_voltage = piezo_samples(raw, session, alignment)
    intervals, dt, gap_limit = piezo_intervals(piezo_time)
    gaps = np.flatnonzero(intervals > gap_limit)
    gap_starts, gap_ends = piezo_time[gaps], piezo_time[gaps + 1]
    trials, dff = [], ([], [])
    z = ([], []) if params.signal == "z" else None
    first_lick_times = {}
    for number, onset in enumerate(onsets, 1):
        checkpoint(cancel)
        progress(f"Analyzing reward {number} / {len(onsets)}…")
        row = {"trial": number, "onset_s": float(onset), "first_lick_latency_s": None}
        add_trial(aligned_fp, relative, params.pre_s, params.post_s, raw.duration, row, number, dff, z,
                  eff_mode)
        next_reward = onsets[number] if number < len(onsets) else np.inf
        hit, status = _first_lick(piezo_time, piezo_voltage, onset,
                                 onset + params.post_s, params.lick_threshold_v, next_reward,
                                 gap_starts, gap_ends, 1.5 * dt)
        row["lick_status"] = status
        row["auto_fp_status"] = row["fp_status"]
        row["auto_lick_status"] = status
        if "z_status" in row:
            row["auto_z_status"] = row["z_status"]
        row["qc_excluded"] = False
        row["qc_note"] = ""
        if hit is not None:
            first_lick_times[number] = hit
            row["first_lick_latency_s"] = float(hit - onset)
        trials.append(row)
    edges = np.arange(0, params.post_s, params.bin_s)
    edges = np.append(edges, params.post_s)
    latencies = [t["first_lick_latency_s"] for t in trials if t["lick_status"] == "detected"]
    counts, _ = np.histogram(latencies, bins=edges)
    dff_avg = average(*dff, len(relative))
    z_avg = average(*z, len(relative)) if z is not None else None
    spont_info: SpontaneousPeakInfo | None = None
    spont_avg: Average | None = None
    if params.signal == "spont_peak":
        ext_events = np.unique(np.concatenate((collect_session_event_onsets(raw, session, alignment), onsets)))
        spont_info = sweep_spontaneous_peak_info(
            processed,
            raw.duration,
            min_height_pct=params.spont_min_height_pct,
            top_pct=params.spont_top_pct,
            min_distance_s=params.spont_min_distance_s,
            event_onsets_s=ext_events,
            cancel=cancel,
        )
        spont_avg = scale_average_by_spont(dff_avg, spont_info)
        if spont_info.warnings:
            extra = " ".join(spont_info.warnings)
            message = f"{message} {extra}".strip() if message else extra
    return RewardAnalysis(params, source_label, message, relative, dff_avg, z_avg,
                          trials, edges, counts, first_lick_times,
                          sweep_bleach_detrend=used_bleach, baseline_method=baseline_desc,
                          spont=spont_avg, spont_info=spont_info)


def apply_reward_qc(base: RewardAnalysis, annotations: dict[str, LickQCEdit] | None) -> RewardAnalysis:
    """Return a copy of `base` filtered by reward-level QC exclusions without mutating `base`."""
    notes = annotations or {}
    dff_map = {num: trace for num, trace in zip(base.dff.numbers, base.dff.trials)}
    z_map = {num: trace for num, trace in zip(base.z.numbers, base.z.trials)} if base.z is not None else {}
    size = len(base.time_s)

    filtered_trials: list[dict] = []
    dff_nums, dff_traces = [], []
    z_nums, z_traces = [], []
    latencies: list[float] = []

    for row in base.trials:
        copy_row = dict(row)
        auto_fp = copy_row.get("auto_fp_status", copy_row["fp_status"])
        auto_lick = copy_row.get("auto_lick_status", copy_row["lick_status"])
        copy_row["auto_fp_status"] = auto_fp
        copy_row["auto_lick_status"] = auto_lick
        has_z = "auto_z_status" in copy_row or "z_status" in copy_row
        auto_z = copy_row.get("auto_z_status", copy_row.get("z_status"))
        if has_z:
            copy_row["auto_z_status"] = auto_z

        key = lick_event_key("reward_first_lick", {"reward_onset_s": copy_row["onset_s"], "event": copy_row["trial"]})
        edit = notes.get(key)
        clean_note = edit.normalized().note if edit is not None else ""
        excluded = bool(edit and edit.exclude_reward)
        copy_row["qc_note"] = clean_note
        copy_row["qc_excluded"] = excluded

        if excluded:
            copy_row["fp_status"] = "qc_excluded" if auto_fp == "included" else auto_fp
            if has_z:
                copy_row["z_status"] = "qc_excluded" if auto_z == "included" else auto_z
            copy_row["lick_status"] = "qc_excluded" if auto_lick == "detected" else auto_lick
        else:
            copy_row["fp_status"] = auto_fp
            if has_z:
                copy_row["z_status"] = auto_z
            copy_row["lick_status"] = auto_lick

        num = copy_row["trial"]
        if copy_row["fp_status"] == "included" and num in dff_map:
            dff_nums.append(num)
            dff_traces.append(dff_map[num])
        if base.z is not None and copy_row.get("z_status") == "included" and num in z_map:
            z_nums.append(num)
            z_traces.append(z_map[num])
        if copy_row["lick_status"] == "detected" and copy_row["first_lick_latency_s"] is not None:
            latencies.append(copy_row["first_lick_latency_s"])
        filtered_trials.append(copy_row)

    counts, _ = np.histogram(latencies, bins=base.bin_edges_s)
    new_dff = average(dff_nums, dff_traces, size)
    return replace(
        base,
        dff=new_dff,
        z=average(z_nums, z_traces, size) if base.z is not None else None,
        spont=scale_average_by_spont(new_dff, base.spont_info) if base.spont is not None else None,
        trials=filtered_trials,
        lick_counts=counts,
        first_lick_times_s=dict(base.first_lick_times_s),
    )
