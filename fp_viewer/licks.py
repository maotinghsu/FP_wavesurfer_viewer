"""FP epochs centered on reward first licks and voluntary lick bout onsets."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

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
from .rewards import LickQCEdit, RewardAnalysis, RewardParameters, lick_event_key, piezo_intervals
from .sync import Alignment

LICK_GROUPS = (
    ("reward_first_lick", "First lick after reward", "#147e88"),
    ("voluntary_bout", "Voluntary bout onset", "#76559a"),
)
TIME_EPSILON_S = 1e-9


@dataclass(frozen=True)
class LickParameters:
    pre_s: float = 1.
    post_s: float = 5.
    quiet_s: float = 1.
    signal: str = "dff"
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

    def validate(self):
        if not all(.01 <= duration <= 3600 for duration in (self.pre_s, self.post_s, self.quiet_s)):
            raise ValueError("Lick windows and quiet duration must be between 0.01 and 3600 seconds")
        if self.signal not in VALID_FP_SIGNALS:
            raise ValueError("Unknown FP signal")
        validate_spont_params(self.spont_min_height_pct, self.spont_top_pct, self.spont_min_distance_s)


@dataclass
class LickGroup:
    events: list[dict]
    dff: Average
    z: Average | None
    message: str
    spont: Average | None = None

    @property
    def display(self):
        if self.z is not None:
            return self.z
        if self.spont is not None:
            return self.spont
        return self.dff

    @property
    def detected(self):
        return sum(row["onset_s"] is not None for row in self.events)


@dataclass
class LickAnalysis:
    params: LickParameters
    reward_params: RewardParameters
    reward_source: str
    timing_source: str
    reward_mask_s: list[list[float]]
    time_s: np.ndarray
    groups: dict[str, LickGroup]
    sweep_bleach_detrend: bool = False
    baseline_method: str = ""
    spont_info: SpontaneousPeakInfo | None = None

    def metadata(self):
        return {
            "parameters": asdict(self.params),
            "baseline_method": self.baseline_method or BASELINE_DESCRIPTIONS[self.reward_params.baseline_mode],
            "sweep_bleach_detrend": bool(self.sweep_bleach_detrend),
            "fp_signal": self.params.signal,
            "fp_color": self.reward_params.fp_color,
            "piezo_threshold_v": self.reward_params.lick_threshold_v,
            "timing_source": ("Native WaveSurfer piezo samples on the acquisition clock" if self.timing_source == "native WaveSurfer piezo"
                              else f"Native saved Harp piezo samples mapped to WaveSurfer ({self.timing_source})"),
            "reward_source": self.reward_source,
            "reward_source_mode": self.reward_params.source,
            "reward_window_s": [-self.reward_params.pre_s, self.reward_params.post_s],
            "reward_mask_s": self.reward_mask_s,
            "reward_mask_rule": "Closed reward intervals; exclude any voluntary FP epoch touching the mask "
                                "within the requested window or rounded FP sample endpoints",
            "first_lick_rule": "Reuse the exact first qualifying native sample from reward analysis",
            "bout_rule": "Upward crossing after continuous below-threshold samples for the quiet duration; "
                         "gaps greater than max(10 ms, 5 median sample intervals), invalid samples, "
                         "and sweep boundaries reset quiet history",
            "zscore": "Optional; each corrected event uses its own pre-lick mean and sample SD (ddof=1)",
            "spontaneous_peak_norm": self.spont_info.metadata() if self.spont_info is not None else None,
            "sem": "Sample SD across included events divided by sqrt(n); unavailable for n < 2",
            "groups": {key: {"detected": group.detected, "included_events": group.dff.numbers,
                             "included_z_events": group.z.numbers if group.z is not None else None,
                             "included_spont_events": group.spont.numbers if group.spont is not None else None,
                             "qc_excluded_events": [e["event"] for e in group.events if e.get("qc_excluded")],
                             "message": group.message, "events": group.events} for key, group in self.groups.items()},
            "qc_notes_count": sum(1 for group in self.groups.values() for e in group.events if e.get("qc_note")),
        }


def _bout_onsets(times, voltage, gap_limit, threshold, quiet_s):
    contiguous = np.diff(times) <= gap_limit
    below = np.isfinite(voltage) & (voltage < threshold)
    starts = np.flatnonzero(below & np.r_[True, ~below[:-1] | ~contiguous])
    rises = np.flatnonzero(below[:-1] & np.isfinite(voltage[1:]) & (voltage[1:] >= threshold) & contiguous) + 1
    quiet_start = starts[np.searchsorted(starts, rises, side="right") - 1]
    return times[rises[times[rises] - times[quiet_start] >= quiet_s - TIME_EPSILON_S]]


def _reward_mask(reward):
    mask = []
    for row in reward.trials:
        start = row["onset_s"] - reward.params.pre_s
        end = row["onset_s"] + reward.params.post_s
        if mask and start <= mask[-1][1] + TIME_EPSILON_S:
            mask[-1][1] = end
        else:
            mask.append([start, end])
    return mask


def _epoch_touches_mask(onsets, before, after, mask):
    if not mask:
        return np.zeros(len(onsets), dtype=bool)
    starts, ends = np.asarray(mask).T
    # Small slack keeps mathematically equal endpoints closed after float arithmetic.
    indices = np.searchsorted(ends, onsets - before - TIME_EPSILON_S)
    next_starts = np.r_[starts, np.inf][indices]
    return next_starts <= onsets + after + TIME_EPSILON_S


def _event(number, onset, *, reward_row=None, status=None):
    return {
        "event": number, "onset_s": onset,
        "reward_trial": reward_row["trial"] if reward_row else None,
        "reward_onset_s": reward_row["onset_s"] if reward_row else None,
        "first_lick_latency_s": reward_row["first_lick_latency_s"] if reward_row else None,
        "fp_status": status,
        "auto_fp_status": status,
        "qc_excluded": False,
        "qc_note": "",
    }


def analyze_licks(raw: RawRecording, session: SessionData, processed: Processed, alignment: Alignment,
                  reward: RewardAnalysis, params: LickParameters,
                  cancel=None, progress=lambda _: None) -> LickAnalysis:
    checkpoint(cancel)
    params.validate()
    aligned_fp, eff_mode, baseline_desc, used_bleach = prepare_event_processed(processed, reward.params.baseline_mode)
    rate = aligned_fp.output_hz
    progress("Finding lick bout onsets…")
    mask = _reward_mask(reward)
    times, all_voltage = piezo_samples(raw, session, alignment)
    start, stop = np.searchsorted(times, [0., raw.duration])
    voltage = all_voltage[start:stop]
    first_message = voluntary_message = ""
    bouts = np.empty(0)
    if not alignment.usable and raw.piezo_voltage is None:
        first_message = voluntary_message = "Piezo timing is unresolved. Apply usable timing to analyze licks."
    elif not np.any(np.isfinite(voltage)):
        first_message = voluntary_message = "No usable piezo samples in this sweep."
    else:
        if not reward.trials:
            first_message = reward.message or "No reward events for the selected source."
        elif not reward.first_lick_times_s:
            first_message = "No first licks detected. See the reward tab for piezo coverage and no-lick counts."
        if not mask and reward.params.source != "none":
            voluntary_message = "Reward times unavailable. Resolve the reward source or choose No rewards (this sweep)."
        elif len(voltage) < 2:
            voluntary_message = "Too few piezo samples in this sweep to identify bout onsets."
        else:
            _, _, gap_limit = piezo_intervals(times)
            bouts = _bout_onsets(times[start:stop], voltage, gap_limit, reward.params.lick_threshold_v, params.quiet_s)
        if not voluntary_message and not len(bouts):
            voluntary_message = "No voluntary bout onsets detected in the observed piezo samples."
    checkpoint(cancel)

    masked = _epoch_touches_mask(bouts, params.pre_s, params.post_s, mask)
    candidates = len(reward.first_lick_times_s) + np.count_nonzero(~masked)
    relative = epoch_grid(params.pre_s, params.post_s, rate,
                          candidates * (2 if params.signal == "z" else 1), "Lick")
    first_events = []
    for row in reward.trials:
        onset = reward.first_lick_times_s.get(row["trial"])
        first_events.append(_event(row["trial"], onset, reward_row=row,
                                   status=row["lick_status"] if onset is None else None))
    voluntary_events = [_event(i, float(onset), status="reward_window_overlap" if excluded else None)
                        for i, (onset, excluded) in enumerate(zip(bouts, masked), 1)]
    spont_info: SpontaneousPeakInfo | None = None
    if params.signal == "spont_peak":
        rw_onsets = np.asarray([row["onset_s"] for row in reward.trials if row.get("onset_s") is not None], dtype=float)
        ext_events = np.unique(np.concatenate((collect_session_event_onsets(raw, session, alignment), rw_onsets)))
        spont_info = sweep_spontaneous_peak_info(
            processed,
            raw.duration,
            min_height_pct=params.spont_min_height_pct,
            top_pct=params.spont_top_pct,
            min_distance_s=params.spont_min_distance_s,
            event_onsets_s=ext_events,
            cancel=cancel,
        )
    groups = {}
    for (key, label, _), events, message in zip(LICK_GROUPS, (first_events, voluntary_events),
                                                 (first_message, voluntary_message)):
        dff = ([], [])
        z = ([], []) if params.signal == "z" else None
        for index, event in enumerate(events):
            checkpoint(cancel)
            if event["fp_status"] is not None:
                continue
            if index % 100 == 0:
                progress(f"Analyzing {label.lower()} {index + 1} / {len(events)}…")
            add_trial(aligned_fp, relative, params.pre_s, params.post_s, raw.duration,
                      event, event["event"], dff, z, eff_mode)
            event["auto_fp_status"] = event["fp_status"]
            if "z_status" in event:
                event["auto_z_status"] = event["z_status"]
        dff_avg = average(*dff, len(relative))
        z_avg = average(*z, len(relative)) if z is not None else None
        sp_avg = scale_average_by_spont(dff_avg, spont_info) if params.signal == "spont_peak" else None
        groups[key] = LickGroup(events, dff_avg, z_avg, message, spont=sp_avg)
    checkpoint(cancel)
    timing = "native WaveSurfer piezo" if raw.piezo_voltage is not None else alignment.status
    return LickAnalysis(params, reward.params, reward.source_label, timing, mask, relative, groups,
                        sweep_bleach_detrend=used_bleach, baseline_method=baseline_desc, spont_info=spont_info)


def apply_lick_qc(base: LickAnalysis, annotations: dict[str, LickQCEdit] | None) -> LickAnalysis:
    """Return a copy of `base` filtered by lick-level QC exclusions without mutating `base`."""
    notes = annotations or {}
    size = len(base.time_s)
    new_groups: dict[str, LickGroup] = {}
    for key, group in base.groups.items():
        dff_map = {num: trace for num, trace in zip(group.dff.numbers, group.dff.trials)}
        z_map = {num: trace for num, trace in zip(group.z.numbers, group.z.trials)} if group.z is not None else {}
        events: list[dict] = []
        dff_nums, dff_traces = [], []
        z_nums, z_traces = [], []
        for ev in group.events:
            copy_ev = dict(ev)
            auto_fp = copy_ev.get("auto_fp_status", copy_ev["fp_status"])
            copy_ev["auto_fp_status"] = auto_fp
            has_z = "auto_z_status" in copy_ev or "z_status" in copy_ev
            auto_z = copy_ev.get("auto_z_status", copy_ev.get("z_status"))
            if has_z:
                copy_ev["auto_z_status"] = auto_z

            edit = notes.get(lick_event_key(key, copy_ev))
            clean_note = edit.normalized().note if edit is not None else ""
            excluded = bool(edit and edit.exclude_lick)
            copy_ev["qc_note"] = clean_note
            copy_ev["qc_excluded"] = excluded

            if excluded:
                copy_ev["fp_status"] = "qc_excluded" if auto_fp == "included" else auto_fp
                if has_z:
                    copy_ev["z_status"] = "qc_excluded" if auto_z == "included" else auto_z
            else:
                copy_ev["fp_status"] = auto_fp
                if has_z:
                    copy_ev["z_status"] = auto_z

            num = copy_ev["event"]
            if copy_ev["fp_status"] == "included" and num in dff_map:
                dff_nums.append(num)
                dff_traces.append(dff_map[num])
            if group.z is not None and copy_ev.get("z_status") == "included" and num in z_map:
                z_nums.append(num)
                z_traces.append(z_map[num])
            events.append(copy_ev)

        new_dff = average(dff_nums, dff_traces, size)
        new_groups[key] = LickGroup(
            events,
            new_dff,
            average(z_nums, z_traces, size) if group.z is not None else None,
            group.message,
            spont=scale_average_by_spont(new_dff, base.spont_info) if group.spont is not None else None,
        )
    return replace(base, groups=new_groups)
