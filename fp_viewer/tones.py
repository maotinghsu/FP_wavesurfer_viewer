"""Sound-onset fluorescence averages grouped by the recorded sound ID."""
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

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
from .processing import checkpoint


TONE_GROUPS = ((10, "5.6 kHz", "#2876b7"), (11, "11 kHz", "#b25630"))
TONE_DURATION_S = 5.
DO3_MATCH_S = .02  # Separate Sound Card and DO3 commands bracket the same playback.


@dataclass(frozen=True)
class ToneParameters:
    pre_s: float = 5.
    post_s: float = 10.
    fp_color: str = "red"
    baseline_mode: str = "linear"
    signal: str = "dff"
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

    def validate(self):
        if not (0 < self.pre_s <= 3600 and 0 < self.post_s <= 3600):
            raise ValueError("Tone windows must be positive and no longer than 3600 seconds")
        if self.fp_color not in ("red", "green"):
            raise ValueError("Unknown FP color")
        if self.baseline_mode not in BASELINE_DESCRIPTIONS:
            raise ValueError("Unknown baseline mode")
        if self.signal not in VALID_FP_SIGNALS:
            raise ValueError("Unknown FP signal")
        validate_spont_params(self.spont_min_height_pct, self.spont_top_pct, self.spont_min_distance_s)


@dataclass
class ToneAnalysis:
    params: ToneParameters
    time_s: np.ndarray
    groups: dict[int, Average]
    trials: list[dict]
    message: str
    z_groups: dict[int, Average] | None = None
    sweep_bleach_detrend: bool = False
    baseline_method: str = ""
    spont_groups: dict[int, Average] | None = None
    spont_info: SpontaneousPeakInfo | None = None

    @property
    def display_groups(self) -> dict[int, Average]:
        if self.params.signal == "z" and self.z_groups is not None:
            return self.z_groups
        if self.params.signal == "spont_peak" and self.spont_groups is not None:
            return self.spont_groups
        return self.groups

    def metadata(self):
        return {"parameters": asdict(self.params),
                "baseline_method": self.baseline_method or BASELINE_DESCRIPTIONS[self.params.baseline_mode],
                "sweep_bleach_detrend": bool(self.sweep_bleach_detrend),
                "source": "Trials.csv sound playback timestamps and IDs",
                "nominal_duration_s": TONE_DURATION_S, "do3_match_tolerance_s": DO3_MATCH_S,
                "zscore": "Optional; each corrected trial uses its own pre-tone mean and sample SD (ddof=1)",
                "spontaneous_peak_norm": self.spont_info.metadata() if self.spont_info is not None else None,
                "sem": "Sample SD across included trials divided by sqrt(n); unavailable for n < 2",
                "groups": {sid: {"frequency": label,
                                 "included_trials": self.groups[sid].numbers,
                                 "included_z_trials": self.z_groups[sid].numbers if self.z_groups is not None else None,
                                 "included_spont_trials": self.spont_groups[sid].numbers if self.spont_groups is not None else None}
                           for sid, label, _ in TONE_GROUPS},
                "message": self.message, "trials": self.trials}


def mirrored_edges(trials, session, raw, alignment, cancel):
    """Identify unique DO3 windows before using the measured WaveSurfer rise."""
    rises, falls = session.do3_host, session.do3_fall_host
    if getattr(session, "do3_is_pure_markers", False):
        if len(rises) < 3 or float(np.ptp(np.diff(np.asarray(rises, dtype=float)))) <= 0.05:
            return {}
    if alignment.status != "automatic" or alignment.matched <= 0 or not len(rises) or len(rises) != len(falls):
        return {}
    ws_matched = raw.alignment_rises[alignment.first_ws_index : alignment.first_ws_index + alignment.matched]
    first = alignment.first_host_index
    matched = slice(first, first + alignment.matched)
    rises, falls = rises[matched], falls[matched]
    if len(ws_matched) != alignment.matched or len(rises) != alignment.matched:
        return {}
    matches = {}
    for trial in trials:
        checkpoint(cancel)
        start, stop = trial.start_host_s, trial.stop_host_s
        if start is None or stop is None or stop <= start:
            continue
        a, b = np.searchsorted(rises, [start - DO3_MATCH_S, start + DO3_MATCH_S])
        candidates = np.flatnonzero(np.abs(falls[a:b] - stop) <= DO3_MATCH_S)
        if len(candidates) == 1:
            matches[trial.number] = a + candidates[0]
    counts = Counter(matches.values())
    return {number: float(ws_matched[index]) for number, index in matches.items() if counts[index] == 1}


def analyze_tones(raw, session, processed, alignment, params, cancel=None, progress=lambda _: None):
    params.validate()
    progress("Calculating tone-aligned FP by sound ID…")
    aligned_fp, eff_mode, baseline_desc, used_bleach = prepare_event_processed(processed, params.baseline_mode)
    labels = {sid: label for sid, label, _ in TONE_GROUPS}
    trials = [trial for trial in session.sound_trials if trial.sound_id in labels]
    edges = mirrored_edges(session.sound_trials, session, raw, alignment, cancel)
    relative = epoch_grid(params.pre_s, params.post_s, aligned_fp.output_hz,
                          len(trials) * (2 if params.signal == "z" else 1), "Tone")
    metrics = {sid: ([], []) for sid in labels}
    z_metrics = {sid: ([], []) for sid in labels} if params.signal == "z" else None
    rows = []
    for trial in trials:
        checkpoint(cancel)
        sid, start, stop = trial.sound_id, trial.start_host_s, trial.stop_host_s
        row = {"trial": trial.number, "sound_id": sid, "frequency": labels[sid], "trial_status": trial.status,
               "sound_start_host_s": start, "sound_stop_host_s": stop, "onset_s": None, "timing_source": None}
        rows.append(row)
        if trial.status != "completed" and not trial.status.startswith("completed_"):
            row["fp_status"] = "trial_not_completed"
        elif start is None or stop is None or stop <= start:
            row["fp_status"] = "invalid_sound_timestamps"
        elif not alignment.usable:
            row["fp_status"] = "unresolved_timing"
        else:
            if trial.number in edges:
                row.update(onset_s=edges[trial.number], timing_source="wavesurfer_do3_rise")
            else:
                row.update(onset_s=float(alignment.to_ws(start)), timing_source="mapped_sound_start")
            if 0 <= row["onset_s"] < raw.duration:
                add_trial(aligned_fp, relative, params.pre_s, params.post_s, raw.duration,
                          row, trial.number, metrics[sid],
                          z_metrics[sid] if z_metrics is not None else None, eff_mode)
            else:
                row["fp_status"] = "outside_selected_sweep"
    groups = {sid: average(*metric, len(relative)) for sid, metric in metrics.items()}
    z_groups = ({sid: average(*metric, len(relative)) for sid, metric in z_metrics.items()}
                if z_metrics is not None else None)
    spont_info: SpontaneousPeakInfo | None = None
    spont_groups: dict[int, Average] | None = None
    if params.signal == "spont_peak":
        ext_events = collect_session_event_onsets(raw, session, alignment)
        spont_info = sweep_spontaneous_peak_info(
            processed,
            raw.duration,
            min_height_pct=params.spont_min_height_pct,
            top_pct=params.spont_top_pct,
            min_distance_s=params.spont_min_distance_s,
            event_onsets_s=ext_events,
            cancel=cancel,
        )
        spont_groups = {sid: scale_average_by_spont(avg, spont_info) for sid, avg in groups.items()}
    sources = {row["timing_source"] for row in rows if row["fp_status"] == "included"}
    if not trials:
        message = "The selected TwoCamera folder has no sound ID 10 or 11 trials in Trials.csv."
    elif not alignment.usable:
        message = "Tone timing unresolved. Check the TwoCamera folder or apply manual timing."
    elif not sources:
        message = "No eligible tone trials in this sweep and window."
    elif sources == {"wavesurfer_do3_rise"}:
        message = "Aligned to recorded DO3 edges."
    elif sources == {"mapped_sound_start"}:
        message = "Aligned to sound start timestamps mapped to WaveSurfer time."
    else:
        message = "Aligned to recorded DO3 edges and mapped sound start timestamps."
    if spont_info is not None and spont_info.warnings:
        message = f"{message} {' '.join(spont_info.warnings)}".strip()
    return ToneAnalysis(params, relative, groups, rows, message, z_groups,
                        sweep_bleach_detrend=used_bleach, baseline_method=baseline_desc,
                        spont_groups=spont_groups, spont_info=spont_info)
