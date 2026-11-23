"""Sound-onset fluorescence averages grouped by the recorded sound ID."""
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from .epochs import BASELINE_DESCRIPTIONS, Average, add_trial, average, epoch_grid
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

    def validate(self):
        if not (0 < self.pre_s <= 3600 and 0 < self.post_s <= 3600):
            raise ValueError("Tone windows must be positive and no longer than 3600 seconds")
        if self.fp_color not in ("red", "green"):
            raise ValueError("Unknown FP color")
        if self.baseline_mode not in BASELINE_DESCRIPTIONS:
            raise ValueError("Unknown baseline mode")


@dataclass
class ToneAnalysis:
    params: ToneParameters
    time_s: np.ndarray
    groups: dict[int, Average]
    trials: list[dict]
    message: str

    def metadata(self):
        return {"parameters": asdict(self.params), "baseline_method": BASELINE_DESCRIPTIONS[self.params.baseline_mode],
                "source": "Trials.csv sound playback timestamps and IDs",
                "nominal_duration_s": TONE_DURATION_S, "do3_match_tolerance_s": DO3_MATCH_S,
                "groups": {sid: {"frequency": label, "included_trials": self.groups[sid].numbers}
                           for sid, label, _ in TONE_GROUPS},
                "message": self.message, "trials": self.trials}


def mirrored_edges(trials, session, raw, alignment, cancel):
    """Identify unique DO3 windows before using the measured WaveSurfer rise."""
    rises, falls = session.do3_host, session.do3_fall_host
    if alignment.status != "automatic" or not len(rises) or len(rises) != len(falls):
        return {}
    if alignment.matched != len(raw.alignment_rises):
        return {}
    first = alignment.first_host_index
    matched = slice(first, first + alignment.matched)
    rises, falls = rises[matched], falls[matched]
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
    return {number: float(raw.alignment_rises[index]) for number, index in matches.items() if counts[index] == 1}


def analyze_tones(raw, session, processed, alignment, params, cancel=None, progress=lambda _: None):
    params.validate()
    progress("Calculating tone-aligned FP by sound ID…")
    labels = {sid: label for sid, label, _ in TONE_GROUPS}
    trials = [trial for trial in session.sound_trials if trial.sound_id in labels]
    edges = mirrored_edges(session.sound_trials, session, raw, alignment, cancel)
    relative = epoch_grid(params.pre_s, params.post_s, processed.output_hz, len(trials), "Tone")
    metrics = {sid: ([], []) for sid in labels}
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
                add_trial(processed, relative, params.pre_s, params.post_s, raw.duration,
                          row, trial.number, metrics[sid], None, params.baseline_mode)
            else:
                row["fp_status"] = "outside_selected_sweep"
    groups = {sid: average(*metric, len(relative)) for sid, metric in metrics.items()}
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
    return ToneAnalysis(params, relative, groups, rows, message)
