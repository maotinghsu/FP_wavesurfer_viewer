"""FP epochs centered on reward first licks and voluntary lick bout onsets."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .data import RawRecording, SessionData, piezo_samples
from .epochs import BASELINE_DESCRIPTIONS, Average, add_trial, average, epoch_grid
from .processing import Processed, checkpoint
from .rewards import RewardAnalysis, RewardParameters, piezo_intervals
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

    def validate(self):
        if not all(.01 <= duration <= 3600 for duration in (self.pre_s, self.post_s, self.quiet_s)):
            raise ValueError("Lick windows and quiet duration must be between 0.01 and 3600 seconds")


@dataclass
class LickGroup:
    events: list[dict]
    dff: Average
    z: Average | None
    message: str

    @property
    def display(self):
        return self.z if self.z is not None else self.dff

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

    def metadata(self):
        return {
            "parameters": asdict(self.params),
            "baseline_method": BASELINE_DESCRIPTIONS[self.reward_params.baseline_mode],
            "fp_signal": self.reward_params.signal,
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
            "sem": "Sample SD across included events divided by sqrt(n); unavailable for n < 2",
            "groups": {key: {"detected": group.detected, "included_events": group.dff.numbers,
                             "included_z_events": group.z.numbers if group.z is not None else None,
                             "message": group.message, "events": group.events} for key, group in self.groups.items()},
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
    }


def analyze_licks(raw: RawRecording, session: SessionData, processed: Processed, alignment: Alignment,
                  reward: RewardAnalysis, params: LickParameters,
                  cancel=None, progress=lambda _: None) -> LickAnalysis:
    checkpoint(cancel)
    params.validate()
    rate = processed.output_hz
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
                          candidates * (2 if reward.params.signal == "z" else 1), "Lick")
    first_events = []
    for row in reward.trials:
        onset = reward.first_lick_times_s.get(row["trial"])
        first_events.append(_event(row["trial"], onset, reward_row=row,
                                   status=row["lick_status"] if onset is None else None))
    voluntary_events = [_event(i, float(onset), status="reward_window_overlap" if excluded else None)
                        for i, (onset, excluded) in enumerate(zip(bouts, masked), 1)]
    groups = {}
    for (key, label, _), events, message in zip(LICK_GROUPS, (first_events, voluntary_events),
                                                 (first_message, voluntary_message)):
        dff = ([], [])
        z = ([], []) if reward.params.signal == "z" else None
        for index, event in enumerate(events):
            checkpoint(cancel)
            if event["fp_status"] is not None:
                continue
            if index % 100 == 0:
                progress(f"Analyzing {label.lower()} {index + 1} / {len(events)}…")
            add_trial(processed, relative, params.pre_s, params.post_s, raw.duration,
                      event, event["event"], dff, z, reward.params.baseline_mode)
        groups[key] = LickGroup(events, average(*dff, len(relative)),
                               average(*z, len(relative)) if z is not None else None, message)
    checkpoint(cancel)
    timing = "native WaveSurfer piezo" if raw.piezo_voltage is not None else alignment.status
    return LickAnalysis(params, reward.params, reward.source_label, timing, mask, relative, groups)
