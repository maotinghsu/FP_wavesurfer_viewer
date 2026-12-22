"""Go/NoGo behavioral category, reward delivery, and voluntary licking FP alignment."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.stats import norm

from .data import GoNoGoTrial, RawRecording, SessionData, piezo_samples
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
from .licks import TIME_EPSILON_S, _bout_onsets, _epoch_touches_mask
from .processing import Processed, checkpoint
from .rewards import RewardParameters, _first_lick, piezo_intervals, reward_onsets
from .sync import Alignment

GONOGO_CATEGORIES = (
    ("Hit", "Hit", "#2e8b57"),
    ("Miss", "Miss", "#d17a20"),
    ("FalseAlarm", "False Alarm", "#ad4057"),
    ("CorrectRejection", "Correct Rejection", "#2876b7"),
    ("RewardDelivery", "Reward Delivery", "#147e88"),
    ("RandomReward", "Random Reward", "#c24491"),
    ("VoluntaryLick", "Voluntary Licking", "#76559a"),
)
GONOGO_TRIAL_CATEGORIES = ("Hit", "Miss", "FalseAlarm", "CorrectRejection")
GONOGO_CATEGORY_MAP = {key: (label, color) for key, label, color in GONOGO_CATEGORIES}

GONOGO_LAYOUT_MODES = (
    ("overlay", "Overlay"),
    ("split", "Split panels"),
)


@dataclass(frozen=True)
class GoNoGoParameters:
    pre_s: float = 2.0
    post_s: float = 5.0
    fp_color: str = "red"
    baseline_mode: str = "linear"
    signal: str = "dff"
    lick_threshold_v: float = 0.1
    quiet_s: float = 1.0
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

    def validate(self) -> None:
        if not np.all(np.isfinite([self.pre_s, self.post_s, self.lick_threshold_v, self.quiet_s])):
            raise ValueError("Go/NoGo parameters must be finite.")
        if not (0.01 <= self.pre_s <= 3600.0 and 0.01 <= self.post_s <= 3600.0):
            raise ValueError("Go/NoGo windows must be between 0.01 and 3600 seconds.")
        if not (0.01 <= self.quiet_s <= 3600.0):
            raise ValueError("Voluntary lick quiet duration must be between 0.01 and 3600 seconds.")
        if self.fp_color not in ("red", "green"):
            raise ValueError("Unknown FP color.")
        if self.baseline_mode not in BASELINE_DESCRIPTIONS:
            raise ValueError("Unknown baseline mode.")
        if self.signal not in VALID_FP_SIGNALS:
            raise ValueError("Unknown FP signal.")
        validate_spont_params(self.spont_min_height_pct, self.spont_top_pct, self.spont_min_distance_s)


@dataclass
class GoNoGoGroup:
    key: str
    label: str
    color: str
    events: list[dict]
    dff: Average
    z: Average | None
    message: str
    use_z: bool = False
    spont: Average | None = None
    display_signal: str = ""

    @property
    def display(self) -> Average:
        if self.display_signal == "spont_peak" and self.spont is not None:
            return self.spont
        if (self.use_z or self.display_signal == "z") and self.z is not None:
            return self.z
        return self.dff

    @property
    def detected(self) -> int:
        return sum(
            row.get("onset_s") is not None or row.get("manual_reward_onset_s") is not None
            for row in self.events
        )


@dataclass
class GoNoGoAnalysis:
    params: GoNoGoParameters
    time_s: np.ndarray
    groups: dict[str, GoNoGoGroup]
    trials: list[dict]
    voluntary_events: list[dict]
    task_mask_s: list[list[float]]
    behavior_summary: dict
    message: str
    sweep_bleach_detrend: bool = False
    baseline_method: str = ""
    reward_events: list[dict] = field(default_factory=list)
    reward_source: str = ""
    random_reward_events: list[dict] = field(default_factory=list)
    spont_info: SpontaneousPeakInfo | None = None

    def metadata(self) -> dict:
        return {
            "parameters": asdict(self.params),
            "baseline_method": self.baseline_method or BASELINE_DESCRIPTIONS[self.params.baseline_mode],
            "sweep_bleach_detrend": bool(self.sweep_bleach_detrend),
            "source": "ResponseStat.csv + GoTone_StateTransitions.csv (ManualReward) + Trials.csv + P0/DO3 TTL + PiezoTrace.csv",
            "trial_alignment_rule": "Hit, Miss, FalseAlarm, and CorrectRejection all align strictly to tone onset (t = 0)",
            "reward_source": self.reward_source,
            "reward_delivery_rule": (
                "Harp TTL reward delivery pulse (P0 mirrored on NI alignment edges, or alignment pulses) "
                "confirmed by piezo >= lick_threshold_v within [onset, min(onset + post_s, next_reward))"
            ),
            "random_reward_rule": (
                "Aligned strictly to first native piezo sample >= lick_threshold_v within "
                "[manual_reward_onset, min(manual_reward_onset + post_s, next_reward))"
            ),
            "zscore": "Optional; each corrected event uses its own pre-event mean and sample SD (ddof=1)",
            "spontaneous_peak_norm": self.spont_info.metadata() if self.spont_info is not None else None,
            "sem": "Sample SD across included events divided by sqrt(n); unavailable for n < 2",
            "voluntary_lick_rule": (
                "Upward piezo threshold crossing after continuous below-threshold samples for quiet_s; "
                "excluding bouts whose FP epoch touches merged trial/reward intervals"
            ),
            "behavior_summary": self.behavior_summary,
            "task_mask_s": self.task_mask_s,
            "message": self.message,
            "groups": {
                key: {
                    "label": group.label,
                    "detected": group.detected,
                    "included_dff": group.dff.numbers,
                    "included_z": group.z.numbers if group.z is not None else None,
                    "message": group.message,
                }
                for key, group in self.groups.items()
            },
            "trials": self.trials,
            "reward_events": self.reward_events,
            "random_reward_events": self.random_reward_events,
            "voluntary_events": self.voluntary_events,
        }


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[list[float]]:
    cleaned = sorted((float(a), float(b)) for a, b in intervals if np.isfinite(a) and np.isfinite(b) and b >= a)
    merged: list[list[float]] = []
    for start, end in cleaned:
        if merged and start <= merged[-1][1] + TIME_EPSILON_S:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _compute_behavior_summary(trials: list[GoNoGoTrial]) -> dict:
    non_catch = [t for t in trials if not t.is_catch]
    n_catch = sum(1 for t in trials if t.is_catch)
    hits = sum(1 for t in non_catch if t.response == "Hit")
    misses = sum(1 for t in non_catch if t.response == "Miss")
    false_alarms = sum(1 for t in non_catch if t.response == "FalseAlarm")
    correct_rejections = sum(1 for t in non_catch if t.response == "CorrectRejection")
    n_go = hits + misses
    n_nogo = false_alarms + correct_rejections

    hit_rate_pct = (100.0 * hits / n_go) if n_go > 0 else None
    fa_rate_pct = (100.0 * false_alarms / n_nogo) if n_nogo > 0 else None
    d_prime = None
    if n_go > 0 and n_nogo > 0:
        # Log-linear correction avoids +/-inf when rate is 0% or 100%.
        adj_hit = (hits + 0.5) / (n_go + 1.0)
        adj_fa = (false_alarms + 0.5) / (n_nogo + 1.0)
        d_prime = float(norm.ppf(adj_hit) - norm.ppf(adj_fa))

    hit_rts = [t.reaction_time_s for t in non_catch if t.response == "Hit" and t.reaction_time_s is not None]
    fa_rts = [t.reaction_time_s for t in non_catch if t.response == "FalseAlarm" and t.reaction_time_s is not None]
    return {
        "n_total": len(trials),
        "n_go": n_go,
        "n_nogo": n_nogo,
        "n_catch": n_catch,
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_rejections": correct_rejections,
        "hit_rate_pct": hit_rate_pct,
        "false_alarm_rate_pct": fa_rate_pct,
        "d_prime": d_prime,
        "median_hit_rt_s": float(np.median(hit_rts)) if hit_rts else None,
        "median_fa_rt_s": float(np.median(fa_rts)) if fa_rts else None,
    }


def analyze_gonogo(
    raw: RawRecording,
    session: SessionData,
    processed: Processed,
    alignment: Alignment,
    params: GoNoGoParameters,
    cancel=None,
    progress=lambda _: None,
    *,
    compute_both_metrics: bool = False,
) -> GoNoGoAnalysis:
    params.validate()
    checkpoint(cancel)
    progress("Analyzing Go/NoGo behavioral FP…")
    aligned_fp, eff_mode, baseline_desc, used_bleach = prepare_event_processed(processed, params.baseline_mode)

    want_z = params.signal == "z" or compute_both_metrics
    want_spont = params.signal == "spont_peak" or compute_both_metrics
    use_z_display = params.signal == "z"

    times_piezo, all_voltage = piezo_samples(raw, session, alignment)
    start_p, stop_p = np.searchsorted(times_piezo, [0.0, raw.duration])
    piezo_t = times_piezo[start_p:stop_p]
    piezo_v = all_voltage[start_p:stop_p]

    intervals, dt, gap_limit = piezo_intervals(times_piezo)
    gaps = np.flatnonzero(intervals > gap_limit)
    gap_starts = times_piezo[gaps]
    gap_ends = times_piezo[gaps + 1]

    bouts = np.empty(0)
    voluntary_msg = ""
    if not alignment.usable and raw.piezo_voltage is None:
        voluntary_msg = "Piezo timing is unresolved. Apply usable timing to detect voluntary licks."
    elif not np.any(np.isfinite(piezo_v)):
        voluntary_msg = "No usable piezo samples in this sweep."
    elif len(piezo_v) < 2:
        voluntary_msg = "Too few piezo samples in this sweep to identify bout onsets."
    else:
        bouts = _bout_onsets(piezo_t, piezo_v, gap_limit, params.lick_threshold_v, params.quiet_s)
        if not len(bouts):
            voluntary_msg = "No voluntary bout onsets detected in the observed piezo samples."

    # Harp TTL reward delivery candidates (P0 mirrored on NI alignment channel, or legacy alignment TTLs).
    reward_msg = ""
    if len(session.p0_host):
        reward_times, reward_source, reward_msg = reward_onsets(
            raw, session, alignment, RewardParameters(source="auto")
        )
        reward_times = np.sort(np.asarray(reward_times, dtype=float))
    elif (
        alignment.status == "automatic"
        and alignment.matched > 0
        and not session.p0_log_present
        and not session.do3_is_pure_markers
    ):
        ws_slice = raw.alignment_rises[alignment.first_ws_index : alignment.first_ws_index + alignment.matched]
        reward_times = np.sort(ws_slice.copy())
        reward_source = "Harp alignment-channel TTL pulses"
    elif session.p0_log_present or session.do3_is_pure_markers:
        reward_times = np.empty(0)
        reward_source = "P0 rewards"
        reward_msg = "No reward deliveries logged in P0Pulses.csv."
    else:
        reward_times = np.empty(0)
        reward_source = "Harp TTL rewards"
        reward_msg = "No Harp P0/alignment reward TTL pulses identified."

    est_events = len(session.gonogo_trials) + len(reward_times) + len(session.manual_reward_host) + len(bouts)
    relative = epoch_grid(
        params.pre_s,
        params.post_s,
        aligned_fp.output_hz,
        max(1, est_events * (2 if want_z else 1)),
        "Go/NoGo",
    )

    trial_events: dict[str, list[dict]] = {cat: [] for cat in GONOGO_TRIAL_CATEGORIES}
    dff_buckets: dict[str, tuple[list[int], list[np.ndarray]]] = {key: ([], []) for key, _, _ in GONOGO_CATEGORIES}
    z_buckets: dict[str, tuple[list[int], list[np.ndarray]]] | None = (
        {key: ([], []) for key, _, _ in GONOGO_CATEGORIES} if want_z else None
    )

    trial_rows: list[dict] = []
    mask_intervals: list[tuple[float, float]] = []

    # 1. Behavioral trial categories (always aligned strictly to tone onset)
    for trial in session.gonogo_trials:
        checkpoint(cancel)
        category = trial.response if (not trial.is_catch and trial.response in GONOGO_TRIAL_CATEGORIES) else None
        row = {
            "trial": trial.number,
            "trial_type": trial.trial_type,
            "is_catch": trial.is_catch,
            "response": trial.response,
            "category": category or ("Catch" if trial.is_catch else trial.response),
            "reaction_time_s": trial.reaction_time_s,
            "stimulus_host_s": trial.stimulus_host_s,
            "response_host_s": trial.response_host_s,
            "anchor_type": "tone_onset",
            "onset_s": None,
            "fp_status": None,
        }
        trial_rows.append(row)

        if alignment.usable and trial.stimulus_host_s is not None:
            end_host = max(
                x for x in (trial.stimulus_host_s, trial.trial_end_host_s, trial.response_host_s) if x is not None
            )
            ws_a = float(alignment.to_ws(trial.stimulus_host_s))
            ws_b = float(alignment.to_ws(end_host))
            mask_intervals.append((min(ws_a, ws_b), max(ws_a, ws_b)))

        if trial.is_catch:
            row["fp_status"] = "excluded_catch_trial"
            continue
        if category is None:
            row["fp_status"] = "excluded_other_response"
            continue
        if not alignment.usable:
            row["fp_status"] = "unresolved_timing"
            continue
        if trial.stimulus_host_s is None or not np.isfinite(trial.stimulus_host_s):
            row["fp_status"] = "invalid_trial_timestamps"
            continue

        onset_s = float(alignment.to_ws(trial.stimulus_host_s))
        row["onset_s"] = onset_s
        if not (0.0 <= onset_s < raw.duration):
            row["fp_status"] = "outside_selected_sweep"
            continue

        add_trial(
            aligned_fp,
            relative,
            params.pre_s,
            params.post_s,
            raw.duration,
            row,
            trial.number,
            dff_buckets[category],
            z_buckets[category] if z_buckets is not None else None,
            eff_mode,
        )
        trial_events[category].append(row)

    # 2. Reward delivery category (Harp TTL + piezo >= lick_threshold_v)
    reward_events: list[dict] = []
    for idx, r_onset in enumerate(reward_times, 1):
        checkpoint(cancel)
        next_reward = float(reward_times[idx]) if idx < len(reward_times) else np.inf
        hit_t, lick_status = _first_lick(
            times_piezo,
            all_voltage,
            float(r_onset),
            float(r_onset) + params.post_s,
            params.lick_threshold_v,
            next_reward,
            gap_starts,
            gap_ends,
            1.5 * dt,
        )
        r_row = {
            "event": idx,
            "onset_s": float(r_onset),
            "first_lick_latency_s": float(hit_t - r_onset) if hit_t is not None else None,
            "lick_status": lick_status,
            "fp_status": None,
        }
        reward_events.append(r_row)
        mask_intervals.append((float(r_onset), float(r_onset) + params.post_s))
        if lick_status != "detected":
            r_row["fp_status"] = lick_status
            continue
        if not (0.0 <= r_onset < raw.duration):
            r_row["fp_status"] = "outside_selected_sweep"
            continue
        add_trial(
            aligned_fp,
            relative,
            params.pre_s,
            params.post_s,
            raw.duration,
            r_row,
            idx,
            dff_buckets["RewardDelivery"],
            z_buckets["RewardDelivery"] if z_buckets is not None else None,
            eff_mode,
        )

    if not reward_msg and len(reward_events) and not dff_buckets["RewardDelivery"][0]:
        reward_msg = f"No Harp TTL reward deliveries confirmed with piezo >= {params.lick_threshold_v:g} V."

    if alignment.usable and len(session.p0_host):
        for p0_t in session.p0_host:
            if np.isfinite(p0_t):
                ws_p0 = float(alignment.to_ws(p0_t))
                mask_intervals.append((ws_p0, ws_p0 + params.post_s))

    # 2b. Random reward category (ManualReward -> first lick >= lick_threshold_v)
    random_reward_events: list[dict] = []
    random_reward_msg = ""
    if not len(session.manual_reward_host):
        random_reward_msg = "No manual reward deliveries logged in GoTone_StateTransitions.csv."
    elif not alignment.usable:
        random_reward_msg = "Timing unresolved."
        for idx, mt_host in enumerate(session.manual_reward_host, 1):
            random_reward_events.append({
                "event": idx,
                "manual_reward_host_s": float(mt_host),
                "manual_reward_onset_s": None,
                "onset_s": None,
                "first_lick_latency_s": None,
                "lick_status": "unresolved_timing",
                "fp_status": "unresolved_timing",
            })
    else:
        manual_onsets: list[float] = []
        for mt_host in session.manual_reward_host:
            ws_mt = float(alignment.to_ws(mt_host))
            mr_onset = ws_mt
            if len(reward_times):
                diffs = ws_mt - reward_times
                cand = np.flatnonzero((diffs >= -0.02) & (diffs <= 0.25))
                if len(cand):
                    best = cand[int(np.argmin(np.abs(diffs[cand])))]
                    mr_onset = float(reward_times[best])
            manual_onsets.append(mr_onset)
        all_reward_onsets = np.sort(
            np.concatenate([reward_times, np.asarray(manual_onsets, dtype=float)])
        )
        for idx, (mt_host, mr_onset) in enumerate(zip(session.manual_reward_host, manual_onsets), 1):
            checkpoint(cancel)
            later = all_reward_onsets[all_reward_onsets > mr_onset + 1e-4]
            next_reward = float(later[0]) if len(later) else np.inf
            hit_t, lick_status = _first_lick(
                times_piezo,
                all_voltage,
                float(mr_onset),
                float(mr_onset) + params.post_s,
                params.lick_threshold_v,
                next_reward,
                gap_starts,
                gap_ends,
                1.5 * dt,
            )
            rr_row = {
                "event": idx,
                "manual_reward_host_s": float(mt_host),
                "manual_reward_onset_s": float(mr_onset),
                "onset_s": float(hit_t) if (lick_status == "detected" and hit_t is not None) else None,
                "first_lick_latency_s": float(hit_t - mr_onset) if hit_t is not None else None,
                "lick_status": lick_status,
                "fp_status": None,
            }
            random_reward_events.append(rr_row)
            mask_intervals.append((float(mr_onset), float(mr_onset) + params.post_s))
            if hit_t is not None:
                mask_intervals.append((float(hit_t), float(hit_t) + params.post_s))
            if lick_status != "detected" or hit_t is None:
                rr_row["fp_status"] = lick_status
                continue
            if not (0.0 <= hit_t < raw.duration):
                rr_row["fp_status"] = "outside_selected_sweep"
                continue
            add_trial(
                aligned_fp,
                relative,
                params.pre_s,
                params.post_s,
                raw.duration,
                rr_row,
                idx,
                dff_buckets["RandomReward"],
                z_buckets["RandomReward"] if z_buckets is not None else None,
                eff_mode,
            )
        if not random_reward_msg and len(random_reward_events) and not dff_buckets["RandomReward"][0]:
            random_reward_msg = (
                f"No manual reward deliveries followed by piezo >= {params.lick_threshold_v:g} V "
                f"within {params.post_s:g} s."
            )

    # 3. Voluntary licking category (piezo bouts outside merged trial/reward mask)
    task_mask_s = _merge_intervals(mask_intervals)
    masked = _epoch_touches_mask(bouts, params.pre_s, params.post_s, task_mask_s)
    voluntary_events: list[dict] = []
    for idx, (onset, is_masked) in enumerate(zip(bouts, masked), 1):
        checkpoint(cancel)
        ev = {
            "event": idx,
            "onset_s": float(onset),
            "fp_status": "trial_window_overlap" if is_masked else None,
        }
        voluntary_events.append(ev)
        if is_masked:
            continue
        add_trial(
            aligned_fp,
            relative,
            params.pre_s,
            params.post_s,
            raw.duration,
            ev,
            idx,
            dff_buckets["VoluntaryLick"],
            z_buckets["VoluntaryLick"] if z_buckets is not None else None,
            eff_mode,
        )

    if not voluntary_msg and len(bouts) and not dff_buckets["VoluntaryLick"][0]:
        voluntary_msg = "All detected lick bouts overlapped task or reward windows."

    spont_info: SpontaneousPeakInfo | None = None
    if want_spont:
        ext_events = np.unique(np.concatenate((collect_session_event_onsets(raw, session, alignment), reward_times)))
        spont_info = sweep_spontaneous_peak_info(
            processed,
            raw.duration,
            min_height_pct=params.spont_min_height_pct,
            top_pct=params.spont_top_pct,
            min_distance_s=params.spont_min_distance_s,
            event_onsets_s=ext_events,
            cancel=cancel,
        )

    groups: dict[str, GoNoGoGroup] = {}
    for key, label, color in GONOGO_CATEGORIES:
        if key == "VoluntaryLick":
            events, g_msg = voluntary_events, voluntary_msg
        elif key == "RewardDelivery":
            events, g_msg = reward_events, reward_msg
        elif key == "RandomReward":
            events, g_msg = random_reward_events, random_reward_msg
        else:
            events = trial_events[key]
            if not session.gonogo_trials:
                g_msg = "No Go/NoGo trials in the selected session."
            elif not alignment.usable:
                g_msg = "Timing unresolved."
            elif not events:
                g_msg = f"No {label} trials."
            else:
                g_msg = ""
        dff_avg = average(*dff_buckets[key], len(relative))
        z_avg = average(*z_buckets[key], len(relative)) if z_buckets is not None else None
        sp_avg = scale_average_by_spont(dff_avg, spont_info) if want_spont else None
        groups[key] = GoNoGoGroup(
            key=key,
            label=label,
            color=color,
            events=events,
            dff=dff_avg,
            z=z_avg,
            message=g_msg,
            use_z=use_z_display,
            spont=sp_avg,
            display_signal=params.signal,
        )

    summary = _compute_behavior_summary(session.gonogo_trials)
    rw_inc = len(dff_buckets["RewardDelivery"][0])
    rr_inc = len(dff_buckets["RandomReward"][0])
    if not session.gonogo_trials and not len(bouts) and not len(reward_events) and not len(random_reward_events):
        message = "Selected session has no Go/NoGo behavioral log (ResponseStat.csv), reward TTLs, or piezo licks."
    elif not session.gonogo_trials:
        message = (
            f"No ResponseStat.csv found; {rw_inc}/{len(reward_events)} reward deliveries · "
            f"{rr_inc}/{len(random_reward_events)} random rewards · {len(voluntary_events)} lick bouts."
        )
    elif not alignment.usable:
        message = "Go/NoGo timing unresolved. Check the session folder or apply manual timing."
    else:
        message = (
            f"Aligned {summary['n_total']} tone trials · "
            f"{rw_inc}/{len(reward_events)} reward deliveries (Harp TTL + piezo) · "
            f"{rr_inc}/{len(random_reward_events)} random rewards · "
            f"{len(voluntary_events)} lick bouts."
        )

    return GoNoGoAnalysis(
        params=params,
        time_s=relative,
        groups=groups,
        trials=trial_rows,
        voluntary_events=voluntary_events,
        task_mask_s=task_mask_s,
        behavior_summary=summary,
        message=message,
        sweep_bleach_detrend=used_bleach,
        baseline_method=baseline_desc,
        reward_events=reward_events,
        reward_source=reward_source,
        random_reward_events=random_reward_events,
        spont_info=spont_info,
    )
