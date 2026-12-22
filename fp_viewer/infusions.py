"""Analyze drug and sham infusions on their independent WaveSurfer clocks."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .data import Recording, Sweep, read_infusion_channels, read_infusion_ttl_channels
from .epochs import (
    BASELINE_METHOD,
    DFF_FORMULA,
    SWEEP_BLEACH_EVENT_METHOD,
    VALID_FP_SIGNALS,
    Average,
    SpontaneousPeakInfo,
    average,
    epoch_grid,
    evaluate_double_exp_offset,
    evaluate_f0,
    fit_double_exp_offset,
    fit_epoch,
    scale_average_by_spont,
    smooth_trace,
    sweep_spontaneous_peak_info,
    validate_spont_params,
    zscore,
)
from .pipeline import Preview, dark_baseline_cache_key, resolve_dark_baseline
from .processing import (
    Parameters,
    Processed,
    apply_dark_baseline,
    apply_post_filter,
    checkpoint,
    demodulate,
    extract_interleaved_ttl,
    post_filter_cache_key,
    uses_ao_schedule,
)

CONDITIONS = (("drug", "Drug", "#ad4057"), ("sham", "Sham", "#1c7585"))
INFUSION_BASELINE_MODES = (
    ("exp2_offset", "Double exp + offset",
     "Non-increasing bi-exponential with constant asymptote: F0(t) = A1 * exp(-(t - t0) / tau1) + A2 * exp(-(t - t0) / tau2) + C (A1, A2 >= 0, tau1 <= tau2, C >= 0)"),
    ("linear", "Linear fit", BASELINE_METHOD),
    ("mean", "Constant pre-event mean",
     "Mean of saved demodulated samples in [onset - pre_s, onset) with zero slope extrapolation"),
)
INFUSION_BASELINE_DESCRIPTIONS = {key: desc for key, _, desc in INFUSION_BASELINE_MODES}
INFUSION_EPOCH_MODES = (
    ("per_infusion", "Per-infusion (non-overlapping)"),
    ("per_infusion_any", "Per-infusion (allow overlap)"),
    ("cumulative", "Cumulative (from 1st infusion)"),
)


def _json_float(value) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


@dataclass(frozen=True)
class InfusionParameters:
    pre_s: float = 60.
    post_s: float = 240.
    fp_color: str = "red"
    baseline_mode: str = "exp2_offset"
    epoch_mode: str = "per_infusion"

    def validate(self):
        if not all(.01 <= value <= 7200 for value in (self.pre_s, self.post_s)):
            raise ValueError("Infusion windows must be between 0.01 and 7200 seconds.")
        if self.fp_color not in ("red", "green"):
            raise ValueError("Unknown infusion FP color.")
        if self.baseline_mode not in INFUSION_BASELINE_DESCRIPTIONS:
            raise ValueError("Unknown infusion baseline mode.")
        if self.epoch_mode not in {key for key, _ in INFUSION_EPOCH_MODES}:
            raise ValueError("Unknown infusion epoch mode.")


@dataclass
class InfusionSweep:
    recording: Recording
    sweep: Sweep
    fp: Processed
    intervals: np.ndarray
    fp_position: int
    syringe_position: int
    warnings: list[str]

    @property
    def duration(self):
        return self.sweep.samples / self.recording.fs

    @property
    def units(self):
        return self.recording.units[self.fp_position - 1]


@dataclass
class InfusionCondition:
    source: InfusionSweep
    dff: Average
    events: list[dict]
    message: str


@dataclass
class InfusionComparison:
    params: InfusionParameters
    time_s: np.ndarray
    conditions: dict[str, InfusionCondition]

    def metadata(self):
        return {
            "parameters": asdict(self.params),
            "baseline_method": INFUSION_BASELINE_DESCRIPTIONS[self.params.baseline_mode],
            "event_source": "Native WaveSurfer syringe-channel rising edges",
            "sem": "Within-condition sample SD across eligible events divided by sqrt(n), for n >= 2",
            "conditions": {
                key: {"source_h5": str(result.source.recording.path),
                      "sweep": result.source.sweep.name,
                      "acquisition_rate_hz": result.source.recording.fs,
                      "actual_output_rate_hz": result.source.fp.output_hz,
                      "fp_channel": result.source.fp_position, "fp_units": result.source.units,
                      "envelope_csv": ("infusion_sham_envelope.csv" if key == "sham" else
                                       "processed_green.csv" if self.params.fp_color == "green" else "processed.csv"),
                      "syringe_channel": result.source.syringe_position, "message": result.message,
                      "included_events": result.dff.numbers, "events": result.events}
                for key, result in self.conditions.items()
            },
        }

    def inspection(self, key, row):
        source = self.conditions[key].source
        onset = row["onset_s"]
        low, high = onset - self.params.pre_s, onset + self.params.post_s
        a = np.searchsorted(source.fp.time_s, low)
        b = np.searchsorted(source.fp.time_s, high, side="right")
        times = source.fp.time_s[a:b] - onset
        f0 = evaluate_infusion_f0(row, times, self.params.baseline_mode)
        return times, source.fp.envelope[a:b], f0


def evaluate_infusion_f0(row: dict, relative: np.ndarray, baseline_mode: str) -> np.ndarray:
    """Evaluate fitted infusion F0 across relative event times for an event row."""
    if baseline_mode not in INFUSION_BASELINE_DESCRIPTIONS:
        raise ValueError(f"Unknown infusion baseline mode: {baseline_mode}")
    rel = np.asarray(relative, dtype=float)
    if baseline_mode == "exp2_offset":
        if "fit_params" not in row or "fit_t0_rel_s" not in row:
            return np.full(rel.shape, np.nan, dtype=float)
        return evaluate_double_exp_offset(row["fit_params"], rel, row["fit_t0_rel_s"])
    if "f0_at_onset" not in row:
        return np.full(rel.shape, np.nan, dtype=float)
    return evaluate_f0(row["f0_at_onset"], row["f0_slope_per_s"], rel, baseline_mode)


def fit_infusion_epoch(processed: Processed, relative: np.ndarray, onset: float,
                       pre_s: float, post_s: float, duration: float, row: dict,
                       baseline_mode: str = "exp2_offset", cancel=None):
    """Fit an infusion epoch's pre-onset baseline using double exp + offset, OLS linear, or constant mean."""
    if baseline_mode not in INFUSION_BASELINE_DESCRIPTIONS:
        raise ValueError(f"Unknown infusion baseline mode: {baseline_mode}")
    if baseline_mode != "exp2_offset":
        return fit_epoch(processed, relative, onset, pre_s, post_s, duration, row, baseline_mode)

    times, envelope = processed.time_s, processed.envelope
    start, end = onset - pre_s, onset + post_s
    margin = processed.edge_margin_s
    if not len(times) or start < max(times[0], margin) or end > min(times[-1], duration - margin):
        row["fp_status"] = "window_outside_valid_FP"
        return None
    a, b = np.searchsorted(times, [start, onset])
    row["fit_samples"] = int(b - a)
    if b - a < 10:
        row["fp_status"] = "insufficient_baseline_samples"
        return None
    stop = np.searchsorted(times, end, side="right")
    trial = np.interp(onset + relative, times, envelope)
    if not np.all(np.isfinite(envelope[a:stop])) or not np.all(np.isfinite(trial)):
        row["fp_status"] = "nonfinite_FP"
        return None
    x, y = times[a:b] - onset, envelope[a:b]
    epsilon = max(1e-12, float(np.median(np.abs(y))) * 1e-6)
    if float(np.median(y)) <= 0.0 or float(np.max(y)) <= epsilon:
        row["fp_status"] = "invalid_predicted_F0"
        return None
    t0_rel = float(x[0])
    fit_params, rmse, _, _, _ = fit_double_exp_offset(x - t0_rel, y, 1.0 / processed.output_hz, cancel)
    f0_onset = float(evaluate_double_exp_offset(fit_params, np.array([0.0]), t0_rel)[0])
    u0 = -t0_rel
    slope_onset = 0.0
    for ak, kk in (("A1", "k1_per_s"), ("A2", "k2_per_s")):
        amp, rate = float(fit_params[ak]), float(fit_params[kk])
        if amp > 0.0 and rate > 0.0:
            slope_onset -= amp * rate * float(np.exp(-rate * u0))
    if not np.all(np.isfinite([f0_onset, slope_onset, rmse])):
        row["fp_status"] = "invalid_baseline_fit"
        return None
    row.update(
        f0_at_onset=f0_onset,
        f0_slope_per_s=float(slope_onset),
        fit_rmse=rmse,
        fit_t0_rel_s=t0_rel,
        fit_params={key: _json_float(val) for key, val in fit_params.items()},
    )
    f0 = evaluate_double_exp_offset(fit_params, relative, t0_rel)
    endpoints = evaluate_double_exp_offset(fit_params, np.array([-pre_s, post_s]), t0_rel)
    if (not np.all(np.isfinite(f0)) or not np.all(np.isfinite(endpoints))
            or np.min(endpoints) <= epsilon or np.min(f0) <= epsilon):
        row["fp_status"] = "invalid_predicted_F0"
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        dff = 100.0 * ((trial - f0) / f0)
    if not np.all(np.isfinite(dff)):
        row["fp_status"] = "nonfinite_dff"
        return None
    row["fp_status"] = "included"
    return dff


def load_infusion_sweep(recording: Recording, sweep: Sweep, processing: Parameters, fp_color: str,
                        cancel=None, progress=lambda _: None, progress_label: str = "sham") -> InfusionSweep:
    """Read and extract the selected FP and syringe channels for a single infusion sweep."""
    if fp_color not in ("red", "green"):
        raise ValueError("Unknown infusion FP color.")
    checkpoint(cancel)
    green = fp_color == "green"
    position = processing.green_channel if green else processing.fp_channel
    syringe = processing.syringe_channel
    if processing.processing_mode == "interleaved_ttl":
        ttl_pos = processing.green_ttl_channel if green else processing.red_ttl_channel
        dual_mask = processing.red_enabled and processing.green_enabled
        partner_fp = processing.fp_channel if green else processing.green_channel
        other_ttl_pos = (
            (processing.red_ttl_channel if green else processing.green_ttl_channel)
            if dual_mask else None
        )
        other_uses_sched = dual_mask and uses_ao_schedule(partner_fp, other_ttl_pos or 0)
        other_delay = (
            ((processing.red_ttl_delay_ms if green else processing.green_ttl_delay_ms),)
            if other_uses_sched else ()
        )
        sweep_params = replace(
            processing,
            red_enabled=(not green or dual_mask),
            green_enabled=(green or dual_mask),
        )
        sweep_params.validate(recording.fs)
        progress(f"Reading {progress_label} FP and syringe channels…")
        values, ttl, other_ttl, intervals, warnings = read_infusion_ttl_channels(
            recording, sweep, position, None if uses_ao_schedule(position, ttl_pos) else ttl_pos, syringe,
            processing.pulse_threshold_v,
            other_ttl_position=(other_ttl_pos if (dual_mask and not other_uses_sched) else None),
            cancel=cancel,
        )
        other_ttls = (other_ttl,) if other_ttl is not None else ()
        fp = extract_interleaved_ttl(
            values, ttl, recording.fs, sweep_params,
            color=fp_color, other_ttls=other_ttls, other_delays_ms=other_delay,
            cancel=cancel, progress=progress,
        )
        del values, ttl, other_ttl
        if processing.dark_baseline_enabled:
            dark_info = resolve_dark_baseline(
                processing, fp_color, expected_units=recording.units[position - 1],
                cancel=cancel, progress=progress,
            )
            if dark_info is not None:
                fp = apply_dark_baseline(fp, dark_info)
        fp = apply_post_filter(fp, processing, cancel=cancel, progress=progress)
        if fp.ttl_info and fp.ttl_info.warnings:
            warnings = [*warnings, *fp.ttl_info.warnings]
        if fp.dark_baseline and fp.dark_baseline.warnings:
            warnings = [*warnings, *fp.dark_baseline.warnings]
        if fp.post_filter and fp.post_filter.warnings:
            warnings = [*warnings, *fp.post_filter.warnings]
        return InfusionSweep(recording, sweep, fp, intervals, position, syringe, warnings)

    sweep_params = replace(
        processing,
        carrier_hz=processing.green_carrier_hz if green else processing.carrier_hz,
        fp_channel=position,
        red_enabled=True,
        green_enabled=False,
    )
    sweep_params.validate(recording.fs)
    progress(f"Reading {progress_label} FP and syringe channels…")
    values, intervals, warnings = read_infusion_channels(
        recording, sweep, position, syringe, processing.pulse_threshold_v, cancel
    )
    fp = demodulate(values, recording.fs, sweep_params, cancel, progress)
    del values
    if processing.dark_baseline_enabled:
        dark_info = resolve_dark_baseline(
            processing, fp_color, expected_units=recording.units[position - 1],
            cancel=cancel, progress=progress,
        )
        if dark_info is not None:
            fp = apply_dark_baseline(fp, dark_info)
    fp = apply_post_filter(fp, processing, cancel=cancel, progress=progress)
    if fp.dark_baseline and fp.dark_baseline.warnings:
        warnings = [*warnings, *fp.dark_baseline.warnings]
    if fp.post_filter and fp.post_filter.warnings:
        warnings = [*warnings, *fp.post_filter.warnings]
    return InfusionSweep(recording, sweep, fp, intervals, position, syringe, warnings)


class ShamSweepCache:
    """Single-entry bounded cache for the most recently processed sham infusion sweep."""

    def __init__(self):
        self._key = None
        self._sweep: InfusionSweep | None = None

    def get(self, recording: Recording, sweep: Sweep, processing: Parameters, fp_color: str,
            cancel=None, progress=lambda _: None) -> InfusionSweep:
        if fp_color not in ("red", "green"):
            raise ValueError("Unknown infusion FP color.")
        green = fp_color == "green"
        position = processing.green_channel if green else processing.fp_channel
        carrier_hz = processing.green_carrier_hz if green else processing.carrier_hz
        try:
            stat = recording.path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            stamp = None
        ttl_key = (
            (
                processing.red_enabled,
                processing.green_enabled,
                processing.red_ttl_channel,
                processing.green_ttl_channel,
                processing.ttl_period_ms,
                processing.ttl_pulse_ms,
                processing.green_ttl_delay_ms,
                processing.red_ttl_delay_ms,
                processing.ttl_threshold_v,
                processing.ttl_skip_ms,
                processing.ttl_avg_ms,
                processing.ttl_dark_skip_ms,
                processing.ttl_dark_avg_ms,
                processing.ttl_subtract_dark,
            )
            if processing.processing_mode == "interleaved_ttl"
            else (carrier_hz, processing.lowpass_hz, processing.output_hz)
        )
        key = (
            str(recording.path),
            stamp,
            sweep.name,
            fp_color,
            position,
            processing.processing_mode,
            ttl_key,
            dark_baseline_cache_key(processing),
            post_filter_cache_key(processing),
            processing.syringe_channel,
            processing.pulse_threshold_v,
        )
        if key != self._key or self._sweep is None:
            loaded = load_infusion_sweep(recording, sweep, processing, fp_color, cancel, progress)
            checkpoint(cancel)
            self._key = key
            self._sweep = loaded
        return self._sweep

    def clear(self) -> None:
        self._key = None
        self._sweep = None


def compare_infusions(preview: Preview, params: InfusionParameters,
                      sham: tuple[Recording, Sweep] | None = None, cancel=None,
                      progress=lambda _: None, sham_cache: ShamSweepCache | None = None) -> InfusionComparison:
    params.validate()
    checkpoint(cancel)
    raw, processing = preview.raw, preview.params
    green = params.fp_color == "green"
    fp = preview.green_processed if green else preview.processed
    if fp is None:
        color_label = "Green FP" if green else "Red FP"
        raise ValueError(f"Enable {color_label} and apply the parameters before comparing {params.fp_color} infusions.")
    position = processing.green_channel if green else processing.fp_channel
    syringe = processing.syringe_channel
    sources = {"drug": InfusionSweep(raw.recording, raw.sweep, fp, raw.syringe_intervals,
                                     position, syringe, [warning for warning in raw.warnings if "syringe" in warning])}
    if sham is not None:
        recording, sweep = sham
        if recording.path == raw.recording.path and sweep.name == raw.sweep.name:
            raise ValueError("Choose a different sweep or file for sham.")
        sources["sham"] = (
            sham_cache.get(recording, sweep, processing, params.fp_color, cancel, progress)
            if sham_cache is not None
            else load_infusion_sweep(recording, sweep, processing, params.fp_color, cancel, progress)
        )
    trial_count = sum(min(1, len(source.intervals)) if params.epoch_mode == "cumulative" else len(source.intervals)
                      for source in sources.values())
    relative = epoch_grid(params.pre_s, params.post_s, fp.output_hz, trial_count, "Infusion")
    conditions = {}
    for key, label, _ in CONDITIONS:
        if key in sources:
            progress(f"Fitting {label.lower()} infusion baselines…")
            conditions[key] = analyze_infusions(sources[key], params, relative, cancel)
    checkpoint(cancel)
    return InfusionComparison(params, relative, conditions)


def analyze_infusions(source, params, relative, cancel=None):
    events, numbers, traces = [], [], []
    intervals = source.intervals
    first_usable_seen = False
    for index, (onset, fall) in enumerate(intervals):
        checkpoint(cancel)
        row = {"event": index + 1, "onset_s": float(onset), "pulse_end_s": float(fall)}
        events.append(row)
        if onset <= 0:
            row["fp_status"] = "no_measured_rise"
            continue
        if params.epoch_mode == "cumulative":
            if first_usable_seen:
                row["fp_status"] = "within_cumulative_window"
                continue
            first_usable_seen = True
        elif params.epoch_mode == "per_infusion":
            if index and onset - params.pre_s <= max(intervals[index - 1, 1],
                                                     intervals[index - 1, 0] + params.post_s) + 1e-9:
                row["fp_status"] = "baseline_overlaps_previous_response"
                continue
            if index + 1 < len(intervals) and onset + params.post_s >= intervals[index + 1, 0] - 1e-9:
                row["fp_status"] = "response_reaches_next_infusion"
                continue
        corrected = fit_infusion_epoch(source.fp, relative, onset, params.pre_s, params.post_s,
                                       source.duration, row, params.baseline_mode, cancel=cancel)
        if corrected is not None:
            numbers.append(index + 1)
            traces.append(corrected)
    warnings = list(source.warnings)
    if not np.any(intervals[:, 0] > 0):
        warnings.append(f"No usable syringe rising edges. Check channel {source.syringe_position}, pulse threshold, and sweep.")
    elif not numbers:
        warnings.append("No eligible epochs. Inspect event exclusions and the selected windows.")
    return InfusionCondition(source, average(numbers, traces, len(relative)), events, " ".join(warnings))


SWEEP_MULTI_INFUSION_PALETTE = (
    "#2876b7",
    "#d17a20",
    "#2e8b57",
    "#6b4c9a",
    "#ad4057",
    "#a65628",
    "#c7529b",
    "#4c5c68",
)


@dataclass(frozen=True)
class SweepMultiInfusionParameters:
    pre_s: float = 60.0
    post_s: float = 600.0
    fp_color: str = "red"
    signal: str = "dff"
    baseline_mode: str = "mean"
    allow_overlap: bool = True
    smooth_s: float = 0.0
    show_individual: bool = True
    trace_display: str = "smoothed"
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

    def validate(self) -> None:
        if not np.all(np.isfinite([self.pre_s, self.post_s, self.smooth_s])):
            raise ValueError("Multiple infusion numeric parameters must be finite.")
        if not all(0.01 <= value <= 7200.0 for value in (self.pre_s, self.post_s)):
            raise ValueError("Multiple infusion windows must be between 0.01 and 7200 seconds.")
        if not (0.0 <= self.smooth_s <= 600.0):
            raise ValueError("Multiple infusion smoothing window must be between 0 and 600 seconds.")
        if self.fp_color not in ("red", "green"):
            raise ValueError("Unknown infusion FP color.")
        if self.signal not in VALID_FP_SIGNALS:
            raise ValueError("Unknown multiple infusion display signal.")
        if self.baseline_mode not in INFUSION_BASELINE_DESCRIPTIONS:
            raise ValueError("Unknown infusion baseline mode.")
        if self.trace_display not in ("smoothed", "raw", "both"):
            raise ValueError("Unknown trace display mode.")
        validate_spont_params(self.spont_min_height_pct, self.spont_top_pct, self.spont_min_distance_s)


@dataclass
class SweepMultiInfusionAnalysis:
    params: SweepMultiInfusionParameters
    source_h5: Path
    sweep_name: str
    fp_channel: int
    fp_units: str
    syringe_channel: int
    duration_s: float
    output_hz: float
    edge_margin_s: float
    time_s: np.ndarray
    dff: Average
    z: Average | None
    smoothed_dff: Average | None
    smoothed_z: Average | None
    events: list[dict]
    aligned_fp: Processed
    effective_baseline_mode: str
    sweep_bleach_detrend: bool
    baseline_method: str
    message: str
    spont: Average | None = None
    smoothed_spont: Average | None = None
    spont_info: SpontaneousPeakInfo | None = None

    @property
    def display(self) -> Average:
        if self.params.signal == "z" and self.z is not None:
            return self.z
        if self.params.signal == "spont_peak" and self.spont is not None:
            return self.spont
        return self.dff

    @property
    def smoothed_display(self) -> Average | None:
        if self.params.signal == "z" and self.z is not None:
            return self.smoothed_z
        if self.params.signal == "spont_peak" and self.spont is not None:
            return self.smoothed_spont
        return self.smoothed_dff

    def inspection(self, row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        onset = float(row["onset_s"])
        low, high = onset - self.params.pre_s, onset + self.params.post_s
        times_all = self.aligned_fp.time_s
        a = int(np.searchsorted(times_all, low))
        b = int(np.searchsorted(times_all, high, side="right"))
        times = times_all[a:b] - onset
        f0 = evaluate_infusion_f0(row, times, self.effective_baseline_mode)
        return times, self.aligned_fp.envelope[a:b], f0

    def metadata(self) -> dict:
        return {
            "parameters": asdict(self.params),
            "baseline_method": self.baseline_method,
            "effective_baseline_mode": self.effective_baseline_mode,
            "sweep_bleach_detrend": bool(self.sweep_bleach_detrend),
            "event_source": "Native WaveSurfer syringe-channel rising edges",
            "overlap_policy": (
                "Overlapping between pre-infusion baseline and post-infusion recording periods is allowed"
                if self.params.allow_overlap
                else "Epochs overlapping previous infusion recording or reaching the next infusion onset are excluded"
            ),
            "dff_formula": DFF_FORMULA,
            "zscore": "Optional; each corrected infusion uses its own pre-infusion baseline mean and sample SD (ddof=1) before averaging",
            "sem": "Sample SD across included infusions divided by sqrt(n); unavailable for n < 2",
            "source_h5": str(self.source_h5),
            "sweep": self.sweep_name,
            "fp_channel": int(self.fp_channel),
            "fp_units": self.fp_units,
            "syringe_channel": int(self.syringe_channel),
            "actual_output_rate_hz": _json_float(self.output_hz),
            "duration_s": _json_float(self.duration_s),
            "edge_margin_s": _json_float(self.edge_margin_s),
            "included_dff_events": list(self.dff.numbers),
            "included_z_events": list(self.z.numbers) if self.z is not None else None,
            "included_spont_events": list(self.spont.numbers) if self.spont is not None else None,
            "spontaneous_peak_norm": self.spont_info.metadata() if self.spont_info is not None else None,
            "message": self.message,
            "events": self.events,
        }


def _smooth_average(avg: Average, output_hz: float, smooth_s: float, cancel=None) -> Average | None:
    if smooth_s <= 0.0:
        return None
    smoothed_trials = []
    for trace in avg.trials:
        checkpoint(cancel)
        sm = smooth_trace(trace, output_hz, smooth_s)
        smoothed_trials.append(sm if sm is not None else trace.copy())
    return average(list(avg.numbers), smoothed_trials, len(avg.mean))


def analyze_sweep_multi_infusions(
    preview: Preview,
    params: SweepMultiInfusionParameters,
    cancel=None,
    progress=lambda _: None,
) -> SweepMultiInfusionAnalysis:
    """Align all syringe-pump infusions in a single Recording Preview sweep."""
    params.validate()
    checkpoint(cancel)
    raw, processing = preview.raw, preview.params
    green = params.fp_color == "green"
    fp = preview.green_processed if green else preview.processed
    if fp is None:
        color_label = "Green FP" if green else "Red FP"
        raise ValueError(
            f"Enable {color_label} and Load / Apply parameters before analyzing {params.fp_color} multiple infusions."
        )

    if fp.sweep_bleach is not None:
        aligned_fp = replace(fp, envelope=fp.sweep_bleach.detrended_envelope)
        eff_mode = "mean"
        baseline_desc = SWEEP_BLEACH_EVENT_METHOD
        used_bleach = True
    else:
        aligned_fp = fp
        eff_mode = params.baseline_mode
        baseline_desc = INFUSION_BASELINE_DESCRIPTIONS[params.baseline_mode]
        used_bleach = False

    position = processing.green_channel if green else processing.fp_channel
    syringe = processing.syringe_channel
    intervals = raw.syringe_intervals
    relative = epoch_grid(
        params.pre_s,
        params.post_s,
        aligned_fp.output_hz,
        max(1, len(intervals) * (2 if params.signal == "z" else 1)),
        "Multiple infusion",
    )

    events: list[dict] = []
    dff_nums: list[int] = []
    dff_traces: list[np.ndarray] = []
    z_nums: list[int] = []
    z_traces: list[np.ndarray] = []
    post_mask = relative >= 0.0

    for index, (onset, fall) in enumerate(intervals):
        checkpoint(cancel)
        progress(f"Analyzing infusion {index + 1} / {len(intervals)}…")
        onset_f = float(onset)
        fall_f = float(fall)
        overlaps_prev = bool(
            index > 0
            and intervals[index - 1, 0] > 0.0
            and (onset_f - params.pre_s) <= max(float(intervals[index - 1, 1]), float(intervals[index - 1, 0]) + params.post_s) + 1e-9
        )
        overlaps_next_base = bool(
            index + 1 < len(intervals)
            and (onset_f + params.post_s) >= (float(intervals[index + 1, 0]) - params.pre_s) - 1e-9
        )
        contains_next = bool(
            index + 1 < len(intervals)
            and (onset_f + params.post_s) >= float(intervals[index + 1, 0]) - 1e-9
        )
        row: dict = {
            "event": index + 1,
            "onset_s": onset_f,
            "pulse_end_s": fall_f,
            "pulse_duration_s": float(max(0.0, fall_f - onset_f)),
            "overlaps_prev_recording": overlaps_prev,
            "overlaps_next_baseline": overlaps_next_base,
            "contains_next_onset": contains_next,
        }
        events.append(row)

        if onset_f <= 0.0:
            row["fp_status"] = "no_measured_rise"
            continue
        if not params.allow_overlap:
            if overlaps_prev:
                row["fp_status"] = "baseline_overlaps_previous_response"
                continue
            if contains_next:
                row["fp_status"] = "response_reaches_next_infusion"
                continue

        corrected = fit_infusion_epoch(
            aligned_fp,
            relative,
            onset_f,
            params.pre_s,
            params.post_s,
            raw.duration,
            row,
            eff_mode,
            cancel=cancel,
        )
        if corrected is None:
            continue
        dff_nums.append(index + 1)
        dff_traces.append(corrected)
        if np.any(post_mask):
            row["post_mean_dff"] = _json_float(np.mean(corrected[post_mask]))
            row["post_peak_dff"] = _json_float(np.max(corrected[post_mask]))
        if params.signal == "z":
            normalized = zscore(corrected, relative, row)
            if normalized is not None:
                z_nums.append(index + 1)
                z_traces.append(normalized)
                if np.any(post_mask):
                    row["post_mean_z"] = _json_float(np.mean(normalized[post_mask]))
                    row["post_peak_z"] = _json_float(np.max(normalized[post_mask]))

    dff_avg = average(dff_nums, dff_traces, len(relative))
    z_avg = average(z_nums, z_traces, len(relative)) if params.signal == "z" else None
    spont_info: SpontaneousPeakInfo | None = None
    spont_avg: Average | None = None
    if params.signal == "spont_peak":
        usable_onsets = intervals[intervals[:, 0] > 0.0, 0] if len(intervals) else np.empty(0)
        first_onset = float(usable_onsets[0]) if len(usable_onsets) else None
        if first_onset is not None and first_onset > fp.edge_margin_s + 1.0:
            spont_info = sweep_spontaneous_peak_info(
                fp,
                raw.duration,
                min_height_pct=params.spont_min_height_pct,
                top_pct=params.spont_top_pct,
                min_distance_s=params.spont_min_distance_s,
                baseline_window_s=(fp.edge_margin_s, first_onset),
                cancel=cancel,
            )
        else:
            spont_info = sweep_spontaneous_peak_info(
                fp,
                raw.duration,
                min_height_pct=params.spont_min_height_pct,
                top_pct=params.spont_top_pct,
                min_distance_s=params.spont_min_distance_s,
                event_onsets_s=usable_onsets,
                cancel=cancel,
            )
        spont_avg = scale_average_by_spont(dff_avg, spont_info)
    sm_dff = _smooth_average(dff_avg, aligned_fp.output_hz, params.smooth_s, cancel=cancel)
    sm_z = _smooth_average(z_avg, aligned_fp.output_hz, params.smooth_s, cancel=cancel) if z_avg is not None else None
    sm_spont = _smooth_average(spont_avg, aligned_fp.output_hz, params.smooth_s, cancel=cancel) if spont_avg is not None else None

    warnings = [w for w in raw.warnings if "syringe" in w.casefold()]
    if spont_info is not None and spont_info.warnings:
        warnings.extend(spont_info.warnings)
    usable_rises = int(np.count_nonzero(intervals[:, 0] > 0.0)) if len(intervals) else 0
    display_avg = (
        z_avg if (params.signal == "z" and z_avg is not None)
        else spont_avg if (params.signal == "spont_peak" and spont_avg is not None)
        else dff_avg
    )
    overlap_included = sum(
        1 for ev in events
        if ev["event"] in display_avg.numbers
        and (ev["overlaps_prev_recording"] or ev["overlaps_next_baseline"] or ev["contains_next_onset"])
    )
    if usable_rises == 0:
        warnings.append(
            f"No usable syringe rising edges. Check channel {syringe}, pulse threshold, and sweep."
        )
    elif not display_avg.numbers:
        warnings.append("No eligible infusion epochs. Inspect event exclusions and the selected baseline/recording windows.")
    elif params.allow_overlap and overlap_included:
        warnings.append(
            f"Overlap between baseline and recording allowed ({overlap_included} overlapping infusion(s) included)."
        )

    return SweepMultiInfusionAnalysis(
        params=params,
        source_h5=raw.recording.path,
        sweep_name=raw.sweep.name,
        fp_channel=position,
        fp_units=raw.channel_unit(params.fp_color),
        syringe_channel=syringe,
        duration_s=raw.duration,
        output_hz=aligned_fp.output_hz,
        edge_margin_s=aligned_fp.edge_margin_s,
        time_s=relative,
        dff=dff_avg,
        z=z_avg,
        smoothed_dff=sm_dff,
        smoothed_z=sm_z,
        events=events,
        aligned_fp=aligned_fp,
        effective_baseline_mode=eff_mode,
        sweep_bleach_detrend=used_bleach,
        baseline_method=baseline_desc,
        message=" ".join(warnings),
        spont=spont_avg,
        smoothed_spont=sm_spont,
        spont_info=spont_info,
    )
