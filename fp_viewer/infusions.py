"""Analyze drug and sham infusions on their independent WaveSurfer clocks."""
from dataclasses import asdict, dataclass, replace

import numpy as np

from .data import Recording, Sweep, read_infusion_channels, read_infusion_ttl_channels
from .epochs import (
    BASELINE_METHOD,
    Average,
    average,
    epoch_grid,
    evaluate_double_exp_offset,
    evaluate_f0,
    fit_double_exp_offset,
    fit_epoch,
)
from .pipeline import Preview
from .processing import Parameters, Processed, checkpoint, demodulate, extract_interleaved_ttl, uses_ao_schedule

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
        if fp.ttl_info and fp.ttl_info.warnings:
            warnings = [*warnings, *fp.ttl_info.warnings]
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
