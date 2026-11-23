"""Baseline-fitted photobleaching prediction (double exp, linear, or mean) for infusion sweeps."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from .data import Recording, Sweep
from .epochs import DFF_FORMULA, MAX_TRIAL_SAMPLES, evaluate_double_exp_offset, fit_double_exp_offset
from .infusions import CONDITIONS, InfusionSweep, ShamSweepCache, load_infusion_sweep
from .pipeline import Preview
from .processing import Processed, checkpoint

BLEACH_MODELS = (
    ("exp2_offset", "Double exp + offset",
     "Non-increasing bi-exponential with constant asymptote: F0(t) = A1 * exp(-(t - t0) / tau1) + A2 * exp(-(t - t0) / tau2) + C (A1, A2 >= 0, tau1 <= tau2, C >= 0)"),
    ("linear", "Linear fit",
     "Ordinary least squares line on saved baseline samples: F0(t) = intercept + slope * (t - t0)"),
    ("mean", "Constant baseline mean",
     "Mean of saved baseline samples with zero slope: F0(t) = mean"),
)
BLEACH_MODEL_DESCRIPTIONS = {key: desc for key, _, desc in BLEACH_MODELS}
BLEACH_MODEL_LABELS = {key: label for key, label, _ in BLEACH_MODELS}
BASELINE_WINDOW_MODES = (
    ("auto_pre_infusion", "Auto pre-infusion"),
    ("manual", "Manual start / end"),
)
BLEACH_SIGNALS = (
    ("dff", "ΔF/F₀ (%)"),
    ("z", "Z-score"),
)
TIME_AXIS_MODES = (
    ("sweep", "Sweep time (s)"),
    ("infusion", "From 1st infusion (s)"),
)
MIN_BASELINE_SAMPLES = {
    "exp2_offset": 10,
    "linear": 2,
    "mean": 2,
}


def _json_float(value) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


@dataclass(frozen=True)
class InfusionBleachParameters:
    model: str = "exp2_offset"
    baseline_window: str = "auto_pre_infusion"
    baseline_start_s: float = 0.0
    baseline_end_s: float = 600.0
    fp_color: str = "red"
    signal: str = "dff"
    time_axis: str = "sweep"
    smooth_s: float = 0.0

    def validate(self) -> None:
        if self.model not in BLEACH_MODEL_DESCRIPTIONS:
            raise ValueError(f"Unknown bleaching model: {self.model}")
        if self.baseline_window not in {key for key, _ in BASELINE_WINDOW_MODES}:
            raise ValueError(f"Unknown baseline window mode: {self.baseline_window}")
        if self.fp_color not in ("red", "green"):
            raise ValueError("Unknown FP color.")
        if self.signal not in {key for key, _ in BLEACH_SIGNALS}:
            raise ValueError("Unknown infusion bleaching display signal.")
        if self.time_axis not in {key for key, _ in TIME_AXIS_MODES}:
            raise ValueError("Unknown time axis mode.")
        if not np.all(np.isfinite([self.baseline_start_s, self.baseline_end_s, self.smooth_s])):
            raise ValueError("Infusion bleaching numeric parameters must be finite.")
        if not (0.0 <= self.baseline_start_s <= 86400.0):
            raise ValueError("Baseline start must be between 0 and 86400 seconds.")
        if not (0.0 < self.baseline_end_s <= 86400.0):
            raise ValueError("Baseline end must be between 0 and 86400 seconds.")
        if self.baseline_window == "manual" and self.baseline_start_s >= self.baseline_end_s:
            raise ValueError("Manual baseline end must be greater than baseline start.")
        if not (0.0 <= self.smooth_s <= 600.0):
            raise ValueError("Smoothing window must be between 0 and 600 seconds.")


def evaluate_bleach_curve(model: str, fit_params: dict[str, float],
                          times_s: np.ndarray, t0_s: float) -> np.ndarray:
    """Evaluate a fitted baseline model (double exp, linear, or mean) at sweep times `times_s`."""
    if model not in BLEACH_MODEL_DESCRIPTIONS:
        raise ValueError(f"Unknown bleaching model: {model}")
    if model == "exp2_offset":
        return evaluate_double_exp_offset(fit_params, times_s, t0_s)
    times = np.asarray(times_s, dtype=float)
    if model == "linear":
        return float(fit_params["intercept"]) + float(fit_params["slope_per_s"]) * (times - float(t0_s))
    return np.full(times.shape, float(fit_params["mean"]), dtype=float)


def smooth_trace(values: np.ndarray, output_hz: float, smooth_s: float) -> np.ndarray | None:
    """Zero-phase NaN-aware centered boxcar smoothing for display; returns None when disabled."""
    if smooth_s <= 0.0:
        return None
    vals = np.asarray(values, dtype=float)
    if not len(vals):
        return vals.copy()
    win = max(1, int(round(float(smooth_s) * float(output_hz)))) | 1
    if win <= 1:
        return vals.copy()
    half = win // 2
    finite = np.isfinite(vals)
    safe = np.where(finite, vals, 0.0)
    csum = np.concatenate(([0.0], np.cumsum(safe)))
    ccnt = np.concatenate(([0], np.cumsum(finite.astype(np.int64))))
    idx = np.arange(len(vals))
    lo = np.maximum(0, idx - half)
    hi = np.minimum(len(vals), idx + half + 1)
    counts = ccnt[hi] - ccnt[lo]
    out = np.full(len(vals), np.nan, dtype=float)
    valid = (counts > 0) & finite
    out[valid] = (csum[hi[valid]] - csum[lo[valid]]) / counts[valid]
    return out


def _fit_baseline_model(u: np.ndarray, y: np.ndarray, model: str, dt: float,
                        cancel=None) -> tuple[dict[str, float], float, float, bool, str]:
    checkpoint(cancel)
    if model == "exp2_offset":
        return fit_double_exp_offset(u, y, dt, cancel)
    mean_y = float(np.mean(y))
    if model == "linear":
        du = u - float(np.mean(u))
        denom = float(np.dot(du, du))
        slope = float(np.dot(du, y - mean_y) / denom) if denom > 0.0 else 0.0
        intercept = float(mean_y - slope * float(np.mean(u)))
        fitted = intercept + slope * u
        sse = float(np.sum((y - fitted) ** 2))
        rmse = float(np.sqrt(max(0.0, sse) / len(y)))
        ss_tot = float(np.sum((y - mean_y) ** 2))
        r2 = float(1.0 - sse / ss_tot) if ss_tot > 1e-24 else np.nan
        return {"intercept": intercept, "slope_per_s": slope}, rmse, r2, True, "ols_linear"
    if model == "mean":
        sse = float(np.sum((y - mean_y) ** 2))
        rmse = float(np.sqrt(max(0.0, sse) / len(y)))
        r2 = 0.0 if sse > 1e-24 else np.nan
        return {"mean": mean_y}, rmse, r2, True, "constant_mean"
    raise ValueError(f"Unknown bleaching model: {model}")


@dataclass
class InfusionBleachAnalysis:
    params: InfusionBleachParameters
    source_h5: Path
    sweep_name: str
    fp_channel: int
    fp_units: str
    syringe_channel: int
    duration_s: float
    output_hz: float
    edge_margin_s: float
    syringe_intervals: np.ndarray
    first_infusion_s: float | None
    time_origin_s: float
    fit_start_s: float
    fit_end_s: float
    fit_samples: int
    fit_params: dict[str, float]
    fit_rmse: float
    fit_r2: float
    time_s: np.ndarray
    envelope: np.ndarray
    predicted_f0: np.ndarray
    dff: np.ndarray
    z_score: np.ndarray
    z_status: str
    baseline_dff_mean: float
    baseline_dff_sd: float
    smoothed_dff: np.ndarray | None
    smoothed_z: np.ndarray | None
    warnings: list[str]
    message: str

    @property
    def display_values(self) -> np.ndarray:
        return self.z_score if self.params.signal == "z" else self.dff

    @property
    def smoothed_display(self) -> np.ndarray | None:
        return self.smoothed_z if self.params.signal == "z" else self.smoothed_dff

    @staticmethod
    def _fmt_tau(tau: float) -> str:
        return f"{tau:.1f} s" if np.isfinite(tau) else "∞"

    def parameter_summary(self) -> str:
        fp = self.fit_params
        if self.params.model == "linear":
            return f"F₀(t₀)={fp['intercept']:.4g}, slope={fp['slope_per_s']:+.3g}/s"
        if self.params.model == "mean":
            return f"F₀={fp['mean']:.4g}"
        return (
            f"A₁={fp['A1']:.4g}, τ₁={self._fmt_tau(fp['tau1_s'])}, "
            f"A₂={fp['A2']:.4g}, τ₂={self._fmt_tau(fp['tau2_s'])}, C={fp['C']:.4g}"
        )

    def metadata(self) -> dict:
        return {
            "parameters": asdict(self.params),
            "model_label": BLEACH_MODEL_LABELS[self.params.model],
            "model_description": BLEACH_MODEL_DESCRIPTIONS[self.params.model],
            "dff_formula": DFF_FORMULA,
            "zscore_formula": "Normalized using the fitted baseline window's ΔF/F₀ mean and sample SD (ddof=1)",
            "source_h5": str(self.source_h5),
            "sweep": self.sweep_name,
            "fp_channel": int(self.fp_channel),
            "fp_units": self.fp_units,
            "syringe_channel": int(self.syringe_channel),
            "actual_output_rate_hz": _json_float(self.output_hz),
            "duration_s": _json_float(self.duration_s),
            "edge_margin_s": _json_float(self.edge_margin_s),
            "first_infusion_s": _json_float(self.first_infusion_s),
            "time_origin_s": _json_float(self.time_origin_s),
            "fit_start_s": _json_float(self.fit_start_s),
            "fit_end_s": _json_float(self.fit_end_s),
            "fit_t0_s": _json_float(self.fit_start_s),
            "fit_samples": int(self.fit_samples),
            "fit_params": {key: _json_float(val) for key, val in self.fit_params.items()},
            "fit_rmse": _json_float(self.fit_rmse),
            "fit_r2": _json_float(self.fit_r2),
            "z_status": self.z_status,
            "baseline_dff_mean": _json_float(self.baseline_dff_mean),
            "baseline_dff_sd": _json_float(self.baseline_dff_sd),
            "warnings": list(self.warnings),
            "message": self.message,
        }


def _fit_sweep_bleach(
    *,
    source_h5: Path,
    sweep_name: str,
    processed: Processed,
    duration: float,
    fp_position: int,
    fp_units: str,
    syringe_position: int,
    syringe_intervals: np.ndarray,
    raw_warnings: list[str],
    params: InfusionBleachParameters,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
    condition_label: str = "",
) -> InfusionBleachAnalysis:
    def _error(msg: str) -> ValueError:
        return ValueError(f"{condition_label}: {msg}" if condition_label else msg)

    checkpoint(cancel)
    margin = processed.edge_margin_s
    times, envelope = processed.time_s, processed.envelope

    intervals = np.asarray(syringe_intervals, dtype=float).reshape(-1, 2)
    usable = intervals[intervals[:, 0] > 0.0] if len(intervals) else np.empty((0, 2))
    first_infusion_s = float(usable[0, 0]) if len(usable) else None

    warnings: list[str] = [w for w in raw_warnings if "syringe" in w]
    if params.baseline_window == "auto_pre_infusion":
        if first_infusion_s is None:
            raise _error(
                "No usable syringe rising edges detected. Switch Baseline to Manual start / end, "
                "or check the syringe channel and pulse threshold."
            )
        fit_start_s = max(margin, params.baseline_start_s)
        fit_end_s = min(first_infusion_s, duration - margin)
    else:
        if params.baseline_end_s > duration + 1e-9 or params.baseline_start_s >= duration:
            raise _error(f"Manual baseline must fall within the sweep duration (0 to {duration:.2f} s).")
        fit_start_s = max(margin, params.baseline_start_s)
        fit_end_s = min(duration - margin, params.baseline_end_s)
        if fit_start_s > params.baseline_start_s + 1e-9 or fit_end_s < params.baseline_end_s - 1e-9:
            warnings.append(f"Clamped manual baseline inside the {margin:g} s filter edges.")

    if fit_end_s <= fit_start_s:
        raise _error(
            f"Baseline end ({fit_end_s:.2f} s) must exceed baseline start ({fit_start_s:.2f} s) "
            f"after excluding {margin:g} s filter edges."
        )

    a, b = np.searchsorted(times, [fit_start_s, fit_end_s])
    fit_samples = int(b - a)
    min_samples = MIN_BASELINE_SAMPLES[params.model]
    if fit_samples < min_samples:
        raise _error(
            f"Need at least {min_samples} baseline samples for {BLEACH_MODEL_LABELS[params.model]} "
            f"(found {fit_samples})."
        )
    y_base = envelope[a:b]
    if not np.all(np.isfinite(y_base)):
        raise _error("Baseline FP contains non-finite values.")
    epsilon = max(1e-12, float(np.median(np.abs(y_base))) * 1e-6)
    if float(np.median(y_base)) <= 0.0 or float(np.max(y_base)) <= epsilon:
        raise _error("Baseline FP envelope must be positive to compute ΔF/F₀.")

    progress(f"Fitting {condition_label.lower()} baseline curve…" if condition_label
             else "Fitting baseline curve…")
    fit_params, fit_rmse, fit_r2, success, opt_msg = _fit_baseline_model(
        times[a:b] - fit_start_s, y_base, params.model, 1.0 / processed.output_hz, cancel
    )
    if not success:
        warnings.append(f"Optimizer reached limit ({opt_msg}); verify fit visually.")

    checkpoint(cancel)
    predicted_f0 = evaluate_bleach_curve(params.model, fit_params, times, fit_start_s)
    if not np.all(np.isfinite(predicted_f0[a:b])) or np.any(predicted_f0[a:b] <= epsilon):
        raise _error("Fitted F₀ is non-positive or non-finite on the baseline window.")

    valid_f0 = np.isfinite(predicted_f0) & (predicted_f0 > epsilon)
    valid_all = np.isfinite(envelope) & valid_f0
    dff = np.full(len(times), np.nan, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        dff[valid_all] = 100.0 * (envelope[valid_all] - predicted_f0[valid_all]) / predicted_f0[valid_all]

    interior = (times >= margin) & (times <= duration - margin)
    if np.any(interior & ~valid_f0):
        warnings.append("Predicted F₀ dropped to near-zero or overflowed outside the baseline; invalid samples are masked.")

    base_dff = dff[a:b]
    base_mean = float(np.mean(base_dff))
    base_sd = float(np.std(base_dff, ddof=1))
    if not np.isfinite(base_sd) or base_sd <= max(1e-12, abs(base_mean) * 1e-9):
        z_status = "zero_baseline_variance"
        z_score = np.full(len(times), np.nan, dtype=float)
        if params.signal == "z":
            warnings.append("Baseline ΔF/F₀ variance is zero; Z-score is unavailable.")
    else:
        z_status = "included"
        z_score = (dff - base_mean) / base_sd

    smoothed_dff = smooth_trace(dff, processed.output_hz, params.smooth_s)
    if z_status == "included":
        smoothed_z = smooth_trace(z_score, processed.output_hz, params.smooth_s)
    else:
        smoothed_z = np.full(len(times), np.nan, dtype=float) if params.smooth_s > 0.0 else None

    if params.time_axis == "infusion":
        if first_infusion_s is None:
            time_origin_s = 0.0
            warnings.append("No usable syringe rising edge found; displaying sweep time.")
        else:
            time_origin_s = first_infusion_s
    else:
        time_origin_s = 0.0

    if params.model == "exp2_offset":
        base_dur = fit_end_s - fit_start_s
        post_dur = max(0.0, duration - margin - fit_end_s)
        amp_floor = 1e-6 * max(1.0, float(np.median(y_base)))
        active_taus = [
            fit_params[tk]
            for ak, tk in (("A1", "tau1_s"), ("A2", "tau2_s"))
            if fit_params[ak] > amp_floor and np.isfinite(fit_params[tk])
        ]
        if post_dur > base_dur and any(tau > base_dur for tau in active_taus):
            warnings.append("Note: fitted τ exceeds the baseline duration; long-horizon extrapolation carries higher uncertainty.")

    message = " ".join(warnings) if warnings else ""
    return InfusionBleachAnalysis(
        params=params,
        source_h5=source_h5,
        sweep_name=sweep_name,
        fp_channel=fp_position,
        fp_units=fp_units,
        syringe_channel=syringe_position,
        duration_s=duration,
        output_hz=processed.output_hz,
        edge_margin_s=margin,
        syringe_intervals=intervals.copy(),
        first_infusion_s=first_infusion_s,
        time_origin_s=time_origin_s,
        fit_start_s=fit_start_s,
        fit_end_s=fit_end_s,
        fit_samples=fit_samples,
        fit_params=fit_params,
        fit_rmse=fit_rmse,
        fit_r2=fit_r2,
        time_s=times,
        envelope=envelope,
        predicted_f0=predicted_f0,
        dff=dff,
        z_score=z_score,
        z_status=z_status,
        baseline_dff_mean=base_mean,
        baseline_dff_sd=base_sd,
        smoothed_dff=smoothed_dff,
        smoothed_z=smoothed_z,
        warnings=warnings,
        message=message,
    )


def analyze_infusion_bleach(preview: Preview, params: InfusionBleachParameters,
                            cancel: Callable[[], bool] | None = None,
                            progress: Callable[[str], None] = lambda _: None) -> InfusionBleachAnalysis:
    params.validate()
    checkpoint(cancel)
    green = params.fp_color == "green"
    processed = preview.green_processed if green else preview.processed
    if processed is None:
        raise ValueError("Enable Process green FP and Load / Apply parameters before fitting green FP.")
    raw, processing = preview.raw, preview.params
    fp_position = processing.green_channel if green else processing.fp_channel
    fp_units = raw.recording.units[fp_position - 1]
    return _fit_sweep_bleach(
        source_h5=raw.recording.path,
        sweep_name=raw.sweep.name,
        processed=processed,
        duration=raw.duration,
        fp_position=fp_position,
        fp_units=fp_units,
        syringe_position=processing.syringe_channel,
        syringe_intervals=raw.syringe_intervals,
        raw_warnings=[w for w in raw.warnings if "syringe" in w],
        params=params,
        cancel=cancel,
        progress=progress,
    )


@dataclass(frozen=True)
class InfusionBleachComparisonParameters:
    model: str = "exp2_offset"
    baseline_window: str = "auto_pre_infusion"
    baseline_start_s: float = 0.0
    baseline_end_s: float = 600.0
    fp_color: str = "red"
    signal: str = "dff"
    time_axis: str = "infusion"
    smooth_s: float = 0.0
    show_difference: bool = False

    def to_bleach_params(self) -> InfusionBleachParameters:
        return InfusionBleachParameters(
            model=self.model,
            baseline_window=self.baseline_window,
            baseline_start_s=self.baseline_start_s,
            baseline_end_s=self.baseline_end_s,
            fp_color=self.fp_color,
            signal=self.signal,
            time_axis=self.time_axis,
            smooth_s=self.smooth_s,
        )

    def validate(self) -> None:
        self.to_bleach_params().validate()
        if type(self.show_difference) is not bool:
            raise ValueError("Show Drug - Sham option must be a boolean.")


@dataclass
class BleachDifference:
    time_s: np.ndarray
    output_hz: float
    drug_dff: np.ndarray
    sham_dff: np.ndarray
    dff_diff: np.ndarray
    drug_z: np.ndarray
    sham_z: np.ndarray
    z_diff: np.ndarray
    z_status: str
    smoothed_dff_diff: np.ndarray | None
    smoothed_z_diff: np.ndarray | None
    filter_edge: np.ndarray

    def display_values(self, signal: str) -> np.ndarray:
        return self.z_diff if signal == "z" else self.dff_diff

    def smoothed_display(self, signal: str) -> np.ndarray | None:
        return self.smoothed_z_diff if signal == "z" else self.smoothed_dff_diff


def _interp_masked(grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linearly interpolate y(x) onto grid, masking out-of-range and non-finite brackets."""
    out = np.full(len(grid), np.nan, dtype=float)
    if not len(grid) or not len(x):
        return out
    in_bounds = (grid >= x[0] - 1e-12) & (grid <= x[-1] + 1e-12)
    if not np.any(in_bounds):
        return out
    g = grid[in_bounds]
    if len(x) == 1:
        val = float(y[0])
        if np.isfinite(val):
            out[in_bounds] = val
        return out
    idx = np.searchsorted(x, g, side="right")
    lo = np.clip(idx - 1, 0, len(x) - 2)
    hi = lo + 1
    x_lo, x_hi = x[lo], x[hi]
    y_lo, y_hi = y[lo], y[hi]
    exact_lo = np.isclose(g, x_lo, rtol=0.0, atol=1e-11)
    exact_hi = np.isclose(g, x_hi, rtol=0.0, atol=1e-11)
    valid_exact_lo = exact_lo & np.isfinite(y_lo)
    valid_exact_hi = exact_hi & np.isfinite(y_hi)
    valid_both = np.isfinite(y_lo) & np.isfinite(y_hi)

    vals = np.full(len(g), np.nan, dtype=float)
    vals[valid_exact_lo] = y_lo[valid_exact_lo]
    vals[valid_exact_hi] = y_hi[valid_exact_hi]
    interp_mask = valid_both & ~exact_lo & ~exact_hi
    denom = x_hi[interp_mask] - x_lo[interp_mask]
    frac = np.where(denom > 0.0, (g[interp_mask] - x_lo[interp_mask]) / denom, 0.0)
    vals[interp_mask] = y_lo[interp_mask] + frac * (y_hi[interp_mask] - y_lo[interp_mask])
    out[in_bounds] = vals
    return out


def _compute_bleach_difference(
    drug: InfusionBleachAnalysis,
    sham: InfusionBleachAnalysis,
    smooth_s: float,
    cancel: Callable[[], bool] | None = None,
) -> tuple[BleachDifference | None, list[str]]:
    checkpoint(cancel)
    x_drug = drug.time_s - drug.time_origin_s
    x_sham = sham.time_s - sham.time_origin_s
    if not len(x_drug) or not len(x_sham):
        return None, ["Drug and sham sweeps do not overlap on the selected time axis; Drug − Sham difference unavailable."]
    overlap_start = max(float(x_drug[0]), float(x_sham[0]))
    overlap_end = min(float(x_drug[-1]), float(x_sham[-1]))
    if overlap_end <= overlap_start:
        return None, ["Drug and sham sweeps do not overlap on the selected time axis; Drug − Sham difference unavailable."]

    rate = min(float(drug.output_hz), float(sham.output_hz))
    n_start = int(np.ceil(overlap_start * rate - 1e-9))
    n_end = int(np.floor(overlap_end * rate + 1e-9))
    if n_end < n_start:
        return None, ["Drug and sham sweeps do not overlap on the selected time axis; Drug − Sham difference unavailable."]
    count = n_end - n_start + 1
    if count > MAX_TRIAL_SAMPLES:
        raise ValueError("Bleaching comparison window exceeds sample budget; reduce FP output rate.")
    grid = np.arange(n_start, n_end + 1, dtype=float) / rate
    if grid[0] < overlap_start:
        grid[0] = overlap_start
    if grid[-1] > overlap_end:
        grid[-1] = overlap_end

    checkpoint(cancel)
    drug_dff = _interp_masked(grid, x_drug, drug.dff)
    sham_dff = _interp_masked(grid, x_sham, sham.dff)
    dff_diff = drug_dff - sham_dff

    warnings: list[str] = []
    if drug.z_status == "included" and sham.z_status == "included":
        drug_z = _interp_masked(grid, x_drug, drug.z_score)
        sham_z = _interp_masked(grid, x_sham, sham.z_score)
        z_diff = drug_z - sham_z
        z_status = "included"
    else:
        drug_z = _interp_masked(grid, x_drug, drug.z_score) if drug.z_status == "included" else np.full(len(grid), np.nan)
        sham_z = _interp_masked(grid, x_sham, sham.z_score) if sham.z_status == "included" else np.full(len(grid), np.nan)
        z_diff = np.full(len(grid), np.nan, dtype=float)
        z_status = "zero_baseline_variance"

    drug_left = drug.edge_margin_s - drug.time_origin_s
    drug_right = drug.duration_s - drug.edge_margin_s - drug.time_origin_s
    sham_left = sham.edge_margin_s - sham.time_origin_s
    sham_right = sham.duration_s - sham.edge_margin_s - sham.time_origin_s
    filter_edge = (grid < drug_left) | (grid > drug_right) | (grid < sham_left) | (grid > sham_right)

    checkpoint(cancel)
    smoothed_dff_diff = smooth_trace(dff_diff, rate, smooth_s)
    if z_status == "included":
        smoothed_z_diff = smooth_trace(z_diff, rate, smooth_s)
    else:
        smoothed_z_diff = np.full(len(grid), np.nan, dtype=float) if smooth_s > 0.0 else None

    return (
        BleachDifference(
            time_s=grid,
            output_hz=rate,
            drug_dff=drug_dff,
            sham_dff=sham_dff,
            dff_diff=dff_diff,
            drug_z=drug_z,
            sham_z=sham_z,
            z_diff=z_diff,
            z_status=z_status,
            smoothed_dff_diff=smoothed_dff_diff,
            smoothed_z_diff=smoothed_z_diff,
            filter_edge=filter_edge,
        ),
        warnings,
    )


@dataclass
class InfusionBleachComparison:
    params: InfusionBleachComparisonParameters
    time_axis_effective: str
    conditions: dict[str, InfusionBleachAnalysis]
    difference: BleachDifference | None
    warnings: list[str]
    message: str

    def metadata(self) -> dict:
        diff = self.difference
        diff_meta = (
            {
                "overlap_start_s": _json_float(diff.time_s[0]),
                "overlap_end_s": _json_float(diff.time_s[-1]),
                "output_rate_hz": _json_float(diff.output_hz),
                "samples": int(len(diff.time_s)),
                "z_status": diff.z_status,
                "csv": "infusion_bleach_comparison_difference.csv",
            }
            if diff is not None
            else None
        )
        return {
            "parameters": asdict(self.params),
            "model_label": BLEACH_MODEL_LABELS[self.params.model],
            "model_description": BLEACH_MODEL_DESCRIPTIONS[self.params.model],
            "dff_formula": DFF_FORMULA,
            "zscore_formula": "Normalized using each sweep's own fitted baseline window ΔF/F₀ mean and sample SD (ddof=1)",
            "time_axis_effective": self.time_axis_effective,
            "conditions": {
                key: {
                    **analysis.metadata(),
                    "trace_csv": f"infusion_bleach_comparison_{key}.csv",
                }
                for key, analysis in self.conditions.items()
            },
            "difference": diff_meta,
            "warnings": list(self.warnings),
            "message": self.message,
        }


def compare_infusion_bleach(
    preview: Preview,
    params: InfusionBleachComparisonParameters,
    sham: tuple[Recording, Sweep] | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
    sham_cache: ShamSweepCache | None = None,
) -> InfusionBleachComparison:
    params.validate()
    checkpoint(cancel)
    raw, processing = preview.raw, preview.params
    green = params.fp_color == "green"
    drug_fp = preview.green_processed if green else preview.processed
    if drug_fp is None:
        raise ValueError("Enable Process green FP and Load / Apply parameters before fitting green FP.")
    fp_position = processing.green_channel if green else processing.fp_channel
    bleach_params = params.to_bleach_params()

    if sham is not None:
        sham_rec, sham_sweep_info = sham
        if sham_rec.path == raw.recording.path and sham_sweep_info.name == raw.sweep.name:
            raise ValueError("Choose a different sweep or file for sham.")

    drug_analysis = _fit_sweep_bleach(
        source_h5=raw.recording.path,
        sweep_name=raw.sweep.name,
        processed=drug_fp,
        duration=raw.duration,
        fp_position=fp_position,
        fp_units=raw.recording.units[fp_position - 1],
        syringe_position=processing.syringe_channel,
        syringe_intervals=raw.syringe_intervals,
        raw_warnings=[w for w in raw.warnings if "syringe" in w],
        params=bleach_params,
        cancel=cancel,
        progress=progress,
        condition_label="Drug",
    )
    conditions: dict[str, InfusionBleachAnalysis] = {"drug": drug_analysis}

    if sham is not None:
        sham_rec, sham_sweep_info = sham
        sham_sweep: InfusionSweep = (
            sham_cache.get(sham_rec, sham_sweep_info, processing, params.fp_color, cancel, progress)
            if sham_cache is not None
            else load_infusion_sweep(sham_rec, sham_sweep_info, processing, params.fp_color, cancel, progress)
        )
        sham_analysis = _fit_sweep_bleach(
            source_h5=sham_sweep.recording.path,
            sweep_name=sham_sweep.sweep.name,
            processed=sham_sweep.fp,
            duration=sham_sweep.duration,
            fp_position=sham_sweep.fp_position,
            fp_units=sham_sweep.units,
            syringe_position=sham_sweep.syringe_position,
            syringe_intervals=sham_sweep.intervals,
            raw_warnings=sham_sweep.warnings,
            params=bleach_params,
            cancel=cancel,
            progress=progress,
            condition_label="Sham",
        )
        conditions["sham"] = sham_analysis

    extra_warnings: list[str] = []
    if params.time_axis == "infusion":
        if "sham" in conditions:
            drug_res, sham_res = conditions["drug"], conditions["sham"]
            if drug_res.first_infusion_s is not None and sham_res.first_infusion_s is not None:
                time_axis_effective = "infusion"
            else:
                drug_res.time_origin_s = 0.0
                sham_res.time_origin_s = 0.0
                for cond in (drug_res, sham_res):
                    cond.warnings = [w for w in cond.warnings if "displaying sweep time" not in w]
                    cond.message = " ".join(cond.warnings)
                time_axis_effective = "sweep"
                extra_warnings.append(
                    "Both sweeps require a usable syringe rising edge for infusion-aligned comparison; displaying sweep time."
                )
        else:
            time_axis_effective = "infusion" if conditions["drug"].first_infusion_s is not None else "sweep"
    else:
        time_axis_effective = "sweep"

    difference: BleachDifference | None = None
    if "sham" in conditions:
        difference, diff_warnings = _compute_bleach_difference(
            conditions["drug"], conditions["sham"], params.smooth_s, cancel
        )
        extra_warnings.extend(diff_warnings)

    combined_warnings: list[str] = []
    for key, label, _ in CONDITIONS:
        cond = conditions.get(key)
        if cond is None:
            continue
        for warning in cond.warnings:
            tagged = f"{label}: {warning}"
            if tagged not in combined_warnings:
                combined_warnings.append(tagged)
    for warning in extra_warnings:
        if warning not in combined_warnings:
            combined_warnings.append(warning)

    return InfusionBleachComparison(
        params=params,
        time_axis_effective=time_axis_effective,
        conditions=conditions,
        difference=difference,
        warnings=combined_warnings,
        message=" ".join(combined_warnings),
    )
