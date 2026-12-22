"""Baseline-fitted photobleaching prediction (double exp, linear, or mean) for infusion sweeps."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from .data import Recording, Sweep
from .epochs import (
    DFF_FORMULA,
    FP_SIGNALS,
    MAX_TRIAL_SAMPLES,
    SpontaneousPeakInfo,
    detect_spontaneous_peaks,
    evaluate_double_exp_offset,
    fit_double_exp_offset,
    smooth_trace,
    validate_spont_params,
)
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
CONTROL_SCALING_MODES = (
    ("proportional", "Proportional (α·B)",
     "Scale the mouse's control bleaching curve proportionally through zero on the treatment sweep's pre-infusion baseline: F0(t) = α · B(t) (α > 0)"),
    ("affine", "Constrained affine (a·B + c)",
     "Fit both scale and constant offset on the treatment sweep's pre-infusion baseline with physical non-negativity constraints: F0(t) = a · B(t) + c (a >= 0, F0(t) > 0 across sweep)"),
)
CONTROL_SCALING_LABELS = {key: label for key, label, _ in CONTROL_SCALING_MODES}
CONTROL_SCALING_DESCRIPTIONS = {key: desc for key, _, desc in CONTROL_SCALING_MODES}
CONTROL_ALIGN_MODES = (
    ("sweep", "WaveSurfer onset (t = 0)",
     "Align the control bleaching curve B(t) to WaveSurfer recording start (t = 0) so photobleaching matches LED illumination time even when infusion delays differ; normalized traces still align to 1st infusion."),
    ("infusion", "1st infusion onset",
     "Align the control bleaching curve B(t) to each sweep's 1st infusion onset (t_rel = t - t_infusion)."),
)
CONTROL_ALIGN_LABELS = {key: label for key, label, _ in CONTROL_ALIGN_MODES}
CONTROL_ALIGN_DESCRIPTIONS = {key: desc for key, _, desc in CONTROL_ALIGN_MODES}
BASELINE_WINDOW_MODES = (
    ("auto_pre_infusion", "Auto pre-infusion (0 → 1st inf)"),
    ("before_infusion", "Before 1st infusion (rel)"),
    ("manual", "Manual sweep time"),
)
BLEACH_SIGNALS = FP_SIGNALS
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
    baseline_rel_start_s: float = -600.0
    baseline_rel_end_s: float = 0.0
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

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
        if not np.all(np.isfinite([
            self.baseline_start_s, self.baseline_end_s,
            self.baseline_rel_start_s, self.baseline_rel_end_s, self.smooth_s,
        ])):
            raise ValueError("Infusion bleaching numeric parameters must be finite.")
        if not (0.0 <= self.baseline_start_s <= 86400.0):
            raise ValueError("Baseline start must be between 0 and 86400 seconds.")
        if not (0.0 < self.baseline_end_s <= 86400.0):
            raise ValueError("Baseline end must be between 0 and 86400 seconds.")
        if self.baseline_window == "manual" and self.baseline_start_s >= self.baseline_end_s:
            raise ValueError("Manual baseline end must be greater than baseline start.")
        if not (-86400.0 <= self.baseline_rel_start_s < 0.0):
            raise ValueError("Pre-infusion baseline start must be negative (between -86400 and 0 seconds before 1st infusion).")
        if not (-86400.0 < self.baseline_rel_end_s <= 0.0):
            raise ValueError("Pre-infusion baseline end must be between -86400 and 0 seconds relative to 1st infusion.")
        if self.baseline_window == "before_infusion" and self.baseline_rel_start_s >= self.baseline_rel_end_s:
            raise ValueError("Pre-infusion baseline end must be greater than baseline start (e.g., -600 s to 0 s).")
        if not (0.0 <= self.smooth_s <= 600.0):
            raise ValueError("Smoothing window must be between 0 and 600 seconds.")
        validate_spont_params(self.spont_min_height_pct, self.spont_top_pct, self.spont_min_distance_s)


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
    control_detrended: bool = False
    control_source: str = ""
    control_scale: float | None = None
    control_offset: float | None = None
    control_scaling: str = ""
    control_align: str = ""
    spont_norm: np.ndarray | None = None
    spont_status: str = ""
    spont_info: SpontaneousPeakInfo | None = None
    smoothed_spont: np.ndarray | None = None

    @property
    def display_values(self) -> np.ndarray:
        if self.params.signal == "z":
            return self.z_score
        if self.params.signal == "spont_peak":
            return self.spont_norm if self.spont_norm is not None else np.full(len(self.dff), np.nan, dtype=float)
        return self.dff

    @property
    def smoothed_display(self) -> np.ndarray | None:
        if self.params.signal == "z":
            return self.smoothed_z
        if self.params.signal == "spont_peak":
            return self.smoothed_spont
        return self.smoothed_dff

    @staticmethod
    def _fmt_tau(tau: float) -> str:
        return f"{tau:.1f} s" if np.isfinite(tau) else "∞"

    def parameter_summary(self) -> str:
        fp = self.fit_params
        if not fp:
            if self.control_scale is not None:
                if self.control_scaling == "affine" and self.control_offset is not None:
                    return f"Control curve {self.control_scale:.4g}·B {self.control_offset:+.4g}"
                return f"Control curve ×{self.control_scale:.4g}"
            return "Control curve"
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
            "control_detrended": bool(self.control_detrended),
            "control_source": self.control_source,
            "control_scale": _json_float(self.control_scale),
            "control_offset": _json_float(self.control_offset),
            "control_scaling": self.control_scaling,
            "control_align": self.control_align,
            "z_status": self.z_status,
            "baseline_dff_mean": _json_float(self.baseline_dff_mean),
            "baseline_dff_sd": _json_float(self.baseline_dff_sd),
            "spont_status": self.spont_status,
            "spontaneous_peak_norm": self.spont_info.metadata() if self.spont_info is not None else None,
            "warnings": list(self.warnings),
            "message": self.message,
        }


def _resolve_baseline_window(
    duration: float,
    margin: float,
    first_infusion_s: float | None,
    params: InfusionBleachParameters,
    error_fn: Callable[[str], ValueError],
) -> tuple[float, float, list[str]]:
    extra_warnings: list[str] = []
    if params.baseline_window == "auto_pre_infusion":
        if first_infusion_s is None:
            raise error_fn(
                "No usable syringe rising edges detected. Switch Baseline to Manual sweep time, "
                "or check the syringe channel and pulse threshold."
            )
        fit_start_s = max(margin, params.baseline_start_s)
        fit_end_s = min(first_infusion_s, duration - margin)
    elif params.baseline_window == "before_infusion":
        if first_infusion_s is None:
            raise error_fn(
                "No usable syringe rising edges detected. Switch Baseline to Manual sweep time, "
                "or check the syringe channel and pulse threshold."
            )
        raw_start = float(first_infusion_s) + float(params.baseline_rel_start_s)
        raw_end = float(first_infusion_s) + float(params.baseline_rel_end_s)
        if raw_end <= margin:
            raise error_fn(
                f"Pre-infusion baseline [{params.baseline_rel_start_s:g}, {params.baseline_rel_end_s:g}) s "
                f"falls before valid sweep start (1st infusion at {first_infusion_s:.2f} s, filter edge {margin:g} s)."
            )
        fit_start_s = max(margin, raw_start)
        fit_end_s = min(duration - margin, raw_end)
        if fit_start_s > raw_start + 1e-9 or fit_end_s < raw_end - 1e-9:
            extra_warnings.append(
                f"Clamped pre-infusion baseline [{params.baseline_rel_start_s:g}, {params.baseline_rel_end_s:g}) s "
                f"to available sweep range [{fit_start_s:.2f}, {fit_end_s:.2f}) s."
            )
    else:
        if params.baseline_end_s > duration + 1e-9 or params.baseline_start_s >= duration:
            raise error_fn(f"Manual baseline must fall within the sweep duration (0 to {duration:.2f} s).")
        fit_start_s = max(margin, params.baseline_start_s)
        fit_end_s = min(duration - margin, params.baseline_end_s)
        if fit_start_s > params.baseline_start_s + 1e-9 or fit_end_s < params.baseline_end_s - 1e-9:
            extra_warnings.append(f"Clamped manual baseline inside the {margin:g} s filter edges.")

    if fit_end_s <= fit_start_s:
        raise error_fn(
            f"Baseline end ({fit_end_s:.2f} s) must exceed baseline start ({fit_start_s:.2f} s) "
            f"after excluding {margin:g} s filter edges."
        )
    return fit_start_s, fit_end_s, extra_warnings


def _finalize_bleach_analysis(
    *,
    source_h5: Path,
    sweep_name: str,
    processed: Processed,
    duration: float,
    fp_position: int,
    fp_units: str,
    syringe_position: int,
    intervals: np.ndarray,
    first_infusion_s: float | None,
    params: InfusionBleachParameters,
    fit_start_s: float,
    fit_end_s: float,
    fit_samples: int,
    fit_params: dict[str, float],
    fit_rmse: float,
    fit_r2: float,
    predicted_f0: np.ndarray,
    base_a: int,
    base_b: int,
    epsilon: float,
    warnings: list[str],
    control_detrended: bool = False,
    control_source: str = "",
    control_scale: float | None = None,
    control_offset: float | None = None,
    control_scaling: str = "",
    control_align: str = "",
) -> InfusionBleachAnalysis:
    margin = processed.edge_margin_s
    times, envelope = processed.time_s, processed.envelope
    valid_f0 = np.isfinite(predicted_f0) & (predicted_f0 > epsilon)
    valid_all = np.isfinite(envelope) & valid_f0
    dff = np.full(len(times), np.nan, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        dff[valid_all] = 100.0 * (envelope[valid_all] - predicted_f0[valid_all]) / predicted_f0[valid_all]

    interior = (times >= margin) & (times <= duration - margin)
    if np.any(interior & ~valid_f0):
        warnings.append("Predicted F₀ dropped to near-zero or overflowed outside the baseline; invalid samples are masked.")

    base_dff = dff[base_a:base_b]
    base_mean = float(np.mean(base_dff)) if len(base_dff) else np.nan
    base_sd = float(np.std(base_dff, ddof=1)) if len(base_dff) >= 2 else np.nan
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

    base_mask = np.zeros(len(times), dtype=bool)
    base_mask[base_a:base_b] = True
    spont_info = detect_spontaneous_peaks(
        times,
        dff,
        processed.output_hz,
        baseline_mask=base_mask,
        min_height_pct=params.spont_min_height_pct,
        top_pct=params.spont_top_pct,
        min_distance_s=params.spont_min_distance_s,
        baseline_source=f"Pre-infusion baseline [{fit_start_s:.1f}, {fit_end_s:.1f}) s",
    )
    spont_status = spont_info.status
    if spont_info.usable:
        spont_norm = dff / float(spont_info.a_ref_pct)
        smoothed_spont = smooth_trace(spont_norm, processed.output_hz, params.smooth_s)
    else:
        spont_norm = np.full(len(times), np.nan, dtype=float)
        smoothed_spont = np.full(len(times), np.nan, dtype=float) if params.smooth_s > 0.0 else None
        if params.signal == "spont_peak":
            warnings.extend(spont_info.warnings)
    if params.signal == "spont_peak" and spont_info.usable and spont_info.warnings:
        warnings.extend(spont_info.warnings)

    if params.time_axis == "infusion":
        if first_infusion_s is None:
            time_origin_s = 0.0
            warnings.append("No usable syringe rising edge found; displaying sweep time.")
        else:
            time_origin_s = first_infusion_s
    else:
        time_origin_s = 0.0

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
        control_detrended=control_detrended,
        control_source=control_source,
        control_scale=control_scale,
        control_offset=control_offset,
        control_scaling=control_scaling,
        control_align=control_align,
        spont_norm=spont_norm,
        spont_status=spont_status,
        spont_info=spont_info,
        smoothed_spont=smoothed_spont,
    )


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
    control_align: str = "sweep",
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
    fit_start_s, fit_end_s, win_warnings = _resolve_baseline_window(duration, margin, first_infusion_s, params, _error)
    warnings.extend(win_warnings)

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

    return _finalize_bleach_analysis(
        source_h5=source_h5,
        sweep_name=sweep_name,
        processed=processed,
        duration=duration,
        fp_position=fp_position,
        fp_units=fp_units,
        syringe_position=syringe_position,
        intervals=intervals,
        first_infusion_s=first_infusion_s,
        params=params,
        fit_start_s=fit_start_s,
        fit_end_s=fit_end_s,
        fit_samples=fit_samples,
        fit_params=fit_params,
        fit_rmse=fit_rmse,
        fit_r2=fit_r2,
        predicted_f0=predicted_f0,
        base_a=a,
        base_b=b,
        epsilon=epsilon,
        warnings=warnings,
    )


def _fit_full_sweep_control_bleach(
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
    control_align: str = "sweep",
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
    condition_label: str = "",
) -> InfusionBleachAnalysis:
    """Fit Double exp + offset across the full interior of a mouse's control sweep."""
    def _error(msg: str) -> ValueError:
        return ValueError(f"{condition_label}: {msg}" if condition_label else msg)

    checkpoint(cancel)
    eff_params = replace(params, model="exp2_offset")
    margin = processed.edge_margin_s
    times, envelope = processed.time_s, processed.envelope
    intervals = np.asarray(syringe_intervals, dtype=float).reshape(-1, 2)
    usable = intervals[intervals[:, 0] > 0.0] if len(intervals) else np.empty((0, 2))
    first_infusion_s = float(usable[0, 0]) if len(usable) else None
    if first_infusion_s is None:
        raise _error("No usable syringe rising edge; control infusion-aligned bleaching unavailable.")

    warnings: list[str] = [w for w in raw_warnings if "syringe" in w]
    fit_start_s = float(margin)
    fit_end_s = float(duration - margin)
    if fit_end_s <= fit_start_s:
        raise _error("Sweep duration is too short after excluding filter edges.")
    a, b = np.searchsorted(times, [fit_start_s, fit_end_s])
    fit_samples = int(b - a)
    min_samples = MIN_BASELINE_SAMPLES["exp2_offset"]
    if fit_samples < min_samples:
        raise _error(f"Need at least {min_samples} interior samples for full-sweep control fit (found {fit_samples}).")
    y_full = envelope[a:b]
    if not np.all(np.isfinite(y_full)):
        raise _error("Control sweep FP contains non-finite values inside interior fit window.")
    epsilon = max(1e-12, float(np.median(np.abs(y_full))) * 1e-6)
    if float(np.median(y_full)) <= 0.0 or float(np.max(y_full)) <= epsilon:
        raise _error("Control sweep FP envelope must be positive to compute ΔF/F₀.")

    progress(f"Fitting full-sweep control double exp ({condition_label or sweep_name})…")
    fit_params, fit_rmse, fit_r2, success, opt_msg = fit_double_exp_offset(
        times[a:b] - fit_start_s, y_full, 1.0 / processed.output_hz, cancel
    )
    if not success:
        warnings.append(f"Control optimizer reached limit ({opt_msg}); verify fit visually.")

    checkpoint(cancel)
    predicted_f0 = evaluate_double_exp_offset(fit_params, times, fit_start_s)
    if not np.all(np.isfinite(predicted_f0[a:b])) or np.any(predicted_f0[a:b] <= epsilon):
        raise _error("Control full-sweep fitted F₀ is non-positive or non-finite.")

    base_start, base_end, win_warnings = _resolve_baseline_window(
        duration, margin, first_infusion_s, eff_params, _error
    )
    warnings.extend(win_warnings)
    base_a, base_b = np.searchsorted(times, [base_start, base_end])

    return _finalize_bleach_analysis(
        source_h5=source_h5,
        sweep_name=sweep_name,
        processed=processed,
        duration=duration,
        fp_position=fp_position,
        fp_units=fp_units,
        syringe_position=syringe_position,
        intervals=intervals,
        first_infusion_s=first_infusion_s,
        params=eff_params,
        fit_start_s=fit_start_s,
        fit_end_s=fit_end_s,
        fit_samples=fit_samples,
        fit_params=fit_params,
        fit_rmse=fit_rmse,
        fit_r2=fit_r2,
        predicted_f0=predicted_f0,
        base_a=base_a,
        base_b=base_b,
        epsilon=epsilon,
        warnings=warnings,
        control_detrended=True,
        control_source=f"{condition_label} (full-sweep double exp)" if condition_label else "Control (full-sweep double exp)",
        control_scale=1.0,
        control_offset=0.0,
        control_scaling="",
        control_align=control_align,
    )


def _fit_constrained_affine(
    b_base: np.ndarray,
    y_base: np.ndarray,
    b_min: float,
    min_f0: float = 0.0,
) -> tuple[float, float, str | None]:
    """Minimize ||y_base - (a*b_base + c)||^2 subject to a >= 0 and a*b_min + c >= min_f0."""
    b_lo = max(0.0, float(b_min))
    f_lo = max(0.0, float(min_f0))
    mean_b = float(np.mean(b_base))
    mean_y = float(np.mean(y_base))
    db = b_base - mean_b
    var_b = float(np.dot(db, db))

    if var_b > 1e-18:
        a_ols = float(np.dot(db, y_base - mean_y) / var_b)
        c_ols = float(mean_y - a_ols * mean_b)
        if np.isfinite(a_ols) and np.isfinite(c_ols) and a_ols >= 0.0 and (a_ols * b_lo + c_ols) >= f_lo:
            return a_ols, c_ols, None

    # Active-set boundary candidates on {a >= 0, a*b_lo + c >= f_lo}
    c_slope = max(f_lo, mean_y)
    sse_slope = float(np.sum((y_base - c_slope) ** 2))
    best = (0.0, c_slope, "slope", sse_slope)

    d = b_base - b_lo
    dd = float(np.dot(d, d))
    if dd > 1e-18:
        a_floor = max(0.0, float(np.dot(y_base - f_lo, d) / dd))
        if a_floor > 0.0:
            c_floor = f_lo - a_floor * b_lo
            sse_floor = float(np.sum((y_base - (a_floor * b_base + c_floor)) ** 2))
            if sse_floor < best[3]:
                best = (a_floor, c_floor, "floor", sse_floor)

    return float(best[0]), float(best[1]), best[2]


def _apply_control_bleach_to_sweep(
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
    control_analyses: list[InfusionBleachAnalysis],
    control_label: str,
    control_scaling: str = "proportional",
    control_align: str = "sweep",
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
    condition_label: str = "",
) -> InfusionBleachAnalysis:
    """Detrend a treatment sweep using a proportionally or constrained-affine scaled control double-exp curve."""
    def _error(msg: str) -> ValueError:
        return ValueError(f"{condition_label}: {msg}" if condition_label else msg)

    checkpoint(cancel)
    if control_scaling not in CONTROL_SCALING_LABELS:
        raise _error(f"Unknown control scaling mode: {control_scaling}")
    if control_align not in CONTROL_ALIGN_LABELS:
        raise _error(f"Unknown control alignment mode: {control_align}")
    if not control_analyses:
        raise _error("No valid control sweep available for this mouse.")
    eff_params = replace(params, model="exp2_offset")
    margin = processed.edge_margin_s
    times, envelope = processed.time_s, processed.envelope
    intervals = np.asarray(syringe_intervals, dtype=float).reshape(-1, 2)
    usable = intervals[intervals[:, 0] > 0.0] if len(intervals) else np.empty((0, 2))
    first_infusion_s = float(usable[0, 0]) if len(usable) else None
    if first_infusion_s is None:
        raise _error("No usable syringe rising edge; infusion onset alignment unavailable.")

    warnings: list[str] = [w for w in raw_warnings if "syringe" in w]
    base_start, base_end, win_warnings = _resolve_baseline_window(
        duration, margin, first_infusion_s, eff_params, _error
    )
    warnings.extend(win_warnings)
    if eff_params.baseline_window == "manual" and base_end > first_infusion_s + 1e-6:
        warnings.append(
            f"Note: manual baseline end ({base_end:.1f} s) extends past 1st infusion onset ({first_infusion_s:.1f} s); "
            "verify the baseline excludes post-infusion response."
        )
    a, b = np.searchsorted(times, [base_start, base_end])
    fit_samples = int(b - a)
    if fit_samples < 2:
        raise _error(f"Need at least 2 baseline samples to scale control curve (found {fit_samples}).")
    y_base = envelope[a:b]
    if not np.all(np.isfinite(y_base)):
        raise _error("Baseline FP contains non-finite values.")
    epsilon = max(1e-12, float(np.median(np.abs(y_base))) * 1e-6)
    if float(np.median(y_base)) <= 0.0 or float(np.max(y_base)) <= epsilon:
        raise _error("Baseline FP envelope must be positive to compute ΔF/F₀.")

    progress(f"Scaling control bleaching curve ({condition_label or sweep_name})…")
    rel_t = times - first_infusion_s
    interior_mask = (times >= margin) & (times <= duration - margin)
    norm_curves: list[np.ndarray] = []
    f_at_ref_list: list[float] = []
    extrap_noted = False
    sweep_ref_t = max(float(ctrl.fit_start_s) for ctrl in control_analyses)
    for ctrl in control_analyses:
        checkpoint(cancel)
        if control_align == "sweep":
            t_ctrl = times
            ref_t = sweep_ref_t
        else:
            if ctrl.first_infusion_s is None:
                raise _error("Control sweep has no usable infusion onset.")
            t_ctrl = rel_t + ctrl.first_infusion_s
            ref_t = ctrl.first_infusion_s
        f_ctrl = evaluate_double_exp_offset(ctrl.fit_params, t_ctrl, ctrl.fit_start_s)
        f_at_ref = float(
            evaluate_double_exp_offset(ctrl.fit_params, np.array([ref_t]), ctrl.fit_start_s)[0]
        )
        if not np.isfinite(f_at_ref) or f_at_ref <= 1e-12:
            raise _error("Control bleaching curve is non-positive at the reference time.")
        norm_curves.append(f_ctrl / f_at_ref)
        f_at_ref_list.append(f_at_ref)
        if not extrap_noted and np.any(interior_mask):
            c_min = float(np.nanmin(t_ctrl[interior_mask]))
            c_max = float(np.nanmax(t_ctrl[interior_mask]))
            if c_min < ctrl.fit_start_s - 1.0 or c_max > ctrl.fit_end_s + 1.0:
                if control_align == "sweep":
                    warnings.append(
                        "Note: treatment sweep span extends slightly outside control sweep bounds; "
                        "control double-exp curve was evaluated smoothly across the full span."
                    )
                else:
                    warnings.append(
                        "Note: treatment infusion-aligned span extends slightly outside control sweep bounds; "
                        "control double-exp curve was evaluated smoothly across the full span."
                    )
                extrap_noted = True

    b_curve = np.mean(np.vstack(norm_curves), axis=0)
    b_base = b_curve[a:b]
    if not np.all(np.isfinite(b_base)) or np.any(b_base <= 1e-12):
        raise _error("Control bleaching curve is invalid over this sweep's pre-infusion baseline.")

    if control_scaling == "affine":
        b_min = float(np.nanmin(b_curve)) if np.any(np.isfinite(b_curve)) else float(np.min(b_base))
        min_f0 = max(1e-9, 2.0 * epsilon)
        alpha, offset_c, clamped = _fit_constrained_affine(b_base, y_base, b_min, min_f0=min_f0)
        if not np.isfinite(alpha) or not np.isfinite(offset_c):
            raise _error("Failed to determine constrained affine control fit from baseline.")
        if clamped == "slope":
            warnings.append(
                "Note: constrained affine fit clamped slope a=0 (non-decreasing pre-infusion baseline; using constant baseline mean)."
            )
        elif clamped == "floor":
            warnings.append(
                "Note: constrained affine fit clamped the sweep-end F₀ floor to keep predicted baseline strictly positive across the recording."
            )
        predicted_f0 = alpha * b_curve + offset_c
    else:
        denom = float(np.dot(b_base, b_base))
        alpha = float(np.dot(y_base, b_base) / denom) if denom > 0.0 else np.nan
        if not np.isfinite(alpha) or alpha <= epsilon:
            raise _error("Failed to determine positive proportional control scale from baseline.")
        offset_c = 0.0
        predicted_f0 = alpha * b_curve

    if not np.all(np.isfinite(predicted_f0[a:b])) or np.any(predicted_f0[a:b] <= epsilon):
        raise _error("Scaled control F₀ is non-positive or non-finite on the baseline window.")

    resid = y_base - predicted_f0[a:b]
    sse = float(np.dot(resid, resid))
    fit_rmse = float(np.sqrt(max(0.0, sse) / len(y_base)))
    ss_tot = float(np.sum((y_base - float(np.mean(y_base))) ** 2))
    fit_r2 = float(1.0 - sse / ss_tot) if ss_tot > 1e-24 else np.nan

    if len(control_analyses) == 1:
        ctrl = control_analyses[0]
        raw_scale = float(alpha / f_at_ref_list[0])
        scaled_params = {
            **ctrl.fit_params,
            "A1": float(ctrl.fit_params["A1"] * raw_scale),
            "A2": float(ctrl.fit_params["A2"] * raw_scale),
            "C": float(ctrl.fit_params["C"] * raw_scale + offset_c),
        }
        ctrl_source = f"{control_label} (1 sweep)"
        ctrl_scale = raw_scale
    else:
        scaled_params = {}
        ctrl_source = f"{control_label} ({len(control_analyses)} sweeps averaged)"
        ctrl_scale = float(alpha)

    return _finalize_bleach_analysis(
        source_h5=source_h5,
        sweep_name=sweep_name,
        processed=processed,
        duration=duration,
        fp_position=fp_position,
        fp_units=fp_units,
        syringe_position=syringe_position,
        intervals=intervals,
        first_infusion_s=first_infusion_s,
        params=eff_params,
        fit_start_s=base_start,
        fit_end_s=base_end,
        fit_samples=fit_samples,
        fit_params=scaled_params,
        fit_rmse=fit_rmse,
        fit_r2=fit_r2,
        predicted_f0=predicted_f0,
        base_a=a,
        base_b=b,
        epsilon=epsilon,
        warnings=warnings,
        control_detrended=True,
        control_source=ctrl_source,
        control_scale=ctrl_scale,
        control_offset=float(offset_c),
        control_scaling=control_scaling,
        control_align=control_align,
    )


@dataclass
class ControlFitDiagnostic:
    """Pre-infusion Step-3 scatter and side-by-side Proportional vs. Constrained Affine diagnostics."""
    fp_units: str
    control_count: int
    x_label: str
    fit_start_s: float
    fit_end_s: float
    first_infusion_s: float
    n_base_samples: int
    scatter_x: np.ndarray
    scatter_y: np.ndarray
    scatter_rel_t: np.ndarray
    line_x: np.ndarray
    prop_scale: float
    prop_r2: float
    prop_rmse: float
    aff_scale: float
    aff_offset: float
    aff_clamped: str | None
    aff_r2: float
    aff_rmse: float
    rel_time_s: np.ndarray
    envelope: np.ndarray
    f0_prop: np.ndarray
    f0_affine: np.ndarray
    control_equation: str
    prop_equation: str
    affine_equation: str
    control_align: str = "sweep"


def format_double_exp_equation(
    fit_params: dict[str, float],
    t0_s: float,
    units: str = "",
    r2: float | None = None,
    first_infusion_s: float | None = None,
) -> str:
    """Format a readable double-exponential + offset equation string."""
    u_expr = "t" if abs(float(t0_s)) < 0.05 else f"(t − {float(t0_s):.1f})"
    terms: list[str] = []
    for ak, tk in (("A1", "tau1_s"), ("A2", "tau2_s")):
        amp = float(fit_params.get(ak, 0.0))
        tau = float(fit_params.get(tk, np.inf))
        if abs(amp) <= 1e-12:
            continue
        if np.isfinite(tau) and tau > 0.0:
            terms.append(f"{amp:.4g}·exp(−{u_expr}/{tau:.1f})")
        else:
            terms.append(f"{amp:.4g}")
    c_val = float(fit_params.get("C", 0.0))
    if c_val > 1e-9 or not terms:
        terms.append(f"{c_val:.4g}")
    unit_suffix = f" {units}" if units else ""
    eq = f"B(t) = {' + '.join(terms)}{unit_suffix}"
    extras: list[str] = []
    if r2 is not None and np.isfinite(r2):
        extras.append(f"R² = {r2:.4f}")
    if first_infusion_s is not None and np.isfinite(first_infusion_s):
        extras.append(f"t_inf = {first_infusion_s:.1f} s")
    if extras:
        eq += f"  ({', '.join(extras)})"
    return eq


def compute_control_fit_diagnostic(
    treatment: InfusionBleachAnalysis,
    control_analyses: list[InfusionBleachAnalysis],
    *,
    control_label: str = "Control",
    control_align: str = "",
    max_scatter_points: int = 300,
) -> ControlFitDiagnostic:
    """Compute exact Step-3 pre-infusion scatter and Proportional vs. Constrained Affine fits for one treatment sweep."""
    if not control_analyses:
        raise ValueError("No valid control sweep available for this mouse.")
    if treatment.first_infusion_s is None:
        raise ValueError("Treatment sweep has no usable infusion onset.")
    align = control_align or treatment.control_align or "sweep"
    if align not in CONTROL_ALIGN_LABELS:
        raise ValueError(f"Unknown control alignment mode: {align}")

    times = treatment.time_s
    envelope = treatment.envelope
    rel_t = times - treatment.first_infusion_s
    a, b = np.searchsorted(times, [treatment.fit_start_s, treatment.fit_end_s])
    if int(b - a) < 2:
        raise ValueError("Baseline window has fewer than 2 samples.")

    norm_curves: list[np.ndarray] = []
    f_at_ref_list: list[float] = []
    sweep_ref_t = max(float(ctrl.fit_start_s) for ctrl in control_analyses)
    for ctrl in control_analyses:
        if not ctrl.fit_params:
            raise ValueError("Control sweep is missing full-sweep double-exponential fit parameters.")
        if align == "sweep":
            t_ctrl = times
            ref_t = sweep_ref_t
        else:
            if ctrl.first_infusion_s is None:
                raise ValueError("Control sweep is missing usable infusion onset.")
            t_ctrl = rel_t + ctrl.first_infusion_s
            ref_t = ctrl.first_infusion_s
        f_ctrl = evaluate_double_exp_offset(ctrl.fit_params, t_ctrl, ctrl.fit_start_s)
        f_at_ref = float(
            evaluate_double_exp_offset(ctrl.fit_params, np.array([ref_t]), ctrl.fit_start_s)[0]
        )
        if not np.isfinite(f_at_ref) or f_at_ref <= 1e-12:
            raise ValueError("Control bleaching curve is non-positive at the reference time.")
        norm_curves.append(f_ctrl / f_at_ref)
        f_at_ref_list.append(f_at_ref)

    b_curve = np.mean(np.vstack(norm_curves), axis=0)
    b_base = b_curve[a:b]
    y_base = envelope[a:b]
    t_base = rel_t[a:b]
    ss_tot = float(np.sum((y_base - float(np.mean(y_base))) ** 2))
    epsilon = max(1e-12, float(np.median(np.abs(y_base))) * 1e-6)

    # Exact proportional fit on all native baseline samples
    denom = float(np.dot(b_base, b_base))
    alpha_prop = float(np.dot(y_base, b_base) / denom) if denom > 0.0 else np.nan
    f0_prop = alpha_prop * b_curve
    res_prop = y_base - f0_prop[a:b]
    sse_prop = float(np.dot(res_prop, res_prop))
    prop_rmse = float(np.sqrt(max(0.0, sse_prop) / len(y_base)))
    prop_r2 = float(1.0 - sse_prop / ss_tot) if ss_tot > 1e-24 else np.nan

    # Exact constrained affine fit on all native baseline samples
    b_min = float(np.nanmin(b_curve)) if np.any(np.isfinite(b_curve)) else float(np.min(b_base))
    min_f0 = max(1e-9, 2.0 * epsilon)
    alpha_aff, offset_aff, aff_clamped = _fit_constrained_affine(b_base, y_base, b_min, min_f0=min_f0)
    f0_affine = alpha_aff * b_curve + offset_aff
    res_aff = y_base - f0_affine[a:b]
    sse_aff = float(np.dot(res_aff, res_aff))
    aff_rmse = float(np.sqrt(max(0.0, sse_aff) / len(y_base)))
    aff_r2 = float(1.0 - sse_aff / ss_tot) if ss_tot > 1e-24 else np.nan

    units = treatment.fp_units
    if len(control_analyses) == 1:
        ctrl = control_analyses[0]
        x_scale = f_at_ref_list[0]
        x_curve = b_curve * x_scale
        prop_scale = float(alpha_prop / x_scale)
        aff_scale = float(alpha_aff / x_scale)
        x_label = f"{control_label} curve B(t) ({units})" if units else f"{control_label} curve B(t)"
        ctrl_eq = format_double_exp_equation(
            ctrl.fit_params, ctrl.fit_start_s, units=units, r2=ctrl.fit_r2, first_infusion_s=ctrl.first_infusion_s
        )
    else:
        x_curve = b_curve
        prop_scale = float(alpha_prop)
        aff_scale = float(alpha_aff)
        ref_desc = f"t={sweep_ref_t:g} s" if align == "sweep" else "infusion"
        x_label = f"Normalized {control_label} curve B(t) (B=1 at {ref_desc})"
        ctrl_eq = (
            f"B(t) = mean of {len(control_analyses)} normalized {control_label} "
            f"full-sweep double-exp curves (B = 1 at {ref_desc})"
        )

    x_base = x_curve[a:b]
    n_base = len(y_base)
    max_pts = max(10, int(max_scatter_points))
    if n_base <= max_pts:
        scatter_x = x_base.copy()
        scatter_y = y_base.copy()
        scatter_rel_t = t_base.copy()
    else:
        idx_chunks = np.array_split(np.arange(n_base), max_pts)
        scatter_x = np.array([float(np.mean(x_base[ch])) for ch in idx_chunks], dtype=float)
        scatter_y = np.array([float(np.mean(y_base[ch])) for ch in idx_chunks], dtype=float)
        scatter_rel_t = np.array([float(np.mean(t_base[ch])) for ch in idx_chunks], dtype=float)

    x_lo = float(np.nanmin(x_base))
    x_hi = float(np.nanmax(x_base))
    if not np.isfinite(x_lo) or not np.isfinite(x_hi) or x_hi <= x_lo:
        pad = max(1e-6, abs(x_lo) * 0.01) if np.isfinite(x_lo) else 1.0
        line_x = np.array([x_lo - pad, x_lo + pad], dtype=float)
    else:
        pad = (x_hi - x_lo) * 0.03
        line_x = np.array([x_lo - pad, x_hi + pad], dtype=float)

    unit_suffix = f" {units}" if units else ""
    sign_c = "+" if offset_aff >= 0.0 else "−"
    clamp_note = (
        " [clamped a=0]" if aff_clamped == "slope"
        else " [clamped F₀>0]" if aff_clamped == "floor"
        else ""
    )
    prop_eq = (
        f"F₀(t) = {prop_scale:.4g}·B(t)  "
        f"(pre R² = {prop_r2:.4f}, RMSE = {prop_rmse:.4g}{unit_suffix})"
    )
    aff_eq = (
        f"F₀(t) = {aff_scale:.4g}·B(t) {sign_c} {abs(offset_aff):.4g}{unit_suffix}{clamp_note}  "
        f"(pre R² = {aff_r2:.4f}, RMSE = {aff_rmse:.4g}{unit_suffix})"
    )

    return ControlFitDiagnostic(
        fp_units=units,
        control_count=len(control_analyses),
        x_label=x_label,
        fit_start_s=treatment.fit_start_s,
        fit_end_s=treatment.fit_end_s,
        first_infusion_s=treatment.first_infusion_s,
        n_base_samples=n_base,
        scatter_x=scatter_x,
        scatter_y=scatter_y,
        scatter_rel_t=scatter_rel_t,
        line_x=line_x,
        prop_scale=prop_scale,
        prop_r2=prop_r2,
        prop_rmse=prop_rmse,
        aff_scale=aff_scale,
        aff_offset=float(offset_aff),
        aff_clamped=aff_clamped,
        aff_r2=aff_r2,
        aff_rmse=aff_rmse,
        rel_time_s=rel_t,
        envelope=envelope,
        f0_prop=f0_prop,
        f0_affine=f0_affine,
        control_equation=ctrl_eq,
        prop_equation=prop_eq,
        affine_equation=aff_eq,
        control_align=align,
    )


def analyze_infusion_bleach(preview: Preview, params: InfusionBleachParameters,
                            cancel: Callable[[], bool] | None = None,
                            progress: Callable[[str], None] = lambda _: None) -> InfusionBleachAnalysis:
    params.validate()
    checkpoint(cancel)
    green = params.fp_color == "green"
    processed = preview.green_processed if green else preview.processed
    if processed is None:
        if green:
            raise ValueError("Enable Process green FP (Green FP) and Load / Apply parameters before fitting green FP.")
        raise ValueError("Enable Red FP and Load / Apply parameters before fitting red FP.")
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
    baseline_rel_start_s: float = -600.0
    baseline_rel_end_s: float = 0.0
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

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
            baseline_rel_start_s=self.baseline_rel_start_s,
            baseline_rel_end_s=self.baseline_rel_end_s,
            spont_min_height_pct=self.spont_min_height_pct,
            spont_top_pct=self.spont_top_pct,
            spont_min_distance_s=self.spont_min_distance_s,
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
    drug_spont: np.ndarray | None = None
    sham_spont: np.ndarray | None = None
    spont_diff: np.ndarray | None = None
    spont_status: str = ""
    smoothed_spont_diff: np.ndarray | None = None

    def display_values(self, signal: str) -> np.ndarray:
        if signal == "z":
            return self.z_diff
        if signal == "spont_peak":
            return self.spont_diff if self.spont_diff is not None else np.full(len(self.dff_diff), np.nan, dtype=float)
        return self.dff_diff

    def smoothed_display(self, signal: str) -> np.ndarray | None:
        if signal == "z":
            return self.smoothed_z_diff
        if signal == "spont_peak":
            return self.smoothed_spont_diff
        return self.smoothed_dff_diff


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

    if drug.spont_status == "included" and sham.spont_status == "included" and drug.spont_norm is not None and sham.spont_norm is not None:
        drug_spont = _interp_masked(grid, x_drug, drug.spont_norm)
        sham_spont = _interp_masked(grid, x_sham, sham.spont_norm)
        spont_diff = drug_spont - sham_spont
        spont_status = "included"
        smoothed_spont_diff = smooth_trace(spont_diff, rate, smooth_s)
    else:
        drug_spont = _interp_masked(grid, x_drug, drug.spont_norm) if (drug.spont_status == "included" and drug.spont_norm is not None) else np.full(len(grid), np.nan)
        sham_spont = _interp_masked(grid, x_sham, sham.spont_norm) if (sham.spont_status == "included" and sham.spont_norm is not None) else np.full(len(grid), np.nan)
        spont_diff = np.full(len(grid), np.nan, dtype=float)
        spont_status = "no_spontaneous_peaks"
        smoothed_spont_diff = np.full(len(grid), np.nan, dtype=float) if smooth_s > 0.0 else None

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
            drug_spont=drug_spont,
            sham_spont=sham_spont,
            spont_diff=spont_diff,
            spont_status=spont_status,
            smoothed_spont_diff=smoothed_spont_diff,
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
        if green:
            raise ValueError("Enable Process green FP (Green FP) and Load / Apply parameters before fitting green FP.")
        raise ValueError("Enable Red FP and Load / Apply parameters before fitting red FP.")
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
