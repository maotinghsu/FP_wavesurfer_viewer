"""Event-relative fluorescence and pre-event bleaching fits."""
from dataclasses import dataclass, replace

import numpy as np
from scipy import signal
from scipy.optimize import least_squares, nnls

from .processing import Processed, checkpoint

FP_SIGNALS = (
    ("dff", "ΔF/F₀ (%)"),
    ("z", "Z-score"),
    ("spont_peak", "Spont. peak norm"),
)
VALID_FP_SIGNALS = {key for key, _ in FP_SIGNALS}
SPONT_EVENT_PRE_MASK_S = 5.0
SPONT_EVENT_POST_MASK_S = 30.0


def signal_axis_label(sig: str) -> str:
    if sig == "z":
        return "FP z-score"
    if sig == "spont_peak":
        return "ΔF/F₀ / A_spont"
    return "ΔF/F₀ (%)"


def signal_short_label(sig: str) -> str:
    if sig == "z":
        return "Z-score"
    if sig == "spont_peak":
        return "Spont. peak norm"
    return "ΔF/F₀ (%)"


def signal_file_suffix(sig: str) -> str:
    if sig == "z":
        return "_z"
    if sig == "spont_peak":
        return "_spont"
    return ""


def validate_spont_params(min_height_pct: float, top_pct: float, min_distance_s: float) -> None:
    if not np.all(np.isfinite([min_height_pct, top_pct, min_distance_s])):
        raise ValueError("Spontaneous peak normalization parameters must be finite.")
    if not (0.001 <= float(min_height_pct) <= 100.0):
        raise ValueError("Minimum spontaneous peak height must be between 0.001 and 100 % ΔF/F₀.")
    if not (1.0 <= float(top_pct) <= 100.0):
        raise ValueError("Top spontaneous peak percentage must be between 1 and 100 %.")
    if not (0.0 <= float(min_distance_s) <= 60.0):
        raise ValueError("Minimum inter-peak distance must be between 0 and 60 seconds.")

MAX_TRIAL_SAMPLES = 20_000_000
FIT_FIELDS = ("f0_at_onset", "f0_slope_per_s", "fit_rmse", "fit_samples")
Z_FIELDS = ("z_status", "baseline_mean", "baseline_sd")
BASELINE_METHOD = "Ordinary least squares on saved demodulated samples in [onset - pre_s, onset)"
SWEEP_BLEACH_EVENT_METHOD = (
    "Whole-sweep double-exponential bleach detrending (F_corr(t) = F(t) * F_bleach(t0) / F_bleach(t)) "
    "followed by constant pre-event mean F0 in [onset - pre_s, onset)"
)
BASELINE_MODES = (
    ("linear", "Linear fit", BASELINE_METHOD),
    ("mean", "Constant pre-event mean",
     "Mean of saved demodulated samples in [onset - pre_s, onset) with zero slope extrapolation"),
    ("bleach", "Exponential bleach fit",
     "Non-increasing exponential fit F0(t) = F0(0) * exp((slope / F0(0)) * t) on saved samples in [onset - pre_s, onset)"),
)
BASELINE_DESCRIPTIONS = {key: desc for key, _, desc in BASELINE_MODES}
DFF_FORMULA = "100 * (envelope - predicted F0) / predicted F0"


def evaluate_f0(intercept: float, slope: float, relative: np.ndarray,
                baseline_mode: str = "linear") -> np.ndarray:
    """Evaluate predicted F0 across relative event times for the chosen baseline model."""
    if baseline_mode not in BASELINE_DESCRIPTIONS:
        raise ValueError(f"Unknown baseline mode: {baseline_mode}")
    rel = np.asarray(relative, dtype=float)
    if baseline_mode == "mean" or slope == 0.:
        return np.full(rel.shape, float(intercept), dtype=float)
    if baseline_mode == "bleach":
        if not np.isfinite(intercept) or intercept <= 0 or not np.isfinite(slope):
            return np.full(rel.shape, np.nan, dtype=float)
        rate = min(0., float(slope) / float(intercept))
        with np.errstate(over="ignore", invalid="ignore"):
            return float(intercept) * np.exp(rate * rel)
    return float(intercept) + float(slope) * rel


@dataclass
class Average:
    numbers: list[int]
    trials: np.ndarray
    mean: np.ndarray
    sem: np.ndarray


def epoch_grid(pre_s, post_s, rate, count, label):
    # Tolerance keeps a mathematically integral endpoint on the grid.
    npre = int(np.floor(pre_s * rate + 1e-9))
    npost = int(np.floor(post_s * rate + 1e-9))
    if (npre + npost + 1) * max(1, count) > MAX_TRIAL_SAMPLES:
        raise ValueError(f"{label} windows are too large; reduce the windows or FP output rate")
    return np.arange(-npre, npost + 1) / rate


def fit_epoch(processed: Processed, relative, onset, pre_s, post_s, duration, row,
              baseline_mode: str = "linear"):
    """Fit on saved samples, then evaluate and normalize on the requested grid."""
    if baseline_mode not in BASELINE_DESCRIPTIONS:
        raise ValueError(f"Unknown baseline mode: {baseline_mode}")
    times, envelope = processed.time_s, processed.envelope
    start, end = onset - pre_s, onset + post_s
    margin = processed.edge_margin_s
    if not len(times) or start < max(times[0], margin) or end > min(times[-1], duration - margin):
        row["fp_status"] = "window_outside_valid_FP"
        return None
    a, b = np.searchsorted(times, [start, onset])
    row["fit_samples"] = int(b - a)
    if b - a < 2:
        row["fp_status"] = "insufficient_baseline_samples"
        return None
    # Check every saved sample in the window, even if the common grid skips it.
    stop = np.searchsorted(times, end, side="right")
    trial = np.interp(onset + relative, times, envelope)
    if not np.all(np.isfinite(envelope[a:stop])) or not np.all(np.isfinite(trial)):
        row["fp_status"] = "nonfinite_FP"
        return None
    x, y = times[a:b] - onset, envelope[a:b]
    dx = x - np.mean(x)
    denom = float(np.dot(dx, dx))
    if denom <= 0:
        row["fp_status"] = "invalid_baseline_fit"
        return None
    epsilon = max(1e-12, float(np.median(np.abs(y))) * 1e-6)
    if baseline_mode == "mean":
        slope = 0.
        intercept = float(np.mean(y))
    elif baseline_mode == "bleach":
        if np.any(y <= epsilon):
            row["fp_status"] = "invalid_predicted_F0"
            return None
        ly = np.log(y)
        rate = float(np.dot(dx, ly - np.mean(ly)) / denom)
        if not np.isfinite(rate):
            row["fp_status"] = "invalid_baseline_fit"
            return None
        if rate >= 0:
            slope = 0.
            intercept = float(np.mean(y))
        else:
            intercept = float(np.exp(np.mean(ly) - rate * np.mean(x)))
            slope = float(intercept * rate)
    else:
        slope = float(np.dot(dx, y - np.mean(y)) / denom)
        intercept = float(np.mean(y) - slope * np.mean(x))
    fitted_pre = evaluate_f0(intercept, slope, x, baseline_mode)
    rmse = float(np.sqrt(np.mean((y - fitted_pre) ** 2)))
    if not np.all(np.isfinite([slope, intercept, rmse])):
        row["fp_status"] = "invalid_baseline_fit"
        return None
    row.update(f0_at_onset=intercept, f0_slope_per_s=slope, fit_rmse=rmse)
    f0 = evaluate_f0(intercept, slope, relative, baseline_mode)
    endpoints = evaluate_f0(intercept, slope, np.array([-pre_s, post_s]), baseline_mode)
    if not np.all(np.isfinite(endpoints)) or np.min(endpoints) <= epsilon:
        row["fp_status"] = "invalid_predicted_F0"
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        dff = 100 * ((trial - f0) / f0)
    if not np.all(np.isfinite(dff)):
        row["fp_status"] = "nonfinite_dff"
        return None
    row["fp_status"] = "included"
    return dff


def zscore(dff, relative, row):
    baseline = dff[relative < 0]
    if len(baseline) < 2:
        row["z_status"] = "insufficient_baseline_samples"
        return None
    mean, sd = float(np.mean(baseline)), float(np.std(baseline, ddof=1))
    row.update(baseline_mean=mean, baseline_sd=sd)
    if not np.isfinite(sd) or sd <= max(1e-12, abs(mean) * 1e-9):
        row["z_status"] = "zero_baseline_variance"
        return None
    row["z_status"] = "included"
    return (dff - mean) / sd


def average(numbers, trials, size):
    matrix = np.asarray(trials) if len(trials) else np.empty((0, size))
    mean = np.mean(matrix, axis=0) if len(matrix) else np.full(size, np.nan)
    sem = np.std(matrix, axis=0, ddof=1) / np.sqrt(len(matrix)) if len(matrix) > 1 else np.full(size, np.nan)
    return Average(numbers, matrix, mean, sem)


def add_trial(processed, relative, pre_s, post_s, duration, row, number, dff, z,
              baseline_mode: str = "linear"):
    corrected = fit_epoch(processed, relative, row["onset_s"], pre_s, post_s, duration, row, baseline_mode)
    if corrected is None:
        return
    dff[0].append(number)
    dff[1].append(corrected)
    if z is not None:
        normalized = zscore(corrected, relative, row)
        if normalized is not None:
            z[0].append(number)
            z[1].append(normalized)


def _safe_exp(rate: float, u: np.ndarray) -> np.ndarray:
    arg = -float(rate) * u
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = np.exp(np.clip(arg, -700.0, 500.0))
    return np.where(np.isfinite(arg) & (arg <= 500.0), values, np.nan)


def evaluate_double_exp_offset(fit_params: dict[str, float], times_s: np.ndarray, t0_s: float) -> np.ndarray:
    """Evaluate non-increasing bi-exponential with constant asymptote at `times_s`."""
    u = np.asarray(times_s, dtype=float) - float(t0_s)
    amp1 = float(fit_params["A1"])
    rate1 = float(fit_params["k1_per_s"])
    amp2 = float(fit_params["A2"])
    rate2 = float(fit_params["k2_per_s"])
    offset = float(fit_params["C"])
    return amp1 * _safe_exp(rate1, u) + amp2 * _safe_exp(rate2, u) + offset


def _fit_exp1_offset(u: np.ndarray, y: np.ndarray, ug: np.ndarray, yg: np.ndarray,
                     span: float, k_max: float, cancel) -> tuple[dict[str, float], float, bool, str]:
    mean_y = float(np.mean(y))
    ks = np.concatenate(([0.0], np.geomspace(1e-5 / span, min(k_max, max(1e-4 / span, 25.0 / span)), 60)))
    ones_g = np.ones_like(ug)
    ones = np.ones_like(u)
    best_cost = np.inf
    best_seed = (0.0, 0.0, mean_y)
    for k in ks:
        checkpoint(cancel)
        e = np.exp(-k * ug)
        coef, res_norm = nnls(np.column_stack((e, ones_g)), yg)
        if res_norm < best_cost:
            best_cost = float(res_norm)
            best_seed = (float(coef[0]), float(k), float(coef[1]))

    def fun(p: np.ndarray) -> np.ndarray:
        checkpoint(cancel)
        return p[0] * np.exp(-p[1] * u) + p[2] - y

    def jac(p: np.ndarray) -> np.ndarray:
        e = np.exp(-p[1] * u)
        return np.column_stack((e, -p[0] * u * e, ones))

    best_sse = float(np.sum((y - max(0.0, mean_y)) ** 2))
    best_params = (0.0, 0.0, max(0.0, mean_y))
    best_success = True
    best_msg = "constant_mean_floor"
    candidate_seeds = [best_seed]
    if best_seed[0] <= 0.0:
        candidate_seeds.append((max(1e-6 * max(1.0, mean_y), float(yg[0] - yg[-1])), 1.0 / span, max(0.0, float(yg[-1]))))

    for amp0, k0, c0 in candidate_seeds:
        if amp0 <= 0.0:
            continue
        res = least_squares(
            fun,
            [max(amp0, 1e-12), float(np.clip(k0, 0.0, k_max)), max(0.0, c0)],
            jac=jac,
            bounds=([0.0, 0.0, 0.0], [np.inf, k_max, np.inf]),
            x_scale="jac",
            max_nfev=500,
        )
        sse = float(np.dot(res.fun, res.fun))
        if sse + 1e-18 < best_sse:
            best_sse = sse
            best_params = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
            best_success = bool(res.success)
            best_msg = str(res.message)

    amp, rate, offset = best_params
    scale = max(1.0, abs(mean_y))
    if amp <= 1e-12 * scale or rate <= 0.0:
        # Collapse negligible amplitude or zero rate onto C while keeping C >= 0.
        amp, rate, offset = 0.0, 0.0, max(0.0, mean_y)
    tau = float(1.0 / rate) if rate > 0.0 else np.inf
    return {"A": float(amp), "k_per_s": float(rate), "tau_s": tau, "C": float(offset)}, best_sse, best_success, best_msg


def fit_double_exp_offset(u: np.ndarray, y: np.ndarray, dt: float,
                          cancel=None) -> tuple[dict[str, float], float, float, bool, str]:
    """Fit non-increasing bi-exponential + constant asymptote on relative baseline times `u`."""
    span = max(float(u[-1] - u[0]), dt, 1e-3)
    k_max = 1.0 / max(2.0 * dt, 1e-6)
    stride = max(1, len(u) // 1000)
    ug, yg = u[::stride], y[::stride]

    single_params, single_sse, single_ok, single_msg = _fit_exp1_offset(u, y, ug, yg, span, k_max, cancel)
    a_s, k_s, c_s = single_params["A"], single_params["k_per_s"], single_params["C"]

    k_min = 1e-4 / span
    k_top = min(k_max, max(k_min * 10.0, 25.0 / span))
    ks = np.geomspace(k_min, k_top, 24)
    ones_g = np.ones_like(ug)
    ones = np.ones_like(u)
    basis = np.exp(-np.outer(ks, ug))
    best_cost = np.inf
    grid_seed = None
    for i in range(len(ks)):
        checkpoint(cancel)
        for j in range(i + 1, len(ks)):
            coef, res_norm = nnls(np.column_stack((basis[j], basis[i], ones_g)), yg)
            if res_norm < best_cost:
                best_cost = float(res_norm)
                grid_seed = (float(coef[0]), float(ks[j]), float(coef[1]), float(ks[i]), float(coef[2]))

    seeds: list[tuple[float, float, float, float, float]] = []
    if grid_seed is not None:
        seeds.append(grid_seed)
    if a_s > 0.0 and k_s > 0.0:
        seeds.append((0.5 * a_s, min(k_max, 2.0 * k_s), 0.5 * a_s, max(k_min, 0.5 * k_s), c_s))

    def _eval_res(time_u: np.ndarray, sig_y: np.ndarray, ones_vec: np.ndarray):
        def _fun(p: np.ndarray) -> np.ndarray:
            checkpoint(cancel)
            return p[0] * np.exp(-p[1] * time_u) + p[2] * np.exp(-p[3] * time_u) + p[4] - sig_y

        def _jac(p: np.ndarray) -> np.ndarray:
            e1 = np.exp(-p[1] * time_u)
            e2 = np.exp(-p[3] * time_u)
            return np.column_stack((e1, -p[0] * time_u * e1, e2, -p[2] * time_u * e2, ones_vec))

        return _fun, _jac

    fun_g, jac_g = _eval_res(ug, yg, ones_g)
    fun, jac = _eval_res(u, y, ones)

    def _clamp_seed(vec) -> list[float]:
        return [
            max(0.0, float(vec[0])),
            float(np.clip(vec[1], 0.0, k_max)),
            max(0.0, float(vec[2])),
            float(np.clip(vec[3], 0.0, k_max)),
            max(0.0, float(vec[4])),
        ]

    best_sse = single_sse
    best_params = (a_s, k_s, 0.0, 0.0, c_s)
    best_success = single_ok
    best_msg = single_msg

    bounds = ([0.0, 0.0, 0.0, 0.0, 0.0], [np.inf, k_max, np.inf, k_max, np.inf])
    for a1, k1, a2, k2, c0 in seeds:
        x0 = _clamp_seed((a1, k1, a2, k2, c0))
        if stride > 1:
            warm = least_squares(
                fun_g,
                x0,
                jac=jac_g,
                bounds=bounds,
                x_scale="jac",
                max_nfev=1000,
            )
            x0 = _clamp_seed(warm.x)
        res = least_squares(
            fun,
            x0,
            jac=jac,
            bounds=bounds,
            x_scale="jac",
            max_nfev=1500 if stride == 1 else 500,
        )
        sse = float(np.dot(res.fun, res.fun))
        if sse + 1e-18 < best_sse:
            best_sse = sse
            best_params = tuple(float(v) for v in res.x)
            best_success = bool(res.success)
            best_msg = str(res.message)

    a1, k1, a2, k2, offset = best_params
    scale = max(1.0, float(np.mean(y)))
    if a1 <= 1e-12 * scale or k1 <= 0.0:
        a1, k1 = 0.0, 0.0
    if a2 <= 1e-12 * scale or k2 <= 0.0:
        a2, k2 = 0.0, 0.0

    # Order canonically: fast active component first (k1 >= k2, tau1 <= tau2), zero-amp components last.
    if a1 == 0.0 and a2 > 0.0:
        a1, k1, a2, k2 = a2, k2, 0.0, 0.0
    elif a1 > 0.0 and a2 > 0.0 and k1 < k2:
        a1, k1, a2, k2 = a2, k2, a1, k1

    tau1 = float(1.0 / k1) if k1 > 0.0 else np.inf
    tau2 = float(1.0 / k2) if k2 > 0.0 else np.inf
    params_dict = {
        "A1": float(a1), "k1_per_s": float(k1), "tau1_s": tau1,
        "A2": float(a2), "k2_per_s": float(k2), "tau2_s": tau2,
        "C": float(offset),
    }
    rmse = float(np.sqrt(max(0.0, best_sse) / len(y)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - best_sse / ss_tot) if ss_tot > 1e-24 else np.nan
    return params_dict, rmse, r2, best_success, best_msg


def _json_float(value) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if np.isfinite(val) else None


@dataclass(frozen=True)
class SweepBleachDetrend:
    fit_start_s: float
    fit_end_s: float
    fit_samples: int
    fit_params: dict[str, float]
    fit_rmse: float
    fit_r2: float
    fit_converged: bool
    fit_message: str
    reference_f0: float
    bleach_curve: np.ndarray
    detrended_envelope: np.ndarray

    def metadata(self) -> dict:
        return {
            "model": "exp2_offset",
            "formula": "F_corr(t) = F(t) * F_bleach(t0) / F_bleach(t)",
            "fit_start_s": _json_float(self.fit_start_s),
            "fit_end_s": _json_float(self.fit_end_s),
            "fit_samples": int(self.fit_samples),
            "fit_params": {k: _json_float(v) for k, v in self.fit_params.items()},
            "fit_rmse": _json_float(self.fit_rmse),
            "fit_r2": _json_float(self.fit_r2),
            "fit_converged": bool(self.fit_converged),
            "fit_message": self.fit_message,
            "reference_f0": _json_float(self.reference_f0),
        }


def fit_sweep_bleach_detrend(
    processed: Processed,
    duration_s: float,
    cancel=None,
    progress=lambda _: None,
) -> SweepBleachDetrend | None:
    """Fit a whole-sweep non-increasing double-exponential + offset curve and detrend multiplicatively."""
    checkpoint(cancel)
    times = np.asarray(processed.time_s, dtype=float)
    envelope = np.asarray(processed.envelope, dtype=float)
    if len(times) < 10 or len(times) != len(envelope):
        return None
    margin = float(processed.edge_margin_s)
    valid = (times >= margin) & (times <= float(duration_s) - margin) & np.isfinite(envelope)
    if np.count_nonzero(valid) < 10:
        return None
    fit_times = times[valid]
    y = envelope[valid]
    if float(np.mean(y)) <= 0.0:
        return None

    t0 = float(fit_times[0])
    u = fit_times - t0
    dt = 1.0 / max(float(processed.output_hz), 1e-6)
    progress("Fitting whole-sweep exponential bleach curve…")
    fit_params, rmse, r2, converged, message = fit_double_exp_offset(u, y, dt, cancel)
    checkpoint(cancel)

    bleach_curve = evaluate_double_exp_offset(fit_params, np.maximum(times, t0), t0)
    reference_f0 = float(bleach_curve[valid][0])
    epsilon = max(1e-12, float(np.median(np.abs(y))) * 1e-6)
    if not np.all(np.isfinite(bleach_curve)) or float(np.min(bleach_curve)) <= epsilon or reference_f0 <= epsilon:
        return None

    detrended = envelope * (reference_f0 / bleach_curve)
    if not np.all(np.isfinite(detrended[valid])):
        return None
    return SweepBleachDetrend(
        fit_start_s=float(fit_times[0]),
        fit_end_s=float(fit_times[-1]),
        fit_samples=int(len(fit_times)),
        fit_params=fit_params,
        fit_rmse=float(rmse),
        fit_r2=float(r2),
        fit_converged=bool(converged),
        fit_message=str(message),
        reference_f0=reference_f0,
        bleach_curve=bleach_curve,
        detrended_envelope=detrended,
    )


def prepare_event_processed(processed: Processed, baseline_mode: str) -> tuple[Processed, str, str, bool]:
    """Return event-alignment Processed, effective baseline_mode, description, and bleach-detrend flag."""
    if processed.sweep_bleach is not None:
        return (
            replace(processed, envelope=processed.sweep_bleach.detrended_envelope),
            "mean",
            SWEEP_BLEACH_EVENT_METHOD,
            True,
        )
    return processed, baseline_mode, BASELINE_DESCRIPTIONS[baseline_mode], False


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


@dataclass(frozen=True)
class SpontaneousPeakInfo:
    """Baseline spontaneous peak detection and top-K% amplitude rescaling provenance."""
    status: str  # "included" | "no_spontaneous_peaks" | "insufficient_baseline_samples" | "no_unmasked_baseline"
    a_ref_pct: float
    n_peaks: int
    n_top_peaks: int
    min_height_pct: float
    top_pct: float
    min_distance_s: float
    baseline_duration_s: float
    peak_rate_hz: float
    peak_times_s: np.ndarray
    peak_values_pct: np.ndarray
    top_mask: np.ndarray
    baseline_source: str
    excluded_intervals_s: tuple[tuple[float, float], ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        return bool(self.status == "included" and np.isfinite(self.a_ref_pct) and self.a_ref_pct > 1e-12)

    def short_summary(self) -> str:
        if self.usable:
            return f"A_spont={self.a_ref_pct:.3g}% ΔF/F₀ (top {self.n_top_peaks}/{self.n_peaks} peaks)"
        reason = self.status.replace("_", " ")
        return f"Spont. peak norm unavailable ({reason})"

    def metadata(self) -> dict:
        return {
            "status": self.status,
            "formula": "Normalized FP(t) = ΔF/F₀(t) / A_spont, where A_spont = mean(top P% baseline local peaks >= H_min)",
            "a_ref_pct": _json_float(self.a_ref_pct),
            "n_peaks": int(self.n_peaks),
            "n_top_peaks": int(self.n_top_peaks),
            "min_height_pct": float(self.min_height_pct),
            "top_pct": float(self.top_pct),
            "min_distance_s": float(self.min_distance_s),
            "baseline_duration_s": _json_float(self.baseline_duration_s),
            "peak_rate_hz": _json_float(self.peak_rate_hz),
            "baseline_source": self.baseline_source,
            "excluded_intervals_count": int(len(self.excluded_intervals_s)),
            "warnings": list(self.warnings),
        }


def _merge_time_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if np.isfinite(a) and np.isfinite(b) and b > a)
    if not ordered:
        return []
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def detect_spontaneous_peaks(
    time_s: np.ndarray,
    dff_pct: np.ndarray,
    output_hz: float,
    *,
    baseline_mask: np.ndarray | None = None,
    min_height_pct: float = 0.2,
    top_pct: float = 10.0,
    min_distance_s: float = 0.2,
    baseline_source: str = "Session baseline",
    excluded_intervals_s: tuple[tuple[float, float], ...] = (),
) -> SpontaneousPeakInfo:
    """Detect local baseline ΔF/F₀ peaks >= min_height_pct and return top-P% mean A_spont."""
    validate_spont_params(min_height_pct, top_pct, min_distance_s)
    times = np.asarray(time_s, dtype=float)
    vals = np.asarray(dff_pct, dtype=float)
    n = len(times)
    empty_f = np.empty(0, dtype=float)
    empty_b = np.empty(0, dtype=bool)
    if n == 0 or len(vals) != n or not np.isfinite(output_hz) or output_hz <= 0.0:
        return SpontaneousPeakInfo(
            status="insufficient_baseline_samples",
            a_ref_pct=np.nan,
            n_peaks=0,
            n_top_peaks=0,
            min_height_pct=float(min_height_pct),
            top_pct=float(top_pct),
            min_distance_s=float(min_distance_s),
            baseline_duration_s=0.0,
            peak_rate_hz=np.nan,
            peak_times_s=empty_f,
            peak_values_pct=empty_f,
            top_mask=empty_b,
            baseline_source=baseline_source,
            excluded_intervals_s=excluded_intervals_s,
            warnings=("Insufficient baseline samples for spontaneous peak normalization.",),
        )

    mask = np.ones(n, dtype=bool) if baseline_mask is None else np.asarray(baseline_mask, dtype=bool)
    if len(mask) != n:
        raise ValueError("Baseline mask length must match trace length.")
    valid = mask & np.isfinite(vals) & np.isfinite(times)
    valid_count = int(np.count_nonzero(valid))
    base_dur = float(valid_count / float(output_hz))
    if valid_count < 3:
        status = "no_unmasked_baseline" if (baseline_mask is not None and not np.any(mask)) else "insufficient_baseline_samples"
        warn = (
            "No event-free baseline remained after excluding external event windows."
            if status == "no_unmasked_baseline"
            else "Insufficient finite baseline samples for spontaneous peak detection."
        )
        return SpontaneousPeakInfo(
            status=status,
            a_ref_pct=np.nan,
            n_peaks=0,
            n_top_peaks=0,
            min_height_pct=float(min_height_pct),
            top_pct=float(top_pct),
            min_distance_s=float(min_distance_s),
            baseline_duration_s=base_dur,
            peak_rate_hz=np.nan,
            peak_times_s=empty_f,
            peak_values_pct=empty_f,
            top_mask=empty_b,
            baseline_source=baseline_source,
            excluded_intervals_s=excluded_intervals_s,
            warnings=(warn,),
        )

    dist_samples = max(1, int(round(float(min_distance_s) * float(output_hz)))) if float(min_distance_s) > 0.0 else 1
    edges = np.diff(np.concatenate(([False], valid, [False])).astype(np.int8))
    seg_starts = np.flatnonzero(edges == 1)
    seg_ends = np.flatnonzero(edges == -1)

    peak_idx_list: list[np.ndarray] = []
    for s0, s1 in zip(seg_starts, seg_ends):
        if (s1 - s0) < 3:
            continue
        seg_peaks, _ = signal.find_peaks(
            vals[s0:s1],
            height=float(min_height_pct),
            distance=dist_samples,
        )
        if len(seg_peaks):
            peak_idx_list.append(seg_peaks + s0)

    if not peak_idx_list:
        return SpontaneousPeakInfo(
            status="no_spontaneous_peaks",
            a_ref_pct=np.nan,
            n_peaks=0,
            n_top_peaks=0,
            min_height_pct=float(min_height_pct),
            top_pct=float(top_pct),
            min_distance_s=float(min_distance_s),
            baseline_duration_s=base_dur,
            peak_rate_hz=0.0 if base_dur > 0.0 else np.nan,
            peak_times_s=empty_f,
            peak_values_pct=empty_f,
            top_mask=empty_b,
            baseline_source=baseline_source,
            excluded_intervals_s=excluded_intervals_s,
            warnings=(f"No baseline spontaneous peaks >= {min_height_pct:g}% ΔF/F₀ found.",),
        )

    all_idx = np.concatenate(peak_idx_list)
    peak_times = times[all_idx]
    peak_vals = vals[all_idx]
    n_peaks = int(len(all_idx))
    n_top = max(1, int(np.ceil(n_peaks * (float(top_pct) / 100.0))))
    top_order = np.argsort(peak_vals, kind="mergesort")[::-1][:n_top]
    top_mask = np.zeros(n_peaks, dtype=bool)
    top_mask[top_order] = True
    a_ref = float(np.mean(peak_vals[top_order]))
    if not np.isfinite(a_ref) or a_ref <= 1e-12:
        return SpontaneousPeakInfo(
            status="no_spontaneous_peaks",
            a_ref_pct=np.nan,
            n_peaks=n_peaks,
            n_top_peaks=n_top,
            min_height_pct=float(min_height_pct),
            top_pct=float(top_pct),
            min_distance_s=float(min_distance_s),
            baseline_duration_s=base_dur,
            peak_rate_hz=float(n_peaks / base_dur) if base_dur > 0.0 else np.nan,
            peak_times_s=peak_times,
            peak_values_pct=peak_vals,
            top_mask=top_mask,
            baseline_source=baseline_source,
            excluded_intervals_s=excluded_intervals_s,
            warnings=("Top spontaneous peak reference amplitude was non-positive or non-finite.",),
        )
    warnings_list: list[str] = []
    if n_peaks < 5:
        warnings_list.append(
            f"Only {n_peaks} baseline spontaneous peak(s) detected; verify threshold or baseline length."
        )
    return SpontaneousPeakInfo(
        status="included",
        a_ref_pct=a_ref,
        n_peaks=n_peaks,
        n_top_peaks=n_top,
        min_height_pct=float(min_height_pct),
        top_pct=float(top_pct),
        min_distance_s=float(min_distance_s),
        baseline_duration_s=base_dur,
        peak_rate_hz=float(n_peaks / base_dur) if base_dur > 0.0 else np.nan,
        peak_times_s=peak_times,
        peak_values_pct=peak_vals,
        top_mask=top_mask,
        baseline_source=baseline_source,
        excluded_intervals_s=excluded_intervals_s,
        warnings=tuple(warnings_list),
    )


def collect_session_event_onsets(raw, session, alignment) -> np.ndarray:
    """Gather all imposed external event timestamps in WaveSurfer seconds for baseline masking."""
    onsets: list[float] = []
    if raw is not None and len(raw.syringe_intervals):
        syr = np.asarray(raw.syringe_intervals, dtype=float).reshape(-1, 2)
        onsets.extend(float(t) for t in syr[:, 0] if np.isfinite(t) and t > 0.0)
    if session is not None and alignment is not None and alignment.usable:
        for t in getattr(session, "p0_host", ()):
            if np.isfinite(t):
                onsets.append(float(alignment.to_ws(float(t))))
        for t in getattr(session, "manual_reward_host", ()):
            if np.isfinite(t):
                onsets.append(float(alignment.to_ws(float(t))))
        for trial in getattr(session, "sound_trials", ()):
            start = getattr(trial, "start_host_s", None)
            if start is not None and np.isfinite(start):
                onsets.append(float(alignment.to_ws(float(start))))
        for trial in getattr(session, "gonogo_trials", ()):
            start = getattr(trial, "stimulus_host_s", None)
            if start is not None and np.isfinite(start):
                onsets.append(float(alignment.to_ws(float(start))))
    if not onsets:
        return np.empty(0, dtype=float)
    arr = np.asarray(onsets, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return arr
    arr.sort()
    # Deduplicate near-identical timestamps (e.g. mirrored sound & GoNoGo tone onsets).
    keep = np.r_[True, np.diff(arr) > 0.05]
    return arr[keep]


def sweep_spontaneous_peak_info(
    processed: Processed,
    duration_s: float,
    *,
    min_height_pct: float = 0.2,
    top_pct: float = 10.0,
    min_distance_s: float = 0.2,
    event_onsets_s: np.ndarray | tuple[float, ...] = (),
    event_pre_mask_s: float = SPONT_EVENT_PRE_MASK_S,
    event_post_mask_s: float = SPONT_EVENT_POST_MASK_S,
    baseline_window_s: tuple[float, float] | None = None,
    cancel=None,
) -> SpontaneousPeakInfo:
    """Compute session baseline SpontaneousPeakInfo from a whole-sweep FP trace."""
    validate_spont_params(min_height_pct, top_pct, min_distance_s)
    checkpoint(cancel)
    times = np.asarray(processed.time_s, dtype=float)
    envelope = np.asarray(processed.envelope, dtype=float)
    margin = float(processed.edge_margin_s)
    interior = (times >= margin) & (times <= float(duration_s) - margin)

    # Determine baseline mask first so F0 fitting never leaks post-infusion responses into baseline ΔF/F₀.
    excluded_merged: list[tuple[float, float]] = []
    if baseline_window_s is not None:
        b_start = max(margin, float(baseline_window_s[0]))
        b_end = min(float(duration_s) - margin, float(baseline_window_s[1]))
        mask = interior & (times >= b_start) & (times < b_end)
        source = f"Pre-infusion baseline [{b_start:.1f}, {b_end:.1f}) s"
    else:
        mask = interior.copy()
        onsets = np.asarray(event_onsets_s, dtype=float)
        onsets = onsets[np.isfinite(onsets)]
        if len(onsets):
            raw_excl = [(float(t) - float(event_pre_mask_s), float(t) + float(event_post_mask_s)) for t in onsets]
            excluded_merged = _merge_time_intervals(raw_excl)
            for ex_a, ex_b in excluded_merged:
                mask &= ~((times >= ex_a) & (times <= ex_b))
            source = (
                f"Event-free sweep baseline (excluding −{event_pre_mask_s:g}/+{event_post_mask_s:g} s "
                f"around {len(onsets)} external events)"
            )
        else:
            source = "Full interior sweep baseline (no external events)"

    # Form baseline-detrended ΔF/F₀ (%).
    f0 = np.full(len(times), np.nan, dtype=float)
    if baseline_window_s is not None:
        base_valid = mask & np.isfinite(envelope)
        n_base = int(np.count_nonzero(base_valid))
        if n_base >= 10 and float(np.mean(envelope[base_valid])) > 0.0:
            bt = times[base_valid]
            t0 = float(bt[0])
            dt = 1.0 / max(float(processed.output_hz), 1e-6)
            fit_params, _, _, _, _ = fit_double_exp_offset(bt - t0, envelope[base_valid], dt, cancel)
            f0 = evaluate_double_exp_offset(fit_params, np.maximum(times, t0), t0)
        elif n_base >= 1:
            f0 = np.full(len(times), float(np.mean(envelope[base_valid])), dtype=float)
    else:
        bleach = processed.sweep_bleach
        if bleach is None and len(times) >= 10:
            bleach = fit_sweep_bleach_detrend(processed, duration_s, cancel=cancel)
        if bleach is not None:
            f0 = np.asarray(bleach.bleach_curve, dtype=float)
        else:
            valid_env = envelope[interior & np.isfinite(envelope)]
            med = float(np.median(valid_env)) if len(valid_env) else np.nan
            f0 = np.full(len(times), med, dtype=float)

    valid_f0 = np.isfinite(f0) & (f0 > 1e-12)
    dff = np.full(len(times), np.nan, dtype=float)
    ok = valid_f0 & np.isfinite(envelope)
    with np.errstate(over="ignore", invalid="ignore"):
        dff[ok] = 100.0 * (envelope[ok] - f0[ok]) / f0[ok]

    return detect_spontaneous_peaks(
        times,
        dff,
        processed.output_hz,
        baseline_mask=mask,
        min_height_pct=min_height_pct,
        top_pct=top_pct,
        min_distance_s=min_distance_s,
        baseline_source=source,
        excluded_intervals_s=tuple(excluded_merged),
    )


def scale_average_by_spont(avg: Average, info: SpontaneousPeakInfo | None) -> Average:
    """Rescale a ΔF/F₀ (%) Average by 1 / A_spont, or return an empty Average if unavailable."""
    size = len(avg.mean)
    if info is None or not info.usable or not len(avg.numbers):
        return Average([], np.empty((0, size), dtype=float), np.full(size, np.nan, dtype=float), np.full(size, np.nan, dtype=float))
    scale = float(info.a_ref_pct)
    return Average(
        list(avg.numbers),
        avg.trials / scale,
        avg.mean / scale,
        avg.sem / scale,
    )
