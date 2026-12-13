"""Event-relative fluorescence and pre-event bleaching fits."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import least_squares, nnls

from .processing import Processed, checkpoint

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
