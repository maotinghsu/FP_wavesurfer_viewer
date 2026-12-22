"""Numerical processing; no GUI, disk writes, or acquisition hardware."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np
from scipy import ndimage, signal

if TYPE_CHECKING:
    from .epochs import SweepBleachDetrend


PROCESSING_MODES = (
    ("demodulation", "Carrier demodulation"),
    ("interleaved_ttl", "Interleaved TTL"),
)
_VALID_PROCESSING_MODES = {key for key, _ in PROCESSING_MODES}

POST_FILTERS = (
    ("none", "None"),
    ("butterworth", "Butterworth"),
    ("gaussian", "Gaussian"),
)
_VALID_POST_FILTERS = {key for key, _ in POST_FILTERS}


def _json_float(value: float) -> float | None:
    val = float(value)
    return val if np.isfinite(val) else None


def uses_ao_schedule(fp_channel: int, ttl_channel: int) -> bool:
    """Return True when TTL timing uses the WaveSurfer AO schedule (0 or same channel as FP)."""
    return ttl_channel == 0 or ttl_channel == fp_channel


class Cancelled(Exception):
    pass


def checkpoint(cancel: Callable[[], bool] | None = None) -> None:
    if cancel and cancel():
        raise Cancelled("Cancelled")


@dataclass(frozen=True)
class Parameters:
    carrier_hz: float = 531.0
    lowpass_hz: float = 10.0
    output_hz: float = 100.0
    alignment_channel: int = 3
    syringe_channel: int = 4
    fp_channel: int = 5
    pulse_threshold_v: float = 2.5
    green_channel: int = 6
    green_carrier_hz: float = 331.0
    green_enabled: bool = False
    vm_channel: int = 1
    lfp_channel: int = 2
    piezo_channel: int = 0
    red_enabled: bool = True
    processing_mode: str = "demodulation"
    red_ttl_channel: int = 0
    green_ttl_channel: int = 0
    ttl_period_ms: float = 20.0
    ttl_pulse_ms: float = 5.0
    green_ttl_delay_ms: float = 0.0
    red_ttl_delay_ms: float = 10.0
    ttl_threshold_v: float = 2.5
    ttl_skip_ms: float = 2.0
    ttl_avg_ms: float = 3.0
    ttl_dark_skip_ms: float = 2.0
    ttl_dark_avg_ms: float = 3.0
    ttl_subtract_dark: bool = True
    bleach_detrend: bool = True
    dark_baseline_enabled: bool = False
    dark_baseline_path: str = ""
    dark_baseline_sweep: str = ""
    post_filter: str = "none"
    post_filter_hz: float = 10.0
    post_filter_order: int = 2

    def validate(self, fs: float) -> None:
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("Acquisition rate must be finite and positive.")
        if not np.isfinite(self.pulse_threshold_v):
            raise ValueError("Pulse threshold must be finite.")
        if self.processing_mode not in _VALID_PROCESSING_MODES:
            raise ValueError(f"Unknown FP processing mode: {self.processing_mode}")
        if self.post_filter not in _VALID_POST_FILTERS:
            raise ValueError(f"Unknown post-extraction filter: {self.post_filter}")
        if not np.isfinite(self.post_filter_hz) or self.post_filter_hz <= 0:
            raise ValueError("Post-extraction low-pass cutoff must be finite and positive.")
        if type(self.post_filter_order) is not int or not (1 <= self.post_filter_order <= 8):
            raise ValueError("Butterworth filter order must be an integer between 1 and 8.")
        if (type(self.red_enabled) is not bool or type(self.green_enabled) is not bool
                or type(self.ttl_subtract_dark) is not bool or type(self.bleach_detrend) is not bool
                or type(self.dark_baseline_enabled) is not bool):
            raise ValueError("Enable, dark-subtraction, and bleach-detrend flags must be boolean.")
        if not isinstance(self.dark_baseline_path, str) or not isinstance(self.dark_baseline_sweep, str):
            raise ValueError("Dark-environment baseline path and sweep must be strings.")
        if self.dark_baseline_enabled and not self.dark_baseline_path.strip():
            raise ValueError("Select a dark-environment baseline H5 file before enabling dark baseline subtraction.")
        if not self.red_enabled and not self.green_enabled:
            raise ValueError("Enable at least one FP channel (Red or Green).")
        if any(type(c) is not int or c < 1 for c in (
            self.alignment_channel, self.syringe_channel, self.fp_channel,
            self.green_channel, self.vm_channel, self.lfp_channel,
        )):
            raise ValueError("Channel positions must be positive whole numbers (one-based).")
        if any(type(c) is not int or c < 0 for c in (self.piezo_channel, self.red_ttl_channel, self.green_ttl_channel)):
            raise ValueError("Piezo and TTL channel positions must be zero or a positive header position.")
        if self.alignment_channel == self.syringe_channel:
            raise ValueError("Alignment and syringe must use different channels.")
        used: dict[int, str] = {
            self.alignment_channel: "Alignment",
            self.syringe_channel: "Syringe",
        }
        active_specs: list[tuple[str, int]] = []
        if self.red_enabled:
            active_specs.append(("Red FP", self.fp_channel))
        if self.green_enabled:
            active_specs.append(("Green FP", self.green_channel))
        if self.processing_mode == "interleaved_ttl":
            if self.red_enabled and not uses_ao_schedule(self.fp_channel, self.red_ttl_channel):
                active_specs.append(("Red TTL", self.red_ttl_channel))
            if self.green_enabled and not uses_ao_schedule(self.green_channel, self.green_ttl_channel):
                active_specs.append(("Green TTL", self.green_ttl_channel))
        for label, ch in active_specs:
            if ch in used:
                raise ValueError(f"{label} must use a separate header channel from {used[ch]}.")
            used[ch] = label

        if self.processing_mode == "demodulation":
            values = [self.carrier_hz, self.green_carrier_hz, self.lowpass_hz, self.output_hz]
            if not np.all(np.isfinite(values)):
                raise ValueError("All carrier demodulation parameters must be finite.")
            if not 0 < self.output_hz <= fs:
                raise ValueError(f"Output rate must be greater than 0 and no more than {fs:g} Hz.")
            if self.post_filter != "none" and not (self.post_filter_hz < self.output_hz / 2):
                raise ValueError("Post-extraction low-pass cutoff must be below half the output rate (Nyquist).")
            if self.red_enabled:
                if not 0 < self.carrier_hz < fs / 2:
                    raise ValueError(f"Carrier must be between 0 and {fs / 2:g} Hz (input Nyquist).")
                if not 0 < self.lowpass_hz < min(self.carrier_hz, fs / 2 - self.carrier_hz, self.output_hz / 2):
                    raise ValueError("Low-pass cutoff must be below the carrier, its distance from input Nyquist, and half the output rate.")
            else:
                if self.carrier_hz <= 0:
                    raise ValueError("Red carrier must be finite and positive.")
            if self.green_enabled:
                if self.green_carrier_hz <= 0:
                    raise ValueError("Green carrier must be finite and positive.")
                if not 0 < self.lowpass_hz < min(self.green_carrier_hz, fs / 2 - self.green_carrier_hz, self.output_hz / 2):
                    raise ValueError("Green carrier and low-pass cutoff must fit within the acquisition bandwidth.")
            else:
                if self.green_carrier_hz <= 0:
                    raise ValueError("Green carrier must be finite and positive.")
        else:
            ttl_vals = [
                self.ttl_period_ms, self.ttl_pulse_ms, self.green_ttl_delay_ms, self.red_ttl_delay_ms,
                self.ttl_threshold_v, self.ttl_skip_ms, self.ttl_avg_ms,
                self.ttl_dark_skip_ms, self.ttl_dark_avg_ms,
            ]
            if not np.all(np.isfinite(ttl_vals)):
                raise ValueError("All Interleaved TTL parameters must be finite.")
            if (self.ttl_skip_ms < 0 or self.ttl_dark_skip_ms < 0 or self.ttl_dark_avg_ms < 0
                    or self.green_ttl_delay_ms < 0 or self.red_ttl_delay_ms < 0):
                raise ValueError("TTL delay, skip, and dark window periods cannot be negative.")
            if self.ttl_period_ms <= 0 or self.ttl_pulse_ms <= 0 or self.ttl_pulse_ms >= self.ttl_period_ms:
                raise ValueError("TTL pulse width must be positive and shorter than the cycle period.")
            if self.ttl_avg_ms <= 0:
                raise ValueError("TTL ON average window must be greater than 0 ms.")
            if int(round(self.ttl_avg_ms * 1e-3 * fs)) < 1:
                raise ValueError("TTL average window must cover at least one sample at the acquisition rate.")
            if self.ttl_dark_avg_ms > 0 and int(round(self.ttl_dark_avg_ms * 1e-3 * fs)) < 1:
                raise ValueError("TTL dark window must be 0 (full dark) or cover at least one sample at the acquisition rate.")
            using_schedule = ((self.red_enabled and uses_ao_schedule(self.fp_channel, self.red_ttl_channel))
                              or (self.green_enabled and uses_ao_schedule(self.green_channel, self.green_ttl_channel)))
            if using_schedule and self.ttl_skip_ms >= self.ttl_pulse_ms:
                raise ValueError("Skip after rise must be shorter than the pulse width.")


@dataclass(frozen=True)
class TTLDiagnostics:
    pulse_count: int
    dropped_pulses: int
    dark_interval_count: int
    paired_dark_count: int
    median_pulse_rate_hz: float
    median_pulse_width_ms: float
    median_duty_cycle_pct: float
    dark_mean: float
    dark_cycle_sd: float
    dark_sample_sd: float
    dark_subtracted: bool
    skip_ms: float
    avg_ms: float
    dark_skip_ms: float
    dark_avg_ms: float
    ttl_channel: int
    timing_source: str = "ao_schedule"
    period_ms: float = 20.0
    pulse_ms: float = 5.0
    delay_ms: float = 0.0
    warnings: tuple[str, ...] = ()

    def metadata(self) -> dict:
        return {
            "pulse_count": int(self.pulse_count),
            "dropped_pulses": int(self.dropped_pulses),
            "dark_interval_count": int(self.dark_interval_count),
            "paired_dark_count": int(self.paired_dark_count),
            "median_pulse_rate_hz": _json_float(self.median_pulse_rate_hz),
            "median_pulse_width_ms": _json_float(self.median_pulse_width_ms),
            "median_duty_cycle_pct": _json_float(self.median_duty_cycle_pct),
            "dark_mean": _json_float(self.dark_mean),
            "dark_cycle_sd": _json_float(self.dark_cycle_sd),
            "dark_sample_sd": _json_float(self.dark_sample_sd),
            "dark_subtracted": bool(self.dark_subtracted),
            "skip_ms": float(self.skip_ms),
            "avg_ms": float(self.avg_ms),
            "dark_skip_ms": float(self.dark_skip_ms),
            "dark_avg_ms": float(self.dark_avg_ms),
            "ttl_channel": int(self.ttl_channel),
            "timing_source": self.timing_source,
            "period_ms": float(self.period_ms),
            "pulse_ms": float(self.pulse_ms),
            "delay_ms": float(self.delay_ms),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class DarkBaselineInfo:
    """Scalar dark-environment baseline extracted from a reference dark H5 sweep."""
    source_h5: str
    sweep_name: str
    fp_color: str
    fp_channel: int
    units: str
    processing_mode: str
    duration_s: float
    sample_count: int
    mean: float
    sd: float
    median: float
    edge_excluded: bool
    file_size: int | None = None
    file_mtime_ns: int | None = None
    warnings: tuple[str, ...] = ()

    def metadata(self) -> dict:
        return {
            "source_h5": self.source_h5,
            "sweep": self.sweep_name,
            "fp_color": self.fp_color,
            "fp_channel": int(self.fp_channel),
            "units": self.units,
            "processing_mode": self.processing_mode,
            "duration_s": _json_float(self.duration_s),
            "sample_count": int(self.sample_count),
            "mean": _json_float(self.mean),
            "sd": _json_float(self.sd),
            "median": _json_float(self.median),
            "edge_excluded": bool(self.edge_excluded),
            "file_size_bytes": self.file_size,
            "file_mtime_ns": self.file_mtime_ns,
            "warnings": list(self.warnings),
        }

    def short_summary(self) -> str:
        unit_suffix = f" {self.units}" if self.units else ""
        return f"−{self.mean:.4g} ± {self.sd:.3g}{unit_suffix}"


@dataclass(frozen=True)
class PostFilterInfo:
    """Provenance for optional post-extraction zero-phase FP low-pass filtering."""
    filter_type: str
    cutoff_hz: float
    order: int | None
    effective_order: int | None
    design_cutoff_hz: float | None
    sigma_ms: float | None
    sigma_samples: float | None
    sample_rate_hz: float
    edge_margin_s: float
    warnings: tuple[str, ...] = ()

    def metadata(self) -> dict:
        return {
            "filter_type": self.filter_type,
            "cutoff_hz": _json_float(self.cutoff_hz),
            "order": int(self.order) if self.order is not None else None,
            "effective_order": int(self.effective_order) if self.effective_order is not None else None,
            "design_cutoff_hz": _json_float(self.design_cutoff_hz) if self.design_cutoff_hz is not None else None,
            "sigma_ms": _json_float(self.sigma_ms) if self.sigma_ms is not None else None,
            "sigma_samples": _json_float(self.sigma_samples) if self.sigma_samples is not None else None,
            "sample_rate_hz": _json_float(self.sample_rate_hz),
            "edge_margin_s": _json_float(self.edge_margin_s),
            "warnings": list(self.warnings),
        }

    def short_summary(self) -> str:
        if self.filter_type == "butterworth":
            ord_txt = f"order {self.order}, zero-phase" if self.order is not None else "zero-phase"
            return f"Butterworth LP {self.cutoff_hz:g} Hz ({ord_txt})"
        if self.filter_type == "gaussian":
            sig_txt = f"σ = {self.sigma_ms:.3g} ms" if self.sigma_ms is not None else ""
            return f"Gaussian LP {self.cutoff_hz:g} Hz ({sig_txt})" if sig_txt else f"Gaussian LP {self.cutoff_hz:g} Hz"
        return f"LP {self.cutoff_hz:g} Hz"


@dataclass
class Processed:
    time_s: np.ndarray
    envelope: np.ndarray
    output_hz: float
    edge_margin_s: float
    raw_on: np.ndarray | None = None
    dark_mean: np.ndarray | None = None
    dark_sd: np.ndarray | None = None
    ttl_info: TTLDiagnostics | None = None
    on_windows_s: np.ndarray | None = None
    dark_windows_s: np.ndarray | None = None
    sweep_bleach: SweepBleachDetrend | None = None
    dark_baseline: DarkBaselineInfo | None = None
    post_filter: PostFilterInfo | None = None


def apply_dark_baseline(processed: Processed, dark: DarkBaselineInfo) -> Processed:
    """Return a copy of `processed` with the dark-environment baseline mean subtracted from `envelope`."""
    if not np.isfinite(dark.mean):
        raise ValueError("Dark-environment baseline mean must be finite.")
    corrected = np.asarray(processed.envelope, dtype=float) - float(dark.mean)
    warnings = list(dark.warnings)
    finite = corrected[np.isfinite(corrected)]
    if len(finite) and float(np.median(finite)) <= 0.0:
        msg = (
            f"Subtracting dark baseline ({dark.mean:.4g} {dark.units or ''}".rstrip()
            + ") left a non-positive median FP envelope; verify that the selected dark baseline file matches this recording."
        )
        if msg not in warnings:
            warnings.append(msg)
    info = DarkBaselineInfo(
        source_h5=dark.source_h5,
        sweep_name=dark.sweep_name,
        fp_color=dark.fp_color,
        fp_channel=dark.fp_channel,
        units=dark.units,
        processing_mode=dark.processing_mode,
        duration_s=dark.duration_s,
        sample_count=dark.sample_count,
        mean=dark.mean,
        sd=dark.sd,
        median=dark.median,
        edge_excluded=dark.edge_excluded,
        file_size=dark.file_size,
        file_mtime_ns=dark.file_mtime_ns,
        warnings=tuple(warnings),
    )
    return Processed(
        time_s=processed.time_s,
        envelope=corrected,
        output_hz=processed.output_hz,
        edge_margin_s=processed.edge_margin_s,
        raw_on=processed.raw_on,
        dark_mean=processed.dark_mean,
        dark_sd=processed.dark_sd,
        ttl_info=processed.ttl_info,
        on_windows_s=processed.on_windows_s,
        dark_windows_s=processed.dark_windows_s,
        sweep_bleach=processed.sweep_bleach,
        dark_baseline=info,
        post_filter=processed.post_filter,
    )


def gaussian_sigma_s(cutoff_hz: float) -> float:
    """Return time-domain Gaussian standard deviation (seconds) for a -3 dB cutoff in Hz."""
    fc = float(cutoff_hz)
    if not np.isfinite(fc) or fc <= 0.0:
        raise ValueError("Gaussian low-pass cutoff must be finite and positive.")
    return float(np.sqrt(np.log(2.0)) / (2.0 * np.pi * fc))


def post_filter_cache_key(params: Parameters) -> tuple:
    """Return a cache-key fragment capturing post-extraction low-pass filter settings."""
    if params.post_filter == "none":
        return ("none",)
    if params.post_filter == "butterworth":
        return ("butterworth", float(params.post_filter_hz), int(params.post_filter_order))
    return (params.post_filter, float(params.post_filter_hz))


def post_filter_description(params: Parameters) -> str | None:
    """Return a concise human-readable description of active post-filter settings, or None when off."""
    if params.post_filter == "none":
        return None
    if params.post_filter == "butterworth":
        return f"Butterworth LP {params.post_filter_hz:g} Hz (order {params.post_filter_order}, zero-phase)"
    if params.post_filter == "gaussian":
        sigma_ms = gaussian_sigma_s(params.post_filter_hz) * 1e3
        return f"Gaussian LP {params.post_filter_hz:g} Hz (σ = {sigma_ms:.3g} ms)"
    return None


def apply_post_filter(
    processed: Processed,
    params: Parameters,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> Processed:
    """Apply optional zero-phase Butterworth or Gaussian low-pass filtering to an extracted FP envelope."""
    if params.post_filter == "none":
        return processed
    if params.post_filter not in _VALID_POST_FILTERS:
        raise ValueError(f"Unknown post-extraction filter: {params.post_filter}")
    fc = float(params.post_filter_hz)
    if not np.isfinite(fc) or fc <= 0.0:
        raise ValueError("Post-extraction low-pass cutoff must be finite and positive.")
    if type(params.post_filter_order) is not int or not (1 <= params.post_filter_order <= 8):
        raise ValueError("Butterworth filter order must be an integer between 1 and 8.")

    fs = float(processed.output_hz)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError("Extracted FP sample rate must be finite and positive.")
    if not (fc < fs / 2.0):
        raise ValueError(
            f"Post-extraction low-pass cutoff ({fc:g} Hz) must be below half the extracted FP rate "
            f"({fs / 2.0:g} Hz Nyquist)."
        )

    checkpoint(cancel)
    values = np.asarray(processed.envelope, dtype=np.float64)
    n = len(values)
    finite = np.isfinite(values)
    if n == 0 or not np.any(finite):
        raise ValueError("Extracted FP trace contains no finite samples to filter.")

    warnings_list: list[str] = []
    if params.post_filter == "butterworth":
        if n < 4:
            raise ValueError("Extracted FP trace is too short for the selected Butterworth low-pass filter.")
        order = int(params.post_filter_order)
        # Bilinearly pre-warped single-pass cutoff so zero-phase sosfiltfilt has exact -3 dB at fc
        # while remaining strictly below Nyquist for all 0 < fc < fs / 2.
        omega_c = float(np.tan(np.pi * fc / fs))
        omega_d = omega_c / ((np.sqrt(2.0) - 1.0) ** (1.0 / (2.0 * order)))
        design_hz = min(float((fs / np.pi) * np.arctan(omega_d)), fs * 0.499999)
        sos = signal.butter(order, design_hz, fs=fs, output="sos")
        pad = min(n - 1, max(3 * (2 * sos.shape[0] + 1), int(np.ceil(3.0 * fs / fc))))
        progress(f"Applying Butterworth low-pass ({fc:g} Hz, order {order})…")
        checkpoint(cancel)
        if np.all(finite):
            filtered = signal.sosfiltfilt(sos, values, padlen=pad)
        else:
            idx = np.arange(n, dtype=np.float64)
            valid_idx = np.flatnonzero(finite).astype(np.float64)
            bridged = np.interp(idx, valid_idx, values[finite])
            filtered = signal.sosfiltfilt(sos, bridged, padlen=pad)
            filtered[~finite] = np.nan
            warnings_list.append(
                f"Post-filter (Butterworth): linearly bridged {int(np.count_nonzero(~finite))} non-finite sample(s) before zero-phase filtering."
            )
        post_margin = 3.0 / fc
        info = PostFilterInfo(
            filter_type="butterworth",
            cutoff_hz=fc,
            order=order,
            effective_order=2 * order,
            design_cutoff_hz=design_hz,
            sigma_ms=None,
            sigma_samples=None,
            sample_rate_hz=fs,
            edge_margin_s=post_margin,
            warnings=tuple(warnings_list),
        )
    else:
        sigma_s = gaussian_sigma_s(fc)
        sigma_n = sigma_s * fs
        progress(f"Applying Gaussian low-pass ({fc:g} Hz, σ = {sigma_s * 1e3:.2f} ms)…")
        checkpoint(cancel)
        if np.all(finite):
            filtered = ndimage.gaussian_filter1d(values, sigma=sigma_n, mode="reflect")
        else:
            safe = np.where(finite, values, 0.0)
            num = ndimage.gaussian_filter1d(safe, sigma=sigma_n, mode="reflect")
            den = ndimage.gaussian_filter1d(finite.astype(np.float64), sigma=sigma_n, mode="reflect")
            filtered = np.full(n, np.nan, dtype=np.float64)
            ok = finite & (den > 1e-12)
            filtered[ok] = num[ok] / den[ok]
            warnings_list.append(
                f"Post-filter (Gaussian): normalized around {int(np.count_nonzero(~finite))} non-finite sample(s)."
            )
        post_margin = 3.0 * sigma_s
        info = PostFilterInfo(
            filter_type="gaussian",
            cutoff_hz=fc,
            order=None,
            effective_order=None,
            design_cutoff_hz=None,
            sigma_ms=sigma_s * 1e3,
            sigma_samples=sigma_n,
            sample_rate_hz=fs,
            edge_margin_s=post_margin,
            warnings=tuple(warnings_list),
        )

    checkpoint(cancel)
    return Processed(
        time_s=processed.time_s,
        envelope=filtered,
        output_hz=processed.output_hz,
        edge_margin_s=max(float(processed.edge_margin_s), float(post_margin)),
        raw_on=processed.raw_on,
        dark_mean=processed.dark_mean,
        dark_sd=processed.dark_sd,
        ttl_info=processed.ttl_info,
        on_windows_s=processed.on_windows_s,
        dark_windows_s=processed.dark_windows_s,
        sweep_bleach=processed.sweep_bleach,
        dark_baseline=processed.dark_baseline,
        post_filter=info,
    )


def pulse_intervals(values: np.ndarray, fs: float, threshold: float = 2.5) -> np.ndarray:
    """Threshold at native sample rate; ignore spikes shorter than one millisecond.

    Intervals are half-open. A recording that begins high has an interval at zero.
    The caller excludes that boundary from measured alignment rising edges.
    """
    high = np.asarray(values) > threshold
    edges = np.diff(np.concatenate(([False], high, [False])).astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    keep = ends - starts >= max(1, int(np.ceil(fs * .001)))
    return np.column_stack((starts[keep], ends[keep])).astype(float) / fs


def demodulate(values: np.ndarray, fs: float, params: Parameters,
               cancel: Callable[[], bool] | None = None,
               progress: Callable[[str], None] = lambda _: None) -> Processed:
    params.validate(fs)
    checkpoint(cancel)
    if len(values) < max(64, int(fs / params.lowpass_hz)):
        raise ValueError("Recording is too short for the selected low-pass cutoff.")
    if not np.all(np.isfinite(values)):
        raise ValueError("FP samples contain non-finite values. Select a complete, valid sweep.")
    sos = signal.butter(4, params.lowpass_hz, fs=fs, output="sos")
    # A longer reflection pad than the SOS default handles the carrier startup
    # at this very low cutoff. Residual boundary uncertainty is reported to the UI.
    pad = min(len(values) - 1, int(np.ceil(3 * fs / params.lowpass_hz)))
    phase = np.arange(len(values), dtype=float) * (2 * np.pi * params.carrier_hz / fs)
    centered = values - np.mean(values)
    progress("Demodulating in-phase component…")
    in_phase = signal.sosfiltfilt(sos, centered * np.cos(phase), padlen=pad)
    checkpoint(cancel)
    progress("Demodulating quadrature component…")
    quadrature = signal.sosfiltfilt(sos, centered * np.sin(phase), padlen=pad)
    del phase, centered
    checkpoint(cancel)
    envelope = 2 * np.hypot(in_phase, quadrature)
    del in_phase, quadrature
    progress("Anti-alias resampling…")
    ratio = (Fraction(str(params.output_hz)) / Fraction(str(fs))).limit_denominator(100000)
    actual_rate = fs * ratio.numerator / ratio.denominator
    if not np.isclose(actual_rate, params.output_hz, rtol=1e-8):
        raise ValueError("Choose an output rate with a practical rational ratio to acquisition rate.")
    envelope = signal.resample_poly(envelope, ratio.numerator, ratio.denominator, padtype="line")
    checkpoint(cancel)
    return Processed(np.arange(len(envelope)) / actual_rate, envelope, actual_rate, 3 / params.lowpass_hz)


def _contiguous_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return half-open sample index intervals [start, end) where boolean mask is True."""
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def _window_mean_sd(
    values: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    cancel: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float64 mean and sample SD (ddof=1) for each [start, end) window."""
    count = len(starts)
    means = np.empty(count, dtype=float)
    sds = np.zeros(count, dtype=float)
    if count == 0:
        return means, sds
    lengths = ends - starts
    uniform = int(lengths[0])
    if np.all(lengths == uniform) and uniform <= 4096:
        offsets = np.arange(uniform, dtype=np.intp)
        chunk = 10_000
        for pos in range(0, count, chunk):
            checkpoint(cancel)
            idx = starts[pos:pos + chunk, None] + offsets
            block = np.asarray(values[idx], dtype=np.float64)
            means[pos:pos + chunk] = np.mean(block, axis=1)
            if uniform >= 2:
                sds[pos:pos + chunk] = np.std(block, axis=1, ddof=1)
    else:
        for i in range(count):
            if i % 10_000 == 0:
                checkpoint(cancel)
            seg = np.asarray(values[int(starts[i]):int(ends[i])], dtype=np.float64)
            means[i] = float(np.mean(seg))
            if len(seg) >= 2:
                sds[i] = float(np.std(seg, ddof=1))
    return means, sds


def _scheduled_pulse_bounds(
    n_samples: int,
    fs: float,
    period_ms: float,
    pulse_ms: float,
    delay_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return half-open [rise, fall) sample bounds for a periodic AO pulse schedule."""
    period_s = period_ms * 1e-3
    pulse_s = pulse_ms * 1e-3
    delay_s = delay_ms * 1e-3
    duration_s = n_samples / fs
    if duration_s <= delay_s:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    count = int(np.floor((duration_s - delay_s) / period_s)) + 1
    k = np.arange(count, dtype=np.float64)
    rises = np.rint((delay_s + k * period_s) * fs).astype(np.intp)
    falls = np.rint((delay_s + k * period_s + pulse_s) * fs).astype(np.intp)
    keep = (rises >= 0) & (rises < n_samples) & (falls > rises)
    return rises[keep], falls[keep]


def _mark_intervals_mask(mask: np.ndarray, rises: np.ndarray, falls: np.ndarray) -> None:
    """Set boolean mask[r:min(f, len(mask))] = True for all intervals."""
    if len(rises) == 0:
        return
    n = len(mask)
    diff = np.zeros(n + 1, dtype=np.int32)
    np.add.at(diff, np.clip(rises, 0, n), 1)
    np.add.at(diff, np.clip(falls, 0, n), -1)
    mask |= np.cumsum(diff[:-1]) > 0


def extract_interleaved_ttl(
    values: np.ndarray,
    ttl: np.ndarray | None,
    fs: float,
    params: Parameters,
    *,
    color: str = "green",
    other_ttls: Sequence[np.ndarray] = (),
    other_delays_ms: Sequence[float] = (),
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> Processed:
    """Extract one FP point per interleaved LED cycle and dark-cycle background noise."""
    if color not in ("red", "green"):
        raise ValueError(f"Unknown FP color: {color}")
    if params.processing_mode != "interleaved_ttl":
        raise ValueError("Interleaved TTL extraction requires processing_mode='interleaved_ttl'.")
    params.validate(fs)
    checkpoint(cancel)

    values = np.asarray(values, dtype=np.float64)
    n_samples = len(values)
    if n_samples < 2:
        raise ValueError("FP recording must contain at least 2 samples.")
    if not np.all(np.isfinite(values)):
        raise ValueError("FP samples contain non-finite values. Select a complete, valid sweep.")
    for other in other_ttls:
        other_arr = np.asarray(other, dtype=np.float64)
        if len(other_arr) != n_samples:
            raise ValueError("Companion LED TTL channel length does not match FP recording length.")
        if not np.all(np.isfinite(other_arr)):
            raise ValueError("Companion LED TTL samples contain non-finite values.")

    ttl_channel = params.green_ttl_channel if color == "green" else params.red_ttl_channel
    delay_ms = params.green_ttl_delay_ms if color == "green" else params.red_ttl_delay_ms
    skip_n = int(round(params.ttl_skip_ms * 1e-3 * fs))
    avg_n = int(round(params.ttl_avg_ms * 1e-3 * fs))
    dark_skip_n = int(round(params.ttl_dark_skip_ms * 1e-3 * fs))
    dark_avg_n = int(round(params.ttl_dark_avg_ms * 1e-3 * fs)) if params.ttl_dark_avg_ms > 0 else 0

    any_led_on = np.zeros(n_samples, dtype=bool)
    if ttl is None:
        timing_source = "ao_schedule"
        progress(f"Applying {color} interleaved schedule ({1000.0 / params.ttl_period_ms:g} Hz)…")
        rises, falls = _scheduled_pulse_bounds(
            n_samples, fs, params.ttl_period_ms, params.ttl_pulse_ms, delay_ms
        )
        _mark_intervals_mask(any_led_on, rises, falls)
        win_starts_raw = rises + skip_n
        win_ends_raw = np.minimum(win_starts_raw + avg_n, np.minimum(falls, n_samples))
        valid_pulse = (
            (win_ends_raw > win_starts_raw)
            & ~((falls > n_samples) & ((win_ends_raw - win_starts_raw) < avg_n))
        )
    else:
        timing_source = "external_ttl"
        ttl_arr = np.asarray(ttl, dtype=np.float64)
        if len(ttl_arr) != n_samples:
            raise ValueError("FP and TTL channels must have matching lengths.")
        if not np.all(np.isfinite(ttl_arr)):
            raise ValueError(f"{color.capitalize()} TTL samples contain non-finite values.")
        progress(f"Detecting {color} TTL pulses…")
        on_mask = ttl_arr > params.ttl_threshold_v
        any_led_on |= on_mask
        rises, falls = _contiguous_runs(on_mask)
        win_starts_raw = rises + skip_n
        win_ends_raw = np.minimum(win_starts_raw + avg_n, falls)
        valid_pulse = (
            (rises > 0)
            & (win_ends_raw > win_starts_raw)
            & ~((falls == n_samples) & ((win_ends_raw - win_starts_raw) < avg_n))
        )
    checkpoint(cancel)

    dropped_pulses = int(len(rises) - np.count_nonzero(valid_pulse))
    kept_rises = rises[valid_pulse]
    kept_falls = np.minimum(falls[valid_pulse], n_samples)
    win_starts = win_starts_raw[valid_pulse]
    win_ends = win_ends_raw[valid_pulse]

    if len(kept_rises) == 0:
        if timing_source == "ao_schedule":
            raise ValueError(
                f"No valid {color} pulses fit in this sweep for period {params.ttl_period_ms:g} ms, "
                f"pulse {params.ttl_pulse_ms:g} ms, delay {delay_ms:g} ms, skip {params.ttl_skip_ms:g} ms."
            )
        raise ValueError(
            f"No valid {color} TTL pulses found on channel {ttl_channel} "
            f"(threshold {params.ttl_threshold_v:g} V, skip {params.ttl_skip_ms:g} ms)."
        )

    progress(f"Averaging {color} ON windows ({len(kept_rises):,} pulses)…")
    raw_on, _ = _window_mean_sd(values, win_starts, win_ends, cancel)
    time_s = 0.5 * (win_starts + win_ends - 1) / fs

    warnings_list: list[str] = []
    if dropped_pulses > 0:
        warnings_list.append(
            f"{color.capitalize()} TTL: skipped {dropped_pulses} boundary or short pulse(s)."
        )
    if np.any((win_ends - win_starts) < avg_n):
        warnings_list.append(
            f"{color.capitalize()} TTL: some ON windows were clamped at the pulse falling edge."
        )

    if len(kept_rises) >= 2:
        median_period_samples = float(np.median(np.diff(kept_rises)))
        median_period_s = median_period_samples / fs
        output_hz = float(1.0 / median_period_s) if median_period_s > 0 else float(fs)
    else:
        median_period_samples = float(max(1, int(np.median(kept_falls - kept_rises))))
        median_period_s = float("nan")
        output_hz = float(fs / median_period_samples)
    median_width_samples = float(np.median(kept_falls - kept_rises))
    median_pulse_width_ms = median_width_samples * 1e3 / fs
    median_duty_cycle_pct = (
        100.0 * (median_width_samples / median_period_samples)
        if np.isfinite(median_period_s) and median_period_samples > 0
        else float("nan")
    )

    progress(f"Measuring {color} dark-cycle background…")
    for other_delay in other_delays_ms:
        p_rises, p_falls = _scheduled_pulse_bounds(
            n_samples, fs, params.ttl_period_ms, params.ttl_pulse_ms, float(other_delay)
        )
        _mark_intervals_mask(any_led_on, p_rises, p_falls)
    for other in other_ttls:
        any_led_on |= np.asarray(other, dtype=np.float64) > params.ttl_threshold_v
    d_starts, d_ends = _contiguous_runs(~any_led_on)
    checkpoint(cancel)

    dk_starts_raw = d_starts + dark_skip_n
    dk_ends_raw = np.minimum(dk_starts_raw + dark_avg_n, d_ends) if dark_avg_n > 0 else d_ends
    valid_dark = dk_ends_raw > dk_starts_raw
    dk_starts = dk_starts_raw[valid_dark]
    dk_ends = dk_ends_raw[valid_dark]
    dark_interval_count = int(len(dk_starts))

    dark_means_win, dark_sds_win = _window_mean_sd(values, dk_starts, dk_ends, cancel)
    paired_dark_mean = np.full(len(kept_rises), np.nan, dtype=np.float64)
    paired_dark_sd = np.full(len(kept_rises), np.nan, dtype=np.float64)
    paired_dark_start = np.full(len(kept_rises), np.nan, dtype=np.float64)
    paired_dark_end = np.full(len(kept_rises), np.nan, dtype=np.float64)

    if dark_interval_count > 0:
        max_gap = max(int(round(1.5 * median_period_samples)), 1)
        idx = np.searchsorted(d_starts[valid_dark], kept_falls, side="left")
        valid_d_starts = d_starts[valid_dark]
        valid_d_ends = d_ends[valid_dark]
        for i in range(len(kept_rises)):
            if i % 10_000 == 0:
                checkpoint(cancel)
            pos = int(idx[i])
            if pos < dark_interval_count and (valid_d_starts[pos] - kept_falls[i]) <= max_gap:
                paired_dark_mean[i] = dark_means_win[pos]
                paired_dark_sd[i] = dark_sds_win[pos]
                paired_dark_start[i] = float(dk_starts[pos]) / fs
                paired_dark_end[i] = float(dk_ends[pos]) / fs
            elif pos > 0 and (kept_rises[i] - valid_d_ends[pos - 1]) <= max_gap:
                paired_dark_mean[i] = dark_means_win[pos - 1]
                paired_dark_sd[i] = dark_sds_win[pos - 1]
                paired_dark_start[i] = float(dk_starts[pos - 1]) / fs
                paired_dark_end[i] = float(dk_ends[pos - 1]) / fs

    paired_mask = np.isfinite(paired_dark_mean)
    paired_dark_count = int(np.count_nonzero(paired_mask))
    if params.ttl_subtract_dark:
        if paired_dark_count == 0:
            raise ValueError(
                f"No dark intervals long enough for dark skip ({params.ttl_dark_skip_ms:g} ms) "
                f"when all active LEDs are LOW. Reduce dark skip or check pulse timing."
            )
        if paired_dark_count < len(kept_rises):
            warnings_list.append(
                f"{color.capitalize()} TTL: {len(kept_rises) - paired_dark_count} pulse(s) lacked a nearby dark cycle."
            )
        envelope = raw_on - paired_dark_mean
    else:
        if paired_dark_count == 0:
            warnings_list.append(
                f"{color.capitalize()} TTL: no dark intervals long enough for dark skip; dark noise unavailable."
            )
        envelope = raw_on.copy()

    if paired_dark_count > 0:
        summary_dark_mean = float(np.mean(paired_dark_mean[paired_mask]))
        summary_dark_cycle_sd = (
            float(np.std(paired_dark_mean[paired_mask], ddof=1))
            if paired_dark_count >= 2 else 0.0
        )
        summary_dark_sample_sd = float(np.sqrt(np.mean(paired_dark_sd[paired_mask] ** 2)))
    else:
        summary_dark_mean = float("nan")
        summary_dark_cycle_sd = float("nan")
        summary_dark_sample_sd = float("nan")

    ttl_info = TTLDiagnostics(
        pulse_count=int(len(kept_rises)),
        dropped_pulses=dropped_pulses,
        dark_interval_count=dark_interval_count,
        paired_dark_count=paired_dark_count,
        median_pulse_rate_hz=float(output_hz if np.isfinite(median_period_s) else float("nan")),
        median_pulse_width_ms=float(median_pulse_width_ms),
        median_duty_cycle_pct=float(median_duty_cycle_pct),
        dark_mean=summary_dark_mean,
        dark_cycle_sd=summary_dark_cycle_sd,
        dark_sample_sd=summary_dark_sample_sd,
        dark_subtracted=bool(params.ttl_subtract_dark),
        skip_ms=float(params.ttl_skip_ms),
        avg_ms=float(params.ttl_avg_ms),
        dark_skip_ms=float(params.ttl_dark_skip_ms),
        dark_avg_ms=float(params.ttl_dark_avg_ms),
        ttl_channel=int(ttl_channel),
        timing_source=timing_source,
        period_ms=float(params.ttl_period_ms),
        pulse_ms=float(params.ttl_pulse_ms),
        delay_ms=float(delay_ms),
        warnings=tuple(warnings_list),
    )
    checkpoint(cancel)
    return Processed(
        time_s=time_s,
        envelope=envelope,
        output_hz=output_hz,
        edge_margin_s=0.0,
        raw_on=raw_on,
        dark_mean=paired_dark_mean,
        dark_sd=paired_dark_sd,
        ttl_info=ttl_info,
        on_windows_s=np.column_stack((win_starts.astype(np.float64) / fs, win_ends.astype(np.float64) / fs)),
        dark_windows_s=np.column_stack((paired_dark_start, paired_dark_end)),
    )
