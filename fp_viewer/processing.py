"""Numerical processing; no GUI, disk writes, or acquisition hardware."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

import numpy as np
from scipy import signal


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
    green_carrier_hz: float = 331.
    green_enabled: bool = False
    vm_channel: int = 1
    lfp_channel: int = 2
    piezo_channel: int = 0

    def validate(self, fs: float) -> None:
        values = [self.carrier_hz, self.lowpass_hz, self.output_hz,
                  self.pulse_threshold_v, fs]
        if not np.all(np.isfinite(values)) or fs <= 0:
            raise ValueError("All processing parameters must be finite; acquisition rate must be positive.")
        if not 0 < self.carrier_hz < fs / 2:
            raise ValueError(f"Carrier must be between 0 and {fs / 2:g} Hz (input Nyquist).")
        if not 0 < self.output_hz <= fs:
            raise ValueError(f"Output rate must be greater than 0 and no more than {fs:g} Hz.")
        if not 0 < self.lowpass_hz < min(self.carrier_hz, fs / 2 - self.carrier_hz, self.output_hz / 2):
            raise ValueError("Low-pass cutoff must be below the carrier, its distance from input Nyquist, and half the output rate.")
        if any(type(c) is not int or c < 1 for c in
               (self.alignment_channel, self.syringe_channel, self.fp_channel)):
            raise ValueError("Channel positions must be positive whole numbers (one-based).")
        if len({self.alignment_channel, self.syringe_channel, self.fp_channel}) != 3:
            raise ValueError("FP, alignment and syringe must use different channels.")
        if any(type(c) is not int or c < 1 for c in (self.green_channel, self.vm_channel, self.lfp_channel)):
            raise ValueError("Green FP, Vm and LFP positions must be positive whole numbers.")
        if type(self.piezo_channel) is not int or self.piezo_channel < 0:
            raise ValueError("Piezo position must be zero for Harp CSV or a positive header position.")
        if not np.isfinite(self.green_carrier_hz) or self.green_carrier_hz <= 0:
            raise ValueError("Green carrier must be finite and positive.")
        if self.green_enabled:
            if self.green_channel in (self.fp_channel, self.alignment_channel, self.syringe_channel):
                raise ValueError("Green FP must use a separate header channel.")
            if self.lowpass_hz >= min(self.green_carrier_hz, fs / 2 - self.green_carrier_hz):
                raise ValueError("Green carrier and low-pass cutoff must fit within the acquisition bandwidth.")


@dataclass
class Processed:
    time_s: np.ndarray
    envelope: np.ndarray
    output_hz: float
    edge_margin_s: float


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
