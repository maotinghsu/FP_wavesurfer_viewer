from dataclasses import replace

import numpy as np
import pytest

from fp_viewer.processing import Parameters, Cancelled, demodulate, pulse_intervals


@pytest.mark.parametrize("phase", [0., .71, 2.3])
def test_known_envelope_and_phase(phase):
    fs = 20000.
    t = np.arange(int(fs * 8)) / fs
    expected = 1.5 + .2 * np.sin(2 * np.pi * t)
    x = 3 + expected * np.cos(2 * np.pi * 531 * t + phase)
    result = demodulate(x, fs, Parameters())
    wanted = 1.5 + .2 * np.sin(2 * np.pi * result.time_s)
    good = (result.time_s > 1) & (result.time_s < 7)
    assert np.max(np.abs(result.envelope[good] - wanted[good]) / wanted[good]) < .01
    assert result.output_hz == 100
    assert len(result.envelope) == 800


def test_noise_bleaching_and_carrier_rejection():
    fs = 4000.
    t = np.arange(int(fs * 20)) / fs
    envelope = 2 * np.exp(-t / 40) + .1 * np.sin(2 * np.pi * t)
    rng = np.random.default_rng(12)
    x = 2 + envelope * np.cos(2 * np.pi * 531 * t + .2) + rng.normal(0, .15, len(t))
    result = demodulate(x, fs, Parameters())
    expected = 2 * np.exp(-result.time_s / 40) + .1 * np.sin(2 * np.pi * result.time_s)
    interior = (result.time_s > 1) & (result.time_s < 19)
    assert np.sqrt(np.mean((result.envelope[interior] - expected[interior]) ** 2)) < .03


def test_high_frequency_envelope_does_not_alias():
    fs = 4000.
    t = np.arange(48000) / fs
    x = (1 + .4 * np.sin(2 * np.pi * 81 * t)) * np.cos(2 * np.pi * 531 * t)
    result = demodulate(x, fs, Parameters(output_hz=50))
    good = (result.time_s > 1) & (result.time_s < 11)
    assert np.std(result.envelope[good]) < .001


def test_native_rate_events_preserve_short_pulses():
    x = np.zeros(1000)
    x[25:31] = 5
    x[100:300] = 5
    x[700] = 5  # sub-millisecond spike
    intervals = pulse_intervals(x, 4000)
    assert np.allclose(intervals, [[.00625, .00775], [.025, .075]])
    assert np.allclose(pulse_intervals(np.full(20, 5.), 4000), [[0, .005]])


@pytest.mark.parametrize("changes", [{"carrier_hz": 2000}, {"output_hz": 0}, {"output_hz": 5000},
                                    {"lowpass_hz": 50}, {"carrier_hz": float("nan")},
                                    {"fp_channel": 3}, {"fp_channel": 0}])
def test_invalid_parameters(changes):
    with pytest.raises(ValueError):
        replace(Parameters(), **changes).validate(4000)


def test_short_nonfinite_and_cancelled_input():
    with pytest.raises(ValueError, match="too short"):
        demodulate(np.zeros(10), 4000, Parameters())
    with pytest.raises(ValueError, match="non-finite"):
        demodulate(np.full(4000, np.nan), 4000, Parameters())
    with pytest.raises(Cancelled):
        demodulate(np.ones(4000), 4000, Parameters(), cancel=lambda: True)
