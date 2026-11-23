"""Bounded-memory native-rate channel reads with extrema-preserving display bins."""
from dataclasses import dataclass

import h5py
import numpy as np

from .data import Recording, Sweep, _channel
from .processing import checkpoint


@dataclass
class ChannelTrace:
    position: int
    time_s: np.ndarray
    values: np.ndarray
    label: str
    unit: str


def channel_label(recording: Recording, position: int, roles=None) -> str:
    roles = {1: "Vm", 2: "LFP"} if roles is None else roles
    name = roles.get(position, recording.names[position - 1])
    return f"Ch {position} · {name}"


def read_channel_traces(recording: Recording, sweep: Sweep, positions: list[int],
                        start_s: float, end_s: float, cancel=None,
                        max_points: int = 6000, roles=None) -> dict[int, ChannelTrace]:
    start = max(0, min(sweep.samples, int(np.floor(start_s * recording.fs))))
    stop = max(start, min(sweep.samples, int(np.ceil(end_s * recording.fs)) + 1))
    width = max(1, int(np.ceil((stop - start) / max(1, max_points // 2))))
    block_size = max(width, (1_000_000 // width) * width)
    result = {}
    with h5py.File(recording.path, "r") as handle:
        for position in positions:
            checkpoint(cancel)
            if position - 1 not in recording.active:
                continue
            times, values = [], []
            for first in range(start, stop, block_size):
                checkpoint(cancel)
                last = min(stop, first + block_size)
                samples = _channel(handle, recording, sweep, position, slice(first, last))
                if width == 1:
                    indexes = np.arange(len(samples))
                else:
                    n = len(samples) // width
                    blocks = samples[:n * width].reshape(n, width)
                    bases = np.arange(n) * width
                    indexes = np.sort(np.concatenate((bases + np.argmin(blocks, axis=1),
                              bases + np.argmax(blocks, axis=1))))
                    tail = samples[n * width:]
                    if len(tail):
                        indexes = np.append(indexes, np.sort([n * width + np.argmin(tail), n * width + np.argmax(tail)]))
                times.append((indexes + first) / recording.fs)
                values.append(samples[indexes])
            result[position] = ChannelTrace(position, np.concatenate(times) if times else np.empty(0),
                                            np.concatenate(values) if values else np.empty(0),
                                            channel_label(recording, position, roles), recording.units[position - 1])
    return result
