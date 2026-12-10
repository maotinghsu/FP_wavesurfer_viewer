"""Conservative session-to-WaveSurfer clock alignment."""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class Alignment:
    status: str
    offset_s: float = 0.
    scale: float = 1.
    matched: int = 0
    rms_ms: float | None = None
    max_ms: float | None = None
    reason: str = ""
    first_host_index: int = 0
    first_ws_index: int = 0

    @property
    def usable(self) -> bool:
        return self.status in ("automatic", "manual")

    def to_ws(self, session_time):
        return np.asarray(session_time) * self.scale + self.offset_s

    def to_session(self, ws_time):
        return (np.asarray(ws_time) - self.offset_s) / self.scale

    def metadata(self) -> dict:
        return asdict(self)


def _align_few_pulses(ws: np.ndarray, host: np.ndarray,
                      ws_falls: np.ndarray | None, host_falls: np.ndarray | None) -> Alignment | None:
    """Validate pulse widths before aligning 1- or 2-pulse sessions."""
    if ws_falls is None or host_falls is None or not len(ws):
        return None
    wf, hf = np.asarray(ws_falls, dtype=float), np.asarray(host_falls, dtype=float)
    if len(wf) != len(ws) or len(hf) != len(host):
        return None
    if not (np.all(np.isfinite(ws)) and np.all(np.isfinite(host))
            and np.all(np.isfinite(wf)) and np.all(np.isfinite(hf))):
        return None
    if len(ws) > 1 and (np.any(np.diff(ws) <= 0) or np.any(np.diff(host) <= 0)):
        return None
    ws_w, host_w = wf - ws, hf - host
    if not (np.all(ws_w > 0) and np.all(host_w > 0)) or np.max(np.abs(ws_w - host_w)) > .02:
        return None
    if len(ws) == 1:
        offset = float(ws[0] - host[0])
        res_ms = float(abs(ws_w[0] - host_w[0]) * 1000)
        return Alignment(
            "automatic", offset, 1., 1, res_ms, res_ms,
            "Single-pulse width-verified offset estimate (0 ppm nominal drift); physical edge/exposure timing and Harp-clock uncertainty remain.",
        )
    span, ws_span = float(host[1] - host[0]), float(ws[1] - ws[0])
    if span >= 10.:
        scale = ws_span / span
        if abs(scale - 1) > .002:
            return None
    else:
        if abs(ws_span - span) > .02:
            return None
        scale = 1.
    offset = float(np.mean(ws - scale * host))
    res_ms = np.abs(np.r_[ws - (scale * host + offset), ws_w - scale * host_w]) * 1000
    rms = float(np.sqrt(np.mean(res_ms ** 2)))
    maximum = float(np.max(res_ms))
    if maximum > 20:
        return None
    return Alignment(
        "automatic", offset, scale, 2, rms, maximum,
        "Two-pulse width-verified alignment estimate; physical edge/exposure timing and Harp-clock uncertainty remain.",
    )


def align(ws_rises: np.ndarray, host_rises: np.ndarray,
          ws_falls: np.ndarray | None = None, host_falls: np.ndarray | None = None) -> Alignment:
    ws, host = np.asarray(ws_rises, dtype=float), np.asarray(host_rises, dtype=float)
    if not len(host):
        return Alignment("unresolved", reason="No DO3 pulse times were loaded. Select the matching TwoCamera session folder containing DO3Pulses.csv; check the diagnostics if that file is missing or unreadable.")
    if len(ws) != len(host):
        return Alignment("unresolved", reason=f"Pulse count mismatch: WaveSurfer {len(ws)}, DO3 log {len(host)}. Select the correct folder or set manual timing.")
    if len(ws) < 3:
        few = _align_few_pulses(ws, host, ws_falls, host_falls)
        if few is not None:
            return few
        return Alignment("unresolved", reason="At least three corresponding pulses are required to estimate offset and drift.")
    if not np.all(np.isfinite(ws)) or not np.all(np.isfinite(host)) or np.any(np.diff(ws) <= 0) or np.any(np.diff(host) <= 0):
        return Alignment("unresolved", reason="Pulse times must be finite and strictly increasing.")
    # Centering keeps the least-squares calculation well conditioned.
    centered = host - np.mean(host)
    scale = float(np.dot(centered, ws - np.mean(ws)) / np.dot(centered, centered))
    offset = float(np.mean(ws) - scale * np.mean(host))
    residual_ms = (ws - (scale * host + offset)) * 1000
    rms = float(np.sqrt(np.mean(residual_ms ** 2)))
    maximum = float(np.max(np.abs(residual_ms)))
    if abs(scale - 1) > .002 or maximum > 10 or np.max(np.abs(np.diff(ws) - scale * np.diff(host))) > .02:
        return Alignment("unresolved", offset, scale, len(ws), rms, maximum,
                         "Pulse intervals do not support a reliable match (max residual >10 ms or drift >2000 ppm). Check pairing or use manual timing.")
    return Alignment("automatic", offset, scale, len(ws), rms, maximum,
                     "Preview estimate from host command timestamps; physical edge/exposure timing and Harp-clock uncertainty remain.")


def manual_alignment(offset_s: float, drift_ppm: float) -> Alignment:
    scale = 1 + drift_ppm * 1e-6
    if not np.isfinite(offset_s) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Manual offset must be finite and clock scale must be positive.")
    return Alignment("manual", float(offset_s), float(scale), reason="User-specified timing; no automatic alignment accuracy claim.")


def align_sweep(ws_rises, host_rises, duration,
                ws_falls: np.ndarray | None = None, host_falls: np.ndarray | None = None,
                session_duration: float | None = None) -> Alignment:
    """Align a WaveSurfer sweep and TwoCamera session, allowing leading/trailing unmatched pulses."""
    full = align(ws_rises, host_rises, ws_falls, host_falls)
    if full.usable:
        return full
    ws = np.asarray(ws_rises, dtype=float)
    host = np.asarray(host_rises, dtype=float)
    ws_count, host_count = len(ws), len(host)
    if not ws_count or not host_count:
        return full
    if not np.all(np.isfinite(ws)) or not np.all(np.isfinite(host)):
        return full
    if (ws_count > 1 and np.any(np.diff(ws) <= 0)) or (host_count > 1 and np.any(np.diff(host) <= 0)):
        return full

    if ws_count < host_count and ws_count >= 3:
        match = None
        for first in range(host_count - ws_count + 1):
            stop = first + ws_count
            candidate = align(ws, host[first:stop])
            if not candidate.usable:
                continue
            # Every skipped host pulse must map outside the recorded sweep, with
            # a margin equal to the automatic fit's maximum allowed residual.
            if first and candidate.to_ws(host[first - 1]) > -.01:
                continue
            if stop < host_count and candidate.to_ws(host[stop]) < duration + .01:
                continue
            if match is not None:
                full.reason += " More than one DO3 subsequence fits this sweep."
                return full
            candidate.first_host_index = first
            candidate.reason = f"Matched {ws_count} DO3 pulses within the selected sweep. " + candidate.reason
            match = candidate
        return match or full

    if ws_count > host_count and host_count >= 3:
        sess_end = (
            float(session_duration)
            if (session_duration is not None and np.isfinite(session_duration) and session_duration > 0)
            else float(host[-1])
        )
        match = None
        for first in range(ws_count - host_count + 1):
            stop = first + host_count
            candidate = align(ws[first:stop], host)
            if not candidate.usable:
                continue
            if first and candidate.to_session(ws[first - 1]) > .01:
                continue
            if stop < ws_count and candidate.to_session(ws[stop]) < sess_end - .01:
                continue
            if match is not None:
                full.reason += " More than one WaveSurfer pulse subsequence fits this session."
                return full
            candidate.first_ws_index = first
            candidate.reason = (
                f"Matched {host_count} of {ws_count} WaveSurfer pulses "
                f"({first} leading, {ws_count - stop} trailing outside session). "
                + candidate.reason
            )
            match = candidate
        return match or full

    return full


def align_sound_sweep(ws_rises, host_rises, duration):
    """Allow a sound log to cover more time than the selected WaveSurfer sweep."""
    return align_sweep(ws_rises, host_rises, duration)
