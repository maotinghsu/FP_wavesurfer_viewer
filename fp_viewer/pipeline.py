"""One-recording bounded cache shared by successive serialized analysis jobs."""
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
import threading

import numpy as np

from .data import (
    Recording,
    RawRecording,
    SessionData,
    inspect_h5,
    load_recording,
    load_session,
    read_dark_baseline_channels,
)
from .epochs import fit_sweep_bleach_detrend
from .processing import (
    DarkBaselineInfo,
    Parameters,
    Processed,
    apply_dark_baseline,
    apply_post_filter,
    checkpoint,
    demodulate,
    extract_interleaved_ttl,
    post_filter_cache_key,
    uses_ao_schedule,
)
from .sync import Alignment, align_sweep


_DARK_CACHE_MAX = 16
_DARK_CACHE: OrderedDict[tuple, DarkBaselineInfo] = OrderedDict()
_DARK_CACHE_LOCK = threading.Lock()


def clear_dark_baseline_cache() -> None:
    """Clear the bounded cache of extracted dark-environment baselines."""
    with _DARK_CACHE_LOCK:
        _DARK_CACHE.clear()


def dark_baseline_cache_key(params: Parameters) -> tuple:
    """Return a cache-key fragment capturing dark-environment baseline selection and file state."""
    if not params.dark_baseline_enabled:
        return (False,)
    raw_path = params.dark_baseline_path.strip()
    if not raw_path:
        return (True, "", params.dark_baseline_sweep, None)
    path = Path(raw_path)
    try:
        resolved = str(path.resolve())
        st = path.stat()
        stamp = (int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        resolved = raw_path
        stamp = None
    return (True, resolved, params.dark_baseline_sweep.strip(), stamp)


def resolve_dark_baseline(
    params: Parameters,
    fp_color: str,
    *,
    expected_units: str = "",
    cancel=None,
    progress=lambda _: None,
) -> DarkBaselineInfo | None:
    """Load, extract (with the active FP method), and average a dark-environment baseline H5 sweep."""
    if not params.dark_baseline_enabled:
        return None
    if fp_color not in ("red", "green"):
        raise ValueError(f"Unknown FP color: {fp_color}")
    raw_path = params.dark_baseline_path.strip()
    if not raw_path:
        raise ValueError("Dark-environment baseline subtraction is enabled, but no dark baseline H5 file is selected.")
    path = Path(raw_path)
    if not path.is_file():
        raise ValueError(f"Dark-environment baseline file not found: {path}")

    checkpoint(cancel)
    resolved = path.resolve()
    try:
        st = resolved.stat()
        stamp = (int(st.st_size), int(st.st_mtime_ns))
    except OSError as exc:
        raise ValueError(f"Unable to access dark-environment baseline file: {path}") from exc

    green = fp_color == "green"
    position = params.green_channel if green else params.fp_channel
    carrier_hz = params.green_carrier_hz if green else params.carrier_hz
    sweep_req = params.dark_baseline_sweep.strip()

    if params.processing_mode == "interleaved_ttl":
        mode_key = (
            "interleaved_ttl",
            params.red_enabled,
            params.green_enabled,
            params.fp_channel,
            params.green_channel,
            params.red_ttl_channel,
            params.green_ttl_channel,
            params.ttl_period_ms,
            params.ttl_pulse_ms,
            params.green_ttl_delay_ms,
            params.red_ttl_delay_ms,
            params.ttl_threshold_v,
            params.ttl_skip_ms,
            params.ttl_avg_ms,
            params.ttl_dark_skip_ms,
            params.ttl_dark_avg_ms,
            params.ttl_subtract_dark,
        )
    else:
        mode_key = ("demodulation", carrier_hz, params.lowpass_hz, params.output_hz)

    cache_key = (str(resolved), stamp, sweep_req, fp_color, position, mode_key)
    with _DARK_CACHE_LOCK:
        cached = _DARK_CACHE.get(cache_key)
        if cached is not None:
            _DARK_CACHE.move_to_end(cache_key)

    if cached is not None:
        info = cached
    else:
        progress(f"Reading dark-environment baseline ({resolved.name})…")
        rec = inspect_h5(resolved)
        if not rec.sweeps:
            raise ValueError(f"Dark-environment baseline file {resolved.name} contains no sweeps.")
        if sweep_req:
            sweep = next((s for s in rec.sweeps if s.name == sweep_req), None)
            if sweep is None:
                raise ValueError(f"Sweep '{sweep_req}' not found in dark-environment baseline file {resolved.name}.")
        else:
            sweep = rec.sweeps[0]

        if (position - 1) not in rec.active:
            raise ValueError(
                f"Dark-environment baseline file {resolved.name} does not have active {fp_color} FP channel {position}."
            )
        units = rec.units[position - 1]
        checkpoint(cancel)

        if params.processing_mode == "interleaved_ttl":
            ttl_pos = params.green_ttl_channel if green else params.red_ttl_channel
            dual_mask = params.red_enabled and params.green_enabled
            partner_fp = params.fp_channel if green else params.green_channel
            other_ttl_pos = (
                (params.red_ttl_channel if green else params.green_ttl_channel)
                if dual_mask else None
            )
            other_uses_sched = dual_mask and uses_ao_schedule(partner_fp, other_ttl_pos or 0)
            other_delay = (
                ((params.red_ttl_delay_ms if green else params.green_ttl_delay_ms),)
                if other_uses_sched else ()
            )
            sweep_params = replace(
                params,
                red_enabled=(not green or dual_mask),
                green_enabled=(green or dual_mask),
                dark_baseline_enabled=False,
            )
            sweep_params.validate(rec.fs)
            values, ttl, other_ttl = read_dark_baseline_channels(
                rec,
                sweep,
                position,
                None if uses_ao_schedule(position, ttl_pos) else ttl_pos,
                other_ttl_pos if (dual_mask and not other_uses_sched) else None,
                cancel=cancel,
            )
            other_ttls = (other_ttl,) if other_ttl is not None else ()
            extracted = extract_interleaved_ttl(
                values,
                ttl,
                rec.fs,
                sweep_params,
                color=fp_color,
                other_ttls=other_ttls,
                other_delays_ms=other_delay,
                cancel=cancel,
                progress=progress,
            )
            del values, ttl, other_ttl
        else:
            demod_params = replace(
                params,
                carrier_hz=carrier_hz,
                fp_channel=position,
                red_enabled=True,
                green_enabled=False,
                dark_baseline_enabled=False,
            )
            demod_params.validate(rec.fs)
            values, _, _ = read_dark_baseline_channels(rec, sweep, position, cancel=cancel)
            extracted = demodulate(values, rec.fs, demod_params, cancel, progress)
            del values

        checkpoint(cancel)
        duration_s = float(sweep.samples / rec.fs)
        margin = float(extracted.edge_margin_s)
        finite_mask = np.isfinite(extracted.envelope)
        interior_mask = (
            (extracted.time_s >= margin)
            & (extracted.time_s <= duration_s - margin)
            & finite_mask
        )
        warnings: list[str] = []
        if extracted.ttl_info is not None and extracted.ttl_info.warnings:
            warnings.extend(f"Dark baseline: {w}" for w in extracted.ttl_info.warnings)
        if np.any(interior_mask):
            vals = extracted.envelope[interior_mask]
            edge_excluded = True
        elif np.any(finite_mask):
            vals = extracted.envelope[finite_mask]
            edge_excluded = False
            warnings.append(
                f"Dark baseline ({resolved.name}) is shorter than 2× filter edge margin; using all extracted samples."
            )
        else:
            raise ValueError(f"Dark-environment baseline file {resolved.name} produced no finite extracted FP samples.")

        mean_val = float(np.mean(vals))
        sd_val = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
        median_val = float(np.median(vals))
        if not np.isfinite(mean_val):
            raise ValueError(f"Dark-environment baseline file {resolved.name} produced a non-finite mean.")

        info = DarkBaselineInfo(
            source_h5=str(resolved),
            sweep_name=sweep.name,
            fp_color=fp_color,
            fp_channel=position,
            units=units,
            processing_mode=params.processing_mode,
            duration_s=duration_s,
            sample_count=int(len(vals)),
            mean=mean_val,
            sd=sd_val,
            median=median_val,
            edge_excluded=edge_excluded,
            file_size=stamp[0],
            file_mtime_ns=stamp[1],
            warnings=tuple(warnings),
        )
        with _DARK_CACHE_LOCK:
            _DARK_CACHE[cache_key] = info
            while len(_DARK_CACHE) > _DARK_CACHE_MAX:
                _DARK_CACHE.popitem(last=False)

    if expected_units and info.units and expected_units.strip().casefold() != info.units.strip().casefold():
        raise ValueError(
            f"Dark-environment baseline units ({info.units}) do not match recording {fp_color} FP units ({expected_units})."
        )
    return info


@dataclass
class Preview:
    raw: RawRecording
    session: SessionData
    processed: Processed | None
    params: Parameters
    alignment: Alignment
    green_processed: Processed | None = None

    def primary_processed(self) -> Processed:
        if self.processed is not None:
            return self.processed
        if self.green_processed is not None:
            return self.green_processed
        raise ValueError("No FP channel is enabled in this preview.")

    def fp_for_color(self, color: str) -> Processed | None:
        return self.green_processed if color == "green" else self.processed


class Pipeline:
    def __init__(self):
        self.raw_key = self.raw = None
        self.session_key = self.session = None
        self.envelope_key = self.processed = None
        self.green_key = self.green_processed = None

    def run(self, recording: Recording, sweep: str, folder: Path | None,
            params: Parameters, cancel=None, progress=lambda _: None) -> Preview:
        params.validate(recording.fs)
        stat = recording.path.stat()
        ttl_raw_key = (
            (params.red_ttl_channel, params.green_ttl_channel)
            if params.processing_mode == "interleaved_ttl"
            else ()
        )
        raw_key = (str(recording.path), stat.st_size, stat.st_mtime_ns, sweep,
                   params.red_enabled, params.fp_channel, params.alignment_channel, params.syringe_channel,
                   params.pulse_threshold_v, params.green_enabled, params.green_channel, params.piezo_channel,
                   params.processing_mode, ttl_raw_key)
        if raw_key != self.raw_key:
            raw = load_recording(recording, sweep, params, cancel, progress)
            checkpoint(cancel)
            self.raw, self.raw_key = raw, raw_key
            self.envelope_key = self.processed = None
            self.green_key = self.green_processed = None
        if folder:
            session_key = (str(folder), tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                           for p in sorted(Path(folder).glob("*.csv"))))
        else:
            session_key = (None,)
        if session_key != self.session_key:
            session = load_session(folder, cancel, progress)
            checkpoint(cancel)
            self.session, self.session_key = session, session_key

        dark_key = dark_baseline_cache_key(params)
        post_key = post_filter_cache_key(params)
        if params.processing_mode == "interleaved_ttl":
            ttl_key = (
                "interleaved_ttl",
                params.ttl_period_ms,
                params.ttl_pulse_ms,
                params.green_ttl_delay_ms,
                params.red_ttl_delay_ms,
                params.ttl_threshold_v,
                params.ttl_skip_ms,
                params.ttl_avg_ms,
                params.ttl_dark_skip_ms,
                params.ttl_dark_avg_ms,
                params.ttl_subtract_dark,
                params.red_enabled,
                params.green_enabled,
                params.bleach_detrend,
                dark_key,
                post_key,
            )
            envelope_key = (raw_key, ttl_key)
            green_key = (raw_key, ttl_key)
        else:
            envelope_key = (raw_key, "demodulation", params.carrier_hz, params.lowpass_hz, params.output_hz, params.bleach_detrend, dark_key, post_key)
            green_key = (raw_key, "demodulation", params.green_carrier_hz, params.lowpass_hz, params.output_hz, params.bleach_detrend, dark_key, post_key)

        if params.red_enabled:
            if envelope_key != self.envelope_key:
                if params.processing_mode == "interleaved_ttl":
                    other_ttls = (self.raw.green_ttl,) if (params.green_enabled and self.raw.green_ttl is not None) else ()
                    other_delays = (params.green_ttl_delay_ms,) if (params.green_enabled and uses_ao_schedule(params.green_channel, params.green_ttl_channel)) else ()
                    processed = extract_interleaved_ttl(
                        self.raw.fp, self.raw.red_ttl, recording.fs, params,
                        color="red", other_ttls=other_ttls, other_delays_ms=other_delays,
                        cancel=cancel, progress=progress,
                    )
                else:
                    red_params = replace(params, green_enabled=False)
                    processed = demodulate(self.raw.fp, recording.fs, red_params, cancel, progress)
                if params.dark_baseline_enabled:
                    dark_red = resolve_dark_baseline(
                        params, "red", expected_units=self.raw.channel_unit("red"),
                        cancel=cancel, progress=progress,
                    )
                    if dark_red is not None:
                        processed = apply_dark_baseline(processed, dark_red)
                processed = apply_post_filter(processed, params, cancel=cancel, progress=progress)
                if params.bleach_detrend:
                    processed = replace(
                        processed,
                        sweep_bleach=fit_sweep_bleach_detrend(processed, self.raw.duration, cancel, progress),
                    )
                checkpoint(cancel)
                self.processed, self.envelope_key = processed, envelope_key
        else:
            self.processed = self.envelope_key = None

        if params.green_enabled:
            if green_key != self.green_key:
                if params.processing_mode == "interleaved_ttl":
                    other_ttls = (self.raw.red_ttl,) if (params.red_enabled and self.raw.red_ttl is not None) else ()
                    other_delays = (params.red_ttl_delay_ms,) if (params.red_enabled and uses_ao_schedule(params.fp_channel, params.red_ttl_channel)) else ()
                    green = extract_interleaved_ttl(
                        self.raw.green_fp, self.raw.green_ttl, recording.fs, params,
                        color="green", other_ttls=other_ttls, other_delays_ms=other_delays,
                        cancel=cancel, progress=progress,
                    )
                else:
                    green_params = replace(params, carrier_hz=params.green_carrier_hz, red_enabled=True, green_enabled=False)
                    green = demodulate(self.raw.green_fp, recording.fs, green_params, cancel, progress)
                if params.dark_baseline_enabled:
                    dark_green = resolve_dark_baseline(
                        params, "green", expected_units=self.raw.channel_unit("green"),
                        cancel=cancel, progress=progress,
                    )
                    if dark_green is not None:
                        green = apply_dark_baseline(green, dark_green)
                green = apply_post_filter(green, params, cancel=cancel, progress=progress)
                if params.bleach_detrend:
                    green = replace(
                        green,
                        sweep_bleach=fit_sweep_bleach_detrend(green, self.raw.duration, cancel, progress),
                    )
                checkpoint(cancel)
                self.green_processed, self.green_key = green, green_key
        else:
            self.green_processed = self.green_key = None

        checkpoint(cancel)
        raw = self.raw
        ws_falls = (raw.alignment_intervals[raw.alignment_intervals[:, 0] > 0, 1]
                    if len(raw.alignment_intervals) else None)
        if ws_falls is not None and len(ws_falls) != len(raw.alignment_rises):
            ws_falls = None
        host_falls = self.session.do3_fall_host if len(self.session.do3_fall_host) == len(self.session.do3_host) else None
        alignment = align_sweep(
            raw.alignment_rises,
            self.session.do3_host,
            raw.duration,
            ws_falls,
            host_falls,
            session_duration=self.session.duration_s,
        )
        return Preview(raw, self.session, self.processed, params, alignment, self.green_processed)
