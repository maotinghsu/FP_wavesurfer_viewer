"""One-recording bounded cache shared by successive serialized analysis jobs."""
from dataclasses import dataclass, replace
from pathlib import Path

from .data import Recording, RawRecording, SessionData, load_recording, load_session
from .epochs import fit_sweep_bleach_detrend
from .processing import (
    Parameters,
    Processed,
    checkpoint,
    demodulate,
    extract_interleaved_ttl,
    uses_ao_schedule,
)
from .sync import Alignment, align_sweep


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
            )
            envelope_key = (raw_key, ttl_key)
            green_key = (raw_key, ttl_key)
        else:
            envelope_key = (raw_key, "demodulation", params.carrier_hz, params.lowpass_hz, params.output_hz, params.bleach_detrend)
            green_key = (raw_key, "demodulation", params.green_carrier_hz, params.lowpass_hz, params.output_hz, params.bleach_detrend)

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
