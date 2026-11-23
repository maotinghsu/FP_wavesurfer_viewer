"""One-recording bounded cache shared by successive serialized analysis jobs."""
from dataclasses import dataclass, replace
from pathlib import Path

from .data import Recording, RawRecording, SessionData, load_recording, load_session
from .processing import Parameters, Processed, checkpoint, demodulate
from .sync import Alignment, align, align_sound_sweep


@dataclass
class Preview:
    raw: RawRecording
    session: SessionData
    processed: Processed
    params: Parameters
    alignment: Alignment
    green_processed: Processed | None = None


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
        raw_key = (str(recording.path), stat.st_size, stat.st_mtime_ns, sweep,
                   params.fp_channel, params.alignment_channel, params.syringe_channel, params.pulse_threshold_v,
                   params.green_enabled, params.green_channel, params.piezo_channel)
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
        envelope_key = (raw_key, params.carrier_hz, params.lowpass_hz, params.output_hz)
        if envelope_key != self.envelope_key:
            processed = demodulate(self.raw.fp, recording.fs, params, cancel, progress)
            checkpoint(cancel)
            self.processed, self.envelope_key = processed, envelope_key
        green_key = (raw_key, params.green_carrier_hz, params.lowpass_hz, params.output_hz)
        if params.green_enabled:
            if green_key != self.green_key:
                green_params = replace(params, carrier_hz=params.green_carrier_hz, green_enabled=False)
                green = demodulate(self.raw.green_fp, recording.fs, green_params, cancel, progress)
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
        alignment = (align_sound_sweep(raw.alignment_rises, self.session.do3_host, raw.duration)
                     if self.session.sound_trials else align(raw.alignment_rises, self.session.do3_host, ws_falls, host_falls))
        return Preview(raw, self.session, self.processed, params, alignment, self.green_processed)
