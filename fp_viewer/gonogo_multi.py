"""Multi-session and multi-mouse Go/NoGo behavioral FP comparison."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field, fields, replace
import json
import os
from pathlib import Path
from typing import Callable

import numpy as np

from .data import (
    RawRecording,
    Recording,
    Session,
    SessionData,
    Sweep,
    inspect_h5,
    inspect_session,
    load_recording,
    load_session,
    pairing_candidates,
    session_search_roots,
)
from .epochs import Average, epoch_grid, fit_sweep_bleach_detrend
from .gonogo import (
    GONOGO_CATEGORIES,
    GONOGO_CATEGORY_MAP,
    GONOGO_LAYOUT_MODES,
    GoNoGoAnalysis,
    GoNoGoParameters,
    analyze_gonogo,
)
from .infusion_bleach import BLEACH_SIGNALS, _interp_masked, smooth_trace
from .infusion_multi import TRACE_DISPLAY_MODES, suggest_mouse_and_drug
from .pipeline import dark_baseline_cache_key, resolve_dark_baseline
from .processing import (
    Cancelled,
    DarkBaselineInfo,
    Parameters,
    Processed,
    TTLDiagnostics,
    apply_dark_baseline,
    apply_post_filter,
    checkpoint,
    demodulate,
    extract_interleaved_ttl,
    post_filter_cache_key,
    post_filter_description,
    uses_ao_schedule,
)
from .sync import Alignment, align_sweep

ALL_PHASES_KEY = "__all__"


def _json_float(value) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


@dataclass(frozen=True)
class GoNoGoEntry:
    entry_id: str
    path: Path
    sweep_name: str
    session_path: Path | None
    mouse: str
    phase: str
    enabled: bool = True

    def label(self) -> str:
        sess_name = self.session_path.name if self.session_path else "No session"
        return f"{self.mouse} · {self.phase} · {self.path.name} ({self.sweep_name}) · {sess_name}"


@dataclass(frozen=True)
class MultiGoNoGoParameters:
    fp_color: str = "red"
    signal: str = "dff"
    baseline_mode: str = "linear"
    pre_s: float = 2.0
    post_s: float = 5.0
    lick_threshold_v: float = 0.1
    quiet_s: float = 1.0
    smooth_s: float = 0.0
    trace_display: str = "smoothed"
    show_individual_mice: bool = True
    layout_mode: str = "overlay"
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

    def validate(self) -> None:
        GoNoGoParameters(
            pre_s=self.pre_s,
            post_s=self.post_s,
            fp_color=self.fp_color,
            baseline_mode=self.baseline_mode,
            signal=self.signal,
            lick_threshold_v=self.lick_threshold_v,
            quiet_s=self.quiet_s,
            spont_min_height_pct=self.spont_min_height_pct,
            spont_top_pct=self.spont_top_pct,
            spont_min_distance_s=self.spont_min_distance_s,
        ).validate()
        if not np.isfinite(self.smooth_s) or not (0.0 <= self.smooth_s <= 60.0):
            raise ValueError("Smoothing window must be between 0 and 60 seconds.")
        if self.trace_display not in {k for k, _ in TRACE_DISPLAY_MODES}:
            raise ValueError(f"Unknown trace display mode: {self.trace_display}")
        if type(self.show_individual_mice) is not bool:
            raise ValueError("Show individual mice must be boolean.")
        if self.layout_mode not in {k for k, _ in GONOGO_LAYOUT_MODES}:
            raise ValueError(f"Unknown layout mode: {self.layout_mode}")


def suggest_mouse_and_phase(h5_path: Path, session_path: Path | None = None) -> tuple[str, str]:
    """Pre-fill Mouse ID and Phase/Experiment label from session metadata or H5 path."""
    mouse, fallback_phase = suggest_mouse_and_drug(h5_path)
    phase = fallback_phase
    if session_path is not None and Path(session_path).is_dir():
        sess_dir = Path(session_path)
        settings_file = sess_dir / "recording_settings.json"
        if settings_file.is_file():
            try:
                data = json.loads(settings_file.read_text(encoding="utf-8"))
                gn = data.get("gonogo") if isinstance(data, dict) else None
                if isinstance(gn, dict):
                    subj = str(gn.get("subject_id") or "").strip()
                    exp = str(gn.get("experiment_name") or "").strip()
                    if subj:
                        mouse = subj
                    if exp:
                        phase = exp
                    return mouse, phase
            except (OSError, ValueError, TypeError):
                pass
        task_file = sess_dir / "task_parameters.txt"
        if task_file.is_file():
            try:
                kv = {}
                for line in task_file.read_text(encoding="utf-8").splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        kv[k.strip()] = v.strip()
                if kv.get("subject_id"):
                    mouse = kv["subject_id"]
                if kv.get("experiment_name"):
                    phase = kv["experiment_name"]
                return mouse, phase
            except OSError:
                pass
        if sess_dir.parent.name.strip():
            phase = sess_dir.parent.name.strip()
    return mouse, phase


def auto_pair_gonogo_sessions(
    recordings: list[Recording],
    extra_roots: list[Path] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> dict[Path, Path | None]:
    """Discover candidate TwoCamera/GoNoGo sessions and return unique timestamp-overlap matches."""
    search_roots: list[Path] = []
    seen_roots: set[Path] = set()
    for rec in recordings:
        for root in session_search_roots(rec.path.parent):
            res = root.resolve()
            if res not in seen_roots:
                seen_roots.add(res)
                search_roots.append(res)
    for extra in extra_roots or ():
        res = Path(extra).resolve()
        if res.is_dir() and res not in seen_roots:
            seen_roots.add(res)
            search_roots.append(res)

    folders: set[Path] = set()
    for root in search_roots:
        for pattern in ("ResponseStat.csv", "recording_summary.json", "DO3Pulses.csv", "PiezoTrace.csv"):
            checkpoint(cancel)
            folders.update(p.parent.resolve() for p in root.rglob(pattern))

    sessions = [inspect_session(p) for p in sorted(folders)]
    paired: dict[Path, Path | None] = {}
    for rec in recordings:
        checkpoint(cancel)
        matches = pairing_candidates(rec, sessions)
        if len(matches) == 1:
            paired[rec.path.resolve()] = matches[0].path
        else:
            # If multiple overlap, prefer one containing ResponseStat.csv uniquely.
            gn_matches = [m for m in matches if (m.path / "ResponseStat.csv").is_file()]
            paired[rec.path.resolve()] = gn_matches[0].path if len(gn_matches) == 1 else None
    return paired


@dataclass
class _CachedGoNoGoSweep:
    raw: RawRecording
    session: SessionData
    processed: Processed
    alignment: Alignment


class GoNoGoSweepCache:
    """Bounded LRU cache of processed FP + aligned Go/NoGo session data."""

    def __init__(self, max_entries: int = 48):
        self.max_entries = max(1, int(max_entries))
        self._items: OrderedDict[tuple, _CachedGoNoGoSweep] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    @staticmethod
    def _make_key(
        recording: Recording,
        sweep: Sweep,
        session_path: Path | None,
        processing: Parameters,
        fp_color: str,
    ) -> tuple:
        green = fp_color == "green"
        position = processing.green_channel if green else processing.fp_channel
        carrier_hz = processing.green_carrier_hz if green else processing.carrier_hz
        try:
            st = recording.path.stat()
            h5_stamp = (st.st_size, st.st_mtime_ns)
        except OSError:
            h5_stamp = None
        if session_path is not None and Path(session_path).is_dir():
            sdir = Path(session_path).resolve()
            csv_stamp = tuple(
                (p.name, p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted(sdir.glob("*.csv"))
            )
            sess_key = (str(sdir), csv_stamp)
        else:
            sess_key = None
        mode_key = (
            (
                processing.red_enabled,
                processing.green_enabled,
                processing.red_ttl_channel,
                processing.green_ttl_channel,
                processing.ttl_period_ms,
                processing.ttl_pulse_ms,
                processing.green_ttl_delay_ms,
                processing.red_ttl_delay_ms,
                processing.ttl_threshold_v,
                processing.ttl_skip_ms,
                processing.ttl_avg_ms,
                processing.ttl_dark_skip_ms,
                processing.ttl_dark_avg_ms,
                processing.ttl_subtract_dark,
            )
            if processing.processing_mode == "interleaved_ttl"
            else (carrier_hz, processing.lowpass_hz, processing.output_hz)
        )
        return (
            str(recording.path.resolve()),
            h5_stamp,
            sweep.name,
            sess_key,
            fp_color,
            position,
            processing.processing_mode,
            mode_key,
            dark_baseline_cache_key(processing),
            post_filter_cache_key(processing),
            processing.alignment_channel,
            processing.syringe_channel,
            processing.pulse_threshold_v,
            processing.piezo_channel,
            processing.bleach_detrend,
        )

    def get(
        self,
        recording: Recording,
        sweep: Sweep,
        session_path: Path | None,
        processing: Parameters,
        fp_color: str,
        cancel: Callable[[], bool] | None = None,
        progress: Callable[[str], None] = lambda _: None,
        label: str = "",
    ) -> _CachedGoNoGoSweep:
        key = self._make_key(recording, sweep, session_path, processing, fp_color)
        cached = self._items.get(key)
        if cached is not None:
            self._items.move_to_end(key)
            return cached

        progress(f"Loading {label or recording.path.name}…")
        color_params = replace(
            processing,
            red_enabled=(fp_color == "red"),
            green_enabled=(fp_color == "green"),
        )
        raw = load_recording(recording, sweep.name, color_params, cancel, progress)
        checkpoint(cancel)
        session = load_session(session_path, cancel, progress)
        checkpoint(cancel)

        if processing.processing_mode == "interleaved_ttl":
            sig = raw.green_fp if fp_color == "green" else raw.fp
            ttl = raw.green_ttl if fp_color == "green" else raw.red_ttl
            other_on = processing.red_enabled if fp_color == "green" else processing.green_enabled
            other_ch = processing.fp_channel if fp_color == "green" else processing.green_channel
            other_ttl_ch = processing.red_ttl_channel if fp_color == "green" else processing.green_ttl_channel
            other_delay = processing.red_ttl_delay_ms if fp_color == "green" else processing.green_ttl_delay_ms
            other_delays = (other_delay,) if (other_on and uses_ao_schedule(other_ch, other_ttl_ch)) else ()
            processed = extract_interleaved_ttl(
                sig,
                ttl,
                recording.fs,
                color_params,
                color=fp_color,
                other_delays_ms=other_delays,
                cancel=cancel,
                progress=progress,
            )
        else:
            sig = raw.green_fp if fp_color == "green" else raw.fp
            demod_params = replace(
                color_params,
                carrier_hz=processing.green_carrier_hz if fp_color == "green" else processing.carrier_hz,
                red_enabled=True,
                green_enabled=False,
            )
            processed = demodulate(sig, recording.fs, demod_params, cancel, progress)

        if processing.dark_baseline_enabled:
            dark_info = resolve_dark_baseline(
                processing,
                fp_color,
                expected_units=raw.channel_unit(fp_color),
                cancel=cancel,
                progress=progress,
            )
            if dark_info is not None:
                processed = apply_dark_baseline(processed, dark_info)

        processed = apply_post_filter(processed, processing, cancel=cancel, progress=progress)

        if processing.bleach_detrend:
            processed = replace(
                processed,
                sweep_bleach=fit_sweep_bleach_detrend(processed, raw.duration, cancel, progress),
            )
        checkpoint(cancel)

        ws_falls = (
            raw.alignment_intervals[raw.alignment_intervals[:, 0] > 0, 1]
            if len(raw.alignment_intervals)
            else None
        )
        if ws_falls is not None and len(ws_falls) != len(raw.alignment_rises):
            ws_falls = None
        host_falls = session.do3_fall_host if len(session.do3_fall_host) == len(session.do3_host) else None
        alignment = align_sweep(
            raw.alignment_rises,
            session.do3_host,
            raw.duration,
            ws_falls,
            host_falls,
            session_duration=session.duration_s,
        )
        item = _CachedGoNoGoSweep(raw, session, processed, alignment)
        self._items[key] = item
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)
        return item

    def clear(self) -> None:
        self._items.clear()


@dataclass
class GoNoGoEntryResult:
    entry: GoNoGoEntry
    status: str  # "included", "excluded", "disabled"
    error: str = ""
    warnings: list[str] = field(default_factory=list)
    file_size: int | None = None
    file_mtime_ns: int | None = None
    acquisition_rate_hz: float | None = None
    output_hz: float = 0.0
    fp_channel: int = 0
    fp_units: str = ""
    duration_s: float = 0.0
    alignment_status: str = ""
    alignment_rms_ms: float | None = None
    analysis: GoNoGoAnalysis | None = None
    ttl_info: TTLDiagnostics | None = None

    def summary_tag(self) -> str:
        if self.status == "disabled":
            return "Disabled"
        if self.status != "included" or self.analysis is None:
            return f"Excluded: {self.error}" if self.error else "Excluded"
        bs = self.analysis.behavior_summary
        rw = len(self.analysis.groups["RewardDelivery"].dff.numbers)
        rr = len(self.analysis.groups["RandomReward"].dff.numbers)
        vol = len(self.analysis.groups["VoluntaryLick"].dff.numbers)
        return (
            f"Included · H:{bs['hits']} M:{bs['misses']} "
            f"FA:{bs['false_alarms']} CR:{bs['correct_rejections']} RW:{rw} RR:{rr} VL:{vol}"
        )


@dataclass
class MouseGoNoGoCategoryTrace:
    mouse: str
    phase: str
    category: str
    entry_ids: list[str]
    session_count: int
    total_events: int
    output_hz: float
    time_s: np.ndarray
    dff: np.ndarray
    z_score: np.ndarray
    z_status: str
    smoothed_dff: np.ndarray | None
    smoothed_z: np.ndarray | None
    spont: np.ndarray = field(default_factory=lambda: np.empty(0))
    spont_status: str = ""
    smoothed_spont: np.ndarray | None = None

    def display_values(self, signal: str) -> np.ndarray:
        if signal == "z":
            return self.z_score
        if signal == "spont_peak":
            return self.spont if len(self.spont) else np.full(len(self.dff), np.nan, dtype=float)
        return self.dff

    def smoothed_display(self, signal: str) -> np.ndarray | None:
        if signal == "z":
            return self.smoothed_z
        if signal == "spont_peak":
            return self.smoothed_spont
        return self.smoothed_dff


@dataclass
class CohortGoNoGoCategorySummary:
    phase: str
    category: str
    label: str
    color: str
    mice: list[str]
    time_s: np.ndarray
    output_hz: float
    mean_dff: np.ndarray
    sem_dff: np.ndarray
    n_dff: np.ndarray
    mean_z: np.ndarray
    sem_z: np.ndarray
    n_z: np.ndarray
    smoothed_mean_dff: np.ndarray | None
    smoothed_sem_dff: np.ndarray | None
    smoothed_mean_z: np.ndarray | None
    smoothed_sem_z: np.ndarray | None
    mouse_traces: dict[str, MouseGoNoGoCategoryTrace]
    mean_spont: np.ndarray = field(default_factory=lambda: np.empty(0))
    sem_spont: np.ndarray = field(default_factory=lambda: np.empty(0))
    n_spont: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    smoothed_mean_spont: np.ndarray | None = None
    smoothed_sem_spont: np.ndarray | None = None

    def display_mean_sem(self, signal: str) -> tuple[np.ndarray, np.ndarray]:
        if signal == "z":
            return self.mean_z, self.sem_z
        if signal == "spont_peak":
            return self.mean_spont, self.sem_spont
        return self.mean_dff, self.sem_dff

    def smoothed_mean_sem(self, signal: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        if signal == "z":
            return self.smoothed_mean_z, self.smoothed_sem_z
        if signal == "spont_peak":
            return self.smoothed_mean_spont, self.smoothed_sem_spont
        return self.smoothed_mean_dff, self.smoothed_sem_dff

    def n_mice(self, signal: str) -> int:
        arr = self.n_z if signal == "z" else self.n_spont if signal == "spont_peak" else self.n_dff
        return int(np.max(arr)) if len(arr) else 0


@dataclass
class MultiGoNoGoResult:
    params: MultiGoNoGoParameters
    processing: Parameters
    entries: list[GoNoGoEntryResult]
    mice: list[str]
    phases: list[str]
    time_s: np.ndarray
    output_hz: float
    within_mouse: dict[tuple[str, str, str], MouseGoNoGoCategoryTrace]
    cohort: dict[tuple[str, str], CohortGoNoGoCategorySummary]
    warnings: list[str] = field(default_factory=list)
    dark_baseline: DarkBaselineInfo | None = None

    def metadata(self) -> dict:
        entry_meta = []
        for er in self.entries:
            item: dict = {
                "entry_id": er.entry.entry_id,
                "mouse": er.entry.mouse,
                "phase": er.entry.phase,
                "enabled": bool(er.entry.enabled),
                "source_h5": str(er.entry.path),
                "source_session": str(er.entry.session_path) if er.entry.session_path else None,
                "file_size_bytes": er.file_size,
                "file_mtime_ns": er.file_mtime_ns,
                "sweep": er.entry.sweep_name,
                "status": er.status,
                "error": er.error,
                "warnings": er.warnings,
                "acquisition_rate_hz": er.acquisition_rate_hz,
                "output_hz": er.output_hz,
                "fp_channel": er.fp_channel,
                "fp_units": er.fp_units,
                "duration_s": _json_float(er.duration_s),
                "alignment_status": er.alignment_status,
                "alignment_rms_ms": _json_float(er.alignment_rms_ms),
                "ttl_diagnostics": er.ttl_info.metadata() if er.ttl_info is not None else None,
            }
            if er.analysis is not None:
                item["behavior_summary"] = er.analysis.behavior_summary
                item["sweep_bleach_detrend"] = bool(er.analysis.sweep_bleach_detrend)
                item["spontaneous_peak_norm"] = (
                    er.analysis.spont_info.metadata() if er.analysis.spont_info is not None else None
                )
                item["category_event_counts"] = {
                    cat: {
                        "detected": grp.detected,
                        "included_dff": len(grp.dff.numbers),
                        "included_z": len(grp.z.numbers) if grp.z is not None else 0,
                        "included_spont": len(grp.spont.numbers) if grp.spont is not None else 0,
                    }
                    for cat, grp in er.analysis.groups.items()
                }
            entry_meta.append(item)

        cohort_meta: dict[str, dict] = {}
        for (phase_key, cat), summary in self.cohort.items():
            p_bucket = cohort_meta.setdefault("all_phases" if phase_key == ALL_PHASES_KEY else phase_key, {})
            p_bucket[cat] = {
                "mice": summary.mice,
                "n_mice_dff": summary.n_mice("dff"),
                "n_mice_z": summary.n_mice("z"),
                "n_mice_spont": summary.n_mice("spont_peak"),
            }
        return {
            "parameters": asdict(self.params),
            "processing": asdict(self.processing),
            "post_filter_description": post_filter_description(self.processing),
            "mice": self.mice,
            "phases": self.phases,
            "time_grid_samples": len(self.time_s),
            "output_hz": self.output_hz,
            "dark_baseline": self.dark_baseline.metadata() if self.dark_baseline is not None else None,
            "warnings": self.warnings,
            "cohort": cohort_meta,
            "entries": entry_meta,
        }


def _mean_across_arrays(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not arrays:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    mat = np.vstack(arrays)
    counts = np.sum(np.isfinite(mat), axis=0)
    mean = np.full(mat.shape[1], np.nan, dtype=float)
    sem = np.full(mat.shape[1], np.nan, dtype=float)
    has1 = counts >= 1
    if np.any(has1):
        mean[has1] = np.nanmean(mat[:, has1], axis=0)
    has2 = counts >= 2
    if np.any(has2):
        sem[has2] = np.nanstd(mat[:, has2], axis=0, ddof=1) / np.sqrt(counts[has2])
    return mean, sem, counts


def compute_multi_gonogo(
    entries: list[GoNoGoEntry],
    processing: Parameters,
    params: MultiGoNoGoParameters,
    *,
    recordings: dict[Path, Recording] | None = None,
    cache: GoNoGoSweepCache | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> MultiGoNoGoResult:
    params.validate()
    if not entries:
        raise ValueError("Add at least one Go/NoGo H5 recording first.")
    checkpoint(cancel)
    shared_dark: DarkBaselineInfo | None = None
    if processing.dark_baseline_enabled:
        shared_dark = resolve_dark_baseline(processing, params.fp_color, cancel=cancel, progress=progress)
    cache = cache if cache is not None else GoNoGoSweepCache()
    recordings_map = dict(recordings or {})

    gn_params = GoNoGoParameters(
        pre_s=params.pre_s,
        post_s=params.post_s,
        fp_color=params.fp_color,
        baseline_mode=params.baseline_mode,
        signal=params.signal,
        lick_threshold_v=params.lick_threshold_v,
        quiet_s=params.quiet_s,
        spont_min_height_pct=params.spont_min_height_pct,
        spont_top_pct=params.spont_top_pct,
        spont_min_distance_s=params.spont_min_distance_s,
    )

    entry_results: list[GoNoGoEntryResult] = []
    for idx, entry in enumerate(entries, 1):
        checkpoint(cancel)
        resolved = entry.path.resolve()
        sess_resolved = entry.session_path.resolve() if entry.session_path else None
        clean_entry = replace(
            entry,
            path=resolved,
            session_path=sess_resolved,
            mouse=entry.mouse.strip() or "Mouse1",
            phase=entry.phase.strip() or "Phase",
        )
        try:
            st = resolved.stat()
            fsize, fmtime = st.st_size, st.st_mtime_ns
        except OSError:
            fsize, fmtime = None, None

        if not clean_entry.enabled:
            entry_results.append(GoNoGoEntryResult(
                entry=clean_entry,
                status="disabled",
                file_size=fsize,
                file_mtime_ns=fmtime,
            ))
            continue

        try:
            if sess_resolved is None or not sess_resolved.is_dir():
                raise ValueError("No Go/NoGo session folder assigned.")
            rec = recordings_map.get(resolved)
            if rec is None:
                rec = inspect_h5(resolved)
                recordings_map[resolved] = rec
            processing.validate(rec.fs)
            sweep = next((s for s in rec.sweeps if s.name == clean_entry.sweep_name), None)
            if sweep is None:
                raise ValueError(f"Sweep {clean_entry.sweep_name} not found in {resolved.name}.")

            progress(f"[{idx}/{len(entries)}] Analyzing {clean_entry.mouse} · {clean_entry.phase}…")
            loaded = cache.get(
                rec,
                sweep,
                sess_resolved,
                processing,
                params.fp_color,
                cancel=cancel,
                progress=progress,
                label=clean_entry.label(),
            )
            if not loaded.alignment.usable and loaded.raw.piezo_voltage is None:
                raise ValueError(f"Session timing unresolved: {loaded.alignment.reason}")

            analysis = analyze_gonogo(
                loaded.raw,
                loaded.session,
                loaded.processed,
                loaded.alignment,
                gn_params,
                cancel=cancel,
                progress=progress,
                compute_both_metrics=True,
            )
            any_events = any(len(g.dff.numbers) > 0 for g in analysis.groups.values())
            if not any_events:
                raise ValueError("No eligible Go/NoGo or voluntary lick FP epochs in this sweep.")

            entry_warnings = list(loaded.raw.warnings) + list(loaded.session.warnings)
            if loaded.processed.dark_baseline is not None and loaded.processed.dark_baseline.warnings:
                entry_warnings.extend(loaded.processed.dark_baseline.warnings)
            if loaded.processed.post_filter is not None and loaded.processed.post_filter.warnings:
                entry_warnings.extend(loaded.processed.post_filter.warnings)
            if not loaded.alignment.usable:
                entry_warnings.append(f"Session timing unresolved ({loaded.alignment.reason}); only native piezo available.")
            entry_results.append(GoNoGoEntryResult(
                entry=clean_entry,
                status="included",
                warnings=entry_warnings,
                file_size=fsize,
                file_mtime_ns=fmtime,
                acquisition_rate_hz=rec.fs,
                output_hz=loaded.processed.output_hz,
                fp_channel=processing.green_channel if params.fp_color == "green" else processing.fp_channel,
                fp_units=loaded.raw.channel_unit(params.fp_color),
                duration_s=loaded.raw.duration,
                alignment_status=loaded.alignment.status,
                alignment_rms_ms=loaded.alignment.rms_ms,
                analysis=analysis,
                ttl_info=loaded.processed.ttl_info,
            ))
        except Cancelled:
            raise
        except (OSError, ValueError, KeyError) as exc:
            entry_results.append(GoNoGoEntryResult(
                entry=clean_entry,
                status="excluded",
                error=str(exc),
                file_size=fsize,
                file_mtime_ns=fmtime,
            ))

    included = [er for er in entry_results if er.status == "included" and er.analysis is not None]
    if not included:
        reasons = "; ".join(f"{er.entry.path.name}: {er.error}" for er in entry_results if er.status == "excluded")
        raise ValueError(f"No valid Go/NoGo recordings could be analyzed. {reasons}".strip())

    common_hz = float(np.median([er.output_hz for er in included]))
    time_s = epoch_grid(params.pre_s, params.post_s, common_hz, max(1, len(included)), "Go/NoGo multi")
    mice = sorted({er.entry.mouse for er in included}, key=lambda s: (s.casefold(), s))
    phases = sorted({er.entry.phase for er in included}, key=lambda s: (s.casefold(), s))
    phase_keys = [ALL_PHASES_KEY, *phases]

    within_mouse: dict[tuple[str, str, str], MouseGoNoGoCategoryTrace] = {}
    for phase_key in phase_keys:
        p_entries = included if phase_key == ALL_PHASES_KEY else [
            er for er in included if er.entry.phase == phase_key
        ]
        for mouse in mice:
            m_entries = [er for er in p_entries if er.entry.mouse == mouse]
            if not m_entries:
                continue
            for cat_key, _, _ in GONOGO_CATEGORIES:
                checkpoint(cancel)
                dff_arrays: list[np.ndarray] = []
                z_arrays: list[np.ndarray] = []
                sp_arrays: list[np.ndarray] = []
                used_ids: list[str] = []
                total_events = 0
                for er in m_entries:
                    assert er.analysis is not None
                    grp = er.analysis.groups[cat_key]
                    if grp.dff.numbers:
                        dff_arrays.append(_interp_masked(time_s, er.analysis.time_s, grp.dff.mean))
                        used_ids.append(er.entry.entry_id)
                        total_events += len(grp.dff.numbers)
                    if grp.z is not None and grp.z.numbers:
                        z_arrays.append(_interp_masked(time_s, er.analysis.time_s, grp.z.mean))
                    if grp.spont is not None and grp.spont.numbers:
                        sp_arrays.append(_interp_masked(time_s, er.analysis.time_s, grp.spont.mean))

                if not dff_arrays:
                    dff_mean = np.full(len(time_s), np.nan, dtype=float)
                    z_mean = np.full(len(time_s), np.nan, dtype=float)
                    z_status = "no_events"
                    sp_mean = np.full(len(time_s), np.nan, dtype=float)
                    sp_status = "no_events"
                    sm_dff = np.full(len(time_s), np.nan, dtype=float) if params.smooth_s > 0.0 else None
                    sm_z = np.full(len(time_s), np.nan, dtype=float) if params.smooth_s > 0.0 else None
                    sm_sp = np.full(len(time_s), np.nan, dtype=float) if params.smooth_s > 0.0 else None
                else:
                    dff_mean, _, _ = _mean_across_arrays(dff_arrays)
                    sm_dff = smooth_trace(dff_mean, common_hz, params.smooth_s)
                    if z_arrays:
                        z_mean, _, _ = _mean_across_arrays(z_arrays)
                        z_status = "included"
                        sm_z = smooth_trace(z_mean, common_hz, params.smooth_s)
                    else:
                        z_mean = np.full(len(time_s), np.nan, dtype=float)
                        z_status = "zero_baseline_variance"
                        sm_z = np.full(len(time_s), np.nan, dtype=float) if params.smooth_s > 0.0 else None
                    if sp_arrays:
                        sp_mean, _, _ = _mean_across_arrays(sp_arrays)
                        sp_status = "included"
                        sm_sp = smooth_trace(sp_mean, common_hz, params.smooth_s)
                    else:
                        sp_mean = np.full(len(time_s), np.nan, dtype=float)
                        sp_status = "no_spontaneous_peaks"
                        sm_sp = np.full(len(time_s), np.nan, dtype=float) if params.smooth_s > 0.0 else None

                within_mouse[(mouse, phase_key, cat_key)] = MouseGoNoGoCategoryTrace(
                    mouse=mouse,
                    phase=phase_key,
                    category=cat_key,
                    entry_ids=used_ids,
                    session_count=len(used_ids),
                    total_events=total_events,
                    output_hz=common_hz,
                    time_s=time_s,
                    dff=dff_mean,
                    z_score=z_mean,
                    z_status=z_status,
                    smoothed_dff=sm_dff,
                    smoothed_z=sm_z,
                    spont=sp_mean,
                    spont_status=sp_status,
                    smoothed_spont=sm_sp,
                )

    cohort: dict[tuple[str, str], CohortGoNoGoCategorySummary] = {}
    for phase_key in phase_keys:
        for cat_key, cat_label, cat_color in GONOGO_CATEGORIES:
            checkpoint(cancel)
            m_traces: dict[str, MouseGoNoGoCategoryTrace] = {}
            dff_list: list[np.ndarray] = []
            z_list: list[np.ndarray] = []
            sp_list: list[np.ndarray] = []
            sm_dff_list: list[np.ndarray] = []
            sm_z_list: list[np.ndarray] = []
            sm_sp_list: list[np.ndarray] = []
            contrib_mice: list[str] = []
            for mouse in mice:
                tr = within_mouse.get((mouse, phase_key, cat_key))
                if tr is None or tr.session_count == 0:
                    continue
                m_traces[mouse] = tr
                contrib_mice.append(mouse)
                dff_list.append(tr.dff)
                if tr.z_status == "included":
                    z_list.append(tr.z_score)
                if tr.spont_status == "included" and len(tr.spont):
                    sp_list.append(tr.spont)
                if tr.smoothed_dff is not None:
                    sm_dff_list.append(tr.smoothed_dff)
                if tr.smoothed_z is not None and tr.z_status == "included":
                    sm_z_list.append(tr.smoothed_z)
                if tr.smoothed_spont is not None and tr.spont_status == "included":
                    sm_sp_list.append(tr.smoothed_spont)

            if dff_list:
                mean_dff, sem_dff, n_dff = _mean_across_arrays(dff_list)
            else:
                mean_dff = np.full(len(time_s), np.nan, dtype=float)
                sem_dff = np.full(len(time_s), np.nan, dtype=float)
                n_dff = np.zeros(len(time_s), dtype=int)
            if z_list:
                mean_z, sem_z, n_z = _mean_across_arrays(z_list)
            else:
                mean_z = np.full(len(time_s), np.nan, dtype=float)
                sem_z = np.full(len(time_s), np.nan, dtype=float)
                n_z = np.zeros(len(time_s), dtype=int)
            if sp_list:
                mean_sp, sem_sp, n_sp = _mean_across_arrays(sp_list)
            else:
                mean_sp = np.full(len(time_s), np.nan, dtype=float)
                sem_sp = np.full(len(time_s), np.nan, dtype=float)
                n_sp = np.zeros(len(time_s), dtype=int)

            if params.smooth_s > 0.0 and sm_dff_list:
                sm_mean_dff, sm_sem_dff, _ = _mean_across_arrays(sm_dff_list)
            else:
                sm_mean_dff = sm_sem_dff = None
            if params.smooth_s > 0.0 and sm_z_list:
                sm_mean_z, sm_sem_z, _ = _mean_across_arrays(sm_z_list)
            else:
                sm_mean_z = sm_sem_z = None
            if params.smooth_s > 0.0 and sm_sp_list:
                sm_mean_sp, sm_sem_sp, _ = _mean_across_arrays(sm_sp_list)
            else:
                sm_mean_sp = sm_sem_sp = None

            cohort[(phase_key, cat_key)] = CohortGoNoGoCategorySummary(
                phase=phase_key,
                category=cat_key,
                label=cat_label,
                color=cat_color,
                mice=contrib_mice,
                time_s=time_s,
                output_hz=common_hz,
                mean_dff=mean_dff,
                sem_dff=sem_dff,
                n_dff=n_dff,
                mean_z=mean_z,
                sem_z=sem_z,
                n_z=n_z,
                smoothed_mean_dff=sm_mean_dff,
                smoothed_sem_dff=sm_sem_dff,
                smoothed_mean_z=sm_mean_z,
                smoothed_sem_z=sm_sem_z,
                mouse_traces=m_traces,
                mean_spont=mean_sp,
                sem_spont=sem_sp,
                n_spont=n_sp,
                smoothed_mean_spont=sm_mean_sp,
                smoothed_sem_spont=sm_sem_sp,
            )

    warnings: list[str] = []
    for er in entry_results:
        if er.status == "excluded":
            warnings.append(f"Excluded {er.entry.mouse} · {er.entry.phase} ({er.entry.path.name}): {er.error}")

    return MultiGoNoGoResult(
        params=params,
        processing=processing,
        entries=entry_results,
        mice=mice,
        phases=phases,
        time_s=time_s,
        output_hz=common_hz,
        within_mouse=within_mouse,
        cohort=cohort,
        warnings=warnings,
        dark_baseline=shared_dark,
    )


def save_gonogo_dataset(
    path: Path,
    entries: list[GoNoGoEntry],
    params: MultiGoNoGoParameters,
    processing: Parameters,
) -> None:
    """Persist a Go/NoGo multi-comparison recording list and settings to JSON."""
    path = Path(path)
    payload = {
        "schema_version": 1,
        "dataset_type": "gonogo_multi",
        "parameters": asdict(params),
        "processing": asdict(processing),
        "entries": [
            {
                "entry_id": e.entry_id,
                "path": str(e.path),
                "sweep_name": e.sweep_name,
                "session_path": str(e.session_path) if e.session_path else None,
                "mouse": e.mouse,
                "phase": e.phase,
                "enabled": bool(e.enabled),
            }
            for e in entries
        ],
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp, path)


def load_gonogo_dataset(path: Path) -> tuple[list[GoNoGoEntry], MultiGoNoGoParameters, Parameters, list[str]]:
    """Load a saved Go/NoGo multi-comparison dataset JSON, warning on missing files."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1 or raw.get("dataset_type") != "gonogo_multi":
        raise ValueError("Unsupported Go/NoGo multi-comparison dataset file format.")

    known_params = {f.name for f in fields(MultiGoNoGoParameters)}
    p_dict = {k: v for k, v in raw.get("parameters", {}).items() if k in known_params}
    params = MultiGoNoGoParameters(**p_dict)
    params.validate()

    known_proc = {f.name for f in fields(Parameters)}
    proc_dict = {k: v for k, v in raw.get("processing", {}).items() if k in known_proc}
    processing = Parameters(**proc_dict)
    if processing.processing_mode == "interleaved_ttl":
        validation_fs = max(20000.0, 2000.0 / max(processing.ttl_avg_ms, 0.05))
    else:
        validation_fs = max(
            20000.0,
            processing.output_hz,
            2.0 * (max(processing.carrier_hz, processing.green_carrier_hz) + processing.lowpass_hz) + 1.0,
        )
    processing.validate(validation_fs)

    warnings: list[str] = []
    if processing.dark_baseline_enabled and processing.dark_baseline_path.strip():
        dark_p = Path(processing.dark_baseline_path.strip())
        if not dark_p.is_file():
            warnings.append(f"Missing dark-environment baseline file: {dark_p}")
    entries: list[GoNoGoEntry] = []
    for idx, item in enumerate(raw.get("entries", []), 1):
        h5_path = Path(item["path"])
        if not h5_path.exists():
            warnings.append(f"Missing H5 skipped: {h5_path}")
            continue
        sess_raw = item.get("session_path")
        sess_path = Path(sess_raw).resolve() if sess_raw else None
        if sess_path is not None and not sess_path.exists():
            warnings.append(f"Missing session folder for {h5_path.name}: {sess_path}")
            sess_path = None
        entries.append(GoNoGoEntry(
            entry_id=str(item.get("entry_id") or f"gn_{idx}"),
            path=h5_path.resolve(),
            sweep_name=str(item.get("sweep_name") or "sweep_0001"),
            session_path=sess_path,
            mouse=str(item.get("mouse") or "Mouse1"),
            phase=str(item.get("phase") or "Phase"),
            enabled=bool(item.get("enabled", True)),
        ))
    return entries, params, processing, warnings
