"""Multi-drug and multi-mouse infusion FP analysis aligned to infusion onset."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass, field, fields, replace
import json
import os
from pathlib import Path
import re
from typing import Callable

import numpy as np

from .data import Recording, Sweep, inspect_h5
from .epochs import (
    DFF_FORMULA,
    MAX_TRIAL_SAMPLES,
    Average,
    SpontaneousPeakInfo,
    average,
    epoch_grid,
    sweep_spontaneous_peak_info,
    validate_spont_params,
    zscore,
)
from .infusion_bleach import (
    BLEACH_MODEL_DESCRIPTIONS,
    BLEACH_MODEL_LABELS,
    BLEACH_MODELS,
    BLEACH_SIGNALS,
    BASELINE_WINDOW_MODES,
    CONTROL_ALIGN_DESCRIPTIONS,
    CONTROL_ALIGN_LABELS,
    CONTROL_ALIGN_MODES,
    CONTROL_SCALING_DESCRIPTIONS,
    CONTROL_SCALING_LABELS,
    CONTROL_SCALING_MODES,
    InfusionBleachAnalysis,
    InfusionBleachParameters,
    _apply_control_bleach_to_sweep,
    _fit_full_sweep_control_bleach,
    _fit_sweep_bleach,
    _interp_masked,
    smooth_trace,
)
from .infusions import (
    INFUSION_BASELINE_DESCRIPTIONS,
    INFUSION_EPOCH_MODES,
    InfusionCondition,
    InfusionParameters,
    InfusionSweep,
    analyze_infusions,
    load_infusion_sweep,
)
from .pipeline import dark_baseline_cache_key, resolve_dark_baseline
from .processing import (
    Cancelled,
    DarkBaselineInfo,
    Parameters,
    TTLDiagnostics,
    checkpoint,
    post_filter_cache_key,
    post_filter_description,
)

DRUG_PALETTE = (
    "#1c7585",  # teal (reserved for reference / vehicle when available)
    "#ad4057",  # crimson
    "#d17a20",  # amber
    "#6b4c9a",  # purple
    "#2e8b57",  # forest green
    "#2876b7",  # steel blue
    "#a65628",  # sienna
    "#c7529b",  # magenta
    "#4c5c68",  # slate
    "#b58900",  # ochre
)

ANALYSIS_MODES = (
    ("bleach", "Whole-sweep bleaching (1st infusion)"),
    ("epoch", "Multi-infusion epochs"),
)

GRID_MODES = (
    ("overlap", "Common overlap"),
    ("custom", "Custom window"),
)

TRACE_DISPLAY_MODES = (
    ("smoothed", "Smoothed"),
    ("raw", "Before smoothing"),
    ("both", "Overlay both"),
)

_GENERIC_FOLDERS = {
    "wavesurfer", "data", "example", "examples", "exports",
    "desktop", "videos", "recordings", "tmp", "temp",
}
_STRIP_FILENAME_TOKENS = {"fponly", "fp", "only", "patch", "video", "rec"}
_EXCLUDE_INFUSION_TOKENS = {"rw", "reward", "tone", "tones", "sound", "lick", "licks", "opto", "stim"}
_INCLUDE_INFUSION_KEYWORDS = (
    "saline", "cocaine", "meth", "amph", "sham", "vehicle", "veh",
    "drug", "infusion", "fponly", "morphine", "fentanyl", "nicotine",
    "ethanol", "etoh", "heroin", "ketamine", "pcp",
)
_REFERENCE_HINT_KEYWORDS = ("saline", "sham", "vehicle", "veh", "ctrl", "control")


def _json_float(value) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def assign_drug_colors(drugs: list[str], reference_drug: str = "") -> dict[str, str]:
    """Deterministically assign high-contrast colors to each drug label."""
    unique = sorted({d.strip() for d in drugs if d.strip()}, key=lambda s: (s.casefold(), s))
    if not unique:
        return {}
    ref = reference_drug.strip()
    ref_match = next((d for d in unique if ref and d == ref), None)
    if ref_match is None and ref:
        ref_match = next((d for d in unique if d.casefold() == ref.casefold()), None)
    if ref_match is None:
        ref_match = next(
            (d for d in unique if any(k in d.casefold() for k in _REFERENCE_HINT_KEYWORDS)),
            None,
        )
    colors: dict[str, str] = {}
    others = unique
    if ref_match is not None:
        colors[ref_match] = DRUG_PALETTE[0]
        others = [d for d in unique if d != ref_match]
        palette = DRUG_PALETTE[1:] + (DRUG_PALETTE[0],)
    else:
        palette = DRUG_PALETTE
    for idx, drug in enumerate(others):
        colors[drug] = palette[idx % len(palette)]
    return colors


def suggest_mouse_and_drug(path: Path) -> tuple[str, str]:
    """Heuristically pre-fill editable Mouse ID and Drug labels from a WaveSurfer H5 path."""
    path = Path(path)
    parent_name = path.parent.name.strip()
    tokens = [tok for tok in path.stem.split("_") if tok]
    from_folder = bool(parent_name) and parent_name.casefold() not in _GENERIC_FOLDERS
    if from_folder:
        mouse = parent_name
    elif tokens:
        mouse = tokens[0]
    else:
        mouse = "Mouse1"

    drug_tokens = list(tokens)
    if drug_tokens:
        first = drug_tokens[0]
        if first.casefold() == mouse.casefold() or (from_folder and re.fullmatch(r"mth\d+", first, re.IGNORECASE)):
            drug_tokens = drug_tokens[1:]
    if len(drug_tokens) > 1 and drug_tokens[-1].isdigit():
        drug_tokens.pop()
    if len(drug_tokens) == 1 and drug_tokens[0].isdigit() and len(drug_tokens[0]) >= 4:
        drug_tokens.pop()
    cleaned = [tok for tok in drug_tokens if tok.casefold() not in _STRIP_FILENAME_TOKENS]
    if not cleaned:
        cleaned = [tok for tok in drug_tokens if not tok.isdigit()]
    drug = "_".join(cleaned) if cleaned else "Condition"
    return mouse, drug


def is_likely_infusion_filename(name: str) -> bool:
    """Return True when a filename appears to be an infusion/pharmacology recording."""
    stem = Path(name).stem.casefold()
    tokens = set(re.findall(r"[a-z0-9]+", stem))
    if tokens & _EXCLUDE_INFUSION_TOKENS:
        return False
    return any(kw in stem for kw in _INCLUDE_INFUSION_KEYWORDS)


@dataclass(frozen=True)
class InfusionEntry:
    entry_id: str
    path: Path
    sweep_name: str
    mouse: str
    drug: str
    enabled: bool = True

    def label(self) -> str:
        return f"{self.mouse} · {self.drug} · {self.path.name} ({self.sweep_name})"


@dataclass(frozen=True)
class MultiInfusionParameters:
    analysis_mode: str = "bleach"
    fp_color: str = "red"
    model: str = "exp2_offset"
    signal: str = "dff"
    smooth_s: float = 0.0
    baseline_window: str = "auto_pre_infusion"
    baseline_start_s: float = 0.0
    baseline_end_s: float = 600.0
    grid_mode: str = "overlap"
    window_pre_s: float = 600.0
    window_post_s: float = 2400.0
    epoch_pre_s: float = 60.0
    epoch_post_s: float = 240.0
    epoch_mode: str = "per_infusion"
    reference_drug: str = ""
    detrend_with_control: bool = False
    control_scaling: str = "proportional"
    show_subtracted: bool = False
    show_individual_mice: bool = True
    trace_display: str = "smoothed"
    baseline_rel_start_s: float = -600.0
    baseline_rel_end_s: float = 0.0
    control_align: str = "sweep"
    spont_min_height_pct: float = 0.2
    spont_top_pct: float = 10.0
    spont_min_distance_s: float = 0.2

    def validate(self) -> None:
        if self.analysis_mode not in {k for k, _ in ANALYSIS_MODES}:
            raise ValueError(f"Unknown infusion analysis mode: {self.analysis_mode}")
        if self.fp_color not in ("red", "green"):
            raise ValueError("Unknown FP color.")
        if self.model not in BLEACH_MODEL_DESCRIPTIONS or self.model not in INFUSION_BASELINE_DESCRIPTIONS:
            raise ValueError(f"Unknown bleaching model: {self.model}")
        if self.signal not in {k for k, _ in BLEACH_SIGNALS}:
            raise ValueError("Unknown display metric.")
        if not np.isfinite(self.smooth_s) or not (0.0 <= self.smooth_s <= 600.0):
            raise ValueError("Smoothing window must be between 0 and 600 seconds.")
        if self.baseline_window not in {k for k, _ in BASELINE_WINDOW_MODES}:
            raise ValueError(f"Unknown baseline window mode: {self.baseline_window}")
        if not np.all(np.isfinite([
            self.baseline_start_s, self.baseline_end_s,
            self.baseline_rel_start_s, self.baseline_rel_end_s,
        ])):
            raise ValueError("Baseline start/end must be finite.")
        if not (0.0 <= self.baseline_start_s <= 86400.0) or not (0.0 < self.baseline_end_s <= 86400.0):
            raise ValueError("Baseline window bounds must be within 0 to 86400 seconds.")
        if self.baseline_window == "manual" and self.baseline_start_s >= self.baseline_end_s:
            raise ValueError("Manual baseline end must exceed baseline start.")
        if not (-86400.0 <= self.baseline_rel_start_s < 0.0):
            raise ValueError("Pre-infusion baseline start must be negative (between -86400 and 0 seconds before 1st infusion).")
        if not (-86400.0 < self.baseline_rel_end_s <= 0.0):
            raise ValueError("Pre-infusion baseline end must be between -86400 and 0 seconds relative to 1st infusion.")
        if self.baseline_window == "before_infusion" and self.baseline_rel_start_s >= self.baseline_rel_end_s:
            raise ValueError("Pre-infusion baseline end must be greater than baseline start (e.g., -600 s to 0 s).")
        if self.grid_mode not in {k for k, _ in GRID_MODES}:
            raise ValueError(f"Unknown time range mode: {self.grid_mode}")
        if not np.all(np.isfinite([self.window_pre_s, self.window_post_s])):
            raise ValueError("Custom alignment window must be finite.")
        if not (0.01 <= self.window_pre_s <= 86400.0) or not (0.01 <= self.window_post_s <= 86400.0):
            raise ValueError("Custom alignment window bounds must be between 0.01 and 86400 seconds.")
        if not np.all(np.isfinite([self.epoch_pre_s, self.epoch_post_s])):
            raise ValueError("Epoch window bounds must be finite.")
        if not (0.01 <= self.epoch_pre_s <= 7200.0) or not (0.01 <= self.epoch_post_s <= 7200.0):
            raise ValueError("Epoch windows must be between 0.01 and 7200 seconds.")
        if self.epoch_mode not in {k for k, _ in INFUSION_EPOCH_MODES}:
            raise ValueError("Unknown infusion epoch mode.")
        if type(self.detrend_with_control) is not bool or type(self.show_subtracted) is not bool or type(self.show_individual_mice) is not bool:
            raise ValueError("Display flags must be boolean.")
        if self.control_scaling not in CONTROL_SCALING_LABELS:
            raise ValueError(f"Unknown control scaling mode: {self.control_scaling}")
        if self.control_align not in CONTROL_ALIGN_LABELS:
            raise ValueError(f"Unknown control alignment mode: {self.control_align}")
        if self.trace_display not in {k for k, _ in TRACE_DISPLAY_MODES}:
            raise ValueError(f"Unknown trace display mode: {self.trace_display}")
        validate_spont_params(self.spont_min_height_pct, self.spont_top_pct, self.spont_min_distance_s)


class MultiSweepCache:
    """Bounded LRU cache of demodulated FP + syringe infusion sweeps."""

    def __init__(self, max_entries: int = 48):
        self.max_entries = max(1, int(max_entries))
        self._items: OrderedDict[tuple, InfusionSweep] = OrderedDict()

    def __len__(self) -> int:
        return len(self._items)

    @staticmethod
    def _make_key(recording: Recording, sweep: Sweep, processing: Parameters, fp_color: str) -> tuple:
        green = fp_color == "green"
        position = processing.green_channel if green else processing.fp_channel
        carrier_hz = processing.green_carrier_hz if green else processing.carrier_hz
        try:
            stat = recording.path.stat()
            stamp = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            stamp = None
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
            stamp,
            sweep.name,
            fp_color,
            position,
            processing.processing_mode,
            mode_key,
            dark_baseline_cache_key(processing),
            post_filter_cache_key(processing),
            processing.syringe_channel,
            processing.pulse_threshold_v,
        )

    def get(
        self,
        recording: Recording,
        sweep: Sweep,
        processing: Parameters,
        fp_color: str,
        cancel: Callable[[], bool] | None = None,
        progress: Callable[[str], None] = lambda _: None,
        label: str = "",
    ) -> InfusionSweep:
        key = self._make_key(recording, sweep, processing, fp_color)
        cached = self._items.get(key)
        if cached is not None:
            self._items.move_to_end(key)
            return cached
        loaded = load_infusion_sweep(
            recording,
            sweep,
            processing,
            fp_color,
            cancel,
            progress,
            progress_label=label or f"{recording.path.name} ({sweep.name})",
        )
        checkpoint(cancel)
        self._items[key] = loaded
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)
        return loaded

    def clear(self) -> None:
        self._items.clear()


@dataclass
class EntryResult:
    entry: InfusionEntry
    status: str  # "included", "excluded", "disabled"
    error: str = ""
    warnings: list[str] = field(default_factory=list)
    file_size: int | None = None
    file_mtime_ns: int | None = None
    acquisition_rate_hz: float | None = None
    output_hz: float = 0.0
    fp_channel: int = 0
    fp_units: str = ""
    syringe_channel: int = 0
    duration_s: float = 0.0
    edge_margin_s: float = 0.0
    first_infusion_s: float | None = None
    syringe_intervals: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    rel_time_s: np.ndarray = field(default_factory=lambda: np.empty(0))
    dff: np.ndarray = field(default_factory=lambda: np.empty(0))
    z_score: np.ndarray = field(default_factory=lambda: np.empty(0))
    z_status: str = ""
    smoothed_dff: np.ndarray | None = None
    smoothed_z: np.ndarray | None = None
    filter_edge: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    bleach: InfusionBleachAnalysis | None = None
    epoch_condition: InfusionCondition | None = None
    epoch_z: Average | None = None
    ttl_info: TTLDiagnostics | None = None
    dark_baseline: DarkBaselineInfo | None = None
    spont_norm: np.ndarray = field(default_factory=lambda: np.empty(0))
    spont_status: str = ""
    spont_info: SpontaneousPeakInfo | None = None
    smoothed_spont: np.ndarray | None = None

    def display_values(self, signal: str) -> np.ndarray:
        if signal == "z":
            return self.z_score
        if signal == "spont_peak":
            return self.spont_norm if len(self.spont_norm) else np.full(len(self.dff), np.nan, dtype=float)
        return self.dff

    def smoothed_display(self, signal: str) -> np.ndarray | None:
        if signal == "z":
            return self.smoothed_z
        if signal == "spont_peak":
            return self.smoothed_spont
        return self.smoothed_dff

    def summary_tag(self) -> str:
        if self.status == "disabled":
            return "Disabled"
        if self.status != "included":
            return f"Excluded: {self.error}" if self.error else "Excluded"
        if self.bleach is not None and self.first_infusion_s is not None:
            if self.bleach.control_detrended:
                if "full-sweep double exp" in self.bleach.control_source:
                    return f"Included · Ctrl fit · 1st: {self.first_infusion_s:.1f} s"
                if self.bleach.control_scale is not None:
                    if self.bleach.control_scaling == "affine" and self.bleach.control_offset is not None:
                        return (
                            f"Included · Ctrl {self.bleach.control_scale:.3g}B{self.bleach.control_offset:+.2g} "
                            f"· 1st: {self.first_infusion_s:.1f} s"
                        )
                    return f"Included · Ctrl ×{self.bleach.control_scale:.3g} · 1st: {self.first_infusion_s:.1f} s"
            return f"Included · 1st: {self.first_infusion_s:.1f} s"
        if self.epoch_condition is not None:
            n_inc = len(self.epoch_condition.dff.numbers)
            n_det = sum(row["onset_s"] > 0 for row in self.epoch_condition.events)
            return f"Included · {n_inc}/{n_det} epochs"
        return "Included"


@dataclass
class MouseDrugTrace:
    mouse: str
    drug: str
    entry_ids: list[str]
    sweep_count: int
    output_hz: float
    time_s: np.ndarray
    dff: np.ndarray
    z_score: np.ndarray
    z_status: str
    smoothed_dff: np.ndarray | None
    smoothed_z: np.ndarray | None
    filter_edge: np.ndarray
    warnings: list[str] = field(default_factory=list)
    spont_norm: np.ndarray = field(default_factory=lambda: np.empty(0))
    spont_status: str = ""
    smoothed_spont: np.ndarray | None = None

    def display_values(self, signal: str) -> np.ndarray:
        if signal == "z":
            return self.z_score
        if signal == "spont_peak":
            return self.spont_norm if len(self.spont_norm) else np.full(len(self.dff), np.nan, dtype=float)
        return self.dff

    def smoothed_display(self, signal: str) -> np.ndarray | None:
        if signal == "z":
            return self.smoothed_z
        if signal == "spont_peak":
            return self.smoothed_spont
        return self.smoothed_dff


@dataclass
class DrugGroupSummary:
    drug: str
    reference_drug: str
    mice: list[str]
    excluded_mice: dict[str, str]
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
    mouse_traces: dict[str, MouseDrugTrace]
    filter_edge: np.ndarray
    warnings: list[str] = field(default_factory=list)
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


@dataclass
class MultiInfusionResult:
    params: MultiInfusionParameters
    processing: Parameters
    entries: list[EntryResult]
    mice: list[str]
    drugs: list[str]
    drug_colors: dict[str, str]
    mouse_drug_traces: dict[tuple[str, str], MouseDrugTrace]
    mouse_subtracted_traces: dict[tuple[str, str], MouseDrugTrace]
    drug_summaries: dict[str, DrugGroupSummary]
    subtracted_summaries: dict[str, DrugGroupSummary]
    warnings: list[str] = field(default_factory=list)
    dark_baseline: DarkBaselineInfo | None = None

    def metadata(self) -> dict:
        entry_meta = []
        for er in self.entries:
            item: dict = {
                "entry_id": er.entry.entry_id,
                "mouse": er.entry.mouse,
                "drug": er.entry.drug,
                "enabled": bool(er.entry.enabled),
                "source_h5": str(er.entry.path),
                "file_size_bytes": er.file_size,
                "file_mtime_ns": er.file_mtime_ns,
                "sweep": er.entry.sweep_name,
                "status": er.status,
                "error": er.error,
                "acquisition_rate_hz": _json_float(er.acquisition_rate_hz),
                "actual_output_rate_hz": _json_float(er.output_hz) if er.output_hz else None,
                "fp_channel": int(er.fp_channel) if er.fp_channel else None,
                "fp_units": er.fp_units,
                "syringe_channel": int(er.syringe_channel) if er.syringe_channel else None,
                "duration_s": _json_float(er.duration_s) if er.duration_s else None,
                "first_infusion_s": _json_float(er.first_infusion_s),
                "syringe_intervals_s": er.syringe_intervals.tolist() if len(er.syringe_intervals) else [],
                "z_status": er.z_status,
                "spont_status": er.spont_status,
                "spontaneous_peak_norm": er.spont_info.metadata() if er.spont_info is not None else None,
                "warnings": list(er.warnings),
            }
            if er.bleach is not None:
                item["bleach"] = er.bleach.metadata()
            elif er.epoch_condition is not None:
                item["epochs"] = {
                    "included_events": list(er.epoch_condition.dff.numbers),
                    "z_included_events": list(er.epoch_z.numbers) if er.epoch_z is not None else [],
                    "events": er.epoch_condition.events,
                }
            if er.ttl_info is not None:
                item["ttl_diagnostics"] = er.ttl_info.metadata()
            if er.dark_baseline is not None:
                item["dark_baseline"] = er.dark_baseline.metadata()
            entry_meta.append(item)

        def _summary_meta(groups: dict[str, DrugGroupSummary]) -> dict:
            out = {}
            for drug, grp in groups.items():
                out[drug] = {
                    "drug": grp.drug,
                    "reference_drug": grp.reference_drug or None,
                    "mice": list(grp.mice),
                    "n_mice": len(grp.mice),
                    "excluded_mice": dict(grp.excluded_mice),
                    "output_rate_hz": _json_float(grp.output_hz),
                    "time_start_s": _json_float(grp.time_s[0]) if len(grp.time_s) else None,
                    "time_end_s": _json_float(grp.time_s[-1]) if len(grp.time_s) else None,
                    "samples": int(len(grp.time_s)),
                    "warnings": list(grp.warnings),
                }
            return out

        use_ctrl_bleach = self.params.analysis_mode == "bleach" and self.params.detrend_with_control
        ctrl_is_affine = use_ctrl_bleach and self.params.control_scaling == "affine"
        ctrl_align_tag = (
            "WaveSurfer onset t=0" if self.params.control_align == "sweep" else "1st infusion onset"
        )
        ctrl_align_desc = (
            "aligned at WaveSurfer data onset (t = 0)"
            if self.params.control_align == "sweep"
            else "aligned on infusion-relative time (t - t_1st_infusion)"
        )
        return {
            "parameters": asdict(self.params),
            "processing": asdict(self.processing),
            "model_label": (
                f"Control full-sweep Double exp + offset ({self.params.reference_drug}, constrained affine, {ctrl_align_tag})"
                if ctrl_is_affine
                else (
                    f"Control full-sweep Double exp + offset ({self.params.reference_drug}, {ctrl_align_tag})"
                    if use_ctrl_bleach
                    else BLEACH_MODEL_LABELS[self.params.model]
                )
            ),
            "model_description": (
                f"Full-sweep non-increasing bi-exponential fitted on each mouse's Reference / Control sweep(s), "
                f"{ctrl_align_desc}, and fitted via constrained affine scaling "
                f"F0(t) = a * B(t) + c (a >= 0, F0(t) > 0 across sweep) on each treatment sweep's selected baseline window."
                if ctrl_is_affine
                else (
                    f"Full-sweep non-increasing bi-exponential fitted on each mouse's Reference / Control sweep(s), "
                    f"{ctrl_align_desc}, and proportionally scaled to each treatment "
                    f"sweep's selected baseline window."
                    if use_ctrl_bleach
                    else BLEACH_MODEL_DESCRIPTIONS[self.params.model]
                )
            ),
            "dff_formula": DFF_FORMULA,
            "alignment_reference": "First usable WaveSurfer syringe rising edge = 0 s"
            if self.params.analysis_mode == "bleach"
            else "Each eligible WaveSurfer syringe rising edge = 0 s",
            "aggregation_method": "Hierarchical within-mouse sweep mean followed by across-mice Mean ± SEM (sample SD / sqrt(n), n >= 2)",
            "mice": list(self.mice),
            "drugs": list(self.drugs),
            "drug_colors": dict(self.drug_colors),
            "entries": entry_meta,
            "drug_summaries": _summary_meta(self.drug_summaries),
            "subtracted_summaries": _summary_meta(self.subtracted_summaries),
            "dark_baseline": self.dark_baseline.metadata() if self.dark_baseline is not None else None,
            "post_filter_description": post_filter_description(self.processing),
            "warnings": list(self.warnings),
        }


def _safe_stat(path: Path) -> tuple[int | None, int | None]:
    try:
        st = path.stat()
        return int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return None, None


def _interp_edge_mask(grid: np.ndarray, x: np.ndarray, edge_mask: np.ndarray) -> np.ndarray:
    out = np.zeros(len(grid), dtype=bool)
    if not len(grid) or not len(x) or not len(edge_mask):
        return out
    in_bounds = (grid >= x[0] - 1e-12) & (grid <= x[-1] + 1e-12)
    if not np.any(in_bounds):
        return out
    interp = _interp_masked(grid[in_bounds], x, np.asarray(edge_mask, dtype=float))
    out[in_bounds] = np.nan_to_num(interp, nan=0.0) > 0.5
    return out


def _build_grid_from_traces(
    traces: list[tuple[np.ndarray, float]],
    grid_mode: str,
    pre_s: float,
    post_s: float,
    analysis_mode: str,
    epoch_pre_s: float,
    epoch_post_s: float,
) -> tuple[np.ndarray, float, str | None]:
    if not traces:
        return np.empty(0, dtype=float), 0.0, None
    rate = min(float(hz) for _, hz in traces)
    if rate <= 0.0:
        return np.empty(0, dtype=float), 0.0, "Invalid output rate."
    if analysis_mode == "epoch":
        if all(np.isclose(hz, rate) and len(x) == len(traces[0][0]) and np.allclose(x, traces[0][0])
               for x, hz in traces):
            return traces[0][0].copy(), rate, None
        return epoch_grid(epoch_pre_s, epoch_post_s, rate, len(traces), "Multi-infusion"), rate, None
    if grid_mode == "custom":
        n_pre = int(np.floor(pre_s * rate + 1e-9))
        n_post = int(np.floor(post_s * rate + 1e-9))
        count = n_pre + n_post + 1
        if count > MAX_TRIAL_SAMPLES:
            raise ValueError("Custom infusion comparison window exceeds sample budget; reduce window or output rate.")
        return np.arange(-n_pre, n_post + 1, dtype=float) / rate, rate, None

    overlap_start = max(float(x[0]) for x, _ in traces if len(x))
    overlap_end = min(float(x[-1]) for x, _ in traces if len(x))
    if overlap_end <= overlap_start:
        return np.empty(0, dtype=float), rate, "Traces do not overlap on the infusion-aligned time axis."
    n_start = int(np.ceil(overlap_start * rate - 1e-9))
    n_end = int(np.floor(overlap_end * rate + 1e-9))
    if n_end < n_start:
        return np.empty(0, dtype=float), rate, "Traces do not overlap on the infusion-aligned time axis."
    count = n_end - n_start + 1
    if count > MAX_TRIAL_SAMPLES:
        raise ValueError("Infusion comparison overlap exceeds sample budget; reduce output rate.")
    grid = np.arange(n_start, n_end + 1, dtype=float) / rate
    if grid[0] < overlap_start:
        grid[0] = overlap_start
    if grid[-1] > overlap_end:
        grid[-1] = overlap_end
    return grid, rate, None


def _nanmean_sem(rows: list[np.ndarray], size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not rows:
        return np.full(size, np.nan), np.full(size, np.nan), np.zeros(size, dtype=int)
    mat = np.vstack(rows)
    valid = np.isfinite(mat)
    n = np.sum(valid, axis=0).astype(int)
    mean = np.full(size, np.nan, dtype=float)
    sem = np.full(size, np.nan, dtype=float)
    has_one = n >= 1
    if np.any(has_one):
        sums = np.sum(np.where(valid[:, has_one], mat[:, has_one], 0.0), axis=0)
        mean[has_one] = sums / n[has_one]
    has_two = n >= 2
    if np.any(has_two):
        diff = np.where(valid[:, has_two], mat[:, has_two] - mean[None, has_two], 0.0)
        var = np.sum(diff * diff, axis=0) / (n[has_two] - 1)
        sem[has_two] = np.sqrt(var / n[has_two])
    return mean, sem, n


def _combine_mouse_entries(
    mouse: str,
    drug: str,
    group_entries: list[EntryResult],
    params: MultiInfusionParameters,
    cancel: Callable[[], bool] | None,
) -> MouseDrugTrace:
    checkpoint(cancel)
    if len(group_entries) == 1:
        er = group_entries[0]
        return MouseDrugTrace(
            mouse=mouse,
            drug=drug,
            entry_ids=[er.entry.entry_id],
            sweep_count=1,
            output_hz=er.output_hz,
            time_s=er.rel_time_s.copy(),
            dff=er.dff.copy(),
            z_score=er.z_score.copy(),
            z_status=er.z_status,
            smoothed_dff=er.smoothed_dff.copy() if er.smoothed_dff is not None else None,
            smoothed_z=er.smoothed_z.copy() if er.smoothed_z is not None else None,
            filter_edge=er.filter_edge.copy(),
            warnings=list(er.warnings),
            spont_norm=er.spont_norm.copy() if len(er.spont_norm) else np.full(len(er.dff), np.nan, dtype=float),
            spont_status=er.spont_status,
            smoothed_spont=er.smoothed_spont.copy() if er.smoothed_spont is not None else None,
        )

    grid, rate, warn = _build_grid_from_traces(
        [(er.rel_time_s, er.output_hz) for er in group_entries],
        params.grid_mode,
        params.window_pre_s,
        params.window_post_s,
        params.analysis_mode,
        params.epoch_pre_s,
        params.epoch_post_s,
    )
    warnings: list[str] = []
    for er in group_entries:
        for w in er.warnings:
            if w not in warnings:
                warnings.append(w)
    if warn:
        warnings.append(f"{mouse} · {drug}: {warn}")
    if not len(grid):
        empty = np.empty(0, dtype=float)
        return MouseDrugTrace(
            mouse=mouse,
            drug=drug,
            entry_ids=[er.entry.entry_id for er in group_entries],
            sweep_count=len(group_entries),
            output_hz=rate,
            time_s=empty,
            dff=empty,
            z_score=empty,
            z_status="unavailable",
            smoothed_dff=empty if params.smooth_s > 0.0 else None,
            smoothed_z=empty if params.smooth_s > 0.0 else None,
            filter_edge=np.empty(0, dtype=bool),
            warnings=warnings,
            spont_norm=empty,
            spont_status="unavailable",
            smoothed_spont=empty if params.smooth_s > 0.0 else None,
        )

    dff_rows = [_interp_masked(grid, er.rel_time_s, er.dff) for er in group_entries]
    mean_dff, _, _ = _nanmean_sem(dff_rows, len(grid))

    z_rows = [_interp_masked(grid, er.rel_time_s, er.z_score) for er in group_entries if er.z_status == "included"]
    if z_rows:
        mean_z, _, _ = _nanmean_sem(z_rows, len(grid))
        z_status = "included"
    else:
        mean_z = np.full(len(grid), np.nan, dtype=float)
        z_status = "zero_baseline_variance"

    sp_rows = [_interp_masked(grid, er.rel_time_s, er.spont_norm) for er in group_entries if er.spont_status == "included" and len(er.spont_norm)]
    if sp_rows:
        mean_spont, _, _ = _nanmean_sem(sp_rows, len(grid))
        spont_status = "included"
    else:
        mean_spont = np.full(len(grid), np.nan, dtype=float)
        spont_status = "no_spontaneous_peaks"

    edge = np.zeros(len(grid), dtype=bool)
    for er in group_entries:
        edge |= _interp_edge_mask(grid, er.rel_time_s, er.filter_edge)

    sm_dff = smooth_trace(mean_dff, rate, params.smooth_s)
    if z_status == "included":
        sm_z = smooth_trace(mean_z, rate, params.smooth_s)
    else:
        sm_z = np.full(len(grid), np.nan, dtype=float) if params.smooth_s > 0.0 else None
    if spont_status == "included":
        sm_spont = smooth_trace(mean_spont, rate, params.smooth_s)
    else:
        sm_spont = np.full(len(grid), np.nan, dtype=float) if params.smooth_s > 0.0 else None

    return MouseDrugTrace(
        mouse=mouse,
        drug=drug,
        entry_ids=[er.entry.entry_id for er in group_entries],
        sweep_count=len(group_entries),
        output_hz=rate,
        time_s=grid,
        dff=mean_dff,
        z_score=mean_z,
        z_status=z_status,
        smoothed_dff=sm_dff,
        smoothed_z=sm_z,
        filter_edge=edge,
        warnings=warnings,
        spont_norm=mean_spont,
        spont_status=spont_status,
        smoothed_spont=sm_spont,
    )


def _subtract_mouse_traces(
    target: MouseDrugTrace,
    ref: MouseDrugTrace,
    params: MultiInfusionParameters,
) -> MouseDrugTrace:
    grid, rate, warn = _build_grid_from_traces(
        [(target.time_s, target.output_hz), (ref.time_s, ref.output_hz)],
        params.grid_mode,
        params.window_pre_s,
        params.window_post_s,
        params.analysis_mode,
        params.epoch_pre_s,
        params.epoch_post_s,
    )
    warnings: list[str] = []
    if warn:
        warnings.append(f"{target.mouse} ({target.drug} − {ref.drug}): {warn}")
    if not len(grid):
        empty = np.empty(0, dtype=float)
        return MouseDrugTrace(
            mouse=target.mouse,
            drug=target.drug,
            entry_ids=list(target.entry_ids),
            sweep_count=target.sweep_count,
            output_hz=rate,
            time_s=empty,
            dff=empty,
            z_score=empty,
            z_status="unavailable",
            smoothed_dff=empty if params.smooth_s > 0.0 else None,
            smoothed_z=empty if params.smooth_s > 0.0 else None,
            filter_edge=np.empty(0, dtype=bool),
            warnings=warnings,
            spont_norm=empty,
            spont_status="unavailable",
            smoothed_spont=empty if params.smooth_s > 0.0 else None,
        )

    t_dff = _interp_masked(grid, target.time_s, target.dff)
    r_dff = _interp_masked(grid, ref.time_s, ref.dff)
    diff_dff = t_dff - r_dff

    if target.z_status == "included" and ref.z_status == "included":
        t_z = _interp_masked(grid, target.time_s, target.z_score)
        r_z = _interp_masked(grid, ref.time_s, ref.z_score)
        diff_z = t_z - r_z
        z_status = "included"
    else:
        diff_z = np.full(len(grid), np.nan, dtype=float)
        z_status = "zero_baseline_variance"

    if target.spont_status == "included" and ref.spont_status == "included" and len(target.spont_norm) and len(ref.spont_norm):
        t_sp = _interp_masked(grid, target.time_s, target.spont_norm)
        r_sp = _interp_masked(grid, ref.time_s, ref.spont_norm)
        diff_sp = t_sp - r_sp
        spont_status = "included"
    else:
        diff_sp = np.full(len(grid), np.nan, dtype=float)
        spont_status = "no_spontaneous_peaks"

    edge = _interp_edge_mask(grid, target.time_s, target.filter_edge) | _interp_edge_mask(grid, ref.time_s, ref.filter_edge)
    sm_dff = smooth_trace(diff_dff, rate, params.smooth_s)
    if z_status == "included":
        sm_z = smooth_trace(diff_z, rate, params.smooth_s)
    else:
        sm_z = np.full(len(grid), np.nan, dtype=float) if params.smooth_s > 0.0 else None
    if spont_status == "included":
        sm_sp = smooth_trace(diff_sp, rate, params.smooth_s)
    else:
        sm_sp = np.full(len(grid), np.nan, dtype=float) if params.smooth_s > 0.0 else None

    return MouseDrugTrace(
        mouse=target.mouse,
        drug=target.drug,
        entry_ids=list(target.entry_ids),
        sweep_count=target.sweep_count,
        output_hz=rate,
        time_s=grid,
        dff=diff_dff,
        z_score=diff_z,
        z_status=z_status,
        smoothed_dff=sm_dff,
        smoothed_z=sm_z,
        filter_edge=edge,
        warnings=warnings,
        spont_norm=diff_sp,
        spont_status=spont_status,
        smoothed_spont=sm_sp,
    )


def _summarize_drug_group(
    drug: str,
    reference_drug: str,
    mouse_traces: dict[str, MouseDrugTrace],
    excluded_mice: dict[str, str],
    params: MultiInfusionParameters,
    cancel: Callable[[], bool] | None,
) -> DrugGroupSummary:
    checkpoint(cancel)
    valid_traces = {m: tr for m, tr in mouse_traces.items() if len(tr.time_s)}
    mice = sorted(valid_traces, key=lambda s: (s.casefold(), s))
    warnings: list[str] = []
    for m, tr in mouse_traces.items():
        if m not in valid_traces:
            excluded_mice[m] = tr.warnings[0] if tr.warnings else "No overlapping time samples"
        for w in tr.warnings:
            if w not in warnings:
                warnings.append(w)

    if not mice:
        empty = np.empty(0, dtype=float)
        return DrugGroupSummary(
            drug=drug,
            reference_drug=reference_drug,
            mice=[],
            excluded_mice=excluded_mice,
            time_s=empty,
            output_hz=0.0,
            mean_dff=empty,
            sem_dff=empty,
            n_dff=np.empty(0, dtype=int),
            mean_z=empty,
            sem_z=empty,
            n_z=np.empty(0, dtype=int),
            smoothed_mean_dff=None,
            smoothed_sem_dff=None,
            smoothed_mean_z=None,
            smoothed_sem_z=None,
            mouse_traces={},
            filter_edge=np.empty(0, dtype=bool),
            warnings=warnings,
        )

    grid, rate, warn = _build_grid_from_traces(
        [(valid_traces[m].time_s, valid_traces[m].output_hz) for m in mice],
        params.grid_mode,
        params.window_pre_s,
        params.window_post_s,
        params.analysis_mode,
        params.epoch_pre_s,
        params.epoch_post_s,
    )
    if warn:
        warnings.append(f"{drug}: {warn}")
    if not len(grid):
        empty = np.empty(0, dtype=float)
        return DrugGroupSummary(
            drug=drug,
            reference_drug=reference_drug,
            mice=[],
            excluded_mice=excluded_mice,
            time_s=empty,
            output_hz=rate,
            mean_dff=empty,
            sem_dff=empty,
            n_dff=np.empty(0, dtype=int),
            mean_z=empty,
            sem_z=empty,
            n_z=np.empty(0, dtype=int),
            smoothed_mean_dff=None,
            smoothed_sem_dff=None,
            smoothed_mean_z=None,
            smoothed_sem_z=None,
            mouse_traces={},
            filter_edge=np.empty(0, dtype=bool),
            warnings=warnings,
        )

    dff_rows: list[np.ndarray] = []
    z_rows: list[np.ndarray] = []
    sp_rows: list[np.ndarray] = []
    sm_dff_rows: list[np.ndarray] = []
    sm_z_rows: list[np.ndarray] = []
    sm_sp_rows: list[np.ndarray] = []
    interp_traces: dict[str, MouseDrugTrace] = {}
    combined_edge = np.zeros(len(grid), dtype=bool)

    for m in mice:
        checkpoint(cancel)
        src = valid_traces[m]
        g_dff = _interp_masked(grid, src.time_s, src.dff)
        dff_rows.append(g_dff)
        if src.z_status == "included":
            g_z = _interp_masked(grid, src.time_s, src.z_score)
            z_rows.append(g_z)
        else:
            g_z = np.full(len(grid), np.nan, dtype=float)
        if src.spont_status == "included" and len(src.spont_norm):
            g_sp = _interp_masked(grid, src.time_s, src.spont_norm)
            sp_rows.append(g_sp)
        else:
            g_sp = np.full(len(grid), np.nan, dtype=float)

        g_sm_dff = smooth_trace(g_dff, rate, params.smooth_s)
        if g_sm_dff is not None:
            sm_dff_rows.append(g_sm_dff)
        if src.z_status == "included":
            g_sm_z = smooth_trace(g_z, rate, params.smooth_s)
            if g_sm_z is not None:
                sm_z_rows.append(g_sm_z)
        else:
            g_sm_z = np.full(len(grid), np.nan, dtype=float) if params.smooth_s > 0.0 else None
        if src.spont_status == "included" and len(src.spont_norm):
            g_sm_sp = smooth_trace(g_sp, rate, params.smooth_s)
            if g_sm_sp is not None:
                sm_sp_rows.append(g_sm_sp)
        else:
            g_sm_sp = np.full(len(grid), np.nan, dtype=float) if params.smooth_s > 0.0 else None

        m_edge = _interp_edge_mask(grid, src.time_s, src.filter_edge)
        combined_edge |= m_edge
        interp_traces[m] = MouseDrugTrace(
            mouse=m,
            drug=drug,
            entry_ids=list(src.entry_ids),
            sweep_count=src.sweep_count,
            output_hz=rate,
            time_s=grid,
            dff=g_dff,
            z_score=g_z,
            z_status=src.z_status,
            smoothed_dff=g_sm_dff,
            smoothed_z=g_sm_z,
            filter_edge=m_edge,
            warnings=list(src.warnings),
            spont_norm=g_sp,
            spont_status=src.spont_status,
            smoothed_spont=g_sm_sp,
        )

    mean_dff, sem_dff, n_dff = _nanmean_sem(dff_rows, len(grid))
    mean_z, sem_z, n_z = _nanmean_sem(z_rows, len(grid))
    mean_sp, sem_sp, n_sp = _nanmean_sem(sp_rows, len(grid))

    if params.smooth_s > 0.0:
        sm_mean_dff, sm_sem_dff, _ = _nanmean_sem(sm_dff_rows, len(grid))
        sm_mean_z, sm_sem_z, _ = _nanmean_sem(sm_z_rows, len(grid))
        sm_mean_sp, sm_sem_sp, _ = _nanmean_sem(sm_sp_rows, len(grid))
    else:
        sm_mean_dff = sm_sem_dff = sm_mean_z = sm_sem_z = sm_mean_sp = sm_sem_sp = None

    return DrugGroupSummary(
        drug=drug,
        reference_drug=reference_drug,
        mice=mice,
        excluded_mice=excluded_mice,
        time_s=grid,
        output_hz=rate,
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
        mouse_traces=interp_traces,
        filter_edge=combined_edge,
        warnings=warnings,
        mean_spont=mean_sp,
        sem_spont=sem_sp,
        n_spont=n_sp,
        smoothed_mean_spont=sm_mean_sp,
        smoothed_sem_spont=sm_sem_sp,
    )


def _bleach_entry_result(
    clean_entry: InfusionEntry,
    fsize: int | None,
    fmtime: int | None,
    rec: Recording,
    inf_sweep: InfusionSweep,
    bleach_res: InfusionBleachAnalysis,
) -> EntryResult:
    if bleach_res.first_infusion_s is None:
        raise ValueError("No usable syringe rising edge; infusion onset alignment unavailable.")
    rel_t = bleach_res.time_s - bleach_res.first_infusion_s
    edge = (bleach_res.time_s < bleach_res.edge_margin_s) | (
        bleach_res.time_s > bleach_res.duration_s - bleach_res.edge_margin_s
    )
    return EntryResult(
        entry=clean_entry,
        status="included",
        warnings=list(bleach_res.warnings),
        file_size=fsize,
        file_mtime_ns=fmtime,
        acquisition_rate_hz=rec.fs,
        output_hz=bleach_res.output_hz,
        fp_channel=bleach_res.fp_channel,
        fp_units=bleach_res.fp_units,
        syringe_channel=bleach_res.syringe_channel,
        duration_s=bleach_res.duration_s,
        edge_margin_s=bleach_res.edge_margin_s,
        first_infusion_s=bleach_res.first_infusion_s,
        syringe_intervals=bleach_res.syringe_intervals.copy(),
        rel_time_s=rel_t,
        dff=bleach_res.dff,
        z_score=bleach_res.z_score,
        z_status=bleach_res.z_status,
        smoothed_dff=bleach_res.smoothed_dff,
        smoothed_z=bleach_res.smoothed_z,
        filter_edge=edge,
        bleach=bleach_res,
        ttl_info=inf_sweep.fp.ttl_info,
        dark_baseline=inf_sweep.fp.dark_baseline,
        spont_norm=bleach_res.spont_norm if bleach_res.spont_norm is not None else np.full(len(bleach_res.dff), np.nan, dtype=float),
        spont_status=bleach_res.spont_status,
        spont_info=bleach_res.spont_info,
        smoothed_spont=bleach_res.smoothed_spont,
    )


def compute_multi_infusions(
    entries: list[InfusionEntry],
    processing: Parameters,
    params: MultiInfusionParameters,
    *,
    recordings: dict[Path, Recording] | None = None,
    cache: MultiSweepCache | None = None,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> MultiInfusionResult:
    """Load, demodulate, baseline-fit, align to infusion onset, and aggregate across drugs & mice."""
    params.validate()
    checkpoint(cancel)
    enabled_entries = [e for e in entries if e.enabled]
    if not enabled_entries:
        raise ValueError("Add and enable at least one H5 recording before running the comparison.")

    shared_dark: DarkBaselineInfo | None = None
    if processing.dark_baseline_enabled:
        shared_dark = resolve_dark_baseline(processing, params.fp_color, cancel=cancel, progress=progress)

    use_ctrl_bleach = params.analysis_mode == "bleach" and params.detrend_with_control
    effective_ctrl: str | None = None
    if use_ctrl_bleach:
        ref_drug = params.reference_drug.strip()
        if not ref_drug:
            raise ValueError(
                "Select a Reference / Control drug (e.g., Saline) to detrend with the control double-exponential bleaching curve."
            )
        enabled_drugs = [e.drug.strip() for e in enabled_entries if e.drug.strip()]
        effective_ctrl = next((d for d in enabled_drugs if d == ref_drug), None)
        if effective_ctrl is None:
            effective_ctrl = next((d for d in enabled_drugs if d.casefold() == ref_drug.casefold()), None)
        if effective_ctrl is None:
            raise ValueError(f"No enabled recordings found for Reference / Control drug '{ref_drug}'.")

    rec_map: dict[Path, Recording] = {p.resolve(): r for p, r in (recordings or {}).items()}
    bleach_params = InfusionBleachParameters(
        model="exp2_offset" if use_ctrl_bleach else params.model,
        baseline_window=params.baseline_window,
        baseline_start_s=params.baseline_start_s,
        baseline_end_s=params.baseline_end_s,
        fp_color=params.fp_color,
        signal=params.signal,
        time_axis="infusion",
        smooth_s=params.smooth_s,
        baseline_rel_start_s=params.baseline_rel_start_s,
        baseline_rel_end_s=params.baseline_rel_end_s,
        spont_min_height_pct=params.spont_min_height_pct,
        spont_top_pct=params.spont_top_pct,
        spont_min_distance_s=params.spont_min_distance_s,
    )

    results_by_index: dict[int, EntryResult] = {}
    loaded_items: dict[int, tuple[InfusionEntry, int | None, int | None, Recording, InfusionSweep]] = {}

    enabled_total = len(enabled_entries)
    enabled_idx = 0
    for idx, entry in enumerate(entries):
        checkpoint(cancel)
        fsize, fmtime = _safe_stat(entry.path)
        if not entry.enabled:
            results_by_index[idx] = EntryResult(entry=entry, status="disabled", file_size=fsize, file_mtime_ns=fmtime)
            continue

        enabled_idx += 1
        mouse = entry.mouse.strip()
        drug = entry.drug.strip()
        if not mouse or not drug:
            results_by_index[idx] = EntryResult(
                entry=entry,
                status="excluded",
                error="Mouse ID and Drug label are required.",
                file_size=fsize,
                file_mtime_ns=fmtime,
            )
            continue
        clean_entry = replace(entry, mouse=mouse, drug=drug)

        try:
            resolved = entry.path.resolve()
            rec = rec_map.get(resolved)
            if rec is None:
                progress(f"Inspecting {enabled_idx}/{enabled_total}: {entry.path.name}…")
                rec = inspect_h5(resolved)
                rec_map[resolved] = rec
            sweep_obj = next((s for s in rec.sweeps if s.name == entry.sweep_name), None)
            if sweep_obj is None:
                raise ValueError(f"Sweep '{entry.sweep_name}' not found in {entry.path.name}.")

            label = f"{enabled_idx}/{enabled_total} ({mouse} · {drug})"
            inf_sweep = (
                cache.get(rec, sweep_obj, processing, params.fp_color, cancel, progress, label=label)
                if cache is not None
                else load_infusion_sweep(rec, sweep_obj, processing, params.fp_color, cancel, progress, progress_label=label)
            )
            checkpoint(cancel)

            if use_ctrl_bleach:
                loaded_items[idx] = (clean_entry, fsize, fmtime, rec, inf_sweep)
            elif params.analysis_mode == "bleach":
                bleach_res = _fit_sweep_bleach(
                    source_h5=inf_sweep.recording.path,
                    sweep_name=inf_sweep.sweep.name,
                    processed=inf_sweep.fp,
                    duration=inf_sweep.duration,
                    fp_position=inf_sweep.fp_position,
                    fp_units=inf_sweep.units,
                    syringe_position=inf_sweep.syringe_position,
                    syringe_intervals=inf_sweep.intervals,
                    raw_warnings=inf_sweep.warnings,
                    params=bleach_params,
                    cancel=cancel,
                    progress=progress,
                    condition_label=f"{mouse} · {drug}",
                )
                results_by_index[idx] = _bleach_entry_result(clean_entry, fsize, fmtime, rec, inf_sweep, bleach_res)
            else:
                progress(f"Fitting epochs {enabled_idx}/{enabled_total}: {mouse} · {drug}…")
                rel_grid = epoch_grid(
                    params.epoch_pre_s,
                    params.epoch_post_s,
                    inf_sweep.fp.output_hz,
                    max(1, len(inf_sweep.intervals)),
                    f"{mouse} · {drug}",
                )
                ep_params = InfusionParameters(
                    pre_s=params.epoch_pre_s,
                    post_s=params.epoch_post_s,
                    fp_color=params.fp_color,
                    baseline_mode=params.model,
                    epoch_mode=params.epoch_mode,
                )
                cond = analyze_infusions(inf_sweep, ep_params, rel_grid, cancel)
                if not cond.dff.numbers:
                    raise ValueError(cond.message or "No eligible infusion epochs.")
                z_nums: list[int] = []
                z_trials: list[np.ndarray] = []
                included_map = {num: cond.dff.trials[idx] for idx, num in enumerate(cond.dff.numbers)}
                for row in cond.events:
                    if row.get("fp_status") == "included":
                        num = row["event"]
                        z_arr = zscore(included_map[num], rel_grid, row)
                        if z_arr is not None:
                            z_nums.append(num)
                            z_trials.append(z_arr)
                epoch_z = average(z_nums, z_trials, len(rel_grid))
                z_status = "included" if len(z_nums) > 0 else "zero_baseline_variance"
                dff_mean = cond.dff.mean
                z_mean = epoch_z.mean
                sm_dff = smooth_trace(dff_mean, inf_sweep.fp.output_hz, params.smooth_s)
                if z_status == "included":
                    sm_z = smooth_trace(z_mean, inf_sweep.fp.output_hz, params.smooth_s)
                else:
                    sm_z = np.full(len(rel_grid), np.nan, dtype=float) if params.smooth_s > 0.0 else None
                usable_edges = inf_sweep.intervals[inf_sweep.intervals[:, 0] > 0.0, 0] if len(inf_sweep.intervals) else np.empty(0)
                first_inf = float(usable_edges[0]) if len(usable_edges) else None
                if first_inf is not None and first_inf > inf_sweep.fp.edge_margin_s + 1.0:
                    spont_info = sweep_spontaneous_peak_info(
                        inf_sweep.fp,
                        inf_sweep.duration,
                        min_height_pct=params.spont_min_height_pct,
                        top_pct=params.spont_top_pct,
                        min_distance_s=params.spont_min_distance_s,
                        baseline_window_s=(inf_sweep.fp.edge_margin_s, first_inf),
                        cancel=cancel,
                    )
                else:
                    spont_info = sweep_spontaneous_peak_info(
                        inf_sweep.fp,
                        inf_sweep.duration,
                        min_height_pct=params.spont_min_height_pct,
                        top_pct=params.spont_top_pct,
                        min_distance_s=params.spont_min_distance_s,
                        event_onsets_s=usable_edges,
                        cancel=cancel,
                    )
                spont_status = spont_info.status
                if spont_info.usable:
                    spont_mean = dff_mean / float(spont_info.a_ref_pct)
                    sm_spont = smooth_trace(spont_mean, inf_sweep.fp.output_hz, params.smooth_s)
                else:
                    spont_mean = np.full(len(rel_grid), np.nan, dtype=float)
                    sm_spont = np.full(len(rel_grid), np.nan, dtype=float) if params.smooth_s > 0.0 else None
                ep_warnings = list(inf_sweep.warnings)
                if params.signal == "z" and z_status != "included":
                    ep_warnings.append("Pre-onset ΔF/F₀ variance is zero; Z-score is unavailable.")
                if params.signal == "spont_peak" and spont_info.warnings:
                    ep_warnings.extend(spont_info.warnings)
                results_by_index[idx] = EntryResult(
                    entry=clean_entry,
                    status="included",
                    warnings=ep_warnings,
                    file_size=fsize,
                    file_mtime_ns=fmtime,
                    acquisition_rate_hz=rec.fs,
                    output_hz=inf_sweep.fp.output_hz,
                    fp_channel=inf_sweep.fp_position,
                    fp_units=inf_sweep.units,
                    syringe_channel=inf_sweep.syringe_position,
                    duration_s=inf_sweep.duration,
                    edge_margin_s=inf_sweep.fp.edge_margin_s,
                    first_infusion_s=first_inf,
                    syringe_intervals=inf_sweep.intervals.copy(),
                    rel_time_s=rel_grid,
                    dff=dff_mean,
                    z_score=z_mean,
                    z_status=z_status,
                    smoothed_dff=sm_dff,
                    smoothed_z=sm_z,
                    filter_edge=np.zeros(len(rel_grid), dtype=bool),
                    epoch_condition=cond,
                    epoch_z=epoch_z,
                    ttl_info=inf_sweep.fp.ttl_info,
                    dark_baseline=inf_sweep.fp.dark_baseline,
                    spont_norm=spont_mean,
                    spont_status=spont_status,
                    spont_info=spont_info,
                    smoothed_spont=sm_spont,
                )
        except Cancelled:
            raise
        except (OSError, ValueError, KeyError) as exc:
            results_by_index[idx] = EntryResult(
                entry=clean_entry,
                status="excluded",
                error=str(exc),
                file_size=fsize,
                file_mtime_ns=fmtime,
            )

    if use_ctrl_bleach:
        assert effective_ctrl is not None
        mouse_controls: dict[str, list[InfusionBleachAnalysis]] = {}
        # Pass 2: fit full-sweep Double exp + offset on every control sweep
        for idx, (clean_entry, fsize, fmtime, rec, inf_sweep) in loaded_items.items():
            if clean_entry.drug != effective_ctrl:
                continue
            checkpoint(cancel)
            try:
                bleach_res = _fit_full_sweep_control_bleach(
                    source_h5=inf_sweep.recording.path,
                    sweep_name=inf_sweep.sweep.name,
                    processed=inf_sweep.fp,
                    duration=inf_sweep.duration,
                    fp_position=inf_sweep.fp_position,
                    fp_units=inf_sweep.units,
                    syringe_position=inf_sweep.syringe_position,
                    syringe_intervals=inf_sweep.intervals,
                    raw_warnings=inf_sweep.warnings,
                    params=bleach_params,
                    control_align=params.control_align,
                    cancel=cancel,
                    progress=progress,
                    condition_label=f"{clean_entry.mouse} · {clean_entry.drug}",
                )
                results_by_index[idx] = _bleach_entry_result(clean_entry, fsize, fmtime, rec, inf_sweep, bleach_res)
                mouse_controls.setdefault(clean_entry.mouse, []).append(bleach_res)
            except Cancelled:
                raise
            except (OSError, ValueError, KeyError) as exc:
                results_by_index[idx] = EntryResult(
                    entry=clean_entry,
                    status="excluded",
                    error=str(exc),
                    file_size=fsize,
                    file_mtime_ns=fmtime,
                )

        # Pass 3: transfer & proportionally scale each mouse's control curve to other treatments
        for idx, (clean_entry, fsize, fmtime, rec, inf_sweep) in loaded_items.items():
            if clean_entry.drug == effective_ctrl:
                continue
            checkpoint(cancel)
            ctrls = mouse_controls.get(clean_entry.mouse)
            if not ctrls:
                results_by_index[idx] = EntryResult(
                    entry=clean_entry,
                    status="excluded",
                    error=f"Missing valid '{effective_ctrl}' control sweep for mouse '{clean_entry.mouse}'.",
                    file_size=fsize,
                    file_mtime_ns=fmtime,
                )
                continue
            try:
                bleach_res = _apply_control_bleach_to_sweep(
                    source_h5=inf_sweep.recording.path,
                    sweep_name=inf_sweep.sweep.name,
                    processed=inf_sweep.fp,
                    duration=inf_sweep.duration,
                    fp_position=inf_sweep.fp_position,
                    fp_units=inf_sweep.units,
                    syringe_position=inf_sweep.syringe_position,
                    syringe_intervals=inf_sweep.intervals,
                    raw_warnings=inf_sweep.warnings,
                    params=bleach_params,
                    control_analyses=ctrls,
                    control_label=f"{clean_entry.mouse} · {effective_ctrl}",
                    control_scaling=params.control_scaling,
                    control_align=params.control_align,
                    cancel=cancel,
                    progress=progress,
                    condition_label=f"{clean_entry.mouse} · {clean_entry.drug}",
                )
                results_by_index[idx] = _bleach_entry_result(clean_entry, fsize, fmtime, rec, inf_sweep, bleach_res)
            except Cancelled:
                raise
            except (OSError, ValueError, KeyError) as exc:
                results_by_index[idx] = EntryResult(
                    entry=clean_entry,
                    status="excluded",
                    error=str(exc),
                    file_size=fsize,
                    file_mtime_ns=fmtime,
                )

    entry_results = [results_by_index[i] for i in range(len(entries))]

    included_entries = [er for er in entry_results if er.status == "included"]
    if not included_entries:
        reasons = "; ".join(f"{er.entry.path.name}: {er.error}" for er in entry_results if er.status == "excluded")
        raise ValueError(f"No valid infusion recordings could be analyzed. {reasons}".strip())

    # 1. Group by (mouse, drug) -> hierarchical mouse-level trace
    grouped: dict[tuple[str, str], list[EntryResult]] = {}
    for er in included_entries:
        grouped.setdefault((er.entry.mouse, er.entry.drug), []).append(er)

    mouse_drug_traces: dict[tuple[str, str], MouseDrugTrace] = {}
    for (mouse, drug), grp_entries in grouped.items():
        mouse_drug_traces[(mouse, drug)] = _combine_mouse_entries(mouse, drug, grp_entries, params, cancel)

    mice = sorted({m for m, _ in mouse_drug_traces}, key=lambda s: (s.casefold(), s))
    drugs = sorted({d for _, d in mouse_drug_traces}, key=lambda s: (s.casefold(), s))
    drug_colors = assign_drug_colors(drugs, params.reference_drug)

    # 2. Paired within-mouse reference subtraction (Drug - Reference)
    ref_drug = params.reference_drug.strip()
    effective_ref = next((d for d in drugs if d == ref_drug), None)
    if effective_ref is None and ref_drug:
        effective_ref = next((d for d in drugs if d.casefold() == ref_drug.casefold()), None)

    mouse_subtracted_traces: dict[tuple[str, str], MouseDrugTrace] = {}
    if effective_ref is not None:
        for (mouse, drug), trace in mouse_drug_traces.items():
            if drug == effective_ref:
                continue
            ref_trace = mouse_drug_traces.get((mouse, effective_ref))
            if ref_trace is not None and len(ref_trace.time_s) and len(trace.time_s):
                mouse_subtracted_traces[(mouse, drug)] = _subtract_mouse_traces(trace, ref_trace, params)

    # 3. Across-mice summaries per drug (and subtracted per drug)
    drug_summaries: dict[str, DrugGroupSummary] = {}
    for drug in drugs:
        m_map = {m: mouse_drug_traces[(m, drug)] for m in mice if (m, drug) in mouse_drug_traces}
        drug_summaries[drug] = _summarize_drug_group(drug, "", m_map, {}, params, cancel)

    subtracted_summaries: dict[str, DrugGroupSummary] = {}
    global_warnings: list[str] = []
    if ref_drug and effective_ref is None:
        global_warnings.append(f"Reference drug '{ref_drug}' has no valid recordings; subtraction unavailable.")
    elif effective_ref is not None:
        for drug in drugs:
            if drug == effective_ref:
                continue
            sub_map = {m: mouse_subtracted_traces[(m, drug)] for m in mice if (m, drug) in mouse_subtracted_traces}
            excluded_m = {
                m: f"Missing valid '{effective_ref}' reference recording"
                for m in mice
                if (m, drug) in mouse_drug_traces and (m, drug) not in mouse_subtracted_traces
            }
            subtracted_summaries[drug] = _summarize_drug_group(
                drug, effective_ref, sub_map, excluded_m, params, cancel
            )
            if excluded_m:
                names = ", ".join(sorted(excluded_m))
                global_warnings.append(
                    f"{drug} − {effective_ref}: excluded {names} (no valid {effective_ref} sweep for paired subtraction)."
                )

    for er in entry_results:
        if er.status == "excluded":
            global_warnings.append(f"Excluded {er.entry.mouse} · {er.entry.drug} ({er.entry.path.name}): {er.error}")

    for grp in (*drug_summaries.values(), *subtracted_summaries.values()):
        for w in grp.warnings:
            if w not in global_warnings:
                global_warnings.append(w)

    resolved_dark = next((er.dark_baseline for er in included_entries if er.dark_baseline is not None), shared_dark)
    return MultiInfusionResult(
        params=params,
        processing=processing,
        entries=entry_results,
        mice=mice,
        drugs=drugs,
        drug_colors=drug_colors,
        mouse_drug_traces=mouse_drug_traces,
        mouse_subtracted_traces=mouse_subtracted_traces,
        drug_summaries=drug_summaries,
        subtracted_summaries=subtracted_summaries,
        warnings=global_warnings,
        dark_baseline=resolved_dark,
    )


def save_dataset(
    path: Path,
    entries: list[InfusionEntry],
    params: MultiInfusionParameters,
    processing: Parameters,
) -> None:
    """Persist a multi-comparison recording list and settings to a JSON file."""
    path = Path(path)
    payload = {
        "schema_version": 1,
        "parameters": asdict(params),
        "processing": asdict(processing),
        "entries": [
            {
                "entry_id": e.entry_id,
                "path": str(e.path),
                "sweep_name": e.sweep_name,
                "mouse": e.mouse,
                "drug": e.drug,
                "enabled": bool(e.enabled),
            }
            for e in entries
        ],
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp, path)


def load_dataset(path: Path) -> tuple[list[InfusionEntry], MultiInfusionParameters, Parameters, list[str]]:
    """Load a saved multi-comparison dataset JSON, reporting missing H5 files as warnings."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("Unsupported multi-comparison dataset file format.")

    known_params = {f.name for f in fields(MultiInfusionParameters)}
    p_dict = {k: v for k, v in raw.get("parameters", {}).items() if k in known_params}
    params = MultiInfusionParameters(**p_dict)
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
    entries: list[InfusionEntry] = []
    for idx, item in enumerate(raw.get("entries", []), 1):
        h5_path = Path(item["path"])
        if not h5_path.exists():
            warnings.append(f"Missing file skipped: {h5_path}")
            continue
        entries.append(InfusionEntry(
            entry_id=str(item.get("entry_id") or f"entry_{idx}"),
            path=h5_path.resolve(),
            sweep_name=str(item.get("sweep_name") or "sweep_0001"),
            mouse=str(item.get("mouse") or "Mouse1"),
            drug=str(item.get("drug") or "Condition"),
            enabled=bool(item.get("enabled", True)),
        ))
    return entries, params, processing, warnings
