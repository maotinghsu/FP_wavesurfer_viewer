"""Exports for the isolated multi-drug and multi-mouse infusion comparison."""
from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Callable

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

from . import __version__
from .epochs import signal_axis_label
from .infusion_bleach import BLEACH_MODEL_LABELS, _interp_masked
from .infusion_multi import (
    DrugGroupSummary,
    MouseDrugTrace,
    MultiInfusionResult,
    _build_grid_from_traces,
)
from .processing import checkpoint, post_filter_description

_SAFE_RE = re.compile(r"[^0-9A-Za-z._-]+")


def _safe_name(text: str) -> str:
    cleaned = _SAFE_RE.sub("_", text.strip()).strip("_")
    return cleaned or "item"


def _set_ylims(axis, arrays: list[np.ndarray | tuple[np.ndarray, np.ndarray]]) -> None:
    samples = []
    for item in arrays:
        if isinstance(item, tuple):
            arr, mask = item
            valid = arr[mask & np.isfinite(arr)] if len(mask) == len(arr) else arr[np.isfinite(arr)]
        else:
            arr = item
            valid = arr[np.isfinite(arr)]
        if len(valid):
            samples.append(valid)
    if not samples:
        for item in arrays:
            arr = item[0] if isinstance(item, tuple) else item
            valid = arr[np.isfinite(arr)]
            if len(valid):
                samples.append(valid)
    if not samples:
        axis.set_ylim(-1.0, 1.0)
        return
    lo = min(float(np.min(a)) for a in samples)
    hi = max(float(np.max(a)) for a in samples)
    pad = max((hi - lo) * 0.12, abs(hi) * 0.001, 1e-6)
    axis.set_ylim(lo - pad, hi + pad)


def _write_entry_diagnostics_csv(path: Path, result: MultiInfusionResult) -> None:
    is_ttl = result.processing.processing_mode == "interleaved_ttl"
    header = [
        "entry_id", "mouse", "drug", "enabled", "file", "sweep", "status",
        "fp_channel", "fp_units", "first_infusion_s", "fit_start_s", "fit_end_s",
        "fit_rmse", "fit_r2", "control_detrended", "control_source", "control_scaling", "control_align",
        "control_scale", "control_offset",
        "A1", "tau1_s", "A2", "tau2_s", "C",
        "intercept", "slope_per_s", "mean", "n_events",
        "spont_status", "spont_a_ref_pct", "spont_n_peaks", "spont_n_top_peaks",
        *(("ttl_pulse_rate_hz", "ttl_dark_mean", "ttl_dark_cycle_sd", "ttl_dark_sample_sd") if is_ttl else ()),
        "warnings", "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for er in result.entries:
            b = er.bleach
            fp = b.fit_params if b is not None else {}
            n_events = len(er.epoch_condition.dff.numbers) if er.epoch_condition is not None else (1 if er.status == "included" else 0)
            ttl_cols: tuple = ()
            if is_ttl:
                ti = er.ttl_info
                ttl_cols = (
                    f"{ti.median_pulse_rate_hz:.6f}" if ti is not None and np.isfinite(ti.median_pulse_rate_hz) else "",
                    f"{ti.dark_mean:.10g}" if ti is not None and np.isfinite(ti.dark_mean) else "",
                    f"{ti.dark_cycle_sd:.10g}" if ti is not None and np.isfinite(ti.dark_cycle_sd) else "",
                    f"{ti.dark_sample_sd:.10g}" if ti is not None and np.isfinite(ti.dark_sample_sd) else "",
                )
            writer.writerow([
                er.entry.entry_id,
                er.entry.mouse,
                er.entry.drug,
                int(er.entry.enabled),
                str(er.entry.path),
                er.entry.sweep_name,
                er.status,
                er.fp_channel or "",
                er.fp_units,
                f"{er.first_infusion_s:.6f}" if er.first_infusion_s is not None else "",
                f"{b.fit_start_s:.6f}" if b is not None else "",
                f"{b.fit_end_s:.6f}" if b is not None else "",
                f"{b.fit_rmse:.10g}" if b is not None and np.isfinite(b.fit_rmse) else "",
                f"{b.fit_r2:.6f}" if b is not None and np.isfinite(b.fit_r2) else "",
                int(b.control_detrended) if b is not None else "",
                b.control_source if b is not None else "",
                b.control_scaling if b is not None else "",
                b.control_align if b is not None else "",
                f"{b.control_scale:.10g}" if (b is not None and b.control_scale is not None and np.isfinite(b.control_scale)) else "",
                f"{b.control_offset:.10g}" if (b is not None and b.control_offset is not None and np.isfinite(b.control_offset)) else "",
                fp.get("A1", ""),
                fp.get("tau1_s", ""),
                fp.get("A2", ""),
                fp.get("tau2_s", ""),
                fp.get("C", ""),
                fp.get("intercept", ""),
                fp.get("slope_per_s", ""),
                fp.get("mean", ""),
                n_events,
                er.spont_status,
                f"{er.spont_info.a_ref_pct:.10g}" if (er.spont_info is not None and np.isfinite(er.spont_info.a_ref_pct)) else "",
                er.spont_info.n_peaks if er.spont_info is not None else "",
                er.spont_info.n_top_peaks if er.spont_info is not None else "",
                *ttl_cols,
                " | ".join(er.warnings),
                er.error,
            ])


def _write_mouse_trace_csv(
    path: Path,
    trace: MouseDrugTrace,
    single_bleach_entries: dict[str, MouseDrugTrace] | None = None,
    bleach_obj=None,
) -> None:
    cols = [
        trace.time_s,
        trace.dff,
        trace.z_score,
        trace.smoothed_dff if trace.smoothed_dff is not None else np.full(len(trace.time_s), np.nan),
        trace.smoothed_z if trace.smoothed_z is not None else np.full(len(trace.time_s), np.nan),
        trace.filter_edge.astype(int),
        trace.spont_norm if len(trace.spont_norm) == len(trace.time_s) else np.full(len(trace.time_s), np.nan),
        trace.smoothed_spont if trace.smoothed_spont is not None else np.full(len(trace.time_s), np.nan),
    ]
    header = "time_from_infusion_s,dff_percent,z_score,smoothed_dff_percent,smoothed_z_score,filter_edge,spont_norm,smoothed_spont_norm"
    if bleach_obj is not None and len(bleach_obj.time_s) == len(trace.time_s):
        cols.extend([bleach_obj.envelope, bleach_obj.predicted_f0])
        header += ",envelope,predicted_f0"
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=header, comments="", fmt="%.10g")


def _write_group_csv(path: Path, group: DrugGroupSummary, smooth_s: float) -> None:
    cols = [
        group.time_s,
        group.mean_dff,
        group.sem_dff,
        group.n_dff.astype(float),
        group.mean_z,
        group.sem_z,
        group.n_z.astype(float),
        group.mean_spont if len(group.mean_spont) == len(group.time_s) else np.full(len(group.time_s), np.nan),
        group.sem_spont if len(group.sem_spont) == len(group.time_s) else np.full(len(group.time_s), np.nan),
        group.n_spont.astype(float) if len(group.n_spont) == len(group.time_s) else np.zeros(len(group.time_s), dtype=float),
    ]
    header = "time_from_infusion_s,mean_dff_percent,sem_dff_percent,n_dff,mean_z_score,sem_z_score,n_z,mean_spont,sem_spont,n_spont"
    if smooth_s > 0.0 and group.smoothed_mean_dff is not None:
        cols.extend([
            group.smoothed_mean_dff,
            group.smoothed_sem_dff if group.smoothed_sem_dff is not None else np.full(len(group.time_s), np.nan),
            group.smoothed_mean_z if group.smoothed_mean_z is not None else np.full(len(group.time_s), np.nan),
            group.smoothed_sem_z if group.smoothed_sem_z is not None else np.full(len(group.time_s), np.nan),
            group.smoothed_mean_spont if group.smoothed_mean_spont is not None else np.full(len(group.time_s), np.nan),
            group.smoothed_sem_spont if group.smoothed_sem_spont is not None else np.full(len(group.time_s), np.nan),
        ])
        header += ",smoothed_mean_dff_percent,smoothed_sem_dff_percent,smoothed_mean_z_score,smoothed_sem_z_score,smoothed_mean_spont,smoothed_sem_spont"
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=header, comments="", fmt="%.10g")


def _write_combined_cohort_csv(
    path: Path,
    groups: dict[str, DrugGroupSummary],
    result: MultiInfusionResult,
) -> None:
    valid = [g for g in groups.values() if len(g.time_s)]
    if not valid:
        path.write_text("time_from_infusion_s\n", encoding="utf-8")
        return
    p = result.params
    grid, _, _ = _build_grid_from_traces(
        [(g.time_s, g.output_hz) for g in valid],
        p.grid_mode,
        p.window_pre_s,
        p.window_post_s,
        p.analysis_mode,
        p.epoch_pre_s,
        p.epoch_post_s,
    )
    if not len(grid):
        path.write_text("time_from_infusion_s\n", encoding="utf-8")
        return

    cols = [grid]
    headers = ["time_from_infusion_s"]
    for drug, grp in groups.items():
        if not len(grp.time_s):
            continue
        tag = _safe_name(drug)
        cols.extend([
            _interp_masked(grid, grp.time_s, grp.mean_dff),
            _interp_masked(grid, grp.time_s, grp.sem_dff),
            np.rint(_interp_masked(grid, grp.time_s, grp.n_dff.astype(float))),
            _interp_masked(grid, grp.time_s, grp.mean_z),
            _interp_masked(grid, grp.time_s, grp.sem_z),
            np.rint(_interp_masked(grid, grp.time_s, grp.n_z.astype(float))),
        ])
        headers.extend([
            f"{tag}_mean_dff_percent",
            f"{tag}_sem_dff_percent",
            f"{tag}_n_dff",
            f"{tag}_mean_z_score",
            f"{tag}_sem_z_score",
            f"{tag}_n_z",
        ])
        if p.smooth_s > 0.0 and grp.smoothed_mean_dff is not None:
            cols.extend([
                _interp_masked(grid, grp.time_s, grp.smoothed_mean_dff),
                _interp_masked(grid, grp.time_s, grp.smoothed_sem_dff) if grp.smoothed_sem_dff is not None else np.full(len(grid), np.nan),
                _interp_masked(grid, grp.time_s, grp.smoothed_mean_z) if grp.smoothed_mean_z is not None else np.full(len(grid), np.nan),
                _interp_masked(grid, grp.time_s, grp.smoothed_sem_z) if grp.smoothed_sem_z is not None else np.full(len(grid), np.nan),
            ])
            headers.extend([
                f"{tag}_smoothed_mean_dff_percent",
                f"{tag}_smoothed_sem_dff_percent",
                f"{tag}_smoothed_mean_z_score",
                f"{tag}_smoothed_sem_z_score",
            ])
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=",".join(headers), comments="", fmt="%.10g")


def _plot_across_mice_png(path: Path, result: MultiInfusionResult) -> None:
    p = result.params
    has_sub = bool(result.subtracted_summaries) and any(len(g.time_s) for g in result.subtracted_summaries.values())
    figure = Figure(figsize=(12, 8.5 if has_sub else 5.2), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2 if has_sub else 1, 1, sharex=True)
    if not has_sub:
        axes = [axes]
    metric_label = signal_axis_label(p.signal)

    def _draw_panel(ax, groups: dict[str, DrugGroupSummary], title: str) -> None:
        arrays: list[np.ndarray | tuple[np.ndarray, np.ndarray]] = []
        trace_mode = p.trace_display or "smoothed"
        for drug in result.drugs:
            grp = groups.get(drug)
            if grp is None or not len(grp.time_s):
                continue
            color = result.drug_colors.get(drug, "#1c7585")
            mean, sem = grp.display_mean_sem(p.signal)
            sm_mean, sm_sem = grp.smoothed_mean_sem(p.signal)
            use_smoothed = (sm_mean is not None) and (trace_mode != "raw")
            plot_mean, plot_sem = (sm_mean, sm_sem) if use_smoothed else (mean, sem)
            grp_int = ~grp.filter_edge
            if p.show_individual_mice:
                for tr in grp.mouse_traces.values():
                    tr_sm = tr.smoothed_display(p.signal)
                    vals = tr_sm if (use_smoothed and tr_sm is not None) else tr.display_values(p.signal)
                    ax.plot(tr.time_s, vals, lw=0.65, color=color, alpha=0.35)
                    arrays.append((vals, ~tr.filter_edge))
            if use_smoothed and trace_mode == "both":
                ax.plot(grp.time_s, mean, lw=0.65, color=color, alpha=0.32)
                arrays.append((mean, grp_int))
            valid_sem = np.isfinite(plot_mean) & np.isfinite(plot_sem)
            if np.any(valid_sem):
                lo, hi = plot_mean - plot_sem, plot_mean + plot_sem
                ax.fill_between(grp.time_s, lo, hi, where=valid_sem, color=color, alpha=0.20, linewidth=0)
                arrays.extend([(lo, grp_int), (hi, grp_int)])
            suffix = f" − {grp.reference_drug}" if grp.reference_drug else ""
            label = f"{drug}{suffix} (n={len(grp.mice)}, {p.smooth_s:g}s)" if use_smoothed else f"{drug}{suffix} (n={len(grp.mice)})"
            ax.plot(grp.time_s, plot_mean, lw=1.8, color=color, label=label)
            arrays.append((plot_mean, grp_int))
        ax.axhline(0.0, color="#777777", ls="--", lw=0.9)
        if p.signal == "spont_peak":
            ax.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
        ax.axvline(0.0, color="#d17a20", ls="--", lw=1.1)
        ax.grid(alpha=0.18)
        ax.set_ylabel(metric_label)
        ax.set_title(title, fontsize=10.5)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right", ncol=2)
        _set_ylims(ax, arrays)

    ctrl_suffix = ", constrained affine" if p.control_scaling == "affine" else ""
    align_suffix = ", t=0 align" if p.control_align == "sweep" else ", 1st-inf align"
    model_text = (
        f"Control double-exp ({p.reference_drug}{ctrl_suffix}{align_suffix})"
        if (p.analysis_mode == "bleach" and p.detrend_with_control)
        else BLEACH_MODEL_LABELS[p.model]
    )
    dark_suffix = (
        f" · Dark env {result.dark_baseline.short_summary()}"
        if result.dark_baseline is not None
        else ""
    )
    pf_desc = post_filter_description(result.processing)
    pf_suffix = f" · {pf_desc}" if pf_desc else ""
    _draw_panel(
        axes[0],
        result.drug_summaries,
        f"Across-Mice Drug Comparison · {p.fp_color.capitalize()} FP · {model_text}{pf_suffix}{dark_suffix}",
    )
    if has_sub:
        _draw_panel(
            axes[1],
            result.subtracted_summaries,
            f"Paired Within-Mouse Difference (Drug − {p.reference_drug})",
        )
    axes[-1].set_xlabel("Time from infusion onset (s)")
    figure.savefig(path, dpi=150)
    figure.clear()


def _plot_within_mice_png(path: Path, result: MultiInfusionResult) -> None:
    p = result.params
    mice = result.mice
    if not mice:
        return
    n_mice = len(mice)
    figure = Figure(figsize=(12, max(4.0, 2.7 * n_mice + 1.0)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(n_mice, 1, sharex=True)
    if n_mice == 1:
        axes = [axes]
    metric_label = signal_axis_label(p.signal)
    trace_mode = p.trace_display or "smoothed"
    for ax, mouse in zip(axes, mice):
        arrays: list[np.ndarray | tuple[np.ndarray, np.ndarray]] = []
        for drug in result.drugs:
            tr = result.mouse_drug_traces.get((mouse, drug))
            if tr is None or not len(tr.time_s):
                continue
            color = result.drug_colors.get(drug, "#1c7585")
            raw_vals = tr.display_values(p.signal)
            sm_vals = tr.smoothed_display(p.signal)
            interior = ~tr.filter_edge
            if sm_vals is not None and trace_mode == "both":
                ax.plot(tr.time_s, raw_vals, lw=0.55, color=color, alpha=0.30)
                ax.plot(tr.time_s, sm_vals, lw=1.7, color=color, label=f"{drug} ({p.smooth_s:g} s)")
                arrays.extend([(raw_vals, interior), (sm_vals, interior)])
            elif sm_vals is not None and trace_mode == "smoothed":
                ax.plot(tr.time_s, sm_vals, lw=1.7, color=color, label=f"{drug} ({p.smooth_s:g} s)")
                arrays.append((sm_vals, interior))
            else:
                ax.plot(tr.time_s, raw_vals, lw=1.1, color=color, label=drug)
                arrays.append((raw_vals, interior))
        ax.axhline(0.0, color="#777777", ls="--", lw=0.8)
        if p.signal == "spont_peak":
            ax.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
        ax.axvline(0.0, color="#d17a20", ls="--", lw=1.0)
        ax.grid(alpha=0.18)
        ax.set_ylabel(metric_label)
        ax.set_title(f"Mouse {mouse}", fontsize=10)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right", ncol=3)
        _set_ylims(ax, arrays)
    axes[-1].set_xlabel("Time from infusion onset (s)")
    ctrl_suffix = ", constrained affine" if p.control_scaling == "affine" else ""
    align_suffix = ", t=0 align" if p.control_align == "sweep" else ", 1st-inf align"
    model_text = (
        f"Control double-exp ({p.reference_drug}{ctrl_suffix}{align_suffix})"
        if (p.analysis_mode == "bleach" and p.detrend_with_control)
        else BLEACH_MODEL_LABELS[p.model]
    )
    pf_desc = post_filter_description(result.processing)
    pf_suffix = f" · {pf_desc}" if pf_desc else ""
    figure.suptitle(
        f"Within-Mouse Multi-Drug Infusion Comparison · {p.fp_color.capitalize()} FP · {model_text}{pf_suffix}",
        fontsize=11,
    )
    figure.savefig(path, dpi=150)
    figure.clear()


def export_infusion_multi(
    destination: Path,
    result: MultiInfusionResult,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> Path:
    """Export cohort & per-mouse infusion multi-comparison CSVs, PNGs, and metadata.json."""
    checkpoint(cancel)
    destination = Path(destination).resolve()
    folder = destination / f"infusion_multi_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    marker = folder / "INCOMPLETE.txt"
    marker.write_text(
        "Export did not finish. Completed exports contain metadata.json and no INCOMPLETE marker.\n",
        encoding="utf-8",
    )

    progress("Exporting entry diagnostics…")
    _write_entry_diagnostics_csv(folder / "entry_fit_diagnostics.csv", result)
    checkpoint(cancel)

    progress("Exporting cohort summaries…")
    _write_combined_cohort_csv(folder / "cohort_drug_summary.csv", result.drug_summaries, result)
    for drug, grp in result.drug_summaries.items():
        if len(grp.time_s):
            _write_group_csv(folder / f"cohort_{_safe_name(drug)}.csv", grp, result.params.smooth_s)

    if result.subtracted_summaries:
        _write_combined_cohort_csv(
            folder / "cohort_drug_subtracted_summary.csv",
            result.subtracted_summaries,
            result,
        )
        for drug, grp in result.subtracted_summaries.items():
            if len(grp.time_s):
                _write_group_csv(
                    folder / f"cohort_subtracted_{_safe_name(drug)}.csv",
                    grp,
                    result.params.smooth_s,
                )
    checkpoint(cancel)

    progress("Exporting mouse traces…")
    mouse_dir = folder / "mouse_traces"
    mouse_dir.mkdir(exist_ok=True)
    entry_lookup = {er.entry.entry_id: er for er in result.entries}
    for (mouse, drug), trace in result.mouse_drug_traces.items():
        checkpoint(cancel)
        bleach_obj = None
        if len(trace.entry_ids) == 1:
            bleach_obj = entry_lookup[trace.entry_ids[0]].bleach
        _write_mouse_trace_csv(
            mouse_dir / f"{_safe_name(mouse)}__{_safe_name(drug)}.csv",
            trace,
            bleach_obj=bleach_obj,
        )
    if result.mouse_subtracted_traces:
        sub_dir = folder / "mouse_subtracted_traces"
        sub_dir.mkdir(exist_ok=True)
        for (mouse, drug), trace in result.mouse_subtracted_traces.items():
            checkpoint(cancel)
            _write_mouse_trace_csv(
                sub_dir / f"{_safe_name(mouse)}__{_safe_name(drug)}_minus_{_safe_name(result.params.reference_drug)}.csv",
                trace,
            )

    progress("Rendering summary plots…")
    _plot_across_mice_png(folder / "summary_across_mice.png", result)
    checkpoint(cancel)
    _plot_within_mice_png(folder / "summary_within_mice.png", result)
    checkpoint(cancel)

    metadata = {
        "viewer_version": __version__,
        "created_at": datetime.now().astimezone().isoformat(),
        **result.metadata(),
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    marker.unlink()
    return folder
