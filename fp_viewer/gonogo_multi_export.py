"""Exports for the isolated multi-session and multi-mouse Go/NoGo comparison."""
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
from .gonogo import GONOGO_CATEGORIES
from .gonogo_multi import ALL_PHASES_KEY, CohortGoNoGoCategorySummary, MultiGoNoGoResult
from .processing import checkpoint, post_filter_description

_SAFE_RE = re.compile(r"[^0-9A-Za-z._-]+")


def _safe_name(text: str) -> str:
    cleaned = _SAFE_RE.sub("_", text.strip()).strip("_")
    return cleaned or "item"


def _set_ylims(axis, arrays: list[np.ndarray]) -> None:
    samples = [arr[np.isfinite(arr)] for arr in arrays if np.any(np.isfinite(arr))]
    if not samples:
        axis.set_ylim(-1.0, 1.0)
        return
    lo = min(float(np.min(a)) for a in samples)
    hi = max(float(np.max(a)) for a in samples)
    pad = max((hi - lo) * 0.14, abs(hi) * 0.01, 0.2)
    axis.set_ylim(lo - pad, hi + pad)


def _write_entry_diagnostics_csv(path: Path, result: MultiGoNoGoResult) -> None:
    header = [
        "entry_id", "mouse", "phase", "enabled", "h5_file", "sweep", "session_folder",
        "status", "fp_channel", "fp_units", "alignment_status", "alignment_rms_ms",
        "n_trials", "hits", "misses", "false_alarms", "correct_rejections", "catch_trials",
        "hit_rate_pct", "false_alarm_rate_pct", "d_prime",
        "reward_deliveries_included", "random_rewards_included", "voluntary_licks_included",
        "spont_status", "spont_a_ref_pct", "spont_n_peaks", "spont_n_top_peaks",
        "warnings", "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for er in result.entries:
            an = er.analysis
            bs = an.behavior_summary if an is not None else {}
            rw = len(an.groups["RewardDelivery"].dff.numbers) if an is not None else 0
            rr = len(an.groups["RandomReward"].dff.numbers) if an is not None else 0
            vol = len(an.groups["VoluntaryLick"].dff.numbers) if an is not None else 0
            writer.writerow([
                er.entry.entry_id,
                er.entry.mouse,
                er.entry.phase,
                int(er.entry.enabled),
                str(er.entry.path),
                er.entry.sweep_name,
                str(er.entry.session_path) if er.entry.session_path else "",
                er.status,
                er.fp_channel or "",
                er.fp_units,
                er.alignment_status,
                f"{er.alignment_rms_ms:.6f}" if er.alignment_rms_ms is not None else "",
                bs.get("n_total", ""),
                bs.get("hits", ""),
                bs.get("misses", ""),
                bs.get("false_alarms", ""),
                bs.get("correct_rejections", ""),
                bs.get("n_catch", ""),
                f"{bs['hit_rate_pct']:.3f}" if bs.get("hit_rate_pct") is not None else "",
                f"{bs['false_alarm_rate_pct']:.3f}" if bs.get("false_alarm_rate_pct") is not None else "",
                f"{bs['d_prime']:.4f}" if bs.get("d_prime") is not None else "",
                rw,
                rr,
                vol,
                an.spont_info.status if (an is not None and an.spont_info is not None) else "",
                f"{an.spont_info.a_ref_pct:.10g}" if (an is not None and an.spont_info is not None and np.isfinite(an.spont_info.a_ref_pct)) else "",
                an.spont_info.n_peaks if (an is not None and an.spont_info is not None) else "",
                an.spont_info.n_top_peaks if (an is not None and an.spont_info is not None) else "",
                " | ".join(er.warnings),
                er.error,
            ])


def _write_cohort_category_csv(path: Path, grp: CohortGoNoGoCategorySummary, smooth_s: float) -> None:
    cols = [
        grp.time_s,
        grp.mean_dff,
        grp.sem_dff,
        grp.n_dff.astype(float),
        grp.mean_z,
        grp.sem_z,
        grp.n_z.astype(float),
        grp.mean_spont if len(grp.mean_spont) == len(grp.time_s) else np.full(len(grp.time_s), np.nan),
        grp.sem_spont if len(grp.sem_spont) == len(grp.time_s) else np.full(len(grp.time_s), np.nan),
        grp.n_spont.astype(float) if len(grp.n_spont) == len(grp.time_s) else np.zeros(len(grp.time_s), dtype=float),
    ]
    header = "relative_time_s,mean_dff_percent,sem_dff_percent,n_dff,mean_z_score,sem_z_score,n_z,mean_spont,sem_spont,n_spont"
    if smooth_s > 0.0 and grp.smoothed_mean_dff is not None:
        cols.extend([
            grp.smoothed_mean_dff,
            grp.smoothed_sem_dff if grp.smoothed_sem_dff is not None else np.full(len(grp.time_s), np.nan),
            grp.smoothed_mean_z if grp.smoothed_mean_z is not None else np.full(len(grp.time_s), np.nan),
            grp.smoothed_sem_z if grp.smoothed_sem_z is not None else np.full(len(grp.time_s), np.nan),
            grp.smoothed_mean_spont if grp.smoothed_mean_spont is not None else np.full(len(grp.time_s), np.nan),
            grp.smoothed_sem_spont if grp.smoothed_sem_spont is not None else np.full(len(grp.time_s), np.nan),
        ])
        header += ",smoothed_mean_dff_percent,smoothed_sem_dff_percent,smoothed_mean_z_score,smoothed_sem_z_score,smoothed_mean_spont,smoothed_sem_spont"
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=header, comments="", fmt="%.10g")


def _write_combined_cohort_csv(path: Path, result: MultiGoNoGoResult, phase_key: str) -> None:
    cols = [result.time_s]
    headers = ["relative_time_s"]
    for cat_key, _, _ in GONOGO_CATEGORIES:
        grp = result.cohort.get((phase_key, cat_key))
        if grp is None:
            continue
        tag = cat_key.lower()
        cols.extend([
            grp.mean_dff,
            grp.sem_dff,
            grp.n_dff.astype(float),
            grp.mean_z,
            grp.sem_z,
            grp.n_z.astype(float),
        ])
        headers.extend([
            f"{tag}_mean_dff_percent",
            f"{tag}_sem_dff_percent",
            f"{tag}_n_dff",
            f"{tag}_mean_z_score",
            f"{tag}_sem_z_score",
            f"{tag}_n_z",
        ])
    np.savetxt(path, np.column_stack(cols), delimiter=",", header=",".join(headers), comments="", fmt="%.10g")


def _plot_across_mice_png(path: Path, result: MultiGoNoGoResult) -> None:
    p = result.params
    metric_label = signal_axis_label(p.signal)
    trace_mode = p.trace_display or "smoothed"

    figure = Figure(figsize=(13.5, 9.0), layout="constrained")
    FigureCanvasAgg(figure)
    gs = figure.add_gridspec(3, 4, height_ratios=[1.35, 1.0, 1.0])
    ax_overlay = figure.add_subplot(gs[0, :])
    ax_overlay.axvline(0.0, color="#526778", ls="--", lw=1.0)
    if p.signal == "spont_peak":
        ax_overlay.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
    ax_overlay.grid(alpha=0.2)
    arrays_ov: list[np.ndarray] = []

    sub_axes = []
    for idx, (key, label, color) in enumerate(GONOGO_CATEGORIES):
        row = 1 + idx // 4
        col = idx % 4
        grp = result.cohort.get((ALL_PHASES_KEY, key))
        ax_sub = figure.add_subplot(gs[row, col], sharex=ax_overlay, sharey=sub_axes[0] if sub_axes else None)
        sub_axes.append(ax_sub)
        ax_sub.axvline(0.0, color="#526778", ls="--", lw=0.9)
        if p.signal == "spont_peak":
            ax_sub.axhline(1.0, color="#c43e52", ls=":", lw=0.8)
        ax_sub.grid(alpha=0.2)
        n_m = grp.n_mice(p.signal) if grp is not None else 0
        if grp is not None and n_m > 0:
            mean, sem = grp.display_mean_sem(p.signal)
            sm_mean, sm_sem = grp.smoothed_mean_sem(p.signal)
            use_sm = (sm_mean is not None) and (trace_mode != "raw")
            p_mean, p_sem = (sm_mean, sm_sem) if use_sm else (mean, sem)
            if p.show_individual_mice:
                for tr in grp.mouse_traces.values():
                    if p.signal == "z" and tr.z_status != "included":
                        continue
                    if p.signal == "spont_peak" and tr.spont_status != "included":
                        continue
                    tr_sm = tr.smoothed_display(p.signal)
                    vals = tr_sm if (use_sm and tr_sm is not None) else tr.display_values(p.signal)
                    ax_sub.plot(tr.time_s, vals, lw=0.65, color=color, alpha=0.35)
                    arrays_ov.append(vals)
            if use_sm and trace_mode == "both":
                ax_overlay.plot(grp.time_s, mean, lw=0.65, color=color, alpha=0.30)
                ax_sub.plot(grp.time_s, mean, lw=0.65, color=color, alpha=0.30)
            if n_m > 1 and p_sem is not None:
                valid = np.isfinite(p_mean) & np.isfinite(p_sem)
                if np.any(valid):
                    lo, hi = p_mean - p_sem, p_mean + p_sem
                    ax_overlay.fill_between(grp.time_s, lo, hi, where=valid, color=color, alpha=0.18, linewidth=0)
                    ax_sub.fill_between(grp.time_s, lo, hi, where=valid, color=color, alpha=0.22, linewidth=0)
                    arrays_ov.extend([lo, hi])
            ax_overlay.plot(grp.time_s, p_mean, lw=1.8, color=color, label=f"{label} (n={n_m})")
            ax_sub.plot(grp.time_s, p_mean, lw=1.7, color=color)
            arrays_ov.append(p_mean)
        else:
            ax_sub.text(0.5, 0.5, "n = 0", ha="center", va="center", transform=ax_sub.transAxes, fontsize=8.5)
        ax_sub.set_title(f"{label} (n={n_m})", fontsize=9)
        if row == 2 or (row == 1 and col == 3):
            ax_sub.set_xlabel("Time (s)", fontsize=8.5)
        if col == 0:
            ax_sub.set_ylabel(metric_label)
        else:
            ax_sub.tick_params(labelleft=False)

    ax_overlay.set_xlim(-p.pre_s, p.post_s)
    ax_overlay.set_ylabel(metric_label)
    ax_overlay.set_title(f"Across-Mice Overlay ({len(result.mice)} mouse/mice · Mean ± SEM)")
    if ax_overlay.get_legend_handles_labels()[0]:
        ax_overlay.legend(loc="upper right", ncol=4, fontsize=8.5)
    _set_ylims(ax_overlay, arrays_ov)
    if sub_axes:
        _set_ylims(sub_axes[0], arrays_ov)

    dark_suffix = (
        f" · Dark env {result.dark_baseline.short_summary()}"
        if result.dark_baseline is not None
        else ""
    )
    pf_desc = post_filter_description(result.processing)
    pf_suffix = f" · {pf_desc}" if pf_desc else ""
    figure.suptitle(
        f"Go/NoGo Multi-Mouse Comparison · {p.fp_color.capitalize()} FP ({metric_label}){pf_suffix}{dark_suffix} · "
        f"Trials: tone · Reward: Harp TTL + piezo ≥ {p.lick_threshold_v:g} V · Random: 1st lick post-manual",
        fontsize=10.5,
    )
    figure.savefig(path, dpi=150)
    figure.clear()


def _plot_within_mice_png(path: Path, result: MultiGoNoGoResult) -> None:
    mice = result.mice
    if not mice:
        return
    p = result.params
    n_mice = len(mice)
    figure = Figure(figsize=(12, max(4.0, 2.7 * n_mice + 1.0)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(n_mice, 1, sharex=True)
    if n_mice == 1:
        axes = [axes]
    metric_label = signal_axis_label(p.signal)
    trace_mode = p.trace_display or "smoothed"

    for ax, mouse in zip(axes, mice):
        arrays: list[np.ndarray] = []
        for cat_key, label, color in GONOGO_CATEGORIES:
            tr = result.within_mouse.get((mouse, ALL_PHASES_KEY, cat_key))
            if tr is None or tr.session_count == 0:
                continue
            raw_vals = tr.display_values(p.signal)
            sm_vals = tr.smoothed_display(p.signal)
            if sm_vals is not None and trace_mode == "both":
                ax.plot(tr.time_s, raw_vals, lw=0.55, color=color, alpha=0.30)
                ax.plot(tr.time_s, sm_vals, lw=1.7, color=color, label=f"{label} ({tr.total_events})")
                arrays.extend([raw_vals, sm_vals])
            elif sm_vals is not None and trace_mode == "smoothed":
                ax.plot(tr.time_s, sm_vals, lw=1.7, color=color, label=f"{label} ({tr.total_events})")
                arrays.append(sm_vals)
            else:
                ax.plot(tr.time_s, raw_vals, lw=1.2, color=color, label=f"{label} ({tr.total_events})")
                arrays.append(raw_vals)
        ax.axvline(0.0, color="#526778", ls="--", lw=1.0)
        if p.signal == "spont_peak":
            ax.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
        ax.grid(alpha=0.18)
        ax.set_ylabel(metric_label)
        ax.set_title(f"Mouse {mouse}", fontsize=10)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right", ncol=4, fontsize=8.5)
        _set_ylims(ax, arrays)
    axes[-1].set_xlim(-p.pre_s, p.post_s)
    axes[-1].set_xlabel("Time from event onset (s)")
    pf_desc = post_filter_description(result.processing)
    pf_suffix = f" · {pf_desc}" if pf_desc else ""
    figure.suptitle(f"Within-Mouse Go/NoGo Comparison · {p.fp_color.capitalize()} FP ({metric_label}){pf_suffix}", fontsize=11)
    figure.savefig(path, dpi=150)
    figure.clear()


def export_gonogo_multi(
    destination: Path,
    result: MultiGoNoGoResult,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> Path:
    """Export cohort & per-mouse Go/NoGo multi-comparison CSVs, PNGs, and metadata.json."""
    checkpoint(cancel)
    destination = Path(destination).resolve()
    folder = destination / f"gonogo_multi_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    marker = folder / "INCOMPLETE.txt"
    marker.write_text(
        "Export did not finish. Completed exports contain metadata.json and no INCOMPLETE marker.\n",
        encoding="utf-8",
    )

    progress("Exporting Go/NoGo entry diagnostics…")
    _write_entry_diagnostics_csv(folder / "entry_diagnostics.csv", result)
    checkpoint(cancel)

    progress("Exporting Go/NoGo cohort summaries…")
    _write_combined_cohort_csv(folder / "cohort_all_categories.csv", result, ALL_PHASES_KEY)
    for cat_key, _, _ in GONOGO_CATEGORIES:
        grp = result.cohort.get((ALL_PHASES_KEY, cat_key))
        if grp is not None:
            _write_cohort_category_csv(folder / f"cohort_{cat_key.lower()}.csv", grp, result.params.smooth_s)

    progress("Exporting within-mouse Go/NoGo traces…")
    within_dir = folder / "within_mouse"
    within_dir.mkdir(exist_ok=True)
    for (mouse, phase_key, cat_key), tr in result.within_mouse.items():
        if phase_key != ALL_PHASES_KEY or tr.session_count == 0:
            continue
        checkpoint(cancel)
        sm_dff = tr.smoothed_dff if tr.smoothed_dff is not None else np.full(len(tr.time_s), np.nan)
        sm_z = tr.smoothed_z if tr.smoothed_z is not None else np.full(len(tr.time_s), np.nan)
        sp = tr.spont if len(tr.spont) == len(tr.time_s) else np.full(len(tr.time_s), np.nan)
        sm_sp = tr.smoothed_spont if tr.smoothed_spont is not None else np.full(len(tr.time_s), np.nan)
        np.savetxt(
            within_dir / f"{_safe_name(mouse)}__{cat_key.lower()}.csv",
            np.column_stack((tr.time_s, tr.dff, tr.z_score, sm_dff, sm_z, sp, sm_sp)),
            delimiter=",",
            header="relative_time_s,dff_percent,z_score,smoothed_dff_percent,smoothed_z_score,spont_norm,smoothed_spont_norm",
            comments="",
            fmt="%.10g",
        )

    progress("Rendering Go/NoGo summary plots…")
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
