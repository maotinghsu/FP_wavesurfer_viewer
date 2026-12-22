"""Explicit exports with provenance; never write inside a source session."""
from __future__ import annotations

import json
import csv
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from . import __version__
from .data import RawRecording, SessionData, piezo_samples
from .epochs import BASELINE_METHOD, BASELINE_MODES, DFF_FORMULA, FIT_FIELDS, Z_FIELDS, signal_axis_label
from .gonogo import GONOGO_CATEGORIES, GoNoGoAnalysis
from .infusions import (
    CONDITIONS,
    INFUSION_BASELINE_MODES,
    SWEEP_MULTI_INFUSION_PALETTE,
    InfusionComparison,
    SweepMultiInfusionAnalysis,
    evaluate_infusion_f0,
)
from .infusion_bleach import BLEACH_MODEL_LABELS, InfusionBleachAnalysis, InfusionBleachComparison
from .licks import LICK_GROUPS, LickAnalysis
from .processing import Processed, Parameters, checkpoint
from .sync import Alignment
from .rewards import RewardAnalysis
from .tones import TONE_DURATION_S, TONE_GROUPS, ToneAnalysis


def sample_piezo(result: Processed, session: SessionData, alignment: Alignment,
                 raw: RawRecording | None = None) -> np.ndarray:
    times, voltage = (piezo_samples(raw, session, alignment) if raw is not None else
                      (alignment.to_ws(session.piezo_time), session.piezo_voltage) if alignment.usable else ([], []))
    if not len(times):
        return np.full(len(result.time_s), np.nan)
    interpolated = np.interp(result.time_s, times, voltage, left=np.nan, right=np.nan)
    # Do not draw a continuous measurement through gaps in the Harp trace.
    if len(times) > 1:
        typical = np.median(np.diff(times))
        for start in np.flatnonzero(np.diff(times) > max(.01, 5 * typical)):
            interpolated[(result.time_s > times[start]) & (result.time_s < times[start + 1])] = np.nan
    return interpolated


def export_result(destination: Path, raw: RawRecording, session: SessionData,
                  result: Processed | None, params: Parameters, alignment: Alignment,
                  cancel=None, progress=lambda _: None, reward: RewardAnalysis | None = None,
                  lick: LickAnalysis | None = None, green: Processed | None = None,
                  infusion: InfusionComparison | None = None, tone: ToneAnalysis | None = None,
                  infusion_bleach: InfusionBleachAnalysis | None = None,
                  infusion_bleach_comparison: InfusionBleachComparison | None = None,
                  gonogo: GoNoGoAnalysis | None = None,
                  multi_infusion: SweepMultiInfusionAnalysis | None = None) -> Path:
    checkpoint(cancel)
    primary = result if result is not None else green
    if primary is None:
        raise ValueError("Cannot export without at least one processed FP channel.")
    destination = Path(destination).resolve()
    name = f"{raw.recording.path.stem}_{raw.sweep.name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder = destination / name
    folder.mkdir(parents=True, exist_ok=False)
    # A marker makes interrupted exports visibly incomplete.
    marker = folder / "INCOMPLETE.txt"
    marker.write_text("Export did not finish. Completed exports contain metadata.json and no INCOMPLETE marker.\n", encoding="utf-8")
    if result is not None:
        progress("Exporting processed samples…")
        export_envelope(folder, raw, session, result, alignment, raw.channel_unit("red"), "red", cancel)
    if green is not None:
        progress("Exporting green FP…")
        export_envelope(folder, raw, session, green, alignment, raw.channel_unit("green"), "green", cancel)
    if reward is not None:
        progress("Exporting reward average and first-lick analysis…")
        export_rewards(folder, reward, cancel)
    if lick is not None:
        progress("Exporting lick-aligned FP…")
        export_licks(folder, lick, cancel)
    if infusion is not None:
        progress("Exporting infusion comparison…")
        export_infusions(folder, infusion, cancel)
    if tone is not None:
        progress("Exporting tone-aligned FP by sound ID…")
        export_tones(folder, tone, cancel)
    if infusion_bleach is not None:
        progress("Exporting infusion bleaching fit…")
        export_infusion_bleach(folder, raw, infusion_bleach, cancel)
    if infusion_bleach_comparison is not None:
        progress("Exporting infusion bleaching comparison…")
        export_infusion_bleach_comparison(folder, infusion_bleach_comparison, cancel)
    if gonogo is not None:
        progress("Exporting Go/NoGo behavioral FP analysis…")
        export_gonogo(folder, gonogo, cancel)
    if multi_infusion is not None:
        progress("Exporting multiple infusion analysis…")
        export_sweep_multi_infusions(folder, multi_infusion, cancel)
    checkpoint(cancel)

    def _channel_meta(color: str, proc: Processed | None, csv_file: str) -> dict | None:
        if proc is None:
            return None
        pos = params.green_channel if color == "green" else params.fp_channel
        item = {
            "channel": pos,
            "mode": params.processing_mode,
            "units": raw.channel_unit(color),
            "csv": csv_file,
        }
        if proc.ttl_info is not None:
            item["ttl_source"] = proc.ttl_info.timing_source
            item["ttl_channel"] = (
                proc.ttl_info.ttl_channel if proc.ttl_info.timing_source == "external_ttl" else None
            )
            item["ttl_diagnostics"] = proc.ttl_info.metadata()
        else:
            item["carrier_hz"] = params.green_carrier_hz if color == "green" else params.carrier_hz
        item["sweep_bleach"] = proc.sweep_bleach.metadata() if proc.sweep_bleach is not None else None
        item["dark_baseline"] = proc.dark_baseline.metadata() if proc.dark_baseline is not None else None
        item["post_filter"] = proc.post_filter.metadata() if proc.post_filter is not None else None
        return item

    metadata = {
        "viewer_version": __version__, "created_at": datetime.now().astimezone().isoformat(),
        "source_h5": str(raw.recording.path), "source_session": str(session.path) if session.path else None,
        "sweep": raw.sweep.name, "sweep_timestamp_in_run_s": raw.sweep.timestamp,
        "time_origin": "First recorded sample of selected WaveSurfer sweep = 0 seconds",
        "processing_mode": params.processing_mode,
        "acquisition_rate_hz": raw.recording.fs, "actual_output_rate_hz": primary.output_hz,
        "duration_s": raw.duration, "parameters": asdict(params),
        "fp_units": raw.unit, "channel_names": raw.recording.names,
        "fp_channels": {
            "red": _channel_meta("red", result, "processed.csv"),
            "green": _channel_meta("green", green, "processed_green.csv"),
        },
        "piezo_source": (f"WaveSurfer header channel {params.piezo_channel}; scaled to volts; native acquisition clock"
                         if raw.piezo_voltage is not None else "Harp PiezoTrace.csv; mapped session clock"),
        "channel_positions": "One-based WaveSurfer header positions, not NI terminal numbers",
        "alignment": alignment.metadata(), "alignment_rises_s": raw.alignment_rises.tolist(),
        "syringe_intervals_s": raw.syringe_intervals.tolist(),
        "warnings": raw.warnings + session.warnings,
        "filter_edge_margin_s": primary.edge_margin_s,
        "event_baseline_method": BASELINE_METHOD,
        "event_dff_formula": DFF_FORMULA,
        "synchronization_limitations": "DO3 times are host commands; video times are host frame receipt times. Harp elapsed clock has additional uncertainty. This is preview synchronization, not measured exposure timing.",
        "reward_analysis": reward.metadata() if reward is not None else None,
        "lick_analysis": lick.metadata() if lick is not None else None,
        "infusion_analysis": infusion.metadata() if infusion is not None else None,
        "tone_analysis": tone.metadata() if tone is not None else None,
        "infusion_bleach_analysis": infusion_bleach.metadata() if infusion_bleach is not None else None,
        "infusion_bleach_comparison": (infusion_bleach_comparison.metadata()
                                       if infusion_bleach_comparison is not None else None),
        "gonogo_analysis": gonogo.metadata() if gonogo is not None else None,
        "multi_infusion_analysis": multi_infusion.metadata() if multi_infusion is not None else None,
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    marker.unlink()
    return folder


def sweep_columns(result, intervals, duration):
    times = result.time_s
    syringe = np.zeros(len(times), dtype=int)
    for start, end in intervals:
        syringe[(times >= start) & (times < end)] = 1
    margin = result.edge_margin_s
    return syringe, (times < margin) | (times > duration - margin)


def export_envelope(folder, raw, session, result, alignment, units, color, cancel):
    checkpoint(cancel)
    times, margin = result.time_s, result.edge_margin_s
    syringe, filter_edge = sweep_columns(result, raw.syringe_intervals, raw.duration)
    piezo = sample_piezo(result, session, alignment, raw)
    csv_name, png_name, pen = (("processed.csv", "preview.png", "#2876b7") if color == "red" else
                               ("processed_green.csv", "green_preview.png", "#238d53"))
    if result.ttl_info is not None:
        raw_on = result.raw_on if result.raw_on is not None else result.envelope
        dark_mean = result.dark_mean if result.dark_mean is not None else np.full(len(times), np.nan)
        dark_sd = result.dark_sd if result.dark_sd is not None else np.full(len(times), np.nan)
        np.savetxt(
            folder / csv_name,
            np.column_stack((times, result.envelope, raw_on, dark_mean, dark_sd, syringe, piezo, filter_edge)),
            delimiter=",",
            header="time_s,envelope,raw_on,dark_mean,dark_sd,syringe_high,piezo_v,filter_edge",
            comments="",
            fmt="%.10g",
        )
    else:
        np.savetxt(folder / csv_name, np.column_stack((times, result.envelope, syringe, piezo, filter_edge)),
                   delimiter=",", header="time_s,envelope,syringe_high,piezo_v,filter_edge", comments="", fmt="%.10g")
    checkpoint(cancel)
    figure = Figure(figsize=(12, 7), layout="constrained")
    FigureCanvasAgg(figure)
    fp, voltage = figure.subplots(2, 1, sharex=True)
    fp.plot(times, result.envelope, lw=.7, color=pen, label="FP" if result.sweep_bleach is not None else None)
    if result.sweep_bleach is not None:
        fp.plot(times, result.sweep_bleach.bleach_curve, lw=1.1, ls="--", color="#d97706", label="Exp bleach fit")
        fp.legend(loc="best")
    fp.set_ylabel(f"FP ({units})" if result.ttl_info is not None else f"Envelope ({units})")
    voltage.plot(times, piezo, lw=.6, color="#666666")
    voltage.set_ylabel("Piezo (V)")
    voltage.set_xlabel("Seconds from first sample of selected WaveSurfer sweep")
    for axis in (fp, voltage):
        axis.grid(alpha=.2)
        for start, end in raw.syringe_intervals:
            axis.axvspan(start, end, color="#ef9b38", alpha=.2)
    interior = result.envelope[~filter_edge & np.isfinite(result.envelope)]
    if len(interior):
        low, high = float(np.min(interior)), float(np.max(interior))
        pad = max((high - low) * .15, abs(high) * .001, 1e-6)
        fp.set_ylim(low - pad, high + pad)
    if margin > 0:
        fp.axvspan(0, margin, color="#d74646", alpha=.15)
        fp.axvspan(raw.duration - margin, raw.duration, color="#d74646", alpha=.15)
    pf_suffix = f" · {result.post_filter.short_summary()}" if result.post_filter is not None else ""
    if result.ttl_info is not None:
        ti = result.ttl_info
        rate_str = f"{ti.median_pulse_rate_hz:.3g} Hz" if np.isfinite(ti.median_pulse_rate_hz) else "n/a"
        dark_str = (f"Dark {ti.dark_mean:.4g} ± {ti.dark_sample_sd:.3g}"
                    if np.isfinite(ti.dark_mean) else "Dark n/a")
        sub_label = "subtracted" if ti.dark_subtracted else "unsubtracted"
        figure.suptitle(
            f"{color.capitalize()} Interleaved TTL FP · {raw.recording.path.name} · {raw.sweep.name}{pf_suffix}\n"
            f"{rate_str} (skip {ti.skip_ms:g} ms, avg {ti.avg_ms:g} ms) · {dark_str} ({sub_label}) · "
            f"Alignment: {alignment.status}"
        )
    else:
        figure.suptitle(f"{color.capitalize()} FP · {raw.recording.path.name} · {raw.sweep.name}{pf_suffix}\n"
                        f"Alignment: {alignment.status} · Orange: syringe · Red: filter edges")
    figure.savefig(folder / png_name, dpi=150)
    figure.clear()


def export_event_metric(folder, prefix, relative, result, metric, number_label, cancel):
    checkpoint(cancel)
    suffix = "_z" if metric == "z" else "_spont" if metric == "spont" else ""
    np.savetxt(folder / f"{prefix}_average{suffix}.csv",
               np.column_stack((relative, result.mean, result.sem, np.full(len(relative), len(result.numbers)))),
               delimiter=",", header=f"relative_time_s,mean_{metric},sem_{metric},n_{number_label}s",
               comments="", fmt="%.10g")
    checkpoint(cancel)
    np.savetxt(folder / f"{prefix}_fp_trials{suffix}.csv", np.column_stack((relative, result.trials.T)),
               delimiter=",",
               header="relative_time_s" + "".join(f",{number_label}_{i}_{metric}" for i in result.numbers),
               comments="", fmt="%.10g")


def plot_average(axis, relative, result, color, label=None):
    if result.numbers:
        axis.plot(relative, result.mean, color=color, lw=1.6, label=label)
    if len(result.numbers) > 1:
        axis.fill_between(relative, result.mean - result.sem, result.mean + result.sem, color=color, alpha=.2)


def export_tones(folder: Path, result: ToneAnalysis, cancel=None):
    checkpoint(cancel)
    with (folder / "tone_trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["trial", "sound_id", "frequency", "trial_status",
                                "sound_start_host_s", "sound_stop_host_s", "onset_s", "timing_source",
                                "fp_status", *FIT_FIELDS, *Z_FIELDS],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result.trials)
    use_z = result.z_groups is not None
    use_spont = result.spont_groups is not None
    metric_label = signal_axis_label(result.params.signal)
    figure = Figure(figsize=(9, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True, sharey=True)
    for axis, (sid, label, color) in zip(axes, TONE_GROUPS):
        group = result.groups[sid]
        export_event_metric(folder, f"tone_{sid}", result.time_s, group, "dff_percent", "trial", cancel)
        if use_z:
            export_event_metric(folder, f"tone_{sid}", result.time_s, result.z_groups[sid], "z", "trial", cancel)
        if use_spont:
            export_event_metric(folder, f"tone_{sid}", result.time_s, result.spont_groups[sid], "spont", "trial", cancel)
        display_group = result.display_groups[sid]
        plot_average(axis, result.time_s, display_group, color)
        if result.params.signal == "spont_peak":
            axis.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
        axis.axvspan(0, TONE_DURATION_S, color="#8c95a3", alpha=.16)
        axis.set_title(f"{label} · Sound ID {sid} · {len(display_group.numbers)} trials included")
        axis.set_ylabel(metric_label)
        axis.grid(alpha=.2)
        if not display_group.numbers:
            axis.text(.5, .5, "No eligible tone trials", ha="center", transform=axis.transAxes)
    axes[-1].set(xlabel="Time from tone onset (s)", xlim=(-result.params.pre_s, result.params.post_s))
    bleach_text = "Whole-sweep exp bleach detrend + pre-event mean" if result.sweep_bleach_detrend else ""
    title_top = f"{result.params.fp_color.capitalize()} {metric_label} mean ± SEM · 5 s tone playback shaded"
    figure.suptitle(f"{title_top}\n{bleach_text}" if bleach_text else title_top)
    checkpoint(cancel)
    figure.savefig(folder / "tone_summary.png", dpi=150)
    figure.clear()


def export_rewards(folder: Path, result: RewardAnalysis, cancel=None):
    export_event_metric(folder, "reward", result.time_s, result.dff, "dff_percent", "trial", cancel)
    if result.z is not None:
        export_event_metric(folder, "reward", result.time_s, result.z, "z", "trial", cancel)
    if result.spont is not None:
        export_event_metric(folder, "reward", result.time_s, result.spont, "spont", "trial", cancel)
    n = len(result.display.numbers)
    np.savetxt(folder / "first_lick_histogram.csv",
               np.column_stack((result.bin_edges_s[:-1], result.bin_edges_s[1:], result.lick_counts)),
               delimiter=",", header="bin_start_s,bin_end_s,trial_count", comments="", fmt="%.10g")
    with (folder / "reward_trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["trial", "onset_s", "fp_status", *FIT_FIELDS, *Z_FIELDS,
                        "first_lick_latency_s", "lick_status",
                        "auto_fp_status", "auto_lick_status", "qc_excluded", "qc_note"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(result.trials)
    checkpoint(cancel)
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    fp, lick = figure.subplots(2, 1, sharex=True)
    plot_average(fp, result.time_s, result.display, "#147e88")
    if not n:
        fp.text(.5, .5, "No eligible FP trials", ha="center", transform=fp.transAxes)
    total = len(result.trials)
    metric = signal_axis_label(result.params.signal)
    if result.params.signal == "spont_peak":
        fp.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
    fp.set_title(f"Mean {result.params.fp_color} {metric} ± SEM · {n}/{total} trials")
    fp.set_ylabel(metric)
    edges = result.bin_edges_s
    lick.bar(edges[:-1], result.lick_counts, width=np.diff(edges), align="edge", color="#547b9e", edgecolor="white")
    no_lick = sum(t["lick_status"].startswith("no_lick") for t in result.trials)
    qc_excl = sum(t["lick_status"] == "qc_excluded" for t in result.trials)
    hits = int(np.sum(result.lick_counts))
    lick_parts = [f"{hits} detected", f"{no_lick} no lick"]
    if qc_excl:
        lick_parts.append(f"{qc_excl} QC excluded")
    lick_parts.append(f"{total - hits - no_lick - qc_excl} unavailable")
    lick.set_title(f"First lick ≥ {result.params.lick_threshold_v:g} V · " + ", ".join(lick_parts))
    lick.set_ylabel("Trial count")
    lick.set_xlabel("Time from reward (s)")
    lick.set_ylim(0, max(1, int(np.max(result.lick_counts, initial=0))) * 1.15)
    for axis in (fp, lick):
        axis.axvline(0, color="#a64a40", ls="--", lw=1)
        axis.grid(alpha=.18)
        axis.set_xlim(-result.params.pre_s, result.params.post_s)
    baseline_label = (
        "Whole-sweep exp bleach detrend + pre-event mean"
        if result.sweep_bleach_detrend
        else dict((key, label) for key, label, _ in BASELINE_MODES).get(result.params.baseline_mode, "Linear fit")
    )
    figure.suptitle(f"{result.source_label}\n{baseline_label} F₀ from −{result.params.pre_s:g} s to onset", fontsize=11)
    figure.savefig(folder / "reward_summary.png", dpi=150)
    figure.clear()


def export_licks(folder: Path, result: LickAnalysis, cancel=None):
    figure = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1, sharex=True)
    for axis, (key, label, color) in zip(axes, LICK_GROUPS):
        checkpoint(cancel)
        group = result.groups[key]
        n = len(group.display.numbers)
        export_event_metric(folder, key, result.time_s, group.dff, "dff_percent", "event", cancel)
        if group.z is not None:
            export_event_metric(folder, key, result.time_s, group.z, "z", "event", cancel)
        if group.spont is not None:
            export_event_metric(folder, key, result.time_s, group.spont, "spont", "event", cancel)
        plot_average(axis, result.time_s, group.display, color)
        if result.params.signal == "spont_peak":
            axis.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
        if not n:
            empty_msg = (group.message or
                         ("All eligible events excluded by QC" if any(e.get("qc_excluded") for e in group.events)
                          else "No eligible FP events"))
            axis.text(.5, .5, empty_msg, ha="center", va="center",
                      wrap=True, transform=axis.transAxes)
        axis.set_title(f"{label} · {n}/{group.detected} events included")
        axis.set_ylabel(signal_axis_label(result.params.signal))
        axis.axvline(0, color="#a64a40", ls="--", lw=1)
        axis.grid(alpha=.18)
    axes[-1].set_xlabel("Time from lick (s)")
    axes[-1].set_xlim(-result.params.pre_s, result.params.post_s)
    p = result.reward_params
    metric = signal_axis_label(result.params.signal)
    figure.suptitle(f"Lick-aligned mean {p.fp_color} {metric} ± SEM · piezo ≥ {p.lick_threshold_v:g} V")
    with (folder / "lick_events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["group", "event", "onset_s", "reward_trial", "reward_onset_s",
                        "first_lick_latency_s", "fp_status", *FIT_FIELDS, *Z_FIELDS,
                        "auto_fp_status", "qc_excluded", "qc_note"],
            extrasaction="ignore",
        )
        writer.writeheader()
        for key, group in result.groups.items():
            for index, event in enumerate(group.events):
                if index % 4096 == 0:
                    checkpoint(cancel)
                writer.writerow({"group": key, **event})
    checkpoint(cancel)
    figure.savefig(folder / "lick_summary.png", dpi=150)
    figure.clear()


def export_infusions(folder: Path, result: InfusionComparison, cancel=None):
    relative = result.time_s
    columns, header = [relative], ["relative_time_s"]
    figure = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    extra = ("fit_t0_rel_s", "A1", "tau1_s", "A2", "tau2_s", "C") if result.params.baseline_mode == "exp2_offset" else ()
    with (folder / "infusion_events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["condition", "event", "onset_s", "pulse_end_s", "fp_status", *FIT_FIELDS, *extra],
            extrasaction="ignore",
        )
        writer.writeheader()
        for key, label, color in CONDITIONS:
            checkpoint(cancel)
            condition = result.conditions.get(key)
            dff = condition.dff if condition is not None else None
            header.extend((f"{key}_mean_dff_percent", f"{key}_sem_dff_percent", f"{key}_n_events"))
            missing = np.full(len(relative), np.nan)
            columns.extend((dff.mean, dff.sem, np.full(len(relative), len(dff.numbers)))
                           if dff is not None else (missing, missing, np.zeros(len(relative))))
            if condition is None:
                continue
            plot_average(axis, relative, dff, color, f"{label} (n={len(dff.numbers)})")
            for row in condition.events:
                writer.writerow({"condition": key, **(row.get("fit_params") or {}), **row})
            source = condition.source
            if key == "sham":
                syringe, filter_edge = sweep_columns(source.fp, source.intervals, source.duration)
                np.savetxt(folder / "infusion_sham_envelope.csv",
                           np.column_stack((source.fp.time_s, source.fp.envelope, syringe, filter_edge)),
                           delimiter=",", header="time_s,envelope,syringe_high,filter_edge", comments="", fmt="%.10g")
                checkpoint(cancel)
            with (folder / f"infusion_{key}_trials.csv").open("w", newline="", encoding="utf-8") as trials:
                trials.write("event,relative_time_s,envelope,f0,dff_percent\n")
                for number, trace in zip(dff.numbers, dff.trials):
                    checkpoint(cancel)
                    row = condition.events[number - 1]
                    envelope = np.interp(relative + row["onset_s"], source.fp.time_s, source.fp.envelope)
                    f0 = evaluate_infusion_f0(row, relative, result.params.baseline_mode)
                    np.savetxt(trials, np.column_stack((np.full(len(relative), number), relative, envelope, f0, trace)),
                               delimiter=",", fmt="%.10g")
    checkpoint(cancel)
    np.savetxt(folder / "infusion_average.csv", np.column_stack(columns), delimiter=",",
               header=",".join(header), comments="", fmt="%.10g")
    axis.set_title(f"{result.params.fp_color.capitalize()} FP · condition mean ± SEM")
    axis.set_ylabel("ΔF/F₀ (%)")
    axis.set_xlabel("Time from infusion onset (s)")
    axis.set_xlim(-result.params.pre_s, result.params.post_s)
    axis.axvline(0, color="#777777", ls="--", lw=1)
    axis.grid(alpha=.18)
    if axis.get_legend_handles_labels()[0]:
        axis.legend()
    else:
        axis.text(.5, .5, "No eligible infusion epochs", ha="center", transform=axis.transAxes)
    figure.savefig(folder / "infusion_summary.png", dpi=150)
    figure.clear()


def export_sweep_multi_infusions(folder: Path, result: SweepMultiInfusionAnalysis, cancel=None):
    checkpoint(cancel)
    extra = (
        ("fit_t0_rel_s", "A1", "tau1_s", "A2", "tau2_s", "C")
        if result.effective_baseline_mode == "exp2_offset"
        else ()
    )
    with (folder / "multi_infusion_events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "event", "onset_s", "pulse_end_s", "pulse_duration_s",
                "overlaps_prev_recording", "overlaps_next_baseline", "contains_next_onset",
                "fp_status", *FIT_FIELDS, *extra, *Z_FIELDS,
                "post_mean_dff", "post_peak_dff", "post_mean_z", "post_peak_z",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in result.events:
            writer.writerow({**(row.get("fit_params") or {}), **row})

    export_event_metric(folder, "multi_infusion", result.time_s, result.dff, "dff_percent", "infusion", cancel)
    if result.z is not None:
        export_event_metric(folder, "multi_infusion", result.time_s, result.z, "z", "infusion", cancel)
    if result.smoothed_dff is not None:
        checkpoint(cancel)
        np.savetxt(
            folder / "multi_infusion_average_smoothed.csv",
            np.column_stack((
                result.time_s,
                result.smoothed_dff.mean,
                result.smoothed_dff.sem,
                np.full(len(result.time_s), len(result.smoothed_dff.numbers)),
            )),
            delimiter=",",
            header="relative_time_s,mean_smoothed_dff_percent,sem_smoothed_dff_percent,n_infusions",
            comments="",
            fmt="%.10g",
        )
    if result.smoothed_z is not None:
        checkpoint(cancel)
        np.savetxt(
            folder / "multi_infusion_average_smoothed_z.csv",
            np.column_stack((
                result.time_s,
                result.smoothed_z.mean,
                result.smoothed_z.sem,
                np.full(len(result.time_s), len(result.smoothed_z.numbers)),
            )),
            delimiter=",",
            header="relative_time_s,mean_smoothed_z,sem_smoothed_z,n_infusions",
            comments="",
            fmt="%.10g",
        )

    checkpoint(cancel)
    if result.spont is not None:
        export_event_metric(folder, "multi_infusion", result.time_s, result.spont, "spont", "infusion", cancel)
    if result.smoothed_spont is not None:
        np.savetxt(
            folder / "multi_infusion_average_smoothed_spont.csv",
            np.column_stack((
                result.time_s,
                result.smoothed_spont.mean,
                result.smoothed_spont.sem,
                np.full(len(result.time_s), len(result.smoothed_spont.numbers)),
            )),
            delimiter=",",
            header="relative_time_s,mean_smoothed_spont,sem_smoothed_spont,n_infusions",
            comments="",
            fmt="%.10g",
        )
    metric_label = signal_axis_label(result.params.signal)
    raw_avg = result.display
    sm_avg = result.smoothed_display
    mode = result.params.trace_display
    use_smoothed = sm_avg is not None and mode in ("smoothed", "both")
    active_avg = sm_avg if use_smoothed else raw_avg
    n = len(active_avg.numbers)
    detected = sum(1 for row in result.events if row["onset_s"] > 0.0)

    figure = Figure(figsize=(11, 7.2), layout="constrained")
    FigureCanvasAgg(figure)
    ax_mean, ax_indiv = figure.subplots(2, 1, sharex=True)

    for axis in (ax_mean, ax_indiv):
        axis.axvspan(-result.params.pre_s, 0.0, color="#e6b03c", alpha=0.14)
        axis.axvline(0.0, color="#d17a20", ls="--", lw=1.0)
        axis.axhline(0.0, color="#777777", ls="--", lw=0.8)
        if result.params.signal == "spont_peak":
            axis.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
        axis.grid(alpha=0.2)
        axis.set_ylabel(metric_label)

    if n > 0:
        if sm_avg is not None and mode == "both":
            ax_mean.plot(result.time_s, raw_avg.mean, color="#147e88", lw=0.8, alpha=0.35, label="Mean (raw)")
            plot_average(ax_mean, result.time_s, sm_avg, "#0d5259", f"Mean ± SEM ({result.params.smooth_s:g} s)")
        else:
            suffix = f" ({result.params.smooth_s:g} s)" if use_smoothed else ""
            plot_average(ax_mean, result.time_s, active_avg, "#0d5259" if use_smoothed else "#147e88", f"Mean ± SEM{suffix}")
        ax_mean.legend(loc="upper right")

        for idx, (num, trace) in enumerate(zip(active_avg.numbers, active_avg.trials)):
            col = SWEEP_MULTI_INFUSION_PALETTE[idx % len(SWEEP_MULTI_INFUSION_PALETTE)]
            lbl = f"Inf {num}" if n <= 12 else ("Individual infusions" if idx == 0 else None)
            ax_indiv.plot(result.time_s, trace, color=col, lw=1.1, alpha=0.85 if n <= 6 else 0.55, label=lbl)
        if ax_indiv.get_legend_handles_labels()[0]:
            ax_indiv.legend(loc="upper right", ncol=min(6, max(1, n)), fontsize=8)
    else:
        ax_mean.text(0.5, 0.5, "No eligible infusion epochs", ha="center", va="center", transform=ax_mean.transAxes)
        ax_indiv.text(0.5, 0.5, "No eligible infusion epochs", ha="center", va="center", transform=ax_indiv.transAxes)

    ax_mean.set_title(f"Mean ± SEM · {n}/{detected} infusions included")
    ax_indiv.set_title("Individual infusions aligned to syringe onset")
    ax_indiv.set_xlabel("Time from infusion onset (s)")
    ax_indiv.set_xlim(-result.params.pre_s, result.params.post_s)

    baseline_label = (
        "Whole-sweep exp bleach detrend + pre-infusion mean"
        if result.sweep_bleach_detrend
        else dict((key, label) for key, label, _ in INFUSION_BASELINE_MODES).get(result.effective_baseline_mode, result.effective_baseline_mode)
    )
    overlap_label = "Overlap allowed" if result.params.allow_overlap else "Non-overlapping only"
    figure.suptitle(
        f"{result.params.fp_color.capitalize()} {metric_label} · Multiple infusions · {result.source_h5.name} ({result.sweep_name})\n"
        f"Baseline [−{result.params.pre_s:g}, 0) s, Recording [0, +{result.params.post_s:g}] s · {baseline_label} · {overlap_label}",
        fontsize=10.5,
    )
    checkpoint(cancel)
    figure.savefig(folder / "multi_infusion_summary.png", dpi=150)
    figure.clear()


def _set_masked_ylim(axis, entries):
    samples = [arr[mask & np.isfinite(arr)] for arr, mask in entries]
    samples = [s for s in samples if len(s)]
    if not samples:
        samples = [arr[np.isfinite(arr)] for arr, _ in entries if np.any(np.isfinite(arr))]
    if not samples:
        return
    low = min(float(np.min(s)) for s in samples)
    high = max(float(np.max(s)) for s in samples)
    pad = max((high - low) * .12, abs(high) * .001, 1e-6)
    axis.set_ylim(low - pad, high + pad)


def _set_interior_ylim(axis, arrays, filter_edge):
    _set_masked_ylim(axis, [(arr, ~filter_edge) for arr in arrays])


def _write_bleach_trace_csv(path: Path, result: InfusionBleachAnalysis):
    times = result.time_s
    syringe, filter_edge = sweep_columns(result, result.syringe_intervals, result.duration_s)
    rel = (times - result.first_infusion_s if result.first_infusion_s is not None
           else np.full(len(times), np.nan, dtype=float))
    sm_dff = result.smoothed_dff if result.smoothed_dff is not None else np.full(len(times), np.nan, dtype=float)
    sm_z = result.smoothed_z if result.smoothed_z is not None else np.full(len(times), np.nan, dtype=float)
    spont = result.spont_norm if result.spont_norm is not None else np.full(len(times), np.nan, dtype=float)
    sm_spont = result.smoothed_spont if result.smoothed_spont is not None else np.full(len(times), np.nan, dtype=float)
    np.savetxt(
        path,
        np.column_stack((times, rel, result.envelope, result.predicted_f0, result.dff,
                         result.z_score, sm_dff, sm_z, syringe, filter_edge, spont, sm_spont)),
        delimiter=",",
        header="time_s,relative_to_infusion_s,envelope,predicted_f0,dff_percent,z_score,"
               "smoothed_dff_percent,smoothed_z_score,syringe_high,filter_edge,spont_norm,smoothed_spont_norm",
        comments="",
        fmt="%.10g",
    )


def _decorate_bleach_axis(axis, result: InfusionBleachAnalysis, origin: float):
    base_lo, base_hi = result.fit_start_s - origin, result.fit_end_s - origin
    axis.axvspan(base_lo, base_hi, color="#e6b03c", alpha=.14)
    for start, end in result.syringe_intervals:
        axis.axvspan(start - origin, end - origin, color="#ef9b38", alpha=.22)
        axis.axvline(start - origin, color="#d17a20", ls="--", lw=.9)
    axis.axvspan(-origin, result.edge_margin_s - origin, color="#d74646", alpha=.12)
    axis.axvspan(result.duration_s - result.edge_margin_s - origin, result.duration_s - origin, color="#d74646", alpha=.12)
    axis.grid(alpha=.18)


def _plot_bleach_fit_axis(axis, result: InfusionBleachAnalysis, env_label: str):
    origin = result.time_origin_s
    x = result.time_s - origin
    _, filter_edge = sweep_columns(result, result.syringe_intervals, result.duration_s)
    axis.plot(x, result.envelope, lw=.7, color="#425969", label=env_label)
    axis.plot(x, result.predicted_f0, lw=1.6, color="#c86d1f", label="Fitted F₀")
    axis.legend(loc="upper right")
    _decorate_bleach_axis(axis, result, origin)
    _set_interior_ylim(axis, (result.envelope, result.predicted_f0), filter_edge)


def export_infusion_bleach(folder: Path, raw: RawRecording, result: InfusionBleachAnalysis, cancel=None):
    checkpoint(cancel)
    _write_bleach_trace_csv(folder / "infusion_bleach_trace.csv", result)
    checkpoint(cancel)
    origin = result.time_origin_s
    x = result.time_s - origin
    _, filter_edge = sweep_columns(result, result.syringe_intervals, result.duration_s)
    figure = Figure(figsize=(12, 7), layout="constrained")
    FigureCanvasAgg(figure)
    ax_env, ax_corr = figure.subplots(2, 1, sharex=True)
    _plot_bleach_fit_axis(ax_env, result, f"{result.params.fp_color.capitalize()} envelope")
    ax_env.set_ylabel(f"Envelope ({result.fp_units})")

    display = result.display_values
    smoothed = result.smoothed_display
    metric_label = signal_axis_label(result.params.signal)
    if smoothed is not None:
        ax_corr.plot(x, display, lw=.6, color="#147e88", alpha=.35, label="Full-rate")
        ax_corr.plot(x, smoothed, lw=1.6, color="#0d5259", label=f"Smoothed ({result.params.smooth_s:g} s)")
    else:
        ax_corr.plot(x, display, lw=.7, color="#147e88")
    if result.params.signal == "spont_peak":
        ax_corr.axhline(1.0, color="#c43e52", ls=":", lw=1.0)
        sp = result.spont_info
        if sp is not None and sp.usable and len(sp.peak_times_s):
            px = sp.peak_times_s - origin
            top = sp.top_mask
            other = ~top
            env_y = np.interp(sp.peak_times_s, result.time_s, result.envelope)
            norm_y = sp.peak_values_pct / float(sp.a_ref_pct)
            if np.any(other):
                ax_env.scatter(px[other], env_y[other], s=10, color="#8291a0", alpha=0.5, zorder=5)
                ax_corr.scatter(px[other], norm_y[other], s=10, color="#8291a0", alpha=0.5, zorder=5)
            if np.any(top):
                lbl = f"Top {sp.top_pct:g}% peaks ({sp.n_top_peaks}/{sp.n_peaks}, A_spont={sp.a_ref_pct:.3g}%)"
                ax_env.scatter(px[top], env_y[top], s=22, color="#d93848", edgecolors="white", linewidths=0.5, zorder=6, label=lbl)
                ax_corr.scatter(px[top], norm_y[top], s=22, color="#d93848", edgecolors="white", linewidths=0.5, zorder=6, label=lbl)
                ax_env.legend(loc="upper right", fontsize=8)
    if ax_corr.get_legend_handles_labels()[0]:
        ax_corr.legend(loc="upper right", fontsize=8)
    if not np.any(np.isfinite(display)):
        ax_corr.text(.5, .5, "Signal unavailable", ha="center", va="center", transform=ax_corr.transAxes)
    ax_corr.axhline(0, color="#777777", ls="--", lw=.9)
    ax_corr.set_ylabel(metric_label)
    _decorate_bleach_axis(ax_corr, result, origin)
    _set_interior_ylim(ax_corr, (display, *( (smoothed,) if smoothed is not None else () )), filter_edge)
    ax_corr.set_xlim(-origin, result.duration_s - origin)
    xlabel = ("Time from 1st infusion (s)" if result.params.time_axis == "infusion" and result.first_infusion_s is not None
              else "Seconds from first sample of selected WaveSurfer sweep")
    ax_corr.set_xlabel(xlabel)
    r2_text = f"{result.fit_r2:.4f}" if np.isfinite(result.fit_r2) else "n/a"
    figure.suptitle(
        f"{result.params.fp_color.capitalize()} FP · {raw.recording.path.name} · {raw.sweep.name} · "
        f"{BLEACH_MODEL_LABELS[result.params.model]}\n"
        f"Baseline [{result.fit_start_s:.1f}, {result.fit_end_s:.1f}) s · {result.parameter_summary()} · "
        f"RMSE={result.fit_rmse:.4g}, R²={r2_text}",
        fontsize=10.5,
    )
    checkpoint(cancel)
    figure.savefig(folder / "infusion_bleach_summary.png", dpi=150)
    figure.clear()


def export_infusion_bleach_comparison(folder: Path, result: InfusionBleachComparison, cancel=None):
    for key in ("drug", "sham"):
        cond = result.conditions.get(key)
        if cond is not None:
            checkpoint(cancel)
            _write_bleach_trace_csv(folder / f"infusion_bleach_comparison_{key}.csv", cond)
    if result.difference is not None:
        checkpoint(cancel)
        diff = result.difference
        sm_dff = (diff.smoothed_dff_diff if diff.smoothed_dff_diff is not None
                  else np.full(len(diff.time_s), np.nan, dtype=float))
        sm_z = (diff.smoothed_z_diff if diff.smoothed_z_diff is not None
                else np.full(len(diff.time_s), np.nan, dtype=float))
        np.savetxt(
            folder / "infusion_bleach_comparison_difference.csv",
            np.column_stack((diff.time_s, diff.drug_dff, diff.sham_dff, diff.dff_diff,
                             diff.drug_z, diff.sham_z, diff.z_diff, sm_dff, sm_z, diff.filter_edge.astype(int))),
            delimiter=",",
            header="comparison_time_s,drug_dff_percent,sham_dff_percent,dff_diff_percent,"
                   "drug_z_score,sham_z_score,z_diff,smoothed_dff_diff_percent,smoothed_z_diff,filter_edge",
            comments="",
            fmt="%.10g",
        )
    checkpoint(cancel)
    has_sham = "sham" in result.conditions
    figure = Figure(figsize=(12, 9 if has_sham else 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3 if has_sham else 2, 1, sharex=True,
                           gridspec_kw={"height_ratios": [1.3, 1.0, 1.0]} if has_sham else None)
    ax_corr = axes[0]
    metric_label = "FP z-score" if result.params.signal == "z" else "ΔF/F₀ (%)"
    corr_entries: list[tuple[np.ndarray, np.ndarray]] = []
    smooth_s = result.params.smooth_s

    series_styles = (
        ("drug", "Drug", "#ad4057", "#821d33"),
        ("sham", "Sham", "#1c7585", "#0f4d59"),
    )
    for key, label, raw_col, sm_col in series_styles:
        cond = result.conditions.get(key)
        if cond is None:
            continue
        x = cond.time_s - cond.time_origin_s
        vals = cond.display_values
        sm = cond.smoothed_display
        interior = (cond.time_s >= cond.edge_margin_s) & (cond.time_s <= cond.duration_s - cond.edge_margin_s)
        corr_entries.append((vals, interior))
        if sm is not None:
            ax_corr.plot(x, vals, lw=.55, color=raw_col, alpha=.3)
            ax_corr.plot(x, sm, lw=1.6, color=sm_col, label=f"{label} ({smooth_s:g} s)")
            corr_entries.append((sm, interior))
        else:
            ax_corr.plot(x, vals, lw=.8, color=raw_col, label=label)
        if result.time_axis_effective == "sweep":
            for start, _ in cond.syringe_intervals:
                ax_corr.axvline(start - cond.time_origin_s, color=raw_col, ls="--", lw=.8, alpha=.7)

    diff = result.difference
    if result.params.show_difference and diff is not None:
        d_vals = diff.display_values(result.params.signal)
        d_sm = diff.smoothed_display(result.params.signal)
        d_int = ~diff.filter_edge
        corr_entries.append((d_vals, d_int))
        if d_sm is not None:
            ax_corr.plot(diff.time_s, d_vals, lw=.55, color="#6b4c9a", alpha=.3)
            ax_corr.plot(diff.time_s, d_sm, lw=1.6, color="#492d73", label=f"Drug − Sham ({smooth_s:g} s)")
            corr_entries.append((d_sm, d_int))
        else:
            ax_corr.plot(diff.time_s, d_vals, lw=.8, color="#6b4c9a", label="Drug − Sham")

    ax_corr.axhline(0, color="#777777", ls="--", lw=.9)
    if result.time_axis_effective == "infusion":
        ax_corr.axvline(0, color="#d17a20", ls="--", lw=1.0)
    if not any(np.any(np.isfinite(arr)) for arr, _ in corr_entries):
        ax_corr.text(.5, .5, "Signal unavailable", ha="center", va="center", transform=ax_corr.transAxes)
    ax_corr.set_ylabel(metric_label)
    ax_corr.grid(alpha=.18)
    if ax_corr.get_legend_handles_labels()[0]:
        ax_corr.legend(loc="upper right")
    _set_masked_ylim(ax_corr, corr_entries)

    cond_axes = [("drug", "Drug", axes[1])]
    if has_sham:
        cond_axes.append(("sham", "Sham", axes[2]))
    for key, label, axis in cond_axes:
        cond = result.conditions[key]
        _plot_bleach_fit_axis(axis, cond, f"{label} envelope")
        axis.set_ylabel(f"{label} ({cond.fp_units})")

    x_min = min(-c.time_origin_s for c in result.conditions.values())
    x_max = max(c.duration_s - c.time_origin_s for c in result.conditions.values())
    axes[-1].set_xlim(x_min, x_max)
    axes[-1].set_xlabel("Time from 1st infusion (s)" if result.time_axis_effective == "infusion"
                         else "Seconds from first sample of selected WaveSurfer sweep")

    drug = result.conditions["drug"]
    title_top = (f"{result.params.fp_color.capitalize()} FP · {BLEACH_MODEL_LABELS[result.params.model]} · "
                 f"Drug: {drug.source_h5.name} ({drug.sweep_name})")
    if has_sham:
        sham = result.conditions["sham"]
        title_top += f" vs. Sham: {sham.source_h5.name} ({sham.sweep_name})"
    summary_parts = []
    for key, label, _ in CONDITIONS:
        cond = result.conditions.get(key)
        if cond is not None:
            r2 = f"{cond.fit_r2:.4f}" if np.isfinite(cond.fit_r2) else "n/a"
            summary_parts.append(f"{label} [{cond.fit_start_s:.1f}, {cond.fit_end_s:.1f}) s: {cond.parameter_summary()} (R²={r2})")
    figure.suptitle("\n".join([title_top, *summary_parts]), fontsize=9.5)
    checkpoint(cancel)
    figure.savefig(folder / "infusion_bleach_comparison_summary.png", dpi=150)
    figure.clear()


def export_gonogo(folder: Path, result: GoNoGoAnalysis, cancel=None):
    checkpoint(cancel)
    with (folder / "gonogo_trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "trial", "trial_type", "is_catch", "response", "category",
                "reaction_time_s", "stimulus_host_s", "response_host_s",
                "anchor_type", "onset_s", "fp_status", *FIT_FIELDS, *Z_FIELDS,
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(result.trials)

    with (folder / "gonogo_reward_deliveries.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["event", "onset_s", "first_lick_latency_s", "lick_status", "fp_status", *FIT_FIELDS, *Z_FIELDS],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(result.reward_events)

    with (folder / "gonogo_random_rewards.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "event", "manual_reward_host_s", "manual_reward_onset_s", "onset_s",
                "first_lick_latency_s", "lick_status", "fp_status", *FIT_FIELDS, *Z_FIELDS,
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(result.random_reward_events)

    with (folder / "gonogo_voluntary_licks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["event", "onset_s", "fp_status", *FIT_FIELDS, *Z_FIELDS],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(result.voluntary_events)

    use_z = result.params.signal == "z"
    use_spont = result.params.signal == "spont_peak"
    metric_label = signal_axis_label(result.params.signal)
    for key, _, _ in GONOGO_CATEGORIES:
        group = result.groups[key]
        export_event_metric(folder, f"gonogo_{key.lower()}", result.time_s, group.dff, "dff_percent", "event", cancel)
        if use_z and group.z is not None:
            export_event_metric(folder, f"gonogo_{key.lower()}", result.time_s, group.z, "z", "event", cancel)
        if use_spont and group.spont is not None:
            export_event_metric(folder, f"gonogo_{key.lower()}", result.time_s, group.spont, "spont", "event", cancel)

    figure = Figure(figsize=(13.5, 9.0), layout="constrained")
    FigureCanvasAgg(figure)
    gs = figure.add_gridspec(3, 4, height_ratios=[1.35, 1.0, 1.0])
    ax_overlay = figure.add_subplot(gs[0, :])
    ax_overlay.axvline(0.0, color="#526778", ls="--", lw=1.0)
    if use_spont:
        ax_overlay.axhline(1.0, color="#c43e52", ls=":", lw=0.9)
    ax_overlay.grid(alpha=0.2)
    any_included = False
    for key, label, color in GONOGO_CATEGORIES:
        group = result.groups[key]
        disp = group.display
        if disp.numbers:
            any_included = True
            plot_average(ax_overlay, result.time_s, disp, color, label=f"{label} (n={len(disp.numbers)})")
    if any_included:
        ax_overlay.legend(loc="upper right", ncol=4, fontsize=8.5)
    else:
        ax_overlay.text(0.5, 0.5, "No eligible Go/NoGo events", ha="center", va="center", transform=ax_overlay.transAxes)
    ax_overlay.set_xlim(-result.params.pre_s, result.params.post_s)
    ax_overlay.set_ylabel(metric_label)
    ax_overlay.set_title("Overlay of behavioral categories (Mean ± SEM)")

    sub_axes = []
    for idx, (key, label, color) in enumerate(GONOGO_CATEGORIES):
        row = 1 + idx // 4
        col = idx % 4
        axis = figure.add_subplot(gs[row, col], sharex=ax_overlay, sharey=sub_axes[0] if sub_axes else None)
        sub_axes.append(axis)
        group = result.groups[key]
        disp = group.display
        axis.axvline(0.0, color="#526778", ls="--", lw=0.9)
        if use_spont:
            axis.axhline(1.0, color="#c43e52", ls=":", lw=0.8)
        axis.grid(alpha=0.2)
        if disp.numbers:
            plot_average(axis, result.time_s, disp, color)
        else:
            axis.text(0.5, 0.5, "n = 0", ha="center", va="center", transform=axis.transAxes, fontsize=8.5)
        axis.set_title(f"{label} (n={len(disp.numbers)}/{group.detected})", fontsize=9)
        if row == 2 or (row == 1 and col == 3):
            axis.set_xlabel("Time (s)", fontsize=8.5)
        if col == 0:
            axis.set_ylabel(metric_label)
        else:
            axis.tick_params(labelleft=False)

    bsum = result.behavior_summary
    hr = f"{bsum['hit_rate_pct']:.1f}%" if bsum["hit_rate_pct"] is not None else "n/a"
    far = f"{bsum['false_alarm_rate_pct']:.1f}%" if bsum["false_alarm_rate_pct"] is not None else "n/a"
    dp = f"{bsum['d_prime']:.2f}" if bsum["d_prime"] is not None else "n/a"
    bleach_note = " · Whole-sweep exp bleach detrend" if result.sweep_bleach_detrend else ""
    figure.suptitle(
        f"{result.params.fp_color.capitalize()} {metric_label} · Go/NoGo Behavioral Alignment "
        f"(Trials: tone · Reward: Harp TTL + piezo ≥ {result.params.lick_threshold_v:g} V · Random: 1st lick post-manual){bleach_note}\n"
        f"Trials: {bsum['n_total']} · Hit {bsum['hits']} ({hr}) · Miss {bsum['misses']} · "
        f"FA {bsum['false_alarms']} ({far}) · CR {bsum['correct_rejections']} · d' {dp}",
        fontsize=10,
    )
    checkpoint(cancel)
    figure.savefig(folder / "gonogo_summary.png", dpi=150)
    figure.clear()
