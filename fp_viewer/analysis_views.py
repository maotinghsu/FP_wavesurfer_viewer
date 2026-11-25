"""Event-aligned FP and selectable WaveSurfer-channel widgets."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
from PySide6 import QtCore, QtWidgets as W
import pyqtgraph as pg

from .channels import channel_label, read_channel_traces
from .epochs import BASELINE_MODES
from .infusions import CONDITIONS, INFUSION_BASELINE_MODES, INFUSION_EPOCH_MODES, InfusionParameters
from .infusion_bleach import (BASELINE_WINDOW_MODES, BLEACH_MODELS, BLEACH_SIGNALS,
                              TIME_AXIS_MODES, InfusionBleachAnalysis, InfusionBleachComparison,
                              InfusionBleachComparisonParameters, InfusionBleachParameters)
from .licks import LICK_GROUPS, LickAnalysis, LickParameters
from .processing import Cancelled, checkpoint
from .rewards import RewardAnalysis, RewardParameters
from .tones import TONE_DURATION_S, TONE_GROUPS, ToneParameters


def number(value, minimum, maximum, suffix, decimals=2):
    control = W.QDoubleSpinBox()
    control.setRange(minimum, maximum)
    control.setDecimals(decimals)
    control.setSuffix(suffix)
    control.setValue(value)
    control.setKeyboardTracking(False)
    return control


def exclusion_summary(rows, use_z=False):
    statuses = Counter(row.get("z_status", row["fp_status"]) if use_z else row["fp_status"] for row in rows)
    return ", ".join(f"{count} {status.replace('_', ' ')}"
                     for status, count in statuses.items() if status != "included")


class RewardPanel(W.QWidget):
    requested = QtCore.Signal()
    changed = QtCore.Signal()

    def __init__(self, params: RewardParameters, parent=None):
        super().__init__(parent)
        layout = W.QVBoxLayout(self)
        self.controls = W.QWidget()
        form = W.QGridLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        self.source = W.QComboBox()
        for label, value in (("Automatic P0 rewards", "auto"), ("Alignment pulses = rewards", "alignment"),
                             ("P0 reward log", "p0"), ("Syringe pulses", "syringe"),
                             ("No rewards (this sweep)", "none")):
            self.source.addItem(label, value)
        self.source.setCurrentIndex(self.source.findData(params.source))
        self.signal = W.QComboBox()
        for label, value in (("ΔF/F₀ (%)", "dff"), ("Z-score", "z")):
            self.signal.addItem(label, value)
        self.signal.setCurrentIndex(self.signal.findData(params.signal))
        self.fp_color = W.QComboBox()
        self.fp_color.addItem("Red", "red")
        self.fp_color.addItem("Green", "green")
        self.fp_color.setCurrentIndex(self.fp_color.findData(params.fp_color))
        fp_input = W.QWidget()
        fp_layout = W.QHBoxLayout(fp_input)
        fp_layout.setContentsMargins(0, 0, 0, 0)
        fp_layout.addWidget(self.fp_color)
        fp_layout.addWidget(self.signal)
        self.pre = number(params.pre_s, .01, 3600, " s")
        self.post = number(params.post_s, .01, 3600, " s")
        self.threshold = number(params.lick_threshold_v, -100, 100, " V", 3)
        self.bin_width = number(params.bin_s, .001, 3600, " s", 3)
        self.baseline_mode = W.QComboBox()
        for key, label, desc in BASELINE_MODES:
            self.baseline_mode.addItem(label, key)
            self.baseline_mode.setItemData(self.baseline_mode.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.baseline_mode.setCurrentIndex(max(0, self.baseline_mode.findData(params.baseline_mode)))
        controls = (("Events", self.source), ("FP display", fp_input), ("Before reward", self.pre),
                    ("After reward", self.post), ("First lick ≥", self.threshold), ("Histogram bin", self.bin_width))
        for i, (label, control) in enumerate(controls):
            row, column = divmod(i, 2)
            form.addWidget(W.QLabel(label), row, column * 2)
            form.addWidget(control, row, column * 2 + 1)
        form.addWidget(W.QLabel("Baseline"), 3, 0)
        form.addWidget(self.baseline_mode, 3, 1)
        self.apply_button = W.QPushButton("Update reward analysis")
        self.apply_button.clicked.connect(self.requested.emit)
        form.addWidget(self.apply_button, 3, 2, 1, 2)
        layout.addWidget(self.controls)
        self.summary = W.QLabel("Load a recording to calculate reward-triggered responses.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(200)
        layout.addWidget(self.graphics, 1)
        self.fp_plot = self.graphics.addPlot(row=0, col=0)
        self.lick_plot = self.graphics.addPlot(row=1, col=0)
        self.lick_plot.setXLink(self.fp_plot)
        for plot in (self.fp_plot, self.lick_plot):
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#a64a40", style=QtCore.Qt.PenStyle.DashLine)))
            plot.getAxis("bottom").enableAutoSIPrefix(False)
        self.fp_plot.setLabel("left", "ΔF/F₀ (%)")
        self.lick_plot.setLabel("left", "First licks", units="count")
        self.lick_plot.setLabel("bottom", "Time from reward", units="s")
        self.mean_curve = self.fp_plot.plot(pen=pg.mkPen("#147e88", width=2))
        # PlotDataItem skips updating its curve path when pen=None; a transparent
        # pen keeps the paths available to FillBetweenItem without visible edges.
        self.lower = self.fp_plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
        self.upper = self.fp_plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
        self.band = pg.FillBetweenItem(self.lower, self.upper, brush=(20, 126, 136, 45))
        self.fp_plot.addItem(self.band)
        self.bars = pg.BarGraphItem(x=[], height=[], width=.2, brush="#547b9e", pen=None)
        self.lick_plot.addItem(self.bars)
        for control in (self.source, self.signal, self.fp_color, self.baseline_mode):
            control.currentIndexChanged.connect(lambda *_: self.changed.emit())
        for control in (self.pre, self.post, self.threshold, self.bin_width):
            control.valueChanged.connect(lambda *_: self.changed.emit())

    def parameters(self) -> RewardParameters:
        result = RewardParameters(self.source.currentData(), self.signal.currentData(),
                                  self.pre.value(), self.post.value(), self.threshold.value(), self.bin_width.value(),
                                  self.fp_color.currentData(), self.baseline_mode.currentData())
        result.validate()
        return result

    def clear(self, message="Load a recording to calculate reward-triggered responses."):
        for curve in (self.mean_curve, self.lower, self.upper):
            curve.setData([], [])
        self.bars.setOpts(x=[], height=[], width=.2)
        self.fp_plot.setTitle("Reward-aligned FP")
        self.lick_plot.setTitle("First-lick latency histogram")
        self.summary.setText(message)

    def display(self, result: RewardAnalysis):
        display = result.display
        self.mean_curve.setData(result.time_s, display.mean, connect="finite")
        self.lower.setData(result.time_s, display.mean - display.sem, connect="finite")
        self.upper.setData(result.time_s, display.mean + display.sem, connect="finite")
        edges = result.bin_edges_s
        self.bars.setOpts(x=(edges[:-1] + edges[1:]) / 2, height=result.lick_counts, width=np.diff(edges) * .95)
        total, included = len(result.trials), len(display.numbers)
        detected = sum(t["lick_status"] == "detected" for t in result.trials)
        no_lick = sum(t["lick_status"].startswith("no_lick") for t in result.trials)
        qc_excl_lick = sum(t["lick_status"] == "qc_excluded" for t in result.trials)
        missing = total - detected - no_lick - qc_excl_lick
        signal_label = "FP z-score" if result.z is not None else "ΔF/F₀ (%)"
        self.fp_plot.setLabel("left", signal_label)
        self.fp_plot.setTitle(f"{result.params.fp_color.capitalize()} {signal_label} ± SEM · {included}/{total} trials")
        lick_parts = [f"{detected} detected", f"{no_lick} no lick"]
        if qc_excl_lick:
            lick_parts.append(f"{qc_excl_lick} QC excluded")
        lick_parts.append(f"{missing} unavailable")
        self.lick_plot.setTitle(f"First lick ≥ {result.params.lick_threshold_v:g} V · " + ", ".join(lick_parts))
        self.fp_plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
        self.fp_plot.enableAutoRange(axis="y", enable=True)
        self.lick_plot.setYRange(0, max(1, int(np.max(result.lick_counts, initial=0))) * 1.15, padding=0)
        qc_excl_fp = sum(bool(t.get("qc_excluded")) and t.get("auto_fp_status") == "included" for t in result.trials)
        qc_note = f" ({qc_excl_fp} by QC)." if qc_excl_fp else "."
        self.summary.setText(f"{result.source_label}. {total - included} FP trials excluded{qc_note} " + result.message)
        self.summary.setToolTip(exclusion_summary(result.trials, result.z is not None))


class LickPanel(W.QWidget):
    requested = QtCore.Signal()
    changed = QtCore.Signal()

    def __init__(self, params: LickParameters, parent=None):
        super().__init__(parent)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.controls = W.QWidget()
        self.controls.setStyleSheet("QPushButton {padding:3px 6px;}")
        form = W.QGridLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(4)
        form.setVerticalSpacing(3)
        self.pre = number(params.pre_s, .01, 3600, " s")
        self.post = number(params.post_s, .01, 3600, " s")
        self.quiet = number(params.quiet_s, .01, 3600, " s")
        for control in (self.pre, self.post, self.quiet):
            control.setMinimumWidth(62)
            control.valueChanged.connect(lambda *_: self.changed.emit())
        form.addWidget(W.QLabel("Pre"), 0, 0)
        form.addWidget(self.pre, 0, 1)
        form.addWidget(W.QLabel("Post"), 0, 2)
        form.addWidget(self.post, 0, 3)
        form.addWidget(W.QLabel("Quiet"), 1, 0)
        form.addWidget(self.quiet, 1, 1)
        self.apply_button = W.QPushButton("Update lick")
        self.apply_button.setToolTip("Recalculate lick-aligned FP averages")
        self.apply_button.clicked.connect(self.requested.emit)
        form.addWidget(self.apply_button, 1, 2, 1, 2)
        for col in (1, 3):
            form.setColumnStretch(col, 1)
        layout.addWidget(self.controls)
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(180)
        layout.addWidget(self.graphics, 1)
        self.plots, self.curves, self.bands = {}, {}, {}
        for row, (key, _, color) in enumerate(LICK_GROUPS):
            plot = self.graphics.addPlot(row=row, col=0)
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(52)
            plot.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#a64a40", style=QtCore.Qt.PenStyle.DashLine)))
            plot.setLabel("left", "ΔF/F₀ (%)")
            mean = plot.plot(pen=pg.mkPen(color, width=2))
            lower = plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
            upper = plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
            brush = pg.mkColor(color)
            brush.setAlpha(45)
            band = pg.FillBetweenItem(lower, upper, brush=brush)
            plot.addItem(band)
            self.plots[key], self.curves[key], self.bands[key] = plot, (mean, lower, upper), band
        first, voluntary = self.plots.values()
        voluntary.setXLink(first)
        voluntary.setLabel("bottom", "Time from lick", units="s")
        self.clear()

    def parameters(self) -> LickParameters:
        return LickParameters(self.pre.value(), self.post.value(), self.quiet.value())

    def clear(self, message="Load a recording to calculate lick-aligned FP."):
        for key, title, _ in LICK_GROUPS:
            for curve in self.curves[key]:
                curve.setData([], [])
            self.plots[key].setTitle(title)
            self.plots[key].setYRange(-1, 1, padding=0)
        self.summary.setText(message)

    def display(self, result: LickAnalysis):
        messages = []
        signal = "FP z-score" if result.reward_params.signal == "z" else "ΔF/F₀ (%)"
        for key, title, _ in LICK_GROUPS:
            group = result.groups[key]
            display = group.display
            for curve, data in zip(self.curves[key], (display.mean, display.mean - display.sem,
                                                     display.mean + display.sem)):
                curve.setData(result.time_s, data, connect="finite")
            n, detected = len(display.numbers), group.detected
            self.plots[key].setLabel("left", signal)
            self.plots[key].setTitle(f"{title} · {n}/{detected} events included")
            if n:
                self.plots[key].enableAutoRange(axis="y", enable=True)
            else:
                self.plots[key].setYRange(-1, 1, padding=0)
            if group.message and group.message not in messages:
                messages.append(group.message)
        self.plots["reward_first_lick"].setXRange(-result.params.pre_s, result.params.post_s, padding=0)
        p = result.reward_params
        masked = sum(row["fp_status"] == "reward_window_overlap" for row in result.groups["voluntary_bout"].events)
        qc_excl = sum(
            bool(row.get("qc_excluded")) and row.get("auto_fp_status") == "included"
            for group in result.groups.values()
            for row in group.events
        )
        parts = [
            f"{p.fp_color.capitalize()} {signal} ± SEM · Piezo ≥ {p.lick_threshold_v:g} V. "
            f"{masked} bouts excluded by reward windows."
        ]
        if qc_excl:
            parts.append(f"{qc_excl} excluded by QC.")
        parts.extend(messages)
        self.summary.setText(" ".join(parts))
        self.summary.setToolTip("\n".join(exclusion_summary(group.events, group.z is not None)
                                         for group in result.groups.values()))


class TonePanel(W.QWidget):
    requested = QtCore.Signal()
    changed = QtCore.Signal()

    def __init__(self, params: ToneParameters, parent=None):
        super().__init__(parent)
        layout = W.QVBoxLayout(self)
        self.controls = W.QWidget()
        form = W.QGridLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        self.pre = number(params.pre_s, .01, 3600, " s")
        self.post = number(params.post_s, .01, 3600, " s")
        self.color = W.QComboBox()
        self.color.addItem("Red", "red")
        self.color.addItem("Green", "green")
        self.color.setCurrentIndex(self.color.findData(params.fp_color))
        self.baseline_mode = W.QComboBox()
        for key, label, desc in BASELINE_MODES:
            self.baseline_mode.addItem(label, key)
            self.baseline_mode.setItemData(self.baseline_mode.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.baseline_mode.setCurrentIndex(max(0, self.baseline_mode.findData(params.baseline_mode)))
        for column, (label, control) in enumerate((("Before onset", self.pre), ("After onset", self.post),
                                                   ("FP", self.color))):
            form.addWidget(W.QLabel(label), 0, column * 2)
            form.addWidget(control, 0, column * 2 + 1)
        self.pre.valueChanged.connect(lambda *_: self.changed.emit())
        self.post.valueChanged.connect(lambda *_: self.changed.emit())
        self.color.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.baseline_mode.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.apply_button = W.QPushButton("Update tone analysis")
        self.apply_button.clicked.connect(self.requested.emit)
        form.addWidget(W.QLabel("Baseline"), 1, 0)
        form.addWidget(self.baseline_mode, 1, 1, 1, 2)
        form.addWidget(self.apply_button, 1, 3, 1, 3)
        layout.addWidget(self.controls)
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(200)
        layout.addWidget(self.graphics, 1)
        self.plots, self.curves = {}, {}
        for index, (sid, _, color) in enumerate(TONE_GROUPS):
            plot = self.graphics.addPlot(row=index, col=0)
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.setLabel("left", "ΔF/F₀ (%)")
            plot.getAxis("left").setWidth(60)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            tone_window = pg.LinearRegionItem((0, TONE_DURATION_S), movable=False, pen=None,
                                              brush=(140, 149, 163, 40))
            tone_window.setZValue(-10)
            plot.addItem(tone_window, ignoreBounds=True)
            mean = plot.plot(pen=pg.mkPen(color, width=2))
            lower = plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
            upper = plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
            brush = pg.mkColor(color)
            brush.setAlpha(45)
            plot.addItem(pg.FillBetweenItem(lower, upper, brush=brush))
            self.plots[sid], self.curves[sid] = plot, (mean, lower, upper)
        first, second = self.plots.values()
        first.hideAxis("bottom")
        second.setXLink(first)
        second.setYLink(first)
        second.setLabel("bottom", "Time from tone onset", units="s")
        self.clear()

    def parameters(self) -> ToneParameters:
        return ToneParameters(self.pre.value(), self.post.value(), self.color.currentData(),
                              self.baseline_mode.currentData())

    def clear(self, message="Load a tone recording, then update the tone analysis."):
        self.result = None
        self.summary.setText(message)
        self.summary.setToolTip("")
        next(iter(self.plots.values())).setYRange(-1, 1, padding=0)
        for sid, label, _ in TONE_GROUPS:
            self.plots[sid].setTitle(f"{label} · Sound ID {sid}")
            for curve in self.curves[sid]:
                curve.setData([], [])

    def display(self, result):
        self.result = result
        exclusions = []
        limits = [0.]
        for sid, label, _ in TONE_GROUPS:
            group = result.groups[sid]
            rows = [row for row in result.trials if row["sound_id"] == sid and
                    row["fp_status"] != "outside_selected_sweep"]
            for curve, values in zip(self.curves[sid], (group.mean, group.mean - group.sem, group.mean + group.sem)):
                curve.setData(result.time_s, values, connect="finite")
                finite = values[np.isfinite(values)]
                if len(finite):
                    limits.extend((finite.min(), finite.max()))
            plot = self.plots[sid]
            plot.setTitle(f"{label} · Sound ID {sid} · {len(group.numbers)}/{len(rows)} trials included")
            excluded = exclusion_summary(rows)
            if excluded:
                exclusions.append(f"{label} · {excluded}")
        first = next(iter(self.plots.values()))
        first.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
        low, high = min(limits), max(limits)
        if low < high:
            first.setYRange(low, high, padding=.06)
        self.summary.setText(f"{result.params.fp_color.capitalize()} FP mean ± SEM · Shading marks 5 s of tone playback. "
                             + result.message)
        self.summary.setToolTip("\n".join(exclusions))


def _interior_mask(res: InfusionBleachAnalysis) -> np.ndarray:
    return (res.time_s >= res.edge_margin_s) & (res.time_s <= res.duration_s - res.edge_margin_s)


def _fit_interior_y(plot: pg.PlotItem, entries: list[tuple[np.ndarray, np.ndarray]]):
    """Fit plot Y range across interior samples from (values, interior_mask) pairs."""
    samples = [arr[mask & np.isfinite(arr)] for arr, mask in entries]
    samples = [s for s in samples if len(s)]
    if not samples:
        samples = [arr[np.isfinite(arr)] for arr, _ in entries if np.any(np.isfinite(arr))]
    if not samples:
        plot.setYRange(-1.0, 1.0, padding=0)
        return
    low = min(float(np.min(s)) for s in samples)
    high = max(float(np.max(s)) for s in samples)
    pad = max((high - low) * .12, abs(high) * .001, 1e-6)
    plot.setYRange(low - pad, high + pad, padding=0)


def _clear_plot_items(items: list[tuple[pg.PlotItem, object]]):
    for plot, item in items:
        plot.removeItem(item)
    items.clear()


def _add_syringe_markers(
    plot: pg.PlotItem,
    intervals: np.ndarray,
    origin: float,
    target: list[tuple[pg.PlotItem, object]],
    *,
    line_color: str = "#d17a20",
    span_rgba: tuple[int, int, int, int] = (239, 155, 56, 42),
    draw_spans: bool = True,
):
    for start, end in intervals:
        if draw_spans:
            span = pg.LinearRegionItem((start - origin, end - origin), movable=False,
                                       brush=span_rgba, pen=pg.mkPen(None))
            span.setZValue(-9)
            plot.addItem(span, ignoreBounds=True)
            target.append((plot, span))
        line = pg.InfiniteLine(
            start - origin,
            angle=90,
            pen=pg.mkPen(line_color, width=1.2, style=QtCore.Qt.PenStyle.DashLine),
        )
        line.setZValue(-8)
        plot.addItem(line, ignoreBounds=True)
        target.append((plot, line))


def _update_bleach_baseline_controls(panel):
    manual = panel.baseline_window.currentData() == "manual"
    panel.baseline_end.setEnabled(manual)
    if manual:
        panel.baseline_start.setToolTip("Manual baseline start time in WaveSurfer sweep seconds.")
    else:
        panel.baseline_start.setToolTip(
            "Optional baseline start offset in sweep seconds (clamped at or after filter edge). "
            "End is set automatically at the 1st usable syringe onset."
        )


def _populate_bleach_controls(panel, params, apply_text: str):
    """Build shared exponential-bleaching parameter widgets on `panel`."""
    panel.controls = W.QWidget()
    form = W.QGridLayout(panel.controls)
    form.setContentsMargins(0, 0, 0, 0)
    form.setVerticalSpacing(3)

    panel.model = W.QComboBox()
    for key, label, desc in BLEACH_MODELS:
        panel.model.addItem(label, key)
        panel.model.setItemData(panel.model.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
    panel.model.setCurrentIndex(max(0, panel.model.findData(params.model)))

    panel.color = W.QComboBox()
    panel.color.addItem("Red", "red")
    panel.color.addItem("Green", "green")
    panel.color.setCurrentIndex(max(0, panel.color.findData(params.fp_color)))

    panel.signal = W.QComboBox()
    for key, label in BLEACH_SIGNALS:
        panel.signal.addItem(label, key)
    panel.signal.setCurrentIndex(max(0, panel.signal.findData(params.signal)))

    panel.baseline_window = W.QComboBox()
    for key, label in BASELINE_WINDOW_MODES:
        panel.baseline_window.addItem(label, key)
    panel.baseline_window.setCurrentIndex(max(0, panel.baseline_window.findData(params.baseline_window)))

    panel.baseline_start = number(params.baseline_start_s, 0.0, 86400.0, " s", 2)
    panel.baseline_end = number(params.baseline_end_s, 0.01, 86400.0, " s", 2)
    panel.baseline_end.setToolTip("Manual baseline end time in WaveSurfer sweep seconds.")

    panel.time_axis = W.QComboBox()
    for key, label in TIME_AXIS_MODES:
        panel.time_axis.addItem(label, key)
    panel.time_axis.setCurrentIndex(max(0, panel.time_axis.findData(params.time_axis)))

    panel.smooth = number(params.smooth_s, 0.0, 600.0, " s", 1)
    panel.smooth.setSpecialValueText("Off")
    panel.smooth.setToolTip("Optional centered moving-average display smoothing (never alters the exponential fit).")

    panel.apply_button = W.QPushButton(apply_text)
    panel.apply_button.clicked.connect(panel.requested.emit)

    for col, (label, widget) in enumerate((("Model", panel.model), ("FP", panel.color), ("Display", panel.signal))):
        form.addWidget(W.QLabel(label), 0, col * 2)
        form.addWidget(widget, 0, col * 2 + 1)
    for col, (label, widget) in enumerate((
        ("Baseline", panel.baseline_window),
        ("Start", panel.baseline_start),
        ("End", panel.baseline_end),
    )):
        form.addWidget(W.QLabel(label), 1, col * 2)
        form.addWidget(widget, 1, col * 2 + 1)
    form.addWidget(W.QLabel("X axis"), 2, 0)
    form.addWidget(panel.time_axis, 2, 1)
    form.addWidget(W.QLabel("Smooth"), 2, 2)
    form.addWidget(panel.smooth, 2, 3)
    form.addWidget(panel.apply_button, 2, 4, 1, 2)
    for col in (1, 3, 5):
        form.setColumnStretch(col, 1)

    _update_bleach_baseline_controls(panel)
    panel.baseline_window.currentIndexChanged.connect(lambda *_: _update_bleach_baseline_controls(panel))
    for combo in (panel.model, panel.color, panel.signal, panel.baseline_window, panel.time_axis):
        combo.currentIndexChanged.connect(lambda *_: panel.changed.emit())
    for spinbox in (panel.baseline_start, panel.baseline_end, panel.smooth):
        spinbox.valueChanged.connect(lambda *_: panel.changed.emit())


class InfusionBleachComparisonPanel(W.QWidget):
    requested = QtCore.Signal()
    changed = QtCore.Signal()
    display_changed = QtCore.Signal()
    seek_requested = QtCore.Signal(float)

    def __init__(self, params: InfusionBleachComparisonParameters, parent=None):
        super().__init__(parent)
        self.result: InfusionBleachComparison | None = None
        self.drug_time_origin_s = 0.0
        self.current_time = 0.0
        self._corr_syringe_items: list[tuple[pg.PlotItem, object]] = []
        self._fit_syringe_items: list[tuple[pg.PlotItem, object]] = []

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        _populate_bleach_controls(self, params, "Fit && compare")
        layout.addWidget(self.controls)

        view_row = W.QHBoxLayout()
        view_row.setContentsMargins(0, 0, 0, 0)
        view_row.setSpacing(8)
        view_row.addWidget(W.QLabel("Inspect fit"))
        self.inspect_box = W.QComboBox()
        self.inspect_box.addItem("Drug", "drug")
        self.inspect_box.setEnabled(False)
        self.inspect_box.currentIndexChanged.connect(lambda *_: self._update_fit_view(fit_y=True))
        view_row.addWidget(self.inspect_box)
        self.show_difference = W.QCheckBox("Show Drug − Sham")
        self.show_difference.setChecked(params.show_difference)
        self.show_difference.setToolTip("Overlay Drug minus Sham on the shared overlapping time range.")
        self.show_difference.toggled.connect(self._difference_toggled)
        view_row.addWidget(self.show_difference)
        view_row.addStretch(1)
        layout.addLayout(view_row)

        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.summary.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Minimum)
        layout.addWidget(self.summary)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(250)
        self.graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.graphics.ci.setSpacing(4)
        plot_scroll = W.QScrollArea()
        plot_scroll.setWidgetResizable(True)
        plot_scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        plot_scroll.setWidget(self.graphics)
        layout.addWidget(plot_scroll, 1)

        self.corrected_plot = self.graphics.addPlot(row=0, col=0)
        self.fit_plot = self.graphics.addPlot(row=1, col=0)
        self.fit_plot.setXLink(self.corrected_plot)
        self.corrected_plot.hideAxis("bottom")

        legend_bg = dict(brush=pg.mkBrush(255, 255, 255, 220), pen=pg.mkPen("#d5dfe6"))
        self.corrected_plot.addLegend(offset=(-8, 3), colCount=3, **legend_bg)
        self.fit_plot.addLegend(offset=(-8, 3), colCount=4, **legend_bg)

        self.cursors: list[pg.InfiniteLine] = []
        for plot in (self.corrected_plot, self.fit_plot):
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(59)
            plot.getAxis("left").enableAutoSIPrefix(False)
            cursor = pg.InfiniteLine(0, angle=90, pen=pg.mkPen("#d14648", width=1), movable=False)
            plot.addItem(cursor, ignoreBounds=True)
            self.cursors.append(cursor)

        self.corrected_plot.addItem(
            pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#777777", style=QtCore.Qt.PenStyle.DashLine)),
            ignoreBounds=True,
        )
        self.infusion_zero_line = pg.InfiniteLine(
            pos=0, angle=90, pen=pg.mkPen("#d17a20", width=1.2, style=QtCore.Qt.PenStyle.DashLine)
        )
        self.infusion_zero_line.setZValue(-8)
        self.corrected_plot.addItem(self.infusion_zero_line, ignoreBounds=True)

        self.baseline_regions: list[pg.LinearRegionItem] = []
        for color in ((230, 176, 60, 32), (28, 117, 133, 24)):
            base = pg.LinearRegionItem((0, 0), movable=False, brush=color, pen=pg.mkPen(None))
            base.setZValue(-10)
            self.fit_plot.addItem(base, ignoreBounds=True)
            self.baseline_regions.append(base)
        self.edge_regions: list[pg.LinearRegionItem] = []
        for _ in range(4):
            edge = pg.LinearRegionItem((0, 0), movable=False, brush=(215, 70, 70, 26), pen=pg.mkPen(None))
            edge.setZValue(-11)
            self.fit_plot.addItem(edge, ignoreBounds=True)
            self.edge_regions.append(edge)

        self.corrected_plot.setLabel("left", "ΔF/F₀ (%)")
        self.fit_plot.setLabel("left", "Demodulated FP")
        self.fit_plot.setLabel("bottom", "Time from 1st infusion", units="s")

        self.drug_raw_curve = self.corrected_plot.plot(pen=pg.mkPen("#ad4057", width=1.4))
        self.drug_smooth_curve = self.corrected_plot.plot(pen=pg.mkPen("#821d33", width=2.2))
        self.sham_raw_curve = self.corrected_plot.plot(pen=pg.mkPen("#1c7585", width=1.4))
        self.sham_smooth_curve = self.corrected_plot.plot(pen=pg.mkPen("#0f4d59", width=2.2))
        self.diff_raw_curve = self.corrected_plot.plot(pen=pg.mkPen("#6b4c9a", width=1.4))
        self.diff_smooth_curve = self.corrected_plot.plot(pen=pg.mkPen("#492d73", width=2.2))

        self.drug_env_curve = self.fit_plot.plot(pen=pg.mkPen("#425969", width=1.0))
        self.drug_f0_curve = self.fit_plot.plot(pen=pg.mkPen("#c86d1f", width=2.0))
        self.sham_env_curve = self.fit_plot.plot(pen=pg.mkPen("#1c7585", width=1.0))
        self.sham_f0_curve = self.fit_plot.plot(pen=pg.mkPen("#117a65", width=2.0, style=QtCore.Qt.PenStyle.DashLine))

        for curve in (
            self.drug_raw_curve, self.drug_smooth_curve,
            self.sham_raw_curve, self.sham_smooth_curve,
            self.diff_raw_curve, self.diff_smooth_curve,
            self.drug_env_curve, self.drug_f0_curve,
            self.sham_env_curve, self.sham_f0_curve,
        ):
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)

        self.graphics.scene().sigMouseClicked.connect(self._clicked)
        self.clear()

    def parameters(self) -> InfusionBleachComparisonParameters:
        params = InfusionBleachComparisonParameters(
            model=self.model.currentData(),
            baseline_window=self.baseline_window.currentData(),
            baseline_start_s=self.baseline_start.value(),
            baseline_end_s=self.baseline_end.value(),
            fp_color=self.color.currentData(),
            signal=self.signal.currentData(),
            time_axis=self.time_axis.currentData(),
            smooth_s=self.smooth.value(),
            show_difference=self.show_difference.isChecked(),
        )
        params.validate()
        return params

    def clear(self, message="Load the drug sweep (and optional sham), then click Fit & compare."):
        self.result = None
        self.drug_time_origin_s = 0.0
        for curve in (
            self.drug_raw_curve, self.drug_smooth_curve,
            self.sham_raw_curve, self.sham_smooth_curve,
            self.diff_raw_curve, self.diff_smooth_curve,
            self.drug_env_curve, self.drug_f0_curve,
            self.sham_env_curve, self.sham_f0_curve,
        ):
            curve.setData([], [])
        self.infusion_zero_line.hide()
        for region in (*self.baseline_regions, *self.edge_regions):
            region.setRegion((0, 0))
            region.hide()
        _clear_plot_items(self._corr_syringe_items)
        _clear_plot_items(self._fit_syringe_items)
        self.corrected_plot.legend.clear()
        self.fit_plot.legend.clear()
        with QtCore.QSignalBlocker(self.inspect_box):
            self.inspect_box.clear()
            self.inspect_box.addItem("Drug", "drug")
            self.inspect_box.setEnabled(False)
        self.summary.setText(message)
        self.summary.setToolTip("")

    def _difference_toggled(self, *_):
        if self.result is not None:
            self.result.params = replace(self.result.params, show_difference=self.show_difference.isChecked())
            self._update_corrected_view()
            self._fit_corrected_y()
        self.display_changed.emit()

    def display(self, result: InfusionBleachComparison):
        self.result = result
        drug = result.conditions["drug"]
        sham = result.conditions.get("sham")
        self.drug_time_origin_s = drug.time_origin_s

        prev_inspect = self.inspect_box.currentData()
        with QtCore.QSignalBlocker(self.inspect_box):
            self.inspect_box.clear()
            self.inspect_box.addItem("Drug", "drug")
            if sham is not None:
                self.inspect_box.addItem("Sham", "sham")
                self.inspect_box.addItem("Both", "both")
            idx = self.inspect_box.findData(prev_inspect)
            self.inspect_box.setCurrentIndex(idx if idx >= 0 else 0)
            self.inspect_box.setEnabled(sham is not None)

        self._update_corrected_view()
        self._update_fit_view(fit_y=False)

        parts = []
        tooltip_lines = []
        for key, label, _ in CONDITIONS:
            cond = result.conditions.get(key)
            if cond is None:
                continue
            r2 = f"{cond.fit_r2:.4f}" if np.isfinite(cond.fit_r2) else "n/a"
            parts.append(f"{label}: [{cond.fit_start_s:.1f}, {cond.fit_end_s:.1f}) s · {cond.parameter_summary()} · R²={r2}")
            onset_text = f"1st infusion {cond.first_infusion_s:.3f} s" if cond.first_infusion_s is not None else "No usable syringe onset"
            tooltip_lines.append(
                f"{label} · {cond.source_h5.name} · {cond.sweep_name} · {onset_text} · RMSE={cond.fit_rmse:.4g}, R²={r2}"
            )
        header = " | ".join(parts)
        self.summary.setText(header + (f"\n{result.message}" if result.message else ""))
        if result.message:
            tooltip_lines.append(result.message)
        self.summary.setToolTip("\n".join(tooltip_lines))

        self.set_time(self.current_time)
        self.fit()

    def _update_corrected_view(self):
        res = self.result
        if res is None:
            return
        metric_name = "Z-score" if res.params.signal == "z" else "ΔF/F₀ (%)"
        self.corrected_plot.setLabel("left", metric_name)
        xlabel = "Time from 1st infusion" if res.time_axis_effective == "infusion" else "WaveSurfer time"
        self.fit_plot.setLabel("bottom", xlabel, units="s")
        self.infusion_zero_line.setVisible(res.time_axis_effective == "infusion")

        _clear_plot_items(self._corr_syringe_items)
        if res.time_axis_effective == "sweep":
            for key, line_color in (("drug", "#ad4057"), ("sham", "#1c7585")):
                cond = res.conditions.get(key)
                if cond is not None:
                    _add_syringe_markers(
                        self.corrected_plot,
                        cond.syringe_intervals,
                        cond.time_origin_s,
                        self._corr_syringe_items,
                        line_color=line_color,
                        draw_spans=False,
                    )

        self.corrected_plot.legend.clear()
        smooth_s = res.params.smooth_s
        series_specs = (
            ("drug", "Drug", self.drug_raw_curve, self.drug_smooth_curve, "#ad4057", "#821d33", (173, 64, 87, 70)),
            ("sham", "Sham", self.sham_raw_curve, self.sham_smooth_curve, "#1c7585", "#0f4d59", (28, 117, 133, 70)),
        )
        for key, label, raw_curve, smooth_curve, raw_col, sm_col, faint in series_specs:
            cond = res.conditions.get(key)
            if cond is None:
                raw_curve.setData([], [])
                smooth_curve.setData([], [])
                continue
            x = cond.time_s - cond.time_origin_s
            vals = cond.display_values
            sm_vals = cond.smoothed_display
            if sm_vals is not None:
                raw_curve.setPen(pg.mkPen(faint, width=1))
                raw_curve.setData(x, vals, connect="finite")
                smooth_curve.setPen(pg.mkPen(sm_col, width=2.2))
                smooth_curve.setData(x, sm_vals, connect="finite")
                self.corrected_plot.legend.addItem(smooth_curve, f"{label} ({smooth_s:g} s)")
            else:
                raw_curve.setPen(pg.mkPen(raw_col, width=1.4))
                raw_curve.setData(x, vals, connect="finite")
                smooth_curve.setData([], [])
                self.corrected_plot.legend.addItem(raw_curve, label)

        diff = res.difference
        if self.show_difference.isChecked() and diff is not None:
            d_vals = diff.display_values(res.params.signal)
            d_sm = diff.smoothed_display(res.params.signal)
            if d_sm is not None:
                self.diff_raw_curve.setPen(pg.mkPen((107, 76, 154, 65), width=1))
                self.diff_raw_curve.setData(diff.time_s, d_vals, connect="finite")
                self.diff_smooth_curve.setPen(pg.mkPen("#492d73", width=2.2))
                self.diff_smooth_curve.setData(diff.time_s, d_sm, connect="finite")
                self.corrected_plot.legend.addItem(self.diff_smooth_curve, f"Drug − Sham ({smooth_s:g} s)")
            else:
                self.diff_raw_curve.setPen(pg.mkPen("#6b4c9a", width=1.4))
                self.diff_raw_curve.setData(diff.time_s, d_vals, connect="finite")
                self.diff_smooth_curve.setData([], [])
                self.corrected_plot.legend.addItem(self.diff_raw_curve, "Drug − Sham")
        else:
            self.diff_raw_curve.setData([], [])
            self.diff_smooth_curve.setData([], [])

    def _update_fit_view(self, *_, fit_y: bool = True):
        res = self.result
        if res is None:
            return
        mode = self.inspect_box.currentData() or "drug"
        if mode not in ("drug", "sham", "both") or (mode in ("sham", "both") and "sham" not in res.conditions):
            mode = "drug"

        for curve in (self.drug_env_curve, self.drug_f0_curve, self.sham_env_curve, self.sham_f0_curve):
            curve.setData([], [])
        for region in (*self.baseline_regions, *self.edge_regions):
            region.setRegion((0, 0))
            region.hide()
        _clear_plot_items(self._fit_syringe_items)
        self.fit_plot.legend.clear()

        if mode in ("drug", "sham"):
            cond = res.conditions[mode]
            label = "Drug" if mode == "drug" else "Sham"
            origin = cond.time_origin_s
            x = cond.time_s - origin
            env_curve, f0_curve = ((self.drug_env_curve, self.drug_f0_curve) if mode == "drug"
                                   else (self.sham_env_curve, self.sham_f0_curve))
            env_curve.setPen(pg.mkPen("#425969", width=1.0))
            f0_curve.setPen(pg.mkPen("#c86d1f", width=2.0))
            env_curve.setData(x, cond.envelope, connect="finite")
            f0_curve.setData(x, cond.predicted_f0, connect="finite")
            self.fit_plot.legend.addItem(env_curve, f"{label} envelope")
            self.fit_plot.legend.addItem(f0_curve, f"{label} F₀")
            self.baseline_regions[0].setRegion((cond.fit_start_s - origin, cond.fit_end_s - origin))
            self.baseline_regions[0].show()
            self.edge_regions[0].setRegion((-origin, cond.edge_margin_s - origin))
            self.edge_regions[0].show()
            self.edge_regions[1].setRegion((cond.duration_s - cond.edge_margin_s - origin, cond.duration_s - origin))
            self.edge_regions[1].show()
            _add_syringe_markers(self.fit_plot, cond.syringe_intervals, origin, self._fit_syringe_items)
            self.fit_plot.setLabel("left", f"{label} FP", units=cond.fp_units)
        else:
            drug, sham = res.conditions["drug"], res.conditions["sham"]
            self.drug_env_curve.setPen(pg.mkPen("#ad4057", width=1.0))
            self.drug_f0_curve.setPen(pg.mkPen("#e66d1f", width=2.0))
            self.sham_env_curve.setPen(pg.mkPen("#1c7585", width=1.0))
            self.sham_f0_curve.setPen(pg.mkPen("#117a65", width=2.0, style=QtCore.Qt.PenStyle.DashLine))
            self.drug_env_curve.setData(drug.time_s - drug.time_origin_s, drug.envelope, connect="finite")
            self.drug_f0_curve.setData(drug.time_s - drug.time_origin_s, drug.predicted_f0, connect="finite")
            self.sham_env_curve.setData(sham.time_s - sham.time_origin_s, sham.envelope, connect="finite")
            self.sham_f0_curve.setData(sham.time_s - sham.time_origin_s, sham.predicted_f0, connect="finite")
            self.fit_plot.legend.addItem(self.drug_env_curve, "Drug env")
            self.fit_plot.legend.addItem(self.drug_f0_curve, "Drug F₀")
            self.fit_plot.legend.addItem(self.sham_env_curve, "Sham env")
            self.fit_plot.legend.addItem(self.sham_f0_curve, "Sham F₀")
            for idx, (cond, line_col) in enumerate(((drug, "#ad4057"), (sham, "#1c7585"))):
                orig = cond.time_origin_s
                self.baseline_regions[idx].setRegion((cond.fit_start_s - orig, cond.fit_end_s - orig))
                self.baseline_regions[idx].show()
                self.edge_regions[idx * 2].setRegion((-orig, cond.edge_margin_s - orig))
                self.edge_regions[idx * 2].show()
                self.edge_regions[idx * 2 + 1].setRegion(
                    (cond.duration_s - cond.edge_margin_s - orig, cond.duration_s - orig)
                )
                self.edge_regions[idx * 2 + 1].show()
                _add_syringe_markers(
                    self.fit_plot, cond.syringe_intervals, orig, self._fit_syringe_items,
                    line_color=line_col, draw_spans=False,
                )
            units = drug.fp_units if drug.fp_units == sham.fp_units else None
            self.fit_plot.setLabel("left", f"{res.params.fp_color.capitalize()} FP", units=units)

        if fit_y:
            self._fit_fit_y()

    def _fit_corrected_y(self):
        if self.result is None:
            return
        res = self.result
        entries: list[tuple[np.ndarray, np.ndarray]] = []
        for cond in res.conditions.values():
            mask = _interior_mask(cond)
            entries.append((cond.display_values, mask))
            if cond.smoothed_display is not None:
                entries.append((cond.smoothed_display, mask))
        diff = res.difference
        if self.show_difference.isChecked() and diff is not None:
            d_mask = ~diff.filter_edge
            entries.append((diff.display_values(res.params.signal), d_mask))
            d_sm = diff.smoothed_display(res.params.signal)
            if d_sm is not None:
                entries.append((d_sm, d_mask))
        _fit_interior_y(self.corrected_plot, entries)

    def _fit_fit_y(self):
        if self.result is None:
            return
        res = self.result
        mode = self.inspect_box.currentData() or "drug"
        keys: tuple[str, ...] = (
            ("drug", "sham") if (mode == "both" and "sham" in res.conditions)
            else ((mode,) if mode in res.conditions else ("drug",))
        )
        entries: list[tuple[np.ndarray, np.ndarray]] = []
        for key in keys:
            cond = res.conditions[key]
            mask = _interior_mask(cond)
            entries.append((cond.envelope, mask))
            entries.append((cond.predicted_f0, mask))
        _fit_interior_y(self.fit_plot, entries)

    def fit(self):
        if self.result is None:
            return
        x_mins = [-cond.time_origin_s for cond in self.result.conditions.values()]
        x_maxs = [cond.duration_s - cond.time_origin_s for cond in self.result.conditions.values()]
        self.corrected_plot.setXRange(min(x_mins), max(x_maxs), padding=.01)
        self._fit_corrected_y()
        self._fit_fit_y()

    def set_time(self, seconds: float):
        self.current_time = seconds
        rel = seconds - self.drug_time_origin_s
        for cursor in self.cursors:
            cursor.setValue(rel)

    def _clicked(self, event):
        if self.result is None or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        for plot in (self.corrected_plot, self.fit_plot):
            if plot.vb.sceneBoundingRect().contains(event.scenePos()):
                x = plot.vb.mapSceneToView(event.scenePos()).x()
                self.seek_requested.emit(self.drug_time_origin_s + x)
                return


class InfusionPanel(W.QWidget):
    requested = QtCore.Signal()
    changed = QtCore.Signal()
    browse_requested = QtCore.Signal()
    sham_changed = QtCore.Signal()
    bleach_requested = QtCore.Signal()
    bleach_changed = QtCore.Signal()
    bleach_display_changed = QtCore.Signal()
    seek_requested = QtCore.Signal(float)

    def __init__(self, params, bleach_params: InfusionBleachComparisonParameters | None = None, parent=None):
        super().__init__(parent)
        self.result = None
        self.sham = None
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        self.sham_controls = W.QWidget()
        sham_row = W.QHBoxLayout(self.sham_controls)
        sham_row.setContentsMargins(0, 0, 0, 0)
        sham_row.setSpacing(6)
        self.browse = W.QPushButton("Choose sham H5…")
        self.browse.clicked.connect(self.browse_requested.emit)
        self.sham_label = W.QLabel()
        self.sham_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.sham_label.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Preferred)
        self.sham_sweep = W.QComboBox()
        self.sham_sweep.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sham_sweep.setMinimumContentsLength(12)
        self.sham_sweep.currentIndexChanged.connect(lambda *_: self.sham_changed.emit())
        self.clear_sham = W.QPushButton("Clear sham")
        self.clear_sham.clicked.connect(lambda: self.set_sham(None))
        sham_row.addWidget(self.browse)
        sham_row.addWidget(self.sham_label, 2)
        sham_row.addWidget(W.QLabel("Sweep"))
        sham_row.addWidget(self.sham_sweep, 1)
        sham_row.addWidget(self.clear_sham)
        layout.addWidget(self.sham_controls)

        self.sub_tabs = W.QTabWidget()
        layout.addWidget(self.sub_tabs, 1)

        epoch_tab = W.QWidget()
        epoch_layout = W.QVBoxLayout(epoch_tab)
        epoch_layout.setContentsMargins(4, 4, 4, 4)
        epoch_layout.setSpacing(3)
        self.controls = W.QWidget()
        form = W.QGridLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        form.setVerticalSpacing(3)
        self.pre = number(params.pre_s, .01, 7200, " s")
        self.post = number(params.post_s, .01, 7200, " s")
        self.color = W.QComboBox()
        self.color.addItem("Red", "red")
        self.color.addItem("Green", "green")
        self.color.setCurrentIndex(self.color.findData(params.fp_color))
        for i, (label, control) in enumerate((("Before", self.pre), ("After", self.post), ("FP", self.color))):
            form.addWidget(W.QLabel(label), 0, i * 2)
            form.addWidget(control, 0, i * 2 + 1)
        self.baseline_mode = W.QComboBox()
        self.baseline_mode.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.baseline_mode.setMinimumContentsLength(6)
        for key, label, desc in INFUSION_BASELINE_MODES:
            self.baseline_mode.addItem(label, key)
            self.baseline_mode.setItemData(self.baseline_mode.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.baseline_mode.setCurrentIndex(max(0, self.baseline_mode.findData(params.baseline_mode)))
        self.epoch_mode = W.QComboBox()
        self.epoch_mode.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.epoch_mode.setMinimumContentsLength(7)
        for key, label in INFUSION_EPOCH_MODES:
            self.epoch_mode.addItem(label, key)
        self.epoch_mode.setCurrentIndex(max(0, self.epoch_mode.findData(params.epoch_mode)))
        self.apply_button = W.QPushButton("Update infusion comparison")
        self.apply_button.clicked.connect(self.requested.emit)
        modes = W.QHBoxLayout()
        modes.setContentsMargins(0, 0, 0, 0)
        modes.addWidget(W.QLabel("Baseline"))
        modes.addWidget(self.baseline_mode, 1)
        modes.addWidget(W.QLabel("Mode"))
        modes.addWidget(self.epoch_mode, 1)
        modes.addWidget(self.apply_button)
        form.addLayout(modes, 1, 0, 1, 6)
        for col in (1, 3, 5):
            form.setColumnStretch(col, 1)
        for control in (self.pre, self.post):
            control.valueChanged.connect(lambda *_: self.changed.emit())
        for control in (self.color, self.baseline_mode, self.epoch_mode):
            control.currentIndexChanged.connect(lambda *_: self.changed.emit())
        epoch_layout.addWidget(self.controls)

        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        epoch_layout.addWidget(self.summary)
        self.events = W.QComboBox()
        self.events.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.events.currentIndexChanged.connect(self._inspect)
        epoch_layout.addWidget(self.events)
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(240)
        self.graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.graphics.ci.setSpacing(4)
        epoch_scroll = W.QScrollArea()
        epoch_scroll.setWidgetResizable(True)
        epoch_scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        epoch_scroll.setWidget(self.graphics)
        epoch_layout.addWidget(epoch_scroll, 1)
        self.mean_plot = self.graphics.addPlot(row=0, col=0)
        self.fit_plot = self.graphics.addPlot(row=1, col=0)
        for plot in (self.mean_plot, self.fit_plot):
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.addLegend(offset=(8, 3), colCount=2)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(59)
            plot.addItem(pg.InfiniteLine(pos=0, pen=pg.mkPen("#777777", style=QtCore.Qt.PenStyle.DashLine)))
        self.fit_plot.setXLink(self.mean_plot)
        self.mean_plot.hideAxis("bottom")
        self.fit_plot.setLabel("bottom", "Time from infusion onset", units="s")
        self.mean_plot.setLabel("left", "ΔF/F₀ (%)")
        self.fit_plot.setLabel("left", "Demodulated FP")
        self.mean_curves = {}
        for key, label, color in CONDITIONS:
            mean = self.mean_plot.plot(name=label, pen=pg.mkPen(color, width=2))
            lower = self.mean_plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
            upper = self.mean_plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
            brush = pg.mkColor(color)
            brush.setAlpha(40)
            self.mean_plot.addItem(pg.FillBetweenItem(lower, upper, brush=brush))
            self.mean_curves[key] = (mean, lower, upper)
        self.fit_region = pg.LinearRegionItem((0, 0), movable=False, brush=(230, 176, 60, 32), pen=pg.mkPen(None))
        self.fit_region.setZValue(-10)
        self.fit_plot.addItem(self.fit_region, ignoreBounds=True)
        self.envelope = self.fit_plot.plot(name="Envelope", pen="#425969")
        self.f0 = self.fit_plot.plot(name="Fitted F₀", pen=pg.mkPen("#b67b22", width=2))
        for curve in (self.envelope, self.f0):
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
        self.sub_tabs.addTab(epoch_tab, "Epoch comparison")

        self.bleach_comparison = InfusionBleachComparisonPanel(
            bleach_params or InfusionBleachComparisonParameters()
        )
        self.bleach_comparison.requested.connect(self.bleach_requested.emit)
        self.bleach_comparison.changed.connect(self.bleach_changed.emit)
        self.bleach_comparison.display_changed.connect(self.bleach_display_changed.emit)
        self.bleach_comparison.seek_requested.connect(self.seek_requested.emit)
        self.sub_tabs.addTab(self.bleach_comparison, "Bleaching comparison")

        self.set_sham(None)
        self.clear()

    def set_controls_enabled(self, enabled: bool):
        self.sham_controls.setEnabled(enabled)
        self.controls.setEnabled(enabled)
        self.bleach_comparison.controls.setEnabled(enabled)

    def parameters(self):
        return InfusionParameters(self.pre.value(), self.post.value(), self.color.currentData(),
                                  self.baseline_mode.currentData(), self.epoch_mode.currentData())

    def bleach_parameters(self) -> InfusionBleachComparisonParameters:
        return self.bleach_comparison.parameters()

    def set_time(self, seconds: float):
        self.bleach_comparison.set_time(seconds)

    def fit(self):
        self.bleach_comparison.fit()

    def set_sham(self, recording):
        self.sham = recording
        with QtCore.QSignalBlocker(self.sham_sweep):
            self.sham_sweep.clear()
            if recording:
                for sweep in recording.sweeps:
                    self.sham_sweep.addItem(f"{sweep.name} · {sweep.samples / recording.fs:g} s", sweep)
        self.sham_label.setText(recording.path.name if recording else "No sham selected")
        self.sham_label.setToolTip(str(recording.path) if recording else "")
        self.sham_sweep.setEnabled(recording is not None)
        self.clear_sham.setEnabled(recording is not None)
        self.sham_changed.emit()

    def clear(self, message="Load the drug sweep, then update the infusion comparison."):
        self.result = None
        for curves in self.mean_curves.values():
            for curve in curves:
                curve.setData([], [])
        self.events.clear()
        self.events.setEnabled(False)
        self._inspect()
        self.summary.setText(message)
        self.summary.setToolTip("")

    def display(self, result):
        self.result = result
        counts, details = [], []
        with QtCore.QSignalBlocker(self.events):
            self.events.clear()
            for key, label, _ in CONDITIONS:
                condition = result.conditions.get(key)
                if condition is None:
                    continue
                dff = condition.dff
                for curve, values in zip(self.mean_curves[key], (dff.mean, dff.mean - dff.sem, dff.mean + dff.sem)):
                    curve.setData(result.time_s, values, connect="finite")
                detected = sum(row["onset_s"] > 0 for row in condition.events)
                counts.append(f"{label} {len(dff.numbers)}/{detected} · {condition.source.recording.path.name}")
                if condition.message:
                    details.append(f"{label} · {condition.message}")
                for row in condition.events:
                    status = row["fp_status"].replace("_", " ")
                    self.events.addItem(f"{label} {row['event']} · {row['onset_s']:.3f} s · {status}", (key, row))
        self.summary.setText(" | ".join(counts) + ("\n" + "\n".join(details) if details else ""))
        self.summary.setToolTip("\n".join(f"{key.capitalize()} · {value.source.recording.path} · {value.source.sweep.name}"
                                         for key, value in result.conditions.items()))
        self.events.setEnabled(self.events.count() > 0)
        self.mean_plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
        self.mean_plot.enableAutoRange(axis="y", enable=True)
        self._inspect()

    def _inspect(self, *_):
        selected = self.events.currentData()
        if self.result is None or selected is None:
            self.envelope.setData([], [])
            self.f0.setData([], [])
            self.fit_region.hide()
            return
        key, row = selected
        time, envelope, f0 = self.result.inspection(key, row)
        self.envelope.setData(time, envelope, connect="finite")
        self.f0.setData(time, f0, connect="finite")
        self.fit_region.setRegion((-self.result.params.pre_s, 0))
        self.fit_region.setVisible("f0_at_onset" in row)
        self.fit_plot.setLabel("left", "FP", units=self.result.conditions[key].source.units)
        self.fit_plot.enableAutoRange(axis="y", enable=True)


class InfusionBleachPanel(W.QWidget):
    requested = QtCore.Signal()
    changed = QtCore.Signal()
    seek_requested = QtCore.Signal(float)

    def __init__(self, params: InfusionBleachParameters, parent=None):
        super().__init__(parent)
        self.result: InfusionBleachAnalysis | None = None
        self.time_origin_s = 0.0
        self.current_time = 0.0
        self._syringe_items: list[tuple[pg.PlotItem, object]] = []

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        _populate_bleach_controls(self, params, "Fit bleaching curve")
        layout.addWidget(self.controls)

        trace_row = W.QHBoxLayout()
        trace_row.setContentsMargins(0, 0, 0, 0)
        trace_row.setSpacing(6)
        trace_row.addWidget(W.QLabel("Trace"))
        self.trace_mode = W.QComboBox()
        for key, label in (("smoothed", "Smoothed"), ("raw", "Before smoothing"), ("both", "Overlay both")):
            self.trace_mode.addItem(label, key)
        self.trace_mode.setEnabled(False)
        self.trace_mode.setToolTip("Set Smooth > 0 s and fit to switch between smoothed and before-smoothing traces.")
        self.trace_mode.currentIndexChanged.connect(lambda *_: self._update_corrected_view(fit_y=True))
        trace_row.addWidget(self.trace_mode)
        trace_row.addStretch(1)
        layout.addLayout(trace_row)

        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.summary.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Minimum)
        layout.addWidget(self.summary)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(250)
        self.graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.graphics.ci.setSpacing(4)
        plot_scroll = W.QScrollArea()
        plot_scroll.setWidgetResizable(True)
        plot_scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        plot_scroll.setWidget(self.graphics)
        layout.addWidget(plot_scroll, 1)

        self.fit_plot = self.graphics.addPlot(row=0, col=0)
        self.corrected_plot = self.graphics.addPlot(row=1, col=0)
        self.corrected_plot.setXLink(self.fit_plot)
        self.fit_plot.hideAxis("bottom")

        self.baseline_regions: list[pg.LinearRegionItem] = []
        self.edge_regions: list[pg.LinearRegionItem] = []
        self.cursors: list[pg.InfiniteLine] = []
        legend_bg = dict(brush=pg.mkBrush(255, 255, 255, 220), pen=pg.mkPen("#d5dfe6"), colCount=2)
        for index, plot in enumerate((self.fit_plot, self.corrected_plot)):
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.addLegend(offset=(-8, 3) if index == 0 else (8, 3), **legend_bg)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(59)
            plot.getAxis("left").enableAutoSIPrefix(False)
            base = pg.LinearRegionItem((0, 0), movable=False, brush=(230, 176, 60, 32), pen=pg.mkPen(None))
            base.setZValue(-10)
            plot.addItem(base, ignoreBounds=True)
            self.baseline_regions.append(base)
            for _ in range(2):
                edge = pg.LinearRegionItem((0, 0), movable=False, brush=(215, 70, 70, 28), pen=pg.mkPen(None))
                edge.setZValue(-11)
                plot.addItem(edge, ignoreBounds=True)
                self.edge_regions.append(edge)
            cursor = pg.InfiniteLine(0, angle=90, pen=pg.mkPen("#d14648", width=1), movable=False)
            plot.addItem(cursor, ignoreBounds=True)
            self.cursors.append(cursor)

        self.corrected_plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#777777", style=QtCore.Qt.PenStyle.DashLine)))
        self.fit_plot.setLabel("left", "Demodulated FP")
        self.corrected_plot.setLabel("left", "ΔF/F₀ (%)")
        self.corrected_plot.setLabel("bottom", "WaveSurfer time", units="s")

        self.envelope_curve = self.fit_plot.plot(name="Envelope", pen="#425969")
        self.f0_curve = self.fit_plot.plot(name="Fitted F₀", pen=pg.mkPen("#c86d1f", width=2))
        self.corrected_raw_curve = self.corrected_plot.plot(name="Trace", pen=pg.mkPen("#147e88", width=1.4))
        self.corrected_smooth_curve = self.corrected_plot.plot(name="Smoothed", pen=pg.mkPen("#0d5259", width=2.2))
        for curve in (self.envelope_curve, self.f0_curve, self.corrected_raw_curve, self.corrected_smooth_curve):
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)

        self.graphics.scene().sigMouseClicked.connect(self._clicked)
        self.clear()

    def parameters(self) -> InfusionBleachParameters:
        params = InfusionBleachParameters(
            model=self.model.currentData(),
            baseline_window=self.baseline_window.currentData(),
            baseline_start_s=self.baseline_start.value(),
            baseline_end_s=self.baseline_end.value(),
            fp_color=self.color.currentData(),
            signal=self.signal.currentData(),
            time_axis=self.time_axis.currentData(),
            smooth_s=self.smooth.value(),
        )
        params.validate()
        return params

    def clear(self, message="Load a recording, then click Fit bleaching curve."):
        self.result = None
        self.time_origin_s = 0.0
        self.trace_mode.setEnabled(False)
        for curve in (self.envelope_curve, self.f0_curve, self.corrected_raw_curve, self.corrected_smooth_curve):
            curve.setData([], [])
        for region in (*self.baseline_regions, *self.edge_regions):
            region.setRegion((0, 0))
            region.hide()
        _clear_plot_items(self._syringe_items)
        self.corrected_plot.legend.clear()
        self.corrected_plot.legend.addItem(self.corrected_raw_curve, "Trace")
        self.summary.setText(message)
        self.summary.setToolTip("")

    def _update_corrected_view(self, fit_y: bool = False):
        result = self.result
        if result is None:
            return
        x = result.time_s - result.time_origin_s
        display = result.display_values
        smoothed = result.smoothed_display
        metric_name = "Z-score" if result.params.signal == "z" else "ΔF/F₀ (%)"
        mode = self.trace_mode.currentData() or "smoothed"
        self.corrected_plot.legend.clear()
        if smoothed is not None and mode == "both":
            self.corrected_raw_curve.setPen(pg.mkPen((20, 126, 136, 90), width=1))
            self.corrected_raw_curve.setData(x, display, connect="finite")
            self.corrected_smooth_curve.setData(x, smoothed, connect="finite")
            self.corrected_plot.legend.addItem(self.corrected_raw_curve, f"Full-rate {metric_name}")
            self.corrected_plot.legend.addItem(self.corrected_smooth_curve, f"Smoothed ({result.params.smooth_s:g} s)")
        elif smoothed is not None and mode == "smoothed":
            self.corrected_raw_curve.setData([], [])
            self.corrected_smooth_curve.setData(x, smoothed, connect="finite")
            self.corrected_plot.legend.addItem(self.corrected_smooth_curve, f"Smoothed ({result.params.smooth_s:g} s)")
        else:
            self.corrected_raw_curve.setPen(pg.mkPen("#147e88", width=1.4))
            self.corrected_raw_curve.setData(x, display, connect="finite")
            self.corrected_smooth_curve.setData([], [])
            label = f"{metric_name} (before smoothing)" if smoothed is not None else metric_name
            self.corrected_plot.legend.addItem(self.corrected_raw_curve, label)
        if fit_y:
            mask = _interior_mask(result)
            corr_entries = []
            if smoothed is None or mode in ("raw", "both"):
                corr_entries.append((display, mask))
            if smoothed is not None and mode in ("smoothed", "both"):
                corr_entries.append((smoothed, mask))
            _fit_interior_y(self.corrected_plot, corr_entries)

    def display(self, result: InfusionBleachAnalysis):
        self.result = result
        self.time_origin_s = result.time_origin_s
        origin = result.time_origin_s
        x = result.time_s - origin

        self.envelope_curve.setData(x, result.envelope, connect="finite")
        self.f0_curve.setData(x, result.predicted_f0, connect="finite")

        metric_name = "Z-score" if result.params.signal == "z" else "ΔF/F₀ (%)"
        self.trace_mode.setEnabled(result.smoothed_display is not None)
        self._update_corrected_view(fit_y=False)

        self.fit_plot.setLabel("left", f"{result.params.fp_color.capitalize()} FP", units=result.fp_units)
        self.corrected_plot.setLabel("left", metric_name)
        xlabel = ("Time from 1st infusion"
                  if result.params.time_axis == "infusion" and result.first_infusion_s is not None
                  else "WaveSurfer time")
        self.corrected_plot.setLabel("bottom", xlabel, units="s")

        base_lo, base_hi = result.fit_start_s - origin, result.fit_end_s - origin
        for region in self.baseline_regions:
            region.setRegion((base_lo, base_hi))
            region.show()
        left_edge = (-origin, result.edge_margin_s - origin)
        right_edge = (result.duration_s - result.edge_margin_s - origin, result.duration_s - origin)
        for index, region in enumerate(self.edge_regions):
            region.setRegion(left_edge if index % 2 == 0 else right_edge)
            region.show()

        _clear_plot_items(self._syringe_items)
        for plot in (self.fit_plot, self.corrected_plot):
            _add_syringe_markers(plot, result.syringe_intervals, origin, self._syringe_items)

        r2_text = f"{result.fit_r2:.4f}" if np.isfinite(result.fit_r2) else "n/a"
        header = (
            f"Baseline [{result.fit_start_s:.2f}, {result.fit_end_s:.2f}) s ({result.fit_samples:,} samples) · "
            f"{result.parameter_summary()} · RMSE={result.fit_rmse:.4g}, R²={r2_text}"
        )
        self.summary.setText(header + (f"\n{result.message}" if result.message else ""))
        self.summary.setToolTip(
            f"{result.source_h5.name} · {result.sweep_name} · "
            f"{'1st infusion at ' + f'{result.first_infusion_s:.3f} s' if result.first_infusion_s is not None else 'No usable syringe onset'}\n"
            + (result.message or "Fit converged within tolerance.")
        )
        self.set_time(self.current_time)
        self.fit()

    def fit(self):
        if self.result is None:
            return
        origin = self.result.time_origin_s
        mask = _interior_mask(self.result)
        self.fit_plot.setXRange(-origin, self.result.duration_s - origin, padding=.01)
        _fit_interior_y(self.fit_plot, [(self.result.envelope, mask), (self.result.predicted_f0, mask)])
        mode = self.trace_mode.currentData() or "smoothed"
        smoothed = self.result.smoothed_display
        corr_entries = []
        if smoothed is None or mode in ("raw", "both"):
            corr_entries.append((self.result.display_values, mask))
        if smoothed is not None and mode in ("smoothed", "both"):
            corr_entries.append((smoothed, mask))
        _fit_interior_y(self.corrected_plot, corr_entries)

    def set_time(self, seconds: float):
        self.current_time = seconds
        rel = seconds - self.time_origin_s
        for cursor in self.cursors:
            cursor.setValue(rel)

    def _clicked(self, event):
        if self.result is None or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        for plot in (self.fit_plot, self.corrected_plot):
            if plot.vb.sceneBoundingRect().contains(event.scenePos()):
                x = plot.vb.mapSceneToView(event.scenePos()).x()
                self.seek_requested.emit(self.time_origin_s + x)
                return


class ChannelJob(QtCore.QThread):
    result = QtCore.Signal(int, object)
    failed = QtCore.Signal(int, str)

    def __init__(self, token, recording, sweep, positions, region, parent=None, roles=None):
        super().__init__(parent)
        self.args = token, recording, sweep, positions, region
        self.roles = roles

    def run(self):
        token, recording, sweep, positions, region = self.args
        try:
            traces = read_channel_traces(recording, sweep, positions, *region, cancel=self.isInterruptionRequested, roles=self.roles)
            checkpoint(self.isInterruptionRequested)
            self.result.emit(token, traces)
        except Cancelled:
            pass
        except Exception as exc:
            self.failed.emit(token, str(exc))


class ChannelPanel(W.QWidget):
    selection_changed = QtCore.Signal()
    seek_requested = QtCore.Signal(float)

    def __init__(self, selected=None, parent=None, *, graphics=None, primary=None, row_offset=0):
        super().__init__(parent)
        self.external_graphics = graphics is not None
        self.primary, self.row_offset = primary, row_offset
        self.selected = list(selected if selected is not None else [1, 2])
        self.recording = self.sweep = None
        self.roles = None
        self.worker = None
        self.token = 0
        self.pending = False
        self.stopping = False
        self.current_time = 0.
        self.region = (0., 1.)
        self.checks, self.plots, self.curves, self.cursors = {}, {}, {}, {}
        self.traces = {}
        self._rebuilding = False
        layout = W.QVBoxLayout(self)
        self.selector = W.QWidget()
        self.selector_layout = W.QGridLayout(self.selector)
        self.selector_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.selector)
        self.status = W.QLabel("Load a recording to select WaveSurfer channels.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.graphics = graphics if graphics is not None else pg.GraphicsLayoutWidget()
        if not self.external_graphics:
            scroll = W.QScrollArea()
            scroll.setWidgetResizable(True)
            self.graphics.setBackground("w")
            scroll.setWidget(self.graphics)
            layout.addWidget(scroll, 1)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(120)
        self.timer.timeout.connect(self._start)
        self.graphics.scene().sigMouseClicked.connect(self._clicked)

    def set_recording(self, recording=None, sweep=None, roles=None):
        self.invalidate()
        self.recording, self.sweep = recording, sweep
        self.roles = roles
        while self.selector_layout.count():
            item = self.selector_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.checks = {}
        if recording:
            for i, name in enumerate(recording.names):
                pos = i + 1
                control = W.QCheckBox(f"{channel_label(recording, pos, self.roles)} [{recording.units[i]}]")
                control.setToolTip(f"WaveSurfer header name: {name}. Native rate, scaled to header units.")
                control.setEnabled(i in recording.active)
                control.setChecked(pos in self.selected and i in recording.active)
                self.selector_layout.addWidget(control, i // 2, i % 2)
                control.toggled.connect(self._selection_changed)
                self.checks[pos] = control
            self.region = (0., sweep.samples / recording.fs)
        self._rebuild()

    def invalidate(self):
        self.token += 1
        self.pending = False
        self.timer.stop()
        self.traces = {}
        if self.worker:
            self.worker.requestInterruption()

    def _selection_changed(self):
        self.selected = [pos for pos, box in self.checks.items() if box.isChecked()]
        self._rebuild()
        self.selection_changed.emit()

    def _rebuild(self):
        self._rebuilding = True
        if self.external_graphics:
            for plot in self.plots.values():
                self.graphics.removeItem(plot)
        else:
            self.graphics.clear()
        self.plots, self.curves, self.cursors = {}, {}, {}
        active = [p for p, box in self.checks.items() if box.isChecked()]
        for row, pos in enumerate(active):
            plot = self.graphics.addPlot(row=row + self.row_offset, col=0)
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.setLabel("left", channel_label(self.recording, pos, self.roles), units=self.recording.units[pos - 1])
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.setLabel("bottom", "WaveSurfer time" if row == len(active) - 1 else "", units="s" if row == len(active) - 1 else None)
            if self.primary is not None:
                plot.setXLink(self.primary)
            elif row:
                plot.setXLink(self.plots[active[0]])
            curve = plot.plot(pen=pg.mkPen(pg.intColor(pos, hues=8, values=1, maxValue=165), width=1))
            cursor = pg.InfiniteLine(self.current_time, angle=90, pen="#cc5050")
            plot.addItem(cursor, ignoreBounds=True)
            self.plots[pos], self.curves[pos], self.cursors[pos] = plot, curve, cursor
        if not self.external_graphics:
            self.graphics.setMinimumHeight(max(250, len(active) * 145))
        if active:
            if self.primary is not None:
                self.region = tuple(self.primary.viewRange()[0])
            self.plots[active[0]].setXRange(*self.region, padding=0)
            self.plots[active[0]].sigXRangeChanged.connect(self._range_changed)
        self._rebuilding = False
        self.refresh()

    def _range_changed(self, plot, region):
        if not self._rebuilding:
            self.region = tuple(region)
            self.refresh()

    def refresh(self):
        self.token += 1
        if self.worker:
            self.worker.requestInterruption()
        self.pending = self.recording is not None and bool(self.plots)
        if self.pending:
            self.status.setText("Loading selected channel traces…")
            self.timer.start()
        else:
            self.status.setText("Select channels above." if self.recording else "Load a recording to select WaveSurfer channels.")

    def _start(self):
        if self.worker or not self.pending or self.stopping:
            return
        self.pending = False
        worker = ChannelJob(self.token, self.recording, self.sweep, list(self.plots), self.region, self, roles=self.roles)
        self.worker = worker
        worker.result.connect(self._received)
        worker.failed.connect(self._failed)
        worker.finished.connect(lambda: self._finished(worker))
        worker.start()

    def _received(self, token, traces):
        if token != self.token or self.stopping:
            return
        self.traces = traces
        for pos, trace in traces.items():
            self.curves[pos].setData(trace.time_s, trace.values, connect="finite")
        self.status.setText(f"{len(traces)} channel(s) · native {self.recording.fs:g} Hz samples · zoom to inspect individual samples; overview preserves minima/maxima.")

    def _failed(self, token, message):
        if token == self.token:
            self.status.setText(f"Channel display error: {message}")

    def _finished(self, worker):
        if self.worker is worker:
            self.worker = None
        worker.deleteLater()
        if self.pending and not self.stopping:
            self.timer.start()

    def set_time(self, value):
        self.current_time = value
        for cursor in self.cursors.values():
            cursor.setValue(value)

    def fit(self):
        if self.plots:
            next(iter(self.plots.values())).setXRange(0, self.sweep.samples / self.recording.fs, padding=0)
            for plot in self.plots.values():
                plot.enableAutoRange(axis="y", enable=True)

    def _clicked(self, event):
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            for plot in self.plots.values():
                if plot.vb.sceneBoundingRect().contains(event.scenePos()):
                    self.seek_requested.emit(plot.vb.mapSceneToView(event.scenePos()).x())
                    break

    def shutdown(self):
        self.stopping = True
        self.invalidate()
        return self.worker
