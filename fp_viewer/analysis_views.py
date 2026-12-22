"""Event-aligned FP and selectable WaveSurfer-channel widgets."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
from PySide6 import QtCore, QtWidgets as W
import pyqtgraph as pg

from .channels import channel_label, read_channel_traces
from .data import inspect_h5
from .epochs import (
    BASELINE_MODES,
    FP_SIGNALS,
    SpontaneousPeakInfo,
    signal_axis_label,
    signal_short_label,
)
from .gonogo import (
    GONOGO_CATEGORIES,
    GONOGO_LAYOUT_MODES,
    GoNoGoAnalysis,
    GoNoGoParameters,
)
from .infusions import (
    CONDITIONS,
    INFUSION_BASELINE_MODES,
    INFUSION_EPOCH_MODES,
    SWEEP_MULTI_INFUSION_PALETTE,
    InfusionParameters,
    SweepMultiInfusionAnalysis,
    SweepMultiInfusionParameters,
)
from .infusion_bleach import (BASELINE_WINDOW_MODES, BLEACH_MODELS, BLEACH_SIGNALS,
                              TIME_AXIS_MODES, InfusionBleachAnalysis, InfusionBleachComparison,
                              InfusionBleachComparisonParameters, InfusionBleachParameters)
from .licks import LICK_GROUPS, LickAnalysis, LickParameters
from .processing import POST_FILTERS, Cancelled, DarkBaselineInfo, checkpoint, gaussian_sigma_s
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


class DarkBaselineSelector(W.QWidget):
    """Compact selector for an optional dark-environment baseline H5 file and subtraction toggle."""
    changed = QtCore.Signal()

    def __init__(
        self,
        enabled: bool = False,
        path: str = "",
        sweep: str = "",
        default_dir: Path | str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._path: str = ""
        self._default_dir: Path | None = Path(default_dir) if default_dir else None
        self._updating = False

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(3)

        self.enabled_check = W.QCheckBox("Subtract dark env baseline")
        self.enabled_check.setToolTip(
            "Read a short WaveSurfer H5 recorded in a dark environment (same FP protocol), "
            "extract its interior mean using the active method, and subtract it from the FP envelope before analysis."
        )
        self.enabled_check.toggled.connect(self._on_changed)
        layout.addWidget(self.enabled_check)

        file_row = W.QHBoxLayout()
        file_row.setContentsMargins(0, 0, 0, 0)
        file_row.setSpacing(4)
        self.path_edit = W.QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("No dark baseline H5…")
        self.browse_button = W.QPushButton("Browse…")
        self.browse_button.clicked.connect(self._browse)
        self.clear_button = W.QPushButton("×")
        self.clear_button.setFixedWidth(24)
        self.clear_button.setToolTip("Clear dark-environment baseline file")
        self.clear_button.clicked.connect(self.clear)
        file_row.addWidget(self.path_edit, 1)
        file_row.addWidget(self.browse_button)
        file_row.addWidget(self.clear_button)
        layout.addLayout(file_row)

        self.sweep_combo = W.QComboBox()
        self.sweep_combo.setToolTip("Sweep inside the dark-environment baseline H5 file.")
        self.sweep_combo.currentIndexChanged.connect(self._on_changed)
        self.sweep_combo.hide()
        layout.addWidget(self.sweep_combo)

        self.status_label = W.QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color:#556b7a;font-size:11px;")
        self.status_label.hide()
        layout.addWidget(self.status_label)

        self.set_values(enabled, path, sweep)

    def set_default_dir(self, directory: Path | str | None) -> None:
        self._default_dir = Path(directory) if directory else None

    def is_enabled(self) -> bool:
        return bool(self.enabled_check.isChecked())

    def file_path(self) -> str:
        return self._path

    def sweep_name(self) -> str:
        if self.sweep_combo.count() > 0:
            data = self.sweep_combo.currentData()
            return str(data) if data else ""
        return ""

    def _populate_sweeps(self, path_str: str, preferred_sweep: str = "") -> None:
        self.sweep_combo.clear()
        if not path_str:
            self.sweep_combo.hide()
            return
        p = Path(path_str)
        if not p.is_file():
            if preferred_sweep:
                self.sweep_combo.addItem(preferred_sweep, preferred_sweep)
            self.sweep_combo.hide()
            self.status_label.setText(f"Missing file: {p.name}")
            self.status_label.show()
            return
        try:
            rec = inspect_h5(p)
        except (OSError, ValueError) as exc:
            self.sweep_combo.hide()
            self.status_label.setText(f"Unreadable H5: {exc}")
            self.status_label.show()
            return
        for sw in rec.sweeps:
            dur = sw.samples / rec.fs
            self.sweep_combo.addItem(f"{sw.name} ({dur:.1f} s)", sw.name)
        idx = self.sweep_combo.findData(preferred_sweep) if preferred_sweep else 0
        self.sweep_combo.setCurrentIndex(max(0, idx))
        self.sweep_combo.setVisible(len(rec.sweeps) > 1)
        if not self.status_label.text().startswith("Subtracted:"):
            self.status_label.hide()

    def set_values(self, enabled: bool, path: str, sweep: str = "") -> None:
        self._updating = True
        try:
            self._path = (path or "").strip()
            if self._path:
                p = Path(self._path)
                self.path_edit.setText(p.name)
                self.path_edit.setToolTip(str(p))
            else:
                self.path_edit.clear()
                self.path_edit.setToolTip("")
            self.clear_button.setEnabled(bool(self._path))
            self.enabled_check.setChecked(bool(enabled))
            self.status_label.clear()
            self.status_label.hide()
            self._populate_sweeps(self._path, sweep or "")
        finally:
            self._updating = False

    def set_file(self, path: Path | str, *, enable: bool = True, sweep: str = "") -> None:
        clean = str(Path(path).resolve()) if path else ""
        self._updating = True
        try:
            self._path = clean
            if clean:
                p = Path(clean)
                self.path_edit.setText(p.name)
                self.path_edit.setToolTip(str(p))
                if enable:
                    self.enabled_check.setChecked(True)
            else:
                self.path_edit.clear()
                self.path_edit.setToolTip("")
                self.enabled_check.setChecked(False)
            self.clear_button.setEnabled(bool(clean))
            self.status_label.clear()
            self.status_label.hide()
            self._populate_sweeps(clean, sweep)
        finally:
            self._updating = False
        self.changed.emit()

    def clear(self) -> None:
        if not self._path and not self.enabled_check.isChecked():
            return
        self.set_values(False, "", "")
        self.changed.emit()

    def _browse(self) -> None:
        start = ""
        if self._path and Path(self._path).parent.exists():
            start = str(Path(self._path).parent)
        elif self._default_dir and self._default_dir.exists():
            start = str(self._default_dir)
        selected, _ = W.QFileDialog.getOpenFileName(
            self,
            "Select dark-environment baseline H5",
            start,
            "WaveSurfer H5 (*.h5);;All files (*)",
        )
        if not selected:
            return
        self.set_file(selected, enable=True)

    def set_result_info(self, infos: Sequence[DarkBaselineInfo | None] | DarkBaselineInfo | None) -> None:
        if infos is None:
            items: list[DarkBaselineInfo] = []
        elif isinstance(infos, DarkBaselineInfo):
            items = [infos]
        else:
            items = [x for x in infos if x is not None]
        if not items:
            if not self._path or Path(self._path).is_file():
                self.status_label.clear()
                self.status_label.hide()
            return
        if len(items) == 1:
            info = items[0]
            text = f"Subtracted: {info.short_summary()} ({info.duration_s:.1f} s)"
        else:
            parts = [f"{info.fp_color.capitalize()} {info.short_summary()}" for info in items]
            text = "Subtracted: " + ", ".join(parts)
        tip_lines = [
            f"{info.fp_color.capitalize()} ch {info.fp_channel}: mean={info.mean:.6g}, SD={info.sd:.4g}, "
            f"median={info.median:.6g} {info.units} ({info.sample_count:,} samples from {Path(info.source_h5).name} · {info.sweep_name})"
            for info in items
        ]
        self.status_label.setText(text)
        self.status_label.setToolTip("\n".join(tip_lines))
        self.status_label.show()

    def _on_changed(self, *_) -> None:
        if self._updating:
            return
        self.changed.emit()


class PostFilterSelector(W.QWidget):
    """Compact selector for optional post-extraction Butterworth or Gaussian low-pass filtering."""
    changed = QtCore.Signal()

    def __init__(
        self,
        filter_type: str = "none",
        cutoff_hz: float = 10.0,
        order: int = 2,
        parent=None,
    ):
        super().__init__(parent)
        self._updating = False

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(3)

        top = W.QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(4)
        self.label = W.QLabel("Post LP")
        self.filter_combo = W.QComboBox()
        for key, label in POST_FILTERS:
            self.filter_combo.addItem(label, key)
        self.filter_combo.setToolTip(
            "Optional zero-phase low-pass filter applied to the extracted FP envelope before bleaching and event analyses:\n"
            "• None: keep extracted FP unchanged.\n"
            "• Butterworth: maximally flat passband and sharp roll-off (-3 dB at cutoff); best general FP noise rejection.\n"
            "• Gaussian: zero ringing / no pre-onset overshoot (-3 dB at cutoff); best for sharp transient onset shape."
        )
        self.filter_combo.currentIndexChanged.connect(self._on_changed)
        top.addWidget(self.label)
        top.addWidget(self.filter_combo, 1)
        layout.addLayout(top)

        self.params_row_widget = W.QWidget()
        params_row = W.QHBoxLayout(self.params_row_widget)
        params_row.setContentsMargins(0, 0, 0, 0)
        params_row.setSpacing(4)

        self.cutoff_spin = number(cutoff_hz, 0.05, 500.0, " Hz", 2)
        self.cutoff_spin.setToolTip(
            "Target -3 dB low-pass cutoff frequency (Hz). Must be below half the extracted FP sample rate (Nyquist)."
        )
        self.cutoff_spin.valueChanged.connect(self._on_changed)
        params_row.addWidget(self.cutoff_spin, 1)

        self.order_spin = W.QSpinBox()
        self.order_spin.setRange(1, 8)
        self.order_spin.setPrefix("ord ")
        self.order_spin.setKeyboardTracking(False)
        self.order_spin.setToolTip(
            "Per-pass Butterworth filter order (1–8). Zero-phase sosfiltfilt doubles the effective order "
            "(default 2 → effective 4th-order, 24 dB/oct)."
        )
        self.order_spin.valueChanged.connect(self._on_changed)
        params_row.addWidget(self.order_spin)

        self.sigma_label = W.QLabel()
        self.sigma_label.setStyleSheet("color:#556b7a;font-size:11px;")
        self.sigma_label.setToolTip(
            "Equivalent time-domain Gaussian standard deviation σ = sqrt(ln 2) / (2π f_c)."
        )
        params_row.addWidget(self.sigma_label)

        layout.addWidget(self.params_row_widget)
        self.set_values(filter_type, cutoff_hz, order)

    def filter_type(self) -> str:
        data = self.filter_combo.currentData()
        return str(data) if data else "none"

    def cutoff_hz(self) -> float:
        return float(self.cutoff_spin.value())

    def order(self) -> int:
        return int(self.order_spin.value())

    def _sync_visibility(self) -> None:
        ftype = self.filter_type()
        self.params_row_widget.setVisible(ftype != "none")
        self.order_spin.setVisible(ftype == "butterworth")
        self.sigma_label.setVisible(ftype == "gaussian")
        if ftype == "gaussian":
            sigma_ms = gaussian_sigma_s(self.cutoff_spin.value()) * 1e3
            self.sigma_label.setText(f"σ={sigma_ms:.1f} ms" if sigma_ms >= 10.0 else f"σ={sigma_ms:.2f} ms")

    def set_values(self, filter_type: str, cutoff_hz: float, order: int = 2) -> None:
        self._updating = True
        try:
            idx = self.filter_combo.findData(filter_type)
            self.filter_combo.setCurrentIndex(max(0, idx))
            self.cutoff_spin.setValue(float(cutoff_hz))
            self.order_spin.setValue(int(order))
            self._sync_visibility()
        finally:
            self._updating = False

    def _on_changed(self, *_) -> None:
        self._sync_visibility()
        if not self._updating:
            self.changed.emit()


class SpontPeakConfigRow(W.QWidget):
    """Compact conditional parameter bar for top-P% baseline spontaneous-peak normalization."""
    changed = QtCore.Signal()

    def __init__(
        self,
        min_height_pct: float = 0.2,
        top_pct: float = 10.0,
        min_distance_s: float = 0.2,
        parent=None,
    ):
        super().__init__(parent)
        self._updating = False
        row = W.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        self.min_height = number(min_height_pct, 0.001, 100.0, " %", 2)
        self.min_height.setMinimumWidth(58)
        self.min_height.setToolTip("Minimum local baseline peak amplitude (% ΔF/F₀; default 0.2%).")

        self.top_pct = number(top_pct, 1.0, 100.0, " %", 1)
        self.top_pct.setMinimumWidth(54)
        self.top_pct.setToolTip("Top percentage of baseline spontaneous peaks averaged to form A_spont (default 10%).")

        self.min_distance = number(min_distance_s, 0.0, 60.0, " s", 2)
        self.min_distance.setMinimumWidth(56)
        self.min_distance.setToolTip(
            "Minimum spacing between detected baseline peaks (s). Set 0 s for unfiltered local maxima."
        )

        for lbl, ctrl in (("Min ≥", self.min_height), ("Top", self.top_pct), ("Dist", self.min_distance)):
            row.addWidget(W.QLabel(lbl))
            row.addWidget(ctrl, 1)
            ctrl.valueChanged.connect(self._on_changed)

    def values(self) -> tuple[float, float, float]:
        return (
            float(self.min_height.value()),
            float(self.top_pct.value()),
            float(self.min_distance.value()),
        )

    def set_values(self, min_height_pct: float, top_pct: float, min_distance_s: float) -> None:
        self._updating = True
        try:
            self.min_height.setValue(float(min_height_pct))
            self.top_pct.setValue(float(top_pct))
            self.min_distance.setValue(float(min_distance_s))
        finally:
            self._updating = False

    def bind_signal(self, combo: W.QComboBox) -> None:
        def _sync(*_):
            self.setVisible(combo.currentData() == "spont_peak")

        _sync()
        combo.currentIndexChanged.connect(_sync)

    def _on_changed(self, *_) -> None:
        if not self._updating:
            self.changed.emit()


def _add_spont_peak_markers(
    plot: pg.PlotItem,
    info: SpontaneousPeakInfo | None,
    origin_s: float,
    y_all: np.ndarray | None,
    items: list[tuple[pg.PlotItem, object]],
    *,
    show_legend: bool = True,
    ref_line_y: float | None = None,
) -> None:
    """Overlay detected baseline spontaneous peaks and highlighted top-P% markers on `plot`."""
    if ref_line_y is not None:
        ref_line = pg.InfiniteLine(
            pos=float(ref_line_y),
            angle=0,
            pen=pg.mkPen("#c43e52", width=1.1, style=QtCore.Qt.PenStyle.DotLine),
        )
        ref_line.setZValue(-5)
        plot.addItem(ref_line, ignoreBounds=True)
        items.append((plot, ref_line))
    if info is None or not info.usable or y_all is None or not len(info.peak_times_s):
        return
    x_all = info.peak_times_s - float(origin_s)
    top = info.top_mask
    other = ~top
    if np.any(other):
        other_scatter = pg.ScatterPlotItem(
            x=x_all[other],
            y=y_all[other],
            size=4.5,
            brush=pg.mkBrush(130, 145, 160, 125),
            pen=pg.mkPen(None),
        )
        other_scatter.setZValue(6)
        plot.addItem(other_scatter)
        items.append((plot, other_scatter))
    if np.any(top):
        top_scatter = pg.ScatterPlotItem(
            x=x_all[top],
            y=y_all[top],
            size=7.5,
            brush=pg.mkBrush("#d93848"),
            pen=pg.mkPen("#ffffff", width=0.9),
            symbol="o",
        )
        top_scatter.setZValue(7)
        plot.addItem(top_scatter)
        items.append((plot, top_scatter))
        if show_legend and plot.legend is not None:
            plot.legend.addItem(
                top_scatter,
                f"Top {info.top_pct:g}% peaks ({info.n_top_peaks}/{info.n_peaks}, A_spont={info.a_ref_pct:.3g}%)",
            )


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
        for value, label in FP_SIGNALS:
            self.signal.addItem(label, value)
        self.signal.setCurrentIndex(max(0, self.signal.findData(params.signal)))
        self.spont_config = SpontPeakConfigRow(
            params.spont_min_height_pct, params.spont_top_pct, params.spont_min_distance_s
        )
        self.spont_config.bind_signal(self.signal)
        self.spont_config.changed.connect(self.changed.emit)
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
        form.addWidget(self.spont_config, 4, 0, 1, 4)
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
        self.spont_ref_line = pg.InfiniteLine(
            pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)
        )
        self.spont_ref_line.setZValue(-5)
        self.spont_ref_line.hide()
        self.fp_plot.addItem(self.spont_ref_line, ignoreBounds=True)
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
        min_h, top_p, dist_s = self.spont_config.values()
        result = RewardParameters(self.source.currentData(), self.signal.currentData(),
                                  self.pre.value(), self.post.value(), self.threshold.value(), self.bin_width.value(),
                                  self.fp_color.currentData(), self.baseline_mode.currentData(),
                                  spont_min_height_pct=min_h, spont_top_pct=top_p, spont_min_distance_s=dist_s)
        result.validate()
        return result

    def set_sweep_bleach_active(self, active: bool) -> None:
        self.baseline_mode.setEnabled(not active)
        self.baseline_mode.setToolTip(
            "Whole-sweep exponential bleach detrending is enabled in Processing; events use constant "
            "pre-event mean baseline (0%). Uncheck 'Exp bleach detrend (events)' to use per-trial baseline fitting."
            if active else ""
        )

    def clear(self, message="Load a recording to calculate reward-triggered responses."):
        for curve in (self.mean_curve, self.lower, self.upper):
            curve.setData([], [])
        self.spont_ref_line.hide()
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
        signal_label = signal_axis_label(result.params.signal)
        self.fp_plot.setLabel("left", signal_label)
        self.spont_ref_line.setVisible(result.params.signal == "spont_peak")
        self.fp_plot.setTitle(f"{result.params.fp_color.capitalize()} {signal_label} ± SEM · {included}/{total} trials")
        lick_parts = [f"{detected} detected", f"{no_lick} no lick"]
        if qc_excl_lick:
            lick_parts.append(f"{qc_excl_lick} QC excluded")
        lick_parts.append(f"{missing} unavailable")
        self.lick_plot.setTitle(f"First lick ≥ {result.params.lick_threshold_v:g} V · " + ", ".join(lick_parts))
        self.fp_plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
        self.fp_plot.enableAutoRange(axis="y", enable=True)
        self.lick_plot.setYRange(0, max(1, int(np.max(result.lick_counts, initial=0))) * 1.15, padding=0)
        qc_excl_fp = sum(
            bool(t.get("qc_excluded"))
            and (t.get("auto_z_status") if result.z is not None else t.get("auto_fp_status")) == "included"
            for t in result.trials
        )
        qc_note = f" ({qc_excl_fp} by QC)." if qc_excl_fp else "."
        spont_note = f" {result.spont_info.short_summary()}." if result.spont_info is not None else ""
        self.summary.setText(f"{result.source_label}. {total - included} FP trials excluded{qc_note}{spont_note} " + result.message)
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
        self.signal = W.QComboBox()
        for value, label in FP_SIGNALS:
            self.signal.addItem(label, value)
        self.signal.setCurrentIndex(max(0, self.signal.findData(params.signal)))
        self.signal.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.spont_config = SpontPeakConfigRow(
            params.spont_min_height_pct, params.spont_top_pct, params.spont_min_distance_s
        )
        self.spont_config.bind_signal(self.signal)
        self.spont_config.changed.connect(self.changed.emit)
        for control in (self.pre, self.post, self.quiet):
            control.setMinimumWidth(62)
            control.valueChanged.connect(lambda *_: self.changed.emit())
        form.addWidget(W.QLabel("Pre"), 0, 0)
        form.addWidget(self.pre, 0, 1)
        form.addWidget(W.QLabel("Post"), 0, 2)
        form.addWidget(self.post, 0, 3)
        form.addWidget(W.QLabel("Quiet"), 1, 0)
        form.addWidget(self.quiet, 1, 1)
        form.addWidget(W.QLabel("Display"), 1, 2)
        form.addWidget(self.signal, 1, 3)
        self.apply_button = W.QPushButton("Update lick")
        self.apply_button.setToolTip("Recalculate lick-aligned FP averages")
        self.apply_button.clicked.connect(self.requested.emit)
        form.addWidget(self.spont_config, 2, 0, 1, 4)
        form.addWidget(self.apply_button, 3, 0, 1, 4)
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
        self.plots, self.curves, self.bands, self.spont_ref_lines = {}, {}, {}, {}
        for row, (key, _, color) in enumerate(LICK_GROUPS):
            plot = self.graphics.addPlot(row=row, col=0)
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(52)
            plot.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen("#a64a40", style=QtCore.Qt.PenStyle.DashLine)))
            ref_line = pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine))
            ref_line.setZValue(-5)
            ref_line.hide()
            plot.addItem(ref_line, ignoreBounds=True)
            self.spont_ref_lines[key] = ref_line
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
        min_h, top_p, dist_s = self.spont_config.values()
        return LickParameters(
            self.pre.value(), self.post.value(), self.quiet.value(), self.signal.currentData(),
            spont_min_height_pct=min_h, spont_top_pct=top_p, spont_min_distance_s=dist_s,
        )

    def clear(self, message="Load a recording to calculate lick-aligned FP."):
        for key, title, _ in LICK_GROUPS:
            for curve in self.curves[key]:
                curve.setData([], [])
            self.spont_ref_lines[key].hide()
            self.plots[key].setTitle(title)
            self.plots[key].setYRange(-1, 1, padding=0)
        self.summary.setText(message)

    def display(self, result: LickAnalysis):
        messages = []
        signal = signal_axis_label(result.params.signal)
        for key, title, _ in LICK_GROUPS:
            group = result.groups[key]
            display = group.display
            for curve, data in zip(self.curves[key], (display.mean, display.mean - display.sem,
                                                     display.mean + display.sem)):
                curve.setData(result.time_s, data, connect="finite")
            n, detected = len(display.numbers), group.detected
            self.plots[key].setLabel("left", signal)
            self.spont_ref_lines[key].setVisible(result.params.signal == "spont_peak")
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
            bool(row.get("qc_excluded"))
            and (row.get("auto_z_status") if group.z is not None else row.get("auto_fp_status")) == "included"
            for group in result.groups.values()
            for row in group.events
        )
        parts = [
            f"{p.fp_color.capitalize()} {signal} ± SEM · Piezo ≥ {p.lick_threshold_v:g} V. "
            f"{masked} bouts excluded by reward windows."
        ]
        if qc_excl:
            parts.append(f"{qc_excl} excluded by QC.")
        if result.spont_info is not None:
            parts.append(f"{result.spont_info.short_summary()}.")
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
        self.signal = W.QComboBox()
        for value, label in FP_SIGNALS:
            self.signal.addItem(label, value)
        self.signal.setCurrentIndex(max(0, self.signal.findData(params.signal)))
        self.spont_config = SpontPeakConfigRow(
            params.spont_min_height_pct, params.spont_top_pct, params.spont_min_distance_s
        )
        self.spont_config.bind_signal(self.signal)
        self.spont_config.changed.connect(self.changed.emit)
        self.baseline_mode = W.QComboBox()
        self.baseline_mode.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.baseline_mode.setMinimumContentsLength(8)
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
        self.signal.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.baseline_mode.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.apply_button = W.QPushButton("Update tone analysis")
        self.apply_button.clicked.connect(self.requested.emit)
        form.addWidget(W.QLabel("Display"), 1, 0)
        form.addWidget(self.signal, 1, 1)
        form.addWidget(W.QLabel("Baseline"), 1, 2)
        form.addWidget(self.baseline_mode, 1, 3)
        form.addWidget(self.apply_button, 1, 4, 1, 2)
        form.addWidget(self.spont_config, 2, 0, 1, 6)
        for col in (1, 3, 5):
            form.setColumnStretch(col, 1)
        layout.addWidget(self.controls)
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(200)
        layout.addWidget(self.graphics, 1)
        self.plots, self.curves, self.spont_ref_lines = {}, {}, {}
        for index, (sid, _, color) in enumerate(TONE_GROUPS):
            plot = self.graphics.addPlot(row=index, col=0)
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.setLabel("left", "ΔF/F₀ (%)")
            ref_line = pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine))
            ref_line.setZValue(-5)
            ref_line.hide()
            plot.addItem(ref_line, ignoreBounds=True)
            self.spont_ref_lines[sid] = ref_line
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
        min_h, top_p, dist_s = self.spont_config.values()
        return ToneParameters(self.pre.value(), self.post.value(), self.color.currentData(),
                              self.baseline_mode.currentData(), self.signal.currentData(),
                              spont_min_height_pct=min_h, spont_top_pct=top_p, spont_min_distance_s=dist_s)

    def set_sweep_bleach_active(self, active: bool) -> None:
        self.baseline_mode.setEnabled(not active)
        self.baseline_mode.setToolTip(
            "Whole-sweep exponential bleach detrending is enabled in Processing; events use constant "
            "pre-event mean baseline (0%). Uncheck 'Exp bleach detrend (events)' to use per-trial baseline fitting."
            if active else ""
        )

    def clear(self, message="Load a tone recording, then update the tone analysis."):
        self.result = None
        self.summary.setText(message)
        self.summary.setToolTip("")
        next(iter(self.plots.values())).setYRange(-1, 1, padding=0)
        for sid, label, _ in TONE_GROUPS:
            self.plots[sid].setTitle(f"{label} · Sound ID {sid}")
            self.spont_ref_lines[sid].hide()
            for curve in self.curves[sid]:
                curve.setData([], [])

    def display(self, result):
        self.result = result
        use_z = result.z_groups is not None
        signal_label = signal_axis_label(result.params.signal)
        exclusions = []
        limits = [0.]
        for sid, label, _ in TONE_GROUPS:
            group = result.display_groups[sid]
            rows = [row for row in result.trials if row["sound_id"] == sid and
                    row["fp_status"] != "outside_selected_sweep"]
            for curve, values in zip(self.curves[sid], (group.mean, group.mean - group.sem, group.mean + group.sem)):
                curve.setData(result.time_s, values, connect="finite")
                finite = values[np.isfinite(values)]
                if len(finite):
                    limits.extend((finite.min(), finite.max()))
            plot = self.plots[sid]
            plot.setLabel("left", signal_label)
            self.spont_ref_lines[sid].setVisible(result.params.signal == "spont_peak")
            plot.setTitle(f"{label} · Sound ID {sid} · {len(group.numbers)}/{len(rows)} trials included")
            excluded = exclusion_summary(rows, use_z)
            if excluded:
                exclusions.append(f"{label} · {excluded}")
        first = next(iter(self.plots.values()))
        first.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
        low, high = min(limits), max(limits)
        if low < high:
            first.setYRange(low, high, padding=.06)
        else:
            first.setYRange(-1, 1, padding=0)
        spont_note = f" {result.spont_info.short_summary()}." if result.spont_info is not None else ""
        self.summary.setText(f"{result.params.fp_color.capitalize()} {signal_label} mean ± SEM · Shading marks 5 s of tone playback.{spont_note} "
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
    mode = panel.baseline_window.currentData()
    rel = mode == "before_infusion"
    manual = mode == "manual"
    panel._baseline_start_stack.setCurrentIndex(1 if rel else 0)
    panel._baseline_end_stack.setCurrentIndex(1 if rel else 0)
    panel._baseline_start_label.setText("Pre start" if rel else "Start")
    panel._baseline_end_label.setText("Pre end" if rel else "End")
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
    panel.baseline_window.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    panel.baseline_window.setMinimumContentsLength(10)
    for key, label in BASELINE_WINDOW_MODES:
        panel.baseline_window.addItem(label, key)
    panel.baseline_window.setCurrentIndex(max(0, panel.baseline_window.findData(params.baseline_window)))

    panel.baseline_start = number(params.baseline_start_s, 0.0, 86400.0, " s", 2)
    panel.baseline_end = number(params.baseline_end_s, 0.01, 86400.0, " s", 2)
    panel.baseline_end.setToolTip("Manual baseline end time in WaveSurfer sweep seconds.")
    panel.baseline_rel_start = number(params.baseline_rel_start_s, -86400.0, -0.01, " s", 2)
    panel.baseline_rel_start.setToolTip(
        "Baseline start relative to 1st infusion onset (negative seconds, e.g. −600 s = 10 min before 1st infusion)."
    )
    panel.baseline_rel_end = number(params.baseline_rel_end_s, -86400.0, 0.0, " s", 2)
    panel.baseline_rel_end.setToolTip(
        "Baseline end relative to 1st infusion onset (0 s = at 1st infusion onset; e.g. −30 s stops 30 s before infusion)."
    )
    panel._baseline_start_stack = W.QStackedWidget()
    panel._baseline_start_stack.addWidget(panel.baseline_start)
    panel._baseline_start_stack.addWidget(panel.baseline_rel_start)
    panel._baseline_end_stack = W.QStackedWidget()
    panel._baseline_end_stack.addWidget(panel.baseline_end)
    panel._baseline_end_stack.addWidget(panel.baseline_rel_end)
    panel._baseline_start_label = W.QLabel("Start")
    panel._baseline_end_label = W.QLabel("End")

    panel.time_axis = W.QComboBox()
    for key, label in TIME_AXIS_MODES:
        panel.time_axis.addItem(label, key)
    panel.time_axis.setCurrentIndex(max(0, panel.time_axis.findData(params.time_axis)))

    panel.smooth = number(params.smooth_s, 0.0, 600.0, " s", 1)
    panel.smooth.setSpecialValueText("Off")
    panel.smooth.setToolTip("Optional centered moving-average display smoothing (never alters the exponential fit).")

    panel.apply_button = W.QPushButton(apply_text)
    panel.apply_button.clicked.connect(panel.requested.emit)
    panel.spont_config = SpontPeakConfigRow(
        params.spont_min_height_pct, params.spont_top_pct, params.spont_min_distance_s
    )
    panel.spont_config.bind_signal(panel.signal)
    panel.spont_config.changed.connect(panel.changed.emit)

    for col, (label, widget) in enumerate((("Model", panel.model), ("FP", panel.color), ("Display", panel.signal))):
        form.addWidget(W.QLabel(label), 0, col * 2)
        form.addWidget(widget, 0, col * 2 + 1)
    form.addWidget(W.QLabel("Baseline"), 1, 0)
    form.addWidget(panel.baseline_window, 1, 1)
    form.addWidget(panel._baseline_start_label, 1, 2)
    form.addWidget(panel._baseline_start_stack, 1, 3)
    form.addWidget(panel._baseline_end_label, 1, 4)
    form.addWidget(panel._baseline_end_stack, 1, 5)
    form.addWidget(W.QLabel("X axis"), 2, 0)
    form.addWidget(panel.time_axis, 2, 1)
    form.addWidget(W.QLabel("Smooth"), 2, 2)
    form.addWidget(panel.smooth, 2, 3)
    form.addWidget(panel.apply_button, 2, 4, 1, 2)
    form.addWidget(panel.spont_config, 3, 0, 1, 6)
    for col in (1, 3, 5):
        form.setColumnStretch(col, 1)

    _update_bleach_baseline_controls(panel)
    panel.baseline_window.currentIndexChanged.connect(lambda *_: _update_bleach_baseline_controls(panel))
    for combo in (panel.model, panel.color, panel.signal, panel.baseline_window, panel.time_axis):
        combo.currentIndexChanged.connect(lambda *_: panel.changed.emit())
    for spinbox in (panel.baseline_start, panel.baseline_end, panel.baseline_rel_start, panel.baseline_rel_end, panel.smooth):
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
        self.graphics.setMinimumHeight(215)
        self.graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.graphics.ci.setSpacing(2)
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
        self.fit_plot.setLabel("left", "Extracted FP")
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
        min_h, top_p, dist_s = self.spont_config.values()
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
            baseline_rel_start_s=self.baseline_rel_start.value(),
            baseline_rel_end_s=self.baseline_rel_end.value(),
            spont_min_height_pct=min_h,
            spont_top_pct=top_p,
            spont_min_distance_s=dist_s,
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
        metric_name = signal_axis_label(res.params.signal)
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
        self.fit_plot.setLabel("left", "Extracted FP")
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
        self._peak_items: list[tuple[pg.PlotItem, object]] = []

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
        self.graphics.setMinimumHeight(215)
        self.graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.graphics.ci.setSpacing(2)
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
        self.fit_plot.setLabel("left", "Extracted FP")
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
        min_h, top_p, dist_s = self.spont_config.values()
        params = InfusionBleachParameters(
            model=self.model.currentData(),
            baseline_window=self.baseline_window.currentData(),
            baseline_start_s=self.baseline_start.value(),
            baseline_end_s=self.baseline_end.value(),
            fp_color=self.color.currentData(),
            signal=self.signal.currentData(),
            time_axis=self.time_axis.currentData(),
            smooth_s=self.smooth.value(),
            baseline_rel_start_s=self.baseline_rel_start.value(),
            baseline_rel_end_s=self.baseline_rel_end.value(),
            spont_min_height_pct=min_h,
            spont_top_pct=top_p,
            spont_min_distance_s=dist_s,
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
        _clear_plot_items(self._peak_items)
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
        metric_name = signal_short_label(result.params.signal)
        mode = self.trace_mode.currentData() or "smoothed"
        self.corrected_plot.legend.clear()
        _clear_plot_items(self._peak_items)
        self.fit_plot.legend.clear()
        self.fit_plot.legend.addItem(self.envelope_curve, "Envelope")
        self.fit_plot.legend.addItem(self.f0_curve, "Fitted F₀")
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
        if result.params.signal == "spont_peak":
            sp = result.spont_info
            if sp is not None and sp.usable and len(sp.peak_times_s):
                env_y = np.interp(sp.peak_times_s, result.time_s, result.envelope)
                _add_spont_peak_markers(
                    self.fit_plot, sp, result.time_origin_s, env_y, self._peak_items, show_legend=True
                )
                norm_y = sp.peak_values_pct / float(sp.a_ref_pct)
                _add_spont_peak_markers(
                    self.corrected_plot, sp, result.time_origin_s, norm_y, self._peak_items,
                    show_legend=True, ref_line_y=1.0,
                )
            else:
                _add_spont_peak_markers(
                    self.corrected_plot, None, result.time_origin_s, None, self._peak_items,
                    show_legend=False, ref_line_y=1.0,
                )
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

        metric_name = signal_axis_label(result.params.signal)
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
        spont_part = (
            f" · {result.spont_info.short_summary()}"
            if (result.params.signal == "spont_peak" and result.spont_info is not None)
            else ""
        )
        header = (
            f"Baseline [{result.fit_start_s:.2f}, {result.fit_end_s:.2f}) s ({result.fit_samples:,} samples) · "
            f"{result.parameter_summary()} · RMSE={result.fit_rmse:.4g}, R²={r2_text}{spont_part}"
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


class SweepMultiInfusionPanel(W.QWidget):
    """Single-sweep multiple-infusion analysis panel aligned to native syringe pump onsets."""

    requested = QtCore.Signal()
    changed = QtCore.Signal()
    display_changed = QtCore.Signal()
    seek_requested = QtCore.Signal(float)

    def __init__(self, params: SweepMultiInfusionParameters, parent=None):
        super().__init__(parent)
        self.result: SweepMultiInfusionAnalysis | None = None
        self.current_time = 0.0
        self._inspected_onset_s: float | None = None
        self._individual_curves: list[pg.PlotDataItem] = []
        self._neighbor_items: list[tuple[pg.PlotItem, object]] = []

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        self.controls = W.QWidget()
        form = W.QGridLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(3)

        self.pre = number(params.pre_s, 0.01, 7200.0, " s")
        self.pre.setToolTip("Pre-infusion baseline period before each syringe onset (default 60 s = 1 min).")
        self.post = number(params.post_s, 0.01, 7200.0, " s")
        self.post.setToolTip("Post-infusion recording period after each syringe onset (default 600 s = 10 min).")

        self.color = W.QComboBox()
        self.color.addItem("Red", "red")
        self.color.addItem("Green", "green")
        self.color.setCurrentIndex(max(0, self.color.findData(params.fp_color)))

        self.signal = W.QComboBox()
        for value, label in FP_SIGNALS:
            self.signal.addItem(label, value)
        self.signal.setCurrentIndex(max(0, self.signal.findData(params.signal)))
        self.spont_config = SpontPeakConfigRow(
            params.spont_min_height_pct, params.spont_top_pct, params.spont_min_distance_s
        )
        self.spont_config.bind_signal(self.signal)
        self.spont_config.changed.connect(self.changed.emit)

        self.baseline_mode = W.QComboBox()
        self.baseline_mode.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.baseline_mode.setMinimumContentsLength(7)
        for key, label, desc in INFUSION_BASELINE_MODES:
            self.baseline_mode.addItem(label, key)
            self.baseline_mode.setItemData(self.baseline_mode.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.baseline_mode.setCurrentIndex(max(0, self.baseline_mode.findData(params.baseline_mode)))

        self.smooth = number(params.smooth_s, 0.0, 600.0, " s", 1)
        self.smooth.setSpecialValueText("Off")
        self.smooth.setToolTip("Optional centered moving-average display smoothing (never alters F₀ fits or Z-score baselines).")

        self.allow_overlap = W.QCheckBox("Allow overlap")
        self.allow_overlap.setChecked(params.allow_overlap)
        self.allow_overlap.setToolTip(
            "Allow a baseline window to overlap the previous infusion's recording period "
            "and allow recording periods to extend past subsequent infusions."
        )

        self.apply_button = W.QPushButton("Update infusions")
        self.apply_button.clicked.connect(self.requested.emit)

        for col, (lbl, ctrl) in enumerate((
            ("Baseline", self.pre),
            ("Recording", self.post),
            ("FP", self.color),
            ("Display", self.signal),
        )):
            form.addWidget(W.QLabel(lbl), 0, col * 2)
            form.addWidget(ctrl, 0, col * 2 + 1)

        form.addWidget(W.QLabel("Baseline fit"), 1, 0)
        form.addWidget(self.baseline_mode, 1, 1)
        form.addWidget(W.QLabel("Smooth"), 1, 2)
        form.addWidget(self.smooth, 1, 3)
        form.addWidget(self.allow_overlap, 1, 4, 1, 2)
        form.addWidget(self.apply_button, 1, 6, 1, 2)
        form.addWidget(self.spont_config, 2, 0, 1, 8)
        for col in (1, 3, 5, 7):
            form.setColumnStretch(col, 1)

        for ctrl in (self.pre, self.post, self.smooth):
            ctrl.valueChanged.connect(lambda *_: self.changed.emit())
        for combo in (self.color, self.signal, self.baseline_mode):
            combo.currentIndexChanged.connect(lambda *_: self.changed.emit())
        self.allow_overlap.toggled.connect(lambda *_: self.changed.emit())
        layout.addWidget(self.controls)

        view_row = W.QHBoxLayout()
        view_row.setContentsMargins(0, 0, 0, 0)
        view_row.setSpacing(6)
        self.show_individual = W.QCheckBox("Individual")
        self.show_individual.setChecked(params.show_individual)
        self.show_individual.setToolTip("Overlay individual infusion traces alongside Mean ± SEM.")
        self.show_individual.toggled.connect(self._display_option_changed)
        view_row.addWidget(self.show_individual)

        view_row.addWidget(W.QLabel("Trace"))
        self.trace_mode = W.QComboBox()
        for key, label in (("smoothed", "Smoothed"), ("raw", "Before smoothing"), ("both", "Overlay both")):
            self.trace_mode.addItem(label, key)
        self.trace_mode.setCurrentIndex(max(0, self.trace_mode.findData(params.trace_display)))
        self.trace_mode.setEnabled(False)
        self.trace_mode.setToolTip("Set Smooth > 0 s and update to switch between smoothed and before-smoothing traces.")
        self.trace_mode.currentIndexChanged.connect(self._display_option_changed)
        view_row.addWidget(self.trace_mode)

        view_row.addWidget(W.QLabel("Inspect"))
        self.events = W.QComboBox()
        self.events.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.events.setMinimumContentsLength(12)
        self.events.setEnabled(False)
        self.events.currentIndexChanged.connect(self._inspect)
        view_row.addWidget(self.events, 1)

        self.seek_button = W.QPushButton("Seek onset")
        self.seek_button.setEnabled(False)
        self.seek_button.setToolTip("Jump playback cursor and cameras to the inspected infusion onset.")
        self.seek_button.clicked.connect(self._seek_inspected_onset)
        view_row.addWidget(self.seek_button)
        layout.addLayout(view_row)

        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.summary.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Minimum)
        layout.addWidget(self.summary)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(215)
        self.graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.graphics.ci.setSpacing(2)
        plot_scroll = W.QScrollArea()
        plot_scroll.setWidgetResizable(True)
        plot_scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        plot_scroll.setWidget(self.graphics)
        layout.addWidget(plot_scroll, 1)

        self.mean_plot = self.graphics.addPlot(row=0, col=0)
        self.fit_plot = self.graphics.addPlot(row=1, col=0)
        self.fit_plot.setXLink(self.mean_plot)
        self.mean_plot.hideAxis("bottom")

        legend_bg = dict(
            brush=pg.mkBrush(255, 255, 255, 215),
            pen=pg.mkPen("#d5dfe6"),
            verSpacing=-4,
            horSpacing=8,
            labelTextSize="8pt",
        )
        self.mean_plot.addLegend(offset=(-6, 2), colCount=6, **legend_bg)
        self.fit_plot.addLegend(offset=(-6, 2), colCount=2, **legend_bg)

        self.cursors: list[pg.InfiniteLine] = []
        for plot in (self.mean_plot, self.fit_plot):
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(59)
            plot.getAxis("left").enableAutoSIPrefix(False)
            onset_line = pg.InfiniteLine(
                pos=0, angle=90, pen=pg.mkPen("#d17a20", width=1.2, style=QtCore.Qt.PenStyle.DashLine)
            )
            onset_line.setZValue(-8)
            plot.addItem(onset_line, ignoreBounds=True)
            cursor = pg.InfiniteLine(0, angle=90, pen=pg.mkPen("#d14648", width=1), movable=False)
            cursor.hide()
            plot.addItem(cursor, ignoreBounds=True)
            self.cursors.append(cursor)

        self.mean_plot.addItem(
            pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#777777", style=QtCore.Qt.PenStyle.DashLine)),
            ignoreBounds=True,
        )
        self.mean_baseline_region = pg.LinearRegionItem(
            (0, 0), movable=False, brush=(230, 176, 60, 26), pen=pg.mkPen(None)
        )
        self.mean_baseline_region.setZValue(-10)
        self.mean_plot.addItem(self.mean_baseline_region, ignoreBounds=True)

        self.fit_baseline_region = pg.LinearRegionItem(
            (0, 0), movable=False, brush=(230, 176, 60, 32), pen=pg.mkPen(None)
        )
        self.fit_baseline_region.setZValue(-10)
        self.fit_plot.addItem(self.fit_baseline_region, ignoreBounds=True)

        self.fit_pulse_region = pg.LinearRegionItem(
            (0, 0), movable=False, brush=(239, 155, 56, 48), pen=pg.mkPen(None)
        )
        self.fit_pulse_region.setZValue(-9)
        self.fit_plot.addItem(self.fit_pulse_region, ignoreBounds=True)

        self.mean_plot.setLabel("left", "ΔF/F₀ (%)")
        self.fit_plot.setLabel("left", "Extracted FP")
        self.fit_plot.setLabel("bottom", "Time from infusion onset", units="s")

        self.raw_mean_curve = self.mean_plot.plot(pen=pg.mkPen((20, 126, 136, 95), width=1.1))
        self.raw_mean_curve.setZValue(4)
        self.mean_curve = self.mean_plot.plot(pen=pg.mkPen("#147e88", width=2.2))
        self.mean_curve.setZValue(6)
        self.lower = self.mean_plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
        self.upper = self.mean_plot.plot(pen=pg.mkPen((0, 0, 0, 0)))
        self.band = pg.FillBetweenItem(self.lower, self.upper, brush=(20, 126, 136, 45))
        self.band.setZValue(3)
        self.mean_plot.addItem(self.band)
        self.spont_ref_line = pg.InfiniteLine(
            pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)
        )
        self.spont_ref_line.setZValue(-5)
        self.spont_ref_line.hide()
        self.mean_plot.addItem(self.spont_ref_line, ignoreBounds=True)

        self.envelope = self.fit_plot.plot(name="Envelope", pen=pg.mkPen("#425969", width=1.1))
        self.f0 = self.fit_plot.plot(name="Fitted F₀", pen=pg.mkPen("#c86d1f", width=2.0))
        for curve in (self.raw_mean_curve, self.mean_curve, self.lower, self.upper, self.envelope, self.f0):
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)

        self.graphics.scene().sigMouseClicked.connect(self._clicked)
        self.clear()

    def parameters(self) -> SweepMultiInfusionParameters:
        min_h, top_p, dist_s = self.spont_config.values()
        params = SweepMultiInfusionParameters(
            pre_s=self.pre.value(),
            post_s=self.post.value(),
            fp_color=self.color.currentData(),
            signal=self.signal.currentData(),
            baseline_mode=self.baseline_mode.currentData(),
            allow_overlap=self.allow_overlap.isChecked(),
            smooth_s=self.smooth.value(),
            show_individual=self.show_individual.isChecked(),
            trace_display=self.trace_mode.currentData() or "smoothed",
            spont_min_height_pct=min_h,
            spont_top_pct=top_p,
            spont_min_distance_s=dist_s,
        )
        params.validate()
        return params

    def set_sweep_bleach_active(self, active: bool) -> None:
        self.baseline_mode.setEnabled(not active)
        self.baseline_mode.setToolTip(
            "Whole-sweep exponential bleach detrending is enabled in Processing; each infusion uses constant "
            "pre-infusion mean baseline (0%). Uncheck 'Exp bleach detrend (events)' to choose a per-infusion baseline model."
            if active else ""
        )

    def _clear_individual_curves(self) -> None:
        for curve in self._individual_curves:
            self.mean_plot.removeItem(curve)
        self._individual_curves.clear()

    def clear(self, message="Load a recording with syringe pump pulses to analyze multiple infusions."):
        self.result = None
        self._inspected_onset_s = None
        self.trace_mode.setEnabled(False)
        self._clear_individual_curves()
        self.spont_ref_line.hide()
        for curve in (self.raw_mean_curve, self.mean_curve, self.lower, self.upper, self.envelope, self.f0):
            curve.setData([], [])
        for region in (self.mean_baseline_region, self.fit_baseline_region, self.fit_pulse_region):
            region.setRegion((0, 0))
            region.hide()
        _clear_plot_items(self._neighbor_items)
        for cursor in self.cursors:
            cursor.hide()
        self.mean_plot.legend.clear()
        self.fit_plot.legend.clear()
        self.mean_plot.setTitle("Syringe-aligned multiple infusions")
        self.fit_plot.setTitle("Inspected infusion baseline")
        with QtCore.QSignalBlocker(self.events):
            self.events.clear()
            self.events.setEnabled(False)
        self.seek_button.setEnabled(False)
        self.summary.setText(message)
        self.summary.setToolTip("")

    def _display_option_changed(self, *_) -> None:
        if self.result is not None:
            self.result.params = replace(
                self.result.params,
                show_individual=self.show_individual.isChecked(),
                trace_display=self.trace_mode.currentData() or "smoothed",
            )
            self._update_mean_view(fit_y=True)
        self.display_changed.emit()

    def _event_label(self, row: dict) -> str:
        use_z = self.result is not None and self.result.z is not None
        status = row.get("z_status", row["fp_status"]) if use_z else row["fp_status"]
        status_text = status.replace("_", " ")
        overlap = row.get("overlaps_prev_recording") or row.get("overlaps_next_baseline") or row.get("contains_next_onset")
        tag = f"{status_text}, overlap" if (status == "included" and overlap) else status_text
        return f"Inf {row['event']} · {row['onset_s']:.2f} s · {tag}"

    def display(self, result: SweepMultiInfusionAnalysis) -> None:
        self.result = result
        self.trace_mode.setEnabled(result.smoothed_display is not None)
        with QtCore.QSignalBlocker(self.events):
            self.events.clear()
            for row in result.events:
                self.events.addItem(self._event_label(row), row)
        self.events.setEnabled(self.events.count() > 0)
        self.seek_button.setEnabled(self.events.count() > 0)

        self._update_mean_view(fit_y=False)
        self._inspect(fit_y=False)

        use_z = result.params.signal == "z"
        metric = signal_axis_label(result.params.signal)
        included = len(result.display.numbers)
        detected = sum(1 for row in result.events if row["onset_s"] > 0.0)
        bleach_note = (
            "Whole-sweep exp bleach detrend + pre-infusion mean"
            if result.sweep_bleach_detrend
            else dict((k, lbl) for k, lbl, _ in INFUSION_BASELINE_MODES).get(result.effective_baseline_mode, result.effective_baseline_mode)
        )
        spont_note = f" · {result.spont_info.short_summary()}" if result.spont_info is not None else ""
        header = (
            f"{result.params.fp_color.capitalize()} {metric} ± SEM · {included}/{detected} infusions · "
            f"Baseline [−{result.params.pre_s:g}, 0) s, Recording [0, +{result.params.post_s:g}] s · {bleach_note}{spont_note}"
        )
        self.summary.setText(header + (f"\n{result.message}" if result.message else ""))
        excl = exclusion_summary(result.events, use_z)
        tip_lines = [
            f"{result.source_h5.name} · {result.sweep_name} · Syringe ch {result.syringe_channel}",
            result.baseline_method,
        ]
        if excl:
            tip_lines.append("Exclusions: " + excl)
        self.summary.setToolTip("\n".join(tip_lines))
        self.fit()

    def _update_mean_view(self, fit_y: bool = False) -> None:
        res = self.result
        if res is None:
            return
        metric = signal_axis_label(res.params.signal)
        self.spont_ref_line.setVisible(res.params.signal == "spont_peak")
        raw_avg = res.display
        sm_avg = res.smoothed_display
        mode = self.trace_mode.currentData() or "smoothed"
        use_smoothed = sm_avg is not None and mode in ("smoothed", "both")
        active_avg = sm_avg if use_smoothed else raw_avg
        n = len(active_avg.numbers)
        detected = sum(1 for row in res.events if row["onset_s"] > 0.0)

        self.mean_plot.setLabel("left", metric)
        self.mean_plot.setTitle(f"{res.params.fp_color.capitalize()} {metric} ± SEM · {n}/{detected} infusions")
        self.mean_baseline_region.setRegion((-res.params.pre_s, 0.0))
        self.mean_baseline_region.show()

        self._clear_individual_curves()
        self.mean_plot.legend.clear()

        if self.show_individual.isChecked() and n > 0:
            show_each_legend = n <= 8
            for idx, (num, trace) in enumerate(zip(active_avg.numbers, active_avg.trials)):
                base_col = pg.mkColor(SWEEP_MULTI_INFUSION_PALETTE[idx % len(SWEEP_MULTI_INFUSION_PALETTE)])
                base_col.setAlpha(155 if n <= 6 else 110)
                curve = self.mean_plot.plot(
                    res.time_s,
                    trace,
                    pen=pg.mkPen(base_col, width=1.15),
                    connect="finite",
                )
                curve.setDownsampling(auto=True, method="peak")
                curve.setClipToView(True)
                curve.setZValue(1)
                self._individual_curves.append(curve)
                if show_each_legend:
                    self.mean_plot.legend.addItem(curve, f"Inf {num}")
                elif idx == 0:
                    self.mean_plot.legend.addItem(curve, f"Individual ({n})")

        if n > 0:
            if sm_avg is not None and mode == "both":
                self.raw_mean_curve.setPen(pg.mkPen((20, 126, 136, 95), width=1.1))
                self.raw_mean_curve.setData(res.time_s, raw_avg.mean, connect="finite")
                self.mean_curve.setPen(pg.mkPen("#0d5259", width=2.3))
                self.mean_curve.setData(res.time_s, sm_avg.mean, connect="finite")
                self.lower.setData(res.time_s, sm_avg.mean - sm_avg.sem, connect="finite")
                self.upper.setData(res.time_s, sm_avg.mean + sm_avg.sem, connect="finite")
                self.mean_plot.legend.addItem(self.raw_mean_curve, "Mean (raw)")
                self.mean_plot.legend.addItem(self.mean_curve, f"Mean ± SEM ({res.params.smooth_s:g} s)")
            else:
                self.raw_mean_curve.setData([], [])
                mean_color = "#0d5259" if use_smoothed else "#147e88"
                self.mean_curve.setPen(pg.mkPen(mean_color, width=2.2))
                self.mean_curve.setData(res.time_s, active_avg.mean, connect="finite")
                self.lower.setData(res.time_s, active_avg.mean - active_avg.sem, connect="finite")
                self.upper.setData(res.time_s, active_avg.mean + active_avg.sem, connect="finite")
                suffix = f" ({res.params.smooth_s:g} s)" if use_smoothed else ""
                self.mean_plot.legend.addItem(self.mean_curve, f"Mean ± SEM{suffix}")
        else:
            for curve in (self.raw_mean_curve, self.mean_curve, self.lower, self.upper):
                curve.setData([], [])

        if fit_y:
            self._fit_mean_y()

    def _fit_mean_y(self) -> None:
        res = self.result
        if res is None:
            return
        raw_avg = res.display
        sm_avg = res.smoothed_display
        mode = self.trace_mode.currentData() or "smoothed"
        use_smoothed = sm_avg is not None and mode in ("smoothed", "both")
        active_avg = sm_avg if use_smoothed else raw_avg
        if not len(active_avg.numbers):
            self.mean_plot.setYRange(-1.0, 1.0, padding=0)
            return
        arrays: list[np.ndarray] = [active_avg.mean]
        if len(active_avg.numbers) > 1:
            arrays.extend((active_avg.mean - active_avg.sem, active_avg.mean + active_avg.sem))
        if sm_avg is not None and mode == "both":
            arrays.append(raw_avg.mean)
        if self.show_individual.isChecked():
            arrays.extend(active_avg.trials)
        finite = [arr[np.isfinite(arr)] for arr in arrays]
        finite = [a for a in finite if len(a)]
        if not finite:
            self.mean_plot.setYRange(-1.0, 1.0, padding=0)
            return
        low = min(float(np.min(a)) for a in finite)
        high = max(float(np.max(a)) for a in finite)
        pad = max((high - low) * 0.12, abs(high) * 0.001, 1e-6)
        self.mean_plot.setYRange(low - pad, high + pad, padding=0)

    def _inspect(self, *_, fit_y: bool = True) -> None:
        row = self.events.currentData()
        _clear_plot_items(self._neighbor_items)
        if self.result is None or row is None:
            self._inspected_onset_s = None
            self.envelope.setData([], [])
            self.f0.setData([], [])
            self.fit_baseline_region.hide()
            self.fit_pulse_region.hide()
            for cursor in self.cursors:
                cursor.hide()
            self.fit_plot.setTitle("Inspected infusion baseline")
            return
        res = self.result
        onset = float(row["onset_s"])
        self._inspected_onset_s = onset
        times, env, f0 = res.inspection(row)
        self.envelope.setData(times, env, connect="finite")
        self.f0.setData(times, f0, connect="finite")
        self.fit_plot.legend.clear()
        env_label = "Detrended FP" if res.sweep_bleach_detrend else "Envelope"
        f0_label = "Pre-infusion F₀ (mean)" if res.sweep_bleach_detrend else "Fitted F₀"
        self.fit_plot.legend.addItem(self.envelope, env_label)
        self.fit_plot.legend.addItem(self.f0, f0_label)
        self.fit_baseline_region.setRegion((-res.params.pre_s, 0.0))
        self.fit_baseline_region.show()
        pulse_dur = float(row.get("pulse_duration_s", 0.0))
        if pulse_dur > 0.0:
            self.fit_pulse_region.setRegion((0.0, pulse_dur))
            self.fit_pulse_region.show()
        else:
            self.fit_pulse_region.hide()
        for other in res.events:
            if other["event"] == row["event"]:
                continue
            rel_other = float(other["onset_s"]) - onset
            if -res.params.pre_s <= rel_other <= res.params.post_s:
                marker = pg.InfiniteLine(
                    pos=rel_other,
                    angle=90,
                    pen=pg.mkPen("#9c6b30", width=1.0, style=QtCore.Qt.PenStyle.DotLine),
                )
                marker.setZValue(-8)
                self.fit_plot.addItem(marker, ignoreBounds=True)
                self._neighbor_items.append((self.fit_plot, marker))

        if res.params.signal == "spont_peak" and res.spont_info is not None and res.spont_info.usable and len(res.spont_info.peak_times_s):
            rel_pk = res.spont_info.peak_times_s - onset
            in_win = (rel_pk >= -res.params.pre_s) & (rel_pk <= res.params.post_s)
            if np.any(in_win) and len(times):
                pk_t = res.spont_info.peak_times_s[in_win]
                pk_v = res.spont_info.peak_values_pct[in_win]
                pk_top = res.spont_info.top_mask[in_win]
                sub_info = replace(
                    res.spont_info,
                    peak_times_s=pk_t,
                    peak_values_pct=pk_v,
                    top_mask=pk_top,
                )
                pk_y = np.interp(pk_t - onset, times, env)
                _add_spont_peak_markers(self.fit_plot, sub_info, onset, pk_y, self._neighbor_items, show_legend=True)

        self.fit_plot.setLabel("left", "Detrended FP" if res.sweep_bleach_detrend else "FP", units=res.fp_units)
        status = (row.get("z_status", row["fp_status"]) if res.z is not None else row["fp_status"]).replace("_", " ")
        self.fit_plot.setTitle(f"Infusion {row['event']} @ {onset:.2f} s ({status})")
        self.set_time(self.current_time)
        if fit_y:
            self._fit_fit_y(env, f0)

    def _fit_fit_y(self, env: np.ndarray, f0: np.ndarray) -> None:
        arrays = [arr[np.isfinite(arr)] for arr in (env, f0)]
        arrays = [a for a in arrays if len(a)]
        if not arrays:
            self.fit_plot.setYRange(-1.0, 1.0, padding=0)
            return
        low = min(float(np.min(a)) for a in arrays)
        high = max(float(np.max(a)) for a in arrays)
        pad = max((high - low) * 0.12, abs(high) * 0.001, 1e-6)
        self.fit_plot.setYRange(low - pad, high + pad, padding=0)

    def fit(self) -> None:
        if self.result is None:
            return
        self.mean_plot.setXRange(-self.result.params.pre_s, self.result.params.post_s, padding=0.01)
        self._fit_mean_y()
        row = self.events.currentData()
        if row is not None:
            _, env, f0 = self.result.inspection(row)
            self._fit_fit_y(env, f0)

    def set_time(self, seconds: float) -> None:
        self.current_time = seconds
        if self._inspected_onset_s is None or self.result is None:
            for cursor in self.cursors:
                cursor.hide()
            return
        rel = seconds - self._inspected_onset_s
        for cursor in self.cursors:
            cursor.setValue(rel)
            cursor.show()

    def _seek_inspected_onset(self) -> None:
        if self._inspected_onset_s is not None:
            self.seek_requested.emit(self._inspected_onset_s)

    def _clicked(self, event) -> None:
        if self.result is None or self._inspected_onset_s is None or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        for plot in (self.mean_plot, self.fit_plot):
            if plot.vb.sceneBoundingRect().contains(event.scenePos()):
                x = plot.vb.mapSceneToView(event.scenePos()).x()
                self.seek_requested.emit(self._inspected_onset_s + x)
                return


MAX_VISIBLE_TTL_CYCLES = 80


@dataclass(frozen=True)
class TTLChannelOverlay:
    color: str
    on_windows_s: np.ndarray
    dark_windows_s: np.ndarray
    raw_on: np.ndarray | None
    dark_mean: np.ndarray | None
    period_ms: float
    skip_ms: float
    avg_ms: float
    dark_skip_ms: float
    dark_avg_ms: float
    is_fp_channel: bool = True


def _ttl_segment_xy(windows: np.ndarray, values: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Build NaN-separated horizontal line segments [s0, e0, nan, ...] for finite window/value pairs."""
    if values is None or len(windows) == 0 or len(values) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    valid = np.all(np.isfinite(windows), axis=1) & np.isfinite(values)
    if not np.any(valid):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    w = windows[valid]
    v = values[valid]
    k = len(w)
    xs = np.full((k, 3), np.nan, dtype=np.float64)
    ys = np.full((k, 3), np.nan, dtype=np.float64)
    xs[:, 0] = w[:, 0]
    xs[:, 1] = w[:, 1]
    ys[:, 0] = v
    ys[:, 1] = v
    return xs.ravel(), ys.ravel()


def _sync_region_pool(
    plot: pg.PlotItem,
    pool: list[pg.LinearRegionItem],
    intervals: Sequence[tuple[float, float]] | np.ndarray,
    brush,
    pen,
) -> None:
    count = len(intervals)
    while len(pool) < count:
        region = pg.LinearRegionItem(movable=False, brush=brush, pen=pen)
        region.setZValue(-10)
        plot.addItem(region, ignoreBounds=True)
        pool.append(region)
    for idx, region in enumerate(pool):
        if idx < count:
            region.setRegion((float(intervals[idx][0]), float(intervals[idx][1])))
            region.setVisible(True)
        else:
            region.setVisible(False)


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
        self.ttl_overlays: dict[int, TTLChannelOverlay] = {}
        self._ttl_on_regions: dict[int, list[pg.LinearRegionItem]] = {}
        self._ttl_dark_regions: dict[int, list[pg.LinearRegionItem]] = {}
        self._ttl_on_means: dict[int, pg.PlotDataItem] = {}
        self._ttl_dark_means: dict[int, pg.PlotDataItem] = {}
        self._rebuilding = False
        layout = W.QVBoxLayout(self)
        self.selector = W.QWidget()
        self.selector_layout = W.QGridLayout(self.selector)
        self.selector_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.selector)
        if not self.external_graphics:
            self.ttl_bar = W.QWidget()
            ttl_layout = W.QVBoxLayout(self.ttl_bar)
            ttl_layout.setContentsMargins(0, 0, 0, 0)
            ttl_layout.setSpacing(2)
            ttl_top = W.QHBoxLayout()
            ttl_top.setContentsMargins(0, 0, 0, 0)
            ttl_top.setSpacing(8)
            self.ttl_overlay_check = W.QCheckBox("Show TTL avg / dark windows")
            self.ttl_overlay_check.setChecked(True)
            self.ttl_overlay_check.setToolTip(
                "Overlay shaded ON-average and Dark-average intervals plus calculated cycle mean levels on native FP traces."
            )
            self.ttl_overlay_check.toggled.connect(lambda *_: self._update_ttl_overlays())
            self.ttl_zoom_button = W.QPushButton("Zoom to TTL cycles")
            self.ttl_zoom_button.setToolTip(
                "Zoom to ~5 TTL cycles around the current cursor position and show active FP channels."
            )
            self.ttl_zoom_button.clicked.connect(self.zoom_to_ttl_cycles)
            self.ttl_key = W.QLabel()
            self.ttl_key.setTextFormat(QtCore.Qt.TextFormat.RichText)
            self.ttl_key.setWordWrap(True)
            ttl_top.addWidget(self.ttl_overlay_check)
            ttl_top.addWidget(self.ttl_zoom_button)
            ttl_top.addWidget(self.ttl_key, 1)
            self.ttl_hint = W.QLabel()
            self.ttl_hint.setWordWrap(True)
            self.ttl_hint.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            self.ttl_hint.setStyleSheet("color:#3c5568;")
            ttl_layout.addLayout(ttl_top)
            ttl_layout.addWidget(self.ttl_hint)
            self.ttl_bar.hide()
            layout.addWidget(self.ttl_bar)
        self.status = W.QLabel("Load a recording to select WaveSurfer channels.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.graphics = graphics if graphics is not None else pg.GraphicsLayoutWidget()
        self.scroll: W.QScrollArea | None = None
        if not self.external_graphics:
            scroll = W.QScrollArea()
            scroll.setWidgetResizable(True)
            self.graphics.setBackground("w")
            scroll.setWidget(self.graphics)
            layout.addWidget(scroll, 1)
            self.scroll = scroll
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(120)
        self.timer.timeout.connect(self._start)
        self.graphics.scene().sigMouseClicked.connect(self._clicked)

    def set_recording(self, recording=None, sweep=None, roles=None, ttl_overlays=None):
        self.invalidate()
        self.recording, self.sweep = recording, sweep
        self.roles = roles
        self.ttl_overlays = dict(ttl_overlays or {}) if (not self.external_graphics and recording is not None) else {}
        if not self.external_graphics:
            if self.ttl_overlays:
                colors = {ov.color for ov in self.ttl_overlays.values()}
                parts = []
                if "green" in colors:
                    parts.append('<span style="color:#0b7a3e;font-weight:700;">&#9632;</span> Green ON')
                if "red" in colors:
                    parts.append('<span style="color:#b81d38;font-weight:700;">&#9632;</span> Red ON')
                parts.append('<span style="color:#2c4c8a;font-weight:700;">&#9632;</span> Dark avg')
                self.ttl_key.setText(" &nbsp; ".join(parts) + " &nbsp; (solid bars = computed mean)")
                self.ttl_bar.show()
            else:
                self.ttl_bar.hide()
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
        self._ttl_on_regions, self._ttl_dark_regions = {}, {}
        self._ttl_on_means, self._ttl_dark_means = {}, {}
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
            ov = self.ttl_overlays.get(pos)
            trace_pen = pg.mkPen("#2b3642", width=1.1) if (ov is not None and ov.is_fp_channel) else pg.mkPen(pg.intColor(pos, hues=8, values=1, maxValue=165), width=1)
            if ov is not None and ov.is_fp_channel:
                plot.addLegend(
                    offset=(-8, 3),
                    colCount=3,
                    brush=pg.mkBrush(255, 255, 255, 220),
                    pen=pg.mkPen("#d5dfe6"),
                )
            curve = plot.plot(pen=trace_pen, name="Native trace" if (ov is not None and ov.is_fp_channel) else None)
            cursor = pg.InfiniteLine(self.current_time, angle=90, pen="#cc5050")
            plot.addItem(cursor, ignoreBounds=True)
            self.plots[pos], self.curves[pos], self.cursors[pos] = plot, curve, cursor
            if ov is not None:
                self._ttl_on_regions[pos] = []
                self._ttl_dark_regions[pos] = []
                if ov.is_fp_channel:
                    on_color = "#0b7a3e" if ov.color == "green" else "#b81d38"
                    on_mean_curve = plot.plot([], [], pen=pg.mkPen(on_color, width=2.4), name="ON avg")
                    dark_mean_curve = plot.plot([], [], pen=pg.mkPen("#2c4c8a", width=2.4), name="Dark avg")
                    on_mean_curve.setZValue(5)
                    dark_mean_curve.setZValue(5)
                    self._ttl_on_means[pos] = on_mean_curve
                    self._ttl_dark_means[pos] = dark_mean_curve
        if not self.external_graphics:
            self.graphics.setMinimumHeight(max(250, len(active) * 145))
        self.graphics.ci.layout.invalidate()
        size = self.graphics.size()
        if size.width() > 0 and size.height() > 0:
            self.graphics.setRange(QtCore.QRectF(0, 0, size.width(), size.height()), padding=0, disableAutoPixel=False)
        self.graphics.ci.layout.activate()
        if active:
            if self.primary is not None:
                self.region = tuple(self.primary.viewRange()[0])
            self.plots[active[0]].setXRange(*self.region, padding=0)
            self.plots[active[0]].sigXRangeChanged.connect(self._range_changed)
        self._rebuilding = False
        self._update_ttl_overlays()
        self.refresh()

    def _range_changed(self, plot, region):
        if not self._rebuilding:
            self.region = tuple(region)
            self._update_ttl_overlays()
            self.refresh()

    def _clear_plot_ttl_overlay(self, pos: int) -> None:
        for region in self._ttl_on_regions.get(pos, ()):
            region.setVisible(False)
        for region in self._ttl_dark_regions.get(pos, ()):
            region.setVisible(False)
        if pos in self._ttl_on_means:
            self._ttl_on_means[pos].setData([], [])
        if pos in self._ttl_dark_means:
            self._ttl_dark_means[pos].setData([], [])

    def _update_ttl_overlays(self) -> None:
        if self.external_graphics or not hasattr(self, "ttl_bar"):
            return
        if not self.ttl_overlays:
            return
        if not self.ttl_overlay_check.isChecked():
            for pos in list(self._ttl_on_regions):
                self._clear_plot_ttl_overlay(pos)
            self.ttl_hint.setText("TTL avg / dark window overlay hidden.")
            return

        plotted = [pos for pos in self.plots if pos in self.ttl_overlays]
        if not plotted:
            for pos in list(self._ttl_on_regions):
                self._clear_plot_ttl_overlay(pos)
            targets = [pos for pos, ov in self.ttl_overlays.items() if ov.is_fp_channel] or list(self.ttl_overlays)
            labels = ", ".join(channel_label(self.recording, pos, self.roles) for pos in targets)
            self.ttl_hint.setText(
                f"Check {labels} above (or click 'Zoom to TTL cycles') to inspect ON / dark windows."
            )
            return

        x_lo, x_hi = self.region
        shown_counts: list[int] = []
        first_visible_ov: TTLChannelOverlay | None = None
        too_many = 0

        for pos in plotted:
            ov = self.ttl_overlays[pos]
            plot = self.plots[pos]
            on_wins = ov.on_windows_s
            if len(on_wins) == 0:
                self._clear_plot_ttl_overlay(pos)
                continue
            lo = int(np.searchsorted(on_wins[:, 1], x_lo, side="right"))
            hi = int(np.searchsorted(on_wins[:, 0], x_hi, side="left"))
            visible_cycles = max(0, hi - lo)
            if visible_cycles == 0:
                self._clear_plot_ttl_overlay(pos)
                continue
            if visible_cycles > MAX_VISIBLE_TTL_CYCLES:
                self._clear_plot_ttl_overlay(pos)
                too_many = max(too_many, visible_cycles)
                continue

            vis_on = on_wins[lo:hi]
            on_brush = pg.mkBrush(34, 158, 92, 55) if ov.color == "green" else pg.mkBrush(208, 60, 88, 55)
            on_pen = pg.mkPen(34, 158, 92, 130) if ov.color == "green" else pg.mkPen(208, 60, 88, 130)
            _sync_region_pool(plot, self._ttl_on_regions[pos], vis_on, on_brush, on_pen)

            lo_dk = max(0, lo - 1)
            hi_dk = min(len(ov.dark_windows_s), hi + 1)
            dk_slice = ov.dark_windows_s[lo_dk:hi_dk]
            keep_dk = (
                np.all(np.isfinite(dk_slice), axis=1)
                & (dk_slice[:, 1] >= x_lo)
                & (dk_slice[:, 0] <= x_hi)
            )
            vis_dk_all = dk_slice[keep_dk]
            unique_dk: list[tuple[float, float]] = []
            seen_dk: set[tuple[float, float]] = set()
            for row in vis_dk_all:
                pair = (float(row[0]), float(row[1]))
                if pair not in seen_dk:
                    seen_dk.add(pair)
                    unique_dk.append(pair)
            _sync_region_pool(
                plot,
                self._ttl_dark_regions[pos],
                unique_dk,
                pg.mkBrush(70, 102, 165, 50),
                pg.mkPen(70, 102, 165, 130),
            )

            if pos in self._ttl_on_means and ov.raw_on is not None:
                xs_on, ys_on = _ttl_segment_xy(vis_on, ov.raw_on[lo:hi])
                self._ttl_on_means[pos].setData(xs_on, ys_on, connect="finite")
            if pos in self._ttl_dark_means:
                if ov.dark_mean is not None:
                    dk_vals = ov.dark_mean[lo_dk:hi_dk][keep_dk]
                    xs_dk, ys_dk = _ttl_segment_xy(vis_dk_all, dk_vals)
                    self._ttl_dark_means[pos].setData(xs_dk, ys_dk, connect="finite")
                else:
                    self._ttl_dark_means[pos].setData([], [])

            shown_counts.append(visible_cycles)
            if first_visible_ov is None:
                first_visible_ov = ov

        if first_visible_ov is not None:
            n_cycles = max(shown_counts)
            on_end = first_visible_ov.skip_ms + first_visible_ov.avg_ms
            dark_desc = (
                f"skip {first_visible_ov.dark_skip_ms:g} ms, {first_visible_ov.dark_avg_ms:g} ms"
                if first_visible_ov.dark_avg_ms > 0
                else f"skip {first_visible_ov.dark_skip_ms:g} ms, full dark"
            )
            self.ttl_hint.setText(
                f"Showing {n_cycles} cycle(s) · ON avg [{first_visible_ov.skip_ms:g}–{on_end:g} ms] · "
                f"Dark avg [{dark_desc}] · solid bars show calculated means."
            )
        elif too_many > MAX_VISIBLE_TTL_CYCLES:
            self.ttl_hint.setText(
                f"Zoom in to ≤{MAX_VISIBLE_TTL_CYCLES} cycles (currently {too_many:,} in view) "
                "or click 'Zoom to TTL cycles' to inspect ON / dark windows."
            )
        else:
            self.ttl_hint.setText("No TTL cycles in the current time range.")

    def zoom_to_ttl_cycles(self) -> None:
        if self.recording is None or self.sweep is None or not self.ttl_overlays:
            return
        if not self.external_graphics and hasattr(self, "ttl_overlay_check") and not self.ttl_overlay_check.isChecked():
            with QtCore.QSignalBlocker(self.ttl_overlay_check):
                self.ttl_overlay_check.setChecked(True)
        fp_positions = [
            pos for pos, ov in self.ttl_overlays.items()
            if ov.is_fp_channel and pos in self.checks and self.checks[pos].isEnabled()
        ]
        target_positions = fp_positions or [
            pos for pos in self.ttl_overlays if pos in self.checks and self.checks[pos].isEnabled()
        ]
        if target_positions and not any(self.checks[pos].isChecked() for pos in target_positions):
            for pos in target_positions:
                with QtCore.QSignalBlocker(self.checks[pos]):
                    self.checks[pos].setChecked(True)
            self._selection_changed()

        chosen: TTLChannelOverlay | None = None
        for pos in self.plots:
            ov = self.ttl_overlays.get(pos)
            if ov is not None and ov.is_fp_channel and len(ov.on_windows_s) > 0:
                chosen = ov
                break
        if chosen is None:
            for ov in self.ttl_overlays.values():
                if len(ov.on_windows_s) > 0:
                    chosen = ov
                    break
        if chosen is None:
            return

        period_s = max(chosen.period_ms * 1e-3, 1e-3)
        span_s = max(5.0 * period_s, 0.05)
        dur = self.sweep.samples / self.recording.fs
        if chosen.on_windows_s[0, 0] <= self.current_time <= chosen.on_windows_s[-1, 1]:
            x0 = max(0.0, self.current_time - 0.2 * span_s)
        else:
            x0 = max(0.0, float(chosen.on_windows_s[0, 0]) - 0.5 * period_s)
        x1 = min(dur, x0 + span_s)
        if (x1 - x0) < span_s:
            x0 = max(0.0, x1 - span_s)
        if self.plots:
            next(iter(self.plots.values())).setXRange(x0, x1, padding=0)
            for plot in self.plots.values():
                plot.enableAutoRange(axis="y", enable=True)
        if not self.external_graphics and self.scroll is not None:
            QtCore.QTimer.singleShot(0, self, self._scroll_to_fp_plots)

    def _scroll_to_fp_plots(self) -> None:
        if self.scroll is None:
            return
        fp_plots = [
            self.plots[pos] for pos in self.plots
            if pos in self.ttl_overlays and self.ttl_overlays[pos].is_fp_channel
        ] or [self.plots[pos] for pos in self.plots if pos in self.ttl_overlays]
        if not fp_plots:
            return
        self.graphics.ci.layout.activate()
        rects = [plot.sceneBoundingRect() for plot in fp_plots if plot.sceneBoundingRect().height() > 0]
        if not rects:
            return
        self.scroll.ensureVisible(0, int(rects[-1].bottom()) + 4, 0, 8)
        self.scroll.ensureVisible(0, int(rects[0].top()) - 4, 0, 8)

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


class GoNoGoPanel(W.QWidget):
    """Single-recording Go/NoGo behavioral FP panel (Hit, Miss, FA, CR, Reward Delivery, Voluntary Licking)."""

    requested = QtCore.Signal()
    changed = QtCore.Signal()

    def __init__(self, params: GoNoGoParameters, parent=None):
        super().__init__(parent)
        self.result: GoNoGoAnalysis | None = None
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        self.controls = W.QWidget()
        form = W.QGridLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(6)
        form.setVerticalSpacing(3)

        self.pre = number(params.pre_s, 0.01, 3600.0, " s")
        self.post = number(params.post_s, 0.01, 3600.0, " s")
        self.color = W.QComboBox()
        self.color.addItem("Red", "red")
        self.color.addItem("Green", "green")
        self.color.setCurrentIndex(max(0, self.color.findData(params.fp_color)))

        self.signal = W.QComboBox()
        for value, label in FP_SIGNALS:
            self.signal.addItem(label, value)
        self.signal.setCurrentIndex(max(0, self.signal.findData(params.signal)))
        self.baseline_mode = W.QComboBox()
        self.baseline_mode.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.baseline_mode.setMinimumContentsLength(8)
        for key, label, desc in BASELINE_MODES:
            self.baseline_mode.addItem(label, key)
            self.baseline_mode.setItemData(self.baseline_mode.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.baseline_mode.setCurrentIndex(max(0, self.baseline_mode.findData(params.baseline_mode)))
        self.lick_threshold = number(params.lick_threshold_v, -100.0, 100.0, " V", 3)
        self.quiet_s = number(params.quiet_s, 0.01, 3600.0, " s")
        self.layout_mode = W.QComboBox()
        for key, label in GONOGO_LAYOUT_MODES:
            self.layout_mode.addItem(label, key)
        self.layout_mode.currentIndexChanged.connect(self._render_current)

        for col, (lbl, ctrl) in enumerate((
            ("Before", self.pre),
            ("After", self.post),
            ("FP", self.color),
            ("Display", self.signal),
        )):
            form.addWidget(W.QLabel(lbl), 0, col * 2)
            form.addWidget(ctrl, 0, col * 2 + 1)

        for col, (lbl, ctrl) in enumerate((
            ("Baseline", self.baseline_mode),
            ("Piezo ≥", self.lick_threshold),
            ("Quiet", self.quiet_s),
        )):
            form.addWidget(W.QLabel(lbl), 1, col * 2)
            form.addWidget(ctrl, 1, col * 2 + 1)
        form.addWidget(W.QLabel("Layout"), 1, 6)
        form.addWidget(self.layout_mode, 1, 7)

        for ctrl in (self.pre, self.post, self.lick_threshold, self.quiet_s):
            ctrl.valueChanged.connect(lambda *_: self.changed.emit())
        for combo in (self.color, self.signal, self.baseline_mode):
            combo.currentIndexChanged.connect(lambda *_: self.changed.emit())

        cats_box = W.QVBoxLayout()
        cats_box.setContentsMargins(0, 0, 0, 0)
        cats_box.setSpacing(2)
        self.category_checks: dict[str, W.QCheckBox] = {}
        for slice_cats in (GONOGO_CATEGORIES[:4], GONOGO_CATEGORIES[4:]):
            row_layout = W.QHBoxLayout()
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            for key, label, color in slice_cats:
                chk = W.QCheckBox(label)
                chk.setChecked(True)
                chk.setStyleSheet(f"color:{color}; font-weight:600;")
                chk.toggled.connect(self._render_current)
                row_layout.addWidget(chk)
                self.category_checks[key] = chk
            row_layout.addStretch(1)
            cats_box.addLayout(row_layout)
        cats_widget = W.QWidget()
        cats_widget.setLayout(cats_box)
        form.addWidget(cats_widget, 2, 0, 1, 6)
        self.apply_button = W.QPushButton("Update Go/NoGo")
        self.apply_button.clicked.connect(self.requested.emit)
        form.addWidget(self.apply_button, 2, 6, 1, 2)
        self.spont_config = SpontPeakConfigRow(
            params.spont_min_height_pct, params.spont_top_pct, params.spont_min_distance_s
        )
        self.spont_config.bind_signal(self.signal)
        self.spont_config.changed.connect(self.changed.emit)
        form.addWidget(self.spont_config, 3, 0, 1, 8)
        for col in (1, 3, 5, 7):
            form.setColumnStretch(col, 1)
        layout.addWidget(self.controls)

        self.summary = W.QLabel("Load a Go/NoGo recording to inspect behavioral responses.")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(200)
        self.scroll = W.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        self.scroll.setWidget(self.graphics)
        layout.addWidget(self.scroll, 1)

        self.plots: dict[str, pg.PlotItem] = {}
        self.clear()

    def parameters(self) -> GoNoGoParameters:
        min_h, top_p, dist_s = self.spont_config.values()
        return GoNoGoParameters(
            pre_s=self.pre.value(),
            post_s=self.post.value(),
            fp_color=self.color.currentData(),
            baseline_mode=self.baseline_mode.currentData(),
            signal=self.signal.currentData(),
            lick_threshold_v=self.lick_threshold.value(),
            quiet_s=self.quiet_s.value(),
            spont_min_height_pct=min_h,
            spont_top_pct=top_p,
            spont_min_distance_s=dist_s,
        )

    def set_sweep_bleach_active(self, active: bool) -> None:
        self.baseline_mode.setEnabled(not active)
        self.baseline_mode.setToolTip(
            "Whole-sweep exponential bleach detrending is enabled in Processing; events use constant "
            "pre-event mean baseline (0%). Uncheck 'Exp bleach detrend (events)' to use per-trial baseline fitting."
            if active else ""
        )

    def _sync_graphics_geometry(self) -> None:
        self.graphics.ci.layout.invalidate()
        size = self.graphics.size()
        if size.width() > 0 and size.height() > 0:
            self.graphics.setRange(QtCore.QRectF(0, 0, size.width(), size.height()), padding=0, disableAutoPixel=False)
        self.graphics.ci.layout.activate()

    def clear(self, message="Load a Go/NoGo recording to inspect behavioral responses."):
        self.result = None
        self.summary.setText(message)
        self.summary.setToolTip("")
        self.graphics.clear()
        self.plots = {}
        plot = self.graphics.addPlot(row=0, col=0)
        plot.showGrid(x=True, y=True, alpha=0.18)
        plot.setLabel("left", "ΔF/F₀ (%)")
        plot.setLabel("bottom", "Time from event onset", units="s")
        plot.setYRange(-1, 1, padding=0)
        self.plots["overlay"] = plot
        self.graphics.setMinimumHeight(200)
        self._sync_graphics_geometry()

    def display(self, result: GoNoGoAnalysis) -> None:
        self.result = result
        self._render_current()

    def _render_current(self, *_) -> None:
        result = self.result
        if result is None:
            return
        use_z = result.params.signal == "z"
        metric = signal_axis_label(result.params.signal)
        bsum = result.behavior_summary
        stat_parts = [
            f"{result.params.fp_color.capitalize()} {metric} ± SEM",
            f"Trials: tone · Reward: Harp TTL + piezo ≥ {result.params.lick_threshold_v:g} V · Random: 1st lick post-manual",
        ]
        if result.params.signal == "spont_peak" and result.spont_info is not None:
            stat_parts.append(result.spont_info.short_summary())
        if bsum["n_total"] > 0:
            hr = f"{bsum['hit_rate_pct']:.1f}%" if bsum["hit_rate_pct"] is not None else "n/a"
            far = f"{bsum['false_alarm_rate_pct']:.1f}%" if bsum["false_alarm_rate_pct"] is not None else "n/a"
            dp = f"{bsum['d_prime']:.2f}" if bsum["d_prime"] is not None else "n/a"
            stat_parts.append(
                f"Trials: {bsum['n_total']} (Hit {bsum['hits']}, Miss {bsum['misses']}, "
                f"FA {bsum['false_alarms']}, CR {bsum['correct_rejections']}, Catch {bsum['n_catch']})"
            )
            stat_parts.append(f"Hit% {hr} · FA% {far} · d' {dp}")
        else:
            stat_parts.append(result.message)

        count_parts = []
        exclusions = []
        for key, label, _ in GONOGO_CATEGORIES:
            group = result.groups[key]
            disp = group.display
            count_parts.append(f"{label}: {len(disp.numbers)}/{group.detected}")
            rows = group.events
            if rows:
                excl = exclusion_summary(rows, use_z)
                if excl:
                    exclusions.append(f"{label}: {excl}")
        self.summary.setText(" · ".join(stat_parts) + "\nIncluded: " + " | ".join(count_parts))
        self.summary.setToolTip("\n".join(exclusions) if exclusions else result.message)

        self.graphics.clear()
        self.plots = {}
        active_cats = [
            (key, label, color)
            for key, label, color in GONOGO_CATEGORIES
            if self.category_checks[key].isChecked()
        ]
        if not active_cats:
            active_cats = list(GONOGO_CATEGORIES[:1])

        layout_mode = self.layout_mode.currentData() or "overlay"
        x_label = "Time from tone / reward / bout onset"

        if layout_mode == "overlay":
            plot = self.graphics.addPlot(row=0, col=0)
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.getAxis("left").setWidth(62)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.setLabel("left", metric)
            plot.setLabel("bottom", x_label, units="s")
            plot.addLegend(offset=(8, 4), colCount=4)
            plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#526778", width=1, style=QtCore.Qt.PenStyle.DashLine)),
                         ignoreBounds=True)
            if result.params.signal == "spont_peak":
                plot.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)),
                             ignoreBounds=True)
            limits = [0.0]
            for key, label, color in active_cats:
                group = result.groups[key]
                disp = group.display
                if not disp.numbers:
                    continue
                mean_curve = plot.plot(result.time_s, disp.mean, pen=pg.mkPen(color, width=2),
                                       name=f"{label} (n={len(disp.numbers)})", connect="finite")
                mean_curve.setZValue(2)
                if len(disp.numbers) > 1:
                    lo_vals = disp.mean - disp.sem
                    hi_vals = disp.mean + disp.sem
                    lower = plot.plot(result.time_s, lo_vals, pen=pg.mkPen((0, 0, 0, 0)), connect="finite")
                    upper = plot.plot(result.time_s, hi_vals, pen=pg.mkPen((0, 0, 0, 0)), connect="finite")
                    brush = pg.mkColor(color)
                    brush.setAlpha(40)
                    plot.addItem(pg.FillBetweenItem(lower, upper, brush=brush))
                    for arr in (lo_vals, hi_vals):
                        fin = arr[np.isfinite(arr)]
                        if len(fin):
                            limits.extend((float(fin.min()), float(fin.max())))
                fin_m = disp.mean[np.isfinite(disp.mean)]
                if len(fin_m):
                    limits.extend((float(fin_m.min()), float(fin_m.max())))
            plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
            lo, hi = min(limits), max(limits)
            pad = max((hi - lo) * 0.15, abs(hi) * 0.01, 0.25)
            plot.setYRange(lo - pad, hi + pad, padding=0)
            self.plots["overlay"] = plot
            self.graphics.setMinimumHeight(240)
        else:
            first_plot = None
            limits = [0.0]
            for idx, (key, label, color) in enumerate(active_cats):
                plot = self.graphics.addPlot(row=idx, col=0)
                plot.showGrid(x=True, y=True, alpha=0.18)
                plot.getAxis("left").setWidth(62)
                plot.getAxis("left").enableAutoSIPrefix(False)
                plot.getAxis("bottom").enableAutoSIPrefix(False)
                plot.setLabel("left", metric)
                plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#526778", width=1, style=QtCore.Qt.PenStyle.DashLine)),
                             ignoreBounds=True)
                if result.params.signal == "spont_peak":
                    plot.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)),
                                 ignoreBounds=True)
                group = result.groups[key]
                disp = group.display
                plot.setTitle(f"{label} · {len(disp.numbers)}/{group.detected} included")
                if disp.numbers:
                    plot.plot(result.time_s, disp.mean, pen=pg.mkPen(color, width=2), connect="finite")
                    lo_vals = disp.mean - disp.sem
                    hi_vals = disp.mean + disp.sem
                    lower = plot.plot(result.time_s, lo_vals, pen=pg.mkPen((0, 0, 0, 0)), connect="finite")
                    upper = plot.plot(result.time_s, hi_vals, pen=pg.mkPen((0, 0, 0, 0)), connect="finite")
                    brush = pg.mkColor(color)
                    brush.setAlpha(45)
                    plot.addItem(pg.FillBetweenItem(lower, upper, brush=brush))
                    for arr in (disp.mean, lo_vals, hi_vals):
                        fin = arr[np.isfinite(arr)]
                        if len(fin):
                            limits.extend((float(fin.min()), float(fin.max())))
                if first_plot is None:
                    first_plot = plot
                else:
                    plot.setXLink(first_plot)
                    plot.setYLink(first_plot)
                if idx < len(active_cats) - 1:
                    plot.hideAxis("bottom")
                else:
                    plot.setLabel("bottom", x_label, units="s")
                self.plots[key] = plot
            if first_plot is not None:
                first_plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
                lo, hi = min(limits), max(limits)
                pad = max((hi - lo) * 0.15, abs(hi) * 0.01, 0.25)
                first_plot.setYRange(lo - pad, hi + pad, padding=0)
            self.graphics.setMinimumHeight(max(240, 155 * len(active_cats) + 24))
        self._sync_graphics_geometry()
        QtCore.QTimer.singleShot(0, self, self._sync_graphics_geometry)
