"""Isolated full-window UI for multi-drug and multi-mouse infusion FP comparisons."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W
import pyqtgraph as pg

from .analysis_views import (
    DarkBaselineSelector,
    PostFilterSelector,
    SpontPeakConfigRow,
    _add_spont_peak_markers,
    _add_syringe_markers,
    _clear_plot_items,
    number,
)
from .epochs import signal_axis_label
from .data import Recording
from .infusion_bleach import (
    BASELINE_WINDOW_MODES,
    BLEACH_MODELS,
    BLEACH_SIGNALS,
    CONTROL_ALIGN_MODES,
    CONTROL_SCALING_MODES,
    ControlFitDiagnostic,
    compute_control_fit_diagnostic,
    format_double_exp_equation,
)
from .infusion_multi import (
    ANALYSIS_MODES,
    GRID_MODES,
    TRACE_DISPLAY_MODES,
    EntryResult,
    InfusionEntry,
    MultiInfusionParameters,
    MultiInfusionResult,
    is_likely_infusion_filename,
    suggest_mouse_and_drug,
)
from .infusions import INFUSION_EPOCH_MODES, evaluate_infusion_f0
from .processing import PROCESSING_MODES, Parameters, uses_ao_schedule

_COL_USE = 0
_COL_MOUSE = 1
_COL_DRUG = 2
_COL_FILE = 3
_COL_SWEEP = 4
_COL_STATUS = 5


def _safe_fit_y(plot: pg.PlotItem, arrays: list[np.ndarray | tuple[np.ndarray, np.ndarray]]) -> None:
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
        plot.setYRange(-1.0, 1.0, padding=0)
        return
    lo = min(float(np.min(a)) for a in samples)
    high = max(float(np.max(a)) for a in samples)
    pad = max((high - lo) * 0.12, abs(high) * 0.001, 1e-6)
    plot.setYRange(lo - pad, high + pad, padding=0)


class ScanFolderDialog(W.QDialog):
    """Select multiple WaveSurfer H5 recordings from a scanned folder with editable Mouse & Drug labels."""

    def __init__(self, folder: Path, recordings: list[Recording], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Add infusion recordings · {folder.name or folder}")
        self.resize(920, 540)
        self._recordings = recordings
        self._row_sweeps: list[W.QComboBox | str] = []

        layout = W.QVBoxLayout(self)
        top = W.QHBoxLayout()
        top.addWidget(W.QLabel(f"Found {len(recordings)} WaveSurfer H5 file(s) under {folder}"))
        top.addStretch(1)
        layout.addLayout(top)

        filters = W.QHBoxLayout()
        self.search_box = W.QLineEdit()
        self.search_box.setPlaceholderText("Filter by mouse, drug, or filename…")
        self.search_box.textChanged.connect(self._apply_filter)
        self.infusion_only = W.QCheckBox("Infusion-like only")
        self.infusion_only.setToolTip("Hide reward/tone files and show likely infusion recordings (Saline, Cocaine, Meth, Sham, FPOnly).")
        self.infusion_only.toggled.connect(self._apply_filter)
        select_all = W.QPushButton("Select visible")
        select_none = W.QPushButton("Deselect visible")
        select_all.clicked.connect(lambda: self._set_visible_checked(True))
        select_none.clicked.connect(lambda: self._set_visible_checked(False))
        filters.addWidget(self.search_box, 1)
        filters.addWidget(self.infusion_only)
        filters.addWidget(select_all)
        filters.addWidget(select_none)
        layout.addLayout(filters)

        self.table = W.QTableWidget(len(recordings), 7)
        self.table.setHorizontalHeaderLabels(["Add", "Mouse", "Drug", "File", "Sweep", "Duration", "Channels"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, W.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, W.QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(2, W.QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(3, W.QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, W.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, W.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(6, W.QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(1, 95)
        self.table.setColumnWidth(2, 120)
        self.table.setColumnWidth(6, 175)

        for row_idx, rec in enumerate(recordings):
            mouse, drug = suggest_mouse_and_drug(rec.path)
            likely = is_likely_infusion_filename(rec.path.name)

            chk = W.QTableWidgetItem()
            chk.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(QtCore.Qt.CheckState.Checked if likely else QtCore.Qt.CheckState.Unchecked)
            self.table.setItem(row_idx, 0, chk)

            self.table.setItem(row_idx, 1, W.QTableWidgetItem(mouse))
            self.table.setItem(row_idx, 2, W.QTableWidgetItem(drug))

            file_item = W.QTableWidgetItem(rec.path.name)
            file_item.setToolTip(str(rec.path))
            file_item.setFlags(file_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row_idx, 3, file_item)

            if len(rec.sweeps) > 1:
                combo = W.QComboBox()
                for sw in rec.sweeps:
                    combo.addItem(f"{sw.name} ({sw.samples / rec.fs:.1f} s)", sw.name)
                self.table.setCellWidget(row_idx, 4, combo)
                self._row_sweeps.append(combo)
            else:
                sw_name = rec.sweeps[0].name
                sw_item = W.QTableWidgetItem(sw_name)
                sw_item.setFlags(sw_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row_idx, 4, sw_item)
                self._row_sweeps.append(sw_name)

            dur = rec.sweeps[0].samples / rec.fs
            dur_item = W.QTableWidgetItem(f"{dur:.1f} s")
            dur_item.setFlags(dur_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row_idx, 5, dur_item)

            ch_text = ", ".join(rec.names)
            ch_item = W.QTableWidgetItem(ch_text)
            ch_item.setToolTip("\n".join(f"{i + 1}: {n} [{rec.units[i]}]" for i, n in enumerate(rec.names)))
            ch_item.setFlags(ch_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row_idx, 6, ch_item)

        layout.addWidget(self.table, 1)

        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        buttons.button(W.QDialogButtonBox.StandardButton.Ok).setText("Add selected")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _apply_filter(self):
        needle = self.search_box.text().strip().casefold()
        only_inf = self.infusion_only.isChecked()
        for row_idx, rec in enumerate(self._recordings):
            mouse = self.table.item(row_idx, 1).text().casefold()
            drug = self.table.item(row_idx, 2).text().casefold()
            fname = rec.path.name.casefold()
            matches_text = not needle or needle in mouse or needle in drug or needle in fname
            matches_kind = not only_inf or is_likely_infusion_filename(rec.path.name)
            self.table.setRowHidden(row_idx, not (matches_text and matches_kind))

    def _set_visible_checked(self, checked: bool):
        state = QtCore.Qt.CheckState.Checked if checked else QtCore.Qt.CheckState.Unchecked
        for row_idx in range(self.table.rowCount()):
            if not self.table.isRowHidden(row_idx):
                self.table.item(row_idx, 0).setCheckState(state)

    def selected_recordings(self) -> list[tuple[Recording, str, str, str]]:
        """Return (Recording, sweep_name, mouse, drug) for every checked row."""
        chosen: list[tuple[Recording, str, str, str]] = []
        for row_idx, rec in enumerate(self._recordings):
            if self.table.item(row_idx, 0).checkState() != QtCore.Qt.CheckState.Checked:
                continue
            sw_ctrl = self._row_sweeps[row_idx]
            sweep_name = sw_ctrl.currentData() if isinstance(sw_ctrl, W.QComboBox) else sw_ctrl
            mouse = self.table.item(row_idx, 1).text().strip() or "Mouse1"
            drug = self.table.item(row_idx, 2).text().strip() or "Condition"
            chosen.append((rec, sweep_name, mouse, drug))
        return chosen


class InfusionMultiPanel(W.QWidget):
    """Isolated full-window FP-only multi-drug and multi-mouse infusion comparison workspace."""

    run_requested = QtCore.Signal()
    export_requested = QtCore.Signal()
    add_files_requested = QtCore.Signal()
    scan_folder_requested = QtCore.Signal()
    load_dataset_requested = QtCore.Signal()
    save_dataset_requested = QtCore.Signal()
    settings_changed = QtCore.Signal()

    def __init__(
        self,
        processing: Parameters,
        params: MultiInfusionParameters | None = None,
        default_dir: Path | str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._params_init = params or MultiInfusionParameters()
        self._proc_init = processing
        self._default_dir = Path(default_dir) if default_dir else None
        self._recordings: dict[Path, Recording] = {}
        self._entries: dict[str, InfusionEntry] = {}
        self._next_id = 1
        self._updating_table = False
        self._updating_controls = False
        self.result: MultiInfusionResult | None = None
        self.drug_checks: dict[str, W.QCheckBox] = {}
        self._within_qc_items: list[tuple[pg.PlotItem, object]] = []
        self._across_qc_items: list[tuple[pg.PlotItem, object]] = []
        self._ctrl_proj_items: list[tuple[pg.PlotItem, object]] = []
        self._ctrl_diag: ControlFitDiagnostic | None = None

        self._build_ui()
        self._sync_mode_controls()
        self.clear_results("Add H5 recordings (or scan a folder), verify Mouse & Drug labels, then click Run comparison.")

    def _build_ui(self) -> None:
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(4)

        splitter = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(splitter, 1)

        # ---- Left pane: dataset table, FP demodulation, and fit controls ----
        left_inner = W.QWidget()
        left_inner.setMinimumWidth(340)
        left_layout = W.QVBoxLayout(left_inner)
        left_layout.setContentsMargins(4, 4, 8, 4)
        left_layout.setSpacing(6)

        left_scroll = W.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_inner)
        left_scroll.setMinimumWidth(355)
        splitter.addWidget(left_scroll)
        self.left_pane = left_inner

        # 1 · Mouse & Drug Recordings
        ds_group = W.QGroupBox("1 · Mouse && Drug Recordings")
        ds_layout = W.QVBoxLayout(ds_group)
        ds_layout.setSpacing(4)

        btn_row1 = W.QHBoxLayout()
        self.add_h5_button = W.QPushButton("Add H5…")
        self.scan_button = W.QPushButton("Scan folder…")
        self.remove_button = W.QPushButton("Remove")
        self.clear_button = W.QPushButton("Clear")
        self.add_h5_button.clicked.connect(self.add_files_requested.emit)
        self.scan_button.clicked.connect(self.scan_folder_requested.emit)
        self.remove_button.clicked.connect(self._remove_selected_rows)
        self.clear_button.clicked.connect(self.clear_entries)
        for btn in (self.add_h5_button, self.scan_button, self.remove_button, self.clear_button):
            btn_row1.addWidget(btn)
        ds_layout.addLayout(btn_row1)

        btn_row2 = W.QHBoxLayout()
        self.load_list_button = W.QPushButton("Load list…")
        self.save_list_button = W.QPushButton("Save list…")
        self.load_list_button.clicked.connect(self.load_dataset_requested.emit)
        self.save_list_button.clicked.connect(self.save_dataset_requested.emit)
        btn_row2.addWidget(self.load_list_button)
        btn_row2.addWidget(self.save_list_button)
        btn_row2.addStretch(1)
        ds_layout.addLayout(btn_row2)

        self.table = W.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Use", "Mouse", "Drug", "File", "Sweep", "Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(185)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(_COL_USE, W.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_MOUSE, W.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(_COL_DRUG, W.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(_COL_FILE, W.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(_COL_SWEEP, W.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_STATUS, W.QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(_COL_MOUSE, 68)
        self.table.setColumnWidth(_COL_DRUG, 88)
        self.table.setColumnWidth(_COL_STATUS, 110)
        self.table.itemChanged.connect(self._table_item_changed)
        ds_layout.addWidget(self.table, 1)

        ref_row = W.QHBoxLayout()
        ref_row.addWidget(W.QLabel("Reference / Control"))
        self.reference_drug = W.QComboBox()
        self.reference_drug.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.reference_drug.setMinimumContentsLength(10)
        self.reference_drug.addItem("None", "")
        self.reference_drug.currentIndexChanged.connect(self._reference_changed)
        ref_row.addWidget(self.reference_drug, 1)
        ds_layout.addLayout(ref_row)
        left_layout.addWidget(ds_group)

        # 2 · FP Processing (FP + Syringe only)
        proc_group = W.QGroupBox("2 · FP Processing (FP + Syringe)")
        proc_form = W.QFormLayout(proc_group)
        proc_form.setVerticalSpacing(3)
        p = self._params_init
        proc = self._proc_init

        self.processing_mode = W.QComboBox()
        for key, label in PROCESSING_MODES:
            self.processing_mode.addItem(label, key)
        self.processing_mode.setCurrentIndex(max(0, self.processing_mode.findData(proc.processing_mode)))

        self.fp_color = W.QComboBox()
        self.fp_color.addItem("Red FP", "red")
        self.fp_color.addItem("Green FP", "green")
        self.fp_color.setCurrentIndex(max(0, self.fp_color.findData(p.fp_color)))

        ch_row = W.QHBoxLayout()
        ch_row.setContentsMargins(0, 0, 0, 0)
        self.fp_channel = W.QSpinBox()
        self.fp_channel.setRange(1, 256)
        self.fp_channel.setValue(proc.fp_channel)
        self.green_channel = W.QSpinBox()
        self.green_channel.setRange(1, 256)
        self.green_channel.setValue(proc.green_channel)
        self.syringe_channel = W.QSpinBox()
        self.syringe_channel.setRange(1, 256)
        self.syringe_channel.setValue(proc.syringe_channel)
        for lbl, box in (("Red", self.fp_channel), ("Grn", self.green_channel), ("Syr", self.syringe_channel)):
            ch_row.addWidget(W.QLabel(lbl))
            ch_row.addWidget(box)
        ch_widget = W.QWidget()
        ch_widget.setLayout(ch_row)

        self.carrier_hz = number(proc.carrier_hz, 0.01, 1000000.0, " Hz", 3)
        self.green_carrier_hz = number(proc.green_carrier_hz, 0.01, 1000000.0, " Hz", 3)
        self.lowpass_hz = number(proc.lowpass_hz, 0.01, 100000.0, " Hz", 3)
        self.output_hz = number(proc.output_hz, 0.01, 1000000.0, " Hz", 3)
        self.pulse_threshold_v = number(proc.pulse_threshold_v, -100.0, 100.0, " V", 3)

        self.red_ttl_channel = W.QSpinBox()
        self.red_ttl_channel.setRange(0, 256)
        self.red_ttl_channel.setSpecialValueText("Same as FP")
        self.red_ttl_channel.setToolTip("Same as FP (0 or equal to Red FP channel) uses the WaveSurfer AO schedule; set a different AI channel only if TTL is recorded separately.")
        self.red_ttl_channel.setValue(proc.red_ttl_channel)
        self.green_ttl_channel = W.QSpinBox()
        self.green_ttl_channel.setRange(0, 256)
        self.green_ttl_channel.setSpecialValueText("Same as FP")
        self.green_ttl_channel.setToolTip("Same as FP (0 or equal to Green FP channel) uses the WaveSurfer AO schedule; set a different AI channel only if TTL is recorded separately.")
        self.green_ttl_channel.setValue(proc.green_ttl_channel)
        self.ttl_period_ms = number(proc.ttl_period_ms, 0.2, 10000.0, " ms", 3)
        self.ttl_pulse_ms = number(proc.ttl_pulse_ms, 0.05, 10000.0, " ms", 3)
        self.red_ttl_delay_ms = number(proc.red_ttl_delay_ms, 0.0, 10000.0, " ms", 3)
        self.green_ttl_delay_ms = number(proc.green_ttl_delay_ms, 0.0, 10000.0, " ms", 3)
        self.ttl_skip_ms = number(proc.ttl_skip_ms, 0.0, 1000.0, " ms", 3)
        self.ttl_avg_ms = number(proc.ttl_avg_ms, 0.05, 1000.0, " ms", 3)
        self.ttl_dark_skip_ms = number(proc.ttl_dark_skip_ms, 0.0, 1000.0, " ms", 3)
        self.ttl_dark_avg_ms = number(proc.ttl_dark_avg_ms, 0.0, 1000.0, " ms", 3)
        self.ttl_dark_avg_ms.setSpecialValueText("Full dark")
        self.ttl_threshold_v = number(proc.ttl_threshold_v, -100.0, 100.0, " V", 3)
        self.ttl_subtract_dark = W.QCheckBox("Subtract dark")
        self.ttl_subtract_dark.setChecked(proc.ttl_subtract_dark)
        self.ttl_subtract_dark.setToolTip("Subtract per-cycle dark-cycle mean from each LED ON average.")
        self.ttl_dual_led = W.QCheckBox("Dual-LED mask")
        self.ttl_dual_led.setChecked(proc.red_enabled and proc.green_enabled)
        self.ttl_dual_led.setToolTip("Exclude the other LED's schedule/TTL from dark cycles when both wavelengths were delivered.")

        proc_form.addRow("Method", self.processing_mode)
        proc_form.addRow("FP color", self.fp_color)
        proc_form.addRow("Ch (R / G / Syr)", ch_widget)

        self._demod_proc_rows: list[tuple[W.QWidget, W.QWidget]] = []
        for label_text, widget in (
            ("Carriers (R / G)", self._pair_widget(self.carrier_hz, self.green_carrier_hz)),
            ("LP / Output rate", self._pair_widget(self.lowpass_hz, self.output_hz)),
        ):
            lbl = W.QLabel(label_text)
            proc_form.addRow(lbl, widget)
            self._demod_proc_rows.append((lbl, widget))

        self._ttl_proc_rows: list[tuple[W.QWidget | None, W.QWidget]] = []
        for label_text, widget in (
            ("Period / Pulse", self._pair_widget(self.ttl_period_ms, self.ttl_pulse_ms)),
            ("Delay (R / G)", self._pair_widget(self.red_ttl_delay_ms, self.green_ttl_delay_ms)),
            ("Skip / Avg (ms)", self._pair_widget(self.ttl_skip_ms, self.ttl_avg_ms)),
            ("Dark skip / win", self._pair_widget(self.ttl_dark_skip_ms, self.ttl_dark_avg_ms)),
            ("TTL Ch (R / G)", self._pair_widget(self.red_ttl_channel, self.green_ttl_channel)),
            ("TTL thresh", self.ttl_threshold_v),
        ):
            lbl = W.QLabel(label_text)
            proc_form.addRow(lbl, widget)
            self._ttl_proc_rows.append((lbl, widget))
        ttl_flags = self._pair_widget(self.ttl_subtract_dark, self.ttl_dual_led)
        proc_form.addRow(ttl_flags)
        self._ttl_proc_rows.append((None, ttl_flags))

        proc_form.addRow("Syringe thresh", self.pulse_threshold_v)
        self.post_filter_selector = PostFilterSelector(
            filter_type=proc.post_filter,
            cutoff_hz=proc.post_filter_hz,
            order=proc.post_filter_order,
        )
        proc_form.addRow(self.post_filter_selector)
        self.dark_baseline_selector = DarkBaselineSelector(
            enabled=proc.dark_baseline_enabled,
            path=proc.dark_baseline_path,
            sweep=proc.dark_baseline_sweep,
            default_dir=self._default_dir,
        )
        proc_form.addRow(self.dark_baseline_selector)
        left_layout.addWidget(proc_group)

        # 3 · Alignment & Normalization
        fit_group = W.QGroupBox("3 · Alignment && Normalization")
        fit_form = W.QFormLayout(fit_group)
        fit_form.setVerticalSpacing(3)

        self.analysis_mode = W.QComboBox()
        for key, label in ANALYSIS_MODES:
            self.analysis_mode.addItem(label, key)
        self.analysis_mode.setCurrentIndex(max(0, self.analysis_mode.findData(p.analysis_mode)))

        self.model = W.QComboBox()
        for key, label, desc in BLEACH_MODELS:
            self.model.addItem(label, key)
            self.model.setItemData(self.model.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.model.setCurrentIndex(max(0, self.model.findData(p.model)))

        self.signal = W.QComboBox()
        for key, label in BLEACH_SIGNALS:
            self.signal.addItem(label, key)
        self.signal.setCurrentIndex(max(0, self.signal.findData(p.signal)))

        # Bleach-specific controls
        self.detrend_with_control = W.QCheckBox("Detrend with control double exp")
        self.detrend_with_control.setChecked(p.detrend_with_control)

        self.control_scaling = W.QComboBox()
        for key, label, desc in CONTROL_SCALING_MODES:
            self.control_scaling.addItem(label, key)
            self.control_scaling.setItemData(self.control_scaling.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.control_scaling.setCurrentIndex(max(0, self.control_scaling.findData(p.control_scaling)))

        self.control_align = W.QComboBox()
        self.control_align.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.control_align.setMinimumContentsLength(12)
        for key, label, desc in CONTROL_ALIGN_MODES:
            self.control_align.addItem(label, key)
            self.control_align.setItemData(self.control_align.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.control_align.setCurrentIndex(max(0, self.control_align.findData(p.control_align)))
        self.control_align.setToolTip(
            "How the Reference / Control bleaching curve B(t) is aligned in time to each treatment sweep:\n"
            "• WaveSurfer onset (t = 0): match bleaching from recording/LED start t = 0 "
            "(recommended when infusion delays differ; e.g. Baseline = Manual sweep time 0–600 s).\n"
            "• 1st infusion onset: match bleaching relative to each sweep's 1st syringe infusion."
        )

        self.baseline_window = W.QComboBox()
        self.baseline_window.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.baseline_window.setMinimumContentsLength(12)
        for key, label in BASELINE_WINDOW_MODES:
            self.baseline_window.addItem(label, key)
        self.baseline_window.setCurrentIndex(max(0, self.baseline_window.findData(p.baseline_window)))
        self.baseline_window.setToolTip(
            "Select the baseline period used for fitting (including Step 3 Saline linear scaling) and Z-score normalization:\n"
            "• Auto pre-infusion (0 → 1st inf): sweep Start (default 0 s) up to 1st infusion onset.\n"
            "• Before 1st infusion (rel): period relative to 1st infusion onset (e.g. −600 s to 0 s or −600 s to −30 s).\n"
            "• Manual sweep time: absolute WaveSurfer data onset time Start to End "
            "(e.g. 0 to 600 s = 0–10 min for both Saline and treatments)."
        )

        self.baseline_start = number(p.baseline_start_s, 0.0, 86400.0, " s", 2)
        self.baseline_start.setToolTip("Baseline start in WaveSurfer sweep seconds.")
        self.baseline_end = number(p.baseline_end_s, 0.01, 86400.0, " s", 2)
        self.baseline_end.setToolTip("Manual baseline end in WaveSurfer sweep seconds.")
        self.baseline_rel_start = number(p.baseline_rel_start_s, -86400.0, -0.01, " s", 2)
        self.baseline_rel_start.setToolTip(
            "Baseline start relative to 1st infusion onset (negative seconds, e.g. −600 s = 10 min before 1st infusion)."
        )
        self.baseline_rel_end = number(p.baseline_rel_end_s, -86400.0, 0.0, " s", 2)
        self.baseline_rel_end.setToolTip(
            "Baseline end relative to 1st infusion onset (0 s = at 1st infusion onset; e.g. −30 s stops 30 s before infusion)."
        )

        self.grid_mode = W.QComboBox()
        for key, label in GRID_MODES:
            self.grid_mode.addItem(label, key)
        self.grid_mode.setCurrentIndex(max(0, self.grid_mode.findData(p.grid_mode)))

        self.window_pre = number(p.window_pre_s, 0.01, 86400.0, " s", 1)
        self.window_post = number(p.window_post_s, 0.01, 86400.0, " s", 1)

        # Epoch-specific controls
        self.epoch_pre = number(p.epoch_pre_s, 0.01, 7200.0, " s", 1)
        self.epoch_post = number(p.epoch_post_s, 0.01, 7200.0, " s", 1)
        self.epoch_mode = W.QComboBox()
        for key, label in INFUSION_EPOCH_MODES:
            self.epoch_mode.addItem(label, key)
        self.epoch_mode.setCurrentIndex(max(0, self.epoch_mode.findData(p.epoch_mode)))

        self.smooth = number(p.smooth_s, 0.0, 600.0, " s", 1)
        self.smooth.setSpecialValueText("Off")

        fit_form.addRow("Workflow", self.analysis_mode)
        fit_form.addRow("Model / Metric", self._pair_widget(self.model, self.signal))
        self.spont_config = SpontPeakConfigRow(
            p.spont_min_height_pct, p.spont_top_pct, p.spont_min_distance_s
        )
        self.spont_config.bind_signal(self.signal)
        fit_form.addRow(self.spont_config)

        self._bleach_box = W.QWidget()
        bl_form = W.QFormLayout(self._bleach_box)
        bl_form.setContentsMargins(0, 0, 0, 0)
        bl_form.setVerticalSpacing(3)
        bl_form.addRow(self.detrend_with_control)
        self._control_scaling_label = W.QLabel("Control scale")
        bl_form.addRow(self._control_scaling_label, self.control_scaling)
        self._control_align_label = W.QLabel("Control align")
        bl_form.addRow(self._control_align_label, self.control_align)
        bl_form.addRow("Baseline", self.baseline_window)
        self._sweep_base_label = W.QLabel("Start / End")
        self._sweep_base_widget = self._pair_widget(self.baseline_start, self.baseline_end)
        bl_form.addRow(self._sweep_base_label, self._sweep_base_widget)
        self._rel_base_label = W.QLabel("Pre-inf (s)")
        self._rel_base_widget = self._pair_widget(self.baseline_rel_start, self.baseline_rel_end)
        bl_form.addRow(self._rel_base_label, self._rel_base_widget)
        bl_form.addRow("Aligned grid", self.grid_mode)
        self._custom_grid_widget = self._pair_widget(self.window_pre, self.window_post)
        self._custom_grid_label = W.QLabel("Pre / Post (s)")
        bl_form.addRow(self._custom_grid_label, self._custom_grid_widget)
        fit_form.addRow(self._bleach_box)

        self._epoch_box = W.QWidget()
        ep_form = W.QFormLayout(self._epoch_box)
        ep_form.setContentsMargins(0, 0, 0, 0)
        ep_form.setVerticalSpacing(3)
        ep_form.addRow("Epoch mode", self.epoch_mode)
        ep_form.addRow("Before / After", self._pair_widget(self.epoch_pre, self.epoch_post))
        fit_form.addRow(self._epoch_box)

        fit_form.addRow("Display smooth", self.smooth)
        left_layout.addWidget(fit_group)

        actions = W.QHBoxLayout()
        self.run_button = W.QPushButton("Run comparison")
        self.run_button.setStyleSheet("background:#147d80;color:white;font-weight:600;padding:8px;")
        self.run_button.clicked.connect(self.run_requested.emit)
        self.export_button = W.QPushButton("Export multi-comparison…")
        self.export_button.clicked.connect(self.export_requested.emit)
        actions.addWidget(self.run_button, 1)
        actions.addWidget(self.export_button)
        left_layout.addLayout(actions)
        left_layout.addStretch(1)

        # ---- Right pane: Within-Mouse & Across-Mice tabs ----
        right = W.QWidget()
        right_layout = W.QVBoxLayout(right)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(4)

        self.view_tabs = W.QTabWidget()
        right_layout.addWidget(self.view_tabs, 1)
        splitter.addWidget(right)
        splitter.setSizes([380, 960])
        splitter.setStretchFactor(1, 1)

        self._build_within_tab(p)
        self._build_across_tab(p)
        self._build_control_fit_tab()

        # Connect parameter invalidation signals
        for combo in (
            self.processing_mode, self.fp_color, self.analysis_mode, self.model, self.signal,
            self.control_scaling, self.control_align, self.baseline_window, self.grid_mode, self.epoch_mode,
        ):
            combo.currentIndexChanged.connect(lambda *_: self._fit_param_changed())
        for spinbox in (
            self.fp_channel, self.green_channel, self.syringe_channel,
            self.carrier_hz, self.green_carrier_hz, self.lowpass_hz, self.output_hz,
            self.red_ttl_channel, self.green_ttl_channel,
            self.ttl_period_ms, self.ttl_pulse_ms, self.red_ttl_delay_ms, self.green_ttl_delay_ms,
            self.ttl_skip_ms, self.ttl_avg_ms, self.ttl_dark_skip_ms, self.ttl_dark_avg_ms,
            self.ttl_threshold_v, self.pulse_threshold_v, self.baseline_start, self.baseline_end,
            self.baseline_rel_start, self.baseline_rel_end,
            self.window_pre, self.window_post, self.epoch_pre, self.epoch_post, self.smooth,
        ):
            spinbox.valueChanged.connect(lambda *_: self._fit_param_changed())
        self.detrend_with_control.toggled.connect(lambda *_: self._fit_param_changed())
        for check in (self.ttl_subtract_dark, self.ttl_dual_led):
            check.toggled.connect(lambda *_: self._fit_param_changed())
        self.dark_baseline_selector.changed.connect(self._fit_param_changed)
        self.post_filter_selector.changed.connect(self._fit_param_changed)
        self.spont_config.changed.connect(self._fit_param_changed)

    @staticmethod
    def _pair_widget(left: W.QWidget, right: W.QWidget) -> W.QWidget:
        box = W.QWidget()
        row = W.QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(left, 1)
        row.addWidget(right, 1)
        return box

    def _build_within_tab(self, p: MultiInfusionParameters) -> None:
        tab = W.QWidget()
        layout = W.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        bar = W.QHBoxLayout()
        bar.addWidget(W.QLabel("Mouse"))
        self.mouse_box = W.QComboBox()
        self.mouse_box.setMinimumContentsLength(10)
        self.mouse_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mouse_box.currentIndexChanged.connect(lambda *_: self._render_within())
        bar.addWidget(self.mouse_box)

        self.within_subtract_check = W.QCheckBox("Subtract reference")
        self.within_subtract_check.setChecked(p.show_subtracted)
        self.within_subtract_check.toggled.connect(lambda checked: self._sync_subtract_toggle(checked, source="within"))
        bar.addWidget(self.within_subtract_check)

        bar.addWidget(W.QLabel("Trace"))
        self.within_trace_mode = W.QComboBox()
        for key, label in TRACE_DISPLAY_MODES:
            self.within_trace_mode.addItem(label, key)
        self.within_trace_mode.setCurrentIndex(max(0, self.within_trace_mode.findData(p.trace_display)))
        self.within_trace_mode.setEnabled(False)
        self.within_trace_mode.setToolTip("Set Display smooth > 0 s and run comparison to switch between smoothed and before-smoothing traces.")
        self.within_trace_mode.currentIndexChanged.connect(
            lambda *_: self._sync_trace_display(self.within_trace_mode.currentData(), source="within")
        )
        bar.addWidget(self.within_trace_mode)
        bar.addStretch(1)

        self.within_fit_button = W.QPushButton("Fit view")
        self.within_fit_button.clicked.connect(self.fit_within_view)
        bar.addWidget(self.within_fit_button)
        layout.addLayout(bar)

        qc_bar = W.QHBoxLayout()
        qc_bar.setContentsMargins(0, 0, 0, 0)
        qc_bar.addWidget(W.QLabel("Inspect fit"))
        self.within_qc_box = W.QComboBox()
        self.within_qc_box.setMinimumContentsLength(14)
        self.within_qc_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.within_qc_box.currentIndexChanged.connect(lambda *_: self._render_within_qc(fit_y=True))
        qc_bar.addWidget(self.within_qc_box, 1)
        layout.addLayout(qc_bar)

        self.within_summary = W.QLabel()
        self.within_summary.setWordWrap(True)
        self.within_summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.within_summary.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Minimum)
        layout.addWidget(self.within_summary)

        self.within_graphics = pg.GraphicsLayoutWidget()
        self.within_graphics.setBackground("w")
        self.within_graphics.setMinimumHeight(260)
        self.within_graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.within_graphics.ci.setSpacing(4)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.setWidget(self.within_graphics)
        layout.addWidget(scroll, 1)

        self.within_main_plot = self.within_graphics.addPlot(row=0, col=0)
        self.within_qc_plot = self.within_graphics.addPlot(row=1, col=0)
        self.within_graphics.ci.layout.setRowStretchFactor(0, 3)
        self.within_graphics.ci.layout.setRowStretchFactor(1, 2)
        self.within_qc_plot.setXLink(self.within_main_plot)
        self.within_main_plot.hideAxis("bottom")

        legend_bg = dict(brush=pg.mkBrush(255, 255, 255, 220), pen=pg.mkPen("#d5dfe6"))
        self.within_main_plot.addLegend(offset=(-8, 3), colCount=3, **legend_bg)
        self.within_qc_plot.addLegend(offset=(-8, 3), colCount=2, **legend_bg)
        for plot in (self.within_main_plot, self.within_qc_plot):
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(59)
            plot.getAxis("left").enableAutoSIPrefix(False)
        self.within_main_plot.addItem(
            pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#777777", style=QtCore.Qt.PenStyle.DashLine)),
            ignoreBounds=True,
        )
        zero_line = pg.InfiniteLine(
            pos=0, angle=90, pen=pg.mkPen("#d17a20", width=1.2, style=QtCore.Qt.PenStyle.DashLine)
        )
        zero_line.setZValue(-8)
        self.within_main_plot.addItem(zero_line, ignoreBounds=True)
        self.within_main_plot.setLabel("left", "ΔF/F₀ (%)")
        self.within_qc_plot.setLabel("left", "Extracted FP")
        self.within_qc_plot.setLabel("bottom", "Time from infusion onset", units="s")

        self.within_baseline_region = pg.LinearRegionItem(
            (0, 0), movable=False, brush=(230, 176, 60, 32), pen=pg.mkPen(None)
        )
        self.within_baseline_region.setZValue(-10)
        self.within_qc_plot.addItem(self.within_baseline_region, ignoreBounds=True)
        self.within_edge_regions = []
        for _ in range(2):
            edge = pg.LinearRegionItem((0, 0), movable=False, brush=(215, 70, 70, 26), pen=pg.mkPen(None))
            edge.setZValue(-11)
            self.within_qc_plot.addItem(edge, ignoreBounds=True)
            self.within_edge_regions.append(edge)
        self.within_qc_env = self.within_qc_plot.plot(pen=pg.mkPen("#425969", width=1.0))
        self.within_qc_f0 = self.within_qc_plot.plot(pen=pg.mkPen("#c86d1f", width=2.0))
        self.within_qc_env.setDownsampling(auto=True, method="peak")
        self.within_qc_env.setClipToView(True)
        self.within_qc_f0.setDownsampling(auto=True, method="peak")
        self.within_qc_f0.setClipToView(True)
        self._within_drug_curves: list[pg.PlotDataItem] = []

        self.view_tabs.addTab(tab, "Within-Mouse Comparison")

    def _build_across_tab(self, p: MultiInfusionParameters) -> None:
        tab = W.QWidget()
        layout = W.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        bar = W.QHBoxLayout()
        self.show_mice_check = W.QCheckBox("Show individual mice")
        self.show_mice_check.setChecked(p.show_individual_mice)
        self.show_mice_check.toggled.connect(self._individual_mice_toggled)
        bar.addWidget(self.show_mice_check)

        self.across_subtract_check = W.QCheckBox("Subtract reference")
        self.across_subtract_check.setChecked(p.show_subtracted)
        self.across_subtract_check.toggled.connect(lambda checked: self._sync_subtract_toggle(checked, source="across"))
        bar.addWidget(self.across_subtract_check)

        bar.addWidget(W.QLabel("Trace"))
        self.across_trace_mode = W.QComboBox()
        for key, label in TRACE_DISPLAY_MODES:
            self.across_trace_mode.addItem(label, key)
        self.across_trace_mode.setCurrentIndex(max(0, self.across_trace_mode.findData(p.trace_display)))
        self.across_trace_mode.setEnabled(False)
        self.across_trace_mode.setToolTip("Set Display smooth > 0 s and run comparison to switch between smoothed and before-smoothing traces.")
        self.across_trace_mode.currentIndexChanged.connect(
            lambda *_: self._sync_trace_display(self.across_trace_mode.currentData(), source="across")
        )
        bar.addWidget(self.across_trace_mode)
        bar.addStretch(1)

        self.across_fit_button = W.QPushButton("Fit view")
        self.across_fit_button.clicked.connect(self.fit_across_view)
        bar.addWidget(self.across_fit_button)
        layout.addLayout(bar)

        self.drug_filter_row = W.QHBoxLayout()
        self.drug_filter_row.setContentsMargins(0, 0, 0, 0)
        self.drug_filter_row.setSpacing(8)
        self.drug_filter_row.addWidget(W.QLabel("Drugs:"))
        self.drug_filter_row.addStretch(1)
        self.drug_filter_row.addWidget(W.QLabel("Inspect fit"))
        self.across_qc_box = W.QComboBox()
        self.across_qc_box.setMinimumContentsLength(12)
        self.across_qc_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.across_qc_box.currentIndexChanged.connect(lambda *_: self._render_across_qc(fit_y=True))
        self.drug_filter_row.addWidget(self.across_qc_box, 1)
        layout.addLayout(self.drug_filter_row)

        self.across_summary = W.QLabel()
        self.across_summary.setWordWrap(True)
        self.across_summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.across_summary.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Minimum)
        layout.addWidget(self.across_summary)

        self.across_graphics = pg.GraphicsLayoutWidget()
        self.across_graphics.setBackground("w")
        self.across_graphics.setMinimumHeight(260)
        self.across_graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.across_graphics.ci.setSpacing(4)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.setWidget(self.across_graphics)
        layout.addWidget(scroll, 1)

        self.across_main_plot = self.across_graphics.addPlot(row=0, col=0)
        self.across_qc_plot = self.across_graphics.addPlot(row=1, col=0)
        self.across_graphics.ci.layout.setRowStretchFactor(0, 3)
        self.across_graphics.ci.layout.setRowStretchFactor(1, 2)
        self.across_qc_plot.setXLink(self.across_main_plot)
        self.across_main_plot.hideAxis("bottom")

        legend_bg = dict(brush=pg.mkBrush(255, 255, 255, 220), pen=pg.mkPen("#d5dfe6"))
        self.across_main_plot.addLegend(offset=(-8, 3), colCount=3, **legend_bg)
        self.across_qc_plot.addLegend(offset=(-8, 3), colCount=2, **legend_bg)
        for plot in (self.across_main_plot, self.across_qc_plot):
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(59)
            plot.getAxis("left").enableAutoSIPrefix(False)
        self.across_main_plot.addItem(
            pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#777777", style=QtCore.Qt.PenStyle.DashLine)),
            ignoreBounds=True,
        )
        zero_line = pg.InfiniteLine(
            pos=0, angle=90, pen=pg.mkPen("#d17a20", width=1.2, style=QtCore.Qt.PenStyle.DashLine)
        )
        zero_line.setZValue(-8)
        self.across_main_plot.addItem(zero_line, ignoreBounds=True)
        self.across_main_plot.setLabel("left", "ΔF/F₀ (%)")
        self.across_qc_plot.setLabel("left", "Extracted FP")
        self.across_qc_plot.setLabel("bottom", "Time from infusion onset", units="s")

        self.across_baseline_region = pg.LinearRegionItem(
            (0, 0), movable=False, brush=(230, 176, 60, 32), pen=pg.mkPen(None)
        )
        self.across_baseline_region.setZValue(-10)
        self.across_qc_plot.addItem(self.across_baseline_region, ignoreBounds=True)
        self.across_edge_regions = []
        for _ in range(2):
            edge = pg.LinearRegionItem((0, 0), movable=False, brush=(215, 70, 70, 26), pen=pg.mkPen(None))
            edge.setZValue(-11)
            self.across_qc_plot.addItem(edge, ignoreBounds=True)
            self.across_edge_regions.append(edge)
        self.across_qc_env = self.across_qc_plot.plot(pen=pg.mkPen("#425969", width=1.0))
        self.across_qc_f0 = self.across_qc_plot.plot(pen=pg.mkPen("#c86d1f", width=2.0))
        self.across_qc_env.setDownsampling(auto=True, method="peak")
        self.across_qc_env.setClipToView(True)
        self.across_qc_f0.setDownsampling(auto=True, method="peak")
        self.across_qc_f0.setClipToView(True)
        self._across_items: list[object] = []

        self.view_tabs.addTab(tab, "Across-Mice Comparison")

    def _build_control_fit_tab(self) -> None:
        tab = W.QWidget()
        layout = W.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        bar = W.QHBoxLayout()
        bar.addWidget(W.QLabel("Mouse"))
        self.ctrl_mouse_box = W.QComboBox()
        self.ctrl_mouse_box.setMinimumContentsLength(7)
        self.ctrl_mouse_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ctrl_mouse_box.currentIndexChanged.connect(lambda *_: self._ctrl_mouse_changed())
        bar.addWidget(self.ctrl_mouse_box)

        bar.addWidget(W.QLabel("Sweep"))
        self.ctrl_entry_box = W.QComboBox()
        self.ctrl_entry_box.setMinimumContentsLength(10)
        self.ctrl_entry_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ctrl_entry_box.currentIndexChanged.connect(lambda *_: self._render_control_fit(fit_view=True))
        bar.addWidget(self.ctrl_entry_box, 1)

        self.ctrl_compare_check = W.QCheckBox("Compare both")
        self.ctrl_compare_check.setChecked(True)
        self.ctrl_compare_check.setToolTip(
            "Overlay both Proportional (α·B) and Constrained affine (a·B + c) lines to compare inside the pre-infusion window."
        )
        self.ctrl_compare_check.toggled.connect(lambda *_: self._render_control_fit(fit_view=False))
        bar.addWidget(self.ctrl_compare_check)

        self.ctrl_fit_button = W.QPushButton("Fit view")
        self.ctrl_fit_button.clicked.connect(self.fit_control_view)
        bar.addWidget(self.ctrl_fit_button)
        layout.addLayout(bar)

        self.ctrl_equation_label = W.QLabel()
        self.ctrl_equation_label.setWordWrap(True)
        self.ctrl_equation_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.ctrl_equation_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.ctrl_equation_label.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Minimum)
        self.ctrl_equation_label.setStyleSheet(
            "QLabel { background: #f5f8fa; border: 1px solid #d5dfe6; border-radius: 4px; "
            "padding: 5px 8px; color: #1d3544; }"
        )
        layout.addWidget(self.ctrl_equation_label)

        self.ctrl_graphics = pg.GraphicsLayoutWidget()
        self.ctrl_graphics.setBackground("w")
        self.ctrl_graphics.setMinimumHeight(260)
        self.ctrl_graphics.ci.setContentsMargins(2, 2, 2, 2)
        self.ctrl_graphics.ci.setSpacing(6)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.setWidget(self.ctrl_graphics)
        layout.addWidget(scroll, 1)

        self.ctrl_scatter_plot = self.ctrl_graphics.addPlot(row=0, col=0)
        self.ctrl_proj_plot = self.ctrl_graphics.addPlot(row=1, col=0)
        self.ctrl_graphics.ci.layout.setRowStretchFactor(0, 3)
        self.ctrl_graphics.ci.layout.setRowStretchFactor(1, 2)

        legend_bg = dict(brush=pg.mkBrush(255, 255, 255, 225), pen=pg.mkPen("#d5dfe6"))
        self.ctrl_scatter_plot.addLegend(offset=(8, 4), colCount=1, **legend_bg)
        self.ctrl_proj_plot.addLegend(offset=(-8, 3), colCount=3, **legend_bg)
        for plot in (self.ctrl_scatter_plot, self.ctrl_proj_plot):
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(59)
            plot.getAxis("left").enableAutoSIPrefix(False)

        self.ctrl_scatter_plot.setTitle("Step 3 · Pre-Infusion Fit: Drug F(t) vs. Control Curve B(t)", size="10pt")
        self.ctrl_scatter_plot.setLabel("left", "Drug FP env")
        self.ctrl_scatter_plot.setLabel("bottom", "Control curve B(t)")

        self.ctrl_scatter_item = pg.ScatterPlotItem(size=6, pen=pg.mkPen(None))
        self.ctrl_scatter_plot.addItem(self.ctrl_scatter_item)
        self.ctrl_prop_line = self.ctrl_scatter_plot.plot(pen=pg.mkPen("#1c7585", width=2.2))
        self.ctrl_aff_line = self.ctrl_scatter_plot.plot(pen=pg.mkPen("#c86d1f", width=2.2))

        self.ctrl_proj_plot.setTitle("Full-Sweep Baseline Projection", size="10pt")
        self.ctrl_proj_plot.setLabel("left", "FP env")
        self.ctrl_proj_plot.setLabel("bottom", "Time from infusion onset", units="s")
        self.ctrl_baseline_region = pg.LinearRegionItem(
            (0, 0), movable=False, brush=(230, 176, 60, 32), pen=pg.mkPen(None)
        )
        self.ctrl_baseline_region.setZValue(-10)
        self.ctrl_proj_plot.addItem(self.ctrl_baseline_region, ignoreBounds=True)
        self.ctrl_edge_regions = []
        for _ in range(2):
            edge = pg.LinearRegionItem((0, 0), movable=False, brush=(215, 70, 70, 26), pen=pg.mkPen(None))
            edge.setZValue(-11)
            self.ctrl_proj_plot.addItem(edge, ignoreBounds=True)
            self.ctrl_edge_regions.append(edge)
        self.ctrl_proj_env = self.ctrl_proj_plot.plot(pen=pg.mkPen("#425969", width=1.0))
        self.ctrl_proj_prop = self.ctrl_proj_plot.plot(pen=pg.mkPen("#1c7585", width=1.9))
        self.ctrl_proj_aff = self.ctrl_proj_plot.plot(pen=pg.mkPen("#c86d1f", width=1.9))
        for curve in (self.ctrl_proj_env, self.ctrl_proj_prop, self.ctrl_proj_aff):
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)

        self.view_tabs.addTab(tab, "Control Fit (Step 3)")

    # ---- Dataset management ----

    def recordings_map(self) -> dict[Path, Recording]:
        return dict(self._recordings)

    def entries(self) -> list[InfusionEntry]:
        ordered: list[InfusionEntry] = []
        for row in range(self.table.rowCount()):
            entry_id = self.table.item(row, _COL_USE).data(QtCore.Qt.ItemDataRole.UserRole)
            entry = self._entries.get(entry_id)
            if entry is not None:
                ordered.append(entry)
        return ordered

    def processing_parameters(self) -> Parameters:
        green = self.fp_color.currentData() == "green"
        dual = self.ttl_dual_led.isChecked()
        mode = self.processing_mode.currentData() or "demodulation"
        return Parameters(
            carrier_hz=self.carrier_hz.value(),
            lowpass_hz=self.lowpass_hz.value(),
            output_hz=self.output_hz.value(),
            fp_channel=self.fp_channel.value(),
            syringe_channel=self.syringe_channel.value(),
            pulse_threshold_v=self.pulse_threshold_v.value(),
            green_carrier_hz=self.green_carrier_hz.value(),
            green_channel=self.green_channel.value(),
            green_enabled=(green or (mode == "interleaved_ttl" and dual)),
            red_enabled=((not green) or (mode == "interleaved_ttl" and dual)),
            processing_mode=mode,
            red_ttl_channel=self.red_ttl_channel.value(),
            green_ttl_channel=self.green_ttl_channel.value(),
            ttl_period_ms=self.ttl_period_ms.value(),
            ttl_pulse_ms=self.ttl_pulse_ms.value(),
            green_ttl_delay_ms=self.green_ttl_delay_ms.value(),
            red_ttl_delay_ms=self.red_ttl_delay_ms.value(),
            ttl_threshold_v=self.ttl_threshold_v.value(),
            ttl_skip_ms=self.ttl_skip_ms.value(),
            ttl_avg_ms=self.ttl_avg_ms.value(),
            ttl_dark_skip_ms=self.ttl_dark_skip_ms.value(),
            ttl_dark_avg_ms=self.ttl_dark_avg_ms.value(),
            ttl_subtract_dark=self.ttl_subtract_dark.isChecked(),
            dark_baseline_enabled=self.dark_baseline_selector.is_enabled(),
            dark_baseline_path=self.dark_baseline_selector.file_path(),
            dark_baseline_sweep=self.dark_baseline_selector.sweep_name(),
            post_filter=self.post_filter_selector.filter_type(),
            post_filter_hz=self.post_filter_selector.cutoff_hz(),
            post_filter_order=self.post_filter_selector.order(),
        )

    def parameters(self) -> MultiInfusionParameters:
        return MultiInfusionParameters(
            analysis_mode=self.analysis_mode.currentData(),
            fp_color=self.fp_color.currentData(),
            model=self.model.currentData(),
            signal=self.signal.currentData(),
            smooth_s=self.smooth.value(),
            baseline_window=self.baseline_window.currentData(),
            baseline_start_s=self.baseline_start.value(),
            baseline_end_s=self.baseline_end.value(),
            grid_mode=self.grid_mode.currentData(),
            window_pre_s=self.window_pre.value(),
            window_post_s=self.window_post.value(),
            epoch_pre_s=self.epoch_pre.value(),
            epoch_post_s=self.epoch_post.value(),
            epoch_mode=self.epoch_mode.currentData(),
            reference_drug=self.reference_drug.currentData() or "",
            detrend_with_control=bool(
                self.detrend_with_control.isChecked() and bool(self.reference_drug.currentData())
            ),
            control_scaling=self.control_scaling.currentData() or "proportional",
            show_subtracted=self.across_subtract_check.isChecked(),
            show_individual_mice=self.show_mice_check.isChecked(),
            trace_display=self.across_trace_mode.currentData() or "smoothed",
            baseline_rel_start_s=self.baseline_rel_start.value(),
            baseline_rel_end_s=self.baseline_rel_end.value(),
            control_align=self.control_align.currentData() or "sweep",
            spont_min_height_pct=self.spont_config.values()[0],
            spont_top_pct=self.spont_config.values()[1],
            spont_min_distance_s=self.spont_config.values()[2],
        )

    def apply_loaded_dataset(
        self,
        entries: list[InfusionEntry],
        recordings: dict[Path, Recording],
        params: MultiInfusionParameters,
        processing: Parameters,
    ) -> None:
        self._updating_controls = True
        try:
            self.processing_mode.setCurrentIndex(max(0, self.processing_mode.findData(processing.processing_mode)))
            self.fp_color.setCurrentIndex(max(0, self.fp_color.findData(params.fp_color)))
            self.fp_channel.setValue(processing.fp_channel)
            self.green_channel.setValue(processing.green_channel)
            self.syringe_channel.setValue(processing.syringe_channel)
            self.carrier_hz.setValue(processing.carrier_hz)
            self.green_carrier_hz.setValue(processing.green_carrier_hz)
            self.lowpass_hz.setValue(processing.lowpass_hz)
            self.output_hz.setValue(processing.output_hz)
            self.red_ttl_channel.setValue(processing.red_ttl_channel)
            self.green_ttl_channel.setValue(processing.green_ttl_channel)
            self.ttl_period_ms.setValue(processing.ttl_period_ms)
            self.ttl_pulse_ms.setValue(processing.ttl_pulse_ms)
            self.red_ttl_delay_ms.setValue(processing.red_ttl_delay_ms)
            self.green_ttl_delay_ms.setValue(processing.green_ttl_delay_ms)
            self.ttl_skip_ms.setValue(processing.ttl_skip_ms)
            self.ttl_avg_ms.setValue(processing.ttl_avg_ms)
            self.ttl_dark_skip_ms.setValue(processing.ttl_dark_skip_ms)
            self.ttl_dark_avg_ms.setValue(processing.ttl_dark_avg_ms)
            self.ttl_threshold_v.setValue(processing.ttl_threshold_v)
            self.ttl_subtract_dark.setChecked(processing.ttl_subtract_dark)
            self.ttl_dual_led.setChecked(processing.red_enabled and processing.green_enabled)
            self.pulse_threshold_v.setValue(processing.pulse_threshold_v)
            self.dark_baseline_selector.set_values(
                processing.dark_baseline_enabled,
                processing.dark_baseline_path,
                processing.dark_baseline_sweep,
            )
            self.post_filter_selector.set_values(
                processing.post_filter,
                processing.post_filter_hz,
                processing.post_filter_order,
            )

            self.analysis_mode.setCurrentIndex(max(0, self.analysis_mode.findData(params.analysis_mode)))
            self.model.setCurrentIndex(max(0, self.model.findData(params.model)))
            self.signal.setCurrentIndex(max(0, self.signal.findData(params.signal)))
            self.detrend_with_control.setChecked(params.detrend_with_control)
            self.control_scaling.setCurrentIndex(max(0, self.control_scaling.findData(params.control_scaling)))
            self.control_align.setCurrentIndex(max(0, self.control_align.findData(params.control_align)))
            self.baseline_window.setCurrentIndex(max(0, self.baseline_window.findData(params.baseline_window)))
            self.baseline_start.setValue(params.baseline_start_s)
            self.baseline_end.setValue(params.baseline_end_s)
            self.baseline_rel_start.setValue(params.baseline_rel_start_s)
            self.baseline_rel_end.setValue(params.baseline_rel_end_s)
            self.grid_mode.setCurrentIndex(max(0, self.grid_mode.findData(params.grid_mode)))
            self.window_pre.setValue(params.window_pre_s)
            self.window_post.setValue(params.window_post_s)
            self.epoch_pre.setValue(params.epoch_pre_s)
            self.epoch_post.setValue(params.epoch_post_s)
            self.epoch_mode.setCurrentIndex(max(0, self.epoch_mode.findData(params.epoch_mode)))
            self.smooth.setValue(params.smooth_s)
            self.spont_config.set_values(
                params.spont_min_height_pct,
                params.spont_top_pct,
                params.spont_min_distance_s,
            )
            self.within_subtract_check.setChecked(params.show_subtracted)
            self.across_subtract_check.setChecked(params.show_subtracted)
            self.show_mice_check.setChecked(params.show_individual_mice)
            self.within_trace_mode.setCurrentIndex(max(0, self.within_trace_mode.findData(params.trace_display)))
            self.across_trace_mode.setCurrentIndex(max(0, self.across_trace_mode.findData(params.trace_display)))
        finally:
            self._updating_controls = False

        self.clear_entries(emit_changed=False)
        self._recordings.update({p.resolve(): r for p, r in recordings.items()})
        self.add_entries(
            [(recordings[e.path.resolve()], e.sweep_name, e.mouse, e.drug, e.enabled)
             for e in entries if e.path.resolve() in recordings]
        )
        idx = self.reference_drug.findData(params.reference_drug)
        if idx >= 0:
            with QtCore.QSignalBlocker(self.reference_drug):
                self.reference_drug.setCurrentIndex(idx)
        self._sync_mode_controls()
        self.clear_results("Dataset loaded. Click Run comparison.")
        self.settings_changed.emit()

    def add_recordings(self, items: list[tuple[Recording, str, str, str]]) -> int:
        return self.add_entries([(rec, sw, mouse, drug, True) for rec, sw, mouse, drug in items])

    def add_entries(self, items: list[tuple[Recording, str, str, str, bool]]) -> int:
        existing_keys = {(e.path.resolve(), e.sweep_name) for e in self._entries.values()}
        added = 0
        self._updating_table = True
        try:
            for rec, sweep_name, mouse, drug, enabled in items:
                resolved = rec.path.resolve()
                self._recordings[resolved] = rec
                if (resolved, sweep_name) in existing_keys:
                    continue
                existing_keys.add((resolved, sweep_name))
                entry_id = f"e{self._next_id}"
                self._next_id += 1
                entry = InfusionEntry(entry_id, resolved, sweep_name, mouse.strip() or "Mouse1", drug.strip() or "Condition", enabled)
                self._entries[entry_id] = entry

                row = self.table.rowCount()
                self.table.insertRow(row)

                use_item = W.QTableWidgetItem()
                use_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsSelectable)
                use_item.setCheckState(QtCore.Qt.CheckState.Checked if enabled else QtCore.Qt.CheckState.Unchecked)
                use_item.setData(QtCore.Qt.ItemDataRole.UserRole, entry_id)
                self.table.setItem(row, _COL_USE, use_item)

                self.table.setItem(row, _COL_MOUSE, W.QTableWidgetItem(entry.mouse))
                self.table.setItem(row, _COL_DRUG, W.QTableWidgetItem(entry.drug))

                file_item = W.QTableWidgetItem(resolved.name)
                file_item.setToolTip(str(resolved))
                file_item.setFlags(file_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, _COL_FILE, file_item)

                if len(rec.sweeps) > 1:
                    combo = W.QComboBox()
                    for sw in rec.sweeps:
                        combo.addItem(f"{sw.name} ({sw.samples / rec.fs:.0f}s)", sw.name)
                    combo.setCurrentIndex(max(0, combo.findData(sweep_name)))
                    combo.currentIndexChanged.connect(lambda *_, eid=entry_id, c=combo: self._sweep_changed(eid, c))
                    self.table.setCellWidget(row, _COL_SWEEP, combo)
                else:
                    sw_item = W.QTableWidgetItem(sweep_name)
                    sw_item.setFlags(sw_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                    self.table.setItem(row, _COL_SWEEP, sw_item)

                st_item = W.QTableWidgetItem("Pending")
                st_item.setFlags(st_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row, _COL_STATUS, st_item)
                added += 1
        finally:
            self._updating_table = False

        if added:
            self._refresh_reference_combo()
            self.clear_results("Recordings updated. Click Run comparison.")
            self.settings_changed.emit()
        return added

    def _remove_selected_rows(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        for row in rows:
            eid = self.table.item(row, _COL_USE).data(QtCore.Qt.ItemDataRole.UserRole)
            self._entries.pop(eid, None)
            self.table.removeRow(row)
        self._refresh_reference_combo()
        self.clear_results("Recordings updated. Click Run comparison.")
        self.settings_changed.emit()

    def clear_entries(self, emit_changed: bool = True) -> None:
        self._entries.clear()
        self.table.setRowCount(0)
        self._refresh_reference_combo()
        self.clear_results("Add H5 recordings (or scan a folder), then click Run comparison.")
        if emit_changed:
            self.settings_changed.emit()

    def _sweep_changed(self, entry_id: str, combo: W.QComboBox) -> None:
        if self._updating_table or entry_id not in self._entries:
            return
        old = self._entries[entry_id]
        sw_name = combo.currentData()
        if sw_name and sw_name != old.sweep_name:
            self._entries[entry_id] = InfusionEntry(old.entry_id, old.path, sw_name, old.mouse, old.drug, old.enabled)
            self._reset_row_statuses()
            self.clear_results("Sweep changed. Click Run comparison.")
            self.settings_changed.emit()

    def _table_item_changed(self, item: W.QTableWidgetItem) -> None:
        if self._updating_table:
            return
        row = item.row()
        use_item = self.table.item(row, _COL_USE)
        if use_item is None:
            return
        eid = use_item.data(QtCore.Qt.ItemDataRole.UserRole)
        old = self._entries.get(eid)
        if old is None:
            return
        enabled = use_item.checkState() == QtCore.Qt.CheckState.Checked
        mouse = (self.table.item(row, _COL_MOUSE).text() if self.table.item(row, _COL_MOUSE) else old.mouse).strip()
        drug = (self.table.item(row, _COL_DRUG).text() if self.table.item(row, _COL_DRUG) else old.drug).strip()
        updated = InfusionEntry(old.entry_id, old.path, old.sweep_name, mouse, drug, enabled)
        if updated != old:
            self._entries[eid] = updated
            self._refresh_reference_combo()
            self._reset_row_statuses()
            self.clear_results("Dataset edited. Click Run comparison.")
            self.settings_changed.emit()

    def _reset_row_statuses(self) -> None:
        self._updating_table = True
        try:
            for row in range(self.table.rowCount()):
                eid = self.table.item(row, _COL_USE).data(QtCore.Qt.ItemDataRole.UserRole)
                entry = self._entries.get(eid)
                st_item = self.table.item(row, _COL_STATUS)
                if st_item is not None and entry is not None:
                    st_item.setText("Pending" if entry.enabled else "Disabled")
                    st_item.setToolTip("")
                    st_item.setForeground(QtGui.QBrush(QtGui.QColor("#304b5e")))
        finally:
            self._updating_table = False

    def _refresh_reference_combo(self) -> None:
        current = self.reference_drug.currentData() or ""
        if not current and self._params_init.reference_drug and self.reference_drug.count() <= 1:
            current = self._params_init.reference_drug
        drugs = sorted({e.drug for e in self._entries.values() if e.drug}, key=lambda s: (s.casefold(), s))
        with QtCore.QSignalBlocker(self.reference_drug):
            self.reference_drug.clear()
            self.reference_drug.addItem("None", "")
            for drug in drugs:
                self.reference_drug.addItem(drug, drug)
            idx = self.reference_drug.findData(current)
            if idx < 0 and current:
                idx = next((i for i in range(self.reference_drug.count())
                            if (self.reference_drug.itemData(i) or "").casefold() == current.casefold()), 0)
            self.reference_drug.setCurrentIndex(max(0, idx))
        if hasattr(self, "detrend_with_control"):
            self._sync_mode_controls()

    def _reference_changed(self) -> None:
        if self._updating_controls:
            return
        self._fit_param_changed()

    def _sync_mode_controls(self) -> None:
        is_ttl = self.processing_mode.currentData() == "interleaved_ttl"
        for lbl, widget in self._demod_proc_rows:
            lbl.setVisible(not is_ttl)
            widget.setVisible(not is_ttl)
        for lbl, widget in self._ttl_proc_rows:
            if lbl is not None:
                lbl.setVisible(is_ttl)
            widget.setVisible(is_ttl)
        if is_ttl:
            green_sel = self.fp_color.currentData() == "green"
            dual = self.ttl_dual_led.isChecked()
            red_on = (not green_sel) or dual
            green_on = green_sel or dual
            red_sched = uses_ao_schedule(self.fp_channel.value(), self.red_ttl_channel.value())
            green_sched = uses_ao_schedule(self.green_channel.value(), self.green_ttl_channel.value())
            sched_mode = (red_on and red_sched) or (green_on and green_sched)
            ext_ttl = (red_on and not red_sched) or (green_on and not green_sched)
            self.ttl_period_ms.setEnabled(sched_mode)
            self.ttl_pulse_ms.setEnabled(sched_mode)
            self.red_ttl_delay_ms.setEnabled(red_on and red_sched)
            self.green_ttl_delay_ms.setEnabled(green_on and green_sched)
            self.ttl_threshold_v.setEnabled(ext_ttl)
        is_bleach = self.analysis_mode.currentData() == "bleach"
        self._bleach_box.setVisible(is_bleach)
        self._epoch_box.setVisible(not is_bleach)
        has_ref = bool(self.reference_drug.currentData())
        self.detrend_with_control.setEnabled(has_ref)
        if has_ref:
            self.detrend_with_control.setToolTip(
                "Fit Double exp + offset across each mouse's entire Reference / Control sweep, "
                "match its bleaching curve at WaveSurfer onset (t = 0) or 1st infusion onset, "
                "and scale (proportional or constrained affine) on each treatment's selected baseline window. "
                "Normalized ΔF/F₀ and Z-score traces still align to t = 0 at 1st infusion."
            )
        else:
            self.detrend_with_control.setToolTip(
                "Select a Reference / Control drug in section 1 (e.g., Saline) to enable control-bleaching detrending."
            )
        ctrl_active = is_bleach and has_ref and self.detrend_with_control.isChecked()
        show_ctrl_opts = is_bleach and self.detrend_with_control.isChecked()
        self._control_scaling_label.setVisible(show_ctrl_opts)
        self.control_scaling.setVisible(show_ctrl_opts)
        self.control_scaling.setEnabled(ctrl_active)
        self._control_align_label.setVisible(show_ctrl_opts)
        self.control_align.setVisible(show_ctrl_opts)
        self.control_align.setEnabled(ctrl_active)
        self.model.setEnabled(not ctrl_active)
        self.model.setToolTip(
            "Control-bleaching detrending always uses full-sweep Double exp + offset from the Reference / Control sweep."
            if ctrl_active else ""
        )
        base_mode = self.baseline_window.currentData()
        rel_base = base_mode == "before_infusion"
        manual_base = base_mode == "manual"
        self._sweep_base_label.setVisible(is_bleach and not rel_base)
        self._sweep_base_widget.setVisible(is_bleach and not rel_base)
        self._rel_base_label.setVisible(is_bleach and rel_base)
        self._rel_base_widget.setVisible(is_bleach and rel_base)
        self.baseline_end.setEnabled(manual_base)
        custom_grid = self.grid_mode.currentData() == "custom"
        self._custom_grid_label.setVisible(is_bleach and custom_grid)
        self._custom_grid_widget.setVisible(is_bleach and custom_grid)

    def _fit_param_changed(self) -> None:
        if self._updating_controls:
            return
        self._sync_mode_controls()
        self.clear_results("Inputs changed. Click Run comparison to update.")
        self.settings_changed.emit()

    def set_busy(self, busy: bool) -> None:
        self.left_pane.setEnabled(not busy)
        self.export_button.setEnabled((not busy) and self.result is not None)

    def clear_results(self, message: str = "Add H5 recordings and click Run comparison.") -> None:
        self.result = None
        self.export_button.setEnabled(False)
        self.dark_baseline_selector.set_result_info(None)
        for combo in (self.within_trace_mode, self.across_trace_mode):
            combo.setEnabled(False)
        self._clear_within_plots(message)
        self._clear_across_plots(message)
        self._clear_control_fit_plots(message)

    def _clear_within_plots(self, message: str) -> None:
        for item in self._within_drug_curves:
            self.within_main_plot.removeItem(item)
        self._within_drug_curves.clear()
        self.within_main_plot.legend.clear()
        self.within_qc_env.setData([], [])
        self.within_qc_f0.setData([], [])
        self.within_qc_plot.legend.clear()
        self.within_baseline_region.hide()
        for r in self.within_edge_regions:
            r.hide()
        _clear_plot_items(self._within_qc_items)
        with QtCore.QSignalBlocker(self.mouse_box):
            self.mouse_box.clear()
            self.mouse_box.setEnabled(False)
        with QtCore.QSignalBlocker(self.within_qc_box):
            self.within_qc_box.clear()
            self.within_qc_box.setEnabled(False)
        self.within_summary.setText(message)
        self.within_summary.setToolTip("")

    def _clear_across_plots(self, message: str) -> None:
        for item in self._across_items:
            self.across_main_plot.removeItem(item)
        self._across_items.clear()
        self.across_main_plot.legend.clear()
        self.across_qc_env.setData([], [])
        self.across_qc_f0.setData([], [])
        self.across_qc_plot.legend.clear()
        self.across_baseline_region.hide()
        for r in self.across_edge_regions:
            r.hide()
        _clear_plot_items(self._across_qc_items)
        with QtCore.QSignalBlocker(self.across_qc_box):
            self.across_qc_box.clear()
            self.across_qc_box.setEnabled(False)
        for box in self.drug_checks.values():
            box.setParent(None)
            box.deleteLater()
        self.drug_checks.clear()
        self.across_summary.setText(message)
        self.across_summary.setToolTip("")

    def _clear_control_fit_plots(self, message: str) -> None:
        self._ctrl_diag = None
        self.ctrl_scatter_item.setData([], [])
        self.ctrl_prop_line.setData([], [])
        self.ctrl_aff_line.setData([], [])
        self.ctrl_scatter_plot.legend.clear()
        self.ctrl_proj_env.setData([], [])
        self.ctrl_proj_prop.setData([], [])
        self.ctrl_proj_aff.setData([], [])
        self.ctrl_proj_plot.legend.clear()
        self.ctrl_baseline_region.hide()
        for r in self.ctrl_edge_regions:
            r.hide()
        _clear_plot_items(self._ctrl_proj_items)
        with QtCore.QSignalBlocker(self.ctrl_mouse_box):
            self.ctrl_mouse_box.clear()
            self.ctrl_mouse_box.setEnabled(False)
        with QtCore.QSignalBlocker(self.ctrl_entry_box):
            self.ctrl_entry_box.clear()
            self.ctrl_entry_box.setEnabled(False)
        self.ctrl_equation_label.setText(message)
        self.ctrl_equation_label.setToolTip("")

    def display(self, result: MultiInfusionResult) -> None:
        self.result = result
        self.export_button.setEnabled(True)
        self.dark_baseline_selector.set_result_info(result.dark_baseline)

        # Update table status column
        by_id = {er.entry.entry_id: er for er in result.entries}
        self._updating_table = True
        try:
            for row in range(self.table.rowCount()):
                eid = self.table.item(row, _COL_USE).data(QtCore.Qt.ItemDataRole.UserRole)
                er = by_id.get(eid)
                st_item = self.table.item(row, _COL_STATUS)
                if st_item is None or er is None:
                    continue
                st_item.setText(er.summary_tag())
                tip = er.error or " | ".join(er.warnings) or er.summary_tag()
                st_item.setToolTip(tip)
                color = (
                    "#176c45" if er.status == "included"
                    else "#b34719" if er.status == "excluded"
                    else "#6d7d88"
                )
                st_item.setForeground(QtGui.QBrush(QtGui.QColor(color)))
        finally:
            self._updating_table = False

        # Populate Mouse combo
        prev_mouse = self.mouse_box.currentData()
        with QtCore.QSignalBlocker(self.mouse_box):
            self.mouse_box.clear()
            for mouse in result.mice:
                n_drugs = sum(1 for d in result.drugs if (mouse, d) in result.mouse_drug_traces)
                self.mouse_box.addItem(f"{mouse} ({n_drugs} drug{'s' if n_drugs != 1 else ''})", mouse)
            idx = self.mouse_box.findData(prev_mouse)
            self.mouse_box.setCurrentIndex(idx if idx >= 0 else 0)
            self.mouse_box.setEnabled(len(result.mice) > 0)

        # Update Subtract reference checkbox availability
        has_ref = bool(result.subtracted_summaries)
        for chk in (self.within_subtract_check, self.across_subtract_check):
            chk.setEnabled(has_ref)
            if result.params.reference_drug:
                chk.setText(f"Subtract {result.params.reference_drug}")
            else:
                chk.setText("Subtract reference")

        has_smooth = result.params.smooth_s > 0.0
        for combo in (self.within_trace_mode, self.across_trace_mode):
            with QtCore.QSignalBlocker(combo):
                combo.setCurrentIndex(max(0, combo.findData(result.params.trace_display)))
                combo.setEnabled(has_smooth)

        # Populate Drug visibility checkboxes on Across-Mice tab
        for box in self.drug_checks.values():
            box.setParent(None)
            box.deleteLater()
        self.drug_checks.clear()
        drug_insert_idx = 1
        for drug in result.drugs:
            box = W.QCheckBox(drug)
            box.setChecked(True)
            color = result.drug_colors.get(drug, "#1c7585")
            box.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: 600; }}")
            box.toggled.connect(lambda *_: self._render_across())
            self.drug_filter_row.insertWidget(drug_insert_idx, box)
            drug_insert_idx += 1
            self.drug_checks[drug] = box

        # Populate Across-Mice Fit QC dropdown
        self._populate_qc_combo(self.across_qc_box, [er for er in result.entries if er.status == "included"], result)

        self._render_within()
        self._render_across()
        self._render_across_qc(fit_y=True)
        self._populate_control_fit_controls(result)

    def _sync_subtract_toggle(self, checked: bool, source: str) -> None:
        other = self.across_subtract_check if source == "within" else self.within_subtract_check
        with QtCore.QSignalBlocker(other):
            other.setChecked(checked)
        if self.result is not None:
            self.result.params = replace(self.result.params, show_subtracted=checked)
            self._render_within()
            self._render_across()
            self.settings_changed.emit()

    def _sync_trace_display(self, mode: str | None, source: str) -> None:
        if not mode:
            return
        other = self.across_trace_mode if source == "within" else self.within_trace_mode
        with QtCore.QSignalBlocker(other):
            other.setCurrentIndex(max(0, other.findData(mode)))
        if self.result is not None:
            self.result.params = replace(self.result.params, trace_display=mode)
            self._render_within()
            self._render_across()
            self.settings_changed.emit()

    def _individual_mice_toggled(self, checked: bool) -> None:
        if self.result is not None:
            self.result.params = replace(self.result.params, show_individual_mice=checked)
            self._render_across()
            self.settings_changed.emit()

    def _populate_qc_combo(self, combo: W.QComboBox, entry_results: list[EntryResult], result: MultiInfusionResult) -> None:
        prev = combo.currentData()
        with QtCore.QSignalBlocker(combo):
            combo.clear()
            for er in entry_results:
                if result.params.analysis_mode == "bleach":
                    combo.addItem(f"{er.entry.mouse} · {er.entry.drug} · {er.entry.path.name}", (er, None))
                else:
                    assert er.epoch_condition is not None
                    for row in er.epoch_condition.events:
                        status = row["fp_status"].replace("_", " ")
                        combo.addItem(
                            f"{er.entry.mouse} · {er.entry.drug} · Ep {row['event']} ({row['onset_s']:.1f}s) · {status}",
                            (er, row),
                        )
            combo.setEnabled(combo.count() > 0)
            if prev is not None and combo.count() > 0:
                combo.setCurrentIndex(0)

    def _render_within(self) -> None:
        res = self.result
        if res is None:
            return
        mouse = self.mouse_box.currentData()
        for item in self._within_drug_curves:
            self.within_main_plot.removeItem(item)
        self._within_drug_curves.clear()
        self.within_main_plot.legend.clear()

        if not mouse:
            self.within_summary.setText("No valid mouse data available.")
            return

        p = res.params
        metric = signal_axis_label(p.signal)
        self.within_main_plot.setLabel("left", metric)
        if p.signal == "spont_peak":
            ref_line = pg.InfiniteLine(
                pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)
            )
            ref_line.setZValue(-5)
            self.within_main_plot.addItem(ref_line, ignoreBounds=True)
            self._within_drug_curves.append(ref_line)
        use_sub = self.within_subtract_check.isChecked() and bool(res.mouse_subtracted_traces)
        traces_src = res.mouse_subtracted_traces if use_sub else res.mouse_drug_traces

        x_mins, x_maxs, y_arrays = [], [], []
        legend_notes: list[str] = []
        trace_mode = self.within_trace_mode.currentData() or p.trace_display or "smoothed"
        for drug in res.drugs:
            tr = traces_src.get((mouse, drug))
            if tr is None or not len(tr.time_s):
                continue
            color = res.drug_colors.get(drug, "#1c7585")
            label = f"{drug} − {p.reference_drug}" if use_sub else drug
            if tr.sweep_count > 1:
                label += f" ({tr.sweep_count} sweeps)"
            vals = tr.display_values(p.signal)
            sm = tr.smoothed_display(p.signal)
            interior = ~tr.filter_edge
            if sm is not None and trace_mode == "both":
                faint = pg.mkColor(color)
                faint.setAlpha(65)
                raw_curve = self.within_main_plot.plot(tr.time_s, vals, pen=pg.mkPen(faint, width=1.0), connect="finite")
                sm_curve = self.within_main_plot.plot(
                    tr.time_s, sm, pen=pg.mkPen(color, width=2.2), name=f"{label} ({p.smooth_s:g}s)", connect="finite"
                )
                for c in (raw_curve, sm_curve):
                    c.setDownsampling(auto=True, method="peak")
                    c.setClipToView(True)
                    self._within_drug_curves.append(c)
                y_arrays.extend([(vals, interior), (sm, interior)])
            elif sm is not None and trace_mode == "smoothed":
                sm_curve = self.within_main_plot.plot(
                    tr.time_s, sm, pen=pg.mkPen(color, width=2.0), name=f"{label} ({p.smooth_s:g}s)", connect="finite"
                )
                sm_curve.setDownsampling(auto=True, method="peak")
                sm_curve.setClipToView(True)
                self._within_drug_curves.append(sm_curve)
                y_arrays.append((sm, interior))
            else:
                curve = self.within_main_plot.plot(
                    tr.time_s, vals, pen=pg.mkPen(color, width=1.5), name=label, connect="finite"
                )
                curve.setDownsampling(auto=True, method="peak")
                curve.setClipToView(True)
                self._within_drug_curves.append(curve)
                y_arrays.append((vals, interior))
            x_mins.append(float(tr.time_s[0]))
            x_maxs.append(float(tr.time_s[-1]))
            legend_notes.append(label)

        if x_mins:
            self.within_main_plot.setXRange(min(x_mins), max(x_maxs), padding=0.01)
        _safe_fit_y(self.within_main_plot, y_arrays)

        mouse_entries = [er for er in res.entries if er.status == "included" and er.entry.mouse == mouse]
        self._populate_qc_combo(self.within_qc_box, mouse_entries, res)
        self._render_within_qc(fit_y=True)

        if use_sub and not legend_notes:
            self.within_summary.setText(f"Mouse {mouse} has no paired '{p.reference_drug}' recording for subtraction.")
        else:
            ctrl_suffix = ", affine" if p.control_scaling == "affine" else ""
            align_short = "t=0" if p.control_align == "sweep" else "1st inf"
            mode_txt = (
                f"Control double-exp ({p.reference_drug}{ctrl_suffix}) [{align_short}]"
                if (p.analysis_mode == "bleach" and p.detrend_with_control)
                else ("Whole-sweep bleaching" if p.analysis_mode == "bleach" else "Multi-infusion epochs")
            )
            if p.smooth_s > 0.0:
                trace_txt = (
                    f"Smoothed ({p.smooth_s:g} s)" if trace_mode == "smoothed"
                    else "Before smoothing" if trace_mode == "raw"
                    else f"Smoothed ({p.smooth_s:g} s) + raw"
                )
            else:
                trace_txt = "Full-rate"
            dark_txt = f" · Dark env {res.dark_baseline.short_summary()}" if res.dark_baseline is not None else ""
            self.within_summary.setText(
                f"Mouse {mouse} · {mode_txt} · {p.fp_color.capitalize()} FP{dark_txt} · {trace_txt} · Curves: {', '.join(legend_notes)}"
            )

    def _render_qc_plot(
        self,
        plot: pg.PlotItem,
        env_curve: pg.PlotDataItem,
        f0_curve: pg.PlotDataItem,
        base_region: pg.LinearRegionItem,
        edge_regions: list[pg.LinearRegionItem],
        marker_items: list[tuple[pg.PlotItem, object]],
        selection,
        result: MultiInfusionResult | None,
        fit_y: bool,
    ) -> None:
        env_curve.setData([], [])
        f0_curve.setData([], [])
        plot.legend.clear()
        base_region.hide()
        for r in edge_regions:
            r.hide()
        _clear_plot_items(marker_items)
        if result is None or selection is None:
            return
        er, row = selection
        if result.params.analysis_mode == "bleach":
            b = er.bleach
            assert b is not None
            origin = b.time_origin_s
            x = b.time_s - origin
            env_curve.setData(x, b.envelope, connect="finite")
            f0_curve.setData(x, b.predicted_f0, connect="finite")
            plot.legend.addItem(env_curve, f"{er.entry.mouse} · {er.entry.drug} env")
            if b.control_detrended:
                if "full-sweep double exp" in b.control_source:
                    f0_label = "Control full-sweep F₀"
                elif b.control_scale is not None:
                    if b.control_scaling == "affine" and b.control_offset is not None:
                        f0_label = f"Affine {result.params.reference_drug} F₀ ({b.control_scale:.3g}·B {b.control_offset:+.3g})"
                    else:
                        f0_label = f"Scaled {result.params.reference_drug} F₀ (×{b.control_scale:.3g})"
                else:
                    f0_label = f"Scaled {result.params.reference_drug} F₀"
            else:
                f0_label = "Fitted F₀"
            plot.legend.addItem(f0_curve, f0_label)
            base_region.setRegion((b.fit_start_s - origin, b.fit_end_s - origin))
            base_region.show()
            edge_regions[0].setRegion((-origin, b.edge_margin_s - origin))
            edge_regions[0].show()
            edge_regions[1].setRegion((b.duration_s - b.edge_margin_s - origin, b.duration_s - origin))
            edge_regions[1].show()
            _add_syringe_markers(plot, b.syringe_intervals, origin, marker_items)
            if result.params.signal == "spont_peak" and b.spont_info is not None and b.spont_info.usable and len(b.spont_info.peak_times_s):
                env_y = np.interp(b.spont_info.peak_times_s, b.time_s, b.envelope)
                _add_spont_peak_markers(plot, b.spont_info, origin, env_y, marker_items, show_legend=True)
            plot.setLabel("left", "FP env", units=b.fp_units)
            if fit_y:
                interior = (b.time_s >= b.edge_margin_s) & (b.time_s <= b.duration_s - b.edge_margin_s)
                _safe_fit_y(plot, [b.envelope[interior], b.predicted_f0[interior]])
        else:
            assert er.epoch_condition is not None and row is not None
            source = er.epoch_condition.source
            onset = row["onset_s"]
            low, high = onset - result.params.epoch_pre_s, onset + result.params.epoch_post_s
            a = np.searchsorted(source.fp.time_s, low)
            b = np.searchsorted(source.fp.time_s, high, side="right")
            times = source.fp.time_s[a:b] - onset
            env = source.fp.envelope[a:b]
            f0 = evaluate_infusion_f0(row, times, result.params.model)
            env_curve.setData(times, env, connect="finite")
            f0_curve.setData(times, f0, connect="finite")
            plot.legend.addItem(env_curve, f"{er.entry.mouse} · {er.entry.drug} ep {row['event']}")
            plot.legend.addItem(f0_curve, "Fitted F₀")
            if "f0_at_onset" in row:
                base_region.setRegion((-result.params.epoch_pre_s, 0.0))
                base_region.show()
            plot.setLabel("left", "FP env", units=source.units)
            if fit_y:
                _safe_fit_y(plot, [env, f0])

    def _render_within_qc(self, fit_y: bool = True) -> None:
        self._render_qc_plot(
            self.within_qc_plot,
            self.within_qc_env,
            self.within_qc_f0,
            self.within_baseline_region,
            self.within_edge_regions,
            self._within_qc_items,
            self.within_qc_box.currentData(),
            self.result,
            fit_y,
        )

    def _render_across_qc(self, fit_y: bool = True) -> None:
        self._render_qc_plot(
            self.across_qc_plot,
            self.across_qc_env,
            self.across_qc_f0,
            self.across_baseline_region,
            self.across_edge_regions,
            self._across_qc_items,
            self.across_qc_box.currentData(),
            self.result,
            fit_y,
        )

    def _render_across(self) -> None:
        res = self.result
        if res is None:
            return
        for item in self._across_items:
            self.across_main_plot.removeItem(item)
        self._across_items.clear()
        self.across_main_plot.legend.clear()

        p = res.params
        metric = signal_axis_label(p.signal)
        self.across_main_plot.setLabel("left", metric)
        if p.signal == "spont_peak":
            ref_line = pg.InfiniteLine(
                pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)
            )
            ref_line.setZValue(-5)
            self.across_main_plot.addItem(ref_line, ignoreBounds=True)
            self._across_items.append(ref_line)

        use_sub = self.across_subtract_check.isChecked() and bool(res.subtracted_summaries)
        groups = res.subtracted_summaries if use_sub else res.drug_summaries
        show_mice = self.show_mice_check.isChecked()
        trace_mode = self.across_trace_mode.currentData() or p.trace_display or "smoothed"

        x_mins, x_maxs, y_arrays = [], [], []
        summary_parts: list[str] = []
        for drug in res.drugs:
            chk = self.drug_checks.get(drug)
            if chk is not None and not chk.isChecked():
                continue
            grp = groups.get(drug)
            if grp is None or not len(grp.time_s):
                continue
            color = res.drug_colors.get(drug, "#1c7585")
            mean, sem = grp.display_mean_sem(p.signal)
            sm_mean, sm_sem = grp.smoothed_mean_sem(p.signal)
            use_smoothed = (sm_mean is not None) and (trace_mode != "raw")
            plot_mean, plot_sem = (sm_mean, sm_sem) if use_smoothed else (mean, sem)
            grp_int = ~grp.filter_edge

            if show_mice:
                mouse_pen_col = pg.mkColor(color)
                mouse_pen_col.setAlpha(85)
                mouse_pen = pg.mkPen(mouse_pen_col, width=0.9)
                for m_trace in grp.mouse_traces.values():
                    m_sm = m_trace.smoothed_display(p.signal)
                    m_vals = m_sm if (use_smoothed and m_sm is not None) else m_trace.display_values(p.signal)
                    m_curve = self.across_main_plot.plot(
                        m_trace.time_s, m_vals, pen=mouse_pen, connect="finite"
                    )
                    m_curve.setDownsampling(auto=True, method="peak")
                    m_curve.setClipToView(True)
                    self._across_items.append(m_curve)
                    y_arrays.append((m_vals, ~m_trace.filter_edge))

            if use_smoothed and trace_mode == "both":
                faint_mean_col = pg.mkColor(color)
                faint_mean_col.setAlpha(70)
                raw_mean_curve = self.across_main_plot.plot(
                    grp.time_s, mean, pen=pg.mkPen(faint_mean_col, width=1.0), connect="finite"
                )
                raw_mean_curve.setDownsampling(auto=True, method="peak")
                raw_mean_curve.setClipToView(True)
                self._across_items.append(raw_mean_curve)
                y_arrays.append((mean, grp_int))

            # Transparent pens keep FillBetweenItem boundary paths active in pyqtgraph 0.14.
            lo_vals = plot_mean - plot_sem
            hi_vals = plot_mean + plot_sem
            lower = self.across_main_plot.plot(grp.time_s, lo_vals, pen=pg.mkPen((0, 0, 0, 0)), connect="finite")
            upper = self.across_main_plot.plot(grp.time_s, hi_vals, pen=pg.mkPen((0, 0, 0, 0)), connect="finite")
            fill_col = pg.mkColor(color)
            fill_col.setAlpha(45)
            band = pg.FillBetweenItem(lower, upper, brush=pg.mkBrush(fill_col))
            self.across_main_plot.addItem(band)
            base_label = f"{drug} − {grp.reference_drug} (n={len(grp.mice)})" if grp.reference_drug else f"{drug} (n={len(grp.mice)})"
            label = f"{base_label[:-1]}, {p.smooth_s:g}s)" if use_smoothed else base_label
            mean_curve = self.across_main_plot.plot(
                grp.time_s, plot_mean, pen=pg.mkPen(color, width=2.3), name=label, connect="finite"
            )
            for item in (lower, upper, mean_curve):
                item.setDownsampling(auto=True, method="peak")
                item.setClipToView(True)
            self._across_items.extend([lower, upper, band, mean_curve])
            y_arrays.extend([(plot_mean, grp_int), (lo_vals, grp_int), (hi_vals, grp_int)])
            x_mins.append(float(grp.time_s[0]))
            x_maxs.append(float(grp.time_s[-1]))
            summary_parts.append(f"{drug}: n={len(grp.mice)} ({', '.join(grp.mice)})")

        if x_mins:
            self.across_main_plot.setXRange(min(x_mins), max(x_maxs), padding=0.01)
        _safe_fit_y(self.across_main_plot, y_arrays)

        ctrl_suffix = ", affine" if p.control_scaling == "affine" else ""
        align_short = "t=0" if p.control_align == "sweep" else "1st inf"
        ctrl_note = (
            f"Control double-exp ({p.reference_drug}{ctrl_suffix}) [{align_short}] | "
            if (p.analysis_mode == "bleach" and p.detrend_with_control)
            else ""
        )
        dark_note = f"Dark env {res.dark_baseline.short_summary()} | " if res.dark_baseline is not None else ""
        warn_text = (" | " + " ".join(res.warnings[:3])) if res.warnings else ""
        self.across_summary.setText(
            ctrl_note + dark_note + (" | ".join(summary_parts) if summary_parts else "No visible drug cohorts.") + warn_text
        )
        self.across_summary.setToolTip("\n".join(res.warnings))

    def fit_within_view(self) -> None:
        if self.result is not None:
            self._render_within()

    def fit_across_view(self) -> None:
        if self.result is not None:
            self._render_across()
            self._render_across_qc(fit_y=True)

    def fit_control_view(self) -> None:
        if self.result is not None:
            self._render_control_fit(fit_view=True)

    def _control_entries_for_mouse(self, result: MultiInfusionResult, mouse: str) -> tuple[list[EntryResult], list[EntryResult]]:
        """Return (control_entries, treatment_entries) for one mouse under control-bleaching mode."""
        ctrls: list[EntryResult] = []
        treats: list[EntryResult] = []
        for er in result.entries:
            if er.status != "included" or er.entry.mouse != mouse or er.bleach is None:
                continue
            if not er.bleach.control_detrended:
                continue
            if "full-sweep double exp" in er.bleach.control_source:
                ctrls.append(er)
            else:
                treats.append(er)
        return ctrls, treats

    def _populate_control_fit_controls(self, result: MultiInfusionResult) -> None:
        use_ctrl = result.params.analysis_mode == "bleach" and result.params.detrend_with_control
        if not use_ctrl:
            self._clear_control_fit_plots(
                "Enable 'Detrend with control double exp' (Whole-sweep bleaching + Reference / Control drug) "
                "and click Run comparison to inspect within-mouse Step 3 control fits and equations."
            )
            return

        prev_mouse = self.ctrl_mouse_box.currentData()
        with QtCore.QSignalBlocker(self.ctrl_mouse_box):
            self.ctrl_mouse_box.clear()
            for mouse in result.mice:
                ctrls, treats = self._control_entries_for_mouse(result, mouse)
                if not ctrls:
                    continue
                self.ctrl_mouse_box.addItem(
                    f"{mouse} ({len(treats)} treatment{'s' if len(treats) != 1 else ''})",
                    mouse,
                )
            idx = self.ctrl_mouse_box.findData(prev_mouse)
            self.ctrl_mouse_box.setCurrentIndex(idx if idx >= 0 else 0)
            self.ctrl_mouse_box.setEnabled(self.ctrl_mouse_box.count() > 0)

        if self.ctrl_mouse_box.count() == 0:
            self._clear_control_fit_plots("No included control-detrended sweeps found.")
            return
        self._ctrl_mouse_changed()

    def _ctrl_mouse_changed(self) -> None:
        res = self.result
        if res is None:
            return
        mouse = self.ctrl_mouse_box.currentData()
        if not mouse:
            return
        ctrls, treats = self._control_entries_for_mouse(res, mouse)
        prev_eid = None
        prev_data = self.ctrl_entry_box.currentData()
        if isinstance(prev_data, EntryResult):
            prev_eid = prev_data.entry.entry_id

        with QtCore.QSignalBlocker(self.ctrl_entry_box):
            self.ctrl_entry_box.clear()
            for er in treats:
                self.ctrl_entry_box.addItem(
                    f"{er.entry.drug} · {er.entry.path.name} ({er.entry.sweep_name})",
                    er,
                )
            if prev_eid is not None:
                match = next(
                    (i for i in range(self.ctrl_entry_box.count())
                     if self.ctrl_entry_box.itemData(i).entry.entry_id == prev_eid),
                    0,
                )
                self.ctrl_entry_box.setCurrentIndex(match)
            self.ctrl_entry_box.setEnabled(self.ctrl_entry_box.count() > 0)
        self._render_control_fit(fit_view=True)

    def _render_control_fit(self, fit_view: bool = True) -> None:
        res = self.result
        if res is None or not (res.params.analysis_mode == "bleach" and res.params.detrend_with_control):
            return
        mouse = self.ctrl_mouse_box.currentData()
        if not mouse:
            return

        self.ctrl_scatter_item.setData([], [])
        self.ctrl_prop_line.setData([], [])
        self.ctrl_aff_line.setData([], [])
        self.ctrl_scatter_plot.legend.clear()
        self.ctrl_proj_env.setData([], [])
        self.ctrl_proj_prop.setData([], [])
        self.ctrl_proj_aff.setData([], [])
        self.ctrl_proj_plot.legend.clear()
        self.ctrl_baseline_region.hide()
        for r in self.ctrl_edge_regions:
            r.hide()
        _clear_plot_items(self._ctrl_proj_items)
        self._ctrl_diag = None

        ctrls, treats = self._control_entries_for_mouse(res, mouse)
        ctrl_analyses = [c.bleach for c in ctrls if c.bleach is not None]
        ref_label = res.params.reference_drug or "Control"

        if not ctrl_analyses:
            self.ctrl_equation_label.setText(f"Mouse {mouse} has no valid '{ref_label}' control sweep.")
            return

        treat_er = self.ctrl_entry_box.currentData()
        if not isinstance(treat_er, EntryResult) or treat_er.bleach is None:
            if len(ctrl_analyses) == 1:
                c0 = ctrl_analyses[0]
                ctrl_eq = format_double_exp_equation(
                    c0.fit_params, c0.fit_start_s, units=c0.fp_units, r2=c0.fit_r2, first_infusion_s=c0.first_infusion_s
                )
            else:
                ctrl_eq = f"B(t) = mean of {len(ctrl_analyses)} normalized {ref_label} full-sweep double-exp curves"
            self.ctrl_equation_label.setText(
                f"{mouse} · {ref_label}:  {ctrl_eq}\n"
                f"No other treatment sweep for {mouse} yet — add a drug sweep to inspect Step 3 pre-infusion scaling."
            )
            return

        try:
            diag = compute_control_fit_diagnostic(
                treat_er.bleach,
                ctrl_analyses,
                control_label=ref_label,
                control_align=res.params.control_align,
                max_scatter_points=300,
            )
        except ValueError as exc:
            self.ctrl_equation_label.setText(f"Step 3 diagnostic unavailable: {exc}")
            return
        self._ctrl_diag = diag

        active_mode = res.params.control_scaling
        compare_both = self.ctrl_compare_check.isChecked()
        show_prop = compare_both or active_mode == "proportional"
        show_aff = compare_both or active_mode == "affine"

        # Equation card text
        base_dur_min = (diag.fit_end_s - diag.fit_start_s) / 60.0
        rel_lo = diag.fit_start_s - diag.first_infusion_s
        rel_hi = diag.fit_end_s - diag.first_infusion_s
        if abs(rel_lo) < 0.05:
            rel_lo = 0.0
        if abs(rel_hi) < 0.05:
            rel_hi = 0.0
        prop_tag = " [Active]" if active_mode == "proportional" else ""
        aff_tag = " [Active]" if active_mode == "affine" else ""
        align_tag = (
            "aligned at WaveSurfer onset t=0"
            if diag.control_align == "sweep"
            else "aligned at 1st infusion"
        )
        eq_lines = [
            f"{mouse} · {ref_label} (0–{ctrl_analyses[0].duration_s / 60.0:.1f} min):  {diag.control_equation}",
            f"Proportional{prop_tag}:  {diag.prop_equation}",
            f"Constrained affine{aff_tag}:  {diag.affine_equation}",
            f"Fitted on {treat_er.entry.drug} baseline [sweep {diag.fit_start_s:.1f}–{diag.fit_end_s:.1f} s "
            f"({base_dur_min:.1f} min) · {rel_lo:.1f} to {rel_hi:.1f} s rel · {align_tag} · "
            f"{diag.n_base_samples:,} samples]  |  ΔF/F₀(t) = 100 · (F(t) − F₀(t)) / F₀(t) (%)",
        ]
        self.ctrl_equation_label.setText("\n".join(eq_lines))
        self.ctrl_equation_label.setToolTip("\n".join(eq_lines))

        # Step 3 scatter plot: time-graded brushes from early (light slate) -> late (deep navy)
        n_pts = len(diag.scatter_x)
        brushes = []
        for idx in range(n_pts):
            frac = idx / max(1, n_pts - 1)
            r = int(round(145 - 115 * frac))
            g = int(round(168 - 112 * frac))
            b_col = int(round(186 - 108 * frac))
            brushes.append(pg.mkBrush(r, g, b_col, 175))
        self.ctrl_scatter_item.setData(x=diag.scatter_x, y=diag.scatter_y, brush=brushes)
        self.ctrl_scatter_plot.legend.addItem(
            self.ctrl_scatter_item,
            f"{treat_er.entry.drug} base ({n_pts} bins, early→late)",
        )

        prop_pen = pg.mkPen(
            "#1c7585",
            width=2.4 if active_mode == "proportional" else 1.7,
            style=QtCore.Qt.PenStyle.SolidLine if active_mode == "proportional" else QtCore.Qt.PenStyle.DashLine,
        )
        aff_pen = pg.mkPen(
            "#c86d1f",
            width=2.4 if active_mode == "affine" else 1.7,
            style=QtCore.Qt.PenStyle.SolidLine if active_mode == "affine" else QtCore.Qt.PenStyle.DashLine,
        )
        self.ctrl_prop_line.setPen(prop_pen)
        self.ctrl_aff_line.setPen(aff_pen)

        scatter_y_arrays: list[np.ndarray] = [diag.scatter_y]
        if show_prop:
            y_p = diag.prop_scale * diag.line_x
            self.ctrl_prop_line.setData(diag.line_x, y_p)
            self.ctrl_scatter_plot.legend.addItem(
                self.ctrl_prop_line,
                f"Proportional{prop_tag}: {diag.prop_scale:.3g}·B (R²={diag.prop_r2:.3f})",
            )
            scatter_y_arrays.append(y_p)
        if show_aff:
            y_a = diag.aff_scale * diag.line_x + diag.aff_offset
            self.ctrl_aff_line.setData(diag.line_x, y_a)
            sign_c = "+" if diag.aff_offset >= 0.0 else "−"
            self.ctrl_scatter_plot.legend.addItem(
                self.ctrl_aff_line,
                f"Affine{aff_tag}: {diag.aff_scale:.3g}·B {sign_c} {abs(diag.aff_offset):.3g} (R²={diag.aff_r2:.3f})",
            )
            scatter_y_arrays.append(y_a)

        self.ctrl_scatter_plot.setLabel("bottom", diag.x_label)
        self.ctrl_scatter_plot.setLabel("left", f"{treat_er.entry.drug} FP env", units=diag.fp_units)
        if fit_view:
            self.ctrl_scatter_plot.setXRange(float(diag.line_x[0]), float(diag.line_x[1]), padding=0.04)
            _safe_fit_y(self.ctrl_scatter_plot, scatter_y_arrays)

        # Bottom plot: Full-sweep baseline projection (Proportional vs Constrained Affine)
        b_obj = treat_er.bleach
        origin = b_obj.time_origin_s
        self.ctrl_proj_env.setData(diag.rel_time_s, diag.envelope, connect="finite")
        self.ctrl_proj_plot.legend.addItem(self.ctrl_proj_env, f"{mouse} · {treat_er.entry.drug} env")

        self.ctrl_proj_prop.setPen(prop_pen)
        self.ctrl_proj_aff.setPen(aff_pen)
        interior = (b_obj.time_s >= b_obj.edge_margin_s) & (b_obj.time_s <= b_obj.duration_s - b_obj.edge_margin_s)
        proj_y_arrays: list[np.ndarray] = [diag.envelope[interior]]
        if show_prop:
            self.ctrl_proj_prop.setData(diag.rel_time_s, diag.f0_prop, connect="finite")
            self.ctrl_proj_plot.legend.addItem(self.ctrl_proj_prop, f"Proportional F₀{prop_tag}")
            proj_y_arrays.append(diag.f0_prop[interior])
        if show_aff:
            self.ctrl_proj_aff.setData(diag.rel_time_s, diag.f0_affine, connect="finite")
            self.ctrl_proj_plot.legend.addItem(self.ctrl_proj_aff, f"Affine F₀{aff_tag}")
            proj_y_arrays.append(diag.f0_affine[interior])

        self.ctrl_baseline_region.setRegion((b_obj.fit_start_s - origin, b_obj.fit_end_s - origin))
        self.ctrl_baseline_region.show()
        self.ctrl_edge_regions[0].setRegion((-origin, b_obj.edge_margin_s - origin))
        self.ctrl_edge_regions[0].show()
        self.ctrl_edge_regions[1].setRegion((b_obj.duration_s - b_obj.edge_margin_s - origin, b_obj.duration_s - origin))
        self.ctrl_edge_regions[1].show()
        _add_syringe_markers(self.ctrl_proj_plot, b_obj.syringe_intervals, origin, self._ctrl_proj_items)
        self.ctrl_proj_plot.setLabel("left", "FP env", units=diag.fp_units)
        if fit_view and len(diag.rel_time_s):
            self.ctrl_proj_plot.setXRange(float(diag.rel_time_s[0]), float(diag.rel_time_s[-1]), padding=0.01)
            _safe_fit_y(self.ctrl_proj_plot, proj_y_arrays)
