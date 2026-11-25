"""Isolated full-window UI for multi-drug and multi-mouse infusion FP comparisons."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W
import pyqtgraph as pg

from .analysis_views import _add_syringe_markers, _clear_plot_items, number
from .data import Recording
from .infusion_bleach import BASELINE_WINDOW_MODES, BLEACH_MODELS, BLEACH_SIGNALS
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
from .processing import Parameters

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
        parent=None,
    ):
        super().__init__(parent)
        self._params_init = params or MultiInfusionParameters()
        self._proc_init = processing
        self._recordings: dict[Path, Recording] = {}
        self._entries: dict[str, InfusionEntry] = {}
        self._next_id = 1
        self._updating_table = False
        self._updating_controls = False
        self.result: MultiInfusionResult | None = None
        self.drug_checks: dict[str, W.QCheckBox] = {}
        self._within_qc_items: list[tuple[pg.PlotItem, object]] = []
        self._across_qc_items: list[tuple[pg.PlotItem, object]] = []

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

        proc_form.addRow("FP color", self.fp_color)
        proc_form.addRow("Ch (Red/Grn/Syr)", ch_widget)
        proc_form.addRow("Carriers (R / G)", self._pair_widget(self.carrier_hz, self.green_carrier_hz))
        proc_form.addRow("LP / Output rate", self._pair_widget(self.lowpass_hz, self.output_hz))
        proc_form.addRow("Syringe thresh", self.pulse_threshold_v)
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
        self.baseline_window = W.QComboBox()
        for key, label in BASELINE_WINDOW_MODES:
            self.baseline_window.addItem(label, key)
        self.baseline_window.setCurrentIndex(max(0, self.baseline_window.findData(p.baseline_window)))

        self.baseline_start = number(p.baseline_start_s, 0.0, 86400.0, " s", 2)
        self.baseline_end = number(p.baseline_end_s, 0.01, 86400.0, " s", 2)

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

        self._bleach_box = W.QWidget()
        bl_form = W.QFormLayout(self._bleach_box)
        bl_form.setContentsMargins(0, 0, 0, 0)
        bl_form.setVerticalSpacing(3)
        bl_form.addRow("Baseline", self.baseline_window)
        bl_form.addRow("Start / End", self._pair_widget(self.baseline_start, self.baseline_end))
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

        # Connect parameter invalidation signals
        for combo in (
            self.fp_color, self.analysis_mode, self.model, self.signal,
            self.baseline_window, self.grid_mode, self.epoch_mode,
        ):
            combo.currentIndexChanged.connect(lambda *_: self._fit_param_changed())
        for spinbox in (
            self.fp_channel, self.green_channel, self.syringe_channel,
            self.carrier_hz, self.green_carrier_hz, self.lowpass_hz, self.output_hz,
            self.pulse_threshold_v, self.baseline_start, self.baseline_end,
            self.window_pre, self.window_post, self.epoch_pre, self.epoch_post, self.smooth,
        ):
            spinbox.valueChanged.connect(lambda *_: self._fit_param_changed())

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
        self.within_qc_plot.setLabel("left", "Demodulated FP")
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
        self.across_qc_plot.setLabel("left", "Demodulated FP")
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
        return Parameters(
            carrier_hz=self.carrier_hz.value(),
            lowpass_hz=self.lowpass_hz.value(),
            output_hz=self.output_hz.value(),
            fp_channel=self.fp_channel.value(),
            syringe_channel=self.syringe_channel.value(),
            pulse_threshold_v=self.pulse_threshold_v.value(),
            green_carrier_hz=self.green_carrier_hz.value(),
            green_channel=self.green_channel.value(),
            green_enabled=(self.fp_color.currentData() == "green"),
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
            show_subtracted=self.across_subtract_check.isChecked(),
            show_individual_mice=self.show_mice_check.isChecked(),
            trace_display=self.across_trace_mode.currentData() or "smoothed",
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
            self.fp_color.setCurrentIndex(max(0, self.fp_color.findData(params.fp_color)))
            self.fp_channel.setValue(processing.fp_channel)
            self.green_channel.setValue(processing.green_channel)
            self.syringe_channel.setValue(processing.syringe_channel)
            self.carrier_hz.setValue(processing.carrier_hz)
            self.green_carrier_hz.setValue(processing.green_carrier_hz)
            self.lowpass_hz.setValue(processing.lowpass_hz)
            self.output_hz.setValue(processing.output_hz)
            self.pulse_threshold_v.setValue(processing.pulse_threshold_v)

            self.analysis_mode.setCurrentIndex(max(0, self.analysis_mode.findData(params.analysis_mode)))
            self.model.setCurrentIndex(max(0, self.model.findData(params.model)))
            self.signal.setCurrentIndex(max(0, self.signal.findData(params.signal)))
            self.baseline_window.setCurrentIndex(max(0, self.baseline_window.findData(params.baseline_window)))
            self.baseline_start.setValue(params.baseline_start_s)
            self.baseline_end.setValue(params.baseline_end_s)
            self.grid_mode.setCurrentIndex(max(0, self.grid_mode.findData(params.grid_mode)))
            self.window_pre.setValue(params.window_pre_s)
            self.window_post.setValue(params.window_post_s)
            self.epoch_pre.setValue(params.epoch_pre_s)
            self.epoch_post.setValue(params.epoch_post_s)
            self.epoch_mode.setCurrentIndex(max(0, self.epoch_mode.findData(params.epoch_mode)))
            self.smooth.setValue(params.smooth_s)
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

    def _reference_changed(self) -> None:
        if self._updating_controls:
            return
        self._fit_param_changed()

    def _sync_mode_controls(self) -> None:
        is_bleach = self.analysis_mode.currentData() == "bleach"
        self._bleach_box.setVisible(is_bleach)
        self._epoch_box.setVisible(not is_bleach)
        manual_base = self.baseline_window.currentData() == "manual"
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
        for combo in (self.within_trace_mode, self.across_trace_mode):
            combo.setEnabled(False)
        self._clear_within_plots(message)
        self._clear_across_plots(message)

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

    def display(self, result: MultiInfusionResult) -> None:
        self.result = result
        self.export_button.setEnabled(True)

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
        metric = "Z-score" if p.signal == "z" else "ΔF/F₀ (%)"
        self.within_main_plot.setLabel("left", metric)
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
            mode_txt = "Whole-sweep bleaching" if p.analysis_mode == "bleach" else "Multi-infusion epochs"
            if p.smooth_s > 0.0:
                trace_txt = (
                    f"Smoothed ({p.smooth_s:g} s)" if trace_mode == "smoothed"
                    else "Before smoothing" if trace_mode == "raw"
                    else f"Smoothed ({p.smooth_s:g} s) + raw"
                )
            else:
                trace_txt = "Full-rate"
            self.within_summary.setText(
                f"Mouse {mouse} · {mode_txt} · {p.fp_color.capitalize()} FP · {trace_txt} · Curves: {', '.join(legend_notes)}"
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
            plot.legend.addItem(f0_curve, "Fitted F₀")
            base_region.setRegion((b.fit_start_s - origin, b.fit_end_s - origin))
            base_region.show()
            edge_regions[0].setRegion((-origin, b.edge_margin_s - origin))
            edge_regions[0].show()
            edge_regions[1].setRegion((b.duration_s - b.edge_margin_s - origin, b.duration_s - origin))
            edge_regions[1].show()
            _add_syringe_markers(plot, b.syringe_intervals, origin, marker_items)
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
        metric = "Z-score" if p.signal == "z" else "ΔF/F₀ (%)"
        self.across_main_plot.setLabel("left", metric)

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

        warn_text = (" | " + " ".join(res.warnings[:3])) if res.warnings else ""
        self.across_summary.setText((" | ".join(summary_parts) if summary_parts else "No visible drug cohorts.") + warn_text)
        self.across_summary.setToolTip("\n".join(res.warnings))

    def fit_within_view(self) -> None:
        if self.result is not None:
            self._render_within()

    def fit_across_view(self) -> None:
        if self.result is not None:
            self._render_across()
            self._render_across_qc(fit_y=True)
