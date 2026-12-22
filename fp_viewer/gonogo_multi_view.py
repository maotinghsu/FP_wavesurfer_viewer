"""Isolated full-window UI for multi-session and multi-mouse Go/NoGo FP comparisons."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets as W
import pyqtgraph as pg

from .analysis_views import DarkBaselineSelector, PostFilterSelector, SpontPeakConfigRow, number
from .data import Recording
from .epochs import BASELINE_MODES, signal_axis_label
from .gonogo import GONOGO_CATEGORIES, GONOGO_LAYOUT_MODES
from .gonogo_multi import (
    ALL_PHASES_KEY,
    GoNoGoEntry,
    MultiGoNoGoParameters,
    MultiGoNoGoResult,
    suggest_mouse_and_phase,
)
from .infusion_bleach import BLEACH_SIGNALS
from .infusion_multi import TRACE_DISPLAY_MODES
from .processing import PROCESSING_MODES, Parameters, uses_ao_schedule

_COL_USE = 0
_COL_MOUSE = 1
_COL_PHASE = 2
_COL_FILE = 3
_COL_SWEEP = 4
_COL_SESSION = 5
_COL_STATUS = 6


def _safe_fit_y(plot: pg.PlotItem, arrays: list[np.ndarray]) -> None:
    samples = [arr[np.isfinite(arr)] for arr in arrays if np.any(np.isfinite(arr))]
    if not samples:
        plot.setYRange(-1.0, 1.0, padding=0)
        return
    lo = min(float(np.min(a)) for a in samples)
    hi = max(float(np.max(a)) for a in samples)
    pad = max((hi - lo) * 0.14, abs(hi) * 0.01, 0.2)
    plot.setYRange(lo - pad, hi + pad, padding=0)


class ScanGoNoGoDialog(W.QDialog):
    """Select multiple WaveSurfer H5 files + auto-paired Go/NoGo session folders."""

    def __init__(
        self,
        folder: Path,
        recordings: list[Recording],
        paired_sessions: dict[Path, Path | None],
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Add Go/NoGo recordings · {folder.name or folder}")
        self.resize(980, 560)
        self._recordings = recordings
        self._paired = paired_sessions
        self._row_sweeps: list[W.QComboBox | str] = []

        layout = W.QVBoxLayout(self)
        top = W.QHBoxLayout()
        n_paired = sum(1 for rec in recordings if paired_sessions.get(rec.path.resolve()) is not None)
        top.addWidget(W.QLabel(f"Found {len(recordings)} H5 file(s) under {folder} ({n_paired} auto-paired to a session)"))
        top.addStretch(1)
        layout.addLayout(top)

        filters = W.QHBoxLayout()
        self.search_box = W.QLineEdit()
        self.search_box.setPlaceholderText("Filter by mouse, phase, filename, or session…")
        self.search_box.textChanged.connect(self._apply_filter)
        self.paired_only = W.QCheckBox("Go/NoGo paired only")
        self.paired_only.setToolTip("Show only H5 recordings paired to a session containing ResponseStat.csv.")
        self.paired_only.toggled.connect(self._apply_filter)
        select_all = W.QPushButton("Select visible")
        select_none = W.QPushButton("Deselect visible")
        select_all.clicked.connect(lambda: self._set_visible_checked(True))
        select_none.clicked.connect(lambda: self._set_visible_checked(False))
        filters.addWidget(self.search_box, 1)
        filters.addWidget(self.paired_only)
        filters.addWidget(select_all)
        filters.addWidget(select_none)
        layout.addLayout(filters)

        self.table = W.QTableWidget(len(recordings), 7)
        self.table.setHorizontalHeaderLabels(["Add", "Mouse", "Phase", "H5 File", "Sweep", "Session Folder", "Duration"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, W.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, W.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, W.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, W.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, W.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, W.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(6, W.QHeaderView.ResizeMode.ResizeToContents)
        self.table.setColumnWidth(1, 90)
        self.table.setColumnWidth(2, 120)

        for row_idx, rec in enumerate(recordings):
            sess = paired_sessions.get(rec.path.resolve())
            mouse, phase = suggest_mouse_and_phase(rec.path, sess)
            is_gonogo = sess is not None and (sess / "ResponseStat.csv").is_file()

            chk = W.QTableWidgetItem()
            chk.setFlags(
                QtCore.Qt.ItemFlag.ItemIsEnabled
                | QtCore.Qt.ItemFlag.ItemIsUserCheckable
                | QtCore.Qt.ItemFlag.ItemIsSelectable
            )
            chk.setCheckState(QtCore.Qt.CheckState.Checked if is_gonogo else QtCore.Qt.CheckState.Unchecked)
            self.table.setItem(row_idx, 0, chk)
            self.table.setItem(row_idx, 1, W.QTableWidgetItem(mouse))
            self.table.setItem(row_idx, 2, W.QTableWidgetItem(phase))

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

            sess_item = W.QTableWidgetItem(sess.name if sess else "Unpaired")
            sess_item.setToolTip(str(sess) if sess else "No unique overlapping TwoCamera/GoNoGo session found")
            sess_item.setFlags(sess_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row_idx, 5, sess_item)

            dur = rec.sweeps[0].samples / rec.fs
            dur_item = W.QTableWidgetItem(f"{dur:.1f} s")
            dur_item.setFlags(dur_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row_idx, 6, dur_item)

        layout.addWidget(self.table, 1)

        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        buttons.button(W.QDialogButtonBox.StandardButton.Ok).setText("Add selected")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _apply_filter(self) -> None:
        needle = self.search_box.text().strip().casefold()
        only_gn = self.paired_only.isChecked()
        for row_idx, rec in enumerate(self._recordings):
            mouse = self.table.item(row_idx, 1).text().casefold()
            phase = self.table.item(row_idx, 2).text().casefold()
            fname = rec.path.name.casefold()
            sess = self._paired.get(rec.path.resolve())
            sess_name = sess.name.casefold() if sess else ""
            matches_text = not needle or needle in mouse or needle in phase or needle in fname or needle in sess_name
            is_gn = sess is not None and (sess / "ResponseStat.csv").is_file()
            self.table.setRowHidden(row_idx, not (matches_text and (not only_gn or is_gn)))

    def _set_visible_checked(self, checked: bool) -> None:
        state = QtCore.Qt.CheckState.Checked if checked else QtCore.Qt.CheckState.Unchecked
        for row_idx in range(self.table.rowCount()):
            if not self.table.isRowHidden(row_idx):
                self.table.item(row_idx, 0).setCheckState(state)

    def selected_recordings(self) -> list[tuple[Recording, str, Path | None, str, str]]:
        chosen: list[tuple[Recording, str, Path | None, str, str]] = []
        for row_idx, rec in enumerate(self._recordings):
            if self.table.item(row_idx, 0).checkState() != QtCore.Qt.CheckState.Checked:
                continue
            sw_ctrl = self._row_sweeps[row_idx]
            sweep_name = sw_ctrl.currentData() if isinstance(sw_ctrl, W.QComboBox) else sw_ctrl
            sess = self._paired.get(rec.path.resolve())
            mouse = self.table.item(row_idx, 1).text().strip() or "Mouse1"
            phase = self.table.item(row_idx, 2).text().strip() or "Phase"
            chosen.append((rec, sweep_name, sess, mouse, phase))
        return chosen


class GoNoGoMultiPanel(W.QWidget):
    """Isolated full-window multi-session / multi-mouse Go/NoGo behavioral FP comparison workspace."""

    run_requested = QtCore.Signal()
    export_requested = QtCore.Signal()
    add_files_requested = QtCore.Signal()
    scan_folder_requested = QtCore.Signal()
    set_session_requested = QtCore.Signal()
    load_dataset_requested = QtCore.Signal()
    save_dataset_requested = QtCore.Signal()
    settings_changed = QtCore.Signal()

    def __init__(
        self,
        processing: Parameters,
        params: MultiGoNoGoParameters | None = None,
        default_dir: Path | str | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._params_init = params or MultiGoNoGoParameters()
        self._proc_init = processing
        self._default_dir = Path(default_dir) if default_dir else None
        self._recordings: dict[Path, Recording] = {}
        self._entries: dict[str, GoNoGoEntry] = {}
        self._next_id = 1
        self._updating_table = False
        self._updating_controls = False
        self.result: MultiGoNoGoResult | None = None
        self.within_checks: dict[str, W.QCheckBox] = {}
        self.across_checks: dict[str, W.QCheckBox] = {}
        self.within_plots: dict[str, pg.PlotItem] = {}
        self.across_plots: dict[str, pg.PlotItem] = {}

        self._build_ui()
        self._sync_mode_controls()
        self.clear_results("Add Go/NoGo H5 recordings + session folders, then click Run comparison.")

    def _build_ui(self) -> None:
        outer = W.QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 4)
        outer.setSpacing(4)

        splitter = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(splitter, 1)

        left_inner = W.QWidget()
        left_inner.setMinimumWidth(345)
        left_layout = W.QVBoxLayout(left_inner)
        left_layout.setContentsMargins(4, 4, 8, 4)
        left_layout.setSpacing(6)

        left_scroll = W.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_inner)
        left_scroll.setMinimumWidth(360)
        splitter.addWidget(left_scroll)
        self.left_pane = left_inner

        # 1 · Mouse & Go/NoGo Recordings
        ds_group = W.QGroupBox("1 · Mouse && Go/NoGo Recordings")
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
        self.set_session_button = W.QPushButton("Set session…")
        self.load_list_button = W.QPushButton("Load list…")
        self.save_list_button = W.QPushButton("Save list…")
        self.set_session_button.clicked.connect(self.set_session_requested.emit)
        self.load_list_button.clicked.connect(self.load_dataset_requested.emit)
        self.save_list_button.clicked.connect(self.save_dataset_requested.emit)
        btn_row2.addWidget(self.set_session_button)
        btn_row2.addWidget(self.load_list_button)
        btn_row2.addWidget(self.save_list_button)
        btn_row2.addStretch(1)
        ds_layout.addLayout(btn_row2)

        self.table = W.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Use", "Mouse", "Phase", "H5 File", "Sweep", "Session", "Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(185)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(_COL_USE, W.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_MOUSE, W.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(_COL_PHASE, W.QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(_COL_FILE, W.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(_COL_SWEEP, W.QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(_COL_SESSION, W.QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(_COL_STATUS, W.QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(_COL_MOUSE, 65)
        self.table.setColumnWidth(_COL_PHASE, 82)
        self.table.setColumnWidth(_COL_STATUS, 120)
        self.table.itemChanged.connect(self._table_item_changed)
        ds_layout.addWidget(self.table, 1)
        left_layout.addWidget(ds_group)

        # 2 · FP Processing
        proc_group = W.QGroupBox("2 · FP Processing")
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
        self.alignment_channel = W.QSpinBox()
        self.alignment_channel.setRange(1, 256)
        self.alignment_channel.setValue(proc.alignment_channel)
        for lbl, box in (("Red", self.fp_channel), ("Grn", self.green_channel), ("Sync", self.alignment_channel)):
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
        self.red_ttl_channel.setValue(proc.red_ttl_channel)
        self.green_ttl_channel = W.QSpinBox()
        self.green_ttl_channel.setRange(0, 256)
        self.green_ttl_channel.setSpecialValueText("Same as FP")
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
        self.ttl_dual_led = W.QCheckBox("Dual-LED mask")
        self.ttl_dual_led.setChecked(proc.red_enabled and proc.green_enabled)
        self.read_h5_timing_button = W.QPushButton("Read H5 timing")
        self.read_h5_timing_button.setEnabled(False)
        self.read_h5_timing_button.clicked.connect(self._apply_h5_interleave_schedule)
        self.bleach_detrend = W.QCheckBox("Exp bleach detrend (events)")
        self.bleach_detrend.setChecked(proc.bleach_detrend)

        proc_form.addRow("Method", self.processing_mode)
        proc_form.addRow("FP color", self.fp_color)
        proc_form.addRow("Ch (R/G/Sync)", ch_widget)

        self._demod_proc_rows: list[tuple[W.QWidget, W.QWidget]] = []
        for label_text, widget in (
            ("Carriers (R/G)", self._pair_widget(self.carrier_hz, self.green_carrier_hz)),
            ("LP / Out rate", self._pair_widget(self.lowpass_hz, self.output_hz)),
        ):
            lbl = W.QLabel(label_text)
            proc_form.addRow(lbl, widget)
            self._demod_proc_rows.append((lbl, widget))

        self._ttl_proc_rows: list[tuple[W.QWidget | None, W.QWidget]] = []
        for label_text, widget in (
            ("Period / Pulse", self._pair_widget(self.ttl_period_ms, self.ttl_pulse_ms)),
            ("Delay (R / G)", self._pair_widget(self.red_ttl_delay_ms, self.green_ttl_delay_ms)),
            ("Skip / Avg", self._pair_widget(self.ttl_skip_ms, self.ttl_avg_ms)),
            ("Dark skip/win", self._pair_widget(self.ttl_dark_skip_ms, self.ttl_dark_avg_ms)),
            ("TTL Ch (R/G)", self._pair_widget(self.red_ttl_channel, self.green_ttl_channel)),
            ("TTL thresh", self.ttl_threshold_v),
        ):
            lbl = W.QLabel(label_text)
            proc_form.addRow(lbl, widget)
            self._ttl_proc_rows.append((lbl, widget))
        ttl_flags = self._pair_widget(self.ttl_subtract_dark, self.ttl_dual_led)
        proc_form.addRow(ttl_flags)
        self._ttl_proc_rows.append((None, ttl_flags))
        proc_form.addRow(self.read_h5_timing_button)
        self._ttl_proc_rows.append((None, self.read_h5_timing_button))
        proc_form.addRow("Pulse thresh", self.pulse_threshold_v)
        self.post_filter_selector = PostFilterSelector(
            filter_type=proc.post_filter,
            cutoff_hz=proc.post_filter_hz,
            order=proc.post_filter_order,
        )
        proc_form.addRow(self.post_filter_selector)
        proc_form.addRow(self.bleach_detrend)
        self.dark_baseline_selector = DarkBaselineSelector(
            enabled=proc.dark_baseline_enabled,
            path=proc.dark_baseline_path,
            sweep=proc.dark_baseline_sweep,
            default_dir=self._default_dir,
        )
        proc_form.addRow(self.dark_baseline_selector)
        left_layout.addWidget(proc_group)

        # 3 · Go/NoGo Alignment & Analysis
        gn_group = W.QGroupBox("3 · Go/NoGo Alignment && Analysis")
        gn_form = W.QFormLayout(gn_group)
        gn_form.setVerticalSpacing(3)

        self.signal = W.QComboBox()
        for key, label in BLEACH_SIGNALS:
            self.signal.addItem(label, key)
        self.signal.setCurrentIndex(max(0, self.signal.findData(p.signal)))

        self.baseline_mode = W.QComboBox()
        for key, label, desc in BASELINE_MODES:
            self.baseline_mode.addItem(label, key)
            self.baseline_mode.setItemData(self.baseline_mode.count() - 1, desc, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.baseline_mode.setCurrentIndex(max(0, self.baseline_mode.findData(p.baseline_mode)))

        self.pre_s = number(p.pre_s, 0.01, 3600.0, " s", 2)
        self.post_s = number(p.post_s, 0.01, 3600.0, " s", 2)
        self.lick_threshold_v = number(p.lick_threshold_v, -100.0, 100.0, " V", 3)
        self.quiet_s = number(p.quiet_s, 0.01, 3600.0, " s", 2)
        self.smooth_s = number(p.smooth_s, 0.0, 60.0, " s", 2)
        self.smooth_s.setSpecialValueText("Off")

        gn_form.addRow("Display / Base", self._pair_widget(self.signal, self.baseline_mode))
        self.spont_config = SpontPeakConfigRow(
            p.spont_min_height_pct, p.spont_top_pct, p.spont_min_distance_s
        )
        self.spont_config.bind_signal(self.signal)
        gn_form.addRow(self.spont_config)
        gn_form.addRow("Before / After", self._pair_widget(self.pre_s, self.post_s))
        gn_form.addRow("Piezo ≥ / Quiet", self._pair_widget(self.lick_threshold_v, self.quiet_s))
        gn_form.addRow("Display smooth", self.smooth_s)
        left_layout.addWidget(gn_group)

        actions = W.QHBoxLayout()
        self.run_button = W.QPushButton("Run Go/NoGo comparison")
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

        for combo in (
            self.processing_mode, self.fp_color, self.baseline_mode,
        ):
            combo.currentIndexChanged.connect(lambda *_: self._fit_param_changed())
        self.signal.currentIndexChanged.connect(lambda *_: self._metric_changed())
        for spinbox in (
            self.fp_channel, self.green_channel, self.alignment_channel,
            self.carrier_hz, self.green_carrier_hz, self.lowpass_hz, self.output_hz,
            self.red_ttl_channel, self.green_ttl_channel,
            self.ttl_period_ms, self.ttl_pulse_ms, self.red_ttl_delay_ms, self.green_ttl_delay_ms,
            self.ttl_skip_ms, self.ttl_avg_ms, self.ttl_dark_skip_ms, self.ttl_dark_avg_ms,
            self.ttl_threshold_v, self.pulse_threshold_v,
            self.pre_s, self.post_s, self.lick_threshold_v, self.quiet_s, self.smooth_s,
        ):
            spinbox.valueChanged.connect(lambda *_: self._fit_param_changed())
        for check in (self.ttl_subtract_dark, self.ttl_dual_led, self.bleach_detrend):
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

    def _build_within_tab(self, p: MultiGoNoGoParameters) -> None:
        tab = W.QWidget()
        layout = W.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        bar1 = W.QHBoxLayout()
        bar1.addWidget(W.QLabel("Mouse"))
        self.mouse_box = W.QComboBox()
        self.mouse_box.setMinimumContentsLength(8)
        self.mouse_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.mouse_box.currentIndexChanged.connect(lambda *_: self._render_within())
        bar1.addWidget(self.mouse_box)

        bar1.addWidget(W.QLabel("Phase"))
        self.within_phase_box = W.QComboBox()
        self.within_phase_box.setMinimumContentsLength(10)
        self.within_phase_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.within_phase_box.addItem("All phases", ALL_PHASES_KEY)
        self.within_phase_box.currentIndexChanged.connect(lambda *_: self._render_within())
        bar1.addWidget(self.within_phase_box)

        bar1.addWidget(W.QLabel("Trace"))
        self.within_trace_mode = W.QComboBox()
        for key, label in TRACE_DISPLAY_MODES:
            self.within_trace_mode.addItem(label, key)
        self.within_trace_mode.setCurrentIndex(max(0, self.within_trace_mode.findData(p.trace_display)))
        self.within_trace_mode.setEnabled(False)
        self.within_trace_mode.currentIndexChanged.connect(
            lambda *_: self._sync_trace_display(self.within_trace_mode.currentData(), source="within")
        )
        bar1.addWidget(self.within_trace_mode)
        bar1.addWidget(W.QLabel("Layout"))
        self.within_layout_mode = W.QComboBox()
        for key, label in GONOGO_LAYOUT_MODES:
            self.within_layout_mode.addItem(label, key)
        self.within_layout_mode.setCurrentIndex(max(0, self.within_layout_mode.findData(p.layout_mode)))
        self.within_layout_mode.currentIndexChanged.connect(
            lambda *_: self._sync_layout_mode(self.within_layout_mode.currentData(), source="within")
        )
        bar1.addWidget(self.within_layout_mode)
        bar1.addStretch(1)
        layout.addLayout(bar1)

        cats_box = W.QVBoxLayout()
        cats_box.setContentsMargins(0, 0, 0, 0)
        cats_box.setSpacing(2)
        for slice_cats in (GONOGO_CATEGORIES[:4], GONOGO_CATEGORIES[4:]):
            row_layout = W.QHBoxLayout()
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            for key, label, color in slice_cats:
                chk = W.QCheckBox(label)
                chk.setChecked(True)
                chk.setStyleSheet(f"color:{color}; font-weight:600;")
                chk.toggled.connect(self._render_within)
                row_layout.addWidget(chk)
                self.within_checks[key] = chk
            row_layout.addStretch(1)
            cats_box.addLayout(row_layout)
        layout.addLayout(cats_box)

        self.within_summary = W.QLabel()
        self.within_summary.setWordWrap(True)
        self.within_summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.within_summary.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Minimum)
        layout.addWidget(self.within_summary)

        self.within_graphics = pg.GraphicsLayoutWidget()
        self.within_graphics.setBackground("w")
        self.within_graphics.setMinimumHeight(240)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.setWidget(self.within_graphics)
        layout.addWidget(scroll, 1)
        self.view_tabs.addTab(tab, "Within-Mouse Comparison")

    def _build_across_tab(self, p: MultiGoNoGoParameters) -> None:
        tab = W.QWidget()
        layout = W.QVBoxLayout(tab)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        bar1 = W.QHBoxLayout()
        bar1.addWidget(W.QLabel("Phase"))
        self.across_phase_box = W.QComboBox()
        self.across_phase_box.setMinimumContentsLength(10)
        self.across_phase_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.across_phase_box.addItem("All phases", ALL_PHASES_KEY)
        self.across_phase_box.currentIndexChanged.connect(lambda *_: self._render_across())
        bar1.addWidget(self.across_phase_box)

        self.show_individual_check = W.QCheckBox("Indiv. mice")
        self.show_individual_check.setToolTip("Show individual mouse traces")
        self.show_individual_check.setChecked(p.show_individual_mice)
        self.show_individual_check.toggled.connect(lambda *_: self._view_option_changed())
        bar1.addWidget(self.show_individual_check)

        bar1.addWidget(W.QLabel("Trace"))
        self.across_trace_mode = W.QComboBox()
        for key, label in TRACE_DISPLAY_MODES:
            self.across_trace_mode.addItem(label, key)
        self.across_trace_mode.setCurrentIndex(max(0, self.across_trace_mode.findData(p.trace_display)))
        self.across_trace_mode.setEnabled(False)
        self.across_trace_mode.currentIndexChanged.connect(
            lambda *_: self._sync_trace_display(self.across_trace_mode.currentData(), source="across")
        )
        bar1.addWidget(self.across_trace_mode)
        bar1.addWidget(W.QLabel("Layout"))
        self.across_layout_mode = W.QComboBox()
        for key, label in GONOGO_LAYOUT_MODES:
            self.across_layout_mode.addItem(label, key)
        self.across_layout_mode.setCurrentIndex(max(0, self.across_layout_mode.findData(p.layout_mode)))
        self.across_layout_mode.currentIndexChanged.connect(
            lambda *_: self._sync_layout_mode(self.across_layout_mode.currentData(), source="across")
        )
        bar1.addWidget(self.across_layout_mode)
        bar1.addStretch(1)
        layout.addLayout(bar1)

        cats_box = W.QVBoxLayout()
        cats_box.setContentsMargins(0, 0, 0, 0)
        cats_box.setSpacing(2)
        for slice_cats in (GONOGO_CATEGORIES[:4], GONOGO_CATEGORIES[4:]):
            row_layout = W.QHBoxLayout()
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            for key, label, color in slice_cats:
                chk = W.QCheckBox(label)
                chk.setChecked(True)
                chk.setStyleSheet(f"color:{color}; font-weight:600;")
                chk.toggled.connect(self._render_across)
                row_layout.addWidget(chk)
                self.across_checks[key] = chk
            row_layout.addStretch(1)
            cats_box.addLayout(row_layout)
        layout.addLayout(cats_box)

        self.across_summary = W.QLabel()
        self.across_summary.setWordWrap(True)
        self.across_summary.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.across_summary.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Minimum)
        layout.addWidget(self.across_summary)

        self.across_graphics = pg.GraphicsLayoutWidget()
        self.across_graphics.setBackground("w")
        self.across_graphics.setMinimumHeight(240)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.setWidget(self.across_graphics)
        layout.addWidget(scroll, 1)
        self.view_tabs.addTab(tab, "Across-Mice Comparison")

    def _sync_mode_controls(self) -> None:
        is_ttl = self.processing_mode.currentData() == "interleaved_ttl"
        for lbl, widget in self._demod_proc_rows:
            lbl.setVisible(not is_ttl)
            widget.setVisible(not is_ttl)
        for lbl, widget in self._ttl_proc_rows:
            if lbl is not None:
                lbl.setVisible(is_ttl)
            widget.setVisible(is_ttl)
        is_green = self.fp_color.currentData() == "green"
        self.fp_channel.setEnabled(not is_green)
        self.green_channel.setEnabled(is_green)
        self.carrier_hz.setEnabled((not is_ttl) and (not is_green))
        self.green_carrier_hz.setEnabled((not is_ttl) and is_green)
        self.red_ttl_channel.setEnabled(is_ttl and (not is_green))
        self.green_ttl_channel.setEnabled(is_ttl and is_green)
        red_sched = uses_ao_schedule(self.fp_channel.value(), self.red_ttl_channel.value())
        green_sched = uses_ao_schedule(self.green_channel.value(), self.green_ttl_channel.value())
        active_sched = green_sched if is_green else red_sched
        self.ttl_threshold_v.setEnabled(is_ttl and not active_sched)
        self.ttl_period_ms.setEnabled(is_ttl and active_sched)
        self.ttl_pulse_ms.setEnabled(is_ttl and active_sched)
        self.red_ttl_delay_ms.setEnabled(is_ttl and (not is_green) and red_sched)
        self.green_ttl_delay_ms.setEnabled(is_ttl and is_green and green_sched)
        has_sched = any(rec.interleave_schedule for rec in self._recordings.values())
        self.read_h5_timing_button.setEnabled(is_ttl and has_sched)
        self.baseline_mode.setEnabled(not self.bleach_detrend.isChecked())

    def _apply_h5_interleave_schedule(self) -> None:
        sched = next((rec.interleave_schedule for rec in self._recordings.values() if rec.interleave_schedule), None)
        if not sched:
            return
        g, r = sched.get("green"), sched.get("red")
        primary = g or r
        if primary is not None:
            self.ttl_period_ms.setValue(primary["period_ms"])
            self.ttl_pulse_ms.setValue(primary["pulse_ms"])
        if g is not None:
            self.green_ttl_delay_ms.setValue(g["delay_ms"])
        if r is not None:
            self.red_ttl_delay_ms.setValue(r["delay_ms"])

    def _fit_param_changed(self) -> None:
        if self._updating_controls:
            return
        self._sync_mode_controls()
        self.clear_results("Settings changed. Click Run Go/NoGo comparison to recalculate.")
        self.settings_changed.emit()

    def _metric_changed(self) -> None:
        if self._updating_controls:
            return
        if self.result is not None:
            # Compute already populated both dff and z; update displayed metric without refitting!
            self.result = replace(self.result, params=self.parameters())
            self._render_within()
            self._render_across()
        self.settings_changed.emit()

    def _view_option_changed(self) -> None:
        if self._updating_controls:
            return
        self._render_across()
        self.settings_changed.emit()

    def _sync_trace_display(self, mode: str, *, source: str) -> None:
        if self._updating_controls or not mode:
            return
        target = self.across_trace_mode if source == "within" else self.within_trace_mode
        with QtCore.QSignalBlocker(target):
            target.setCurrentIndex(max(0, target.findData(mode)))
        if self.result is not None:
            self._render_within()
            self._render_across()
        self.settings_changed.emit()

    def _sync_layout_mode(self, mode: str, *, source: str) -> None:
        if self._updating_controls or not mode:
            return
        target = self.across_layout_mode if source == "within" else self.within_layout_mode
        with QtCore.QSignalBlocker(target):
            target.setCurrentIndex(max(0, target.findData(mode)))
        if self.result is not None:
            self._render_within()
            self._render_across()
        self.settings_changed.emit()

    def parameters(self) -> MultiGoNoGoParameters:
        return MultiGoNoGoParameters(
            fp_color=self.fp_color.currentData(),
            signal=self.signal.currentData(),
            baseline_mode=self.baseline_mode.currentData(),
            pre_s=self.pre_s.value(),
            post_s=self.post_s.value(),
            lick_threshold_v=self.lick_threshold_v.value(),
            quiet_s=self.quiet_s.value(),
            smooth_s=self.smooth_s.value(),
            trace_display=self.across_trace_mode.currentData() or "smoothed",
            show_individual_mice=self.show_individual_check.isChecked(),
            layout_mode=self.across_layout_mode.currentData() or "overlay",
            spont_min_height_pct=self.spont_config.values()[0],
            spont_top_pct=self.spont_config.values()[1],
            spont_min_distance_s=self.spont_config.values()[2],
        )

    def processing_parameters(self) -> Parameters:
        is_green = self.fp_color.currentData() == "green"
        is_ttl = self.processing_mode.currentData() == "interleaved_ttl"
        dual_led = is_ttl and self.ttl_dual_led.isChecked()
        return Parameters(
            carrier_hz=self.carrier_hz.value(),
            lowpass_hz=self.lowpass_hz.value(),
            output_hz=self.output_hz.value(),
            alignment_channel=self.alignment_channel.value(),
            syringe_channel=self._proc_init.syringe_channel,
            fp_channel=self.fp_channel.value(),
            pulse_threshold_v=self.pulse_threshold_v.value(),
            green_channel=self.green_channel.value(),
            green_carrier_hz=self.green_carrier_hz.value(),
            green_enabled=is_green or dual_led,
            red_enabled=(not is_green) or dual_led,
            processing_mode=self.processing_mode.currentData() or "demodulation",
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
            bleach_detrend=self.bleach_detrend.isChecked(),
            dark_baseline_enabled=self.dark_baseline_selector.is_enabled(),
            dark_baseline_path=self.dark_baseline_selector.file_path(),
            dark_baseline_sweep=self.dark_baseline_selector.sweep_name(),
            post_filter=self.post_filter_selector.filter_type(),
            post_filter_hz=self.post_filter_selector.cutoff_hz(),
            post_filter_order=self.post_filter_selector.order(),
        )

    def recordings_map(self) -> dict[Path, Recording]:
        return dict(self._recordings)

    def entries(self) -> list[GoNoGoEntry]:
        result: list[GoNoGoEntry] = []
        for row_idx in range(self.table.rowCount()):
            entry_id = self.table.item(row_idx, _COL_FILE).data(QtCore.Qt.ItemDataRole.UserRole)
            base = self._entries[entry_id]
            enabled = self.table.item(row_idx, _COL_USE).checkState() == QtCore.Qt.CheckState.Checked
            mouse = self.table.item(row_idx, _COL_MOUSE).text().strip() or "Mouse1"
            phase = self.table.item(row_idx, _COL_PHASE).text().strip() or "Phase"
            sw_ctrl = self.table.cellWidget(row_idx, _COL_SWEEP)
            sweep_name = sw_ctrl.currentData() if isinstance(sw_ctrl, W.QComboBox) else base.sweep_name
            updated = replace(base, enabled=enabled, mouse=mouse, phase=phase, sweep_name=sweep_name)
            self._entries[entry_id] = updated
            result.append(updated)
        return result

    def selected_entry_id(self) -> str | None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        if not rows:
            return None
        return self.table.item(rows[0], _COL_FILE).data(QtCore.Qt.ItemDataRole.UserRole)

    def set_entry_session(self, entry_id: str, session_path: Path) -> None:
        if entry_id not in self._entries:
            return
        sess = Path(session_path).resolve()
        self._entries[entry_id] = replace(self._entries[entry_id], session_path=sess)
        self._updating_table = True
        try:
            for row_idx in range(self.table.rowCount()):
                if self.table.item(row_idx, _COL_FILE).data(QtCore.Qt.ItemDataRole.UserRole) == entry_id:
                    item = self.table.item(row_idx, _COL_SESSION)
                    item.setText(sess.name)
                    item.setToolTip(str(sess))
                    self.table.item(row_idx, _COL_STATUS).setText("Pending")
                    break
        finally:
            self._updating_table = False
        self.clear_results("Session updated. Click Run Go/NoGo comparison.")

    def add_recordings(self, items: list[tuple[Recording, str, Path | None, str, str]]) -> int:
        existing = {
            (e.path.resolve(), e.sweep_name, e.session_path.resolve() if e.session_path else None)
            for e in self.entries()
        }
        added = 0
        self._updating_table = True
        try:
            for rec, sweep_name, sess_path, mouse, phase in items:
                resolved = rec.path.resolve()
                sess_res = sess_path.resolve() if sess_path else None
                self._recordings[resolved] = rec
                if (resolved, sweep_name, sess_res) in existing:
                    continue
                entry_id = f"gn_{self._next_id}"
                self._next_id += 1
                entry = GoNoGoEntry(
                    entry_id=entry_id,
                    path=resolved,
                    sweep_name=sweep_name,
                    session_path=sess_res,
                    mouse=mouse.strip() or "Mouse1",
                    phase=phase.strip() or "Phase",
                    enabled=True,
                )
                self._entries[entry_id] = entry
                self._append_entry_row(entry, rec)
                existing.add((resolved, sweep_name, sess_res))
                added += 1
        finally:
            self._updating_table = False
        self._sync_mode_controls()
        if added:
            self.clear_results(f"Added {added} recording(s). Click Run Go/NoGo comparison.")
        return added

    def _append_entry_row(self, entry: GoNoGoEntry, rec: Recording | None) -> None:
        row_idx = self.table.rowCount()
        self.table.insertRow(row_idx)

        chk = W.QTableWidgetItem()
        chk.setFlags(
            QtCore.Qt.ItemFlag.ItemIsEnabled
            | QtCore.Qt.ItemFlag.ItemIsUserCheckable
            | QtCore.Qt.ItemFlag.ItemIsSelectable
        )
        chk.setCheckState(QtCore.Qt.CheckState.Checked if entry.enabled else QtCore.Qt.CheckState.Unchecked)
        self.table.setItem(row_idx, _COL_USE, chk)
        self.table.setItem(row_idx, _COL_MOUSE, W.QTableWidgetItem(entry.mouse))
        self.table.setItem(row_idx, _COL_PHASE, W.QTableWidgetItem(entry.phase))

        file_item = W.QTableWidgetItem(entry.path.name)
        file_item.setToolTip(str(entry.path))
        file_item.setData(QtCore.Qt.ItemDataRole.UserRole, entry.entry_id)
        file_item.setFlags(file_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(row_idx, _COL_FILE, file_item)

        if rec is not None and len(rec.sweeps) > 1:
            combo = W.QComboBox()
            for sw in rec.sweeps:
                combo.addItem(f"{sw.name} ({sw.samples / rec.fs:.0f} s)", sw.name)
            combo.setCurrentIndex(max(0, combo.findData(entry.sweep_name)))
            combo.currentIndexChanged.connect(self._sweep_combo_changed)
            self.table.setCellWidget(row_idx, _COL_SWEEP, combo)
        else:
            sw_item = W.QTableWidgetItem(entry.sweep_name)
            sw_item.setFlags(sw_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row_idx, _COL_SWEEP, sw_item)

        sess_item = W.QTableWidgetItem(entry.session_path.name if entry.session_path else "Unpaired")
        sess_item.setToolTip(str(entry.session_path) if entry.session_path else "Select row and click Set session…")
        sess_item.setFlags(sess_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(row_idx, _COL_SESSION, sess_item)

        status_item = W.QTableWidgetItem("Pending" if entry.session_path else "No session")
        status_item.setFlags(status_item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
        self.table.setItem(row_idx, _COL_STATUS, status_item)

    def _sweep_combo_changed(self, *_) -> None:
        if not self._updating_table:
            self.clear_results("Sweep changed. Click Run Go/NoGo comparison.")

    def _table_item_changed(self, item: W.QTableWidgetItem) -> None:
        if self._updating_table or item.column() not in (_COL_USE, _COL_MOUSE, _COL_PHASE):
            return
        self.clear_results("Dataset labels changed. Click Run Go/NoGo comparison.")

    def _remove_selected_rows(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        self._updating_table = True
        try:
            for r in rows:
                entry_id = self.table.item(r, _COL_FILE).data(QtCore.Qt.ItemDataRole.UserRole)
                self._entries.pop(entry_id, None)
                self.table.removeRow(r)
        finally:
            self._updating_table = False
        self._sync_mode_controls()
        self.clear_results("Removed selected recording(s). Click Run Go/NoGo comparison.")

    def clear_entries(self) -> None:
        self._updating_table = True
        try:
            self.table.setRowCount(0)
            self._entries.clear()
            self._recordings.clear()
        finally:
            self._updating_table = False
        self._sync_mode_controls()
        self.clear_results("Add Go/NoGo H5 recordings + session folders, then click Run comparison.")

    def apply_loaded_dataset(
        self,
        entries: list[GoNoGoEntry],
        recordings: dict[Path, Recording],
        params: MultiGoNoGoParameters,
        processing: Parameters,
    ) -> None:
        self._updating_controls = True
        self._updating_table = True
        try:
            self._proc_init = processing
            self.processing_mode.setCurrentIndex(max(0, self.processing_mode.findData(processing.processing_mode)))
            self.fp_color.setCurrentIndex(max(0, self.fp_color.findData(params.fp_color)))
            self.fp_channel.setValue(processing.fp_channel)
            self.green_channel.setValue(processing.green_channel)
            self.alignment_channel.setValue(processing.alignment_channel)
            self.carrier_hz.setValue(processing.carrier_hz)
            self.green_carrier_hz.setValue(processing.green_carrier_hz)
            self.lowpass_hz.setValue(processing.lowpass_hz)
            self.output_hz.setValue(processing.output_hz)
            self.pulse_threshold_v.setValue(processing.pulse_threshold_v)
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
            self.bleach_detrend.setChecked(processing.bleach_detrend)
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

            self.signal.setCurrentIndex(max(0, self.signal.findData(params.signal)))
            self.baseline_mode.setCurrentIndex(max(0, self.baseline_mode.findData(params.baseline_mode)))
            self.pre_s.setValue(params.pre_s)
            self.post_s.setValue(params.post_s)
            self.lick_threshold_v.setValue(params.lick_threshold_v)
            self.quiet_s.setValue(params.quiet_s)
            self.smooth_s.setValue(params.smooth_s)
            self.show_individual_check.setChecked(params.show_individual_mice)
            self.within_trace_mode.setCurrentIndex(max(0, self.within_trace_mode.findData(params.trace_display)))
            self.across_trace_mode.setCurrentIndex(max(0, self.across_trace_mode.findData(params.trace_display)))
            self.within_layout_mode.setCurrentIndex(max(0, self.within_layout_mode.findData(params.layout_mode)))
            self.across_layout_mode.setCurrentIndex(max(0, self.across_layout_mode.findData(params.layout_mode)))
            self.spont_config.set_values(
                params.spont_min_height_pct,
                params.spont_top_pct,
                params.spont_min_distance_s,
            )

            self.table.setRowCount(0)
            self._entries.clear()
            self._recordings = dict(recordings)
            for idx, entry in enumerate(entries, 1):
                eid = entry.entry_id or f"gn_{idx}"
                clean = replace(entry, entry_id=eid, path=entry.path.resolve())
                self._entries[eid] = clean
                self._append_entry_row(clean, self._recordings.get(clean.path))
            self._next_id = len(entries) + 1
        finally:
            self._updating_controls = False
            self._updating_table = False
        self._sync_mode_controls()
        self.clear_results(f"Loaded {len(entries)} recording(s). Click Run Go/NoGo comparison.")

    def set_busy(self, busy: bool) -> None:
        self.left_pane.setEnabled(not busy)
        self.view_tabs.setEnabled(not busy)
        self.export_button.setEnabled((not busy) and (self.result is not None))

    def _sync_graphics_geometry(self, widget: pg.GraphicsLayoutWidget) -> None:
        widget.ci.layout.invalidate()
        size = widget.size()
        if size.width() > 0 and size.height() > 0:
            widget.setRange(QtCore.QRectF(0, 0, size.width(), size.height()), padding=0, disableAutoPixel=False)
        widget.ci.layout.activate()

    def clear_results(self, message: str = "") -> None:
        self.result = None
        self.export_button.setEnabled(False)
        self.dark_baseline_selector.set_result_info(None)
        for combo in (self.within_trace_mode, self.across_trace_mode):
            combo.setEnabled(False)
        self.within_summary.setText(message)
        self.across_summary.setText(message)
        for gfx, store in ((self.within_graphics, self.within_plots), (self.across_graphics, self.across_plots)):
            gfx.clear()
            store.clear()
            plot = gfx.addPlot(row=0, col=0)
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.setLabel("left", "ΔF/F₀ (%)")
            plot.setLabel("bottom", "Time from event onset", units="s")
            plot.setYRange(-1, 1, padding=0)
            gfx.setMinimumHeight(240)
            self._sync_graphics_geometry(gfx)
            store["overlay"] = plot

    def display(self, result: MultiGoNoGoResult) -> None:
        self.result = result
        self.export_button.setEnabled(True)
        self.dark_baseline_selector.set_result_info(result.dark_baseline)

        by_id = {er.entry.entry_id: er for er in result.entries}
        self._updating_table = True
        try:
            for row_idx in range(self.table.rowCount()):
                eid = self.table.item(row_idx, _COL_FILE).data(QtCore.Qt.ItemDataRole.UserRole)
                er = by_id.get(eid)
                if er is not None:
                    st_item = self.table.item(row_idx, _COL_STATUS)
                    st_item.setText(er.summary_tag())
                    tip = "\n".join(er.warnings) if er.warnings else (er.error or er.summary_tag())
                    st_item.setToolTip(tip)
        finally:
            self._updating_table = False

        prev_mouse = self.mouse_box.currentData()
        prev_w_phase = self.within_phase_box.currentData()
        prev_a_phase = self.across_phase_box.currentData()

        with QtCore.QSignalBlocker(self.mouse_box):
            self.mouse_box.clear()
            for m in result.mice:
                self.mouse_box.addItem(m, m)
            idx = self.mouse_box.findData(prev_mouse)
            self.mouse_box.setCurrentIndex(max(0, idx))

        for p_box, prev in ((self.within_phase_box, prev_w_phase), (self.across_phase_box, prev_a_phase)):
            with QtCore.QSignalBlocker(p_box):
                p_box.clear()
                p_box.addItem("All phases", ALL_PHASES_KEY)
                for ph in result.phases:
                    p_box.addItem(ph, ph)
                idx = p_box.findData(prev)
                p_box.setCurrentIndex(max(0, idx))

        has_smooth = result.params.smooth_s > 0.0
        for combo in (self.within_trace_mode, self.across_trace_mode):
            combo.setEnabled(has_smooth)

        self._render_within()
        self._render_across()

    def _render_within(self, *_) -> None:
        result = self.result
        if result is None or not result.mice:
            return
        mouse = self.mouse_box.currentData() or result.mice[0]
        phase_key = self.within_phase_box.currentData() or ALL_PHASES_KEY
        signal = result.params.signal
        metric = signal_axis_label(signal)
        trace_mode = self.within_trace_mode.currentData() or "smoothed"
        layout_mode = self.within_layout_mode.currentData() or "overlay"

        active_cats = [
            (key, label, color)
            for key, label, color in GONOGO_CATEGORIES
            if self.within_checks[key].isChecked()
        ] or list(GONOGO_CATEGORIES[:1])

        self.within_graphics.clear()
        self.within_plots.clear()
        arrays_all: list[np.ndarray] = []
        counts_parts: list[str] = []

        if layout_mode == "overlay":
            plot = self.within_graphics.addPlot(row=0, col=0)
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.getAxis("left").setWidth(62)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.setLabel("left", metric)
            plot.setLabel("bottom", "Time from event onset", units="s")
            plot.addLegend(offset=(8, 4), colCount=4)
            plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#526778", width=1, style=QtCore.Qt.PenStyle.DashLine)),
                         ignoreBounds=True)
            if signal == "spont_peak":
                plot.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)),
                             ignoreBounds=True)
            for key, label, color in active_cats:
                tr = result.within_mouse.get((mouse, phase_key, key))
                if tr is None or tr.session_count == 0:
                    counts_parts.append(f"{label}: 0")
                    continue
                counts_parts.append(f"{label}: {tr.total_events} ({tr.session_count} sess)")
                raw_vals = tr.display_values(signal)
                sm_vals = tr.smoothed_display(signal)
                if sm_vals is not None and trace_mode == "both":
                    plot.plot(tr.time_s, raw_vals, pen=pg.mkPen(color, width=0.9), connect="finite")
                    plot.plot(tr.time_s, sm_vals, pen=pg.mkPen(color, width=2.1),
                              name=f"{label} ({tr.total_events})", connect="finite")
                    arrays_all.extend([raw_vals, sm_vals])
                elif sm_vals is not None and trace_mode == "smoothed":
                    plot.plot(tr.time_s, sm_vals, pen=pg.mkPen(color, width=2.1),
                              name=f"{label} ({tr.total_events})", connect="finite")
                    arrays_all.append(sm_vals)
                else:
                    plot.plot(tr.time_s, raw_vals, pen=pg.mkPen(color, width=1.8),
                              name=f"{label} ({tr.total_events})", connect="finite")
                    arrays_all.append(raw_vals)
            plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
            _safe_fit_y(plot, arrays_all)
            self.within_plots["overlay"] = plot
            self.within_graphics.setMinimumHeight(250)
        else:
            first_plot = None
            for idx, (key, label, color) in enumerate(active_cats):
                plot = self.within_graphics.addPlot(row=idx, col=0)
                plot.showGrid(x=True, y=True, alpha=0.18)
                plot.getAxis("left").setWidth(62)
                plot.getAxis("left").enableAutoSIPrefix(False)
                plot.getAxis("bottom").enableAutoSIPrefix(False)
                plot.setLabel("left", metric)
                plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#526778", width=1, style=QtCore.Qt.PenStyle.DashLine)),
                             ignoreBounds=True)
                if signal == "spont_peak":
                    plot.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)),
                                 ignoreBounds=True)
                tr = result.within_mouse.get((mouse, phase_key, key))
                if tr is not None and tr.session_count > 0:
                    counts_parts.append(f"{label}: {tr.total_events} ({tr.session_count} sess)")
                    plot.setTitle(f"{label} · {tr.total_events} events across {tr.session_count} session(s)")
                    raw_vals = tr.display_values(signal)
                    sm_vals = tr.smoothed_display(signal)
                    if sm_vals is not None and trace_mode == "both":
                        plot.plot(tr.time_s, raw_vals, pen=pg.mkPen(color, width=0.9), connect="finite")
                        plot.plot(tr.time_s, sm_vals, pen=pg.mkPen(color, width=2.1), connect="finite")
                        arrays_all.extend([raw_vals, sm_vals])
                    elif sm_vals is not None and trace_mode == "smoothed":
                        plot.plot(tr.time_s, sm_vals, pen=pg.mkPen(color, width=2.1), connect="finite")
                        arrays_all.append(sm_vals)
                    else:
                        plot.plot(tr.time_s, raw_vals, pen=pg.mkPen(color, width=1.8), connect="finite")
                        arrays_all.append(raw_vals)
                else:
                    counts_parts.append(f"{label}: 0")
                    plot.setTitle(f"{label} · 0 events")
                if first_plot is None:
                    first_plot = plot
                else:
                    plot.setXLink(first_plot)
                    plot.setYLink(first_plot)
                if idx < len(active_cats) - 1:
                    plot.hideAxis("bottom")
                else:
                    plot.setLabel("bottom", "Time from event onset", units="s")
                self.within_plots[key] = plot
            if first_plot is not None:
                first_plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
                _safe_fit_y(first_plot, arrays_all)
            self.within_graphics.setMinimumHeight(max(240, 155 * len(active_cats) + 24))

        phase_label = "All phases" if phase_key == ALL_PHASES_KEY else phase_key
        dark_txt = f" · Dark env {result.dark_baseline.short_summary()}" if result.dark_baseline is not None else ""
        self.within_summary.setText(f"Mouse {mouse} · {phase_label} · {metric}{dark_txt} · " + " | ".join(counts_parts))
        self._sync_graphics_geometry(self.within_graphics)
        QtCore.QTimer.singleShot(0, self, lambda: self._sync_graphics_geometry(self.within_graphics))

    def _render_across(self, *_) -> None:
        result = self.result
        if result is None:
            return
        phase_key = self.across_phase_box.currentData() or ALL_PHASES_KEY
        signal = result.params.signal
        metric = signal_axis_label(signal)
        trace_mode = self.across_trace_mode.currentData() or "smoothed"
        layout_mode = self.across_layout_mode.currentData() or "overlay"
        show_mice = self.show_individual_check.isChecked()

        active_cats = [
            (key, label, color)
            for key, label, color in GONOGO_CATEGORIES
            if self.across_checks[key].isChecked()
        ] or list(GONOGO_CATEGORIES[:1])

        self.across_graphics.clear()
        self.across_plots.clear()
        arrays_all: list[np.ndarray] = []
        counts_parts: list[str] = []

        def _draw_cat(plot: pg.PlotItem, key: str, label: str, color: str, with_legend: bool) -> None:
            grp = result.cohort.get((phase_key, key))
            if grp is None:
                counts_parts.append(f"{label}: n=0")
                return
            n_m = grp.n_mice(signal)
            counts_parts.append(f"{label}: n={n_m}")
            if n_m == 0:
                return
            mean, sem = grp.display_mean_sem(signal)
            sm_mean, sm_sem = grp.smoothed_mean_sem(signal)
            use_sm = (sm_mean is not None) and (trace_mode != "raw")
            p_mean, p_sem = (sm_mean, sm_sem) if use_sm else (mean, sem)
            if show_mice:
                faint = pg.mkColor(color)
                faint.setAlpha(75)
                for tr in grp.mouse_traces.values():
                    if signal == "z" and tr.z_status != "included":
                        continue
                    if signal == "spont_peak" and tr.spont_status != "included":
                        continue
                    tr_sm = tr.smoothed_display(signal)
                    vals = tr_sm if (use_sm and tr_sm is not None) else tr.display_values(signal)
                    plot.plot(tr.time_s, vals, pen=pg.mkPen(faint, width=0.9), connect="finite")
                    arrays_all.append(vals)
            if use_sm and trace_mode == "both":
                faint_raw = pg.mkColor(color)
                faint_raw.setAlpha(85)
                plot.plot(grp.time_s, mean, pen=pg.mkPen(faint_raw, width=0.9), connect="finite")
                arrays_all.append(mean)
            if n_m > 1 and p_sem is not None:
                lo_vals = p_mean - p_sem
                hi_vals = p_mean + p_sem
                lower = plot.plot(grp.time_s, lo_vals, pen=pg.mkPen((0, 0, 0, 0)), connect="finite")
                upper = plot.plot(grp.time_s, hi_vals, pen=pg.mkPen((0, 0, 0, 0)), connect="finite")
                brush = pg.mkColor(color)
                brush.setAlpha(42)
                plot.addItem(pg.FillBetweenItem(lower, upper, brush=brush))
                arrays_all.extend([lo_vals, hi_vals])
            kw = {"name": f"{label} (n={n_m})"} if with_legend else {}
            plot.plot(grp.time_s, p_mean, pen=pg.mkPen(color, width=2.2), connect="finite", **kw)
            arrays_all.append(p_mean)

        if layout_mode == "overlay":
            plot = self.across_graphics.addPlot(row=0, col=0)
            plot.showGrid(x=True, y=True, alpha=0.18)
            plot.getAxis("left").setWidth(62)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.setLabel("left", metric)
            plot.setLabel("bottom", "Time from event onset", units="s")
            plot.addLegend(offset=(8, 4), colCount=4)
            plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#526778", width=1, style=QtCore.Qt.PenStyle.DashLine)),
                         ignoreBounds=True)
            if signal == "spont_peak":
                plot.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)),
                             ignoreBounds=True)
            for key, label, color in active_cats:
                _draw_cat(plot, key, label, color, with_legend=True)
            plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
            _safe_fit_y(plot, arrays_all)
            self.across_plots["overlay"] = plot
            self.across_graphics.setMinimumHeight(250)
        else:
            first_plot = None
            for idx, (key, label, color) in enumerate(active_cats):
                plot = self.across_graphics.addPlot(row=idx, col=0)
                plot.showGrid(x=True, y=True, alpha=0.18)
                plot.getAxis("left").setWidth(62)
                plot.getAxis("left").enableAutoSIPrefix(False)
                plot.getAxis("bottom").enableAutoSIPrefix(False)
                plot.setLabel("left", metric)
                plot.addItem(pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#526778", width=1, style=QtCore.Qt.PenStyle.DashLine)),
                             ignoreBounds=True)
                if signal == "spont_peak":
                    plot.addItem(pg.InfiniteLine(pos=1.0, angle=0, pen=pg.mkPen("#c43e52", width=1.0, style=QtCore.Qt.PenStyle.DotLine)),
                                 ignoreBounds=True)
                _draw_cat(plot, key, label, color, with_legend=False)
                grp = result.cohort.get((phase_key, key))
                n_m = grp.n_mice(signal) if grp is not None else 0
                plot.setTitle(f"{label} · n={n_m} mouse/mice")
                if first_plot is None:
                    first_plot = plot
                else:
                    plot.setXLink(first_plot)
                    plot.setYLink(first_plot)
                if idx < len(active_cats) - 1:
                    plot.hideAxis("bottom")
                else:
                    plot.setLabel("bottom", "Time from event onset", units="s")
                self.across_plots[key] = plot
            if first_plot is not None:
                first_plot.setXRange(-result.params.pre_s, result.params.post_s, padding=0)
                _safe_fit_y(first_plot, arrays_all)
            self.across_graphics.setMinimumHeight(max(240, 155 * len(active_cats) + 24))

        phase_label = "All phases" if phase_key == ALL_PHASES_KEY else phase_key
        dark_txt = f" · Dark env {result.dark_baseline.short_summary()}" if result.dark_baseline is not None else ""
        self.across_summary.setText(
            f"Cohort ({len(result.mice)} mouse/mice) · {phase_label} · {metric} ± SEM{dark_txt} · "
            f"Trials: tone · Reward: Harp TTL + piezo ≥ {result.params.lick_threshold_v:g} V · Random: 1st lick post-manual · "
            + " | ".join(counts_parts)
        )
        self._sync_graphics_geometry(self.across_graphics)
        QtCore.QTimer.singleShot(0, self, lambda: self._sync_graphics_geometry(self.across_graphics))
