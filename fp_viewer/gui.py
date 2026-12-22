"""Desktop FP viewer. Acquisition hardware is never opened."""
from __future__ import annotations

import gc
import logging
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W
import pyqtgraph as pg

from .data import Discovery, discover, inspect_h5, inspect_session, pairing_candidates, piezo_samples
from .export import export_result
from .gonogo import analyze_gonogo
from .gonogo_multi import (
    GoNoGoSweepCache,
    auto_pair_gonogo_sessions,
    compute_multi_gonogo,
    load_gonogo_dataset as load_gonogo_dataset_file,
    save_gonogo_dataset as save_gonogo_dataset_file,
    suggest_mouse_and_phase,
)
from .gonogo_multi_export import export_gonogo_multi
from .gonogo_multi_view import GoNoGoMultiPanel, ScanGoNoGoDialog
from .infusion_bleach import analyze_infusion_bleach
from .infusions import analyze_sweep_multi_infusions
from .infusion_multi import (
    MultiSweepCache,
    compute_multi_infusions,
    load_dataset as load_multi_dataset_file,
    save_dataset as save_multi_dataset_file,
    suggest_mouse_and_drug,
)
from .infusion_multi_export import export_infusion_multi
from .infusion_multi_view import InfusionMultiPanel, ScanFolderDialog
from .pipeline import Pipeline, Preview
from .plot_export import install_plot_export_fixes
from .processing import PROCESSING_MODES, Cancelled, Parameters, Processed, checkpoint, uses_ao_schedule
from .settings import (PROJECT_ROOT, load_gonogo_multi_settings, load_gonogo_settings,
                       load_infusion_bleach_settings,
                       load_infusion_multi_settings, load_lick_qc_notes, load_lick_settings,
                       load_multi_infusion_settings,
                       load_overview_settings, load_overview_native_settings, load_settings,
                       load_tone_settings, load_view_settings, save_lick_qc_notes, save_settings)
from .sync import manual_alignment
from .video import VideoDecoder
from .analysis_views import (
    ChannelPanel,
    DarkBaselineSelector,
    GoNoGoPanel,
    InfusionBleachPanel,
    LickPanel,
    PostFilterSelector,
    RewardPanel,
    SweepMultiInfusionPanel,
    TTLChannelOverlay,
    TonePanel,
)
from .licks import analyze_licks, apply_lick_qc
from .lick_qc import LickQCPanel, LickWorkspacePanel, event_trace
from .rewards import LickQCEdit, analyze_rewards, apply_reward_qc
from .tones import TONE_GROUPS, analyze_tones


class Job(QtCore.QThread):
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function

    def run(self):
        try:
            result = self.function(self.isInterruptionRequested, self.progress.emit)
            checkpoint(self.isInterruptionRequested)
            self.succeeded.emit(result)
        except Cancelled:
            self.cancelled.emit()
        except Exception as exc:
            logging.error("Background task failed\n%s", traceback.format_exc())
            self.failed.emit(str(exc))


class VideoPanel(W.QLabel):
    def __init__(self, channel: int):
        super().__init__()
        self.channel = channel
        self.original = None
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(160, 100)
        self.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#182b39; color:#dbe6ef; border-radius:6px; padding:4px;")
        self.show_message("Select a recording")

    def show_message(self, message):
        self.original = None
        self.clear()
        self.setText(f"CAMERA {self.channel}\n\n{message}")

    def show_frame(self, image):
        self.original = QtGui.QPixmap.fromImage(image)
        self._resize()

    def _resize(self):
        if self.original:
            self.setPixmap(self.original.scaled(self.size() - QtCore.QSize(8, 8),
                           QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                           QtCore.Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._resize()


def spin(value, minimum, maximum, decimals=2, suffix=""):
    widget = W.QDoubleSpinBox()
    widget.setRange(minimum, maximum)
    widget.setDecimals(decimals)
    widget.setValue(value)
    widget.setSuffix(suffix)
    widget.setKeyboardTracking(False)
    return widget


class MainWindow(W.QMainWindow):
    def __init__(self, data_root: Path | None = None, settings_path: Path | None = None,
                 auto_discover: bool = True, initial_mode: str = "preview"):
        super().__init__()
        if initial_mode not in ("preview", "infusion", "gonogo"):
            raise ValueError(f"Unknown viewer mode: {initial_mode}")
        self.setWindowTitle("FP Viewer · recording preview")
        self.resize(1380, 940)
        self.setMinimumSize(850, 650)
        self.settings_path = settings_path
        params, saved_root = load_settings(settings_path)
        self.reward_defaults, self.visible_channels = load_view_settings(settings_path)
        self._reward_source_preference = self.reward_defaults.source
        self.root = Path(data_root) if data_root else saved_root
        self.pipeline = Pipeline()
        self.discovery = Discovery([], [], [])
        self.preview: Preview | None = None
        self.reward_result = None
        self.lick_result = None
        self._base_reward_result = None
        self._base_lick_result = None
        self._lick_qc_annotations: dict[str, LickQCEdit] = {}
        self._qc_save_dirty = False
        self._qc_save_timer = QtCore.QTimer(self)
        self._qc_save_timer.setSingleShot(True)
        self._qc_save_timer.setInterval(400)
        self._qc_save_timer.timeout.connect(self._flush_lick_qc_notes)
        self._infusion_multi_revision = 0
        self._gonogo_multi_revision = 0
        self._bleach_revision = 0
        self.multi_sweep_cache = MultiSweepCache()
        self.gonogo_sweep_cache = GoNoGoSweepCache()
        self._tone_revision = 0
        self._tone_pending = False
        self._gonogo_revision = 0
        self._gonogo_pending = False
        self._sweep_multi_infusion_revision = 0
        self._sweep_multi_infusion_pending = False
        self._analysis_revision = 0
        self._qc_pending = False
        self._qc_revision = 0
        self._play_end = None
        self._reward_pending = False
        self.job = None
        self.decoder = None
        self.retired_decoders = []
        self.video_token = 0
        self.displayed_video_token = -1
        self.current_time = 0.
        self.playing = False
        self.dirty = False
        self._closing = False
        self._updating = False
        self._build(params)
        self.set_mode(initial_mode)
        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.setInterval(34)  # At most 30 display updates per second.
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self._set_busy(False)
        if auto_discover:
            QtCore.QTimer.singleShot(0, self, self.scan)

    def _build(self, params):
        self.setStyleSheet(
            "QMainWindow {background:#f2f5f8;} QGroupBox {font-weight:600;} "
            "QPushButton {padding:5px 9px;} QToolTip {color:#172b3a; background:#ffffff;} "
            "QPushButton#modeBtn {padding:6px 12px; border:1px solid #c3d1dc; border-radius:5px; "
            "background:#ffffff; color:#2b4658; font-weight:600;} "
            "QPushButton#modeBtn:checked {background:#147d80; color:#ffffff; border-color:#147d80;}"
        )
        central = W.QWidget()
        self.setCentralWidget(central)
        outer = W.QVBoxLayout(central)
        header = W.QHBoxLayout()
        title = W.QLabel("FP Viewer")
        title.setStyleSheet("font-size:22px;font-weight:700;color:#123c52;")
        header.addWidget(title)
        self.subtitle = W.QLabel("Offline recording preview · WaveSurfer + TwoCamera")
        self.subtitle.setStyleSheet("color:#526778;")
        header.addWidget(self.subtitle, 1)

        self.preview_mode_button = W.QPushButton("Recording Preview")
        self.preview_mode_button.setObjectName("modeBtn")
        self.preview_mode_button.setCheckable(True)
        self.infusion_mode_button = W.QPushButton("Infusion Multi-Comparison")
        self.infusion_mode_button.setObjectName("modeBtn")
        self.infusion_mode_button.setCheckable(True)
        self.gonogo_mode_button = W.QPushButton("Go/NoGo Multi-Comparison")
        self.gonogo_mode_button.setObjectName("modeBtn")
        self.gonogo_mode_button.setCheckable(True)
        mode_group = W.QButtonGroup(self)
        mode_group.setExclusive(True)
        mode_group.addButton(self.preview_mode_button)
        mode_group.addButton(self.infusion_mode_button)
        mode_group.addButton(self.gonogo_mode_button)
        self.preview_mode_button.clicked.connect(lambda: self.set_mode("preview"))
        self.infusion_mode_button.clicked.connect(lambda: self.set_mode("infusion"))
        self.gonogo_mode_button.clicked.connect(lambda: self.set_mode("gonogo"))
        header.addWidget(self.preview_mode_button)
        header.addWidget(self.infusion_mode_button)
        header.addWidget(self.gonogo_mode_button)
        outer.addLayout(header)

        self.mode_stack = W.QStackedWidget()
        outer.addWidget(self.mode_stack, 1)
        splitter = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.mode_stack.addWidget(splitter)
        sidebar = W.QWidget()
        sidebar.setMinimumWidth(290)
        side = W.QVBoxLayout(sidebar)
        side.setContentsMargins(4, 4, 10, 4)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(sidebar)
        scroll.setMinimumWidth(310)
        splitter.addWidget(scroll)
        self.sidebar = sidebar

        source_group = W.QGroupBox("1 · Choose recording")
        source = W.QVBoxLayout(source_group)
        self.root_label = W.QLabel(str(self.root))
        self.root_label.setWordWrap(True)
        self.root_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        source.addWidget(self.root_label)
        row = W.QHBoxLayout()
        self.folder_button = W.QPushButton("Data folder…")
        self.h5_button = W.QPushButton("H5 file…")
        self.folder_button.clicked.connect(self.browse_root)
        self.h5_button.clicked.connect(self.browse_h5)
        row.addWidget(self.folder_button)
        row.addWidget(self.h5_button)
        source.addLayout(row)
        self.scan_button = W.QPushButton("Refresh recording list")
        self.scan_button.clicked.connect(self.scan)
        source.addWidget(self.scan_button)
        self.recording_box = W.QComboBox()
        self.recording_box.setMinimumContentsLength(18)
        self.recording_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.recording_box.currentIndexChanged.connect(self._recording_changed)
        source.addWidget(W.QLabel("WaveSurfer recording"))
        source.addWidget(self.recording_box)
        self.sweep_box = W.QComboBox()
        self.sweep_box.currentIndexChanged.connect(self._selection_changed)
        source.addWidget(self.sweep_box)
        source.addWidget(W.QLabel("TwoCamera session folder"))
        self.session_box = W.QComboBox()
        self.session_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.session_box.setMinimumContentsLength(18)
        self.session_box.currentIndexChanged.connect(self._selection_changed)
        source.addWidget(self.session_box)
        manual_folder = W.QPushButton("Browse session folder…")
        manual_folder.clicked.connect(self.browse_session)
        source.addWidget(manual_folder)
        self.pair_label = W.QLabel("Select an H5 recording to begin.")
        self.pair_label.setWordWrap(True)
        source.addWidget(self.pair_label)
        side.addWidget(source_group)

        processing_group = W.QGroupBox("2 · Processing")
        processing = W.QFormLayout(processing_group)
        self.processing_mode = W.QComboBox()
        for key, label in PROCESSING_MODES:
            self.processing_mode.addItem(label, key)
        self.processing_mode.setCurrentIndex(max(0, self.processing_mode.findData(params.processing_mode)))
        self.processing_mode.currentIndexChanged.connect(self._sync_processing_controls)
        self.processing_mode.currentIndexChanged.connect(self._mark_dirty)
        processing.addRow("Method", self.processing_mode)

        enable_row = W.QHBoxLayout()
        enable_row.setContentsMargins(0, 0, 0, 0)
        self.red_enabled = W.QCheckBox("Red FP")
        self.red_enabled.setChecked(params.red_enabled)
        self.red_enabled.toggled.connect(self._sync_processing_controls)
        self.red_enabled.toggled.connect(self._mark_dirty)
        self.green_enabled = W.QCheckBox("Green FP")
        self.green_enabled.setChecked(params.green_enabled)
        self.green_enabled.toggled.connect(self._sync_processing_controls)
        self.green_enabled.toggled.connect(self._mark_dirty)
        enable_row.addWidget(self.red_enabled)
        enable_row.addWidget(self.green_enabled)
        enable_row.addStretch(1)
        enable_widget = W.QWidget()
        enable_widget.setLayout(enable_row)
        processing.addRow("Channels", enable_widget)

        self.carrier = spin(params.carrier_hz, .01, 1000000, 3, " Hz")
        self.green_carrier = spin(params.green_carrier_hz, .01, 1000000, 3, " Hz")
        self.lowpass = spin(params.lowpass_hz, .01, 100000, 3, " Hz")
        self.output_rate = spin(params.output_hz, .01, 1000000, 3, " Hz")
        self._demod_rows: list[tuple[W.QWidget, W.QWidget]] = []
        for label_text, control in (("Red carrier", self.carrier), ("Green carrier", self.green_carrier),
                                    ("Low-pass", self.lowpass), ("Output rate", self.output_rate)):
            lbl = W.QLabel(label_text)
            processing.addRow(lbl, control)
            control.valueChanged.connect(self._mark_dirty)
            self._demod_rows.append((lbl, control))

        self.ttl_period_ms = spin(params.ttl_period_ms, 0.2, 10000.0, 3, " ms")
        self.ttl_pulse_ms = spin(params.ttl_pulse_ms, 0.05, 10000.0, 3, " ms")
        self.red_ttl_delay_ms = spin(params.red_ttl_delay_ms, 0.0, 10000.0, 3, " ms")
        self.green_ttl_delay_ms = spin(params.green_ttl_delay_ms, 0.0, 10000.0, 3, " ms")
        self.ttl_skip_ms = spin(params.ttl_skip_ms, 0.0, 1000.0, 3, " ms")
        self.ttl_avg_ms = spin(params.ttl_avg_ms, 0.05, 1000.0, 3, " ms")
        self.ttl_dark_skip_ms = spin(params.ttl_dark_skip_ms, 0.0, 1000.0, 3, " ms")
        self.ttl_dark_avg_ms = spin(params.ttl_dark_avg_ms, 0.0, 1000.0, 3, " ms")
        self.ttl_dark_avg_ms.setSpecialValueText("Full dark")
        self.ttl_dark_avg_ms.setToolTip("Duration of the dark window after Dark skip. Set to 0 (Full dark) to use the entire remaining dark interval.")
        self.ttl_threshold = spin(params.ttl_threshold_v, -100.0, 100.0, 3, " V")
        self.ttl_threshold.setToolTip("Threshold used when an external AI TTL channel (1–256) is selected.")
        self.ttl_subtract_dark = W.QCheckBox("Subtract dark")
        self.ttl_subtract_dark.setChecked(params.ttl_subtract_dark)
        self.ttl_subtract_dark.setToolTip("Subtract per-cycle dark-cycle mean from each LED ON average.")
        self.ttl_subtract_dark.toggled.connect(self._mark_dirty)
        self.read_h5_timing_button = W.QPushButton("Read H5 timing")
        self.read_h5_timing_button.setEnabled(False)
        self.read_h5_timing_button.setToolTip("Populate Period, Pulse width, and Delays from the WaveSurfer H5 StimulusLibrary.")
        self.read_h5_timing_button.clicked.connect(self._apply_h5_interleave_schedule)

        def _pair(left: W.QWidget, right: W.QWidget) -> W.QWidget:
            box = W.QWidget()
            r = W.QHBoxLayout(box)
            r.setContentsMargins(0, 0, 0, 0)
            r.setSpacing(4)
            r.addWidget(left, 1)
            r.addWidget(right, 1)
            return box

        self._ttl_rows: list[tuple[W.QWidget | None, W.QWidget]] = []
        for control in (
            self.ttl_period_ms, self.ttl_pulse_ms, self.red_ttl_delay_ms, self.green_ttl_delay_ms,
            self.ttl_skip_ms, self.ttl_avg_ms, self.ttl_dark_skip_ms, self.ttl_dark_avg_ms, self.ttl_threshold,
        ):
            control.valueChanged.connect(self._mark_dirty)
        for label_text, widget in (
            ("Period / Pulse", _pair(self.ttl_period_ms, self.ttl_pulse_ms)),
            ("Delay (R / G)", _pair(self.red_ttl_delay_ms, self.green_ttl_delay_ms)),
            ("Skip / Avg", _pair(self.ttl_skip_ms, self.ttl_avg_ms)),
            ("Dark (ms)", _pair(self.ttl_dark_skip_ms, self.ttl_dark_avg_ms)),
            ("TTL threshold", self.ttl_threshold),
        ):
            lbl = W.QLabel(label_text)
            processing.addRow(lbl, widget)
            self._ttl_rows.append((lbl, widget))
        ttl_bottom = W.QWidget()
        ttl_bottom_row = W.QHBoxLayout(ttl_bottom)
        ttl_bottom_row.setContentsMargins(0, 0, 0, 0)
        ttl_bottom_row.setSpacing(6)
        ttl_bottom_row.addWidget(self.ttl_subtract_dark, 1)
        ttl_bottom_row.addWidget(self.read_h5_timing_button)
        processing.addRow(ttl_bottom)
        self._ttl_rows.append((None, ttl_bottom))

        self.post_filter_selector = PostFilterSelector(
            filter_type=params.post_filter,
            cutoff_hz=params.post_filter_hz,
            order=params.post_filter_order,
        )
        self.post_filter_selector.changed.connect(self._mark_dirty)
        processing.addRow(self.post_filter_selector)

        self.bleach_detrend_check = W.QCheckBox("Exp bleach detrend (events)")
        self.bleach_detrend_check.setChecked(params.bleach_detrend)
        self.bleach_detrend_check.setToolTip(
            "Fit a whole-sweep double-exponential + offset bleaching curve and detrend FP before Reward, "
            "Tone, and Lick alignment (then uses pre-event mean). Infusion bleaching remains pre-infusion only."
        )
        self.bleach_detrend_check.toggled.connect(self._mark_dirty)
        processing.addRow(self.bleach_detrend_check)

        self.dark_baseline_selector = DarkBaselineSelector(
            enabled=params.dark_baseline_enabled,
            path=params.dark_baseline_path,
            sweep=params.dark_baseline_sweep,
            default_dir=self.root,
        )
        self.dark_baseline_selector.changed.connect(self._mark_dirty)
        processing.addRow(self.dark_baseline_selector)

        self.apply_button = W.QPushButton("Load / Apply parameters")
        self.apply_button.setStyleSheet("background:#147d80;color:white;font-weight:600;padding:8px;")
        self.apply_button.clicked.connect(self.apply)
        processing.addRow(self.apply_button)
        side.addWidget(processing_group)

        channels_group = W.QGroupBox("Channel mapping · one-based positions")
        channels = W.QFormLayout(channels_group)
        self.channel_controls = []
        for label, value in (("Alignment", params.alignment_channel), ("Syringe", params.syringe_channel), ("Red FP", params.fp_channel)):
            control = W.QSpinBox()
            control.setRange(1, 256)
            control.setValue(value)
            control.valueChanged.connect(self._mark_dirty)
            if label == "Red FP":
                control.valueChanged.connect(self._sync_processing_controls)
            self.channel_controls.append(control)
            channels.addRow(label, control)
        self.extra_channels = {}
        self._ttl_channel_rows: list[tuple[W.QWidget, W.QWidget]] = []
        for label, key in (("Green FP", "green_channel"), ("Red TTL", "red_ttl_channel"),
                           ("Green TTL", "green_ttl_channel"), ("Vm", "vm_channel"),
                           ("LFP", "lfp_channel"), ("Piezo", "piezo_channel")):
            control = W.QSpinBox()
            is_ttl_ch = key in ("red_ttl_channel", "green_ttl_channel")
            control.setRange(0 if (key == "piezo_channel" or is_ttl_ch) else 1, 256)
            if key == "piezo_channel":
                control.setSpecialValueText("Harp CSV")
            elif is_ttl_ch:
                control.setSpecialValueText("Same as FP")
                control.setToolTip("Same as FP (0 or equal to FP channel) uses the WaveSurfer AO pulse schedule; set a different AI channel only if TTL is recorded separately.")
            control.setValue(getattr(params, key))
            self.extra_channels[key] = control
            if key == "green_channel" or is_ttl_ch:
                control.valueChanged.connect(self._sync_processing_controls)
            control.valueChanged.connect(self._mark_dirty)
            lbl = W.QLabel(label)
            channels.addRow(lbl, control)
            if is_ttl_ch:
                self._ttl_channel_rows.append((lbl, control))
        self.threshold = spin(params.pulse_threshold_v, -100, 100, 3, " V")
        self.threshold.valueChanged.connect(self._mark_dirty)
        channels.addRow("Pulse threshold", self.threshold)
        self.channel_label = W.QLabel("Channel positions refer to the WaveSurfer header, not NI terminal numbers.")
        self.channel_label.setWordWrap(True)
        channels.addRow(self.channel_label)
        side.addWidget(channels_group)
        self._sync_processing_controls()

        timing_group = W.QGroupBox("3 · Preview synchronization")
        timing = W.QFormLayout(timing_group)
        self.timing_mode = W.QComboBox()
        self.timing_mode.addItems(["Automatic pulse fit", "Manual offset / drift"])
        timing.addRow(self.timing_mode)
        self.offset = spin(0, -86400, 86400, 6, " s")
        self.drift = spin(0, -10000, 10000, 3, " ppm")
        self.offset.setToolTip("WaveSurfer seconds = session seconds × (1 + drift / 1,000,000) + offset")
        timing.addRow("Offset", self.offset)
        timing.addRow("Drift", self.drift)
        self.timing_apply = W.QPushButton("Apply timing")
        self.timing_apply.clicked.connect(self.apply_timing)
        timing.addRow(self.timing_apply)
        self.timing_label = W.QLabel("Timing will be checked after loading.")
        self.timing_label.setWordWrap(True)
        timing.addRow(self.timing_label)
        side.addWidget(timing_group)

        self.raw_check = W.QCheckBox("Show raw modulated FP")
        self.sync_check = W.QCheckBox("Show alignment pulse trace")
        self.raw_check.toggled.connect(self._toggle_optional)
        self.sync_check.toggled.connect(self._toggle_optional)
        side.addWidget(self.raw_check)
        side.addWidget(self.sync_check)
        self.export_button = W.QPushButton("Export CSV + plot + metadata")
        self.export_button.clicked.connect(self.export)
        side.addWidget(self.export_button)
        self.diagnostics = W.QPlainTextEdit()
        self.diagnostics.setReadOnly(True)
        self.diagnostics.setMinimumHeight(140)
        self.diagnostics.setMaximumHeight(220)
        self.diagnostics.setPlaceholderText("Recording and alignment diagnostics")
        side.addWidget(self.diagnostics)
        side.addStretch()

        main = W.QWidget()
        layout = W.QVBoxLayout(main)
        layout.setContentsMargins(4, 0, 0, 0)
        self.recording_title = W.QLabel("Choose a recording, then click Load / Apply parameters")
        self.recording_title.setWordWrap(True)
        self.recording_title.setStyleSheet("color:#23485d;font-weight:600;")
        layout.addWidget(self.recording_title)
        vertical = W.QSplitter(QtCore.Qt.Orientation.Vertical)
        layout.addWidget(vertical, 1)
        videos = W.QWidget()
        vlayout = W.QHBoxLayout(videos)
        vlayout.setContentsMargins(0, 0, 0, 0)
        self.video_panels = {}
        self.frame_labels = {}
        for channel in (0, 1):
            box = W.QWidget()
            column = W.QVBoxLayout(box)
            column.setContentsMargins(0, 0, 0, 0)
            label = W.QLabel(f"Camera {channel}")
            self.frame_labels[channel] = label
            column.addWidget(label)
            panel = VideoPanel(channel)
            self.video_panels[channel] = panel
            column.addWidget(panel, 1)
            vlayout.addWidget(box, 1)
        vertical.addWidget(videos)
        pg.setConfigOptions(antialias=False, foreground="#304b5e")
        install_plot_export_fixes()
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(260)
        self.plot_tabs = W.QTabWidget()
        overview = W.QWidget()
        overview_layout = W.QVBoxLayout(overview)
        visibility = W.QHBoxLayout()
        self.overview_checks = {}
        overview_defaults = load_overview_settings(self.settings_path)
        for key, label in (("red", "Red FP"), ("green", "Green FP"), ("dark", "Dark"),
                           ("syringe", "Syringe"), ("piezo", "Piezo")):
            box = W.QCheckBox(label)
            box.setChecked(overview_defaults[key])
            box.toggled.connect(self._toggle_optional)
            box.toggled.connect(self._save_preferences)
            visibility.addWidget(box)
            self.overview_checks[key] = box
        self.native_toggle = W.QToolButton()
        self.native_toggle.setText("Native channels…")
        self.native_toggle.setCheckable(True)
        visibility.addWidget(self.native_toggle)
        overview_layout.addLayout(visibility)
        overview_scroll = W.QScrollArea()
        self.overview_scroll = overview_scroll
        overview_scroll.setWidgetResizable(True)
        overview_scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        overview_scroll.setWidget(self.graphics)
        overview_layout.addWidget(overview_scroll, 1)
        self.overview_checks["red"].setToolTip("Enable Red FP and apply parameters to load this trace.")
        self.overview_checks["green"].setToolTip("Enable Green FP, choose its channel, and apply parameters to load this trace.")
        self.overview_checks["dark"].setToolTip("Show per-cycle dark-cycle background levels in Interleaved TTL mode.")
        self.plot_tabs.addTab(overview, "Recording overview")
        self.reward_panel = RewardPanel(self.reward_defaults)
        self.reward_panel.requested.connect(self.compute_rewards)
        self.reward_panel.changed.connect(self._reward_changed)
        self.plot_tabs.addTab(self.reward_panel, "Reward average + first lick")
        self.channel_panel = ChannelPanel(self.visible_channels)
        self.channel_panel.selection_changed.connect(self._save_preferences)
        self.channel_panel.seek_requested.connect(self.seek)
        self.plot_tabs.addTab(self.channel_panel, "WaveSurfer channels")
        self.tone_panel = TonePanel(load_tone_settings(self.settings_path))
        self.tone_panel.requested.connect(self.compute_tones)
        self.tone_panel.changed.connect(self._tone_changed)
        self.plot_tabs.addTab(self.tone_panel, "Tone-aligned FP")
        self.lick_panel = LickPanel(load_lick_settings(self.settings_path))
        self.lick_panel.requested.connect(self.compute_rewards)
        self.lick_panel.changed.connect(self._lick_changed)
        self.qc_panel = LickQCPanel()
        self.qc_panel.requested.connect(self._request_qc)
        self.qc_panel.seek_requested.connect(self.seek)
        self.qc_panel.play_requested.connect(self._play_qc)
        self.qc_panel.qc_changed.connect(self._qc_annotation_changed)
        self.qc_panel.qc_flush_requested.connect(self._flush_lick_qc_notes)
        self.lick_workspace = LickWorkspacePanel(self.lick_panel, self.qc_panel)
        self.plot_tabs.currentChanged.connect(self._tab_changed)
        self.plot_tabs.addTab(self.lick_workspace, "Lick-aligned FP && QC")
        self.bleach_panel = InfusionBleachPanel(load_infusion_bleach_settings(self.settings_path))
        self.bleach_panel.requested.connect(self.compute_infusion_bleach)
        self.bleach_panel.changed.connect(self._bleach_changed)
        self.bleach_panel.seek_requested.connect(self.seek)
        self.plot_tabs.addTab(self.bleach_panel, "Infusion bleaching")
        self.gonogo_panel = GoNoGoPanel(load_gonogo_settings(self.settings_path))
        self.gonogo_panel.requested.connect(self.compute_gonogo)
        self.gonogo_panel.changed.connect(self._gonogo_changed)
        self.plot_tabs.addTab(self.gonogo_panel, "Go/NoGo")
        self.multi_infusion_panel = SweepMultiInfusionPanel(load_multi_infusion_settings(self.settings_path))
        self.multi_infusion_panel.requested.connect(self.compute_sweep_multi_infusions)
        self.multi_infusion_panel.changed.connect(self._sweep_multi_infusion_changed)
        self.multi_infusion_panel.display_changed.connect(self._save_preferences)
        self.multi_infusion_panel.seek_requested.connect(self.seek)
        self.plot_tabs.addTab(self.multi_infusion_panel, "Multiple infusions")
        vertical.addWidget(self.plot_tabs)
        vertical.setSizes([250, 530])
        self.plots = {}
        self.cursors = {}
        self.edge_regions = []
        for row_index, key in enumerate(("envelope", "green_envelope", "dark", "syringe", "piezo", "raw", "sync")):
            plot = self.graphics.addPlot(row=row_index, col=0)
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.setMouseEnabled(x=True, y=True)
            if row_index:
                plot.setXLink(self.plots["envelope"])
            plot.setLabel("bottom", "WaveSurfer time", units="s")
            plot.setLabel("left", key.capitalize())
            cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#d14648", width=1), movable=False)
            plot.addItem(cursor, ignoreBounds=True)
            self.plots[key], self.cursors[key] = plot, cursor
            if key in ("envelope", "green_envelope"):
                for _ in range(2):
                    region = pg.LinearRegionItem(values=(0, 0), movable=False, brush=(215, 70, 70, 30), pen=pg.mkPen(None))
                    region.setZValue(-10)
                    plot.addItem(region, ignoreBounds=True)
                    self.edge_regions.append(region)
        self.plots["envelope"].addLegend(offset=(8, 3), colCount=2)
        self.plots["green_envelope"].addLegend(offset=(8, 3), colCount=2)
        self.plots["dark"].addLegend(offset=(8, 3), colCount=2)
        self.curves = {
            "envelope": self.plots["envelope"].plot(pen=pg.mkPen("#2876b7", width=1.2), name="FP envelope"),
            "syringe": self.plots["syringe"].plot(pen="#d17a20", fillLevel=0, brush=(226, 153, 60, 55)),
            "piezo": self.plots["piezo"].plot(pen="#667988"),
            "raw": self.plots["raw"].plot(pen="#8954ac"),
            "sync": self.plots["sync"].plot(pen="#5076ac"),
            "green_envelope": self.plots["green_envelope"].plot(pen="#238d53", name="Green envelope"),
            "green_raw": self.plots["raw"].plot(pen="#238d53"),
            "bleach_red": self.plots["envelope"].plot(
                pen=pg.mkPen("#d97706", width=1.6, style=QtCore.Qt.PenStyle.DashLine), name="Bleach fit"
            ),
            "bleach_green": self.plots["green_envelope"].plot(
                pen=pg.mkPen("#d97706", width=1.6, style=QtCore.Qt.PenStyle.DashLine), name="Bleach fit"
            ),
            "dark_red": self.plots["dark"].plot(pen=pg.mkPen("#2876b7", width=1.1), name="Red dark"),
            "dark_green": self.plots["dark"].plot(pen=pg.mkPen("#238d53", width=1.1), name="Green dark"),
        }
        for curve in self.curves.values():
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
        self.plots["envelope"].sigXRangeChanged.connect(self._update_raw)
        self.plots["green_envelope"].sigXRangeChanged.connect(self._update_raw)
        self.graphics.scene().sigMouseClicked.connect(self._plot_clicked)
        self.overview_native = ChannelPanel(load_overview_native_settings(self.settings_path),
                                            graphics=self.graphics, primary=self.plots["envelope"], row_offset=len(self.plots))
        overview_layout.insertWidget(1, self.overview_native)
        self.overview_native.hide()
        self.native_toggle.toggled.connect(self.overview_native.setVisible)
        self.overview_native.selection_changed.connect(self._toggle_optional)
        self.overview_native.selection_changed.connect(self._save_preferences)
        self.overview_native.seek_requested.connect(self.seek)
        self._toggle_optional()

        controls = W.QHBoxLayout()
        self.play_button = W.QPushButton("▶ Play")
        self.play_button.clicked.connect(self.toggle_play)
        controls.addWidget(self.play_button)
        self.speed_box = W.QComboBox()
        for value in (.1, .25, .5, 1, 2, 4):
            self.speed_box.addItem(f"{value:g}×", value)
        self.speed_box.setCurrentIndex(3)
        self.speed_box.currentIndexChanged.connect(self._speed_changed)
        controls.addWidget(self.speed_box)
        self.slider = W.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000000)
        self.slider.valueChanged.connect(self._slider_seek)
        controls.addWidget(self.slider, 1)
        self.time_spin = spin(0, 0, 86400, 3, " s")
        self.time_spin.valueChanged.connect(self.seek)
        controls.addWidget(self.time_spin)
        self.fit_button = W.QPushButton("Fit traces")
        self.fit_button.clicked.connect(self.fit_traces)
        controls.addWidget(self.fit_button)
        layout.addLayout(controls)
        self.notes_label = W.QLabel("Preview timing uses host timestamps. The red cursor links the plots and both videos.")
        self.notes_label.setWordWrap(True)
        self.notes_label.setStyleSheet("color:#627888;font-size:11px;")
        layout.addWidget(self.notes_label)
        splitter.addWidget(main)
        splitter.setSizes([330, 1040])
        splitter.setStretchFactor(1, 1)

        self.infusion_multi_panel = InfusionMultiPanel(
            params, load_infusion_multi_settings(self.settings_path), default_dir=self.root
        )
        self.infusion_multi_panel.run_requested.connect(self.compute_infusion_multi)
        self.infusion_multi_panel.export_requested.connect(self.export_infusion_multi)
        self.infusion_multi_panel.add_files_requested.connect(self.add_multi_files)
        self.infusion_multi_panel.scan_folder_requested.connect(self.scan_multi_folder)
        self.infusion_multi_panel.load_dataset_requested.connect(self.load_multi_dataset)
        self.infusion_multi_panel.save_dataset_requested.connect(self.save_multi_dataset)
        self.infusion_multi_panel.settings_changed.connect(self._infusion_multi_changed)
        self.mode_stack.addWidget(self.infusion_multi_panel)

        self.gonogo_multi_panel = GoNoGoMultiPanel(
            params, load_gonogo_multi_settings(self.settings_path), default_dir=self.root
        )
        self.gonogo_multi_panel.run_requested.connect(self.compute_gonogo_multi)
        self.gonogo_multi_panel.export_requested.connect(self.export_gonogo_multi)
        self.gonogo_multi_panel.add_files_requested.connect(self.add_gonogo_files)
        self.gonogo_multi_panel.scan_folder_requested.connect(self.scan_gonogo_folder)
        self.gonogo_multi_panel.set_session_requested.connect(self.set_gonogo_session)
        self.gonogo_multi_panel.load_dataset_requested.connect(self.load_gonogo_dataset)
        self.gonogo_multi_panel.save_dataset_requested.connect(self.save_gonogo_dataset)
        self.gonogo_multi_panel.settings_changed.connect(self._gonogo_multi_changed)
        self.mode_stack.addWidget(self.gonogo_multi_panel)

        self.status_label = W.QLabel("Ready")
        self.statusBar().addWidget(self.status_label, 1)
        self.progress_bar = W.QProgressBar()
        self.progress_bar.setMaximumWidth(140)
        self.progress_bar.setRange(0, 0)
        self.statusBar().addPermanentWidget(self.progress_bar)
        self.cancel_button = W.QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel_job)
        self.statusBar().addPermanentWidget(self.cancel_button)

    def _sync_processing_controls(self):
        if (not hasattr(self, "processing_mode") or not hasattr(self, "extra_channels")
                or "green_ttl_channel" not in self.extra_channels):
            return
        is_ttl = self.processing_mode.currentData() == "interleaved_ttl"
        red_on = self.red_enabled.isChecked()
        green_on = self.green_enabled.isChecked()
        for lbl, widget in self._demod_rows:
            if lbl is not None:
                lbl.setVisible(not is_ttl)
            widget.setVisible(not is_ttl)
        for lbl, widget in self._ttl_rows:
            if lbl is not None:
                lbl.setVisible(is_ttl)
            widget.setVisible(is_ttl)
        for lbl, widget in self._ttl_channel_rows:
            lbl.setVisible(is_ttl)
            widget.setVisible(is_ttl)
        self.carrier.setEnabled(red_on)
        self.green_carrier.setEnabled(green_on)
        self.channel_controls[2].setEnabled(red_on)
        self.extra_channels["green_channel"].setEnabled(green_on)
        self.extra_channels["red_ttl_channel"].setEnabled(is_ttl and red_on)
        self.extra_channels["green_ttl_channel"].setEnabled(is_ttl and green_on)
        red_fp_ch = self.channel_controls[2].value()
        green_fp_ch = self.extra_channels["green_channel"].value()
        red_ttl_ch = self.extra_channels["red_ttl_channel"].value()
        green_ttl_ch = self.extra_channels["green_ttl_channel"].value()
        red_sched = uses_ao_schedule(red_fp_ch, red_ttl_ch)
        green_sched = uses_ao_schedule(green_fp_ch, green_ttl_ch)
        ext_ttl = (red_on and not red_sched) or (green_on and not green_sched)
        self.ttl_threshold.setEnabled(is_ttl and ext_ttl)
        sched_mode = (red_on and red_sched) or (green_on and green_sched)
        self.ttl_period_ms.setEnabled(is_ttl and sched_mode)
        self.ttl_pulse_ms.setEnabled(is_ttl and sched_mode)
        self.red_ttl_delay_ms.setEnabled(is_ttl and red_on and red_sched)
        self.green_ttl_delay_ms.setEnabled(is_ttl and green_on and green_sched)
        rec = self.recording_box.currentData() if hasattr(self, "recording_box") else None
        self.read_h5_timing_button.setEnabled(is_ttl and rec is not None and bool(rec.interleave_schedule))

    def _apply_h5_interleave_schedule(self):
        rec = self.recording_box.currentData()
        sched = rec.interleave_schedule if rec is not None else None
        if not sched:
            return
        g = sched.get("green")
        r = sched.get("red")
        primary = g or r
        if primary is not None:
            self.ttl_period_ms.setValue(primary["period_ms"])
            self.ttl_pulse_ms.setValue(primary["pulse_ms"])
        if g is not None:
            self.green_ttl_delay_ms.setValue(g["delay_ms"])
        if r is not None:
            self.red_ttl_delay_ms.setValue(r["delay_ms"])
        self.status_label.setText(f"Loaded AO timing from H5 ({sched.get('map_name', 'StimulusLibrary')}). Click Load / Apply.")

    def params(self):
        return Parameters(
            self.carrier.value(),
            self.lowpass.value(),
            self.output_rate.value(),
            *(c.value() for c in self.channel_controls),
            self.threshold.value(),
            green_carrier_hz=self.green_carrier.value(),
            green_enabled=self.green_enabled.isChecked(),
            red_enabled=self.red_enabled.isChecked(),
            processing_mode=self.processing_mode.currentData() or "demodulation",
            ttl_period_ms=self.ttl_period_ms.value(),
            ttl_pulse_ms=self.ttl_pulse_ms.value(),
            green_ttl_delay_ms=self.green_ttl_delay_ms.value(),
            red_ttl_delay_ms=self.red_ttl_delay_ms.value(),
            ttl_threshold_v=self.ttl_threshold.value(),
            ttl_skip_ms=self.ttl_skip_ms.value(),
            ttl_avg_ms=self.ttl_avg_ms.value(),
            ttl_dark_skip_ms=self.ttl_dark_skip_ms.value(),
            ttl_dark_avg_ms=self.ttl_dark_avg_ms.value(),
            ttl_subtract_dark=self.ttl_subtract_dark.isChecked(),
            bleach_detrend=self.bleach_detrend_check.isChecked(),
            dark_baseline_enabled=self.dark_baseline_selector.is_enabled(),
            dark_baseline_path=self.dark_baseline_selector.file_path(),
            dark_baseline_sweep=self.dark_baseline_selector.sweep_name(),
            post_filter=self.post_filter_selector.filter_type(),
            post_filter_hz=self.post_filter_selector.cutoff_hz(),
            post_filter_order=self.post_filter_selector.order(),
            **{key: control.value() for key, control in self.extra_channels.items()},
        )

    def set_mode(self, mode: str):
        if mode not in ("preview", "infusion", "gonogo"):
            raise ValueError(f"Unknown viewer mode: {mode}")
        if self.job is not None:
            return
        if mode != "preview":
            self.pause()
        self.mode_stack.setCurrentIndex({"preview": 0, "infusion": 1, "gonogo": 2}[mode])
        with (QtCore.QSignalBlocker(self.preview_mode_button),
              QtCore.QSignalBlocker(self.infusion_mode_button),
              QtCore.QSignalBlocker(self.gonogo_mode_button)):
            self.preview_mode_button.setChecked(mode == "preview")
            self.infusion_mode_button.setChecked(mode == "infusion")
            self.gonogo_mode_button.setChecked(mode == "gonogo")
        if mode == "infusion":
            self.setWindowTitle("FP Viewer · infusion multi-comparison")
            self.subtitle.setText("FP-only multi-drug & multi-mouse comparison · aligned to infusion onset")
        elif mode == "gonogo":
            self.setWindowTitle("FP Viewer · Go/NoGo multi-comparison")
            self.subtitle.setText("Multi-session & multi-mouse Go/NoGo comparison · Hit, Miss, FA, CR & voluntary licking")
        else:
            self.setWindowTitle("FP Viewer · recording preview")
            self.subtitle.setText("Offline recording preview · WaveSurfer + TwoCamera")

    def _set_busy(self, busy):
        self.preview_mode_button.setEnabled(not busy)
        self.infusion_mode_button.setEnabled(not busy)
        self.gonogo_mode_button.setEnabled(not busy)
        self.infusion_multi_panel.set_busy(busy)
        self.gonogo_multi_panel.set_busy(busy)
        self.sidebar.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        self.cancel_button.setEnabled(busy)
        available = self.preview is not None
        self.export_button.setEnabled(available and not busy and not self.dirty)
        self.timing_apply.setEnabled(available and not busy)
        self.play_button.setEnabled(available and not busy)
        self.slider.setEnabled(available and not busy)
        self.time_spin.setEnabled(available and not busy)
        self.apply_button.setEnabled(self.recording_box.currentData() is not None and not busy)
        self.reward_panel.controls.setEnabled(available and not busy and not self.dirty)
        self.lick_panel.controls.setEnabled(available and not busy and not self.dirty)
        self.bleach_panel.controls.setEnabled(available and not busy and not self.dirty)
        self.tone_panel.controls.setEnabled(available and not busy and not self.dirty)
        self.gonogo_panel.controls.setEnabled(available and not busy and not self.dirty)
        self.multi_infusion_panel.controls.setEnabled(available and not busy and not self.dirty)
        self.channel_panel.selector.setEnabled(available and not busy)
        self.overview_native.selector.setEnabled(available and not busy)
        self.qc_panel.controls.setEnabled(available and not busy and not self.dirty and self.qc_panel.reward is not None)

    def _job(self, function, success, on_cancel=None, on_error=None):
        if self.job is not None:
            return
        self.pause()
        self._set_busy(True)
        job = Job(function, self)
        self.job = job
        job.progress.connect(self.status_label.setText)
        job.failed.connect(self._error)
        if on_error is not None:
            job.failed.connect(on_error)
        job.cancelled.connect(on_cancel or (lambda: self.status_label.setText("Cancelled. Previous preview is unchanged.")))
        job.succeeded.connect(success)
        job.finished.connect(lambda: self._job_finished(job))
        job.start()

    def _job_finished(self, job):
        if self.job is job:
            self.job = None
            self._set_busy(False)
        job.deleteLater()
        if self._reward_pending and self.preview and not self._closing:
            self.compute_rewards()
        if self._tone_pending and self.job is None:
            self.compute_tones()
        if self._gonogo_pending and self.job is None:
            self.compute_gonogo()
        if self._sweep_multi_infusion_pending and self.job is None:
            self.compute_sweep_multi_infusions()
        if self._qc_pending and self.preview and not self._closing and self.job is None:
            self._request_qc()

    def cancel_job(self):
        if self.job:
            self.job.requestInterruption()
            self.status_label.setText("Cancelling after the current processing step…")

    def _error(self, message):
        self.status_label.setText(f"Error: {message}")
        self.diagnostics.appendPlainText(f"ERROR: {message}")

    def scan(self):
        if self.job:
            return
        self.root_label.setText(str(self.root))
        self._job(lambda cancel, progress: discover(self.root, cancel, progress), self._discovered)

    def _discovered(self, discovery):
        self.discovery = discovery
        self._updating = True
        self.recording_box.clear()
        self.recording_box.addItem("Choose a recording…", None)
        for recording in discovery.recordings:
            self.recording_box.addItem(recording.path.name, recording)
            self.recording_box.setItemData(self.recording_box.count() - 1, str(recording.path), QtCore.Qt.ItemDataRole.ToolTipRole)
        self.session_box.clear()
        self.session_box.addItem("None — FP only", None)
        for session in discovery.sessions:
            self.session_box.addItem(session.path.name, session.path)
            self.session_box.setItemData(self.session_box.count() - 1, str(session.path), QtCore.Qt.ItemDataRole.ToolTipRole)
        self.sweep_box.clear()
        self._updating = False
        self._clear_preview()
        self.diagnostics.setPlainText("\n".join(discovery.warnings))
        self.status_label.setText(f"Found {len(discovery.recordings)} H5 recording(s) and {len(discovery.sessions)} session folder(s). Choose a recording.")
        try:
            self._save_preferences()
        except OSError as exc:
            self.diagnostics.appendPlainText(f"Preferences could not be saved: {exc}")
        if self.root.is_file() and discovery.recordings:
            self.recording_box.setCurrentIndex(1)

    def _recording_changed(self):
        if self._updating:
            return
        self._updating = True
        self.sweep_box.clear()
        recording = self.recording_box.currentData()
        if recording:
            for sweep in recording.sweeps:
                self.sweep_box.addItem(f"{sweep.name} · {sweep.samples / recording.fs:.2f} s", sweep.name)
            matches = pairing_candidates(recording, self.discovery.sessions)
            index = self.session_box.findData(matches[0].path) if len(matches) == 1 else 0
            self.session_box.setCurrentIndex(max(0, index))
            self.pair_label.setText("Unique time-overlap candidate; pulse fit will verify timing." if len(matches) == 1 else
                                   "Multiple overlapping sessions: choose the folder manually." if matches else
                                   "No unique time match. Choose a session folder, or use FP only.")
            ch_lines = [f"{i+1}: {name} [{recording.units[i]}]" + (" (inactive)" if i not in recording.active else "") for i, name in enumerate(recording.names)]
            if recording.interleave_schedule:
                sched = recording.interleave_schedule
                parts = []
                for key, lbl in (("green", "G"), ("red", "R")):
                    if key in sched:
                        s = sched[key]
                        parts.append(f"{lbl} {1000.0/s['period_ms']:g} Hz/{s['pulse_ms']:g} ms @{s['delay_ms']:g} ms")
                if parts:
                    ch_lines.append("AO: " + " · ".join(parts))
            self.channel_label.setText("\n".join(ch_lines))
        self._sync_processing_controls()
        self._updating = False
        self._selection_changed()

    def _selection_changed(self):
        if self._updating:
            return
        self._clear_preview()
        self._set_busy(False)
        session = self.session_box.currentData()
        self.session_box.setToolTip(str(session) if session else "No session selected")

    def _clear_preview(self):
        self.pause()
        self._flush_lick_qc_notes()
        self._stop_decoder()
        self.preview = None
        self.reward_result = None
        self._base_reward_result = None
        self._lick_qc_annotations = {}
        self._qc_save_dirty = False
        self._reward_pending = False
        source = self.reward_panel.source
        if source.currentData() == "none":
            with QtCore.QSignalBlocker(source):
                source.setCurrentIndex(source.findData(self._reward_source_preference))
        self.reward_panel.clear()
        self.reward_panel.set_sweep_bleach_active(False)
        self.dark_baseline_selector.set_result_info(None)
        self._clear_licks()
        self._clear_infusion_bleach()
        self._clear_tones()
        self.tone_panel.set_sweep_bleach_active(False)
        self._clear_gonogo()
        self.gonogo_panel.set_sweep_bleach_active(False)
        self._clear_sweep_multi_infusions()
        self.multi_infusion_panel.set_sweep_bleach_active(False)
        self.channel_panel.set_recording()
        self.overview_native.set_recording()
        for curve in self.curves.values():
            curve.setData([], [])
        for region in self.edge_regions:
            region.setRegion((0, 0))
        for panel in self.video_panels.values():
            panel.show_message("Load the selected recording")
        self.recording_title.setText("Choose a recording, then click Load / Apply parameters")
        self.timing_label.setText("Timing will be checked after loading.")
        self.timing_mode.setCurrentIndex(0)
        self.dirty = False

    def browse_root(self):
        folder = W.QFileDialog.getExistingDirectory(self, "Choose data folder", str(self.root if self.root.is_dir() else self.root.parent))
        if folder:
            self.root = Path(folder)
            self._sync_dark_default_dirs()
            self.scan()

    def browse_h5(self):
        file, _ = W.QFileDialog.getOpenFileName(self, "Choose WaveSurfer recording", str(self.root), "WaveSurfer (*.h5)")
        if file:
            self.root = Path(file)
            self._sync_dark_default_dirs()
            self.scan()

    def _sync_dark_default_dirs(self):
        base_dir = self.root if self.root.is_dir() else self.root.parent
        self.dark_baseline_selector.set_default_dir(base_dir)
        self.infusion_multi_panel.dark_baseline_selector.set_default_dir(base_dir)
        self.gonogo_multi_panel.dark_baseline_selector.set_default_dir(base_dir)

    def browse_session(self):
        folder = W.QFileDialog.getExistingDirectory(self, "Choose TwoCamera session folder", str(self.root if self.root.is_dir() else self.root.parent))
        if folder:
            path = Path(folder).resolve()
            index = self.session_box.findData(path)
            if index < 0:
                self.discovery.sessions.append(inspect_session(path))
                self.session_box.addItem(path.name, path)
                index = self.session_box.count() - 1
            self.session_box.setCurrentIndex(index)

    def _mark_dirty(self):
        if self._updating:
            return
        if self.preview:
            self.pause()
            self.dirty = True
            self._reward_changed()
            self._clear_infusion_bleach("Apply FP parameters before fitting the bleaching curve.")
            self.bleach_panel.controls.setEnabled(False)
            self._clear_tones("Apply FP parameters before updating tone analysis.")
            self.tone_panel.controls.setEnabled(False)
            self._clear_gonogo("Apply FP parameters before updating Go/NoGo analysis.")
            self.gonogo_panel.controls.setEnabled(False)
            self._clear_sweep_multi_infusions("Apply FP parameters before updating multiple infusion analysis.")
            self.multi_infusion_panel.controls.setEnabled(False)
            self.export_button.setEnabled(False)
            self.status_label.setText("Parameters changed. Click Load / Apply to update the displayed preview.")

    def apply(self):
        recording = self.recording_box.currentData()
        if recording is None or self.job:
            return
        try:
            params = self.params()
            params.validate(recording.fs)
        except ValueError as exc:
            self._error(str(exc))
            return
        sweep, folder = self.sweep_box.currentData(), self.session_box.currentData()
        self._job(lambda cancel, progress: self.pipeline.run(recording, sweep, folder, params, cancel, progress), self._loaded)

    @staticmethod
    def _event_trace(intervals, duration):
        x, y = [0.], [0.]
        for start, end in intervals:
            x.extend([start, start, end, end])
            y.extend([0, 1, 1, 0])
        x.append(duration)
        y.append(0)
        return np.asarray(x), np.asarray(y)

    def _build_ttl_overlays(self, preview: Preview) -> dict[int, TTLChannelOverlay]:
        params = preview.params
        if params.processing_mode != "interleaved_ttl":
            return {}
        overlays: dict[int, TTLChannelOverlay] = {}
        specs = (
            ("red", preview.processed, params.fp_channel, params.red_ttl_channel),
            ("green", preview.green_processed, params.green_channel, params.green_ttl_channel),
        )
        for color, proc, fp_ch, ttl_ch in specs:
            if proc is None or proc.ttl_info is None or proc.on_windows_s is None or proc.dark_windows_s is None:
                continue
            ti = proc.ttl_info
            overlays[fp_ch] = TTLChannelOverlay(
                color=color,
                on_windows_s=proc.on_windows_s,
                dark_windows_s=proc.dark_windows_s,
                raw_on=proc.raw_on,
                dark_mean=proc.dark_mean,
                period_ms=ti.period_ms,
                skip_ms=ti.skip_ms,
                avg_ms=ti.avg_ms,
                dark_skip_ms=ti.dark_skip_ms,
                dark_avg_ms=ti.dark_avg_ms,
                is_fp_channel=True,
            )
            if not uses_ao_schedule(fp_ch, ttl_ch):
                overlays[ttl_ch] = TTLChannelOverlay(
                    color=color,
                    on_windows_s=proc.on_windows_s,
                    dark_windows_s=proc.dark_windows_s,
                    raw_on=None,
                    dark_mean=None,
                    period_ms=ti.period_ms,
                    skip_ms=ti.skip_ms,
                    avg_ms=ti.avg_ms,
                    dark_skip_ms=ti.dark_skip_ms,
                    dark_avg_ms=ti.dark_avg_ms,
                    is_fp_channel=False,
                )
        return overlays

    def _loaded(self, preview: Preview):
        self.preview = preview
        self.dirty = False
        self._lick_qc_annotations = load_lick_qc_notes(
            preview.raw.recording.path, preview.raw.sweep.name, self.settings_path
        )
        self._qc_save_dirty = False
        self._clear_infusion_bleach("Click Fit bleaching curve to fit the baseline for this sweep.")
        raw = preview.raw
        primary = preview.primary_processed()
        red = preview.processed
        green = preview.green_processed
        self.recording_title.setText(f"{raw.recording.path.name}  ·  {raw.sweep.name}  ·  {raw.duration:.2f} s  ·  {raw.recording.fs:g} → {primary.output_hz:g} Hz")
        self.recording_title.setToolTip(str(raw.recording.path))
        self.curves["envelope"].setData(red.time_s if red is not None else [], red.envelope if red is not None else [])
        self.plots["envelope"].setLabel("left", "Red FP", units=raw.channel_unit("red"))
        self.curves["green_envelope"].setData(green.time_s if green is not None else [],
                                              green.envelope if green is not None else [])
        self.plots["green_envelope"].setLabel("left", "Green FP", units=raw.channel_unit("green"))
        self.curves["dark_red"].setData(
            red.time_s if (red is not None and red.dark_mean is not None) else [],
            red.dark_mean if (red is not None and red.dark_mean is not None) else [],
        )
        self.curves["dark_green"].setData(
            green.time_s if (green is not None and green.dark_mean is not None) else [],
            green.dark_mean if (green is not None and green.dark_mean is not None) else [],
        )
        self.curves["bleach_red"].setData(
            red.time_s if (red is not None and red.sweep_bleach is not None) else [],
            red.sweep_bleach.bleach_curve if (red is not None and red.sweep_bleach is not None) else [],
        )
        self.curves["bleach_green"].setData(
            green.time_s if (green is not None and green.sweep_bleach is not None) else [],
            green.sweep_bleach.bleach_curve if (green is not None and green.sweep_bleach is not None) else [],
        )
        bleach_active = bool(
            (red is not None and red.sweep_bleach is not None)
            or (green is not None and green.sweep_bleach is not None)
        )
        self.reward_panel.set_sweep_bleach_active(bleach_active)
        self.tone_panel.set_sweep_bleach_active(bleach_active)
        self.gonogo_panel.set_sweep_bleach_active(bleach_active)
        self.multi_infusion_panel.set_sweep_bleach_active(bleach_active)
        self.plots["dark"].setLabel("left", "Dark bg", units=raw.unit)

        if red is None and green is not None:
            for combo in (self.reward_panel.fp_color, self.tone_panel.color, self.bleach_panel.color,
                          self.gonogo_panel.color, self.multi_infusion_panel.color):
                if combo.currentData() == "red":
                    with QtCore.QSignalBlocker(combo):
                        combo.setCurrentIndex(max(0, combo.findData("green")))
        elif green is None and red is not None:
            for combo in (self.reward_panel.fp_color, self.tone_panel.color, self.bleach_panel.color,
                          self.gonogo_panel.color, self.multi_infusion_panel.color):
                if combo.currentData() == "green":
                    with QtCore.QSignalBlocker(combo):
                        combo.setCurrentIndex(max(0, combo.findData("red")))
        if len(raw.syringe_intervals) > 0:
            self._clear_sweep_multi_infusions("Calculating multiple infusion responses…")
            self._sweep_multi_infusion_pending = True
        else:
            self._clear_sweep_multi_infusions("No syringe pump pulses detected in this sweep.")

        self._toggle_optional()
        self.plots["raw"].setLabel("left", "Raw FP", units=raw.unit)
        self.plots["syringe"].setLabel("left", "Syringe")
        self.plots["piezo"].setLabel("left", "Piezo", units="V")
        self.plots["sync"].setLabel("left", "Alignment", units="high")
        self.curves["syringe"].setData(*self._event_trace(raw.syringe_intervals, raw.duration))
        self.curves["sync"].setData(*self._event_trace(raw.alignment_intervals, raw.duration))
        self.plots["syringe"].setYRange(-.1, 1.2, padding=0)
        self.plots["sync"].setYRange(-.1, 1.2, padding=0)
        for index, region in enumerate(self.edge_regions):
            proc = red if index < 2 else green
            if proc is not None and proc.edge_margin_s > 0:
                region.setRegion((0, proc.edge_margin_s) if index % 2 == 0 else
                                 (max(0, raw.duration - proc.edge_margin_s), raw.duration))
            else:
                region.setRegion((0, 0))
        self.time_spin.setMaximum(raw.duration)
        self._automatic_alignment = preview.alignment
        if preview.alignment.usable and self.timing_mode.currentIndex() == 0:
            self.offset.setValue(preview.alignment.offset_s)
            self.drift.setValue((preview.alignment.scale - 1) * 1e6)
        self.apply_timing()
        self._sync_overview_geometry()
        self.fit_traces()
        self.channel_panel.set_recording(raw.recording, raw.sweep,
                                         {preview.params.vm_channel: "Vm", preview.params.lfp_channel: "LFP"},
                                         ttl_overlays=self._build_ttl_overlays(preview))
        self.overview_native.set_recording(raw.recording, raw.sweep,
                                          {preview.params.vm_channel: "Vm", preview.params.lfp_channel: "LFP"})
        self._toggle_optional()
        self.fit_traces()
        QtCore.QTimer.singleShot(0, self, self.fit_traces)
        initial = 0.
        if preview.alignment.usable and preview.session.cameras:
            initial = max(float(preview.alignment.to_ws(c.host_times[0])) for c in preview.session.cameras)
        self.seek(initial)
        dark_infos = [
            proc.dark_baseline
            for proc in (preview.processed, preview.green_processed)
            if proc is not None and proc.dark_baseline is not None
        ]
        self.dark_baseline_selector.set_result_info(dark_infos)
        dark_note = (
            " Dark env baseline subtracted ("
            + ", ".join(f"{d.fp_color} {d.short_summary()}" for d in dark_infos)
            + ")."
            if dark_infos else ""
        )
        bleach_note = " Whole-sweep exp bleach detrending active for events." if bleach_active else ""
        if preview.params.processing_mode == "interleaved_ttl":
            sub_note = "dark-subtracted" if preview.params.ttl_subtract_dark else "dark background unsubtracted"
            self.notes_label.setText(
                f"Interleaved TTL FP (skip {preview.params.ttl_skip_ms:g} ms, avg {preview.params.ttl_avg_ms:g} ms, {sub_note})."
                f"{dark_note}{bleach_note} Timing is a preview estimate."
            )
        else:
            self.notes_label.setText(
                f"Demodulated FP. Shaded {primary.edge_margin_s:g} s filter edges are excluded from the default Y fit and event analysis."
                f"{dark_note}{bleach_note} Timing is a preview estimate."
            )
        try:
            self._save_preferences()
        except OSError as exc:
            self.diagnostics.appendPlainText(f"Preferences could not be saved: {exc}")
        self.status_label.setText("Preview ready. Change parameters and click Apply, or play / seek through the recording.")

    def apply_timing(self):
        if not self.preview:
            return
        self.pause()
        try:
            alignment = self._automatic_alignment if self.timing_mode.currentIndex() == 0 else manual_alignment(self.offset.value(), self.drift.value())
        except ValueError as exc:
            self._error(str(exc))
            return
        self.preview.alignment = alignment
        if alignment.usable:
            quality = f"; RMS {alignment.rms_ms:.3f} ms, max {alignment.max_ms:.3f} ms" if alignment.rms_ms is not None else ""
            self.timing_label.setText(f"{alignment.status.capitalize()}: offset {alignment.offset_s:.6f} s, drift {(alignment.scale-1)*1e6:.2f} ppm{quality}.")
        else:
            self.timing_label.setText("Unresolved — videos and Harp timing are unavailable. Native WaveSurfer piezo remains usable.\n" + alignment.reason)
        self._stop_decoder()
        session = self.preview.session
        for channel, panel in self.video_panels.items():
            panel.show_message("No video for this camera" if alignment.usable else "Timing unresolved")
            self.frame_labels[channel].setText(f"Camera {channel}")
        times, volts = piezo_samples(self.preview.raw, session, alignment)
        if len(times):
            # Native WaveSurfer timing is contiguous by construction; do not scan
            # millions of native timestamps for Harp gaps on the GUI thread.
            native = self.preview.raw.piezo_voltage is not None
            values = volts if native else volts.copy()
            if not native and len(times) > 1:
                gaps = np.flatnonzero(np.diff(times) > max(.01, 5 * np.median(np.diff(times))))
                values[gaps] = np.nan
            self.curves["piezo"].setData(times, values, connect="finite")
        else:
            self.curves["piezo"].setData([], [])
        if alignment.usable and session.cameras:
            decoder = VideoDecoder(session.cameras, alignment, self)
            self.decoder = decoder
            decoder.frames.connect(lambda token, frames: self._frames(decoder, token, frames))
            decoder.diagnostic.connect(self.diagnostics.appendPlainText)
            decoder.start()
        raw = self.preview.raw
        mode_text = "Interleaved TTL" if self.preview.params.processing_mode == "interleaved_ttl" else "Demodulated"
        lines = [f"H5: {raw.recording.path}", f"Session: {session.path or 'none'}",
                 f"Alignment rises: {len(raw.alignment_rises)} | Syringe events: {len(raw.syringe_intervals)}",
                 f"Alignment: {alignment.reason}",
                 f"{mode_text} FP units: {raw.unit}"]
        for color_label, proc in (("Red", self.preview.processed), ("Green", self.preview.green_processed)):
            if proc is not None and proc.ttl_info is not None:
                ti = proc.ttl_info
                rate_str = f"{ti.median_pulse_rate_hz:.3g} Hz" if np.isfinite(ti.median_pulse_rate_hz) else "n/a"
                duty_str = f"{ti.median_duty_cycle_pct:.1f}%" if np.isfinite(ti.median_duty_cycle_pct) else "n/a"
                dark_str = (
                    f"mean {ti.dark_mean:.5g}, cycle SD {ti.dark_cycle_sd:.4g}, sample SD {ti.dark_sample_sd:.4g}"
                    if np.isfinite(ti.dark_mean) else "unavailable"
                )
                src_text = (
                    f"AO schedule delay {ti.delay_ms:g} ms"
                    if ti.timing_source == "ao_schedule"
                    else f"TTL ch {ti.ttl_channel}"
                )
                lines.append(
                    f"{color_label} ({src_text}): {ti.pulse_count} pulses ({rate_str}, "
                    f"width {ti.median_pulse_width_ms:.3g} ms, duty {duty_str}) | "
                    f"Dark bg ({'subtracted' if ti.dark_subtracted else 'unsubtracted'}): {dark_str}"
                )
                lines.extend(ti.warnings)
        for color_label, proc in (("Red", self.preview.processed), ("Green", self.preview.green_processed)):
            if proc is not None and proc.dark_baseline is not None:
                db = proc.dark_baseline
                lines.append(
                    f"{color_label} dark env baseline: {db.short_summary()} "
                    f"({Path(db.source_h5).name} · {db.sweep_name}, ch {db.fp_channel}, {db.sample_count:,} samples)"
                )
                lines.extend(db.warnings)
        for color_label, proc in (("Red", self.preview.processed), ("Green", self.preview.green_processed)):
            if proc is not None and proc.post_filter is not None:
                pf = proc.post_filter
                lines.append(
                    f"{color_label} post-filter: {pf.short_summary()} "
                    f"(fs={pf.sample_rate_hz:g} Hz, edge {pf.edge_margin_s:.3g} s)"
                )
                lines.extend(pf.warnings)
        for color_label, proc in (("Red", self.preview.processed), ("Green", self.preview.green_processed)):
            if proc is not None and proc.sweep_bleach is not None:
                sb = proc.sweep_bleach
                fp = sb.fit_params
                r2_str = f"{sb.fit_r2:.4f}" if np.isfinite(sb.fit_r2) else "n/a"
                if fp["A1"] <= 0.0 and fp["A2"] <= 0.0:
                    fit_desc = f"flat baseline C={fp['C']:.4g}"
                elif fp["A2"] <= 0.0:
                    fit_desc = f"A={fp['A1']:.4g}, τ={fp['tau1_s']:.2f} s, C={fp['C']:.4g}"
                else:
                    fit_desc = (
                        f"A1={fp['A1']:.4g}, τ1={fp['tau1_s']:.2f} s, "
                        f"A2={fp['A2']:.4g}, τ2={fp['tau2_s']:.2f} s, C={fp['C']:.4g}"
                    )
                lines.append(f"{color_label} sweep bleach fit ({fit_desc}; R²={r2_str}, RMSE={sb.fit_rmse:.4g})")
        lines.extend(raw.warnings + session.warnings)
        self.diagnostics.setPlainText("\n\n".join(lines))
        self.seek(self.current_time)
        self.reward_result = None
        self.reward_panel.clear("Updating reward analysis for the applied timing…")
        self._clear_licks("Updating lick analysis for the applied timing…")
        self._clear_tones("No sound ID 10 or 11 trials in the selected TwoCamera folder.")
        supported_ids = {sid for sid, _, _ in TONE_GROUPS}
        self._tone_pending = any(trial.sound_id in supported_ids for trial in session.sound_trials)
        if self._tone_pending:
            self.tone_panel.clear("Updating tone analysis for the applied timing…")
        self._clear_gonogo("No Go/NoGo trials in the selected session folder.")
        self._gonogo_pending = bool(session.gonogo_trials)
        if self._gonogo_pending:
            self.gonogo_panel.clear("Updating Go/NoGo analysis for the applied timing…")
        self._reward_pending = True
        if self.job is None:
            self.compute_rewards()

    def _save_preferences(self):
        try:
            params = self.preview.params if self.preview else self.params()
            reward = replace(self.reward_panel.parameters(), source=self._reward_source_preference)
            save_settings(params, self.root, self.settings_path,
                          reward=reward, channels=self.channel_panel.selected, lick=self.lick_panel.parameters(),
                          overview={key: box.isChecked() for key, box in self.overview_checks.items()},
                          overview_native=self.overview_native.selected,
                          tone=self.tone_panel.parameters(), infusion_bleach=self.bleach_panel.parameters(),
                          infusion_multi=self.infusion_multi_panel.parameters(),
                          gonogo=self.gonogo_panel.parameters(),
                          gonogo_multi=self.gonogo_multi_panel.parameters(),
                          multi_infusion=self.multi_infusion_panel.parameters())
        except (OSError, ValueError) as exc:
            if hasattr(self, "diagnostics"):
                self.diagnostics.appendPlainText(f"Preferences could not be saved: {exc}")

    def _reward_changed(self):
        source = self.reward_panel.source.currentData()
        if source != "none":
            self._reward_source_preference = source
        self.reward_result = None
        self._base_reward_result = None
        self._reward_pending = False
        self.reward_panel.clear("Reward settings changed. Click Update reward analysis after applying any FP parameter changes.")
        self._clear_licks("Reward settings changed. Update the analysis after applying any FP parameter changes.")
        enabled = self.preview is not None and not self.dirty and self.job is None
        self.reward_panel.controls.setEnabled(enabled)
        self.lick_panel.controls.setEnabled(enabled)

    def _clear_licks(self, message=None):
        self._analysis_revision += 1
        self._qc_revision += 1
        self._qc_pending = False
        self.qc_panel.clear(message or "Update lick analysis to inspect events.")
        self.lick_result = None
        self._base_lick_result = None
        if message is None:
            self.lick_panel.clear()
        else:
            self.lick_panel.clear(message)

    def _lick_changed(self):
        self._clear_licks("Lick settings changed. Click Update lick analysis.")

    def compute_rewards(self):
        if self.preview is None or self.dirty or self.job is not None or self._closing:
            return
        self._reward_pending = False
        try:
            params = self.reward_panel.parameters()
        except ValueError as exc:
            self._error(str(exc))
            return
        preview = self.preview
        alignment = preview.alignment
        lick_params = self.lick_panel.parameters()
        current_reward = self._base_reward_result
        if current_reward is None:
            self.reward_panel.clear("Calculating reward-aligned FP and first-lick latencies…")
        self._clear_licks("Calculating lick-aligned FP…")
        revision = self._analysis_revision

        def calculate(cancel, progress):
            processed = preview.green_processed if params.fp_color == "green" else preview.processed
            if processed is None:
                color_label = "Green FP" if params.fp_color == "green" else "Red FP"
                raise ValueError(f"Enable {color_label} and Load / Apply parameters before selecting {params.fp_color} for analysis.")
            inputs = (preview.raw, preview.session, processed, alignment)
            reward = current_reward or analyze_rewards(*inputs, params, cancel, progress)
            try:
                lick = analyze_licks(*inputs, reward, lick_params, cancel, progress)
            except ValueError as exc:
                return reward, None, str(exc)
            return reward, lick, ""

        def cancelled():
            self.status_label.setText("Analysis cancelled.")
            if revision == self._analysis_revision:
                self.lick_panel.clear("Lick analysis cancelled. Click Update lick analysis to retry.")
                if current_reward is None:
                    self.reward_panel.clear("Reward analysis cancelled. Click Update reward analysis to retry.")

        self._job(calculate, lambda results: self._analyses_loaded(revision, *results), cancelled)

    def _analyses_loaded(self, revision, result, lick, message):
        if revision != self._analysis_revision:
            return
        reward_reused = self.reward_result is not None and result is self._base_reward_result
        self._base_reward_result = result
        self._base_lick_result = lick
        if not reward_reused:
            self.reward_result = apply_reward_qc(result, self._lick_qc_annotations)
            self.reward_panel.display(self.reward_result)
        self.lick_result = apply_lick_qc(lick, self._lick_qc_annotations) if lick is not None else None
        if self.lick_result is None:
            self.lick_panel.clear(message)
        else:
            self.lick_panel.display(self.lick_result)
        self.qc_panel.set_results(self.reward_result, self.lick_result, self.preview.raw.duration, self._lick_qc_annotations)
        self._save_preferences()
        self.status_label.setText(f"Preview ready · reward FP: {len(self.reward_result.display.numbers)}/{len(self.reward_result.trials)} trials · "
                                  f"first licks: {int(np.sum(self.reward_result.lick_counts))}. {self.reward_result.message}")

    def _qc_annotation_changed(self, key: str, edit: LickQCEdit):
        prev = self._lick_qc_annotations.get(key, LickQCEdit())
        norm = edit.normalized()
        flags_changed = (norm.exclude_lick != prev.exclude_lick) or (norm.exclude_reward != prev.exclude_reward)
        if norm.is_empty():
            self._lick_qc_annotations.pop(key, None)
        else:
            self._lick_qc_annotations[key] = norm
        if self._base_reward_result is not None:
            self.reward_result = apply_reward_qc(self._base_reward_result, self._lick_qc_annotations)
            self.reward_panel.display(self.reward_result)
        if self._base_lick_result is not None:
            self.lick_result = apply_lick_qc(self._base_lick_result, self._lick_qc_annotations)
            self.lick_panel.display(self.lick_result)
        self.qc_panel.refresh_qc(self.reward_result, self.lick_result, self._lick_qc_annotations)
        self._qc_save_dirty = True
        if flags_changed:
            self._flush_lick_qc_notes()
        else:
            self._qc_save_timer.start()

    def _flush_lick_qc_notes(self):
        self._qc_save_timer.stop()
        if not self._qc_save_dirty or self.preview is None:
            return
        try:
            save_lick_qc_notes(
                self.preview.raw.recording.path,
                self.preview.raw.sweep.name,
                self._lick_qc_annotations,
                self.settings_path,
            )
            self._qc_save_dirty = False
        except OSError as exc:
            self.diagnostics.appendPlainText(f"Lick QC notes could not be saved: {exc}")

    def _clear_tones(self, message=None):
        self._tone_revision += 1
        self._tone_pending = False
        if message is None:
            self.tone_panel.clear()
        else:
            self.tone_panel.clear(message)

    def _tone_changed(self):
        self._clear_tones("Tone settings changed. Click Update tone analysis.")
        self._save_preferences()

    def compute_tones(self):
        if self.preview is None or self.dirty or self.job is not None or self._closing:
            return
        panel, preview = self.tone_panel, self.preview
        self._clear_tones("Calculating tone-aligned FP…")
        revision, params = self._tone_revision, panel.parameters()
        processed = preview.green_processed if params.fp_color == "green" else preview.processed
        if processed is None:
            color_label = "Green FP" if params.fp_color == "green" else "Red FP"
            panel.clear(f"Enable {color_label} and Load / Apply parameters to analyze {params.fp_color} FP.")
            return
        inputs = (preview.raw, preview.session, processed, preview.alignment, params)

        def loaded(result):
            if revision == self._tone_revision:
                panel.display(result)
                self._save_preferences()
                self.status_label.setText("Tone analysis ready. " + result.message)

        def failed(message):
            if revision == self._tone_revision:
                panel.clear(message)

        def cancelled():
            failed("Tone analysis cancelled. Click Update tone analysis to retry.")
            self.status_label.setText("Tone analysis cancelled.")

        self._job(lambda cancel, progress: analyze_tones(*inputs, cancel, progress), loaded, cancelled, failed)

    def _clear_gonogo(self, message=None):
        self._gonogo_revision += 1
        self._gonogo_pending = False
        if message is None:
            self.gonogo_panel.clear()
        else:
            self.gonogo_panel.clear(message)

    def _gonogo_changed(self):
        self._clear_gonogo("Go/NoGo settings changed. Click Update Go/NoGo analysis.")
        self._save_preferences()

    def compute_gonogo(self):
        if self.preview is None or self.dirty or self.job is not None or self._closing:
            return
        panel, preview = self.gonogo_panel, self.preview
        try:
            params = panel.parameters()
            params.validate()
        except ValueError as exc:
            self._clear_gonogo(str(exc))
            self._error(str(exc))
            return
        self._clear_gonogo("Calculating Go/NoGo behavioral FP…")
        revision = self._gonogo_revision
        processed = preview.green_processed if params.fp_color == "green" else preview.processed
        if processed is None:
            color_label = "Green FP" if params.fp_color == "green" else "Red FP"
            panel.clear(f"Enable {color_label} and Load / Apply parameters to analyze {params.fp_color} FP.")
            return
        inputs = (preview.raw, preview.session, processed, preview.alignment, params)

        def loaded(result):
            if revision == self._gonogo_revision:
                panel.display(result)
                self._save_preferences()
                self.status_label.setText("Go/NoGo analysis ready. " + result.message)

        def failed(message):
            if revision == self._gonogo_revision:
                panel.clear(message)

        def cancelled():
            failed("Go/NoGo analysis cancelled. Click Update Go/NoGo analysis to retry.")
            self.status_label.setText("Go/NoGo analysis cancelled.")

        self._job(lambda cancel, progress: analyze_gonogo(*inputs, cancel, progress), loaded, cancelled, failed)

    def _gonogo_multi_changed(self):
        self._gonogo_multi_revision += 1
        self._save_preferences()

    def add_gonogo_files(self, paths: list[Path] | None = None):
        if self.job is not None or self._closing:
            return
        if paths is None:
            start = str(self.root if self.root.is_dir() else self.root.parent)
            selected, _ = W.QFileDialog.getOpenFileNames(self, "Add Go/NoGo WaveSurfer H5 recordings", start, "WaveSurfer (*.h5)")
            if not selected:
                return
            paths = [Path(p) for p in selected]

        def inspect_and_pair(cancel, progress):
            recs, warnings = [], []
            for idx, path in enumerate(paths, 1):
                checkpoint(cancel)
                progress(f"Inspecting {idx}/{len(paths)}: {path.name}…")
                try:
                    recs.append(inspect_h5(path))
                except (OSError, ValueError, KeyError) as exc:
                    warnings.append(f"{path.name}: {exc}")
            paired = auto_pair_gonogo_sessions(recs, cancel=cancel) if recs else {}
            items = []
            for rec in recs:
                sess = paired.get(rec.path.resolve())
                mouse, phase = suggest_mouse_and_phase(rec.path, sess)
                items.append((rec, rec.sweeps[0].name, sess, mouse, phase))
            return items, warnings

        def done(payload):
            items, warnings = payload
            added = self.gonogo_multi_panel.add_recordings(items)
            msg = f"Added {added} recording(s) to Go/NoGo multi-comparison."
            if warnings:
                msg += " Warnings: " + "; ".join(warnings)
            self.status_label.setText(msg)

        self._job(inspect_and_pair, done)

    def scan_gonogo_folder(self, folder: Path | None = None):
        if self.job is not None or self._closing:
            return
        if folder is None:
            start = str(self.root if self.root.is_dir() else self.root.parent)
            chosen = W.QFileDialog.getExistingDirectory(self, "Scan folder for Go/NoGo WaveSurfer H5 files", start)
            if not chosen:
                return
            folder = Path(chosen)
        folder = Path(folder)

        def scan_and_pair(cancel, progress):
            files = sorted(folder.rglob("*.h5"))
            recordings, warnings = [], []
            for idx, path in enumerate(files, 1):
                checkpoint(cancel)
                progress(f"Scanning {idx}/{len(files)}: {path.name}…")
                try:
                    recordings.append(inspect_h5(path))
                except (OSError, ValueError, KeyError) as exc:
                    warnings.append(f"{path.name}: {exc}")
            progress("Auto-pairing Go/NoGo session folders…")
            paired = auto_pair_gonogo_sessions(recordings, extra_roots=[folder], cancel=cancel) if recordings else {}
            return recordings, paired, warnings

        def done(payload):
            recordings, paired, warnings = payload
            if not recordings:
                self.status_label.setText(f"No readable H5 recordings found under {folder}.")
                return
            dlg = ScanGoNoGoDialog(folder, recordings, paired, self)
            if dlg.exec() == W.QDialog.DialogCode.Accepted:
                chosen = dlg.selected_recordings()
                added = self.gonogo_multi_panel.add_recordings(chosen)
                msg = f"Added {added} Go/NoGo recording(s) from {folder.name or folder}."
                if warnings:
                    msg += f" ({len(warnings)} skipped)"
                self.status_label.setText(msg)
            else:
                self.status_label.setText("Folder scan cancelled.")

        self._job(scan_and_pair, done)

    def set_gonogo_session(self):
        if self.job is not None or self._closing:
            return
        entry_id = self.gonogo_multi_panel.selected_entry_id()
        if entry_id is None:
            self._error("Select a recording row in the table first, then click Set session…")
            return
        start = str(self.root if self.root.is_dir() else self.root.parent)
        chosen = W.QFileDialog.getExistingDirectory(self, "Select Go/NoGo session folder", start)
        if chosen:
            self.gonogo_multi_panel.set_entry_session(entry_id, Path(chosen))

    def save_gonogo_dataset(self):
        if self.job is not None or self._closing:
            return
        entries = self.gonogo_multi_panel.entries()
        if not entries:
            self._error("Add at least one recording before saving a dataset list.")
            return
        try:
            params = self.gonogo_multi_panel.parameters()
            params.validate()
            proc = self.gonogo_multi_panel.processing_parameters()
        except ValueError as exc:
            self._error(str(exc))
            return
        start = str(PROJECT_ROOT / "gonogo_dataset.json")
        filename, _ = W.QFileDialog.getSaveFileName(self, "Save Go/NoGo comparison list", start, "Dataset JSON (*.json)")
        if not filename:
            return
        try:
            save_gonogo_dataset_file(Path(filename), entries, params, proc)
            self.status_label.setText(f"Go/NoGo dataset list saved: {filename}")
        except OSError as exc:
            self._error(f"Could not save Go/NoGo dataset list: {exc}")

    def load_gonogo_dataset(self, path: Path | None = None):
        if self.job is not None or self._closing:
            return
        if path is None:
            start = str(PROJECT_ROOT)
            filename, _ = W.QFileDialog.getOpenFileName(self, "Load Go/NoGo comparison list", start, "Dataset JSON (*.json)")
            if not filename:
                return
            path = Path(filename)
        path = Path(path)

        def load_task(cancel, progress):
            checkpoint(cancel)
            progress(f"Reading {path.name}…")
            entries, params, proc, warnings = load_gonogo_dataset_file(path)
            rec_map = {}
            for idx, entry in enumerate(entries, 1):
                checkpoint(cancel)
                resolved = entry.path.resolve()
                if resolved not in rec_map:
                    progress(f"Inspecting {idx}/{len(entries)}: {entry.path.name}…")
                    try:
                        rec_map[resolved] = inspect_h5(resolved)
                    except (OSError, ValueError, KeyError) as exc:
                        warnings.append(f"{entry.path.name}: {exc}")
            return entries, rec_map, params, proc, warnings

        def done(payload):
            entries, rec_map, params, proc, warnings = payload
            self.gonogo_multi_panel.apply_loaded_dataset(entries, rec_map, params, proc)
            msg = f"Loaded {len(entries)} Go/NoGo recording(s) from {path.name}."
            if warnings:
                msg += " Warnings: " + "; ".join(warnings)
            self.status_label.setText(msg)

        self._job(load_task, done)

    def compute_gonogo_multi(self):
        if self.job is not None or self._closing:
            return
        panel = self.gonogo_multi_panel
        entries = panel.entries()
        if not entries:
            self._error("Add at least one Go/NoGo H5 recording before running the comparison.")
            return
        try:
            params = panel.parameters()
            params.validate()
            proc = panel.processing_parameters()
        except ValueError as exc:
            panel.clear_results(str(exc))
            self._error(str(exc))
            return

        self._gonogo_multi_revision += 1
        revision = self._gonogo_multi_revision
        recordings = panel.recordings_map()
        cache = self.gonogo_sweep_cache
        panel.clear_results("Running Go/NoGo multi-comparison…")

        def run_task(cancel, progress):
            return compute_multi_gonogo(
                entries,
                proc,
                params,
                recordings=recordings,
                cache=cache,
                cancel=cancel,
                progress=progress,
            )

        def loaded(result):
            if revision == self._gonogo_multi_revision:
                panel.display(result)
                self._save_preferences()
                inc = sum(1 for er in result.entries if er.status == "included")
                self.status_label.setText(
                    f"Go/NoGo multi-comparison ready · {inc}/{len(result.entries)} recording(s) · "
                    f"{len(result.mice)} mouse/mice · {len(result.phases)} phase(s)."
                )

        def failed(message):
            if revision == self._gonogo_multi_revision:
                panel.clear_results(message)

        def cancelled():
            failed("Go/NoGo multi-comparison cancelled. Click Run Go/NoGo comparison to retry.")
            self.status_label.setText("Go/NoGo multi-comparison cancelled.")

        self._job(run_task, loaded, cancelled, failed)

    def export_gonogo_multi(self):
        result = self.gonogo_multi_panel.result
        if result is None or self.job is not None or self._closing:
            return
        gc.collect()
        self._job(
            lambda cancel, progress: export_gonogo_multi(PROJECT_ROOT / "exports", result, cancel, progress),
            lambda path: self.status_label.setText(f"Go/NoGo multi-comparison export saved: {path}"),
        )

    def _infusion_multi_changed(self):
        self._infusion_multi_revision += 1
        self._save_preferences()

    def add_multi_files(self, paths: list[Path] | None = None):
        if self.job is not None or self._closing:
            return
        if paths is None:
            start = str(self.root if self.root.is_dir() else self.root.parent)
            selected, _ = W.QFileDialog.getOpenFileNames(self, "Add WaveSurfer H5 recordings", start, "WaveSurfer (*.h5)")
            if not selected:
                return
            paths = [Path(p) for p in selected]

        def inspect_many(cancel, progress):
            loaded = []
            warnings = []
            for idx, path in enumerate(paths, 1):
                checkpoint(cancel)
                progress(f"Inspecting {idx}/{len(paths)}: {path.name}…")
                try:
                    rec = inspect_h5(path)
                    mouse, drug = suggest_mouse_and_drug(rec.path)
                    loaded.append((rec, rec.sweeps[0].name, mouse, drug))
                except (OSError, ValueError, KeyError) as exc:
                    warnings.append(f"{path.name}: {exc}")
            return loaded, warnings

        def done(payload):
            loaded, warnings = payload
            added = self.infusion_multi_panel.add_recordings(loaded)
            msg = f"Added {added} recording(s) to multi-comparison."
            if warnings:
                msg += " Warnings: " + "; ".join(warnings)
            self.status_label.setText(msg)

        self._job(inspect_many, done)

    def scan_multi_folder(self, folder: Path | None = None):
        if self.job is not None or self._closing:
            return
        if folder is None:
            start = str(self.root if self.root.is_dir() else self.root.parent)
            chosen = W.QFileDialog.getExistingDirectory(self, "Scan folder for WaveSurfer H5 files", start)
            if not chosen:
                return
            folder = Path(chosen)
        folder = Path(folder)

        def scan_h5(cancel, progress):
            files = sorted(folder.rglob("*.h5"))
            recordings, warnings = [], []
            for idx, path in enumerate(files, 1):
                checkpoint(cancel)
                progress(f"Scanning {idx}/{len(files)}: {path.name}…")
                try:
                    recordings.append(inspect_h5(path))
                except (OSError, ValueError, KeyError) as exc:
                    warnings.append(f"{path.name}: {exc}")
            return recordings, warnings

        def done(payload):
            recordings, warnings = payload
            if not recordings:
                self.status_label.setText(f"No readable H5 recordings found under {folder}.")
                return
            dlg = ScanFolderDialog(folder, recordings, self)
            if dlg.exec() == W.QDialog.DialogCode.Accepted:
                chosen = dlg.selected_recordings()
                added = self.infusion_multi_panel.add_recordings(chosen)
                msg = f"Added {added} recording(s) from {folder.name or folder}."
                if warnings:
                    msg += f" ({len(warnings)} skipped)"
                self.status_label.setText(msg)
            else:
                self.status_label.setText("Folder scan cancelled.")

        self._job(scan_h5, done)

    def save_multi_dataset(self):
        if self.job is not None or self._closing:
            return
        entries = self.infusion_multi_panel.entries()
        if not entries:
            self._error("Add at least one recording before saving a dataset list.")
            return
        try:
            params = self.infusion_multi_panel.parameters()
            params.validate()
            proc = self.infusion_multi_panel.processing_parameters()
        except ValueError as exc:
            self._error(str(exc))
            return
        start = str(PROJECT_ROOT / "infusion_dataset.json")
        filename, _ = W.QFileDialog.getSaveFileName(self, "Save infusion comparison list", start, "Dataset JSON (*.json)")
        if not filename:
            return
        try:
            save_multi_dataset_file(Path(filename), entries, params, proc)
            self.status_label.setText(f"Dataset list saved: {filename}")
        except OSError as exc:
            self._error(f"Could not save dataset list: {exc}")

    def load_multi_dataset(self, path: Path | None = None):
        if self.job is not None or self._closing:
            return
        if path is None:
            start = str(PROJECT_ROOT)
            filename, _ = W.QFileDialog.getOpenFileName(self, "Load infusion comparison list", start, "Dataset JSON (*.json)")
            if not filename:
                return
            path = Path(filename)
        path = Path(path)

        def load_task(cancel, progress):
            checkpoint(cancel)
            progress(f"Reading {path.name}…")
            entries, params, proc, warnings = load_multi_dataset_file(path)
            rec_map = {}
            for idx, entry in enumerate(entries, 1):
                checkpoint(cancel)
                resolved = entry.path.resolve()
                if resolved not in rec_map:
                    progress(f"Inspecting {idx}/{len(entries)}: {entry.path.name}…")
                    try:
                        rec_map[resolved] = inspect_h5(resolved)
                    except (OSError, ValueError, KeyError) as exc:
                        warnings.append(f"{entry.path.name}: {exc}")
            return entries, rec_map, params, proc, warnings

        def done(payload):
            entries, rec_map, params, proc, warnings = payload
            self.infusion_multi_panel.apply_loaded_dataset(entries, rec_map, params, proc)
            msg = f"Loaded {len(entries)} recording(s) from {path.name}."
            if warnings:
                msg += " Warnings: " + "; ".join(warnings)
            self.status_label.setText(msg)

        self._job(load_task, done)

    def compute_infusion_multi(self):
        if self.job is not None or self._closing:
            return
        panel = self.infusion_multi_panel
        entries = panel.entries()
        if not entries:
            self._error("Add at least one H5 recording before running the comparison.")
            return
        try:
            params = panel.parameters()
            params.validate()
            proc = panel.processing_parameters()
        except ValueError as exc:
            panel.clear_results(str(exc))
            self._error(str(exc))
            return

        self._infusion_multi_revision += 1
        revision = self._infusion_multi_revision
        recordings = panel.recordings_map()
        cache = self.multi_sweep_cache
        panel.clear_results("Running multi-infusion comparison…")

        def run_task(cancel, progress):
            return compute_multi_infusions(
                entries,
                proc,
                params,
                recordings=recordings,
                cache=cache,
                cancel=cancel,
                progress=progress,
            )

        def loaded(result):
            if revision == self._infusion_multi_revision:
                panel.display(result)
                self._save_preferences()
                inc = sum(1 for er in result.entries if er.status == "included")
                self.status_label.setText(
                    f"Infusion multi-comparison ready · {inc}/{len(result.entries)} recording(s) · "
                    f"{len(result.mice)} mouse/mice · {len(result.drugs)} drug(s)."
                )

        def failed(message):
            if revision == self._infusion_multi_revision:
                panel.clear_results(message)

        def cancelled():
            failed("Multi-infusion comparison cancelled. Click Run comparison to retry.")
            self.status_label.setText("Multi-infusion comparison cancelled.")

        self._job(run_task, loaded, cancelled, failed)

    def export_infusion_multi(self):
        result = self.infusion_multi_panel.result
        if result is None or self.job is not None or self._closing:
            return
        self._job(
            lambda cancel, progress: export_infusion_multi(PROJECT_ROOT / "exports", result, cancel, progress),
            lambda path: self.status_label.setText(f"Multi-comparison export saved: {path}"),
        )

    def _clear_infusion_bleach(self, message=None):
        self._bleach_revision += 1
        if message is None:
            self.bleach_panel.clear()
        else:
            self.bleach_panel.clear(message)

    def _bleach_changed(self):
        self._clear_infusion_bleach("Inputs changed. Click Fit bleaching curve to recalculate.")
        self._save_preferences()

    def compute_infusion_bleach(self):
        if self.preview is None or self.dirty or self.job is not None or self._closing:
            return
        preview, panel = self.preview, self.bleach_panel
        try:
            params = panel.parameters()
        except ValueError as exc:
            self._clear_infusion_bleach(str(exc))
            self._error(str(exc))
            return
        self._clear_infusion_bleach("Fitting baseline curve…")
        revision = self._bleach_revision

        def loaded(result):
            if revision == self._bleach_revision:
                panel.display(result)
                self._save_preferences()
                self.status_label.setText("Infusion bleaching fit ready.")

        def failed(message):
            if revision == self._bleach_revision:
                panel.clear(message)

        def cancelled():
            failed("Infusion bleaching fit cancelled. Click Fit bleaching curve to retry.")
            self.status_label.setText("Infusion bleaching fit cancelled.")

        self._job(lambda cancel, progress: analyze_infusion_bleach(preview, params, cancel, progress),
                  loaded, cancelled, failed)

    def _clear_sweep_multi_infusions(self, message=None):
        self._sweep_multi_infusion_revision += 1
        self._sweep_multi_infusion_pending = False
        if message is None:
            self.multi_infusion_panel.clear()
        else:
            self.multi_infusion_panel.clear(message)

    def _sweep_multi_infusion_changed(self):
        self._clear_sweep_multi_infusions("Settings changed. Click Update infusions to recalculate.")
        self._save_preferences()

    def compute_sweep_multi_infusions(self):
        if self.preview is None or self.dirty or self.job is not None or self._closing:
            return
        preview, panel = self.preview, self.multi_infusion_panel
        try:
            params = panel.parameters()
            params.validate()
        except ValueError as exc:
            self._clear_sweep_multi_infusions(str(exc))
            self._error(str(exc))
            return
        self._clear_sweep_multi_infusions("Calculating multiple infusion responses…")
        revision = self._sweep_multi_infusion_revision

        def loaded(result):
            if revision == self._sweep_multi_infusion_revision:
                panel.display(result)
                self._save_preferences()
                inc = len(result.display.numbers)
                det = sum(1 for ev in result.events if ev["onset_s"] > 0.0)
                self.status_label.setText(f"Multiple infusions ready · {inc}/{det} infusion(s) included.")

        def failed(message):
            if revision == self._sweep_multi_infusion_revision:
                panel.clear(message)

        def cancelled():
            failed("Multiple infusion analysis cancelled. Click Update infusions to retry.")
            self.status_label.setText("Multiple infusion analysis cancelled.")

        self._job(
            lambda cancel, progress: analyze_sweep_multi_infusions(preview, params, cancel, progress),
            loaded,
            cancelled,
            failed,
        )

    def _stop_decoder(self):
        if self.decoder:
            self.decoder.stop()
            self.retired_decoders.append(self.decoder)
            self.decoder = None
        for decoder in self.retired_decoders[:]:
            if decoder.isFinished():
                self.retired_decoders.remove(decoder)
                decoder.deleteLater()

    def _request_qc(self):
        self._qc_revision += 1
        self._qc_pending = self.preview is not None and self.qc_panel.center is not None and not self.dirty and not self._closing
        if not self._qc_pending or self.job is not None:
            return
        self._qc_pending = False
        revision = self._qc_revision
        preview = self.preview
        center, before, after = self.qc_panel.center, self.qc_panel.before.value(), self.qc_panel.after.value()
        def loaded(result):
            if revision == self._qc_revision:
                self.qc_panel.display(result)
        self._job(lambda cancel, progress: event_trace(preview, center, before, after, cancel), loaded,
                  lambda: self.qc_panel.summary.setText("QC loading cancelled. Select an event to retry."))

    def _tab_changed(self, *_):
        if self.plot_tabs.currentWidget() is self.lick_workspace and self.qc_panel.center is not None:
            self.seek(self.qc_panel.center)

    def _play_qc(self, start, end):
        self.pause()
        self.seek(start)
        self.toggle_play()
        self._play_end = end

    def _frames(self, decoder, token, frames):
        if decoder is not self.decoder or (not self.playing and token != self.video_token):
            return
        self.displayed_video_token = token
        for channel, index, image, message in frames:
            panel = self.video_panels[channel]
            if image is None:
                panel.show_message(message)
            else:
                panel.show_frame(image)
            self.frame_labels[channel].setText(f"Camera {channel}  ·  frame {index + 1:,}" if index >= 0 else f"Camera {channel}")

    def seek(self, seconds):
        if not self.preview:
            return
        self.current_time = float(np.clip(seconds, 0, self.preview.raw.duration))
        self.play_origin = self.current_time
        self.play_wall = time.perf_counter()
        self._display_time()

    def _display_time(self):
        for cursor in self.cursors.values():
            cursor.setValue(self.current_time)
        self.channel_panel.set_time(self.current_time)
        self.overview_native.set_time(self.current_time)
        self.qc_panel.set_time(self.current_time)
        self.bleach_panel.set_time(self.current_time)
        self.multi_infusion_panel.set_time(self.current_time)
        for control, value in ((self.slider, int(self.current_time / self.preview.raw.duration * 1000000)),
                               (self.time_spin, self.current_time)):
            control.blockSignals(True)
            control.setValue(value)
            control.blockSignals(False)
        if self.decoder:
            self.video_token += 1
            self.decoder.request(self.video_token, self.current_time)

    def _slider_seek(self, value):
        if self.preview:
            self.seek(value / 1000000 * self.preview.raw.duration)

    def _plot_clicked(self, event):
        if not self.preview or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        for plot in self.plots.values():
            if plot.isVisible() and plot.vb.sceneBoundingRect().contains(event.scenePos()):
                self.seek(plot.vb.mapSceneToView(event.scenePos()).x())
                return

    def toggle_play(self):
        if not self.preview or self.job:
            return
        if self.playing:
            self.pause()
        else:
            if self.current_time >= self.preview.raw.duration:
                self.seek(0)
            self.playing = True
            self.play_origin, self.play_wall = self.current_time, time.perf_counter()
            self.play_button.setText("Ⅱ Pause")

    def pause(self):
        self.playing = False
        self._play_end = None
        if hasattr(self, "play_button"):
            self.play_button.setText("▶ Play")

    def _speed_changed(self):
        self.play_origin, self.play_wall = self.current_time, time.perf_counter()

    def _tick(self):
        if self.playing and self.preview:
            value = self.play_origin + (time.perf_counter() - self.play_wall) * self.speed_box.currentData()
            end = self._play_end if self._play_end is not None else self.preview.raw.duration
            self.current_time = min(value, end)
            self._display_time()
            if value >= end:
                self.pause()

    def _sync_overview_geometry(self):
        if not hasattr(self, "graphics") or self._closing:
            return
        self.graphics.ci.layout.invalidate()
        size = self.graphics.size()
        if size.width() > 0 and size.height() > 0:
            self.graphics.setRange(QtCore.QRectF(0, 0, size.width(), size.height()), padding=0, disableAutoPixel=False)
        self.graphics.ci.layout.activate()

    def fit_traces(self):
        if self.preview and not self._closing:
            self.channel_panel.fit()
            self.overview_native.fit()
            self.bleach_panel.fit()
            self.multi_infusion_panel.fit()
            target = (self.plots["envelope"] if self.plots["envelope"].isVisible()
                      else next((p for p in self.plots.values() if p.isVisible()), self.plots["envelope"]))
            target.setXRange(0, self.preview.raw.duration, padding=.01)
            if self.preview.processed is not None:
                self._fit_signal_y("envelope", self.preview.processed)
            if self.preview.green_processed is not None:
                self._fit_signal_y("green_envelope", self.preview.green_processed)
            dark_arrays = [
                p.dark_mean[np.isfinite(p.dark_mean)]
                for p in (self.preview.processed, self.preview.green_processed)
                if p is not None and p.dark_mean is not None and np.any(np.isfinite(p.dark_mean))
            ]
            if dark_arrays:
                combined = np.concatenate(dark_arrays)
                low, high = float(np.min(combined)), float(np.max(combined))
                pad = max((high - low) * .15, abs(high) * .001, 1e-6)
                self.plots["dark"].setYRange(low - pad, high + pad, padding=0)
            for name in ("piezo", "raw"):
                self.plots[name].enableAutoRange(axis="y", enable=True)

    def _fit_signal_y(self, key, result: Processed):
        values = result.envelope
        inside = ((result.time_s >= result.edge_margin_s) &
                  (result.time_s <= self.preview.raw.duration - result.edge_margin_s) & np.isfinite(values))
        selected = values[inside]
        if not len(selected):
            selected = values[np.isfinite(values)]
        if len(selected):
            low, high = float(np.min(selected)), float(np.max(selected))
            pad = max((high - low) * .15, abs(high) * .001, 1e-6)
            self.plots[key].setYRange(low - pad, high + pad, padding=0)

    def _toggle_optional(self):
        if not hasattr(self, "plots"):
            return
        red_available = self.preview is not None and self.preview.processed is not None
        self.overview_checks["red"].setEnabled(red_available)
        red = self.overview_checks["red"].isChecked() and red_available
        green_available = self.preview is not None and self.preview.green_processed is not None
        self.overview_checks["green"].setEnabled(green_available)
        green = self.overview_checks["green"].isChecked() and green_available
        dark_available = self.preview is not None and any(
            p is not None and p.dark_mean is not None
            for p in (self.preview.processed, self.preview.green_processed)
        )
        self.overview_checks["dark"].setEnabled(dark_available)
        dark = self.overview_checks["dark"].isChecked() and dark_available
        for key, visible in (("envelope", red), ("green_envelope", green), ("dark", dark),
                             ("syringe", self.overview_checks["syringe"].isChecked()),
                             ("piezo", self.overview_checks["piezo"].isChecked())):
            self.plots[key].setVisible(visible)
        self.curves["raw"].setVisible(red)
        self.curves["green_raw"].setVisible(green)
        self.curves["dark_red"].setVisible(red and dark)
        self.curves["dark_green"].setVisible(green and dark)
        red_bleach = (
            red and self.preview is not None and self.preview.processed is not None
            and self.preview.processed.sweep_bleach is not None
        )
        green_bleach = (
            green and self.preview is not None and self.preview.green_processed is not None
            and self.preview.green_processed.sweep_bleach is not None
        )
        self.curves["bleach_red"].setVisible(red_bleach)
        self.curves["bleach_green"].setVisible(green_bleach)
        for key, checked in (("raw", self.raw_check.isChecked()), ("sync", self.sync_check.isChecked())):
            self.plots[key].setVisible(checked)
        native_count = len(self.overview_native.plots)
        last = "" if native_count else next((key for key in reversed(self.plots) if self.plots[key].isVisible()), "")
        for key, plot in self.plots.items():
            plot.setLabel("bottom", "WaveSurfer time" if key == last else "", units="s" if key == last else None)
            # Keep common-axis ticks; use the full label only on the last plot.
        self.graphics.setMinimumHeight(max(240, 110 * (sum(plot.isVisible() for plot in self.plots.values()) + native_count) + 25))
        self._sync_overview_geometry()
        QtCore.QTimer.singleShot(0, self, self._sync_overview_geometry)
        self._update_raw()

    def _update_raw(self, *_):
        if not self.preview or not self.raw_check.isChecked():
            return
        raw = self.preview.raw
        ref_plot = next((p for p in (self.plots["envelope"], self.plots["green_envelope"], self.plots["raw"]) if p.isVisible()), self.plots["envelope"])
        low, high = ref_plot.viewRange()[0]
        start = max(0, int(low * raw.recording.fs))
        end = min(raw.sweep.samples, max(start + 1, int(high * raw.recording.fs) + 1))
        if end <= start:
            return
        for name, source in (("raw", raw.fp), ("green_raw", raw.green_fp)):
            if source is None:
                self.curves[name].setData([], [])
            else:
                self._raw_curve(name, source[start:end], start, raw.recording.fs)

    def _raw_curve(self, name, values, start, rate):
        # Preserve minima and maxima in each display bin; never blindly stride a carrier.
        width = max(1, int(np.ceil(len(values) / 3000)))
        if width > 1:
            n = len(values) // width
            blocks = values[:n * width].reshape(n, width)
            bases = np.arange(n) * width
            indexes = np.sort(np.concatenate((bases + np.argmin(blocks, axis=1), bases + np.argmax(blocks, axis=1), np.arange(n * width, len(values)))))
        else:
            indexes = np.arange(len(values))
        self.curves[name].setData((indexes + start) / rate, values[indexes])

    def export(self):
        if not self.preview or self.dirty or self.job:
            return
        self._flush_lick_qc_notes()
        preview = self.preview
        reward, lick = self.reward_result, self.lick_result
        tone = self.tone_panel.result
        bleach = self.bleach_panel.result
        gonogo = self.gonogo_panel.result
        multi_infusion = self.multi_infusion_panel.result
        gc.collect()
        self._job(lambda cancel, progress: export_result(PROJECT_ROOT / "exports", preview.raw, preview.session,
                  preview.processed, preview.params, preview.alignment, cancel, progress, reward=reward, lick=lick,
                  green=preview.green_processed, tone=tone, infusion_bleach=bleach, gonogo=gonogo,
                  multi_infusion=multi_infusion),
                  lambda path: self.status_label.setText(f"Export saved: {path}"))

    def closeEvent(self, event):
        self._closing = True
        self._flush_lick_qc_notes()
        self.pause()
        self.cancel_job()
        self._stop_decoder()
        threads = self.retired_decoders + ([self.job] if self.job else [])
        for panel in (self.channel_panel, self.overview_native):
            channel_worker = panel.shutdown()
            if channel_worker:
                threads.append(channel_worker)
        if any(thread.isRunning() for thread in threads):
            event.ignore()
            self.status_label.setText("Closing workers and releasing videos…")
            QtCore.QTimer.singleShot(100, self, self.close)
        else:
            self.timer.stop()
            self.multi_sweep_cache.clear()
            self.gonogo_sweep_cache.clear()
            event.accept()
