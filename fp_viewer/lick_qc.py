"""Event-by-event inspection using the same native samples as lick detection."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets as W

from .processing import checkpoint
from .rewards import LickQCEdit, lick_event_key, piezo_intervals


def event_trace(preview, center, before, after, cancel=None):
    """Prepare a bounded event window in the background."""
    checkpoint(cancel)
    raw, session, alignment = preview.raw, preview.session, preview.alignment
    low, high = max(0., center - before), min(raw.duration, center + after)
    if raw.piezo_voltage is not None:
        times, voltage = raw.piezo_time_s, raw.piezo_voltage
        a, b = np.searchsorted(times, [low, high], side="left")
        times, voltage = times[a:b + 1], voltage[a:b + 1]
    elif alignment.usable:
        a, b = np.searchsorted(session.piezo_time, alignment.to_session([low, high]))
        times = alignment.to_ws(session.piezo_time[a:b + 1])
        voltage = session.piezo_voltage[a:b + 1]
    else:
        times, voltage = np.empty(0), np.empty(0)
    # Preserve every native sample and insert a separate break across missing coverage.
    delta, _, limit = piezo_intervals(times)
    gaps = np.flatnonzero(delta > limit) + 1
    plot_times = np.insert(times - center, gaps, np.nan)
    plot_voltage = np.insert(voltage, gaps, np.nan)
    signals = {}
    for color, processed in (("red", preview.processed), ("green", preview.green_processed)):
        checkpoint(cancel)
        if processed is not None:
            a, b = np.searchsorted(processed.time_s, [low, high])
            signals[color] = (processed.time_s[a:b + 1] - center, processed.envelope[a:b + 1])
    index = np.searchsorted(times, center)
    hit = float(voltage[index]) if index < len(times) and abs(times[index] - center) < 1e-8 else None
    return plot_times, plot_voltage, signals, hit


class LickQCPanel(W.QWidget):
    requested = QtCore.Signal()
    seek_requested = QtCore.Signal(float)
    play_requested = QtCore.Signal(float, float)
    qc_changed = QtCore.Signal(str, object)
    qc_flush_requested = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.reward = self.lick = None
        self.events = []
        self.annotations: dict[str, LickQCEdit] = {}
        self.center = None
        self.duration = 0.
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        self.controls = W.QWidget()
        self.controls.setStyleSheet("QPushButton {padding:3px 6px;} QToolButton {padding:2px 6px;}")
        controls_layout = W.QVBoxLayout(self.controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(3)

        row0 = W.QHBoxLayout()
        row0.setContentsMargins(0, 0, 0, 0)
        row0.setSpacing(4)
        self.group = W.QComboBox()
        self.group.addItems(["Reward first licks / missing", "Voluntary bouts / excluded"])
        self.group.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.group.setMinimumContentsLength(10)
        self.event_box = W.QComboBox()
        self.event_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.event_box.setMinimumContentsLength(12)
        row0.addWidget(self.group, 2)
        row0.addWidget(self.event_box, 3)
        controls_layout.addLayout(row0)

        row1 = W.QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(3)
        self.previous = W.QPushButton("Prev")
        self.next = W.QPushButton("Next")
        self.play = W.QPushButton("▶ Play")
        self.before, self.after = W.QDoubleSpinBox(), W.QDoubleSpinBox()
        for control, value in ((self.before, 2.), (self.after, 5.)):
            control.setRange(.05, 120)
            control.setSuffix(" s")
            control.setValue(value)
            control.setKeyboardTracking(False)
            control.setMinimumWidth(58)
            control.valueChanged.connect(self._select)
        for widget in (self.previous, self.next, W.QLabel("Pre"), self.before,
                       W.QLabel("Post"), self.after, self.play):
            row1.addWidget(widget)
        row1.addStretch(1)
        controls_layout.addLayout(row1)

        row2 = W.QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)
        row2.addWidget(W.QLabel("Exclude:"))
        self.exclude_lick_check = W.QCheckBox("Lick avg")
        self.exclude_lick_check.setToolTip("Exclude this event from the lick-aligned FP average")
        self.exclude_reward_check = W.QCheckBox("Reward avg")
        self.exclude_reward_check.setToolTip("Also exclude this trial from the reward-aligned FP average and first-lick histogram")
        self.qc_badge = W.QLabel("")
        self.qc_badge.setStyleSheet("color:#7a3e3e; font-size:11px; font-weight:600;")
        row2.addWidget(self.exclude_lick_check)
        row2.addWidget(self.exclude_reward_check)
        row2.addStretch(1)
        row2.addWidget(self.qc_badge)
        controls_layout.addLayout(row2)

        row3 = W.QHBoxLayout()
        row3.setContentsMargins(0, 0, 0, 0)
        row3.setSpacing(4)
        row3.addWidget(W.QLabel("Note"))
        self.note_edit = W.QLineEdit()
        self.note_edit.setPlaceholderText("QC note (e.g., grooming, false trigger, artifact)…")
        self.reset_qc_button = W.QToolButton()
        self.reset_qc_button.setText("Reset")
        self.reset_qc_button.setToolTip("Clear exclusion and note for this event")
        row3.addWidget(self.note_edit, 1)
        row3.addWidget(self.reset_qc_button)
        controls_layout.addLayout(row3)

        layout.addWidget(self.controls)
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(180)
        layout.addWidget(self.graphics, 1)
        self.piezo_plot = self.graphics.addPlot(row=0, col=0)
        self.fp_plot = self.graphics.addPlot(row=1, col=0)
        self.fp_plot.setXLink(self.piezo_plot)
        self.piezo_plot.setLabel("left", "Piezo", units="V")
        self.fp_plot.setLabel("left", "FP (env)")
        self.fp_plot.setLabel("bottom", "Time from selected event", units="s")
        self.fp_plot.addLegend(offset=(5, 0))
        self.piezo_curve = self.piezo_plot.plot(pen="#526878")
        self.hit = self.piezo_plot.plot(pen=None, symbol="o", symbolSize=9, symbolBrush="#d43d47")
        self.fp_curves = {color: self.fp_plot.plot(pen=pen, name=color.capitalize())
                          for color, pen in (("red", "#b44360"), ("green", "#229064"))}
        self.threshold = pg.InfiniteLine(angle=0, pen=pg.mkPen("#a77a24", style=QtCore.Qt.PenStyle.DashLine))
        self.piezo_plot.addItem(self.threshold)
        self.cursors, self.markers = [], []
        for plot in (self.piezo_plot, self.fp_plot):
            plot.showGrid(x=True, y=True, alpha=.18)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.getAxis("left").setWidth(56)
            plot.addItem(pg.InfiniteLine(0, pen=pg.mkPen("#d43d47", style=QtCore.Qt.PenStyle.DashLine)))
            cursor = pg.InfiniteLine(0, pen="#202a36")
            plot.addItem(cursor, ignoreBounds=True)
            self.cursors.append(cursor)
        for curve in (self.piezo_curve, *self.fp_curves.values()):
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
        self.group.currentIndexChanged.connect(self._group_changed)
        self.event_box.currentIndexChanged.connect(self._event_changed)
        self.previous.clicked.connect(lambda: self.event_box.setCurrentIndex(max(0, self.event_box.currentIndex() - 1)))
        self.next.clicked.connect(lambda: self.event_box.setCurrentIndex(min(len(self.events) - 1, self.event_box.currentIndex() + 1)))
        self.play.clicked.connect(self._play)
        self.exclude_lick_check.toggled.connect(self._emit_qc_change)
        self.exclude_reward_check.toggled.connect(self._emit_qc_change)
        self.note_edit.textChanged.connect(self._emit_qc_change)
        self.note_edit.editingFinished.connect(self.qc_flush_requested.emit)
        self.reset_qc_button.clicked.connect(self._reset_current_qc)
        self.graphics.scene().sigMouseClicked.connect(self._clicked)
        self.clear()

    def clear(self, message="Load a recording and update lick analysis to inspect events."):
        self.reward = self.lick = None
        self.events, self.center = [], None
        self.annotations = {}
        with QtCore.QSignalBlocker(self.event_box):
            self.event_box.clear()
        self.clear_trace()
        self._sync_qc_widgets()
        self.qc_badge.setText("")
        self.summary.setText(message)
        self.controls.setEnabled(False)

    def clear_trace(self):
        for curve in (self.piezo_curve, self.hit, *self.fp_curves.values()):
            curve.setData([], [])
        for marker in self.markers:
            self.piezo_plot.removeItem(marker)
        self.markers.clear()

    def set_results(self, reward, lick, duration, annotations=None):
        previous_key = self.selected()["key"] if self.selected() is not None else None
        self.reward, self.lick, self.duration = reward, lick, duration
        self.annotations = dict(annotations or {})
        self.controls.setEnabled(True)
        self.threshold.setValue(reward.params.lick_threshold_v)
        self._populate(preserve_key=previous_key)

    def _build_events(self):
        events = []
        if self.reward is not None:
            if self.group.currentIndex() == 0:
                lick_events = (self.lick.groups["reward_first_lick"].events
                               if self.lick is not None and "reward_first_lick" in self.lick.groups else None)
                for idx, row in enumerate(self.reward.trials):
                    onset = self.reward.first_lick_times_s.get(row["trial"])
                    status = (lick_events[idx]["fp_status"] if lick_events and idx < len(lick_events)
                              else row["lick_status"])
                    ev = {
                        "group": "reward_first_lick",
                        "event": row["trial"],
                        "onset_s": onset,
                        "reward_onset_s": row["onset_s"],
                        "status": status,
                        "lick_status": row["lick_status"],
                    }
                    ev["key"] = lick_event_key("reward_first_lick", ev)
                    events.append(ev)
            elif self.lick is not None:
                for row in self.lick.groups["voluntary_bout"].events:
                    ev = dict(row, group="voluntary_bout", status=row["fp_status"])
                    ev["key"] = lick_event_key("voluntary_bout", ev)
                    events.append(ev)
        return events

    @staticmethod
    def _event_label(event: dict, edit: LickQCEdit) -> str:
        center = event["onset_s"] if event["onset_s"] is not None else event["reward_onset_s"]
        base = f'{event["event"]} · {center:.3f} s · {event["status"]}'
        tags = []
        if edit.exclude_lick and edit.exclude_reward:
            tags.append("[EXCL: lick+reward]")
        elif edit.exclude_lick:
            tags.append("[EXCL: lick]" if event.get("group") == "reward_first_lick" else "[EXCL]")
        elif edit.exclude_reward:
            tags.append("[EXCL: reward]")
        if edit.note:
            preview = edit.note if len(edit.note) <= 24 else edit.note[:23] + "…"
            tags.append(f'"{preview}"')
        return f"{base} · {' '.join(tags)}" if tags else base

    def _update_badge(self):
        if not self.events:
            self.qc_badge.setText("")
            return
        group_name = "reward_first_lick" if self.group.currentIndex() == 0 else "voluntary_bout"
        excluded = 0
        noted = 0
        for ev in self.events:
            edit = self.annotations.get(ev["key"], LickQCEdit())
            if edit.exclude_lick or (group_name == "reward_first_lick" and edit.exclude_reward):
                excluded += 1
            if edit.note:
                noted += 1
        parts = []
        if excluded:
            parts.append(f"{excluded} excluded")
        if noted:
            parts.append(f"{noted} note" if noted == 1 else f"{noted} notes")
        self.qc_badge.setText(" · ".join(parts))

    def _apply_item_style(self, index: int, event: dict):
        edit = self.annotations.get(event["key"], LickQCEdit())
        self.event_box.setItemText(index, self._event_label(event, edit))
        is_excluded = edit.exclude_lick or (event.get("group") == "reward_first_lick" and edit.exclude_reward)
        if is_excluded:
            self.event_box.setItemData(index, QtGui.QBrush(QtGui.QColor("#a63a3a")), QtCore.Qt.ItemDataRole.ForegroundRole)
        else:
            self.event_box.setItemData(index, None, QtCore.Qt.ItemDataRole.ForegroundRole)

    def _populate(self, *_, preserve_key=None):
        self.events = self._build_events()
        with QtCore.QSignalBlocker(self.event_box):
            self.event_box.clear()
            target_idx = 0
            for idx, event in enumerate(self.events):
                edit = self.annotations.get(event["key"], LickQCEdit())
                self.event_box.addItem(self._event_label(event, edit))
                self._apply_item_style(idx, event)
                if preserve_key is not None and event["key"] == preserve_key:
                    target_idx = idx
            if self.events:
                self.event_box.setCurrentIndex(target_idx)
        self._update_badge()
        self._select()

    def refresh_qc(self, reward, lick, annotations):
        """Update QC statuses, labels, badge, and summary in-place without reloading traces."""
        self.reward, self.lick = reward, lick
        self.annotations = dict(annotations or {})
        updated = self._build_events()
        if len(updated) == len(self.events) and [e["key"] for e in updated] == [e["key"] for e in self.events]:
            self.events = updated
            with QtCore.QSignalBlocker(self.event_box):
                for idx, ev in enumerate(self.events):
                    self._apply_item_style(idx, ev)
            self._update_badge()
            self._sync_qc_widgets()
            event = self.selected()
            if event is not None and self.center is not None:
                self.summary.setText(self._format_summary(event))
            return
        preserve = self.selected()["key"] if self.selected() is not None else None
        self._populate(preserve_key=preserve)

    def _group_changed(self, *_):
        self.qc_flush_requested.emit()
        self._populate()

    def _event_changed(self, *_):
        self.qc_flush_requested.emit()
        self._select()

    def selected(self):
        index = self.event_box.currentIndex()
        return self.events[index] if 0 <= index < len(self.events) else None

    def _sync_qc_widgets(self):
        event = self.selected()
        is_reward_group = self.group.currentIndex() == 0
        self.exclude_reward_check.setVisible(is_reward_group)
        if event is None:
            for box in (self.exclude_lick_check, self.exclude_reward_check):
                with QtCore.QSignalBlocker(box):
                    box.setChecked(False)
                box.setEnabled(False)
            with QtCore.QSignalBlocker(self.note_edit):
                self.note_edit.clear()
            self.note_edit.setEnabled(False)
            self.reset_qc_button.setEnabled(False)
            return
        edit = self.annotations.get(event["key"], LickQCEdit())
        with QtCore.QSignalBlocker(self.exclude_lick_check):
            self.exclude_lick_check.setChecked(edit.exclude_lick)
        self.exclude_lick_check.setEnabled(True)
        with QtCore.QSignalBlocker(self.exclude_reward_check):
            self.exclude_reward_check.setChecked(edit.exclude_reward if is_reward_group else False)
        self.exclude_reward_check.setEnabled(is_reward_group)
        with QtCore.QSignalBlocker(self.note_edit):
            if self.note_edit.text() != edit.note:
                self.note_edit.setText(edit.note)
        self.note_edit.setEnabled(True)
        self.reset_qc_button.setEnabled(not edit.is_empty())

    def _emit_qc_change(self, *_):
        event = self.selected()
        if event is None:
            return
        edit = LickQCEdit(
            exclude_lick=self.exclude_lick_check.isChecked(),
            exclude_reward=self.exclude_reward_check.isChecked() if self.group.currentIndex() == 0 else False,
            note=self.note_edit.text(),
        ).normalized()
        if edit.is_empty():
            self.annotations.pop(event["key"], None)
        else:
            self.annotations[event["key"]] = edit
        self.reset_qc_button.setEnabled(not edit.is_empty())
        self.qc_changed.emit(event["key"], edit)

    def _reset_current_qc(self):
        event = self.selected()
        if event is None:
            return
        with QtCore.QSignalBlocker(self.exclude_lick_check):
            self.exclude_lick_check.setChecked(False)
        with QtCore.QSignalBlocker(self.exclude_reward_check):
            self.exclude_reward_check.setChecked(False)
        with QtCore.QSignalBlocker(self.note_edit):
            self.note_edit.clear()
        self.annotations.pop(event["key"], None)
        self.reset_qc_button.setEnabled(False)
        self.qc_changed.emit(event["key"], LickQCEdit())
        self.qc_flush_requested.emit()

    def _format_summary(self, event: dict) -> str:
        anchor = ("bout onset" if self.group.currentIndex() == 1 else "first lick") if event["onset_s"] is not None else "reward (no detected lick)"
        edit = self.annotations.get(event["key"], LickQCEdit())
        qc_parts = []
        if edit.exclude_lick and edit.exclude_reward:
            qc_parts.append("QC: excluded from lick + reward avg")
        elif edit.exclude_lick:
            qc_parts.append("QC: excluded from lick avg")
        elif edit.exclude_reward:
            qc_parts.append("QC: excluded from reward avg")
        if edit.note:
            qc_parts.append(f'Note: "{edit.note}"')
        extra = (" · " + " · ".join(qc_parts)) if qc_parts else ""
        return (f'{anchor.capitalize()} at {self.center:.6f} s · {event["status"]}{extra}. '
                "Red dot = detected sample; gold = threshold / rewards. Videos above follow the black cursor.")

    def _select(self, *_):
        self.clear_trace()
        event = self.selected()
        self.center = None
        self.previous.setEnabled(self.event_box.currentIndex() > 0)
        self.next.setEnabled(0 <= self.event_box.currentIndex() < len(self.events) - 1)
        self.play.setEnabled(event is not None)
        self._sync_qc_widgets()
        if event is None:
            self.summary.setText("No events for this group. Check the reward source and lick-analysis status.")
            self.requested.emit()
            return
        self.center = event["onset_s"] if event["onset_s"] is not None else event["reward_onset_s"]
        self.summary.setText("Loading event traces…")
        self.requested.emit()

    def display(self, result):
        if self.selected() is None:
            return
        self.clear_trace()
        times, voltage, signals, hit = result
        self.piezo_curve.setData(times, voltage, connect="finite")
        self.fp_plot.legend.clear()
        for color, curve in self.fp_curves.items():
            curve.setData(*signals.get(color, ([], [])), connect="finite")
            if color in signals:
                self.fp_plot.legend.addItem(curve, color.capitalize())
        event = self.selected()
        if event["onset_s"] is not None and hit is not None:
            self.hit.setData([0], [hit])
        low, high = self.center - self.before.value(), self.center + self.after.value()
        for row in self.reward.trials:
            start = row["onset_s"]
            if start + self.reward.params.post_s < low or start - self.reward.params.pre_s > high:
                continue
            region = pg.LinearRegionItem((start - self.reward.params.pre_s - self.center,
                                           start + self.reward.params.post_s - self.center),
                                          movable=False, brush=(235, 168, 60, 25), pen=pg.mkPen(None))
            region.setZValue(-10)
            line = pg.InfiniteLine(start - self.center, pen="#c48b2b")
            for marker in (region, line):
                self.piezo_plot.addItem(marker, ignoreBounds=True)
                self.markers.append(marker)
        self.piezo_plot.setXRange(-self.before.value(), self.after.value(), padding=0)
        for plot in (self.piezo_plot, self.fp_plot):
            plot.enableAutoRange(axis="y", enable=True)
        self.summary.setText(self._format_summary(event))
        if self.isVisible():
            self.seek_requested.emit(self.center)

    def _play(self):
        if self.center is not None:
            self.play_requested.emit(max(0., self.center - self.before.value()),
                                     min(self.duration, self.center + self.after.value()))

    def set_time(self, seconds):
        if self.center is not None:
            for cursor in self.cursors:
                cursor.setValue(seconds - self.center)

    def _clicked(self, event):
        if self.center is None or event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        for plot in (self.piezo_plot, self.fp_plot):
            if plot.vb.sceneBoundingRect().contains(event.scenePos()):
                self.seek_requested.emit(self.center + plot.vb.mapSceneToView(event.scenePos()).x())
                return


class LickWorkspacePanel(W.QWidget):
    """Side-by-side workspace combining lick-aligned averages (left) and event QC (right)."""

    def __init__(self, lick_panel: W.QWidget, qc_panel: LickQCPanel, parent=None):
        super().__init__(parent)
        self.lick_panel = lick_panel
        self.qc_panel = qc_panel
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.splitter = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(lick_panel)
        self.splitter.addWidget(qc_panel)
        self.splitter.setStretchFactor(0, 44)
        self.splitter.setStretchFactor(1, 56)
        self.splitter.setSizes([450, 590])
        layout.addWidget(self.splitter, 1)
