"""Event-by-event inspection using the same native samples as lick detection."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets as W

from .processing import checkpoint
from .rewards import piezo_intervals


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

    def __init__(self, parent=None):
        super().__init__(parent)
        self.reward = self.lick = None
        self.events = []
        self.center = None
        self.duration = 0.
        layout = W.QVBoxLayout(self)
        self.controls = W.QWidget()
        form = W.QGridLayout(self.controls)
        form.setContentsMargins(0, 0, 0, 0)
        self.group = W.QComboBox()
        self.group.addItems(["Reward first licks / missing", "Voluntary bouts / excluded"])
        self.event_box = W.QComboBox()
        self.event_box.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.event_box.setMinimumContentsLength(18)
        self.previous = W.QPushButton("Previous")
        self.next = W.QPushButton("Next")
        self.play = W.QPushButton("Play event")
        self.before, self.after = W.QDoubleSpinBox(), W.QDoubleSpinBox()
        for control, value in ((self.before, 2.), (self.after, 5.)):
            control.setRange(.05, 120)
            control.setSuffix(" s")
            control.setValue(value)
            control.setKeyboardTracking(False)
            control.valueChanged.connect(self._select)
        form.addWidget(self.group, 0, 0, 1, 2)
        form.addWidget(self.event_box, 0, 2, 1, 4)
        for column, control in enumerate((self.previous, self.next, W.QLabel("Before"), self.before,
                                           W.QLabel("After"), self.after)):
            form.addWidget(control, 1, column)
        form.addWidget(self.play, 2, 0, 1, 6)
        layout.addWidget(self.controls)
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setBackground("w")
        self.graphics.setMinimumHeight(210)
        layout.addWidget(self.graphics, 1)
        self.piezo_plot = self.graphics.addPlot(row=0, col=0)
        self.fp_plot = self.graphics.addPlot(row=1, col=0)
        self.fp_plot.setXLink(self.piezo_plot)
        self.piezo_plot.setLabel("left", "Piezo", units="V")
        self.fp_plot.setLabel("left", "Demodulated FP")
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
            plot.addItem(pg.InfiniteLine(0, pen=pg.mkPen("#d43d47", style=QtCore.Qt.PenStyle.DashLine)))
            cursor = pg.InfiniteLine(0, pen="#202a36")
            plot.addItem(cursor, ignoreBounds=True)
            self.cursors.append(cursor)
        for curve in (self.piezo_curve, *self.fp_curves.values()):
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
        self.group.currentIndexChanged.connect(self._populate)
        self.event_box.currentIndexChanged.connect(self._select)
        self.previous.clicked.connect(lambda: self.event_box.setCurrentIndex(max(0, self.event_box.currentIndex() - 1)))
        self.next.clicked.connect(lambda: self.event_box.setCurrentIndex(min(len(self.events) - 1, self.event_box.currentIndex() + 1)))
        self.play.clicked.connect(self._play)
        self.graphics.scene().sigMouseClicked.connect(self._clicked)
        self.clear()

    def clear(self, message="Load a recording and update lick analysis to inspect events."):
        self.reward = self.lick = None
        self.events, self.center = [], None
        with QtCore.QSignalBlocker(self.event_box):
            self.event_box.clear()
        self.clear_trace()
        self.summary.setText(message)
        self.controls.setEnabled(False)

    def clear_trace(self):
        for curve in (self.piezo_curve, self.hit, *self.fp_curves.values()):
            curve.setData([], [])
        for marker in self.markers:
            self.piezo_plot.removeItem(marker)
        self.markers.clear()

    def set_results(self, reward, lick, duration):
        self.reward, self.lick, self.duration = reward, lick, duration
        self.controls.setEnabled(True)
        self.threshold.setValue(reward.params.lick_threshold_v)
        self._populate()

    def _populate(self, *_):
        self.events = []
        if self.reward is not None:
            if self.group.currentIndex() == 0:
                for row in self.reward.trials:
                    onset = self.reward.first_lick_times_s.get(row["trial"])
                    self.events.append({"event": row["trial"], "onset_s": onset,
                                        "reward_onset_s": row["onset_s"], "status": row["lick_status"]})
            elif self.lick is not None:
                self.events = [dict(row, status=row["fp_status"]) for row in self.lick.groups["voluntary_bout"].events]
        with QtCore.QSignalBlocker(self.event_box):
            self.event_box.clear()
            for event in self.events:
                center = event["onset_s"] if event["onset_s"] is not None else event["reward_onset_s"]
                self.event_box.addItem(f'{event["event"]} · {center:.3f} s · {event["status"]}')
        self._select()

    def selected(self):
        index = self.event_box.currentIndex()
        return self.events[index] if 0 <= index < len(self.events) else None

    def _select(self, *_):
        self.clear_trace()
        event = self.selected()
        self.center = None
        self.previous.setEnabled(self.event_box.currentIndex() > 0)
        self.next.setEnabled(0 <= self.event_box.currentIndex() < len(self.events) - 1)
        self.play.setEnabled(event is not None)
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
        anchor = ("bout onset" if self.group.currentIndex() == 1 else "first lick") if event["onset_s"] is not None else "reward (no detected lick)"
        self.summary.setText(f'{anchor.capitalize()} at {self.center:.6f} s · {event["status"]}. '
                             "Red dot = detected sample; gold = threshold / rewards. Videos above follow the black cursor.")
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
