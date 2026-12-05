"""Live A/B comparison, trial history, and CSV export in the desktop app."""

from collections import deque
from math import ceil
from pathlib import Path
from time import monotonic

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .profile import ROOT
from .trials import Comparison, LABELS, VARIANTS, export_trials, record_trial, simulated_observation


SHORT_NAMES = ("Face only", "+ Tracking", "+ Liveness")
STATUS_COLORS = {"Accepted": "#c3f299", "Rejected": "#ffc88a", "Invalid": "#c4b8de"}


def text(value, style=""):
    label = QLabel(value)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setObjectName(style)
    label.setWordWrap(True)
    return label


def card():
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 13, 16, 13)
    layout.setSpacing(7)
    return frame, layout


class Dashboard(QWidget):
    def __init__(self, preview, pose_banner, simulated=False):
        super().__init__()
        self.setObjectName("panelBody")
        self.preview = preview
        self.preview.setMinimumSize(245, 110)
        self.banner = pose_banner
        self.simulated = simulated
        self.trials = []
        self.sample_set = deque()
        self.comparison = None
        self.label = None
        self.deadline = None
        self.duration = 12.0
        self.last_preview_at = None
        self.camera_ready = False
        self.enrolled = False
        self._build()
        self._controls()

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        overview = QHBoxLayout()
        overview.setSpacing(10)
        preview_card, live = card()
        live.addWidget(text("Simulated input" if self.simulated else "Trial camera", "section"))
        live.addWidget(self.banner)
        live.addWidget(self.preview, 1)
        if self.simulated:
            self.preview.show_frame(None, None, "Ready to run the four sample trials")
        overview.addWidget(preview_card, 4)

        controls_card, controls = card()
        controls.addWidget(text("Live trials" if not self.simulated else "Sample trials", "section"))
        controls.addWidget(text("All three versions receive the same frames." if not self.simulated else
                                "These results use simulated observations.", "small"))
        fields = QHBoxLayout()
        choices = QVBoxLayout()
        choices.addWidget(text("What the camera sees", "small"))
        self.source = QComboBox()
        for key, label in LABELS.items():
            self.source.addItem(label, key)
        choices.addWidget(self.source)
        fields.addLayout(choices, 3)
        self.duration_field = QWidget()
        self.duration_field.setObjectName("panelBody")
        length = QVBoxLayout(self.duration_field)
        length.setContentsMargins(0, 0, 0, 0)
        length.addWidget(text("Trial length", "small"))
        self.length = QComboBox()
        for duration in (8, 12, 16, 20):
            self.length.addItem(f"{duration} seconds", duration)
        self.length.setCurrentIndex(1)
        length.addWidget(self.length)
        fields.addWidget(self.duration_field, 2)
        self.duration_field.setVisible(not self.simulated)
        controls.addLayout(fields)

        actions = QHBoxLayout()
        self.start_button = QPushButton("Start trial")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self._start_or_stop)
        actions.addWidget(self.start_button)
        self.samples_button = QPushButton("Run sample set")
        self.samples_button.setVisible(self.simulated)
        self.samples_button.clicked.connect(self.run_sample_set)
        actions.addWidget(self.samples_button)
        actions.addStretch(1)
        controls.addLayout(actions)
        self.indicator = QProgressBar(maximum=100, textVisible=False)
        self.indicator.setFixedHeight(5)
        controls.addWidget(self.indicator)
        self.notice = text("", "small")
        self.notice.setMinimumHeight(31)
        controls.addWidget(self.notice)
        controls.addStretch()
        overview.addWidget(controls_card, 5)
        layout.addLayout(overview, 3)

        result_card, results = card()
        top = QHBoxLayout()
        top.addWidget(text("Results", "section"))
        top.addStretch()
        self.sample_count = text("0 completed", "small")
        top.addWidget(self.sample_count)
        self.export_button = QPushButton("Export CSV")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._save_csv)
        top.addWidget(self.export_button)
        results.addLayout(top)

        stats = QHBoxLayout()
        self.totals = []
        for name, full_name in zip(SHORT_NAMES, VARIANTS):
            metric = QFrame()
            metric.setObjectName("paper")
            metric.setToolTip(full_name)
            group = QVBoxLayout(metric)
            group.setContentsMargins(9, 4, 9, 5)
            group.setSpacing(2)
            group.addWidget(text(name, "kicker"))
            score = text("—", "small")
            group.addWidget(score)
            self.totals.append(score)
            stats.addWidget(metric, 1)
        results.addLayout(stats)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("Trial", *SHORT_NAMES))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(29)
        self.table.setMinimumHeight(110)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        for column, variant in enumerate(VARIANTS, 1):
            self.table.horizontalHeaderItem(column).setToolTip(variant)
        self.table.itemSelectionChanged.connect(self._selected_trial)
        results.addWidget(self.table, 1)
        self.description = text("Select a completed trial to see why each version made its decision.", "small")
        results.addWidget(self.description)
        layout.addWidget(result_card, 4)

    def run_sample_set(self):
        if not self.simulated or self.comparison is not None:
            return
        self.sample_set = deque(LABELS)
        self._begin_next_sample(monotonic())

    def _begin_next_sample(self, now):
        if self.sample_set:
            self._begin(now, self.sample_set.popleft(), duration=1.65, countdown=0)

    def _start_or_stop(self):
        now = monotonic()
        if self.comparison is not None:
            self.sample_set.clear()
            if now < self.comparison.started:
                self.cancel("Countdown cancelled.")
            else:
                self._finish(now)
        elif self.simulated or (self.enrolled and self.camera_ready):
            self._begin(now, self.source.currentData(),
                        duration=1.65 if self.simulated else self.length.currentData(),
                        countdown=0 if self.simulated else 3)

    def _begin(self, now, label, duration, countdown):
        self.label = label
        self.duration = duration
        self.comparison = Comparison(now + countdown)
        self.deadline = self.comparison.started + duration
        self.source.setCurrentIndex(self.source.findData(label))
        self.indicator.setValue(0)
        self.notice.setText("Get the subject ready." if countdown else f"Recording {LABELS[label].lower()}.")
        self._controls(now)

    def cancel(self, message="Trial cancelled when you returned to Workspace."):
        if self.comparison is None:
            return
        self.comparison = None
        self.sample_set.clear()
        self.banner.show_guide(None)
        self.notice.setText(message)
        self.indicator.setValue(0)
        self._controls()
        self._show_counts()

    def update_trial(self, now, snapshot=None, profile=None):
        self.enrolled = profile is not None
        recent = snapshot is not None and now - snapshot.timestamp < 1.8
        issue = snapshot.observation.camera_issue if recent else "Waiting for camera frames"
        self.camera_ready = recent and snapshot.frame is not None and not issue
        if not self.simulated:
            if recent:
                if snapshot.timestamp != self.last_preview_at:
                    self.preview.show_frame(snapshot, profile.seat if profile else None, issue)
                    self.last_preview_at = snapshot.timestamp
            elif self.last_preview_at is not None:
                self.preview.show_frame(None, None, issue)
                self.last_preview_at = None

        trial = self.comparison
        if trial is None:
            if not self.trials and not self.simulated:
                self.notice.setText("Enroll the owner in Workspace to start testing." if not self.enrolled else
                                    issue if not self.camera_ready else "Choose a subject and start a trial.")
            self._controls(now)
            return
        if now < trial.started:
            self.notice.setText(f"Starting in {ceil(trial.started - now)} s · get {LABELS[self.label].lower()} ready")
            return
        self._controls(now)
        if self.simulated:
            sample_time = min(now, self.deadline)
            observation, score = simulated_observation(self.label, sample_time - trial.started)
            trial.observe(sample_time, observation, score)
            self.preview.show_frame(None, None, LABELS[self.label])
        elif recent and snapshot.timestamp <= self.deadline:
            trial.observe(snapshot.timestamp, snapshot.observation, snapshot.similarity)
        self.banner.show_guide(trial.full_guide)
        for field, result, label in zip(self.totals, trial.results, SHORT_NAMES):
            status = "Accepting now" if result.accepted_now else "Locked or hidden"
            field.setText(f"{status} · {result.first_unlock_s:.2f} s first unlock" if result.first_unlock_s is not None
                          else status)
            field.setToolTip(f"{label}: {result.current_reason}")
        self.indicator.setValue(round(100 * min(1, (now - trial.started) / self.duration)))

        if now >= self.deadline:
            self._finish(self.deadline)
            self._begin_next_sample(now)
        else:
            self.notice.setText(f"{LABELS[self.label]} · {ceil(self.deadline - now)} s left · "
                                f"{trial.usable} usable frames")

    def _controls(self, now=None):
        running = self.comparison is not None
        if now is None:
            now = monotonic()
        self.source.setEnabled(not running)
        self.length.setEnabled(not running and not self.simulated)
        self.samples_button.setEnabled(not running)
        self.start_button.setEnabled(running or self.simulated or (self.enrolled and self.camera_ready))
        if not running:
            self.start_button.setText("Run sample" if self.simulated else "Start trial")
        else:
            self.start_button.setText("Cancel countdown" if now < self.comparison.started else "Finish trial")

    def _finish(self, end):
        number = len(self.trials) + 1
        trial = record_trial(number, self.label, "simulation" if self.simulated else "live camera", end, self.comparison)
        self.trials.append(trial)
        self.comparison = None
        self.banner.show_guide(None)
        self.indicator.setValue(100)
        self._controls()
        self.notice.setText(f"Trial {number} recorded · {trial.comparison.usable} usable frames" if trial.valid else
                            f"Trial {number} invalid · too few usable camera frames")
        self._add_result(trial)

    def _add_result(self, trial):
        row = self.table.rowCount()
        self.table.insertRow(row)
        subject = QTableWidgetItem(f"{trial.number}  {LABELS[trial.label]}")
        subject.setToolTip(f"Expected to {trial.expected.lower()} · {trial.source}")
        self.table.setItem(row, 0, subject)
        for index, item in enumerate(trial.comparison.results, 1):
            verdict = trial.verdict(item)
            timing = f" · {item.first_unlock_s:.2f} s" if item.first_unlock_s is not None else ""
            cell = QTableWidgetItem(verdict + timing)
            cell.setForeground(QColor(STATUS_COLORS[verdict]))
            cell.setToolTip(item.reason)
            self.table.setItem(row, index, cell)
        self.table.selectRow(row)
        self.table.scrollToBottom()
        self.sample_count.setText(f"{len(self.trials)} completed")
        self.export_button.setEnabled(True)
        self._show_counts()

    def _show_counts(self):
        valid = [entry for entry in self.trials if entry.valid]
        owners = sum(entry.expected == "Accept" for entry in valid)
        others = len(valid) - owners
        for index, field in enumerate(self.totals):
            field.setToolTip("Errors across completed, usable trials")
            false_accept = sum(entry.expected == "Reject" and entry.comparison.results[index].first_unlock_s is not None
                               for entry in valid)
            false_reject = sum(entry.expected == "Accept" and entry.comparison.results[index].first_unlock_s is None
                               for entry in valid)
            accept_rate = f"{false_accept}/{others}" if others else "—"
            reject_rate = f"{false_reject}/{owners}" if owners else "—"
            field.setText(f"{accept_rate} false accepts  ·  {reject_rate} false rejects" if valid else "—")

    def _selected_trial(self):
        row = self.table.currentRow()
        if not 0 <= row < len(self.trials):
            return
        trial = self.trials[row]
        if not trial.valid:
            self.description.setText("Too few usable observations. This trial is excluded from the comparison counts.")
            return
        parts = []
        for name, result in zip(SHORT_NAMES, trial.comparison.results):
            reason = result.reason
            lock = f" · locked at {result.first_lock_s:.2f} s" if result.first_lock_s is not None else ""
            parts.append(f"{name}: {reason}{lock}")
        self.description.setText(f"Expected to {trial.expected.lower()}. " + "  |  ".join(parts))

    def _save_csv(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export trial results", str(ROOT / "seatguard-trials.csv"), "CSV files (*.csv)"
        )
        if not filename:
            return
        try:
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix(".csv")
            export_trials(path, self.trials)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "CSV export", str(error))
            return
        self.notice.setText(f"Exported {len(self.trials)} trials to {path.name}")
