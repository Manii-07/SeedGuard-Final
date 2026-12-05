"""SeatGuard dashboard, guided enrollment, and recovery controls."""

from dataclasses import replace
from time import monotonic

import cv2
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QGraphicsBlurEffect, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QStackedWidget,
    QVBoxLayout, QWidget,
)

from .camera import Camera
from .dashboard import Dashboard
from .enrollment import Enrollment
from .guidance import Guide
from .policy import Decision, Gate, Mode, Observation
from .profile import TEMPLATES_PER_POSE, finish_profile, load_profile, save_profile
from .vision import MATCH_THRESHOLD


COLORS = {
    Mode.LOCKED: "#ffc88a", Mode.VERIFIED: "#c3f299",
    Mode.PRIVATE: "#d1bbff", Mode.RECOVERY: "#9fccff",
}

STYLE = """
QWidget { color: #f4f2fc; background: #141419; font: 10.5pt 'Segoe UI'; }
QLabel { background: transparent; }
QFrame#card { background: #1c1c24; border: 1px solid #333240; border-radius: 18px; }
QWidget#panelBody { background: transparent; }
QFrame#paper { background: #252530; border: 1px solid #3b394a; border-radius: 12px; }
QFrame#stage { background: #111116; border: 1px solid #363544; border-radius: 13px; }
QFrame#guide { background: #2a2340; border: 1px solid #5d4c84; border-radius: 10px; }
QLabel#kicker { color: #c5b8e8; font: 600 9pt 'Segoe UI'; }
QLabel#muted { color: #c2bfce; }
QLabel#small { color: #b3b0c4; font: 9.5pt 'Segoe UI'; }
QLabel#metric { color: #f4f2fc; font: 600 13pt 'Segoe UI'; }
QLabel#section { font: 600 15pt 'Segoe UI'; }
QLabel#heading { font: 700 26pt 'Segoe UI'; }
QLabel#state { font: 700 28pt 'Segoe UI'; }
QLabel#prompt { color: #f6f1ff; font: 700 20pt 'Segoe UI'; }
QLabel#arrow { color: #191526; background: #d6c4ff; border-radius: 16px;
              font: 700 16pt 'Segoe UI'; }
QPushButton { background: #2b2a37; border: 1px solid #464356; border-radius: 8px;
              padding: 9px 13px; font: 600 10pt 'Segoe UI'; }
QPushButton:hover { background: #363345; }
QPushButton:pressed { background: #201e2c; }
QPushButton#primary { background: #d4c2ff; color: #221935; border-color: #d4c2ff; }
QPushButton#primary:hover { background: #e3d7ff; }
QPushButton:disabled { color: #a19bae; background: #252431; border-color: #363444; }
QLineEdit { background: #15141d; border: 1px solid #4b465e; border-radius: 8px; padding: 8px; }
QLineEdit:focus { border: 1px solid #d4c2ff; }
QCheckBox { background: transparent; color: #c9c5d6; spacing: 8px; }
QProgressBar { background: #444057; border: 0; border-radius: 2px; }
QProgressBar::chunk { background: #cfbdff; border-radius: 2px; }
QPushButton[tab="true"] { background: #24232e; border-color: #373545; }
QPushButton[tab="true"]:checked { color: #eadfff; background: #3a2d55; border-color: #725d98; }
QPushButton[tab="true"]:disabled { color: #787489; }
QComboBox { background: #252430; border: 1px solid #48445a; border-radius: 7px; padding: 6px 8px; }
QComboBox QAbstractItemView { background: #252430; selection-background-color: #44355f; }
QTableWidget { background: #17171f; alternate-background-color: #20202b; border: 1px solid #393747;
               border-radius: 7px; gridline-color: #323140; selection-background-color: #43365d;
               selection-color: #f4f2fc; }
QHeaderView::section { background: #292835; color: #d5c9ee; border: 0; border-right: 1px solid #393747;
                        padding: 6px 8px; font: 600 9pt 'Segoe UI'; }
"""


def label(text, style=""):
    result = QLabel(text)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setWordWrap(True)
    result.setObjectName(style)
    return result


def panel():
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(20, 19, 20, 18)
    layout.setSpacing(11)
    return frame, layout


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(340, 230)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image = None
        self.snapshot = None
        self.seat = None
        self.message = "Starting webcam"

    def show_frame(self, snapshot, seat, message=""):
        self.snapshot = snapshot
        self.seat = seat
        self.message = message
        self.image = None
        if snapshot is not None and snapshot.frame is not None:
            rgb = cv2.cvtColor(cv2.flip(snapshot.frame, 1), cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            self.image = QImage(rgb.data, width, height, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        screen = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#111116"))
        painter.drawRoundedRect(screen, 10, 10)

        if self.image is None:
            painter.setPen(QColor("#c2bfce"))
            painter.drawText(screen.adjusted(20, 12, -20, -12),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        scale = min(screen.width() / self.image.width(), screen.height() / self.image.height())
        width, height = scale * self.image.width(), scale * self.image.height()
        viewport = QRectF(screen.center().x() - width / 2, screen.center().y() - height / 2, width, height)
        clip = QPainterPath()
        clip.addRoundedRect(viewport, 8, 8)
        painter.setClipPath(clip)
        painter.drawImage(viewport, self.image)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        def rectangle(x, y, w, h):
            left = 1 - x - w
            return QRectF(viewport.x() + left * width, viewport.y() + y * height, w * width, h * height)

        if self.seat is not None:
            x, y, right, bottom = self.seat.bounds
            painter.setPen(QPen(QColor("#d1bbff"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(rectangle(x, y, right - x, bottom - y))

        for track, box in self.snapshot.tracks:
            if track == self.snapshot.observation.owner_track:
                painter.setPen(QPen(QColor("#84bdd6"), 1.5))
                painter.drawRoundedRect(rectangle(*box), 4, 4)

        for i, face in enumerate(self.snapshot.faces):
            matched = i == self.snapshot.owner_index
            color = "#c3f299" if matched else "#ffc88a"
            rect = rectangle(*face.box)
            painter.setPen(QPen(QColor(color), 2))
            painter.drawRoundedRect(rect, 5, 5)
            if self.seat is not None:
                painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
                name = "Owner" if matched else "Face detected"
                length = painter.fontMetrics().horizontalAdvance(name)
                y = rect.top() - 25 if rect.top() - viewport.top() > 30 else rect.top() + 5
                tag = QRectF(rect.left() + 4, y, length + 15, 21)
                painter.setBrush(QColor("#191820"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(tag, 5, 5)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QColor(color))
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, name)


class CameraMark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(48, 48)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#d4c2ff"))
        painter.drawRoundedRect(QRectF(0, 0, 48, 48), 13, 13)
        pen = QPen(QColor("#261c39"), 2.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(11, 13, 26, 22), 6, 6)
        painter.drawEllipse(QPointF(24, 24), 5.5, 5.5)
        painter.drawPoint(QPointF(32, 18))


class PoseBanner(QFrame):
    """The active direction and capture feedback, centered above the live image."""

    def __init__(self):
        super().__init__()
        self.setObjectName("guide")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 9, 14, 10)
        layout.setSpacing(4)
        self.caption = label("", "kicker")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.caption)
        line = QHBoxLayout()
        line.setSpacing(10)
        self.arrow = label("", "arrow")
        self.arrow.setFixedSize(32, 32)
        self.arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title = label("", "prompt")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        line.addStretch()
        line.addWidget(self.arrow)
        line.addWidget(self.title)
        line.addStretch()
        layout.addLayout(line)
        self.detail = label("", "small")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.detail)
        self.progress = QProgressBar(maximum=TEMPLATES_PER_POSE, textVisible=False)
        self.progress.setFixedHeight(4)
        self.progress.setFixedWidth(116)
        layout.addWidget(self.progress, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.hide()

    def show_guide(self, guide):
        if guide is None:
            self.hide()
            return
        self.caption.setText(f"{guide.caption}  ·  STEP {guide.step} OF 3")
        self.arrow.setText(guide.pose.arrow)
        self.title.setText(guide.pose.title)
        self.detail.setText(guide.detail)
        self.progress.setVisible(guide.progress is not None)
        if guide.progress is not None:
            self.progress.setValue(guide.progress)
        self.show()


class Window(QMainWindow):
    def __init__(self, camera_index=0, demo=False, testing=False, sample_set=False):
        super().__init__()
        self.demo = demo
        self.profile = None if demo else load_profile()
        self.camera = None if demo else Camera(camera_index, self.profile)
        self.gate = Gate()
        self.enrollment = None
        self.last_timestamp = None
        self.failures = 0
        self.pin_wait_until = 0.0
        self.demo_start = monotonic()
        self.setWindowTitle("SeatGuard · Computer Vision")
        self.resize(1160, 720)
        self.setMinimumSize(860, 610)
        self._build()
        self._render(Decision(Mode.LOCKED, "Face enrollment required" if not self.profile and not demo else "Waiting for the face check"))
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self._refresh)
        self.timer.start()
        if testing:
            self._show_testing()
        if sample_set:
            self.dashboard.run_sample_set()

    def _build(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(24, 19, 24, 14)
        layout.setSpacing(14)

        header = QHBoxLayout()
        header.setSpacing(12)
        header.addWidget(CameraMark())
        title = QVBoxLayout()
        title.setSpacing(0)
        title.addWidget(label("SeatGuard", "heading"))
        title.addWidget(label("Desk access and privacy", "muted"))
        header.addLayout(title, 1)
        self.camera_status = label("", "kicker")
        self.camera_status.setWordWrap(False)
        self.workspace_tab = QPushButton("Workspace", checkable=True, checked=True)
        self.testing_tab = QPushButton("Testing && Results", checkable=True)
        for tab in (self.workspace_tab, self.testing_tab):
            tab.setProperty("tab", True)
            header.addWidget(tab, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.workspace_tab.clicked.connect(self._show_workspace)
        self.testing_tab.clicked.connect(self._show_testing)
        header.addWidget(self.camera_status, alignment=Qt.AlignmentFlag.AlignVCenter)
        self._set_camera_status("Simulated input" if self.demo else "Starting camera")
        layout.addLayout(header)

        self.screens = QStackedWidget()
        self.screens.setObjectName("panelBody")
        layout.addWidget(self.screens, 1)
        self.workspace = QWidget()
        self.workspace.setObjectName("panelBody")
        self.screens.addWidget(self.workspace)
        self.dashboard = Dashboard(Preview(), PoseBanner(), self.demo)
        self.screens.addWidget(self.dashboard)

        columns = QHBoxLayout(self.workspace)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(14)
        camera_card, camera = panel()
        access_card, access = panel()
        access_card.setMinimumWidth(320)
        columns.addWidget(camera_card, 3)
        columns.addWidget(access_card, 2)

        camera_header = QHBoxLayout()
        camera_header.addWidget(label("Camera preview", "section"))
        camera_header.addStretch()
        camera_header.addWidget(label("Mirrored preview", "small") if not self.demo else label("Simulation", "small"))
        camera.addLayout(camera_header)
        stage = QFrame()
        stage.setObjectName("stage")
        stage_layout = QVBoxLayout(stage)
        stage_layout.setContentsMargins(8, 8, 8, 8)
        stage_layout.setSpacing(6)
        self.pose_banner = PoseBanner()
        stage_layout.addWidget(self.pose_banner)
        self.preview = Preview()
        stage_layout.addWidget(self.preview, 1)
        camera.addWidget(stage, 1)

        self.telemetry = label("", "small")
        self.telemetry.setVisible(False)
        camera.addWidget(self.telemetry)
        self.metric_row = QWidget()
        self.metric_row.setObjectName("panelBody")
        metrics = QHBoxLayout(self.metric_row)
        metrics.setContentsMargins(3, 0, 3, 0)
        self.metric_values = []
        for name in ("Faces", "Face match", "Liveness", "Frame analysis"):
            group = QVBoxLayout()
            group.setSpacing(2)
            group.addWidget(label(name, "small"))
            value = label("—", "metric")
            group.addWidget(value)
            metrics.addLayout(group, 1)
            self.metric_values.append(value)
        camera.addWidget(self.metric_row)

        access.addWidget(label("WORKSPACE", "kicker"))
        self.state = label("", "state")
        access.addWidget(self.state)
        self.reason = label("", "muted")
        self.reason.setMinimumHeight(43)
        access.addWidget(self.reason)

        self.pages = QStackedWidget()
        self.pages.setObjectName("panelBody")
        access.addWidget(self.pages, 1)
        self.lock_page = self._locked_page()
        self.workspace_page = self._workspace_page()
        self.enroll_page = self._enrollment_page()
        for page in (self.lock_page, self.workspace_page, self.enroll_page):
            self.pages.addWidget(page)

        toolbar = QHBoxLayout()
        self.setup_button = QPushButton("Enroll owner")
        self.setup_button.setObjectName("primary")
        self.setup_button.clicked.connect(self._start_enrollment)
        self.pin_button = QPushButton("Recovery PIN")
        self.pin_button.clicked.connect(self._recover)
        self.lock_button = QPushButton("Lock")
        self.lock_button.clicked.connect(self._lock_now)
        toolbar.addWidget(self.setup_button)
        toolbar.addWidget(self.pin_button)
        toolbar.addStretch(1)
        toolbar.addWidget(self.lock_button)
        access.addLayout(toolbar)
        self.privacy_switch = QCheckBox("Blur when someone approaches")
        self.privacy_switch.setChecked(True)
        access.addWidget(self.privacy_switch)

        footer = "Simulation uses sample observations" if self.demo else "Camera stays local. No video is saved."
        layout.addWidget(label(footer, "small"))

    def _show_workspace(self):
        if self.screens.currentWidget() is self.dashboard:
            self.dashboard.cancel()
            self.gate.lock(monotonic())
            self._render(Decision(Mode.LOCKED, "Waiting for the face check" if self.profile or self.demo
                                  else "Face enrollment required"))
            self.last_timestamp = None
        self.screens.setCurrentWidget(self.workspace)
        self.workspace_tab.setChecked(True)
        self.testing_tab.setChecked(False)

    def _show_testing(self):
        self.screens.setCurrentWidget(self.dashboard)
        self.workspace_tab.setChecked(False)
        self.testing_tab.setChecked(True)

    def _set_camera_status(self, message, active=False):
        display = f"●  {message}"
        if self.camera_status.text() == display:
            return
        self.camera_status.setText(display)
        color = "#c3f299" if active else "#d2c3f3"
        self.camera_status.setStyleSheet(
            f"color: {color}; background: #24232e; border: 1px solid #403b51;"
            "border-radius: 13px; padding: 6px 11px;"
        )

    def _camera_metrics(self, issue="", values=None):
        self.telemetry.setText(issue)
        self.telemetry.setVisible(bool(issue))
        self.metric_row.setVisible(not issue)
        if values is not None:
            for field, value in zip(self.metric_values, values):
                field.setText(value)

    def _body(self):
        page = QWidget()
        page.setObjectName("panelBody")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        return page, layout

    def _locked_page(self):
        page, layout = self._body()
        detail = QFrame()
        detail.setObjectName("paper")
        content = QVBoxLayout(detail)
        content.setContentsMargins(16, 14, 16, 14)
        content.addWidget(label("Access required", "section"))
        self.lock_help = label("", "small")
        content.addWidget(self.lock_help)
        layout.addWidget(detail)
        layout.addStretch(1)
        return page

    def _workspace_page(self):
        page, layout = self._body()
        self.private_notice = label("Notes are hidden until access is clear.", "small")
        self.private_notice.hide()
        layout.addWidget(self.private_notice)
        paper = QFrame()
        paper.setObjectName("paper")
        notes = QVBoxLayout(paper)
        notes.setContentsMargins(16, 14, 16, 14)
        notes.addWidget(label("DEMO WORKSPACE", "kicker"))
        notes.addWidget(label("Private project notes", "section"))
        notes.addWidget(label("Next session", "small"))
        notes.addWidget(label("Review the seat-swap clips and compare liveness results.", "muted"))
        self.blur = QGraphicsBlurEffect(paper)
        self.blur.setBlurRadius(40)
        self.blur.setEnabled(False)
        paper.setGraphicsEffect(self.blur)
        layout.addWidget(paper)
        layout.addStretch(1)
        return page

    def _enrollment_page(self):
        page, layout = self._body()
        self.capture_progress = label("", "section")
        layout.addWidget(self.capture_progress)
        self.capture_total = QProgressBar(maximum=3 * TEMPLATES_PER_POSE, textVisible=False)
        self.capture_total.setFixedHeight(5)
        layout.addWidget(self.capture_total)
        self.pin_first = QLineEdit(placeholderText="New recovery PIN · 6 to 10 digits", maxLength=10)
        self.pin_second = QLineEdit(placeholderText="Confirm recovery PIN", maxLength=10)
        for field in (self.pin_first, self.pin_second):
            field.setEchoMode(QLineEdit.EchoMode.Password)
            layout.addWidget(field)
        buttons = QHBoxLayout()
        self.save_button = QPushButton("Save owner")
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self._finish_enrollment)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self._cancel_enrollment)
        buttons.addWidget(self.save_button)
        buttons.addWidget(cancel)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        layout.addStretch(1)
        return page

    def _start_enrollment(self):
        if self.profile is not None and not self._verify_pin("Authorize setup"):
            return
        self.enrollment = Enrollment()
        self.testing_tab.setEnabled(False)
        self.pin_first.clear()
        self.pin_second.clear()
        self.gate.lock(monotonic())
        self.camera.set_profile(None)
        self.last_timestamp = None
        self._show_enrollment("Sit normally and look at the camera. Samples capture automatically.")

    def _show_enrollment(self, message):
        enrollment = self.enrollment
        total = sum(map(len, enrollment.samples))
        self.state.setText("Owner setup")
        self.state.setStyleSheet("color: #d4c2ff")
        self.reason.setText("Face capture in progress" if not enrollment.complete else "Set a recovery PIN to finish")
        self.capture_progress.setText(f"{total} of {3 * TEMPLATES_PER_POSE} samples captured")
        self.capture_total.setValue(total)
        self.pages.setCurrentWidget(self.enroll_page)
        for field in (self.pin_first, self.pin_second, self.save_button):
            field.setVisible(enrollment.complete)
        guide = None
        if enrollment.target is not None:
            step = enrollment.pose
            guide = Guide(enrollment.target, step + 1, message, "OWNER ENROLLMENT", len(enrollment.samples[step]))
        self.pose_banner.show_guide(guide)
        self.setup_button.hide()
        self.pin_button.hide()
        self.lock_button.hide()
        self.privacy_switch.hide()

    def _finish_enrollment(self):
        pin = self.pin_first.text()
        if pin != self.pin_second.text():
            QMessageBox.warning(self, "Recovery PIN", "The two PINs need to match.")
            return
        try:
            profile = finish_profile(*self.enrollment.result(), pin)
            save_profile(profile)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Owner setup", str(error))
            return
        self.profile = profile
        self._cancel_enrollment()

    def _cancel_enrollment(self):
        self.enrollment = None
        self.testing_tab.setEnabled(True)
        self.pin_first.clear()
        self.pin_second.clear()
        self.camera.set_profile(self.profile)
        self.last_timestamp = None
        self.gate.lock(monotonic())
        self._render(Decision(Mode.LOCKED, "Look at the webcam" if self.profile else "Face enrollment required"))

    def _verify_pin(self, purpose):
        now = monotonic()
        if now < self.pin_wait_until:
            QMessageBox.warning(self, purpose, f"Try again in {int(self.pin_wait_until - now) + 1} seconds.")
            return False
        pin, ok = QInputDialog.getText(self, purpose, "Enter your separate recovery PIN", QLineEdit.EchoMode.Password)
        if not ok:
            return False
        if self.profile.check_pin(pin):
            self.failures = 0
            return True
        self.failures += 1
        hint = "That PIN did not match."
        if self.failures >= 5:
            self.pin_wait_until = monotonic() + 30
            self.failures = 0
            hint = "Too many incorrect attempts. Try again in 30 seconds."
        QMessageBox.warning(self, purpose, hint)
        return False

    def _recover(self):
        if self.profile is not None and self._verify_pin("Recovery PIN"):
            self._render(self.gate.recover(monotonic()))

    def _lock_now(self):
        now = monotonic()
        self.gate.lock(now)
        self.gate.retry_after = now + 4
        self._render(Decision(Mode.LOCKED, "Manual lock · face unlock paused briefly"))

    def _refresh(self):
        now = monotonic()
        if self.screens.currentWidget() is self.dashboard:
            snapshot = self.camera.latest() if self.camera is not None else None
            self.dashboard.update_trial(now, snapshot, self.profile)
            if not self.demo:
                self._set_camera_status("Camera live" if self.dashboard.camera_ready else "Check camera",
                                        self.dashboard.camera_ready)
            return
        if self.demo:
            self._refresh_demo(now)
            return
        snapshot = self.camera.latest()
        if snapshot is None or now - snapshot.timestamp > 1.8:
            issue = "Camera waiting for frames" if snapshot is None else "Camera stalled · waiting for a fresh frame"
            if snapshot is not None and snapshot.observation.camera_issue:
                issue = snapshot.observation.camera_issue
            self.preview.show_frame(None, None, issue)
            self._set_camera_status("Starting camera" if snapshot is None else "Camera unavailable")
            self._camera_metrics(issue)
            if self.enrollment is not None:
                self._show_enrollment(issue)
            elif self.profile is not None:
                self._render(self.gate.tick(now, Observation(camera_issue=issue)))
            return

        if self.last_timestamp == snapshot.timestamp:
            if self.gate.mode == Mode.RECOVERY and now >= self.gate.recovery_until:
                self._render(self.gate.tick(now, Observation(camera_issue="Recovery expired · checking camera")))
            return
        self.last_timestamp = snapshot.timestamp
        obs = snapshot.observation
        if self.enrollment is not None:
            self._show_enrollment(self.enrollment.capture(snapshot))
        elif self.profile is not None:
            if not self.privacy_switch.isChecked() and obs.nearby_bystander:
                obs = replace(obs, nearby_bystander=False)
            self._render(self.gate.tick(now, obs))
        seat = self.profile.seat if self.profile and self.enrollment is None else None
        self.preview.show_frame(snapshot, seat, obs.camera_issue)
        self._set_camera_status("Check camera" if obs.camera_issue else "Camera live", not obs.camera_issue)
        face_score = f"{snapshot.similarity:.2f}" if snapshot.similarity is not None and snapshot.similarity >= 0 else "—"
        live_score = f"{obs.live:.2f}" if obs.live is not None else "—"
        if face_score != "—":
            self.metric_values[1].setToolTip(f"Face match threshold {MATCH_THRESHOLD:.2f}")
        self._camera_metrics(obs.camera_issue, (
            str(len(snapshot.faces)), face_score, live_score, f"{snapshot.processing_ms:.0f} ms",
        ))

    def _refresh_demo(self, now):
        from .demo import scene

        name, observation = scene(now - self.demo_start)
        self.preview.show_frame(None, None, name)
        self._camera_metrics("Playback cycles through owner arrival, privacy blur, occlusion and camera cover.")
        self._render(self.gate.tick(now, observation))

    def _render(self, decision):
        self.state.setText(decision.mode.value)
        self.state.setStyleSheet(f"color: {COLORS[decision.mode]}")
        self.reason.setText(decision.reason)
        self.pose_banner.show_guide(decision.guide)
        locked = decision.mode == Mode.LOCKED
        private = decision.mode == Mode.PRIVATE
        self.blur.setEnabled(private)
        self.private_notice.setVisible(private)
        self.pages.setCurrentWidget(self.lock_page if locked else self.workspace_page)
        self.lock_help.setText(
            "This demo is cycling through simulated webcam observations." if self.demo
            else "Face the camera from the calibrated seat, or use your separate recovery PIN." if self.profile
            else "Choose Enroll owner and follow the three poses before trying face unlock."
        )
        self.setup_button.setText("Redo enrollment" if self.profile else "Enroll owner")
        self.setup_button.setVisible(not self.demo)
        self.pin_button.setVisible(self.profile is not None)
        self.lock_button.setVisible((self.profile is not None or self.demo) and not locked)
        self.privacy_switch.show()

    def closeEvent(self, event):
        self.timer.stop()
        if self.camera is not None:
            self.camera.close()
        super().closeEvent(event)
