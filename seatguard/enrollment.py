"""Collect sharp owner templates from three poses and calibrate the seat."""

from statistics import median

import numpy as np

from .guidance import Pose
from .profile import TEMPLATES_PER_POSE, Seat


POSES = (Pose.STRAIGHT, Pose.LEFT, Pose.RIGHT)
MIN_TURN = 0.14
MAX_TURN = 0.66


class Enrollment:
    def __init__(self):
        self.samples = [[], [], []]
        self.seat_samples = []
        self.center_yaw = []
        self.last_sample = None

    @property
    def complete(self):
        return all(len(group) == TEMPLATES_PER_POSE for group in self.samples)

    @property
    def pose(self):
        return next((i for i, group in enumerate(self.samples) if len(group) < TEMPLATES_PER_POSE), 3)

    @property
    def target(self):
        return None if self.complete else POSES[self.pose]

    def capture(self, snapshot):
        pose = self.pose
        if self.complete:
            return "Face samples captured."
        target = POSES[pose]
        if snapshot.observation.camera_issue:
            return snapshot.observation.camera_issue
        if not snapshot.faces:
            return "Face out of view. Keep both eyes visible in the camera."
        if len(snapshot.faces) != 1:
            return "Keep one face visible in the camera."

        face = snapshot.faces[0]
        if not face.enrollable:
            if face.light < 42:
                return "Add light in front of your face."
            if face.pixels[2] < 76:
                return "Move a little closer to the camera."
            return "Hold still so the camera can get a sharp image."
        x, y, w, h = face.box
        cx, cy = x + w / 2, y + h / 2
        if not (0.16 < cx < 0.84 and 0.14 < cy < 0.79 and 0.10 <= w < 0.63):
            return "Sit in your normal position with your whole face inside the preview."

        neutral = median(self.center_yaw) if self.center_yaw else 0.0
        if target == Pose.STRAIGHT:
            if abs(face.yaw) > 0.20:
                return "Bring your nose back to center and face the camera."
        else:
            turn = (face.yaw - neutral) * target.value
            if turn < MIN_TURN:
                return "Follow the arrow with a small head turn. Keep both eyes in view."
            if turn > MAX_TURN:
                return "Turn back a little until both eyes are visible."
        if self.last_sample is not None and snapshot.timestamp - self.last_sample < 0.30:
            return "Hold this position while the camera captures."
        if self.samples[0]:
            matches = np.asarray(self.samples[0], dtype=np.float32) @ face.vector
            if float(matches.max()) < 0.44:
                return "Use the same face for all poses and turn a little less."

        self.last_sample = snapshot.timestamp
        self.samples[pose].append(tuple(map(float, face.vector)))
        if pose == 0:
            self.seat_samples.append((cx, cy, w))
            self.center_yaw.append(face.yaw)
        if self.complete:
            return "Face capture complete. Choose a recovery PIN."
        if self.pose != pose:
            return "Follow the new arrow and keep both eyes visible."
        return "Hold this position while the camera captures."

    def result(self):
        if not self.complete:
            raise ValueError("Complete all three face poses first.")
        seat = Seat(*map(median, zip(*self.seat_samples)))
        templates = tuple(vector for group in self.samples for vector in group)
        return seat, templates, median(self.center_yaw)
