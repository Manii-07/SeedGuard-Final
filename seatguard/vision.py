"""OpenCV models and the conversion from video frames to policy observations."""

import math
import os
import sys
from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np
import supervision as sv

from .policy import Observation
from .profile import MODEL_DIR


MATCH_THRESHOLD = 0.47


@dataclass(frozen=True)
class Face:
    box: tuple
    pixels: tuple
    vector: np.ndarray | None
    yaw: float
    light: float
    sharpness: float

    @property
    def enrollable(self):
        return self.vector is not None and self.pixels[2] >= 76 and self.light >= 42 and self.sharpness >= 40


@dataclass(frozen=True)
class Snapshot:
    frame: np.ndarray | None
    timestamp: float
    observation: Observation
    faces: tuple = ()
    owner_index: int | None = None
    tracks: tuple = ()
    similarity: float | None = None
    processing_ms: float = 0.0


class PersonDetector:
    SIZE = 416

    def __init__(self, model):
        self.net = cv2.dnn.readNetFromONNX(str(model))
        grids = []
        strides = []
        for stride in (8, 16, 32):
            cells = self.SIZE // stride
            y, x = np.indices((cells, cells))
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            strides.append(np.full((cells * cells, 1), stride))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)

    def detect(self, frame):
        height, width = frame.shape[:2]
        factor = self.SIZE / max(height, width)
        scaled_width, scaled_height = round(width * factor), round(height * factor)
        padded = np.full((self.SIZE, self.SIZE, 3), 114, dtype=np.uint8)
        padded[:scaled_height, :scaled_width] = cv2.resize(frame, (scaled_width, scaled_height))
        self.net.setInput(cv2.dnn.blobFromImage(padded))
        predictions = self.net.forward()[0]
        scores = predictions[:, 4] * predictions[:, 5]
        mask = scores > 0.16
        if not np.any(mask):
            return sv.Detections.empty()
        centers = (predictions[mask, :2] + self.grid[mask]) * self.strides[mask]
        sizes = np.exp(predictions[mask, 2:4]) * self.strides[mask]
        boxes = np.column_stack((centers - sizes / 2, sizes)) / factor
        scores = scores[mask]
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.16, 0.50)
        if len(keep) == 0:
            return sv.Detections.empty()
        keep = np.asarray(keep).reshape(-1)
        boxes = boxes[keep]
        corners = np.column_stack((boxes[:, :2], boxes[:, :2] + boxes[:, 2:]))
        corners = np.clip(corners, 0, (width, height, width, height))
        valid = (corners[:, 2] - corners[:, 0] >= 24) & (corners[:, 3] - corners[:, 1] >= 35)
        return sv.Detections(xyxy=corners[valid], confidence=scores[keep][valid])


class Vision:
    def __init__(self, models=MODEL_DIR):
        files = {name: models / (name + ".onnx") for name in ("yunet", "sface", "minifas", "yolox")}
        missing = [path.name for path in files.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing model files in models/: {', '.join(missing)}")
        cv2.setNumThreads(max(1, min(os.cpu_count() or 2, 4)))
        self.detector = cv2.FaceDetectorYN.create(str(files["yunet"]), "", (640, 480), 0.80, 0.3, 60)
        self.recognizer = cv2.FaceRecognizerSF.create(str(files["sface"]), "")
        self.liveness = cv2.dnn.readNetFromONNX(str(files["minifas"]))
        self.person_detector = PersonDetector(files["yolox"])
        self.tracker = sv.ByteTrack(track_activation_threshold=0.29, lost_track_buffer=15, frame_rate=8)
        self.profile = None
        self.references = None
        self.owner_track = None

    def set_profile(self, profile):
        self.profile = profile
        self.references = np.asarray(profile.templates, dtype=np.float32) if profile else None
        self.tracker.reset()
        self.owner_track = None

    def faces(self, frame):
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, found = self.detector.detect(frame)
        if found is None:
            return ()
        output = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for row in found:
            x, y, w, h = row[:4].astype(float)
            x1, y1 = max(0, round(x)), max(0, round(y))
            x2, y2 = min(width, round(x + w)), min(height, round(y + h))
            roi = gray[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            light = float(roi.mean())
            sharpness = float(cv2.Laplacian(roi, cv2.CV_32F).var())
            eye_distance = max(1.0, abs(float(row[4] - row[6])))
            yaw = (float(row[8]) - float(row[4] + row[6]) / 2.0) / eye_distance
            vector = None
            if w >= 47 and light >= 24:
                aligned = self.recognizer.alignCrop(frame, row)
                features = self.recognizer.feature(aligned).ravel().copy()
                length = np.linalg.norm(features)
                if math.isfinite(length) and length > 0:
                    vector = features / length
            output.append(Face((x / width, y / height, w / width, h / height),
                               (x, y, w, h), vector, yaw, light, sharpness))
        return tuple(output)

    def live_score(self, frame, box):
        height, width = frame.shape[:2]
        x, y, w, h = box
        scale = min(2.7, width / w, height / h)
        crop_w, crop_h = w * scale, h * scale
        x1 = round(max(0, min(x + w / 2 - crop_w / 2, width - crop_w)))
        y1 = round(max(0, min(y + h / 2 - crop_h / 2, height - crop_h)))
        crop = frame[y1:round(y1 + crop_h), x1:round(x1 + crop_w)]
        self.liveness.setInput(cv2.dnn.blobFromImage(crop, size=(80, 80)))
        logits = self.liveness.forward().ravel()
        if logits.size != 3 or not np.isfinite(logits).all():
            raise ValueError("Liveness model returned unusable scores.")
        probabilities = np.exp(logits - logits.max())
        return float(probabilities[1] / probabilities.sum())

    def tracks(self, frame):
        height, width = frame.shape[:2]
        tracked = self.tracker.update_with_detections(self.person_detector.detect(frame))
        return tuple(
            (int(track), (x / width, y / height, (right - x) / width, (bottom - y) / height))
            for (x, y, right, bottom), track in zip(tracked.xyxy, tracked.tracker_id)
        )

    def inspect(self, frame):
        start = monotonic()
        issue = camera_health(frame)
        if issue:
            self.owner_track = None
            self.tracker.reset()
            return Snapshot(frame, start, Observation(camera_issue=issue))

        faces = self.faces(frame)
        if self.profile is None:
            return Snapshot(frame, start, Observation(), faces, processing_ms=(monotonic() - start) * 1000)

        tracks = self.tracks(frame)
        seat = self.profile.seat
        scores = []
        for face in faces:
            score = -1.0
            if face.vector is not None:
                top_two = np.partition(self.references @ face.vector, -2)[-2:]
                score = float(top_two.mean())
            scores.append(score)
        inside = [i for i, face in enumerate(faces) if seat.contains(face.box)]
        matches = [i for i in inside if scores[i] >= MATCH_THRESHOLD]
        owner = max(matches, key=scores.__getitem__) if matches else None
        others = [i for i in range(len(faces)) if i != owner]
        in_seat_tracks = {track for track, box in tracks if seat.torso_close(box)}
        live = None
        yaw = 0.0
        if owner is not None:
            face = faces[owner]
            self.owner_track = associated_track(face.box, tracks)
            live = self.live_score(frame, face.pixels)
            yaw = face.yaw - self.profile.neutral_yaw

        observation = Observation(
            owner_in_seat=owner is not None,
            owner_outside=any(score >= MATCH_THRESHOLD for i, score in enumerate(scores) if i not in inside),
            unknown_in_seat=any(i in inside for i in others),
            nearby_bystander=any(seat.close(faces[i].box) for i in others),
            owner_track=self.owner_track,
            owner_track_in_seat=self.owner_track in in_seat_tracks,
            tracking_ambiguous=len(in_seat_tracks) > 1 or any(i in inside for i in others),
            live=live,
            yaw=yaw,
        )
        return Snapshot(frame, start, observation, faces, owner, tracks,
                        max(scores, default=None), (monotonic() - start) * 1000)


def associated_track(face, tracks):
    x, y, w, h = face
    fx, fy = x + w / 2, y + h / 2
    possible = [
        track for track, (x, y, w, h) in tracks
        if x <= fx <= x + w and y - 0.05 <= fy <= y + h * 0.60
    ]
    return possible[0] if len(possible) == 1 else None


def camera_health(frame):
    if frame is None:
        return "Camera unavailable · check access or camera selection"
    gray = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (10, 95))
    if high < 14 or high - low < 5:
        return "Camera view blocked or low detail"
    if high < 48 or float(gray.mean()) < 29:
        return "Low light · face verification paused"
    if low > 241:
        return "Camera view overexposed"
    return ""


def open_camera(index):
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == "win32" else (cv2.CAP_ANY,)
    for backend in backends:
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return capture
        capture.release()
    return None
