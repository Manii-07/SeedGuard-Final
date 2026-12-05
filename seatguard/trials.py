"""Shared comparison logic for live trials, the sample set, and recorded clips."""

import csv
from dataclasses import dataclass, replace
from datetime import datetime

from .policy import Gate, Mode, Observation
from .vision import MATCH_THRESHOLD


VARIANTS = ("Face matching", "Face + temporal tracking", "Face + temporal tracking + liveness")
LABELS = {
    "owner": "Enrolled owner",
    "other": "Another person",
    "print": "Printed photo",
    "replay": "Phone video replay",
}


@dataclass
class VariantResult:
    accepted_now: bool = False
    first_unlock_s: float | None = None
    first_lock_s: float | None = None
    unlock_reason: str = ""
    subject_reason: str = ""
    current_reason: str = "Waiting for an observation"

    @property
    def reason(self):
        return self.unlock_reason or self.subject_reason or self.current_reason

    def observe(self, elapsed, accepted, locked, reason, subject_visible):
        self.accepted_now = accepted
        self.current_reason = reason
        if subject_visible:
            self.subject_reason = reason
        if accepted and self.first_unlock_s is None:
            self.first_unlock_s = elapsed
            self.unlock_reason = reason
        if locked and self.first_unlock_s is not None and self.first_lock_s is None:
            self.first_lock_s = elapsed


class Comparison:
    def __init__(self, started, fixed_challenge=False):
        self.started = started
        self.temporal = Gate()
        self.full = Gate(direction=max) if fixed_challenge else Gate()
        self.full_guide = None
        self.results = tuple(VariantResult() for _ in VARIANTS)
        self.frames = 0
        self.usable = 0
        self.first_usable = None
        self.last_usable = None
        self.last_timestamp = None

    def observe(self, timestamp, observation, similarity):
        if timestamp < self.started or (self.last_timestamp is not None and timestamp <= self.last_timestamp):
            return
        self.last_timestamp = timestamp
        self.frames += 1
        elapsed = timestamp - self.started
        valid_camera = not observation.camera_issue
        if valid_camera:
            self.usable += 1
            if self.first_usable is None:
                self.first_usable = timestamp
            self.last_usable = timestamp
        subject_visible = valid_camera and (
            similarity is not None or observation.owner_in_seat or observation.owner_outside or observation.unknown_in_seat
        )
        face_matches = valid_camera and similarity is not None and similarity >= MATCH_THRESHOLD
        face_reason = observation.camera_issue or (
            "Face score meets the threshold" if face_matches else "No face score meets the threshold"
        )
        self.results[0].observe(elapsed, face_matches, not face_matches, face_reason, subject_visible)

        temporal = self.temporal.tick(elapsed, replace(observation, live=1.0 if observation.owner_in_seat else None))
        full = self.full.tick(elapsed, observation)
        for index, (result, decision) in enumerate(zip(self.results[1:], (temporal, full))):
            reason = decision.reason
            if index == 0 and reason == "Face and liveness verified":
                reason = "Face matched in the desk zone across several observations"
            elif index == 0 and reason == "Matching owner · checking liveness":
                reason = "Waiting for several seated face matches"
            result.observe(elapsed, decision.mode == Mode.VERIFIED, decision.mode == Mode.LOCKED,
                           reason, subject_visible)
        self.full_guide = full.guide


@dataclass(frozen=True)
class TrialResult:
    number: int
    label: str
    source: str
    duration: float
    comparison: Comparison
    completed_at: str

    @property
    def valid(self):
        return self.comparison.usable >= 3 and self.comparison.last_usable - self.comparison.first_usable >= 0.38

    @property
    def expected(self):
        return "Accept" if self.label == "owner" else "Reject"

    def verdict(self, variant):
        if not self.valid:
            return "Invalid"
        return "Accepted" if variant.first_unlock_s is not None else "Rejected"

    def export_rows(self):
        for name, result in zip(VARIANTS, self.comparison.results):
            verdict = self.verdict(result)
            yield {
                "trial": self.number,
                "completed_at": self.completed_at,
                "source": self.source,
                "presented": LABELS[self.label],
                "expected": self.expected,
                "variant": name,
                "result": verdict,
                "correct": "" if not self.valid else (verdict == "Accepted") == (self.expected == "Accept"),
                "first_unlock_s": seconds(result.first_unlock_s),
                "first_lock_s": seconds(result.first_lock_s),
                "duration_s": seconds(self.duration),
                "frames_seen": self.comparison.frames,
                "usable_frames": self.comparison.usable,
                "reason": result.reason,
                "final_status_reason": result.current_reason,
            }


def record_trial(number, label, source, end, comparison):
    completed_at = datetime.now().astimezone().isoformat(timespec="seconds")
    return TrialResult(number, label, source, end - comparison.started, comparison, completed_at)


def seconds(value):
    return "" if value is None else f"{value:.3f}"


def export_trials(path, trials):
    rows = [row for trial in trials for row in trial.export_rows()]
    if not rows:
        raise ValueError("Complete a trial before exporting.")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def simulated_observation(label, elapsed):
    """Sample inputs for a clearly labeled demo; these are not benchmark data."""
    if elapsed >= 1.15:
        return Observation(), None
    if label == "other":
        return Observation(unknown_in_seat=True), 0.22
    live = {"owner": 0.99, "print": 0.04, "replay": 0.12}[label]
    return Observation(owner_in_seat=True, owner_track=10, owner_track_in_seat=True, live=live), 0.76
