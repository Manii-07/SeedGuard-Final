"""Decisions over timestamped observations, independent of the webcam and UI."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from secrets import choice

from .guidance import Guide, Pose


class Mode(Enum):
    LOCKED = "Locked"
    VERIFIED = "Unlocked"
    PRIVATE = "Privacy blur"
    RECOVERY = "Recovery session"


@dataclass(frozen=True)
class Observation:
    camera_issue: str = ""
    owner_in_seat: bool = False
    owner_outside: bool = False
    unknown_in_seat: bool = False
    nearby_bystander: bool = False
    owner_track: int | None = None
    owner_track_in_seat: bool = False
    tracking_ambiguous: bool = False
    live: float | None = None
    yaw: float = 0.0


@dataclass(frozen=True)
class Decision:
    mode: Mode
    reason: str
    guide: Guide | None = None


class Gate:
    FACE_WINDOW = 2.2
    TRACK_GRACE = 1.35
    RECOVERY_SECONDS = 120
    LIVE_HIGH = 0.86
    LIVE_LOW = 0.25

    def __init__(self, direction=choice):
        self.direction = direction
        self.mode = Mode.LOCKED
        self.clear_attempt()
        self.last_face = None
        self.track_id = None
        self.last_bystander = None
        self.recovery_until = 0.0
        self.retry_after = 0.0
        self.spoof_since = None

    def clear_attempt(self):
        self.live_votes = deque(maxlen=8)
        self.challenge = None
        self.challenge_step = 0
        self.challenge_deadline = 0.0
        self.phase_started = None
        self.last_attempt = None
        self.suppress_challenge_until = 0.0

    def lock(self, now):
        self.mode = Mode.LOCKED
        self.clear_attempt()
        self.last_face = None
        self.track_id = None
        self.last_bystander = None
        self.recovery_until = 0.0
        self.retry_after = now
        self.spoof_since = None

    def recover(self, now):
        self.lock(now)
        self.mode = Mode.RECOVERY
        self.recovery_until = now + self.RECOVERY_SECONDS
        return Decision(self.mode, "Recovery PIN verified")

    def tick(self, now, obs):
        if self.mode == Mode.RECOVERY:
            if now < self.recovery_until:
                return Decision(self.mode, f"Manual access expires in {int(self.recovery_until - now) + 1}s")
            self.lock(now)

        if obs.camera_issue:
            retry_after = self.retry_after
            self.lock(now)
            self.retry_after = max(now, retry_after)
            return Decision(self.mode, obs.camera_issue)

        if now < self.retry_after:
            return Decision(Mode.LOCKED, "Manual lock · face unlock paused briefly")

        if self.mode == Mode.LOCKED:
            return self._try_unlock(now, obs)

        if obs.owner_outside and not obs.owner_in_seat:
            self.lock(now)
            return Decision(self.mode, "Owner left the calibrated desk zone")

        if obs.owner_in_seat and obs.live is not None and obs.live <= self.LIVE_LOW:
            if self.spoof_since is None:
                self.spoof_since = now
            elif now - self.spoof_since >= 0.40:
                self.lock(now)
                return Decision(self.mode, "Possible photo or replay · workspace locked")
            self.mode = Mode.PRIVATE
            return Decision(self.mode, "Checking liveness · content hidden")
        self.spoof_since = None

        if obs.owner_in_seat:
            self.last_face = now
            self.track_id = obs.owner_track

        if obs.unknown_in_seat and not obs.owner_in_seat:
            self.lock(now)
            return Decision(self.mode, "Unverified person in the seat")

        if not obs.owner_in_seat:
            age = now - self.last_face if self.last_face is not None else float("inf")
            same_track = self.track_id is not None and self.track_id == obs.owner_track
            if same_track and obs.owner_track_in_seat and not obs.tracking_ambiguous and age < self.TRACK_GRACE:
                reason = "Face temporarily hidden · following the verified body"
            elif age < self.FACE_WINDOW:
                self.mode = Mode.PRIVATE
                return Decision(self.mode, "Owner out of view · content hidden while checking")
            else:
                self.lock(now)
                return Decision(self.mode, "Owner presence timed out")
        else:
            reason = "Owner verified in the desk zone"

        if obs.nearby_bystander:
            self.last_bystander = now
        if self.last_bystander is not None and now - self.last_bystander < 0.8:
            self.mode = Mode.PRIVATE
            return Decision(self.mode, "Another face is close to the seat")

        self.mode = Mode.VERIFIED
        return Decision(self.mode, reason)

    def _try_unlock(self, now, obs):
        if not obs.owner_in_seat or obs.unknown_in_seat or obs.live is None:
            if (
                self.challenge is not None and not obs.owner_outside and not obs.unknown_in_seat
                and self.last_attempt is not None and now - self.last_attempt < 0.8
                and now < self.challenge_deadline
            ):
                self.phase_started = None
                return self._challenge_prompt("Face out of view. Turn back a little and keep both eyes visible.")
            self.clear_attempt()
            reason = "Sit in the marked zone and face the camera"
            if obs.owner_outside:
                reason = "Owner detected outside the desk zone"
            if obs.unknown_in_seat:
                reason = "Seat occupied by an unverified person"
            return Decision(self.mode, reason)

        if self.last_attempt is not None and now - self.last_attempt > 1.35:
            self.clear_attempt()
        self.last_attempt = now
        self.live_votes.append((now, obs.live))
        while self.live_votes and now - self.live_votes[0][0] > 2.6:
            self.live_votes.popleft()

        if obs.live <= self.LIVE_LOW:
            self.clear_attempt()
            self.suppress_challenge_until = now + 0.75
            return Decision(self.mode, "Possible photo or replay · face unlock denied")

        votes = [score for _, score in self.live_votes]
        elapsed = now - self.live_votes[0][0]
        if self.challenge is None and len(votes) >= 3 and elapsed >= 0.38:
            if all(score >= self.LIVE_HIGH for score in votes[-3:]):
                return self._unlock(now, obs)
            if now >= self.suppress_challenge_until:
                self.challenge = self.direction((-1, 1))
                self.challenge_deadline = now + 9

        if self.challenge is None:
            return Decision(self.mode, "Matching owner · checking liveness")

        if now >= self.challenge_deadline:
            self.clear_attempt()
            return Decision(self.mode, "Head-turn check expired · face forward to retry")

        checks = (abs(obs.yaw) < 0.15, self.challenge * obs.yaw > 0.22, abs(obs.yaw) < 0.15)
        step = self.challenge_step
        if checks[step]:
            if self.phase_started is None:
                self.phase_started = now
            elif now - self.phase_started >= 0.18:
                self.challenge_step += 1
                self.phase_started = None
                if self.challenge_step == len(checks):
                    return self._unlock(now, obs)
        else:
            self.phase_started = None
        detail = "Hold this position for a moment." if self.phase_started is not None else None
        return self._challenge_prompt(detail)

    def _challenge_prompt(self, detail=None):
        step = self.challenge_step
        target = Pose(self.challenge) if step == 1 else Pose.STRAIGHT
        hints = (
            "Face the camera to begin.",
            "Follow the arrow with a small head turn. Keep both eyes visible.",
            "Bring your nose back to center to finish.",
        )
        return Decision(self.mode, "Checking liveness", Guide(target, step + 1, detail or hints[step], "LIVE FACE CHECK"))

    def _unlock(self, now, obs):
        self.clear_attempt()
        self.last_face = now
        self.track_id = obs.owner_track
        self.mode = Mode.VERIFIED
        if obs.nearby_bystander:
            self.last_bystander = now
            self.mode = Mode.PRIVATE
            return Decision(self.mode, "Owner verified · content hidden from bystander")
        return Decision(self.mode, "Face and liveness verified")
