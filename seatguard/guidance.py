"""Pose cues shared by owner enrollment and the liveness challenge."""

from dataclasses import dataclass
from enum import Enum


class Pose(Enum):
    # Positive camera yaw appears on the left of the mirrored preview.
    STRAIGHT = 0
    LEFT = 1
    RIGHT = -1

    @property
    def title(self):
        return {
            Pose.STRAIGHT: "Look straight",
            Pose.LEFT: "Turn your head left",
            Pose.RIGHT: "Turn your head right",
        }[self]

    @property
    def arrow(self):
        return {Pose.STRAIGHT: "↑", Pose.LEFT: "←", Pose.RIGHT: "→"}[self]


@dataclass(frozen=True)
class Guide:
    pose: Pose
    step: int
    detail: str
    caption: str
    progress: int | None = None
