"""A visibly simulated policy timeline for use on computers without a webcam."""

from dataclasses import replace

from .policy import Observation


OWNER = Observation(owner_in_seat=True, owner_track=11, owner_track_in_seat=True, live=0.97)


def scene(elapsed):
    t = elapsed % 26
    if t < 2:
        return "Empty seat", Observation()
    if t < 6:
        return "Owner sits down · face and liveness match", OWNER
    if t < 9:
        return "Bystander steps closer · workspace blurs", replace(OWNER, nearby_bystander=True)
    if t < 11:
        return "Bystander steps away", OWNER
    if t < 12:
        return "Owner covers their face briefly · same body track", Observation(
            owner_track=11, owner_track_in_seat=True
        )
    if t < 15:
        return "Another person takes the seat", Observation(owner_outside=True, unknown_in_seat=True)
    if t < 18:
        return "Owner's photo appears · liveness rejects it", replace(OWNER, live=0.05)
    if t < 21:
        return "Owner returns to the calibrated seat", OWNER
    if t < 24:
        return "Camera is covered", Observation(camera_issue="Camera view blocked or low detail")
    return "Camera restored · seat empty", Observation()
