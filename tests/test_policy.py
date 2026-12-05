import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from seatguard.demo import OWNER
from seatguard.guidance import Pose
from seatguard.policy import Gate, Mode, Observation
from seatguard.profile import Seat, finish_profile, load_profile, save_profile


def unlock(gate):
    for now in (0, 0.23, 0.48):
        result = gate.tick(now, OWNER)
    return result


class GateTest(unittest.TestCase):
    def test_owner_returns_and_autounlocks_after_multiple_frames(self):
        gate = Gate()
        self.assertEqual(gate.tick(0, OWNER).mode, Mode.LOCKED)
        for now in (0.24, 0.48):
            result = gate.tick(now, OWNER)
        self.assertEqual(result.mode, Mode.VERIFIED)

    def test_phone_or_print_rejected_by_low_liveness(self):
        gate = Gate()
        for now in (0, 0.25, 0.50, 0.75):
            result = gate.tick(now, replace(OWNER, live=0.08))
        self.assertEqual(result.mode, Mode.LOCKED)
        self.assertIn("photo or replay", result.reason)

    def test_replay_in_open_session_hides_and_locks(self):
        gate = Gate()
        unlock(gate)
        replay = replace(OWNER, live=0.10)
        self.assertEqual(gate.tick(0.60, replay).mode, Mode.PRIVATE)
        self.assertEqual(gate.tick(1.04, replay).mode, Mode.LOCKED)

    def test_inconclusive_score_needs_requested_turn_and_return(self):
        gate = Gate(direction=lambda _: 1)
        candidate = replace(OWNER, live=0.58)
        for now in (0, 0.23, 0.47, 0.69):
            result = gate.tick(now, candidate)
        self.assertEqual(result.mode, Mode.LOCKED)
        for now in (0.90, 1.12):
            result = gate.tick(now, replace(candidate, yaw=-0.29))
        self.assertEqual(result.mode, Mode.LOCKED)
        self.assertEqual(result.guide.pose, Pose.LEFT)
        for now, yaw in ((1.34, 0.3), (1.57, 0.3), (1.8, 0.01), (2.03, 0.01)):
            result = gate.tick(now, replace(candidate, yaw=yaw))
        self.assertEqual(result.mode, Mode.VERIFIED)

    def test_head_turn_prompt_survives_a_brief_missing_face(self):
        gate = Gate(direction=lambda _: -1)
        candidate = replace(OWNER, live=0.58)
        for now in (0, 0.23, 0.47, 0.69):
            result = gate.tick(now, candidate)
        self.assertEqual(result.guide.pose, Pose.RIGHT)
        result = gate.tick(0.91, Observation())
        self.assertEqual(result.mode, Mode.LOCKED)
        self.assertEqual(result.guide.pose, Pose.RIGHT)
        self.assertIn("Face out of view", result.guide.detail)
        result = gate.tick(1.03, Observation(unknown_in_seat=True))
        self.assertEqual(result.mode, Mode.LOCKED)
        self.assertIsNone(result.guide)

    def test_seat_swap_locks_even_if_owner_still_in_frame(self):
        gate = Gate()
        unlock(gate)
        result = gate.tick(0.6, Observation(owner_outside=True, unknown_in_seat=True))
        self.assertEqual(result.mode, Mode.LOCKED)

    def test_bystander_blur_clears_after_they_leave(self):
        gate = Gate()
        unlock(gate)
        self.assertEqual(gate.tick(0.6, replace(OWNER, nearby_bystander=True)).mode, Mode.PRIVATE)
        self.assertEqual(gate.tick(1.0, OWNER).mode, Mode.PRIVATE)
        self.assertEqual(gate.tick(1.6, OWNER).mode, Mode.VERIFIED)

    def test_short_occlusion_keeps_verified_track_only(self):
        gate = Gate()
        unlock(gate)
        hidden = Observation(owner_track=11, owner_track_in_seat=True)
        self.assertEqual(gate.tick(0.7, hidden).mode, Mode.VERIFIED)
        self.assertEqual(gate.tick(0.8, replace(hidden, tracking_ambiguous=True)).mode, Mode.PRIVATE)
        self.assertEqual(gate.tick(0.9, replace(hidden, owner_track=99)).mode, Mode.PRIVATE)
        self.assertEqual(gate.tick(1.9, hidden).mode, Mode.PRIVATE)
        self.assertEqual(gate.tick(2.8, hidden).mode, Mode.LOCKED)

    def test_unknown_seat_occupant_locks_during_body_grace(self):
        gate = Gate()
        unlock(gate)
        result = gate.tick(0.7, Observation(owner_track=11, owner_track_in_seat=True, unknown_in_seat=True))
        self.assertEqual(result.mode, Mode.LOCKED)

    def test_bad_camera_locks_and_recovery_expires(self):
        gate = Gate()
        unlock(gate)
        covered = Observation(camera_issue="Low light")
        self.assertEqual(gate.tick(0.6, covered).mode, Mode.LOCKED)
        self.assertEqual(gate.recover(1).mode, Mode.RECOVERY)
        self.assertEqual(gate.tick(60, covered).mode, Mode.RECOVERY)
        self.assertEqual(gate.tick(121, covered).mode, Mode.LOCKED)

    def test_seat_rejects_owner_far_away_or_undertaking_side_move(self):
        seat = Seat(0.5, 0.4, 0.21)
        self.assertTrue(seat.contains((0.4, 0.25, 0.21, 0.3)))
        self.assertFalse(seat.contains((0.45, 0.30, 0.08, 0.12)))
        self.assertFalse(seat.contains((0.77, 0.25, 0.21, 0.3)))

    def test_pin_storage_and_profile_round_trip(self):
        with tempfile.TemporaryDirectory() as place:
            file = Path(place) / "profile.json"
            profile = finish_profile(Seat(0.5, 0.4, 0.2), ((1.0,) * 128,) * 9, 0.0, "628503")
            save_profile(profile, file)
            saved = load_profile(file)
            self.assertEqual(profile, saved)
            self.assertTrue(saved.check_pin("628503"))
            self.assertFalse(saved.check_pin("628504"))
            self.assertNotIn("628503", file.read_text())


if __name__ == "__main__":
    unittest.main()
