import unittest
from dataclasses import replace

import numpy as np

from seatguard.enrollment import Enrollment
from seatguard.guidance import Pose
from seatguard.policy import Observation
from seatguard.vision import Face, Snapshot


class EnrollmentTest(unittest.TestCase):
    def test_requires_clear_samples_in_three_different_poses(self):
        enrollment = Enrollment()
        vector = np.eye(128, dtype=np.float32)[0]
        face = Face((0.38, 0.23, 0.24, 0.35), (243, 110, 154, 168), vector, 0.04, 99, 139)

        def capture(now, candidate):
            return enrollment.capture(Snapshot(None, now, Observation(), (candidate,)))

        self.assertIn("sharp image", capture(0, replace(face, sharpness=2)))
        self.assertEqual(enrollment.pose, 0)
        for time in (0.4, 0.8, 1.2):
            capture(time, face)
        self.assertEqual(enrollment.pose, 1)
        self.assertEqual(enrollment.target, Pose.LEFT)
        self.assertIn("small head turn", capture(1.6, replace(face, yaw=-0.25)))
        self.assertEqual(len(enrollment.samples[1]), 0)
        self.assertIn("Turn back", capture(1.8, replace(face, yaw=0.82)))
        for time in (2, 2.4, 2.8):
            capture(time, replace(face, yaw=0.20))
        self.assertEqual(enrollment.target, Pose.RIGHT)
        for time in (3.2, 3.6, 4):
            capture(time, replace(face, yaw=-0.13))
        self.assertTrue(enrollment.complete)
        seat, templates, neutral = enrollment.result()
        self.assertAlmostEqual(seat.x, 0.50)
        self.assertEqual(len(templates), 9)
        self.assertAlmostEqual(neutral, 0.04)


if __name__ == "__main__":
    unittest.main()
