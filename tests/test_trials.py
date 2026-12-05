import csv
import tempfile
import unittest
from pathlib import Path

from seatguard.policy import Observation
from seatguard.trials import Comparison, export_trials, record_trial, simulated_observation


def collect(label, start=7.0):
    comparison = Comparison(start)
    for offset in (0.0, 0.23, 0.48, 1.3, 3.0):
        observation, score = simulated_observation(label, offset)
        comparison.observe(start + offset, observation, score)
    return comparison


class TrialTest(unittest.TestCase):
    def test_each_variant_uses_the_same_trial_and_keeps_its_first_unlock_and_lock(self):
        comparator = collect("owner")
        self.assertEqual(comparator.frames, 5)
        base, temporal, full = comparator.results
        self.assertEqual(base.first_unlock_s, 0)
        self.assertAlmostEqual(base.first_lock_s, 1.3)
        self.assertAlmostEqual(temporal.first_unlock_s, 0.48)
        self.assertAlmostEqual(full.first_unlock_s, 0.48)
        self.assertAlmostEqual(full.first_lock_s, 3.0)

    def test_replay_rejection_reason_survives_removing_the_video(self):
        comparator = collect("replay")
        trial = record_trial(1, "replay", "simulation", 10.0, comparator)
        self.assertEqual([trial.verdict(result) for result in comparator.results],
                         ["Accepted", "Accepted", "Rejected"])
        self.assertIn("photo or replay", comparator.results[2].reason)

    def test_missing_early_and_duplicate_frames_do_not_count_as_valid(self):
        comparator = Comparison(10)
        comparator.observe(9.9, Observation(), None)
        comparator.observe(10, Observation(camera_issue="Camera unavailable"), None)
        comparator.observe(10, Observation(), None)
        comparator.observe(10.5, Observation(), None)
        self.assertEqual(comparator.frames, 2)
        self.assertEqual(comparator.usable, 1)
        trial = record_trial(1, "other", "live camera", 11, comparator)
        self.assertFalse(trial.valid)
        self.assertEqual(trial.verdict(comparator.results[0]), "Invalid")

    def test_csv_contains_results_for_all_three_versions_and_the_input_source(self):
        owner = record_trial(1, "owner", "live camera", 10, collect("owner"))
        photo = record_trial(2, "print", "simulation", 10, collect("print"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "export.csv"
            export_trials(path, (owner, photo))
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 6)
        self.assertEqual({row["variant"] for row in rows[:3]}, {row["variant"] for row in rows[3:]})
        self.assertEqual([row["source"] for row in rows], ["live camera"] * 3 + ["simulation"] * 3)
        self.assertEqual(rows[0]["first_unlock_s"], "0.000")
        self.assertEqual(rows[3]["correct"], "False")
        self.assertEqual(rows[-1]["result"], "Rejected")


if __name__ == "__main__":
    unittest.main()
