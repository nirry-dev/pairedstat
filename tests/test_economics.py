"""Unit tests for Intention-to-Treat CPVC economics."""

from __future__ import annotations

import json
import math
import unittest

from pairedstat.economics import cpvc_summary
from pairedstat.formatters import format_summary
from pairedstat.loaders import TrialRow


class TestEconomics(unittest.TestCase):
    def test_zero_pass_cpvc_is_inf_and_completions_per_100_is_zero(self) -> None:
        rows = [
            TrialRow(task_id="T1", arm="Z", repeat=1, passed=False, cost_usd=2.50),
            TrialRow(task_id="T2", arm="Z", repeat=1, passed=False, cost_usd=3.50, headroom_stopped=True, budget_usd=5.0),
            TrialRow(task_id="T3", arm="Z", repeat=1, passed=False, cost_usd=4.00, unsettled_usd=1.25),
        ]
        summary = cpvc_summary(rows, resamples=500, seed=1)
        self.assertEqual(len(summary), 1)
        e = summary[0]
        self.assertEqual(e.arm, "Z")
        self.assertEqual(e.attempts, 3)
        self.assertEqual(e.verified_completions, 0)
        self.assertAlmostEqual(e.total_spend_usd, 10.0, places=12)
        self.assertAlmostEqual(e.total_unsettled_usd, 1.25, places=12)
        self.assertEqual(e.unsettled_count, 1)
        self.assertTrue(math.isinf(e.cost_per_verified_completion_usd))
        self.assertEqual(e.completions_per_100_usd, 0.0)
        self.assertEqual(e.cpvc_interval.method, "unavailable")
        self.assertEqual(e.headroom_stopped_count, 1)
        self.assertAlmostEqual(e.mean_unspent_fraction_at_stop or 0.0, 0.3, places=12)

        # Strict JSON serialization must not emit bare Infinity
        raw_json = format_summary(summary, fmt="json")
        parsed = json.loads(raw_json)
        arm_dict = parsed["economics"][0]
        self.assertIsNone(arm_dict["cost_per_verified_completion_usd"])
        self.assertTrue(arm_dict["cpvc_infinite"])
        self.assertEqual(arm_dict["completions_per_100_usd"], 0.0)

    def test_itt_retains_failed_and_unsettled_spend(self) -> None:
        rows = [
            TrialRow(task_id="T1", arm="A", repeat=1, passed=True, cost_usd=1.00, budget_usd=4.0),
            TrialRow(task_id="T2", arm="A", repeat=1, passed=False, cost_usd=3.00, headroom_stopped=True, budget_usd=4.0),
            TrialRow(task_id="T3", arm="A", repeat=1, passed=False, cost_usd=2.00, unsettled_usd=2.00, budget_usd=4.0),
            TrialRow(task_id="T4", arm="A", repeat=1, passed=True, cost_usd=2.00, budget_usd=4.0),
            TrialRow(task_id="T5", arm="A", repeat=1, passed=False, cost_usd=2.00, headroom_stopped=True, budget_usd=4.0),
        ]
        e = cpvc_summary(rows, resamples=500, seed=42)[0]
        self.assertEqual(e.attempts, 5)
        self.assertEqual(e.verified_completions, 2)
        self.assertAlmostEqual(e.total_spend_usd, 10.0, places=12)  # NOT 3.0!
        self.assertAlmostEqual(e.cost_per_verified_completion_usd, 5.0, places=12)  # 10 / 2
        self.assertAlmostEqual(e.completions_per_100_usd, 20.0, places=12)  # 2 / 10 * 100
        self.assertEqual(e.headroom_stopped_count, 2)
        # (4-3)/4 = 0.25 and (4-2)/4 = 0.50 -> mean = 0.375
        self.assertAlmostEqual(e.mean_unspent_fraction_at_stop or 0.0, 0.375, places=12)

    def test_zero_spend_no_division_error(self) -> None:
        rows = [
            TrialRow(task_id="T1", arm="E", repeat=1, passed=True, cost_usd=0.0),
            TrialRow(task_id="T2", arm="E", repeat=1, passed=False, cost_usd=0.0),
        ]
        e = cpvc_summary(rows, resamples=200, seed=3)[0]
        self.assertEqual(e.cost_per_verified_completion_usd, 0.0)
        self.assertEqual(e.completions_per_100_usd, 0.0)

    def test_empty_rows_raises(self) -> None:
        with self.assertRaises(ValueError):
            cpvc_summary([])


if __name__ == "__main__":
    unittest.main()
