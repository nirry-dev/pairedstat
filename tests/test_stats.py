"""Unit tests for special functions, BCa bootstrap, Wilcoxon DP, Holm-Bonferroni, and compare_arms."""

from __future__ import annotations

import math
import unittest
from typing import List, Sequence

from pairedstat.loaders import TrialRow
from pairedstat.stats import (
    compare_arms,
    holm_bonferroni,
    inverse_standard_normal_cdf,
    paired_cluster_bootstrap_bca,
    parse_contrast_spec,
    standard_normal_cdf,
    student_t_two_sided_pvalue,
    wilcoxon_signed_rank_midrank,
)


def _brute_force_wilcoxon_p(diffs: Sequence[float]) -> float:
    eps = 1e-12
    nonzero = [d for d in diffs if abs(d) > eps]
    m = len(nonzero)
    indexed = sorted([(abs(v), v > 0) for v in nonzero], key=lambda item: item[0])
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs(indexed[j][0] - indexed[i][0]) <= eps:
            j += 1
        mid = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = mid
        i = j
    total = sum(ranks)
    obs = abs(sum(ranks[k] for k in range(m) if indexed[k][1]) - 0.5 * total)
    extreme = 0
    for mask in range(1 << m):
        w_plus = sum(ranks[k] for k in range(m) if (mask >> k) & 1)
        if abs(w_plus - 0.5 * total) >= obs - 1e-12:
            extreme += 1
    return extreme / float(1 << m)


class TestSpecialFunctions(unittest.TestCase):
    def test_normal_cdf_and_acklam_inverse(self) -> None:
        self.assertAlmostEqual(standard_normal_cdf(0.0), 0.5, places=15)
        self.assertAlmostEqual(inverse_standard_normal_cdf(0.025), -1.959963986120195, places=14)
        self.assertEqual(inverse_standard_normal_cdf(0.5), 0.0)
        self.assertAlmostEqual(inverse_standard_normal_cdf(0.975), 1.959963986120195, places=14)
        self.assertAlmostEqual(inverse_standard_normal_cdf(0.001), -3.090232304709404, places=14)
        self.assertEqual(inverse_standard_normal_cdf(0.0), -math.inf)
        self.assertEqual(inverse_standard_normal_cdf(1.0), math.inf)
        for p in (0.0005, 0.01, 0.02424, 0.02426, 0.25, 0.75, 0.97576, 0.9995):
            z = inverse_standard_normal_cdf(p)
            self.assertAlmostEqual(standard_normal_cdf(z), p, places=8)

    def test_student_t_two_sided_pvalue(self) -> None:
        self.assertAlmostEqual(
            student_t_two_sided_pvalue(2.2281388519649385, 10.0),
            0.05000000000180871,
            places=12,
        )
        self.assertEqual(student_t_two_sided_pvalue(0.0, 5.0), 1.0)
        self.assertEqual(student_t_two_sided_pvalue(math.nan, 10.0), 1.0)
        self.assertEqual(student_t_two_sided_pvalue(2.0, 0.0), 1.0)
        self.assertAlmostEqual(student_t_two_sided_pvalue(-3.169272667175838, 10.0), 0.01, places=8)


class TestBootstrapBCa(unittest.TestCase):
    def test_unstratified_bca_accuracy_and_determinism(self) -> None:
        data = [0.05, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25, 0.3, 0.55, 0.9, 1.4, 2.2]
        mean_est = lambda xs: sum(xs) / len(xs)
        ci1 = paired_cluster_bootstrap_bca(data, mean_est, resamples=2000, seed=12345)
        ci2 = paired_cluster_bootstrap_bca(data, mean_est, resamples=2000, seed=12345)
        self.assertEqual(ci1, ci2)
        self.assertEqual(ci1.method, "bca")
        assert ci1.lower is not None and ci1.upper is not None
        theta = mean_est(data)
        self.assertLess(ci1.lower, theta)
        self.assertGreater(ci1.upper, theta)
        self.assertLess(ci1.lower, ci1.upper)

    def test_stratified_bca_fixed_weight_jackknife(self) -> None:
        items = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
        strata = ["s1"] * 6 + ["s2"] * 6
        ci = paired_cluster_bootstrap_bca(
            items,
            lambda xs: sum(xs) / len(xs),
            strata=strata,
            resamples=2000,
            seed=0xBEEF,
        )
        self.assertEqual(ci.method, "bca")
        assert ci.lower is not None and ci.upper is not None
        mean_val = sum(items) / len(items)
        self.assertLess(ci.lower, mean_val)
        self.assertGreater(ci.upper, mean_val)

    def test_sparse_infinity_falls_back_to_percentile(self) -> None:
        # 1 pass out of 20 tasks -> ~36% of bootstrap draws have 0 passes -> +inf CPVC
        items = [(1, 1.0)] + [(0, 1.0)] * 19

        def cpvc_est(sample: Sequence[tuple]) -> float:
            passes = sum(p for p, _ in sample)
            cost = sum(c for _, c in sample)
            return cost / passes if passes > 0 else math.inf

        ci = paired_cluster_bootstrap_bca(items, cpvc_est, resamples=1000, seed=7)
        self.assertEqual(ci.method, "percentile")
        self.assertIsNotNone(ci.lower)
        self.assertIsNone(ci.upper)

    def test_degenerate_and_invalid_inputs(self) -> None:
        ci_const = paired_cluster_bootstrap_bca([1.0, 1.0, 1.0, 1.0], lambda xs: sum(xs) / len(xs), resamples=500)
        self.assertEqual(ci_const.method, "unavailable")
        ci_small = paired_cluster_bootstrap_bca([1.0, 2.0, 3.0], lambda xs: sum(xs) / len(xs), resamples=50)
        self.assertEqual(ci_small.method, "unavailable")
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap_bca([1.0, 2.0], lambda xs: sum(xs) / len(xs), alpha=0.0)
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap_bca([1.0, 2.0], lambda xs: sum(xs) / len(xs), strata=["a"])


class TestWilcoxon(unittest.TestCase):
    def test_study01_golden_vector(self) -> None:
        res = wilcoxon_signed_rank_midrank([1.0, -1.0, 2.0, 2.0, 3.0, 0.0])
        self.assertEqual(res.nonzero_tasks, 5)
        self.assertAlmostEqual(res.w_plus, 13.5, places=12)
        self.assertAlmostEqual(res.w_minus, 1.5, places=12)
        self.assertEqual(res.two_sided_p_value, 0.1875)
        self.assertTrue(res.exact)

    def test_exact_dp_matches_brute_force_with_ties(self) -> None:
        cases = [
            [0.5, 0.5, -0.5, 1.0, 1.0, 2.0, -1.0, 0.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [-2.0, -2.0, 1.0, 1.0, 1.0, -3.0, 0.0, 0.0],
            [0.25, -0.25, 0.25, 0.75, -0.5, 0.5, 1.25],
        ]
        for diffs in cases:
            res = wilcoxon_signed_rank_midrank(diffs)
            self.assertTrue(res.exact)
            assert res.two_sided_p_value is not None
            self.assertAlmostEqual(res.two_sided_p_value, _brute_force_wilcoxon_p(diffs), places=12)

    def test_all_zeros_and_normal_approx(self) -> None:
        zero_res = wilcoxon_signed_rank_midrank([0.0, 0.0, 0.0])
        self.assertEqual(zero_res.nonzero_tasks, 0)
        self.assertIsNone(zero_res.two_sided_p_value)
        self.assertTrue(zero_res.exact)

        # m = 65 > 62 triggers tie-corrected normal approximation
        large = [1.0 if i % 5 != 0 else -1.0 for i in range(65)]
        large_res = wilcoxon_signed_rank_midrank(large)
        self.assertEqual(large_res.nonzero_tasks, 65)
        self.assertFalse(large_res.exact)
        assert large_res.two_sided_p_value is not None
        self.assertLess(large_res.two_sided_p_value, 0.001)

    def test_rejects_non_finite_values(self) -> None:
        for bad in ([math.nan], [1.0, math.inf], [-math.inf, 0.5]):
            with self.assertRaises(ValueError):
                wilcoxon_signed_rank_midrank(bad)


class TestHolmBonferroni(unittest.TestCase):
    def test_step_down_ordering_and_fwer_stoppage(self) -> None:
        # Sorted: 0.01 (<=0.0125 reject), 0.03 (>0.0167 STOP!), 0.03 (no), 0.04 (must NOT reject even though 0.04 <= 0.05)
        p_vals = [0.04, 0.01, 0.03, 0.03]
        steps = holm_bonferroni(p_vals, alpha=0.05)
        self.assertEqual([s.index for s in steps], [0, 1, 2, 3])
        self.assertTrue(steps[1].rejected)
        self.assertFalse(steps[2].rejected)
        self.assertFalse(steps[3].rejected)
        self.assertFalse(steps[0].rejected)
        # Adjusted p-values in sorted order: 0.04, 0.09, 0.09, 0.09
        self.assertAlmostEqual(steps[1].adjusted_p_value, 0.04, places=12)
        self.assertAlmostEqual(steps[2].adjusted_p_value, 0.09, places=12)
        self.assertAlmostEqual(steps[3].adjusted_p_value, 0.09, places=12)
        self.assertAlmostEqual(steps[0].adjusted_p_value, 0.09, places=12)

    def test_ineligible_slot_and_allow_claims_false(self) -> None:
        steps = holm_bonferroni([0.001, 0.01], alpha=0.05, eligible=[False, True])
        self.assertFalse(steps[0].rejected)
        self.assertFalse(steps[1].rejected)

        no_claims = holm_bonferroni([0.001, 0.01], alpha=0.05, allow_claims=False)
        self.assertFalse(any(s.rejected for s in no_claims))
        self.assertAlmostEqual(no_claims[0].adjusted_p_value, 0.002, places=12)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            holm_bonferroni([])
        with self.assertRaises(ValueError):
            holm_bonferroni([0.1], alpha=1.2)
        with self.assertRaises(ValueError):
            holm_bonferroni([-0.1])
        with self.assertRaises(ValueError):
            holm_bonferroni([0.1, 0.2], eligible=[True])


class TestCompareArms(unittest.TestCase):
    def test_sparse_discordance_guard(self) -> None:
        rows: List[TrialRow] = []
        # 12 tasks, only 4 discordant tasks (< 5 guard)
        for t in range(1, 13):
            b_pass = False
            e_pass = t <= 4
            rows.append(TrialRow(task_id=f"T{t:02d}", arm="B", repeat=1, passed=b_pass, cost_usd=0.50))
            rows.append(TrialRow(task_id=f"T{t:02d}", arm="E", repeat=1, passed=e_pass, cost_usd=0.50))

        report = compare_arms(rows, ["E:B"], resamples=500, seed=99, min_discordant=5)
        c = report.contrasts[0]
        self.assertEqual(c.discordant_task_count, 4)
        self.assertFalse(c.eligible_for_primary_claim)
        self.assertEqual(c.holm_slot_p_value, 1.0)
        self.assertFalse(c.rejected)
        self.assertEqual(c.holm_adjusted_p_value, 1.0)

    def test_stratified_strong_effect_rejects(self) -> None:
        rows: List[TrialRow] = []
        for s_idx, stratum in enumerate(("mod", "bug")):
            for i in range(10):
                tid = f"{stratum}_{i:02d}"
                rows.append(TrialRow(task_id=tid, arm="A", repeat=1, passed=(i < 2), cost_usd=1.0, stratum=stratum))
                rows.append(TrialRow(task_id=tid, arm="E", repeat=1, passed=(i < 9), cost_usd=0.8, stratum=stratum))
                rows.append(TrialRow(task_id=tid, arm="C", repeat=1, passed=(i < 2 + (s_idx % 2)), cost_usd=0.9, stratum=stratum))

        report = compare_arms(rows, ["E:A", "C:A"], resamples=1000, seed=42)
        self.assertEqual(report.task_count, 20)
        by_lbl = {c.label: c for c in report.contrasts}
        self.assertTrue(by_lbl["E - A"].stratified)
        self.assertTrue(by_lbl["E - A"].rejected)
        self.assertFalse(by_lbl["C - A"].rejected)
        self.assertAlmostEqual(by_lbl["E - A"].percentage_points, 70.0, places=6)

    def test_fraction_fallback_for_non_dividing_repeats(self) -> None:
        rows: List[TrialRow] = []
        for t in range(1, 9):
            for r in range(1, 24):  # 23 does not divide OUTCOME_SCALE
                rows.append(TrialRow(task_id=f"T{t}", arm="A", repeat=r, passed=(r <= 5), cost_usd=0.1))
                rows.append(TrialRow(task_id=f"T{t}", arm="B", repeat=r, passed=(r <= 18), cost_usd=0.1))
        report = compare_arms(rows, ["B:A"], resamples=300, seed=11)
        self.assertAlmostEqual(report.contrasts[0].mean_difference, 13.0 / 23.0, places=12)

    def test_validation_errors(self) -> None:
        rows = [
            TrialRow(task_id="T1", arm="A", repeat=1, passed=True, cost_usd=0.5, stratum="s1"),
            TrialRow(task_id="T1", arm="B", repeat=1, passed=False, cost_usd=0.5, stratum="s1"),
            TrialRow(task_id="T2", arm="A", repeat=1, passed=True, cost_usd=0.5, stratum=None),
            TrialRow(task_id="T2", arm="B", repeat=1, passed=False, cost_usd=0.5, stratum=None),
        ]
        with self.assertRaises(ValueError):
            compare_arms(rows, ["B:A"], resamples=200)
        with self.assertRaises(ValueError):
            compare_arms(rows, ["Z:A"], resamples=200)
        with self.assertRaises(ValueError):
            parse_contrast_spec("INVALID")
        conflict = [
            TrialRow(task_id="T1", arm="A", repeat=1, passed=True, cost_usd=0.5, stratum="s1"),
            TrialRow(task_id="T1", arm="B", repeat=1, passed=False, cost_usd=0.5, stratum="s2"),
        ]
        with self.assertRaises(ValueError):
            compare_arms(conflict, ["B:A"], resamples=200)


if __name__ == "__main__":
    unittest.main()
