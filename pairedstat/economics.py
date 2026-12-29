"""Intention-to-Treat (ITT) economics and CPVC summary metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence

from .loaders import TrialRow
from .rng import DEFAULT_BOOTSTRAP_SEED, MASK64
from .stats import BootstrapInterval, paired_cluster_bootstrap_bca

__all__ = ["ArmEconomics", "cpvc_summary"]


@dataclass(frozen=True)
class ArmEconomics:
    """ITT cost-effectiveness summary for a single evaluation arm."""

    arm: str
    attempts: int
    verified_completions: int
    completion_rate: float
    total_spend_usd: float
    total_unsettled_usd: float
    unsettled_count: int
    cost_per_verified_completion_usd: float
    completions_per_100_usd: float
    cpvc_interval: BootstrapInterval
    headroom_stopped_count: int
    mean_unspent_fraction_at_stop: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        cpvc_finite = math.isfinite(self.cost_per_verified_completion_usd)
        return {
            "arm": self.arm,
            "attempts": self.attempts,
            "verified_completions": self.verified_completions,
            "completion_rate": self.completion_rate,
            "total_spend_usd": self.total_spend_usd,
            "total_unsettled_usd": self.total_unsettled_usd,
            "unsettled_count": self.unsettled_count,
            "cost_per_verified_completion_usd": (
                self.cost_per_verified_completion_usd if cpvc_finite else None
            ),
            "cpvc_infinite": not cpvc_finite,
            "completions_per_100_usd": self.completions_per_100_usd,
            "cpvc_interval": {
                "method": self.cpvc_interval.method,
                "lower": self.cpvc_interval.lower,
                "upper": self.cpvc_interval.upper,
                "resamples": self.cpvc_interval.resamples,
                "alpha": self.cpvc_interval.alpha,
            },
            "headroom_stopped_count": self.headroom_stopped_count,
            "mean_unspent_fraction_at_stop": self.mean_unspent_fraction_at_stop,
        }


def cpvc_summary(
    rows: Sequence[TrialRow],
    *,
    resamples: int = 10_000,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> List[ArmEconomics]:
    """Compute Intention-to-Treat CPVC economics for every arm in ``rows``.

    Retains **all** rows — including failed, headroom-stopped, and unsettled
    attempts — in ``total_spend_usd`` and ``attempts``. When an arm has zero
    verified completions, ``cost_per_verified_completion_usd`` is ``math.inf``
    and ``completions_per_100_usd`` is ``0.0``.
    """
    if not rows:
        raise ValueError("rows must be non-empty")

    by_arm: Dict[str, List[TrialRow]] = {}
    for row in rows:
        by_arm.setdefault(row.arm, []).append(row)

    results: List[ArmEconomics] = []
    for idx, arm in enumerate(sorted(by_arm.keys())):
        arm_rows = by_arm[arm]
        attempts = len(arm_rows)
        completions = sum(1 for r in arm_rows if r.passed)
        total_spend = sum(r.cost_usd for r in arm_rows)
        total_unsettled = sum(r.unsettled_usd for r in arm_rows)
        unsettled_count = sum(1 for r in arm_rows if r.unsettled_usd > 0.0)
        headroom_stopped = sum(1 for r in arm_rows if r.headroom_stopped)

        unspent_fractions: List[float] = []
        for r in arm_rows:
            if r.headroom_stopped and r.budget_usd is not None and r.budget_usd > 0.0:
                unspent_fractions.append(max(0.0, (r.budget_usd - r.cost_usd) / r.budget_usd))
        mean_unspent: Optional[float] = (
            sum(unspent_fractions) / float(len(unspent_fractions)) if unspent_fractions else None
        )

        cpvc = (total_spend / float(completions)) if completions > 0 else math.inf
        completions_per_100 = (
            (float(completions) / total_spend) * 100.0
            if (completions > 0 and total_spend > 0.0)
            else 0.0
        )

        by_task: Dict[str, List[TrialRow]] = {}
        task_strata: Dict[str, Optional[str]] = {}
        for r in arm_rows:
            by_task.setdefault(r.task_id, []).append(r)
            if r.task_id in task_strata and task_strata[r.task_id] != r.stratum:
                raise ValueError(
                    f"task {r.task_id!r} in arm {arm!r} has conflicting stratum labels"
                )
            task_strata[r.task_id] = r.stratum

        task_ids = sorted(by_task.keys())
        clusters = [by_task[tid] for tid in task_ids]
        strata_vals = [task_strata[tid] for tid in task_ids]
        use_strata = any(s is not None for s in strata_vals) and all(s is not None for s in strata_vals)

        def _cpvc_estimator(sample: Sequence[Sequence[TrialRow]]) -> Optional[float]:
            succ = 0
            cost = 0.0
            for task_rows in sample:
                for row in task_rows:
                    if row.passed:
                        succ += 1
                    cost += row.cost_usd
            if succ <= 0:
                return math.inf if cost > 0.0 else None
            return cost / float(succ)

        cpvc_ci = paired_cluster_bootstrap_bca(
            clusters,
            _cpvc_estimator,
            strata=(strata_vals if use_strata else None),
            resamples=resamples,
            seed=(seed & MASK64) ^ (0xEC00 + idx),
            alpha=alpha,
        )

        results.append(
            ArmEconomics(
                arm=arm,
                attempts=attempts,
                verified_completions=completions,
                completion_rate=(float(completions) / float(attempts)) if attempts > 0 else 0.0,
                total_spend_usd=total_spend,
                total_unsettled_usd=total_unsettled,
                unsettled_count=unsettled_count,
                cost_per_verified_completion_usd=cpvc,
                completions_per_100_usd=completions_per_100,
                cpvc_interval=cpvc_ci,
                headroom_stopped_count=headroom_stopped,
                mean_unspent_fraction_at_stop=mean_unspent,
            )
        )

    return results
