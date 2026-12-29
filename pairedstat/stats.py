"""Matched-budget paired statistical inference engine.

Implements:
- ``standard_normal_cdf`` and ``inverse_standard_normal_cdf`` (Acklam rational approx.)
- ``student_t_two_sided_pvalue`` (regularized incomplete beta continued fraction)
- ``paired_cluster_bootstrap_bca`` (stratified & unstratified, fixed-weight
  delete-1 jackknife acceleration, sparse-infinity percentile fallback)
- ``wilcoxon_signed_rank_midrank`` (exact ``2 * midrank`` subset-sum DP up to
  ``m <= 62``, continuity-corrected tie-adjusted normal approximation beyond)
- ``holm_bonferroni`` step-down FWER control
- ``compare_arms`` paired task-cluster contrast pipeline with sparse-discordance
  guards (``< 5`` discordant tasks -> ``holm_slot_p_value = 1.0``)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

from .loaders import TrialRow
from .rng import DEFAULT_BOOTSTRAP_SEED, MASK64, SplitMix64

OUTCOME_SCALE: int = 232_792_560  # lcm(1..20)
DEFAULT_MIN_DISCORDANT: int = 5

T = TypeVar("T")

__all__ = [
    "OUTCOME_SCALE",
    "DEFAULT_MIN_DISCORDANT",
    "BootstrapInterval",
    "WilcoxonResult",
    "HolmStep",
    "ContrastResult",
    "ComparisonReport",
    "standard_normal_cdf",
    "inverse_standard_normal_cdf",
    "student_t_two_sided_pvalue",
    "paired_cluster_bootstrap_bca",
    "wilcoxon_signed_rank_midrank",
    "holm_bonferroni",
    "parse_contrast_spec",
    "compare_arms",
]


@dataclass(frozen=True)
class BootstrapInterval:
    """Two-sided bootstrap confidence interval."""

    method: str  # "bca" | "percentile" | "unavailable"
    lower: Optional[float]
    upper: Optional[float]
    resamples: int
    alpha: float = 0.05


@dataclass(frozen=True)
class WilcoxonResult:
    """Paired Wilcoxon signed-rank test result with midrank tie handling."""

    nonzero_tasks: int
    w_plus: float
    w_minus: float
    two_sided_p_value: Optional[float]
    exact: bool


@dataclass(frozen=True)
class HolmStep:
    """Single slot result from Holm-Bonferroni step-down adjustment."""

    index: int
    raw_p_value: float
    threshold: float
    adjusted_p_value: float
    rejected: bool


@dataclass
class ContrastResult:
    """Statistical summary for one paired arm contrast ``arm_a - arm_b``."""

    label: str
    arm_a: str
    arm_b: str
    task_count: int
    discordant_task_count: int
    positive_task_count: int
    negative_task_count: int
    tied_task_count: int
    mean_difference: float
    percentage_points: float
    standard_error: float
    degrees_of_freedom: Optional[float]
    t_statistic: Optional[float]
    raw_two_sided_p_value: Optional[float]
    holm_slot_p_value: float
    holm_threshold: Optional[float]
    holm_adjusted_p_value: Optional[float]
    eligible_for_primary_claim: bool
    rejected: bool
    interval: BootstrapInterval
    wilcoxon: WilcoxonResult
    stratified: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComparisonReport:
    """Complete contrast comparison output across a family of hypotheses."""

    alpha: float
    min_discordant: int
    bootstrap_resamples: int
    bootstrap_seed: int
    task_count: int
    total_rows: int
    contrasts: List[ContrastResult]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "min_discordant": self.min_discordant,
            "bootstrap_resamples": self.bootstrap_resamples,
            "bootstrap_seed": hex(self.bootstrap_seed),
            "task_count": self.task_count,
            "total_rows": self.total_rows,
            "contrasts": [c.to_dict() for c in self.contrasts],
        }


# ---------------------------------------------------------------------------
# Special Functions
# ---------------------------------------------------------------------------


def standard_normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function Phi(z)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def inverse_standard_normal_cdf(p: float) -> float:
    """Peter J. Acklam's rational approximation to the inverse standard normal CDF."""
    if not (0.0 < p < 1.0):
        return -math.inf if p <= 0.0 else math.inf
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q) + c[5]
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        return num / den
    if p <= p_high:
        q = p - 0.5
        r = q * q
        num = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r) + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q) + c[5]
    den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
    return -num / den


def _beta_continued_fraction(x: float, a: float, b: float) -> float:
    max_iter = 200
    eps = 3e-15
    fp_min = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fp_min:
        d = fp_min
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        md = float(m)
        m2 = 2.0 * md
        aa = md * (b - md) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        h *= d * c
        aa = -(a + md) * (qab + md) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fp_min:
            d = fp_min
        c = 1.0 + aa / c
        if abs(c) < fp_min:
            c = fp_min
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - ln_beta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(x, a, b) / a
    return 1.0 - front * _beta_continued_fraction(1.0 - x, b, a) / b


def student_t_two_sided_pvalue(t: float, df: float) -> float:
    """Two-sided Student-t p-value via the regularized incomplete beta function."""
    if not (math.isfinite(t) and math.isfinite(df) and df > 0.0):
        return 1.0
    if abs(t) < 1e-15:
        return 1.0
    x = df / (df + t * t)
    return min(1.0, max(0.0, _regularized_incomplete_beta(x, 0.5 * df, 0.5)))


# ---------------------------------------------------------------------------
# Bootstrap BCa, Wilcoxon Signed-Rank & Holm-Bonferroni
# ---------------------------------------------------------------------------


def _quantile(sorted_values: Sequence[float], p: float) -> float:
    n_rep = len(sorted_values)
    clamped = min(max(p, 0.0), 1.0)
    pos = clamped * float(n_rep - 1)
    lo = int(math.floor(pos))
    hi = min(n_rep - 1, lo + 1)
    frac = pos - float(lo)
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _sparse_quantile(sorted_values: Sequence[float], p: float) -> Optional[float]:
    n_rep = len(sorted_values)
    clamped = min(max(p, 0.0), 1.0)
    pos = clamped * float(n_rep - 1)
    lo = int(math.floor(pos))
    hi = min(n_rep - 1, lo + 1)
    if not (math.isfinite(sorted_values[lo]) and math.isfinite(sorted_values[hi])):
        return None
    frac = pos - float(lo)
    q = sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac
    return q if math.isfinite(q) else None


def paired_cluster_bootstrap_bca(
    clusters: Sequence[T],
    estimator: Callable[[Sequence[T]], Optional[float]],
    *,
    strata: Optional[Union[Sequence[Any], Mapping[Any, Sequence[T]]]] = None,
    resamples: int = 10_000,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> BootstrapInterval:
    """Stratified or unstratified BCa cluster bootstrap using ``SplitMix64``.

    Uses fixed-weight stratified delete-1 jackknife acceleration when strata
    are provided (matching Study 01's ``stratifiedBootstrapBCa``), falling back
    to the percentile interval on degenerate/boundary bias, non-finite jackknife
    values, extreme acceleration, or sparse ``+inf`` replicates (such as CPVC
    draws with zero passes).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    p_low = 0.5 * alpha
    p_high = 1.0 - p_low

    strata_groups: List[List[T]]
    is_stratified = strata is not None
    if strata is None:
        all_items = list(clusters)
        strata_groups = [all_items] if all_items else []
    elif isinstance(strata, Mapping):
        strata_groups = [list(group) for group in strata.values() if group]
        all_items = [item for group in strata_groups for item in group]
    else:
        if len(strata) != len(clusters):
            raise ValueError("strata length must match clusters length")
        grouped: Dict[Any, List[T]] = {}
        for item, key in zip(clusters, strata):
            grouped.setdefault(key, []).append(item)
        try:
            ordered_keys = sorted(grouped.keys())
        except TypeError:
            ordered_keys = list(grouped.keys())
        strata_groups = [grouped[k] for k in ordered_keys if grouped[k]]
        all_items = [item for group in strata_groups for item in group]

    if not all_items:
        return BootstrapInterval(method="unavailable", lower=None, upper=None, resamples=resamples, alpha=alpha)

    theta_hat = estimator(all_items)
    if resamples < 100 or theta_hat is None or not math.isfinite(theta_hat):
        return BootstrapInterval(method="unavailable", lower=None, upper=None, resamples=resamples, alpha=alpha)

    rng = SplitMix64(seed)
    replicates: List[float] = []
    less_count = 0
    equal_count = 0
    saw_pos_inf = False

    for _ in range(resamples):
        draw: List[T] = []
        for group in strata_groups:
            g_len = len(group)
            for _ in range(g_len):
                draw.append(group[rng.next_int(g_len)])
        val = estimator(draw)
        if val is None or math.isnan(val) or val <= -math.inf:
            return BootstrapInterval(method="unavailable", lower=None, upper=None, resamples=resamples, alpha=alpha)
        if not math.isfinite(val):
            saw_pos_inf = True
        if val < theta_hat:
            less_count += 1
        elif val == theta_hat:
            equal_count += 1
        replicates.append(val)

    replicates.sort()

    if saw_pos_inf:
        lo_val = _sparse_quantile(replicates, p_low)
        hi_val = _sparse_quantile(replicates, p_high)
        if lo_val is None and hi_val is None:
            return BootstrapInterval(method="unavailable", lower=None, upper=None, resamples=resamples, alpha=alpha)
        return BootstrapInterval(method="percentile", lower=lo_val, upper=hi_val, resamples=resamples, alpha=alpha)

    if abs(replicates[-1] - replicates[0]) <= 1e-15:
        return BootstrapInterval(method="unavailable", lower=None, upper=None, resamples=resamples, alpha=alpha)

    prop_less = (float(less_count) + 0.5 * float(equal_count)) / float(resamples)
    if not (0.0 < prop_less < 1.0) or len(all_items) < 3:
        return BootstrapInterval(
            method="percentile",
            lower=_quantile(replicates, p_low),
            upper=_quantile(replicates, p_high),
            resamples=resamples,
            alpha=alpha,
        )

    z0 = inverse_standard_normal_cdf(prop_less)
    if not math.isfinite(z0):
        return BootstrapInterval(
            method="percentile",
            lower=_quantile(replicates, p_low),
            upper=_quantile(replicates, p_high),
            resamples=resamples,
            alpha=alpha,
        )

    num = 0.0
    den2 = 0.0
    if is_stratified and len(strata_groups) > 1 and all(len(g) >= 2 for g in strata_groups) and len(all_items) <= 240:
        for g_idx, group in enumerate(strata_groups):
            ng = len(group)
            g_vals: List[float] = []
            for omit in range(ng):
                weighted_sample: List[T] = []
                for h_idx, h_group in enumerate(strata_groups):
                    if h_idx == g_idx:
                        for k in range(ng):
                            if k != omit:
                                weighted_sample.extend([group[k]] * ng)
                    else:
                        for item in h_group:
                            weighted_sample.extend([item] * (ng - 1))
                j_val = estimator(weighted_sample)
                if j_val is None or not math.isfinite(j_val):
                    return BootstrapInterval(
                        method="percentile",
                        lower=_quantile(replicates, p_low),
                        upper=_quantile(replicates, p_high),
                        resamples=resamples,
                        alpha=alpha,
                    )
                g_vals.append(j_val)
            g_mean = sum(g_vals) / float(ng)
            scale = float(ng - 1)
            inv_n2 = 1.0 / float(ng * ng)
            inv_n3 = inv_n2 / float(ng)
            for v in g_vals:
                u = scale * (g_mean - v)
                num += inv_n3 * (u * u * u)
                den2 += inv_n2 * (u * u)
    else:
        jackknife: List[float] = []
        for i in range(len(all_items)):
            leave_out = all_items[:i] + all_items[i + 1 :]
            j_val = estimator(leave_out)
            if j_val is None or not math.isfinite(j_val):
                return BootstrapInterval(
                    method="percentile",
                    lower=_quantile(replicates, p_low),
                    upper=_quantile(replicates, p_high),
                    resamples=resamples,
                    alpha=alpha,
                )
            jackknife.append(j_val)
        j_mean = sum(jackknife) / float(len(jackknife))
        for v in jackknife:
            d = j_mean - v
            num += d * d * d
            den2 += d * d

    if den2 <= 1e-30:
        return BootstrapInterval(
            method="percentile",
            lower=_quantile(replicates, p_low),
            upper=_quantile(replicates, p_high),
            resamples=resamples,
            alpha=alpha,
        )

    a_hat = num / (6.0 * (den2 ** 1.5))
    z_low = inverse_standard_normal_cdf(p_low)
    z_high = inverse_standard_normal_cdf(p_high)
    denom_low = 1.0 - a_hat * (z0 + z_low)
    denom_high = 1.0 - a_hat * (z0 + z_high)
    if not math.isfinite(a_hat) or denom_low <= 1e-9 or denom_high <= 1e-9:
        return BootstrapInterval(
            method="percentile",
            lower=_quantile(replicates, p_low),
            upper=_quantile(replicates, p_high),
            resamples=resamples,
            alpha=alpha,
        )

    a1 = standard_normal_cdf(z0 + (z0 + z_low) / denom_low)
    a2 = standard_normal_cdf(z0 + (z0 + z_high) / denom_high)
    if not (0.0 < a1 < 1.0 and 0.0 < a2 < 1.0 and a1 <= a2):
        return BootstrapInterval(
            method="percentile",
            lower=_quantile(replicates, p_low),
            upper=_quantile(replicates, p_high),
            resamples=resamples,
            alpha=alpha,
        )

    return BootstrapInterval(
        method="bca",
        lower=_quantile(replicates, a1),
        upper=_quantile(replicates, a2),
        resamples=resamples,
        alpha=alpha,
    )


def wilcoxon_signed_rank_midrank(differences: Sequence[float]) -> WilcoxonResult:
    """Paired Wilcoxon signed-rank test with midrank ties.

    Uses exact ``2 * midrank`` subset-sum dynamic programming when the number of
    nonzero differences ``m <= 62``, and a tie-corrected, continuity-corrected
    normal approximation for ``m > 62``.
    """
    for idx, d in enumerate(differences):
        if not math.isfinite(d):
            raise ValueError(f"differences[{idx}] must be finite, got {d!r}")
    eps = 1e-12
    nonzero = [d for d in differences if abs(d) > eps]
    m = len(nonzero)
    if m == 0:
        return WilcoxonResult(nonzero_tasks=0, w_plus=0.0, w_minus=0.0, two_sided_p_value=None, exact=True)

    indexed = sorted(
        [(idx, abs(val), val > 0.0) for idx, val in enumerate(nonzero)],
        key=lambda item: item[1],
    )
    ranks = [0.0] * m
    tie_sizes: List[int] = []
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs(indexed[j][1] - indexed[i][1]) <= eps:
            j += 1
        midrank = 0.5 * float((i + 1) + j)
        for k in range(i, j):
            ranks[k] = midrank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j

    w_plus = sum(ranks[k] for k in range(m) if indexed[k][2])
    w_minus = sum(ranks[k] for k in range(m) if not indexed[k][2])
    total_rank_sum = 0.5 * float(m * (m + 1))
    mean_w = 0.5 * total_rank_sum
    observed_dev = abs(w_plus - mean_w)

    if m <= 62:
        two_ranks = [int(round(2.0 * r)) for r in ranks]
        total_two_rank = m * (m + 1)
        observed_two_w_plus = sum(two_ranks[k] for k in range(m) if indexed[k][2])
        observed_two_dev = abs(2 * observed_two_w_plus - total_two_rank)
        dp = [0] * (total_two_rank + 1)
        dp[0] = 1
        current_max = 0
        for r2 in two_ranks:
            for s in range(current_max, -1, -1):
                if dp[s] > 0:
                    dp[s + r2] += dp[s]
            current_max += r2
        extreme = sum(
            dp[s]
            for s in range(total_two_rank + 1)
            if abs(2 * s - total_two_rank) >= observed_two_dev
        )
        total_combos = 1 << m
        return WilcoxonResult(
            nonzero_tasks=m,
            w_plus=w_plus,
            w_minus=w_minus,
            two_sided_p_value=float(extreme) / float(total_combos),
            exact=True,
        )

    tie_correction = sum((float(t) ** 3 - float(t)) for t in tie_sizes) / 48.0
    variance = (float(m) * float(m + 1) * float(2 * m + 1)) / 24.0 - tie_correction
    if variance <= 0.0:
        return WilcoxonResult(nonzero_tasks=m, w_plus=w_plus, w_minus=w_minus, two_sided_p_value=None, exact=False)
    z = max(0.0, observed_dev - 0.5) / math.sqrt(variance)
    p = min(1.0, 2.0 * (1.0 - standard_normal_cdf(z)))
    return WilcoxonResult(nonzero_tasks=m, w_plus=w_plus, w_minus=w_minus, two_sided_p_value=p, exact=False)


def holm_bonferroni(
    p_values: Sequence[float],
    alpha: float = 0.05,
    *,
    eligible: Optional[Sequence[bool]] = None,
    allow_claims: bool = True,
) -> List[HolmStep]:
    """Holm-Bonferroni step-down familywise error rate control.

    Returns ``HolmStep`` entries aligned with the input order of ``p_values``.
    """
    m = len(p_values)
    if m == 0:
        raise ValueError("p_values must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if eligible is not None and len(eligible) != m:
        raise ValueError("eligible length must match p_values length")

    for idx, p in enumerate(p_values):
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"p_values[{idx}] must be in [0, 1], got {p!r}")

    ordered_indices = sorted(range(m), key=lambda idx: (p_values[idx], idx))
    results: List[Optional[HolmStep]] = [None] * m
    running_max_adj = 0.0
    still_rejecting = bool(allow_claims)

    for rank, idx in enumerate(ordered_indices):
        divisor = float(m - rank)
        threshold = alpha / divisor
        p = float(p_values[idx])
        running_max_adj = max(running_max_adj, min(1.0, p * divisor))
        slot_eligible = True if eligible is None else bool(eligible[idx])
        can_reject = still_rejecting and slot_eligible and (p <= threshold)
        if not can_reject:
            still_rejecting = False
        results[idx] = HolmStep(
            index=idx,
            raw_p_value=p,
            threshold=threshold,
            adjusted_p_value=running_max_adj,
            rejected=can_reject,
        )

    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Arm Contrast Comparison Pipeline
# ---------------------------------------------------------------------------


def parse_contrast_spec(spec: str) -> Tuple[str, str]:
    """Parse a contrast string such as ``'E:A'`` or ``'E-A'`` into ``('E', 'A')``."""
    text = spec.strip()
    if ":" in text:
        parts = text.split(":", 1)
    elif "-" in text:
        parts = text.split("-", 1)
    else:
        raise ValueError(f"invalid contrast specification {spec!r} (expected 'ARM_A:ARM_B')")
    arm_a, arm_b = parts[0].strip(), parts[1].strip()
    if not arm_a or not arm_b:
        raise ValueError(f"invalid contrast specification {spec!r} (both arms must be non-empty)")
    return arm_a, arm_b


def _task_rate_exact(rows: Sequence[TrialRow]) -> Fraction:
    passes = sum(1 for r in rows if r.passed)
    return Fraction(passes, len(rows))


def _evaluate_single_contrast(
    arm_a: str,
    arm_b: str,
    task_map: Mapping[str, Mapping[str, List[TrialRow]]],
    task_strata: Mapping[str, Optional[str]],
    *,
    resamples: int,
    seed: int,
    alpha: float,
    min_discordant: int,
) -> ContrastResult:
    paired_tasks = sorted(
        tid for tid, arms in task_map.items() if arm_a in arms and arm_b in arms
    )
    if not paired_tasks:
        raise ValueError(f"no paired tasks found for contrast '{arm_a}:{arm_b}'")

    strata_vals = [task_strata.get(tid) for tid in paired_tasks]
    has_any_stratum = any(s is not None for s in strata_vals)
    if has_any_stratum and any(s is None for s in strata_vals):
        raise ValueError(
            f"contrast '{arm_a}:{arm_b}' mixes tasks with and without stratum labels"
        )

    use_scaled_int = all(
        (1 <= len(task_map[tid][arm_a]) <= 20 and OUTCOME_SCALE % len(task_map[tid][arm_a]) == 0)
        and (1 <= len(task_map[tid][arm_b]) <= 20 and OUTCOME_SCALE % len(task_map[tid][arm_b]) == 0)
        for tid in paired_tasks
    )

    items: List[Tuple[str, float, Optional[int], Fraction]] = []
    for tid in paired_tasks:
        rows_a = task_map[tid][arm_a]
        rows_b = task_map[tid][arm_b]
        if use_scaled_int:
            na = len(rows_a)
            nb = len(rows_b)
            ua = sum(1 for r in rows_a if r.passed) * (OUTCOME_SCALE // na)
            ub = sum(1 for r in rows_b if r.passed) * (OUTCOME_SCALE // nb)
            diff_unit = ua - ub
            diff_float = float(diff_unit) / float(OUTCOME_SCALE)
            diff_frac = Fraction(diff_unit, OUTCOME_SCALE)
            items.append((tid, diff_float, diff_unit, diff_frac))
        else:
            fa = _task_rate_exact(rows_a)
            fb = _task_rate_exact(rows_b)
            diff_frac = fa - fb
            items.append((tid, float(diff_frac), None, diff_frac))

    n_total = len(items)
    if use_scaled_int:
        pos = sum(1 for _, _, u, _ in items if u is not None and u > 0)
        neg = sum(1 for _, _, u, _ in items if u is not None and u < 0)
        mean_diff = float(sum(u for _, _, u, _ in items if u is not None)) / float(OUTCOME_SCALE * n_total)
    else:
        pos = sum(1 for _, _, _, f in items if f > 0)
        neg = sum(1 for _, _, _, f in items if f < 0)
        mean_diff = float(sum((f for _, _, _, f in items), Fraction(0)) / n_total)

    discordant = pos + neg
    tied = n_total - discordant
    diffs = [d for _, d, _, _ in items]

    stratum_sizes_valid = True
    if has_any_stratum:
        by_stratum: Dict[str, List[Tuple[str, float, Optional[int], Fraction]]] = {}
        for item in items:
            s_key = task_strata[item[0]]
            assert s_key is not None
            by_stratum.setdefault(s_key, []).append(item)

        sum_v = 0.0
        sum_denom = 0.0
        for s_key in sorted(by_stratum.keys()):
            group = by_stratum[s_key]
            ng = len(group)
            if ng < 2:
                stratum_sizes_valid = False
                continue
            wg = float(ng) / float(n_total)
            if use_scaled_int:
                g_units = [u for _, _, u, _ in group if u is not None]
                if all(u == g_units[0] for u in g_units):
                    continue
                gd = [float(u) / float(OUTCOME_SCALE) for u in g_units]
                mean_g = float(sum(g_units)) / float(OUTCOME_SCALE * ng)
            else:
                g_fracs = [f for _, _, _, f in group]
                if all(f == g_fracs[0] for f in g_fracs):
                    continue
                gd = [float(f) for f in g_fracs]
                mean_g = float(sum(g_fracs, Fraction(0)) / ng)
            s2 = sum((x - mean_g) ** 2 for x in gd) / float(ng - 1)
            vg = (wg * wg * s2) / float(ng)
            sum_v += vg
            if vg > 0.0:
                sum_denom += (vg * vg) / float(ng - 1)

        if not stratum_sizes_valid:
            if n_total >= 2 and not all(x == diffs[0] for x in diffs):
                s2 = sum((x - mean_diff) ** 2 for x in diffs) / float(n_total - 1)
                sum_v = s2 / float(n_total)
                sum_denom = (sum_v * sum_v) / float(n_total - 1) if sum_v > 0.0 else 0.0
    else:
        sum_v = 0.0
        sum_denom = 0.0
        if n_total >= 2:
            all_equal = (
                all(it[2] == items[0][2] for it in items)
                if use_scaled_int
                else all(it[3] == items[0][3] for it in items)
            )
            if not all_equal:
                s2 = sum((x - mean_diff) ** 2 for x in diffs) / float(n_total - 1)
                sum_v = s2 / float(n_total)
                sum_denom = (sum_v * sum_v) / float(n_total - 1) if sum_v > 0.0 else 0.0

    se = math.sqrt(sum_v) if sum_v > 0.0 else 0.0
    df = (sum_v * sum_v) / sum_denom if (sum_v > 0.0 and sum_denom > 0.0) else None
    t_stat = (mean_diff / se) if (se > 0.0 and df is not None) else None
    raw_p = student_t_two_sided_pvalue(t_stat, df) if (t_stat is not None and df is not None and df > 0.0) else None

    eligible = (
        stratum_sizes_valid
        and se > 0.0
        and discordant >= min_discordant
        and raw_p is not None
    )
    slot_p = raw_p if (eligible and raw_p is not None) else 1.0

    def _mean_estimator(sample: Sequence[Tuple[str, float, Optional[int], Fraction]]) -> Optional[float]:
        if not sample:
            return None
        if use_scaled_int:
            return float(sum(it[2] for it in sample if it[2] is not None)) / float(OUTCOME_SCALE * len(sample))
        return float(sum((it[3] for it in sample), Fraction(0)) / len(sample))

    bootstrap_strata: Optional[Sequence[Optional[str]]] = (
        [task_strata[it[0]] for it in items] if has_any_stratum else None
    )
    interval = paired_cluster_bootstrap_bca(
        items,
        _mean_estimator,
        strata=bootstrap_strata,
        resamples=resamples,
        seed=seed,
        alpha=alpha,
    )
    wilcox = wilcoxon_signed_rank_midrank(diffs)

    return ContrastResult(
        label=f"{arm_a} - {arm_b}",
        arm_a=arm_a,
        arm_b=arm_b,
        task_count=n_total,
        discordant_task_count=discordant,
        positive_task_count=pos,
        negative_task_count=neg,
        tied_task_count=tied,
        mean_difference=mean_diff,
        percentage_points=mean_diff * 100.0,
        standard_error=se,
        degrees_of_freedom=df,
        t_statistic=t_stat,
        raw_two_sided_p_value=raw_p,
        holm_slot_p_value=slot_p,
        holm_threshold=None,
        holm_adjusted_p_value=None,
        eligible_for_primary_claim=eligible,
        rejected=False,
        interval=interval,
        wilcoxon=wilcox,
        stratified=has_any_stratum,
    )


def compare_arms(
    rows: Sequence[TrialRow],
    contrasts: Sequence[Union[str, Tuple[str, str]]],
    *,
    resamples: int = 10_000,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
    min_discordant: int = DEFAULT_MIN_DISCORDANT,
    allow_claims: bool = True,
) -> ComparisonReport:
    """Compare paired evaluation arms across tasks with Holm-Bonferroni FWER control."""
    if not rows:
        raise ValueError("rows must be non-empty")
    if not contrasts:
        raise ValueError("contrasts must be non-empty")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if min_discordant < 0:
        raise ValueError(f"min_discordant must be >= 0, got {min_discordant}")

    parsed: List[Tuple[str, str]] = []
    for spec in contrasts:
        if isinstance(spec, str):
            parsed.append(parse_contrast_spec(spec))
        elif isinstance(spec, tuple) and len(spec) == 2:
            arm_a, arm_b = str(spec[0]).strip(), str(spec[1]).strip()
            if not arm_a or not arm_b:
                raise ValueError(f"invalid contrast tuple {spec!r}")
            parsed.append((arm_a, arm_b))
        else:
            raise ValueError(f"invalid contrast specification {spec!r}")

    task_map: Dict[str, Dict[str, List[TrialRow]]] = {}
    task_strata: Dict[str, Optional[str]] = {}
    present_arms = set()
    for row in rows:
        present_arms.add(row.arm)
        task_map.setdefault(row.task_id, {}).setdefault(row.arm, []).append(row)
        existing_stratum = task_strata.get(row.task_id)
        if row.task_id in task_strata and existing_stratum != row.stratum:
            raise ValueError(
                f"task {row.task_id!r} has conflicting stratum labels: "
                f"{existing_stratum!r} vs {row.stratum!r}"
            )
        task_strata[row.task_id] = row.stratum

    for arm_a, arm_b in parsed:
        if arm_a not in present_arms:
            raise ValueError(f"arm {arm_a!r} not found in input rows (available: {sorted(present_arms)})")
        if arm_b not in present_arms:
            raise ValueError(f"arm {arm_b!r} not found in input rows (available: {sorted(present_arms)})")

    results: List[ContrastResult] = []
    for idx, (arm_a, arm_b) in enumerate(parsed):
        c_seed = (seed & MASK64) ^ (idx + 1)
        results.append(
            _evaluate_single_contrast(
                arm_a,
                arm_b,
                task_map,
                task_strata,
                resamples=resamples,
                seed=c_seed,
                alpha=alpha,
                min_discordant=min_discordant,
            )
        )

    steps = holm_bonferroni(
        [r.holm_slot_p_value for r in results],
        alpha=alpha,
        eligible=[r.eligible_for_primary_claim for r in results],
        allow_claims=allow_claims,
    )
    for res, step in zip(results, steps):
        res.holm_threshold = step.threshold
        res.holm_adjusted_p_value = step.adjusted_p_value
        res.eligible_for_primary_claim = res.eligible_for_primary_claim and bool(allow_claims)
        res.rejected = step.rejected

    return ComparisonReport(
        alpha=alpha,
        min_discordant=min_discordant,
        bootstrap_resamples=resamples,
        bootstrap_seed=seed & MASK64,
        task_count=len(task_map),
        total_rows=len(rows),
        contrasts=results,
    )
