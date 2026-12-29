"""Zero-dependency matched-budget statistical inference for AI evaluations."""

from .economics import ArmEconomics, cpvc_summary
from .formatters import format_comparison, format_summary
from .loaders import DataLoadError, TrialRow, load_rows
from .rng import DEFAULT_BOOTSTRAP_SEED, MASK64, SplitMix64
from .stats import (
    DEFAULT_MIN_DISCORDANT,
    OUTCOME_SCALE,
    BootstrapInterval,
    ComparisonReport,
    ContrastResult,
    HolmStep,
    WilcoxonResult,
    compare_arms,
    holm_bonferroni,
    inverse_standard_normal_cdf,
    paired_cluster_bootstrap_bca,
    parse_contrast_spec,
    standard_normal_cdf,
    student_t_two_sided_pvalue,
    wilcoxon_signed_rank_midrank,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SplitMix64",
    "MASK64",
    "DEFAULT_BOOTSTRAP_SEED",
    "OUTCOME_SCALE",
    "DEFAULT_MIN_DISCORDANT",
    "TrialRow",
    "DataLoadError",
    "load_rows",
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
    "ArmEconomics",
    "cpvc_summary",
    "format_comparison",
    "format_summary",
]
