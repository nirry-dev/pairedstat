"""Command-line interface for ``pairedstat``.

    pairedstat compare results.csv --contrasts E:A,C:B,D:C,E:D --boot 10000
    pairedstat summary results.jsonl --format json

Exit status: 0 on success, 2 on invalid arguments or unreadable/invalid input.
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional, Sequence

from . import __version__
from .economics import cpvc_summary
from .formatters import format_comparison, format_summary
from .loaders import DataLoadError, load_rows
from .rng import DEFAULT_BOOTSTRAP_SEED
from .stats import DEFAULT_MIN_DISCORDANT, compare_arms


def _parse_seed(raw: str) -> int:
    try:
        return int(raw, 0)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"invalid integer seed {raw!r}: {err}") from None


def _parse_contrasts_arg(raw: str) -> List[str]:
    specs = [item.strip() for item in raw.split(",") if item.strip()]
    if not specs:
        raise argparse.ArgumentTypeError("--contrasts must contain at least one contrast (e.g. E:A,C:B)")
    return specs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pairedstat",
        description="Matched-budget statistical inference CLI for AI evaluations (zero dependencies).",
    )
    parser.add_argument("-V", "--version", action="version", version=f"pairedstat {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    cmp_p = subparsers.add_parser(
        "compare",
        help="Compare paired arms with BCa cluster bootstrap, Holm-Bonferroni, and Wilcoxon.",
    )
    cmp_p.add_argument("input", help="Input CSV, TSV, JSONL, evalkit JSON, or Study01Ledger JSON.")
    cmp_p.add_argument(
        "--contrasts",
        required=True,
        type=_parse_contrasts_arg,
        help="Comma-separated contrasts, e.g. E:A,C:B,D:C,E:D.",
    )
    cmp_p.add_argument("--boot", type=int, default=10_000, help="Bootstrap resamples (default: 10000).")
    cmp_p.add_argument(
        "--seed",
        type=_parse_seed,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"SplitMix64 bootstrap seed (decimal or hex, default: {hex(DEFAULT_BOOTSTRAP_SEED)}).",
    )
    cmp_p.add_argument("--alpha", type=float, default=0.05, help="Familywise error rate alpha (default: 0.05).")
    cmp_p.add_argument(
        "--min-discordant",
        type=int,
        default=DEFAULT_MIN_DISCORDANT,
        help=f"Minimum discordant tasks required for primary claims (default: {DEFAULT_MIN_DISCORDANT}).",
    )
    cmp_p.add_argument(
        "--format",
        choices=("markdown", "latex", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    cmp_p.add_argument("--arm", default=None, help="Override arm name for single-report evalkit JSON input.")

    sum_p = subparsers.add_parser(
        "summary",
        help="Summarize ITT completion rates, spend, CPVC, and completions per $100 per arm.",
    )
    sum_p.add_argument("input", help="Input CSV, TSV, JSONL, evalkit JSON, or Study01Ledger JSON.")
    sum_p.add_argument("--boot", type=int, default=10_000, help="Bootstrap resamples for CPVC CI (default: 10000).")
    sum_p.add_argument(
        "--seed",
        type=_parse_seed,
        default=DEFAULT_BOOTSTRAP_SEED,
        help=f"SplitMix64 bootstrap seed (decimal or hex, default: {hex(DEFAULT_BOOTSTRAP_SEED)}).",
    )
    sum_p.add_argument("--alpha", type=float, default=0.05, help="Confidence interval alpha (default: 0.05).")
    sum_p.add_argument(
        "--format",
        choices=("markdown", "latex", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    sum_p.add_argument("--arm", default=None, help="Override arm name for single-report evalkit JSON input.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        rows = load_rows(args.input, arm_name=args.arm)
        if args.command == "compare":
            report = compare_arms(
                rows,
                args.contrasts,
                resamples=args.boot,
                seed=args.seed,
                alpha=args.alpha,
                min_discordant=args.min_discordant,
            )
            economics = cpvc_summary(
                rows,
                resamples=args.boot,
                seed=args.seed,
                alpha=args.alpha,
            )
            sys.stdout.write(format_comparison(report, fmt=args.format, economics=economics))
        elif args.command == "summary":
            economics = cpvc_summary(
                rows,
                resamples=args.boot,
                seed=args.seed,
                alpha=args.alpha,
            )
            task_count = len({r.task_id for r in rows})
            sys.stdout.write(
                format_summary(
                    economics,
                    fmt=args.format,
                    alpha=args.alpha,
                    task_count=task_count,
                    total_rows=len(rows),
                )
            )
        else:
            parser.error(f"unknown command {args.command!r}")
    except (DataLoadError, ValueError) as err:
        print(f"pairedstat: {err}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
