"""Output formatters: Markdown, booktabs LaTeX, and strict RFC 8259 JSON."""

from __future__ import annotations

import json
import math
from typing import List, Optional, Sequence

from .economics import ArmEconomics
from .stats import BootstrapInterval, ComparisonReport

__all__ = ["format_comparison", "format_summary"]


def _latex_escape(text: str) -> str:
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def _fmt_ci_pp(ci: BootstrapInterval) -> str:
    if ci.lower is None and ci.upper is None:
        return "unavailable"
    lo_s = f"{ci.lower * 100.0:+.2f}" if ci.lower is not None else "-inf"
    hi_s = f"{ci.upper * 100.0:+.2f}" if ci.upper is not None else "+inf"
    return f"[{lo_s}, {hi_s}] ({ci.method})"


def _fmt_ci_usd(ci: BootstrapInterval) -> str:
    if ci.lower is None and ci.upper is None:
        return "unavailable"
    lo_s = f"${ci.lower:.2f}" if ci.lower is not None else "$0.00"
    hi_s = f"${ci.upper:.2f}" if ci.upper is not None else "inf"
    return f"[{lo_s}, {hi_s}] ({ci.method})"


def _fmt_ci_pp_latex(ci: BootstrapInterval) -> str:
    if ci.lower is None and ci.upper is None:
        return "--"
    lo_s = f"{ci.lower * 100.0:+.2f}" if ci.lower is not None else r"-\infty"
    hi_s = f"{ci.upper * 100.0:+.2f}" if ci.upper is not None else r"+\infty"
    return f"$[{lo_s}, {hi_s}]$"


def _fmt_ci_usd_latex(ci: BootstrapInterval) -> str:
    if ci.lower is None and ci.upper is None:
        return "--"
    lo_s = f"\\${ci.lower:.2f}" if ci.lower is not None else r"\$0.00"
    hi_s = f"\\${ci.upper:.2f}" if ci.upper is not None else r"\infty"
    return f"[{lo_s}, {hi_s}]"


def _ci_pct_label(alpha: float) -> str:
    pct = (1.0 - alpha) * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}%"
    return f"{pct:.1f}%"


def _render_economics_markdown(economics: Sequence[ArmEconomics], alpha: float) -> List[str]:
    ci_lbl = _ci_pct_label(alpha)
    lines = [
        "## Arm Economics (Intention-to-Treat)",
        "",
        f"| Arm | Attempts | Verified | Rate (%) | Total Spend | Unsettled | CPVC | Comp./$100 | {ci_lbl} CPVC CI | Headroom Stops | Mean Unspent @ Stop |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for e in economics:
        cpvc_s = f"${e.cost_per_verified_completion_usd:.2f}" if math.isfinite(e.cost_per_verified_completion_usd) else "inf"
        unspent_s = (
            f"{e.mean_unspent_fraction_at_stop * 100.0:.1f}%"
            if e.mean_unspent_fraction_at_stop is not None
            else "—"
        )
        lines.append(
            f"| `{e.arm}` | {e.attempts} | {e.verified_completions} | {e.completion_rate * 100.0:.1f} | "
            f"${e.total_spend_usd:.2f} | ${e.total_unsettled_usd:.2f} | {cpvc_s} | "
            f"{e.completions_per_100_usd:.2f} | {_fmt_ci_usd(e.cpvc_interval)} | "
            f"{e.headroom_stopped_count} | {unspent_s} |"
        )
    return lines


def _render_economics_latex(economics: Sequence[ArmEconomics], alpha: float) -> List[str]:
    ci_lbl = _ci_pct_label(alpha).replace("%", r"\%")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Intention-to-Treat (ITT) arm economics and CPVC summary.}",
        r"\label{tab:pairedstat-economics}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        f"Arm & Attempts & Verified & Rate (\\%) & Spend & CPVC & Comp./\\$100 & {ci_lbl} CPVC CI & Stops \\\\",
        r"\midrule",
    ]
    for e in economics:
        cpvc_s = f"\\${e.cost_per_verified_completion_usd:.2f}" if math.isfinite(e.cost_per_verified_completion_usd) else r"$\infty$"
        lines.append(
            f"{_latex_escape(e.arm)} & {e.attempts} & {e.verified_completions} & "
            f"{e.completion_rate * 100.0:.1f} & \\${e.total_spend_usd:.2f} & {cpvc_s} & "
            f"{e.completions_per_100_usd:.2f} & {_fmt_ci_usd_latex(e.cpvc_interval)} & "
            f"{e.headroom_stopped_count} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return lines


def format_comparison(
    report: ComparisonReport,
    fmt: str = "markdown",
    *,
    economics: Optional[Sequence[ArmEconomics]] = None,
) -> str:
    """Format a ``ComparisonReport`` (and optional ITT economics) as Markdown, LaTeX, or JSON."""
    mode = fmt.lower()
    if mode == "json":
        payload = report.to_dict()
        if economics is not None:
            payload["economics"] = [e.to_dict() for e in economics]
        return json.dumps(payload, indent=2, allow_nan=False) + "\n"

    ci_lbl = _ci_pct_label(report.alpha)
    if mode == "markdown":
        lines = [
            "# pairedstat Comparison Report",
            "",
            f"- **Tasks:** `{report.task_count}`",
            f"- **Rows:** `{report.total_rows}`",
            f"- **Alpha (FWER):** `{report.alpha}`",
            f"- **Min discordant tasks:** `{report.min_discordant}`",
            f"- **Bootstrap resamples:** `{report.bootstrap_resamples}` (seed `{hex(report.bootstrap_seed)}`)",
            "",
            f"## Paired Contrasts (Holm–Bonferroni at alpha = {report.alpha})",
            "",
            f"| Contrast | Delta (pp) | {ci_lbl} CI (pp) | SE (pp) | df | t | Raw p | Holm Adj. p | Discordant (+/-) | Wilcoxon p | Reject H0 |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
        for c in report.contrasts:
            df_s = f"{c.degrees_of_freedom:.2f}" if c.degrees_of_freedom is not None else "—"
            t_s = f"{c.t_statistic:.3f}" if c.t_statistic is not None else "—"
            raw_p = f"{c.raw_two_sided_p_value:.4g}" if c.raw_two_sided_p_value is not None else "—"
            holm_p = f"{c.holm_adjusted_p_value:.4g}" if c.holm_adjusted_p_value is not None else "—"
            w_p = f"{c.wilcoxon.two_sided_p_value:.4g}" if c.wilcoxon.two_sided_p_value is not None else "—"
            disc_s = f"{c.discordant_task_count} ({c.positive_task_count}/{c.negative_task_count})"
            rej_s = "YES" if c.rejected else ("no" if c.eligible_for_primary_claim else "guarded")
            lines.append(
                f"| `{c.label}` | {c.percentage_points:+.2f} | {_fmt_ci_pp(c.interval)} | "
                f"{c.standard_error * 100.0:.2f} | {df_s} | {t_s} | {raw_p} | {holm_p} | "
                f"{disc_s} | {w_p} | {rej_s} |"
            )
        if economics:
            lines.append("")
            lines.extend(_render_economics_markdown(economics, report.alpha))
        lines.append("")
        return "\n".join(lines)

    if mode == "latex":
        ci_tex = ci_lbl.replace("%", r"\%")
        lines = [
            "% Auto-generated by pairedstat",
            r"\begin{table}[t]",
            r"\centering",
            f"\\caption{{Paired contrasts (Holm--Bonferroni $\\alpha={report.alpha}$, $B={report.bootstrap_resamples}$).}}",
            r"\label{tab:pairedstat-contrasts}",
            r"\begin{tabular}{lrrrrrrl}",
            r"\toprule",
            f"Contrast & $\\Delta$ (pp) & SE (pp) & $\\nu$ & $t$ & $p_{{\\mathrm{{Holm}}}}$ & {ci_tex} CI (pp) & Decision \\\\",
            r"\midrule",
        ]
        for c in report.contrasts:
            df_s = f"{c.degrees_of_freedom:.1f}" if c.degrees_of_freedom is not None else "--"
            t_s = f"{c.t_statistic:.2f}" if c.t_statistic is not None else "--"
            hp_s = f"{c.holm_adjusted_p_value:.4f}" if c.holm_adjusted_p_value is not None else "--"
            dec_s = r"Reject $H_0$" if c.rejected else (r"Retain $H_0$" if c.eligible_for_primary_claim else "Guarded")
            lines.append(
                f"{_latex_escape(c.label)} & ${c.percentage_points:+.2f}$ & ${c.standard_error * 100.0:.2f}$ & "
                f"{df_s} & {t_s} & {hp_s} & {_fmt_ci_pp_latex(c.interval)} & {dec_s} \\\\"
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        if economics:
            lines.append("")
            lines.extend(_render_economics_latex(economics, report.alpha))
        lines.append("")
        return "\n".join(lines)

    raise ValueError(f"unsupported format {fmt!r} (expected 'markdown', 'latex', or 'json')")


def format_summary(
    economics: Sequence[ArmEconomics],
    fmt: str = "markdown",
    *,
    alpha: float = 0.05,
    task_count: Optional[int] = None,
    total_rows: Optional[int] = None,
) -> str:
    """Format ITT arm economics as Markdown, LaTeX, or strict JSON."""
    mode = fmt.lower()
    if mode == "json":
        payload = {
            "alpha": alpha,
            "task_count": task_count,
            "total_rows": total_rows,
            "economics": [e.to_dict() for e in economics],
        }
        return json.dumps(payload, indent=2, allow_nan=False) + "\n"

    if mode == "markdown":
        lines = ["# pairedstat Arm Summary", ""]
        if task_count is not None:
            lines.append(f"- **Tasks:** `{task_count}`")
        if total_rows is not None:
            lines.append(f"- **Rows:** `{total_rows}`")
        if task_count is not None or total_rows is not None:
            lines.append("")
        lines.extend(_render_economics_markdown(economics, alpha))
        lines.append("")
        return "\n".join(lines)

    if mode == "latex":
        lines = ["% Auto-generated by pairedstat"]
        lines.extend(_render_economics_latex(economics, alpha))
        lines.append("")
        return "\n".join(lines)

    raise ValueError(f"unsupported format {fmt!r} (expected 'markdown', 'latex', or 'json')")
