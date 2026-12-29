# Changelog

All notable changes to pairedstat are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] — 2026-12-29

### Fixed
- `loaders._parse_repeat`: catch `OverflowError` (e.g. `float("inf")` / `float("nan")`)
  and raise `DataLoadError`.
- `loaders`: wrap `UnicodeDecodeError` as `DataLoadError` across CSV/TSV, JSONL,
  and JSON loaders; parse CSV via `io.StringIO(text, newline="")` and split JSONL
  on `r"\r\n|\n|\r"` so Unicode line separators (`\u2028`/`\u2029`) inside strings
  do not split rows.
- `stats.wilcoxon_signed_rank_midrank`: reject non-finite (`NaN`/`Inf`) differences
  with `ValueError`.
- Added `.gitattributes` enforcing LF line endings to match sibling repos.

## [0.1.0] — 2026-12-29

First release.

### Added
- `pairedstat.rng`: deterministic 64-bit `SplitMix64` PRNG with exact Lemire
  rejection sampling matching the Study 01 clean-room reference engine.
- `pairedstat.stats`: `standard_normal_cdf`, `inverse_standard_normal_cdf`
  (Acklam rational approximation), `student_t_two_sided_pvalue` (regularized
  incomplete beta continued fraction), `paired_cluster_bootstrap_bca`
  (stratified and unstratified, fixed-weight delete-1 jackknife acceleration,
  sparse-infinity percentile fallback), `wilcoxon_signed_rank_midrank` (exact
  `2 * midrank` subset-sum DP up to `m <= 62` with tie-adjusted normal
  approximation beyond), `holm_bonferroni` step-down FWER control, and
  `compare_arms` with sparse-discordance guards (`< 5` discordant tasks).
- `pairedstat.economics`: Intention-to-Treat (`ITT`) `cpvc_summary` retaining
  failed and unsettled rows, reporting `CPVC` (`inf` at 0 passes), bounded
  `completions_per_100_usd` (`0.0` at 0 passes), `headroom_stopped_count`, and
  `mean_unspent_fraction_at_stop`.
- `pairedstat.loaders`: generic CSV/TSV/JSONL loader, `evalkit` JSON report
  loader, and `Study01Ledger` JSON loader.
- `pairedstat.formatters`: Markdown, booktabs LaTeX, and strict RFC 8259 JSON
  renderers.
- `pairedstat` CLI (`compare`, `summary`, `-V`/`--version`) and
  `python -m pairedstat`. Pure Python standard library (`>=3.9`).
