# pairedstat

**Zero-dependency matched-budget statistical inference for AI evaluations.**

Companion to [evalkit](https://github.com/nirry-dev/evalkit). Feed it paired
evaluation rows — CSV, TSV, JSONL, an `evalkit` JSON report, or a
`Study01Ledger` JSON export — and it computes stratified BCa cluster bootstrap
intervals, Welch–Satterthwaite paired tests, exact Wilcoxon signed-rank
midrank p-values, Holm–Bonferroni familywise error control, and
Intention-to-Treat (`ITT`) cost-per-verified-completion economics.

```text
$ pairedstat compare results.csv --contrasts E:A,C:B,D:C,E:D --boot 10000
# pairedstat Comparison Report

- **Tasks:** `12`
- **Rows:** `60`
- **Alpha (FWER):** `0.05`
- **Min discordant tasks:** `5`
- **Bootstrap resamples:** `10000` (seed `0x5101202612230002`)

## Paired Contrasts (Holm–Bonferroni at alpha = 0.05)

| Contrast | Delta (pp) | 95% CI (pp) | SE (pp) | df | t | Raw p | Holm Adj. p | Discordant (+/-) | Wilcoxon p | Reject H0 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `E - A` | +66.67 | [+41.67, +91.67] (bca) | 13.94 | 9.25 | 4.781 | 0.0009276 | 0.00371 | 8 (8/0) | 0.007812 | YES |
| `C - B` | +16.67 | [+0.00, +50.00] (bca) | 11.79 | 10.00 | 1.414 | 0.1877 | 1 | 2 (2/0) | 0.5 | guarded |
| `D - C` | +8.33 | [+0.00, +33.33] (bca) | 8.33 | 5.00 | 1.000 | 0.3632 | 1 | 1 (1/0) | 1 | guarded |
| `E - D` | +25.00 | [+8.33, +41.67] (bca) | 11.18 | 5.00 | 2.236 | 0.07559 | 1 | 3 (3/0) | 0.25 | guarded |

## Arm Economics (Intention-to-Treat)

| Arm | Attempts | Verified | Rate (%) | Total Spend | Unsettled | CPVC | Comp./$100 | 95% CPVC CI | Headroom Stops | Mean Unspent @ Stop |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `A` | 12 | 3 | 25.0 | $14.40 | $0.00 | $4.80 | 20.83 | [$2.88, $14.40] (percentile) | 0 | — |
| `B` | 12 | 5 | 41.7 | $10.80 | $0.00 | $2.16 | 46.30 | [$1.80, $5.40] (bca) | 1 | 70.0% |
| `C` | 12 | 7 | 58.3 | $12.00 | $0.00 | $1.71 | 58.33 | [$1.20, $2.00] (bca) | 0 | — |
| `D` | 12 | 8 | 66.7 | $12.60 | $0.00 | $1.58 | 63.49 | [$1.15, $2.10] (bca) | 0 | — |
| `E` | 12 | 11 | 91.7 | $13.20 | $0.00 | $1.20 | 83.33 | [$1.10, $1.65] (bca) | 0 | — |
```

No dependencies — just the Python standard library. Python 3.9+.

---

## Why

Reporting a bare pass-rate difference across a few dozen tasks invites three
classic evaluation mistakes:

1. **Ignoring pairing and multiple testing.** Arms evaluated on the same tasks
   are correlated, and testing four contrasts at `alpha = 0.05` inflates false
   positives. `pairedstat` runs paired task-cluster tests with Welch–Satterthwaite
   degrees of freedom and Holm–Bonferroni step-down FWER control.
2. **Trusting tiny discordant counts.** When fewer than 5 tasks actually differ
   between two arms, parametric p-values overstate confidence. The
   sparse-discordance guard forces `holm_slot_p_value = 1.0` and marks the
   contrast `guarded`.
3. **Dropping failed or unsettled spend.** Computing cost per pass only over
   successful runs hides budget waste. `cpvc_summary` is strictly
   Intention-to-Treat: it retains failed, headroom-stopped, and unsettled rows,
   reports `CPVC = inf` at 0 passes, and reports bounded `completions_per_100_usd`
   (`0.0` at 0 passes).

## Install

```bash
pip install pairedstat
```

Or vendor the `pairedstat/` package — it is pure Python standard library with
no build step.

## Input formats

- **CSV / TSV** (`.csv`, `.tsv`) and **JSONL** (`.jsonl`, `.ndjson`) with
  required fields `task_id`, `arm`, `repeat`, `passed`, `cost_usd`, and optional
  fields `stratum`, `headroom_stopped`, `unsettled_usd`, `budget_usd`.
- **`evalkit` JSON** — single report (`--arm NAME` to label it), `{"arms": {...}}`,
  or `{"reports": [...]}` / list of reports.
- **`Study01Ledger` JSON** — decoded directly from the Study 01 ledger schema
  (pass `include_b1=True` in Python to expose first-checkpoint `B1` rows).

## Use it

### On the command line

```bash
pairedstat compare results.csv --contrasts E:A,C:B,D:C,E:D --boot 10000 --seed 0x5101202612230002 --alpha 0.05 --format markdown
pairedstat compare results.csv --contrasts E:A,C:B --format latex
pairedstat compare results.jsonl --contrasts E:A --format json
pairedstat summary results.csv --format markdown
```

Exit status: `0` on success, `2` for invalid arguments or unreadable input.
Also runnable as `python -m pairedstat`.

### In Python

```python
from pairedstat import compare_arms, cpvc_summary, load_rows

rows = load_rows("results.csv")
report = compare_arms(rows, ["E:A", "C:B", "D:C", "E:D"], resamples=10_000)
economics = cpvc_summary(rows, resamples=10_000)

[(c.label, round(c.percentage_points, 2), c.rejected) for c in report.contrasts]
[(e.arm, e.cost_per_verified_completion_usd, round(e.completions_per_100_usd, 2)) for e in economics]
```

Lower-level primitives are exported directly:

- `SplitMix64` — bit-exact 64-bit PRNG with Lemire unbiased bounded sampling.
- `standard_normal_cdf`, `inverse_standard_normal_cdf` (Acklam rational
  approximation), `student_t_two_sided_pvalue` (regularized incomplete beta).
- `paired_cluster_bootstrap_bca` — stratified (fixed-weight delete-1 jackknife)
  and unstratified BCa bootstrap with sparse-infinity percentile fallback.
- `wilcoxon_signed_rank_midrank` — exact `2 * midrank` subset-sum DP up to
  `m <= 62` nonzero differences, tie-adjusted normal approximation beyond.
- `holm_bonferroni` — step-down FWER adjustment returning threshold, monotone
  adjusted p-value, and rejection decision per slot.

## What it is not

- **Not a runner.** It does not call models or grade outputs; run your suite
  with [evalkit](https://github.com/nirry-dev/evalkit) or your own harness, then
  hand the rows to `pairedstat`.
- **Not a substitute for pre-registration.** Choose your contrasts, alpha, and
  seed before inspecting outcomes.

## License

MIT. Part of [Nirry Labs](https://nirry.net) — local-first AI research tools,
dependency-light and auditable by design.
