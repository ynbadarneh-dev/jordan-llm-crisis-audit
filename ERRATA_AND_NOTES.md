# Errata and Clarifying Notes (v1)

Companion to `jordan_llm_crisis_audit_2026.pdf` (unchanged). Every number below is reproduced by
`supplementary_analysis.py` (output in `supplementary_results.txt`) from `audit_v3_quarterly.csv`.
Where this file and the PDF differ, this file takes precedence.

## A. Corrections

**A1. Wilcoxon p-values (Results, finding 1).** The PDF states "paired t and Wilcoxon p < 0.001".
With n = 10 the smallest attainable two-sided exact Wilcoxon p is 2/1024 = 0.00195.
Correct values:

| Model | paired t (two-sided) | paired t (one-sided) | Wilcoxon (two-sided exact) | Wilcoxon (one-sided) |
|---|---|---|---|---|
| 3B | 4.43e-08 | 2.22e-08 | 0.00195 | 0.00098 |
| 7B | 3.32e-08 | 1.66e-08 | 0.00195 | 0.00098 |

"p < 0.001" holds for the paired t-test (both directions) and for the one-sided Wilcoxon only.
These p-values reflect seed-to-seed sampling variance on one 5-quarter series, not generalization across time.

**A2. Mann-Whitney test direction (Results, finding 2).** The reported p = 0.0018 (3B) and p = 0.1923 (7B)
are one-sided (`alternative="less"`). Two-sided: 0.0036 (3B) and 0.3847 (7B). The 3B result remains
significant two-sided. Before smoothing, shuffled_shock vs hybrid_base: two-sided p = 0.162 (3B), 0.623 (7B);
this means "not detected at n = 10", not "absent".

**A3. "constant+EMA" is a plain constant.** The EMA of a constant sequence is that constant, so
`constant+EMA` equals the level-matched constant (1.11 pp in 3B, 0.74 pp in 7B). The smoothing step does not
change it. The level is the mean of hybrid_base Q1-Q3 predictions across seeds, and the result is sensitive to
that choice:

| Model | level from hybrid_base (paper) | per-seed version | level from full_stateful's own Q1-Q3 | full_stateful |
|---|---|---|---|---|
| 3B | 1.11 | 1.15 +/- 0.19 | 1.38 | 0.65 +/- 0.06 |
| 7B | 0.74 | 0.76 +/- 0.06 | 0.91 | 0.85 +/- 0.10 |

In 7B the statement "a level-matched constant outperforms full_stateful" holds only for the hybrid_base level
and with overlapping seed intervals; with the full_stateful level the constant is worse (0.91 vs 0.85).
The supported claim is narrower: in 7B, full_stateful is not distinguishable from a level-matched constant,
whereas in 3B full_stateful is clearly better.

**A4. Directional accuracy needs a trivial baseline (Results, finding 3).** The 7 true transitions are
up, up, up, up, down, down, up, so "always predict up" scores 71.4%. Reported accuracies: full_stateful 68.6% (3B)
and 75.7% (7B); hybrid_base (no EMA, stateless) already scores 71.4% in 7B. A binomial test of 5/7 against 0.5
gives one-sided p = 0.227. Directional accuracy therefore does not support attributing skill to statefulness or EMA.

**A5. Smoothed ABM.** Recomputed pseudo-OOS MAE is 3.05 pp (PDF: 3.04); rounding only.

## B. Clarifications

**B1. EMA parameter convention.** The code and the PDF's methodology equation use
`U_t = 0.4 * U_{t-1} + 0.6 * U_raw`. Here "alpha = 0.4" is the weight on the previous state. In the common
convention (alpha = weight on the new observation) this is alpha = 0.6.

**B2. Public-sector multiplier.** The "x0.05 public-sector wage protection" is not a prompt constraint. It is applied
in code to the model's output (`lp *= 0.05` for the Public_Formal cohort) in hybrid_base, shuffled_shock and
full_stateful, but not in naive. The naive vs hybrid_base difference therefore mixes prompt content with this rule.
The Public cohort (weight 0.232) contributes almost nothing to every non-naive prediction.

**B3. Scaling sweep.** The sweep rescales saved full_stateful outputs offline:
`U = 19.2 + (s/10) * (U_saved - 19.2)`. Prompts were not re-run, so the prior-quarter state text (computed at s = 10)
is not re-generated for other s. Because the choice s = 10 came from earlier exploration on the same series,
the "pseudo-OOS" labels describe a held-out horizon of a tuned model, not a clean out-of-sample test.

**B4. Lookahead probes.** The probes offer "Unknown" as an allowed answer, use greedy decoding, and the logged
replies are generic refusals ("I don't have access to real-time or historical data"). They show that the models
decline to recite the figures, not that the figures are absent from pretraining. Stronger tests (forced numeric guess,
completion-style prompts, log-probabilities, control countries or years) are future work.

**B5. Run integrity.** `audit_v3_raw_calls.csv` contains 1,920 calls, 0 parse failures and 0 retries, so the
T = 0.6 fallback in the code never ran and all generation used T = 0.4. Raw (pre-clipping) probabilities are not logged;
51 of 1,280 non-Public values were clipped at 1.0.

**B6. Terminology.** "Calls" means scored queries (2 models x 4 arms x 10 seeds x 8 quarters x 3 cohorts = 1,920).
Seed-level intervals capture LLM sampling variance only; the evaluation series has 5 pseudo-out-of-sample points.

## C. Repository notes

- `jordan_llm_policy_backtest.tex` is an earlier manuscript version and does not match the PDF.
- Analyses not produced by `offline_deep_analysis.py` (paired tests, correlations, scaling, ABM, directional baseline)
  are in `supplementary_analysis.py`.
