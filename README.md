# An Audit of Level Calibration, EMA Smoothing, and Narrative Sensitivity in LLM Crisis Simulators

**Author:** Yazan Badarneh ([ORCID 0009-0004-9297-4933](https://orcid.org/0009-0004-9297-4933))
**Contact:** [info@yznbadarneh.com](mailto:info@yznbadarneh.com)
**Paper (v1):** [jordan_llm_crisis_audit_2026.pdf](jordan_llm_crisis_audit_2026.pdf)
**DOI:** _to be added after the Zenodo release_

> **Read first:** [`ERRATA_AND_NOTES.md`](ERRATA_AND_NOTES.md) corrects and clarifies several statements in the PDF
> (Wilcoxon p-values, the meaning of `constant+EMA`, one-sided tests, a trivial baseline for directional accuracy).
> Where the errata and the PDF differ, the errata take precedence.

## Overview

This repository contains the code, raw 10-seed simulation logs, lookahead probe logs, and supplementary analyses for a
methodological audit of open-weights LLM crisis simulators (`Qwen2.5-3B-Instruct` and `Qwen2.5-7B-Instruct`, 4-bit NF4),
evaluated on Jordan's eight-quarter COVID-19 unemployment series (Q1 2020 to Q4 2021). The pseudo-out-of-sample (pseudo-OOS)
horizon is Q4 2020 to Q4 2021 (5 quarters). The scaling factor (10) and smoothing weight (0.4) were carried over from earlier
exploration on the same series, so "pseudo-OOS" means a held-out horizon of a tuned model, not a clean out-of-sample test.

## Key Findings (see the errata for qualifications)

1. **Offline EMA closes the gap to `full_stateful`.** Applying an offline exponential moving average (decay weight 0.4 on the
   previous state) to stateless `hybrid_base` outputs lowers pseudo-OOS MAE by 0.442 ± 0.060 pp (3B) and 0.502 ± 0.066 pp (7B),
   in 10/10 paired seeds. Welch-TOST supports equivalence between `full_stateful` and offline `EMA_on_hybrid` within a
   post-hoc margin of ±0.15 pp (p = 0.0072 and 0.0168); equivalence is not supported at ±0.10 pp.
2. **Narrative sensitivity is detectable only after smoothing, and only in 3B.** `EMA_on_hybrid` vs `shuffled+EMA`: 0.69 vs 0.95 pp
   in 3B (Mann-Whitney p = 0.0018 one-sided, 0.0036 two-sided, uncorrected) and 0.84 vs 1.02 pp in 7B (p = 0.1923 one-sided).
   Before smoothing, `shuffled_shock` vs `hybrid_base` shows no detectable difference at n = 10.
3. **In 7B, `full_stateful` is not distinguishable from a level-matched constant.** The constant (0.74 pp) is a plain constant
   set from the `hybrid_base` Q1-Q3 mean, and the comparison depends on the chosen level (0.91 pp if the level comes from
   `full_stateful` itself). In 3B, `full_stateful` (0.65 pp) is clearly better than the constant (1.11 pp).
4. **Level calibration dominates.** Rescaling saved outputs offline (s in {6, 8, 10, 12}) gives a U-shaped error curve with the
   minimum at s = 10. Prompts were not re-run for other values of s.
5. **Directional accuracy is not evidence of skill.** "Always predict up" scores 71.4% on the 7 transitions; model accuracies
   (55.7% to 75.7%) are not above it.

## Repository Contents

| File | Description |
|---|---|
| `jordan_llm_crisis_audit_2026.pdf` | Paper, v1 (unchanged). |
| `ERRATA_AND_NOTES.md` | Corrections and clarifications to the PDF. |
| `run_jordan_llm_audit.py` | Full GPU audit: 2 models x 4 arms x 10 seeds x 8 quarters x 3 cohorts = 1,920 calls, Reason-First JSON, explicit generation controls, lookahead probes, fair baselines. |
| `offline_deep_analysis.py` | Zero-GPU: Welch-TOST, `shuffled+EMA`, level-matched constant, directional accuracy, `trajectory_plot.png`. |
| `supplementary_analysis.py` | Zero-GPU: paired t and Wilcoxon (one- and two-sided), Mann-Whitney (both sides), correlations, scaling sweep, Classical/Smoothed ABM, directional accuracy vs the always-up baseline, sensitivity of the constant baseline. |
| `supplementary_results.txt` | Output of `supplementary_analysis.py`. |
| `audit_v3_quarterly.csv` | Quarterly predictions and MAEs for all 80 runs. |
| `audit_v3_raw_calls.csv` | Per-call probabilities (after clipping and the Public-cohort multiplier), retries, and generated `reason` strings for all 1,920 calls (0 parse failures, 0 retries). |
| `lookahead_probe_logs.json` | Verbatim replies to the two direct pretraining-knowledge probes. |
| `trajectory_plot.png` | Figure 1 of the paper. |
| `requirements.txt` | Python dependencies. |
| `jordan_llm_policy_backtest.tex` | LaTeX source of an earlier manuscript version; it does not match the PDF. |
| `license.md` | MIT License. |

## Reproduction

```bash
pip install -r requirements.txt

# 1. (Optional) Re-run the full GPU audit. A CUDA GPU is required (the original run used a T4/P100-class GPU).
python run_jordan_llm_audit.py

# 2. Offline statistics from the shipped CSV (no GPU):
python offline_deep_analysis.py       # TOST, Mann-Whitney, directional accuracy, trajectory_plot.png
python supplementary_analysis.py      # all remaining numbers in the paper + robustness checks
```

Notes:
- 4-bit sampling on GPU may not be bit-for-bit reproducible across hardware and library versions. The shipped CSV files are the
  reference for every number in the paper; the two offline scripts reproduce them exactly from those files.
- Generation settings: `do_sample=True`, temperature 0.4, `top_p=1.0`, `top_k=0`, `repetition_penalty=1.0`,
  `max_new_tokens=180`, seeds 42-51, bitsandbytes NF4 with float16 compute.

## Limitations

One national shock (8 quarterly points, 5 pseudo-OOS), two models from one family, hyperparameters (scaling = 10, decay weight = 0.4)
chosen during earlier exploration on the same series, stylized cohort weights and savings buffers, author-written shock narratives,
and seed-level statistics that capture sampling variance only. See the errata for details.

## Citation

```
Badarneh, Y. (2026). An Audit of Level Calibration, EMA Smoothing, and Narrative Sensitivity in LLM Crisis Simulators.
Code and data: https://github.com/ynbadarneh-dev/jordan-llm-crisis-audit  (DOI to be added)
```

## License

Code is released under the MIT License (see `license.md`). Data logs and manuscript artifacts are provided for academic reproducibility.
