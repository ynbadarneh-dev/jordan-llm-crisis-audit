# An Audit of Level Calibration, EMA Smoothing, and Narrative Sensitivity in LLM Crisis Simulators

**Author:** Yazan Badarneh ([ORCID: 0009-0004-9297-4933](https://www.google.com/search?q=https%3A%2F%2Forcid.org%2F0009-0004-9297-4933))  
**Contact:** info@yznbadarneh.com  
**Paper PDF:** [jordan\_llm\_crisis\_audit\_2026.pdf](https://www.google.com/search?q=jordan_llm_crisis_audit_2026.pdf)

## Overview
This repository contains the complete code, raw 10-seed simulation logs, lookahead probe logs, and LaTeX manuscript for our methodological audit of open-weights LLM crisis simulators (`Qwen2.5-3B-Instruct` and `Qwen2.5-7B-Instruct`, 4-bit NF4) evaluated on Jordan's eight-quarter COVID-19 unemployment series (Q1 2020–Q4 2021).

### Key Findings
1. **EMA Smoothing Drives Multi-Quarter Gains:** Applying offline Exponential Moving Average (`EMA_on_hybrid`, α=0.4) to stateless `hybrid_base` outputs reduces pseudo-OOS MAE by `-0.442 ± 0.060 pp` (3B) and `-0.502 ± 0.066 pp` (7B), and Welch-TOST supports equivalence with `full_stateful` within a post-hoc `±0.15 pp` margin (`p = 0.0072` and `p = 0.0168`).
2. **Noise-Masked Narrative Sensitivity:** `shuffled_shock` vs. `hybrid_base` is non-significant before smoothing, detectable in 3B after EMA (`0.69` vs. `0.95 pp`, `p = 0.0018`, uncorrected), and non-significant in 7B (`0.84` vs. `1.02 pp`, `p = 0.1923`).
3. **Level-Matched Constant Benchmark:** In 7B, `constant+EMA` (`0.74 pp`) outperforms `full_stateful` (`0.85 pp`).
4. **U-Shaped Scaling Sensitivity:** Pseudo-OOS accuracy hinges on `scaling=10` where predicted levels intersect the realized 2021 band.

## Repository Contents
- `run_jordan_llm_audit.py`: Full GPU audit script (1,920 calls across 80 runs, Reason-First JSON, explicit generation controls, lookahead probes, and baselines).
- `offline_deep_analysis.py`: Zero-GPU script computing Welch-TOST, `shuffled+EMA`, `constant+EMA`, per-seed correlations, directional accuracy, scaling sensitivity, and `trajectory_plot.png`.
- `audit_v3_quarterly.csv`: Quarterly predictions and MAEs for all 80 simulation runs.
- `audit_v3_raw_calls.csv`: Raw probabilities, retries, and generated `reason` strings for all 1,920 calls.
- `lookahead_probe_logs.json`: Verbatim responses to direct pretraining knowledge probes.
- `requirements.txt`: Pinned Python environment dependencies.
- `jordan_llm_policy_backtest.tex` & `trajectory_plot.png`: Complete IEEE LaTeX source and trajectory figure.

## Reproduction
```bash
pip install -r requirements.txt
# 1. Run full GPU audit (T4/P100 GPU required):
python run_jordan_llm_audit.py
# 2. Run offline statistical controls & generate trajectory_plot.png:
python offline_deep_analysis.py
```

## License
Code is released under the **MIT License** (`LICENSE`). Data logs and manuscript artifacts are provided for academic reproducibility.
