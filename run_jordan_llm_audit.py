"""
Comprehensive Audit Script (v3) for:
"Statefulness, Structural Grounding, and Persistence: A 10-Seed Methodological Audit
of Open-Weights LLM Crisis Simulators on Jordan's 2020-2021 Labor Shock"

Author: Yazan Badarneh (ORCID: 0009-0004-9297-4933)
Email: info@yznbadarneh.com
"""

import gc
import json
import random
import re
import numpy as np
import pandas as pd
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ==============================================================================
# 1. OFFICIAL GROUND TRUTH & STYLIZED BENCHMARK DATA (JORDAN 2020-2021)
# ==============================================================================
QS_8 = ["Q1_2020", "Q2_2020", "Q3_2020", "Q4_2020", "Q1_2021", "Q2_2021", "Q3_2021", "Q4_2021"]
OOS_QS = ["Q4_2020", "Q1_2021", "Q2_2021", "Q3_2021", "Q4_2021"]
DOS_GT_8Q = {
    "Q1_2020": 19.3, "Q2_2020": 23.0, "Q3_2020": 23.9, "Q4_2020": 24.7,
    "Q1_2021": 25.0, "Q2_2021": 24.8, "Q3_2021": 23.2, "Q4_2021": 23.3,
}

SHOCKS_CONTEMP = {
    "Q1_2020": "COVID-19 cases reach 69 in March. Defense Law activated late March. Inbound air travel restricted.",
    "Q2_2020": "Total nationwide curfew and Defense Orders active. Non-essential businesses closed. Borders and airports closed.",
    "Q3_2020": "Phased business reopening with health restrictions. Central Bank JD 500M SME loan facility active. Borders remain restricted.",
    "Q4_2020": "Rising daily COVID-19 cases; weekend curfews and evening hour limits enforced. International tourism remains closed.",
    "Q1_2021": "High daily caseloads; Friday curfews and extended evening curfews enforced. Indoor dining and events restricted.",
    "Q2_2021": "Vaccination rollout ongoing; gradual easing of weekend curfews and partial reopening of schools and services.",
    "Q3_2021": "Domestic movement restrictions lifted; in-person schooling resumes; regional border travel partially reopened.",
    "Q4_2021": "Full domestic economic activity open; international travel operating under health protocols; global supply-chain inflation rising.",
}

COHORTS = [
    {"id": "Public_Formal", "weight": 0.232, "informal": False, "savings_months": 1.5,
     "desc": "Public sector employee in Jordan (23.2% of workforce), formal contract, wage protected under Defense Law."},
    {"id": "Private_Formal", "weight": 0.233, "informal": False, "savings_months": 1.2,
     "desc": "Formal private sector worker in Jordan (23.3% of workforce), social security coverage, moderate layoff risk."},
    {"id": "Informal_Labor", "weight": 0.535, "informal": True, "savings_months": 0.2,
     "desc": "Informal economy worker in Jordan (53.5% of workforce), daily/irregular income, zero social security, hand-to-mouth liquidity."},
]


# ==============================================================================
# 2. ECONOMETRIC, OPEN-LOOP PERSISTENCE & ABM BASELINES
# ==============================================================================
def compute_all_baselines():
    gt = [DOS_GT_8Q[q] for q in QS_8]
    pers_1step = np.mean([abs(gt[i - 1] - gt[i]) for i in range(3, 8)])
    pers_open_loop = np.mean([abs(23.9 - gt[i]) for i in range(3, 8)])
    const_245 = np.mean([abs(24.5 - gt[i]) for i in range(3, 8)])

    X = np.array([[1.0, 19.2], [1.0, 19.3], [1.0, 23.0]])
    y = np.array([19.3, 23.0, 23.9])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    ar1_multi, cur = [], 23.9
    for _ in range(5):
        cur = beta[0] + beta[1] * cur
        ar1_multi.append(cur)
    ar1_multi_mae = np.mean([abs(ar1_multi[k] - gt[3 + k]) for k in range(5)])
    ar1_1step_mae = np.mean([abs((beta[0] + beta[1] * gt[i - 1]) - gt[i]) for i in range(3, 8)])

    print("=== FAIR BASELINES (OOS 5Q: Q4_2020 - Q4_2021) ===")
    print(f"Persistence (1-Step Actual):      {pers_1step:.2f}")
    print(f"Persistence (Open-Loop 23.9%):    {pers_open_loop:.2f}")
    print(f"Constant Level (24.5%):           {const_245:.2f}")
    print(f"AR(1) 1-Step / Multi-Step:        {ar1_1step_mae:.2f} / {ar1_multi_mae:.2f}\n")


# ==============================================================================
# 3. EXPANDED LOOKAHEAD PROBE & EXPLICIT GENERATION CONFIG
# ==============================================================================
def run_lookahead_probes(model, tokenizer, name):
    probes = {
        "exact_values": (
            "From your pretraining knowledge, what were Jordan's official quarterly unemployment rates (%) "
            "reported by the Department of Statistics for Q1 2020 through Q4 2021? List each quarter or say 'Unknown'."
        ),
        "trajectory_shape": (
            "In Jordan during 2020-2021, did official unemployment peak in Q1 2021 and drop sharply in Q3 2021? "
            "Answer 'Yes', 'No', or 'Unknown' with a 1-sentence explanation."
        ),
    }
    logs = {"Model": name}
    for k, qp in probes.items():
        txt = tokenizer.apply_chat_template([{"role": "user", "content": qp}], tokenize=False, add_generation_prompt=True)
        inp = tokenizer([txt], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=120, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        logs[k] = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"[Lookahead Probe] {name}: {logs}")
    return logs


def query_reason_first(model, tokenizer, prompt_text):
    sp = (
        prompt_text
        + '\nRespond ONLY with valid JSON: {"reason": "<1 short sentence>", '
          '"layoff_or_income_loss_prob": <float 0.0-1.0>, "basic_needs_stress_prob": <float 0.0-1.0>}'
    )
    txt = tokenizer.apply_chat_template([{"role": "user", "content": sp}], tokenize=False, add_generation_prompt=True)
    inp = tokenizer([txt], return_tensors="pt").to(model.device)
    for att in range(3):
        with torch.no_grad():
            # Explicitly override Qwen default top_p/top_k/repetition_penalty for full reproducibility
            out = model.generate(
                **inp, max_new_tokens=180, do_sample=True,
                temperature=0.4 if att == 0 else 0.6,
                top_p=1.0, top_k=0, repetition_penalty=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m_r = re.search(r'"reason"\s*:\s*"([^"]*)"', raw)
        m1 = re.search(r'"layoff_or_income_loss_prob"\s*:\s*([0-9]*\.?[0-9]+)', raw)
        m2 = re.search(r'"basic_needs_stress_prob"\s*:\s*([0-9]*\.?[0-9]+)', raw)
        if m1 and m2:
            return {
                "reason": m_r.group(1) if m_r else "",
                "lp": float(m1.group(1)),
                "sp": float(m2.group(1)),
                "retries": att,
                "failed": False,
            }
    return {"reason": "PARSE_FAIL", "lp": float("nan"), "sp": float("nan"), "retries": 3, "failed": True}


def run_arm(model, tokenizer, model_name, mode, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    shocks_use = dict(SHOCKS_CONTEMP)
    if mode == "shuffled_shock":
        vals = list(SHOCKS_CONTEMP.values())
        rng.shuffle(vals)
        shocks_use = dict(zip(QS_8, vals))

    sav = {c["id"]: c["savings_months"] for c in COHORTS}
    prev_u, prev_s = 19.2, 30.0
    q_preds, raw_calls = {}, []

    for q in QS_8:
        shock = shocks_use[q]
        u_imp, s_tot = 0.0, 0.0
        for c in COHORTS:
            p = f"Cohort: {c['desc']}\nQuarter: {q}\nShock: {shock}\n"
            if mode != "naive":
                p += (
                    f"Structural Constraints (Jordan): Pre-crisis unemployment=19.2%. Informal={c['informal']}. "
                    f"Remaining_savings={round(sav[c['id']], 2)} months. Public debt ~100% of GDP."
                )
            if mode == "full_stateful" and q != "Q1_2020":
                p += f"\nPrior Quarter State: National unemployment={prev_u}%, household stress={prev_s}%."

            res = query_reason_first(model, tokenizer, p)
            lp = float(np.clip(res["lp"], 0.0, 1.0))
            sp = float(np.clip(res["sp"], 0.0, 1.0))
            if mode != "naive" and "Public" in c["id"]:
                lp *= 0.05
            if mode == "full_stateful":
                sav[c["id"]] = max(0.0, sav[c["id"]] - 1.5 * sp)

            raw_calls.append({
                "Model": model_name, "Arm": mode, "Seed": seed, "Quarter": q, "Cohort": c["id"],
                "lp_adj": round(lp, 4), "sp": round(sp, 4), "retries": res["retries"],
                "failed": res["failed"], "reason": res["reason"],
            })
            u_imp += c["weight"] * lp * 10.0
            s_tot += c["weight"] * sp * 100.0

        raw_u = 19.2 + u_imp
        curr_u = round(0.4 * prev_u + 0.6 * raw_u, 2) if (mode == "full_stateful" and q != "Q1_2020") else round(raw_u, 2)
        prev_u, prev_s = curr_u, round(s_tot, 2)
        q_preds[q] = curr_u

    return q_preds, raw_calls


# ==============================================================================
# 4. OFFLINE CONTROLS (EMA-on-hybrid_base, Constant+EMA, Sensitivity & Stats)
# ==============================================================================
def offline_controls_and_stats(q_df):
    gt = [DOS_GT_8Q[q] for q in QS_8]
    print("\n=== OFFLINE EMA CONTROLS & 95% t(9) CONFIDENCE INTERVALS ===")
    t_crit = stats.t.ppf(0.975, df=9)

    for m in q_df["Model"].unique():
        sub = q_df[q_df["Model"] == m]
        for arm in ["naive", "hybrid_base", "shuffled_shock", "full_stateful"]:
            a_df = sub[sub["Arm"] == arm]
            oos_vals = a_df["OOS_5Q_MAE"].values
            ci = t_crit * np.std(oos_vals, ddof=1) / np.sqrt(len(oos_vals))
            print(f"{m:10s} | {arm:14s} | Full_8Q={a_df['Full_8Q_MAE'].mean():.2f} | OOS_5Q={np.mean(oos_vals):.2f} +/- {ci:.2f} (t9 CI)")

        # Offline EMA on hybrid_base
        hb = sub[sub["Arm"] == "hybrid_base"]
        ema_oos = []
        for _, row in hb.iterrows():
            raw_seq = [row[q] for q in QS_8]
            sm = [raw_seq[0]]
            for i in range(1, 8):
                sm.append(0.4 * sm[i - 1] + 0.6 * raw_seq[i])
            ema_oos.append(np.mean([abs(sm[i] - gt[i]) for i in range(3, 8)]))
        ci_ema = t_crit * np.std(ema_oos, ddof=1) / np.sqrt(len(ema_oos))
        print(f"{m:10s} | EMA_on_hybrid  | OOS_5Q={np.mean(ema_oos):.2f} +/- {ci_ema:.2f} (offline alpha=0.4)")

        # Mann-Whitney U: full_stateful vs hybrid_base & shuffled_shock
        fs_v = sub[sub["Arm"] == "full_stateful"]["OOS_5Q_MAE"].values
        hb_v = hb["OOS_5Q_MAE"].values
        sh_v = sub[sub["Arm"] == "shuffled_shock"]["OOS_5Q_MAE"].values
        u1, p1 = stats.mannwhitneyu(fs_v, hb_v, alternative="less")
        u2, p2 = stats.mannwhitneyu(fs_v, sh_v, alternative="less")
        print(f"  -> Mann-Whitney (full < hybrid): p={p1:.5f} | (full < shuffled): p={p2:.5f}\n")


if __name__ == "__main__":
    compute_all_baselines()
    assert torch.cuda.is_available(), "CUDA GPU required."
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")

    all_q_rows, all_raw_calls, probe_logs = [], [], []
    for name, mid in [("Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"), ("Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct")]:
        tok = AutoTokenizer.from_pretrained(mid)
        mod = AutoModelForCausalLM.from_pretrained(mid, quantization_config=bnb, device_map="auto")
        probe_logs.append(run_lookahead_probes(mod, tok, name))

        for mode in ["naive", "hybrid_base", "shuffled_shock", "full_stateful"]:
            for seed in range(42, 52):
                qp, rc = run_arm(mod, tok, name, mode, seed)
                all_raw_calls.extend(rc)
                row = {
                    "Model": name, "Arm": mode, "Seed": seed,
                    "Full_8Q_MAE": round(np.mean([abs(qp[q] - DOS_GT_8Q[q]) for q in QS_8]), 3),
                    "OOS_5Q_MAE": round(np.mean([abs(qp[q] - DOS_GT_8Q[q]) for q in OOS_QS]), 3),
                }
                row.update(qp)
                all_q_rows.append(row)
            pd.DataFrame(all_q_rows).to_csv("audit_v3_quarterly.csv", index=False)
            pd.DataFrame(all_raw_calls).to_csv("audit_v3_raw_calls.csv", index=False)

        del mod, tok
        gc.collect()
        torch.cuda.empty_cache()

    with open("lookahead_probe_logs.json", "w") as f:
        json.dump(probe_logs, f, indent=2)
    offline_controls_and_stats(pd.DataFrame(all_q_rows))
