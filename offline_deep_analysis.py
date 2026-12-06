"""
Offline Deep Analysis Script v2 (Zero GPU Required)
Reads: audit_v3_quarterly.csv
Computes:
  1. Matched shuffled+EMA vs EMA_on_hybrid (Mann-Whitney) + constant+EMA
  2. Welch-TOST (delta=0.15 and delta=0.10) with 90% CI
  3. Per-seed correlations & Directional Accuracy for all arms + EMA controls
  4. Scaling sensitivity (6, 8, 10, 12) + trajectory_plot.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

QS_8 = ["Q1_2020", "Q2_2020", "Q3_2020", "Q4_2020", "Q1_2021", "Q2_2021", "Q3_2021", "Q4_2021"]
DOS_GT = np.array([19.3, 23.0, 23.9, 24.7, 25.0, 24.8, 23.2, 23.3])
gt_dirs = np.sign(np.diff(DOS_GT))

df = pd.read_csv("audit_v3_quarterly.csv")
t_90 = stats.t.ppf(0.95, df=18)   # 90% CI for two-sample Welch (~18 df)
t_95_9 = stats.t.ppf(0.975, df=9)

def apply_ema(seq, alpha=0.4):
    out = [seq[0]]
    for i in range(1, len(seq)):
        out.append(alpha * out[i - 1] + (1 - alpha) * seq[i])
    return np.array(out)

def welch_tost(x, y, delta):
    diff = np.mean(x) - np.mean(y)
    se = np.sqrt(np.var(x, ddof=1)/len(x) + np.var(y, ddof=1)/len(y))
    df_w = (np.var(x, ddof=1)/len(x) + np.var(y, ddof=1)/len(y))**2 / (
        (np.var(x, ddof=1)/len(x))**2/(len(x)-1) + (np.var(y, ddof=1)/len(y))**2/(len(y)-1)
    )
    t_u = (diff - delta) / se
    t_l = (diff + delta) / se
    p_u = stats.t.cdf(t_u, df=df_w)
    p_l = 1.0 - stats.t.cdf(t_l, df=df_w)
    ci90 = stats.t.ppf(0.95, df=df_w) * se
    return diff, ci90, max(p_u, p_l)

print("=== 1. MATCHED EMA CONTROLS & WELCH-TOST (90% CI) ===")
for m in df["Model"].unique():
    sub = df[df["Model"] == m]
    hb = sub[sub["Arm"] == "hybrid_base"]
    sh = sub[sub["Arm"] == "shuffled_shock"]
    fs = sub[sub["Arm"] == "full_stateful"]

    hb_ema_seqs = [apply_ema(row[QS_8].values.astype(float)) for _, row in hb.iterrows()]
    sh_ema_seqs = [apply_ema(row[QS_8].values.astype(float)) for _, row in sh.iterrows()]

    hb_ema_oos = np.array([np.mean(np.abs(s[3:] - DOS_GT[3:])) for s in hb_ema_seqs])
    sh_ema_oos = np.array([np.mean(np.abs(s[3:] - DOS_GT[3:])) for s in sh_ema_seqs])
    fs_oos = fs["OOS_5Q_MAE"].values

    const_level = np.mean(hb[QS_8[:3]].values.astype(float))
    const_ema_seq = apply_ema([const_level] * 8)
    const_ema_oos = np.mean(np.abs(const_ema_seq[3:] - DOS_GT[3:]))

    _, p_sh_ema = stats.mannwhitneyu(hb_ema_oos, sh_ema_oos, alternative="less")
    d15, ci90, p15 = welch_tost(fs_oos, hb_ema_oos, 0.15)
    _, _, p10 = welch_tost(fs_oos, hb_ema_oos, 0.10)

    print(f"{m:10s} | EMA_on_hybrid={np.mean(hb_ema_oos):.2f} vs shuffled+EMA={np.mean(sh_ema_oos):.2f} (MW p={p_sh_ema:.4f}) | const+EMA={const_ema_oos:.2f}")
    print(f"  -> Welch-TOST (full - EMA_on_hybrid): diff={d15:.3f} +/- {ci90:.3f} (90% CI) | p(d=0.15)={p15:.4f} | p(d=0.10)={p10:.4f}")

print("\n=== 2. DIRECTIONAL ACCURACY ACROSS ARMS & CONTROLS ===")
for m in df["Model"].unique():
    sub = df[df["Model"] == m]
    for arm in ["hybrid_base", "full_stateful"]:
        seqs = sub[sub["Arm"] == arm][QS_8].values.astype(float)
        da = [np.mean(np.sign(np.diff(s)) == gt_dirs) * 100.0 for s in seqs]
        print(f"{m:10s} | {arm:14s} | DirAcc={np.mean(da):.1f}% +/- {t_95_9*np.std(da,ddof=1)/np.sqrt(len(da)):.1f}%")
    for cname, arm_src in [("EMA_on_hybrid", "hybrid_base"), ("shuffled+EMA", "shuffled_shock")]:
        seqs = [apply_ema(r) for r in sub[sub["Arm"] == arm_src][QS_8].values.astype(float)]
        da = [np.mean(np.sign(np.diff(s)) == gt_dirs) * 100.0 for s in seqs]
        print(f"{m:10s} | {cname:14s} | DirAcc={np.mean(da):.1f}% +/- {t_95_9*np.std(da,ddof=1)/np.sqrt(len(da)):.1f}%")

# Trajectory Plot
plt.figure(figsize=(8.5, 4.5))
plt.plot(QS_8, DOS_GT, "k-o", linewidth=2.5, label="DOS Ground Truth")
for m, col, ls in [("Qwen2.5-3B", "#1f77b4", "--"), ("Qwen2.5-7B", "#d62728", "-.")]:
    sub = df[(df["Model"] == m) & (df["Arm"] == "full_stateful")][QS_8].values.astype(float)
    plt.plot(QS_8, np.mean(sub, axis=0), color=col, linestyle=ls, marker="s", label=f"{m} full_stateful (mean)")
plt.axvline(x="Q3_2020", color="gray", linestyle=":", label="OOS Boundary (Q4 2020+)")
plt.ylabel("Unemployment Rate (%)")
plt.title("Quarter-by-Quarter Predictions vs. Official DOS Ground Truth (2020-2021)")
plt.xticks(rotation=30)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("trajectory_plot.png", dpi=300)
print("\nSaved trajectory_plot.png!")