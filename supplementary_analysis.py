"""
Supplementary analysis (zero GPU). Reads audit_v3_quarterly.csv and reproduces the
numbers reported in the paper that offline_deep_analysis.py does not compute, plus
robustness checks referenced in ERRATA_AND_NOTES.md.

Usage:  python supplementary_analysis.py [audit_v3_quarterly.csv]
Writes: supplementary_results.txt (and prints the same text)
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

CSV = sys.argv[1] if len(sys.argv) > 1 else "audit_v3_quarterly.csv"
QS = ["Q1_2020", "Q2_2020", "Q3_2020", "Q4_2020", "Q1_2021", "Q2_2021", "Q3_2021", "Q4_2021"]
GT = np.array([19.3, 23.0, 23.9, 24.7, 25.0, 24.8, 23.2, 23.3])
T9 = stats.t.ppf(0.975, 9)
df = pd.read_csv(CSV)
out = []
def P(*a):
    s = " ".join(str(x) for x in a); out.append(s); print(s)

def ema(seq, lam=0.4):
    """lam = weight on the PREVIOUS state (code convention: 0.4*prev + 0.6*new)."""
    o = [seq[0]]
    for i in range(1, len(seq)):
        o.append(lam * o[-1] + (1 - lam) * seq[i])
    return np.array(o)

oos = lambda s: float(np.mean(np.abs(np.asarray(s)[3:] - GT[3:])))
ci = lambda v: T9 * np.std(v, ddof=1) / np.sqrt(len(v))
arm = lambda m, a: df[(df.Model == m) & (df.Arm == a)].sort_values("Seed")
seqs = lambda d: d[QS].values.astype(float)

P("== 1. Offline EMA on hybrid_base vs hybrid_base (paired, per seed) ==")
for m in df.Model.unique():
    hb = arm(m, "hybrid_base")
    e = np.array([oos(ema(s)) for s in seqs(hb)]); h = hb.OOS_5Q_MAE.values; d = e - h
    P(f"{m}: mean diff {d.mean():.3f} +/- {ci(d):.3f} pp | improved in {(d<0).sum()}/10 seeds")
    P(f"   paired t  : two-sided p={stats.ttest_rel(e,h).pvalue:.2e} | one-sided p={stats.ttest_rel(e,h,alternative='less').pvalue:.2e}")
    P(f"   Wilcoxon  : two-sided exact p={stats.wilcoxon(e,h).pvalue:.5f} | one-sided p={stats.wilcoxon(e,h,alternative='less').pvalue:.5f}")
    P("   (with n=10 the smallest attainable two-sided exact Wilcoxon p is 2/1024 = 0.00195)")

P("\n== 2. EMA_on_hybrid vs shuffled+EMA and shuffled vs hybrid (Mann-Whitney) ==")
for m in df.Model.unique():
    e1 = [oos(ema(s)) for s in seqs(arm(m, "hybrid_base"))]
    e2 = [oos(ema(s)) for s in seqs(arm(m, "shuffled_shock"))]
    P(f"{m}: EMA_on_hybrid {np.mean(e1):.2f} vs shuffled+EMA {np.mean(e2):.2f} | MW one-sided p={stats.mannwhitneyu(e1,e2,alternative='less').pvalue:.4f}, two-sided p={stats.mannwhitneyu(e1,e2).pvalue:.4f}")
    a = arm(m, "hybrid_base").OOS_5Q_MAE.values; b = arm(m, "shuffled_shock").OOS_5Q_MAE.values
    P(f"   no EMA: shuffled - hybrid = {b.mean()-a.mean():.3f} pp, MW two-sided p={stats.mannwhitneyu(a,b).pvalue:.4f}")

P("\n== 3. Constant baseline: EMA of a constant is the constant; sensitivity to the chosen level ==")
P("ema([c]*8) == [c]*8 ->", bool(np.allclose(ema([3.7] * 8), 3.7)))
for m in df.Model.unique():
    hb, fs = arm(m, "hybrid_base"), arm(m, "full_stateful")
    lvl_h = seqs(hb)[:, :3].mean(); lvl_f = seqs(fs)[:, :3].mean()
    per = [np.mean(np.abs(s[:3].mean() - GT[3:])) for s in seqs(hb)]
    P(f"{m}: level from hybrid_base Q1-Q3 mean = {lvl_h:.2f} -> MAE {np.mean(np.abs(lvl_h-GT[3:])):.2f}"
      f" | per-seed {np.mean(per):.2f} +/- {ci(per):.2f}"
      f" | level from full_stateful Q1-Q3 mean = {lvl_f:.2f} -> MAE {np.mean(np.abs(lvl_f-GT[3:])):.2f}"
      f" | full_stateful {fs.OOS_5Q_MAE.mean():.2f} +/- {ci(fs.OOS_5Q_MAE.values):.2f}")

P("\n== 4. Correlations on 8 quarters (full_stateful, per-seed means) ==")
for m in df.Model.unique():
    S = seqs(arm(m, "full_stateful"))
    r = np.mean([stats.pearsonr(s, GT)[0] for s in S]); rho = np.mean([stats.spearmanr(s, GT)[0] for s in S])
    rho1 = np.mean([stats.spearmanr(s[1:], GT[1:])[0] for s in S])
    P(f"{m}: r={r:.2f} rho={rho:.2f} rho_noQ1={rho1:.2f} | mean Q1-2020 error = {S[:,0].mean()-GT[0]:+.2f} pp")

P("\n== 5. Scaling sweep (OFFLINE linear rescale of full_stateful; prompts are NOT re-run) ==")
for m in df.Model.unique():
    S = seqs(arm(m, "full_stateful"))
    P(m, {s: round(float(np.mean(np.abs((19.2 + (s / 10) * (S - 19.2))[:, 3:] - GT[3:]))), 2) for s in [6, 8, 10, 12]})

P("\n== 6. Directional accuracy vs trivial 'always up' baseline (7 transitions) ==")
gd = np.sign(np.diff(GT)); P("true directions:", gd.astype(int).tolist(), "| always-up accuracy =", f"{np.mean(gd==1)*100:.1f}%")
P(f"binomial test 5/7 vs 0.5 (one-sided): p={stats.binomtest(5,7,.5,alternative='greater').pvalue:.3f}")
for m in df.Model.unique():
    for a in ["hybrid_base", "full_stateful"]:
        da = [np.mean(np.sign(np.diff(s)) == gd) * 100 for s in seqs(arm(m, a))]
        P(f"{m} {a}: {np.mean(da):.1f} +/- {ci(da):.1f}%")

P("\n== 7. Classical ABM baselines (scale 10, weights Public/Private/Informal) ==")
sev = np.array([.15, .85, .50, .55, .50, .35, .20, .20]); rel = np.array([0, 0, .25, .15, .15, .20, .25, .25])
v = np.array([.02, .45, .90]); w = np.array([.232, .233, .535])
U = np.array([19.2 + 10 * np.sum(w * sev[t] * v * (1 - rel[t])) for t in range(8)]); Sm = ema(U)
P(f"Classical ABM: 8Q MAE {np.mean(np.abs(U-GT)):.2f}, pseudo-OOS {oos(U):.2f} | Smoothed: 8Q {np.mean(np.abs(Sm-GT)):.2f}, pseudo-OOS {oos(Sm):.2f}")

open("supplementary_results.txt", "w").write("\n".join(out) + "\n")
