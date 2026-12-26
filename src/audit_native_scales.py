"""
Direct Native 1-10 Scale vs. Harmonized 1-5 Scale Audit on Young and old leaves.xlsx (n=900).
Demonstrates:
  1. Exact invariance of P(S >= 4) and B_4 between native 1-10 (Ahn et al., 2020) and harmonized 1-5 (Ahn et al., 2021).
  2. Exact upper-tail information retained in native 1-10 (e.g., B_10 = -ln P(S = 10), >=31 acervuli) vs. 1-5.
  3. Direct comparison of Ordinal CLM on native 1-10 vs. Ordinal CLM on harmonized 1-5.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from statsmodels.miscmodels.ordinal_model import OrderedModel

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data_clean"
OUT = BASE / "outputs" / "sorghum"

df = pd.read_csv(DATA / "regrowth_spots_clean.csv")
r1 = df[df["round"] == 1].copy()

rows = []
for (host, iso), g in r1.groupby(["host", "isolate"]):
    n = len(g)
    k4_raw10 = int((g["score_raw_10"] >= 4).sum())
    k4_harm5 = int((g["score"] >= 4).sum())
    assert k4_raw10 == k4_harm5, "S>=4 must be strictly invariant!"
    k10 = int((g["score_raw_10"] == 10).sum())
    p4 = (k4_raw10 + 0.5) / (n + 1.0)
    p10 = (k10 + 0.5) / (n + 1.0)
    rows.append({
        "host": host, "isolate": iso, "n": n,
        "mean_raw_1to10": round(float(g["score_raw_10"].mean()), 4),
        "mean_harm_1to5": round(float(g["score"].mean()), 4),
        "n_gt5": int((g["score_raw_10"] > 5).sum()),
        "n_eq10_ge31acervuli": k10,
        "k_ge4_raw10": k4_raw10, "k_ge4_harm5": k4_harm5,
        "B4_invariant_nats": round(float(-np.log(p4)), 4),
        "B10_extreme_nats": round(float(-np.log(p10)), 4),
    })
df_10 = pd.DataFrame(rows)
df_10.to_csv(OUT / "round1_native10_vs_harmonized5_audit.csv", index=False)

# Fit Ordinal CLM on native 1-10 vs harmonized 1-5
X = pd.get_dummies(r1[["host", "isolate", "leaf_part"]], drop_first=True, dtype=float)
clm10 = OrderedModel(r1["score_raw_10"].astype(int), X, distr="logit").fit(method="bfgs", disp=False)
clm5 = OrderedModel(r1["score"].astype(int), X, distr="logit").fit(method="bfgs", disp=False)

p10_mat = clm10.model.predict(clm10.params, exog=X)
cats10 = np.sort(r1["score_raw_10"].unique())
p10_ge4 = p10_mat[:, cats10 >= 4].sum(axis=1)

p5_mat = clm5.model.predict(clm5.params, exog=X)
cats5 = np.sort(r1["score"].unique())
p5_ge4 = p5_mat[:, cats5 >= 4].sum(axis=1)

max_p_diff = float(np.max(np.abs(p10_ge4 - p5_ge4)))
corr_p = float(np.corrcoef(p10_ge4, p5_ge4)[0, 1])

summary = {
    "n_round1": len(r1),
    "n_gt5_total": int((r1["score_raw_10"] > 5).sum()),
    "n_eq10_total": int((r1["score_raw_10"] == 10).sum()),
    "S_ge4_exact_match_all_900": bool((r1["score_raw_10"] >= 4).equals(r1["score"] >= 4)),
    "CLM10_vs_CLM5_Pge4_pearson_r": round(corr_p, 6),
    "CLM10_vs_CLM5_Pge4_max_abs_diff": round(max_p_diff, 6),
    "CLM10_AIC": round(float(clm10.aic), 2),
    "CLM5_AIC": round(float(clm5.aic), 2),
}
(OUT / "round1_native10_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(df_10.to_string(index=False))
print("\nSummary:", json.dumps(summary, indent=2))

# Also run sequential 3-row trial-block batch sensitivity for Rhizome (Ahn et al., 2022: 3 trials x 3 segments)
import sys
sys.path.insert(0, str(BASE / "src"))
from analyze_sorghum import firth_logistic_regression, cluster_bootstrap_contrast

rz = pd.read_csv(DATA / "rhizome_all4_clean.csv")
jg = rz[rz["host_type"] == "Johnsongrass"].copy()
jg["trial"] = ((jg["replicate"] - 1) // 3) + 1
jg["acc_iso_trial"] = jg["accession"] + "|" + jg["isolate"] + "|T" + jg["trial"].astype(str)

trial_rows = []
for (tr, tis), g in jg.groupby(["trial", "tissue"]):
    n = len(g)
    k = int((g["score"] >= 4).sum())
    p = (k + 0.5) / (n + 1.0)
    trial_rows.append({
        "trial": int(tr), "tissue": tis, "n": n, "k_severe": k,
        "P_jef": round(float(p), 4), "B4_nats": round(float(-np.log(p)), 4),
        "S_bar": round(float(g["score"].mean()), 4),
    })
df_tr = pd.DataFrame(trial_rows)
df_tr.to_csv(OUT / "rhizome_trial_batch_sensitivity.csv", index=False)

X_tr = pd.get_dummies(jg[["tissue", "accession", "isolate", "trial"]].astype(str), drop_first=True, dtype=float)
X_tr.insert(0, "Intercept", 1.0)
y_tr = (jg["score"] >= 4).astype(int).values
f_res = firth_logistic_regression(X_tr.values, y_tr)
cols_tr = list(X_tr.columns)
boot_tr = cluster_bootstrap_contrast(
    jg, "tissue", "Leaf", "Rhizome",
    cluster_col="acc_iso_trial", k_thr=4, seed=2026
)
tr_summary = {
    "n_jg_obs": len(jg),
    "n_acc_iso_trial_clusters": int(jg["acc_iso_trial"].nunique()),
    "firth_with_trial": {
        c: {"beta": round(float(f_res["beta"][i]), 4), "se": round(float(f_res["se"][i]), 4), "p": round(float(f_res["p"][i]), 6)}
        for i, c in enumerate(cols_tr) if c.startswith(("tissue", "trial"))
    },
    "acc_iso_trial_cluster_bootstrap": boot_tr,
}
(OUT / "rhizome_trial_batch_sensitivity.json").write_text(json.dumps(tr_summary, indent=2), encoding="utf-8")
print("\nRhizome Trial Sensitivity:", json.dumps(tr_summary, indent=2))
