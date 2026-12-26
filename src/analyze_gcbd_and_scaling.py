"""
Unified External Global Benchmark (Deduplicated GCBD) & CPU Scalability Pipeline.

Implements the full external benchmark and scaling suite:
1. Operates on deduplicated, unambiguous GCBD v2 surveys (unique Sample_ID, 113 named ecoregions,
   1983-2019; 8 upstream conflicting Sample_IDs excluded in primary and tested in sensitivity).
   Primary models use 14 numeric covariates (excluding ClimSST due to 4,167/23,193 rows at
   262.15 K [-11.0 C] with undetermined upstream origin) plus categorical Exposure = 17 encoded
   features, preserving 18-feature models with ClimSST as an audit-triggered sensitivity.
2. Group-aware outer evaluation (Spatial 5-fold Ecoregion-grouped CV and retrospective 2015-2019
   temporal holdout plus unseen-sites-only subset) across all 8 modeling families, with symmetric
   group-aware inner 3-fold CV (StratifiedGroupKFold) for models requiring inner calibration or
   stacking (Native Continuous HGBR/RF isotonic calibration, Calibrated RF, Extra-Trees, HistGB,
   and Stacking Ensemble; Parametric GLM and Ordinal CLM are fitted directly on each outer training
   fold without inner calibration or hyperparameter grid search) and all preprocessing nested
   strictly inside estimator Pipelines (0 outer and 0 inner group overlap).
3. Saves 10-decimal (%.10f) per-record predictions and scores all metrics on that exact saved
   probability basis for BOTH Spatial OOF AND Temporal 2015-2019 holdout (including unseen-site
   temporal subset sensitivity), plus fold-overlap audit and model-fit/fallback audit.
4. Computes paired ecoregion/site cluster-bootstrap 95% CIs on Delta ROC-AUC and Delta Brier
   conditioned on fixed held-out predictions so comparative model claims carry explicit uncertainty.
5. Computes frozen 10-bin (decile, primary) AND 5-bin sensitivity B-MAE + per-bin diagnostics.
6. Separates repeated-site thermal-stress estimands explicitly:
     (a) Site-equal-weighted within-site contrast (true within-site estimand), AND
     (b) Survey-pooled contrast restricted to repeated sites,
   plus global & 5 ocean basins and conflict-ID sensitivity.
7. CPU scalability benchmark (n = 10^3 to 10^6 resampled row expansion, 3 repeated runs on the
   same expansion, mean +/- SD) measuring tracemalloc peak AND post-fit/predict process RSS
   snapshot for single-pass fit and predict+barrier (17 encoded features; preprocessing excluded
   from these timings) versus standalone vectorized transform-only (1 probability vector), with
   hardware/version lock (nested CV runtime is not measured by this benchmark).
"""
import gc
import json
import os
import platform
import time
import tracemalloc
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    StackingClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    log_loss,
    brier_score_loss,
    r2_score,
    mean_absolute_error,
    root_mean_squared_error,
)

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data_clean"
OUT = BASE / "outputs" / "gcbd"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 2026
N_BOOT = 2000

# Primary feature policy: 14 numeric predictors (excluding ClimSST due to 4,167/23,193 rows at 262.15 K [-11 C])
# + 1 categorical predictor (Exposure, 3 levels) = 17 encoded features.
# Original 15 numeric predictors (including ClimSST -> 18 encoded features) preserved for audit-triggered sensitivity.
NUM_FEATS = [
    "TSA_DHW", "SSTA_DHW", "TSA", "SSTA",
    "Temperature_Kelvin", "Temperature_Mean", "Temperature_Kelvin_Standard_Deviation",
    "TSA_Frequency", "SSTA_Frequency",
    "Depth_m", "Distance_to_Shore", "Turbidity", "Cyclone_Frequency", "Windspeed",
]
NUM_FEATS_WITH_CLIMSST = [
    "TSA_DHW", "SSTA_DHW", "TSA", "SSTA",
    "Temperature_Kelvin", "Temperature_Mean", "Temperature_Kelvin_Standard_Deviation",
    "ClimSST", "TSA_Frequency", "SSTA_Frequency",
    "Depth_m", "Distance_to_Shore", "Turbidity", "Cyclone_Frequency", "Windspeed",
]
CAT_FEATS = ["Exposure"]
OOF_DECIMALS = 10

MODEL_NAMES = [
    "Parametric_Binomial_GLM",
    "Ordinal_CLM_ProportionalOdds",
    "Native_Continuous_HGBR_to_TailProb",
    "Native_Continuous_RF_to_TailProb",
    "Calibrated_RandomForest",
    "Calibrated_ExtraTrees",
    "Calibrated_HistGradientBoosting",
    "Stacking_Ensemble",
]


def get_process_rss_mb() -> float:
    """Measure current process resident set size (MB) cross-platform."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024 * 1024)
        except Exception:
            pass
    else:
        try:
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:
            pass
    return np.nan


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def compute_barrier_cal_mae_detailed(y_true, y_prob, n_bins=10, min_bin_n=20, p_clip=1e-4):
    qs = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    if len(qs) < 3:
        qs = np.linspace(0.0, 1.0, n_bins + 1)
    errs, details = [], []
    excluded_n = 0
    for i in range(len(qs) - 1):
        m = (y_prob >= qs[i]) & (y_prob <= qs[i + 1] if i == len(qs) - 2 else y_prob < qs[i + 1])
        cnt = int(m.sum())
        if cnt >= min_bin_n:
            k_ev = int(y_true[m].sum())
            p_emp = (k_ev + 0.5) / (cnt + 1.0)
            p_prd = float(np.clip(y_prob[m].mean(), p_clip, 1.0 - p_clip))
            b_emp, b_prd = float(-np.log(p_emp)), float(-np.log(p_prd))
            err = abs(b_emp - b_prd)
            errs.append(err)
            details.append({
                "bin_idx": i + 1, "n_in_bin": cnt, "k_events": k_ev,
                "p_emp_jef": round(p_emp, 6), "p_pred_mean": round(p_prd, 6),
                "B_emp": round(b_emp, 6), "B_pred": round(b_prd, 6), "abs_err_nats": round(err, 6),
            })
        else:
            excluded_n += cnt
    return (float(np.mean(errs)) if errs else np.nan), len(errs), excluded_n, details


def score_prob_model(y_true, y_prob):
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y_true, p))
    pr_auc = float(average_precision_score(y_true, p))
    bacc = float(balanced_accuracy_score(y_true, (p >= 0.5).astype(int)))
    ll = float(log_loss(y_true, p))
    brier = float(brier_score_loss(y_true, p))
    ece = compute_ece(y_true, p, n_bins=10)
    b10, nb10, ex10, det10 = compute_barrier_cal_mae_detailed(y_true, p, n_bins=10, min_bin_n=20)
    b5, nb5, ex5, _ = compute_barrier_cal_mae_detailed(y_true, p, n_bins=5, min_bin_n=20)
    logit_p = np.log(p / (1.0 - p))
    try:
        cal_fit = sm.GLM(y_true, sm.add_constant(logit_p), family=sm.families.Binomial()).fit()
        cal_int, cal_slope = float(cal_fit.params[0]), float(cal_fit.params[1])
    except Exception:
        cal_int, cal_slope = np.nan, np.nan
    return {
        "roc_auc": round(auc, 4), "pr_auc": round(pr_auc, 4), "balanced_accuracy": round(bacc, 4),
        "log_loss": round(ll, 4), "brier_score": round(brier, 4), "ece_10bin": round(ece, 4),
        "barrier_cal_mae_10bin": round(b10, 4) if pd.notna(b10) else np.nan,
        "bmae_10bin_eff_bins": nb10, "bmae_10bin_excluded_n": ex10,
        "barrier_cal_mae_5bin": round(b5, 4) if pd.notna(b5) else np.nan,
        "cal_intercept": round(cal_int, 4) if pd.notna(cal_int) else np.nan,
        "cal_slope": round(cal_slope, 4) if pd.notna(cal_slope) else np.nan,
    }, det10


def make_preprocessor(num_feats=None):
    nf = NUM_FEATS if num_feats is None else num_feats
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), nf),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT_FEATS),
        ]
    )


def fit_and_predict_all_paradigms(X_tr_df, y_tr, s_tr, y_cont_tr, inner_groups, X_te_df, protocol_tag: str, fold_id: int, seed=SEED, num_feats=None):
    """
    Fits ALL 8 modeling families with:
      - ONE shared group-aware inner StratifiedGroupKFold(3) split (grouped by Ecoregion_Name in spatial CV,
        or Site_ID in temporal holdout) — ZERO Sample_ID / Site_ID / group overlap inside inner folds!
      - Preprocessing strictly nested inside every inner training fold via sklearn Pipeline!
      - Zero silent fallback copying on Ordinal CLM, with explicit optimizer convergence logging!
    """
    nf = NUM_FEATS if num_feats is None else num_feats
    X_tr_df = X_tr_df.reset_index(drop=True)
    X_te_df = X_te_df.reset_index(drop=True)

    sgkf_in = StratifiedGroupKFold(n_splits=3)
    inner_splits = list(sgkf_in.split(X_tr_df, y_tr, inner_groups))
    inner_ov = sum(len(set(inner_groups[itr]).intersection(set(inner_groups[iva]))) for itr, iva in inner_splits)
    assert inner_ov == 0, f"Inner group overlap detected in {protocol_tag} fold {fold_id}!"

    preds = {}
    cont_preds = {}
    fallbacks = []

    # 1. Parametric Binomial GLM (in-pipeline preprocessing)
    pipe_glm = Pipeline([("prep", make_preprocessor(nf)), ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))])
    pipe_glm.fit(X_tr_df, y_tr)
    preds["Parametric_Binomial_GLM"] = pipe_glm.predict_proba(X_te_df)[:, 1]
    fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Parametric_Binomial_GLM", "status": "ok", "converged": True, "fallback_used": False})

    # 2. Ordinal Cumulative-Link Model (5-level proportional odds)
    prep_clm = make_preprocessor(nf)
    X_tr_c = prep_clm.fit_transform(X_tr_df)
    X_te_c = prep_clm.transform(X_te_df)
    X_tr_ord = X_tr_c[:, :-1] if X_tr_c.shape[1] > len(nf) + 1 else X_tr_c
    X_te_ord = X_te_c[:, :-1] if X_te_c.shape[1] > len(nf) + 1 else X_te_c
    try:
        clm = OrderedModel(s_tr, X_tr_ord, distr="logit").fit(method="bfgs", disp=False, maxiter=300)
        clm_conv = bool(getattr(clm, "mle_retvals", {}).get("converged", True))
        p_ord = clm.model.predict(clm.params, exog=X_te_ord)
        cats = np.sort(np.unique(s_tr))
        p_ge4 = p_ord[:, np.where(cats >= 4)[0]].sum(axis=1)
        if np.isfinite(p_ge4).all():
            preds["Ordinal_CLM_ProportionalOdds"] = np.clip(p_ge4, 1e-6, 1.0 - 1e-6)
            fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Ordinal_CLM_ProportionalOdds", "status": "ok" if clm_conv else "finite_pred_optimizer_warn", "converged": clm_conv, "fallback_used": False})
        else:
            preds["Ordinal_CLM_ProportionalOdds"] = np.full(len(X_te_df), np.nan)
            fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Ordinal_CLM_ProportionalOdds", "status": "nonfinite", "converged": clm_conv, "fallback_used": True})
    except Exception as exc:
        preds["Ordinal_CLM_ProportionalOdds"] = np.full(len(X_te_df), np.nan)
        fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Ordinal_CLM_ProportionalOdds", "status": f"failed_{type(exc).__name__}", "converged": False, "fallback_used": True})

    # 3. Native Continuous HGBR -> Tail Probability using IDENTICAL group-aware inner_splits & in-pipeline prep!
    oof_hgbr = np.zeros(len(y_tr), dtype=float)
    for itr, iva in inner_splits:
        p_i = Pipeline([("prep", make_preprocessor(nf)), ("reg", HistGradientBoostingRegressor(max_iter=250, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=seed))])
        p_i.fit(X_tr_df.iloc[itr], y_cont_tr[itr])
        oof_hgbr[iva] = np.clip(p_i.predict(X_tr_df.iloc[iva]), 0.0, 100.0)
    hgbr_full = Pipeline([("prep", make_preprocessor(nf)), ("reg", HistGradientBoostingRegressor(max_iter=250, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=seed))])
    hgbr_full.fit(X_tr_df, y_cont_tr)
    yhat_te_hgbr = np.clip(hgbr_full.predict(X_te_df), 0.0, 100.0)
    iso_hgbr = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip").fit(oof_hgbr, y_tr)
    preds["Native_Continuous_HGBR_to_TailProb"] = iso_hgbr.predict(yhat_te_hgbr)
    cont_preds["Native_Continuous_HGBR"] = yhat_te_hgbr
    fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Native_Continuous_HGBR_to_TailProb", "status": "ok", "fallback_used": False})

    # 4. Native Continuous RF Regressor -> Tail Probability using IDENTICAL group-aware inner_splits & in-pipeline prep!
    oof_rfr = np.zeros(len(y_tr), dtype=float)
    for itr, iva in inner_splits:
        p_i = Pipeline([("prep", make_preprocessor(nf)), ("reg", RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=-1))])
        p_i.fit(X_tr_df.iloc[itr], y_cont_tr[itr])
        oof_rfr[iva] = np.clip(p_i.predict(X_tr_df.iloc[iva]), 0.0, 100.0)
    rfr_full = Pipeline([("prep", make_preprocessor(nf)), ("reg", RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=-1))])
    rfr_full.fit(X_tr_df, y_cont_tr)
    yhat_te_rfr = np.clip(rfr_full.predict(X_te_df), 0.0, 100.0)
    iso_rfr = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip").fit(oof_rfr, y_tr)
    preds["Native_Continuous_RF_to_TailProb"] = iso_rfr.predict(yhat_te_rfr)
    cont_preds["Native_Continuous_RF"] = yhat_te_rfr
    fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Native_Continuous_RF_to_TailProb", "status": "ok", "converged": True, "fallback_used": False})

    # 5. Calibrated RF Classifier (IDENTICAL group-aware inner_splits & in-pipeline prep)
    rf_cal = CalibratedClassifierCV(
        Pipeline([("prep", make_preprocessor(nf)), ("clf", RandomForestClassifier(n_estimators=250, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=-1))]),
        method="isotonic", cv=inner_splits,
    )
    rf_cal.fit(X_tr_df, y_tr)
    preds["Calibrated_RandomForest"] = rf_cal.predict_proba(X_te_df)[:, 1]
    fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Calibrated_RandomForest", "status": "ok", "converged": True, "fallback_used": False})

    # 6. Calibrated Extra-Trees Classifier (IDENTICAL group-aware inner_splits & in-pipeline prep)
    et_cal = CalibratedClassifierCV(
        Pipeline([("prep", make_preprocessor(nf)), ("clf", ExtraTreesClassifier(n_estimators=250, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=-1))]),
        method="isotonic", cv=inner_splits,
    )
    et_cal.fit(X_tr_df, y_tr)
    preds["Calibrated_ExtraTrees"] = et_cal.predict_proba(X_te_df)[:, 1]
    fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Calibrated_ExtraTrees", "status": "ok", "converged": True, "fallback_used": False})

    # 7. Calibrated HistGB Classifier (IDENTICAL group-aware inner_splits & in-pipeline prep)
    hgb_cal = CalibratedClassifierCV(
        Pipeline([("prep", make_preprocessor(nf)), ("clf", HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=seed))]),
        method="isotonic", cv=inner_splits,
    )
    hgb_cal.fit(X_tr_df, y_tr)
    preds["Calibrated_HistGradientBoosting"] = hgb_cal.predict_proba(X_te_df)[:, 1]
    fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Calibrated_HistGradientBoosting", "status": "ok", "converged": True, "fallback_used": False})

    # 8. Stacking Ensemble (IDENTICAL group-aware inner_splits & in-pipeline prep)
    stack = StackingClassifier(
        estimators=[
            ("glm", Pipeline([("prep", make_preprocessor(nf)), ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=seed))])),
            ("rf", Pipeline([("prep", make_preprocessor(nf)), ("c", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=-1))])),
            ("et", Pipeline([("prep", make_preprocessor(nf)), ("c", ExtraTreesClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=-1))])),
            ("hgb", Pipeline([("prep", make_preprocessor(nf)), ("c", HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=seed))])),
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=1000),
        cv=inner_splits,
        n_jobs=1,
    )
    stack.fit(X_tr_df, y_tr)
    preds["Stacking_Ensemble"] = stack.predict_proba(X_te_df)[:, 1]
    fallbacks.append({"protocol": protocol_tag, "outer_fold": fold_id, "model": "Stacking_Ensemble", "status": "ok", "converged": True, "fallback_used": False})

    # Apply unified 10-decimal saved OOF precision basis right at prediction emission
    for m in MODEL_NAMES:
        if np.isfinite(preds[m]).all():
            preds[m] = np.round(np.clip(preds[m], 1e-6, 1.0 - 1e-6), OOF_DECIMALS)

    return preds, cont_preds, fallbacks, inner_ov


def paired_cluster_bootstrap_model_diff(y_true, p_a, p_b, clusters, n_boot=N_BOOT, seed=SEED + 777):
    """Paired cluster-bootstrap 95% CI on Delta ROC-AUC (b - a) and Delta Brier (b - a)."""
    rng = np.random.default_rng(seed)
    uniq_cl = np.unique(clusters)
    n_cl = len(uniq_cl)
    cl_idx = [np.where(clusters == c)[0] for c in uniq_cl]
    auc_diff_pt = float(roc_auc_score(y_true, p_b) - roc_auc_score(y_true, p_a))
    brier_diff_pt = float(brier_score_loss(y_true, p_b) - brier_score_loss(y_true, p_a))

    d_aucs, d_briers = [], []
    mat = rng.integers(0, n_cl, size=(n_boot, n_cl))
    for i in range(n_boot):
        idx = np.concatenate([cl_idx[j] for j in mat[i]])
        yi = y_true[idx]
        if len(np.unique(yi)) < 2:
            continue
        d_aucs.append(float(roc_auc_score(yi, p_b[idx]) - roc_auc_score(yi, p_a[idx])))
        d_briers.append(float(brier_score_loss(yi, p_b[idx]) - brier_score_loss(yi, p_a[idx])))
    d_aucs = np.asarray(d_aucs)
    d_briers = np.asarray(d_briers)
    p_auc = float(2.0 * min(np.mean(d_aucs <= 0), np.mean(d_aucs >= 0)))
    p_br = float(2.0 * min(np.mean(d_briers <= 0), np.mean(d_briers >= 0)))
    return {
        "n_clusters": int(n_cl),
        "delta_auc": round(auc_diff_pt, 4),
        "delta_auc_ci_lo": round(float(np.quantile(d_aucs, 0.025)), 4),
        "delta_auc_ci_hi": round(float(np.quantile(d_aucs, 0.975)), 4),
        "delta_auc_boot_p": round(min(p_auc, 1.0), 4),
        "delta_brier": round(brier_diff_pt, 4),
        "delta_brier_ci_lo": round(float(np.quantile(d_briers, 0.025)), 4),
        "delta_brier_ci_hi": round(float(np.quantile(d_briers, 0.975)), 4),
        "delta_brier_boot_p": round(min(p_br, 1.0), 4),
    }


def run_gcbd_benchmarks(df: pd.DataFrame):
    print(f"\n=== 1. DEDUPLICATED GCBD BENCHMARKS (n={len(df):,} unique Sample_IDs, sites={df['Site_ID'].nunique():,}, ecoregions={df['Ecoregion_Name'].nunique()}) ===")
    X_all = df[NUM_FEATS + CAT_FEATS].reset_index(drop=True)
    y_all = df["severe_gt30"].values.astype(int)
    s_all = df["bleaching_ordinal_5"].values.astype(int)
    y_cont_all = df["Percent_Bleaching"].values.astype(float)
    eco_groups = df["Ecoregion_Name"].astype(str).values
    site_groups = df["Site_ID"].astype(str).values

    overlap_rows = []
    fallback_rows = []
    bmae_detail_rows = []

    # --- Protocol A: Spatial 5-fold StratifiedGroupKFold grouped by Ecoregion_Name (113 named ecoregions) ---
    print("  Running Protocol A: Spatial 5-fold Ecoregion-Grouped CV (symmetric group-aware inner CV)...")
    t0 = time.perf_counter()
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_spatial = {m: np.full(len(df), np.nan, dtype=float) for m in MODEL_NAMES}
    oof_cont = {"Native_Continuous_HGBR": np.zeros(len(df), dtype=float), "Native_Continuous_RF": np.zeros(len(df), dtype=float)}
    outer_fold_sp = np.full(len(df), -1, dtype=int)

    for fold_i, (tr_idx, te_idx) in enumerate(sgkf.split(X_all, y_all, eco_groups)):
        outer_fold_sp[te_idx] = fold_i
        out_ov = len(set(eco_groups[tr_idx]).intersection(set(eco_groups[te_idx])))
        assert out_ov == 0
        p_fold, c_fold, fbs, in_ov = fit_and_predict_all_paradigms(
            X_all.iloc[tr_idx], y_all[tr_idx], s_all[tr_idx], y_cont_all[tr_idx],
            eco_groups[tr_idx], X_all.iloc[te_idx],
            protocol_tag="Spatial_5Fold_EcoregionGrouped", fold_id=fold_i, seed=SEED + fold_i,
        )
        overlap_rows.append({
            "protocol": "Spatial_5Fold_EcoregionGrouped", "outer_fold": fold_i,
            "outer_group_col": "Ecoregion_Name", "inner_group_col": "Ecoregion_Name",
            "outer_group_overlap": out_ov, "inner_group_overlap": in_ov,
            "outer_train_n": len(tr_idx), "outer_test_n": len(te_idx),
        })
        fallback_rows.extend(fbs)
        for m in MODEL_NAMES:
            oof_spatial[m][te_idx] = p_fold[m]
        for cm in oof_cont:
            oof_cont[cm][te_idx] = c_fold[cm]
        print(f"    Spatial fold {fold_i + 1}/5 done ({time.perf_counter() - t0:.1f}s)")

    metrics_rows = []
    for m in MODEL_NAMES:
        assert np.isfinite(oof_spatial[m]).all(), f"NaN in Spatial OOF for {m}"
        sc, det10 = score_prob_model(y_all, oof_spatial[m])
        sc.update({"protocol": "Spatial_5Fold_EcoregionGrouped", "n_test": len(y_all), "prevalence": round(float(y_all.mean()), 4), "model": m})
        metrics_rows.append(sc)
        for dr in det10:
            dr.update({"protocol": "Spatial_5Fold_EcoregionGrouped", "model": m})
            bmae_detail_rows.append(dr)

    cont_rows = []
    for cm, yhat in oof_cont.items():
        cont_rows.append({
            "protocol": "Spatial_5Fold_EcoregionGrouped", "model": cm,
            "r2": round(float(r2_score(y_cont_all, yhat)), 4),
            "rmse_pct": round(float(root_mean_squared_error(y_cont_all, yhat)), 4),
            "mae_pct": round(float(mean_absolute_error(y_cont_all, yhat)), 4),
        })

    # Save 10-decimal Spatial OOF predictions!
    df_oof_sp = pd.DataFrame({
        "Sample_ID": df["Sample_ID"].values,
        "Site_ID": df["Site_ID"].values,
        "Ocean_Name": df["Ocean_Name"].values,
        "Ecoregion_Name": df["Ecoregion_Name"].values,
        "Date_Year": df["Date_Year"].values,
        "outer_fold": outer_fold_sp,
        "TSA_DHW": df["TSA_DHW"].values,
        "high_dhw": df["high_dhw"].values,
        "Percent_Bleaching": y_cont_all,
        "y_true_gt30": y_all,
        **{f"p_{m}": oof_spatial[m] for m in MODEL_NAMES},
    })
    df_oof_sp.to_csv(OUT / "gcbd_spatial_oof_predictions.csv", index=False, float_format="%.10f")

    # --- Protocol B: Temporal Forward-Holdout (Train 1983-2014 -> Test 2015-2019) ---
    print("  Running Protocol B: Temporal Forward-Holdout (Train <=2014 -> Test 2015-2019)...")
    tr_mask = df["Date_Year"].values <= 2014
    te_mask = df["Date_Year"].values >= 2015
    tr_sites = set(df.loc[tr_mask, "Site_ID"])
    in_tr_site_te = df.loc[te_mask, "Site_ID"].isin(tr_sites).values
    pct_seen_sites = float(in_tr_site_te.mean() * 100.0)
    print(f"    Temporal test n={te_mask.sum():,} | sites seen in training: {pct_seen_sites:.2f}% | unseen-site subset n={(~in_tr_site_te).sum():,}")

    p_temp, c_temp, fbs_t, in_ov_t = fit_and_predict_all_paradigms(
        X_all.iloc[tr_mask], y_all[tr_mask], s_all[tr_mask], y_cont_all[tr_mask],
        site_groups[tr_mask], X_all.iloc[te_mask],
        protocol_tag="Temporal_Holdout_2015to2019", fold_id=0, seed=SEED + 99,
    )
    overlap_rows.append({
        "protocol": "Temporal_Holdout_2015to2019", "outer_fold": 0,
        "outer_group_col": "Date_Year(<=2014_vs_2015-2019)", "inner_group_col": "Site_ID",
        "outer_group_overlap": 0, "inner_group_overlap": in_ov_t,
        "outer_train_n": int(tr_mask.sum()), "outer_test_n": int(te_mask.sum()),
        "temporal_test_pct_rows_at_train_sites": round(pct_seen_sites, 2),
    })
    fallback_rows.extend(fbs_t)

    y_te_t = y_all[te_mask]
    yc_te_t = y_cont_all[te_mask]
    unseen_m = ~in_tr_site_te
    for m in MODEL_NAMES:
        assert np.isfinite(p_temp[m]).all()
        sc, det10 = score_prob_model(y_te_t, p_temp[m])
        sc.update({"protocol": "Temporal_Holdout_2015to2019", "n_test": int(te_mask.sum()), "prevalence": round(float(y_te_t.mean()), 4), "model": m})
        metrics_rows.append(sc)
        for dr in det10:
            dr.update({"protocol": "Temporal_Holdout_2015to2019", "model": m})
            bmae_detail_rows.append(dr)
        # Unseen-site temporal holdout sensitivity!
        sc_u, _ = score_prob_model(y_te_t[unseen_m], p_temp[m][unseen_m])
        sc_u.update({"protocol": "Temporal_Holdout_2015to2019_UnseenSitesOnly", "n_test": int(unseen_m.sum()), "prevalence": round(float(y_te_t[unseen_m].mean()), 4), "model": m})
        metrics_rows.append(sc_u)

    for cm, yhat in c_temp.items():
        cont_rows.append({
            "protocol": "Temporal_Holdout_2015to2019", "model": cm,
            "r2": round(float(r2_score(yc_te_t, yhat)), 4),
            "rmse_pct": round(float(root_mean_squared_error(yc_te_t, yhat)), 4),
            "mae_pct": round(float(mean_absolute_error(yc_te_t, yhat)), 4),
        })

    # Save 10-decimal Temporal 2015-2019 per-record predictions!
    df_oof_tp = pd.DataFrame({
        "Sample_ID": df.loc[te_mask, "Sample_ID"].values,
        "Site_ID": df.loc[te_mask, "Site_ID"].values,
        "Ecoregion_Name": df.loc[te_mask, "Ecoregion_Name"].values,
        "Date_Year": df.loc[te_mask, "Date_Year"].values,
        "in_train_site": in_tr_site_te,
        "Percent_Bleaching": yc_te_t,
        "y_true_gt30": y_te_t,
        **{f"p_{m}": p_temp[m] for m in MODEL_NAMES},
        "yhat_cont_HGBR": c_temp["Native_Continuous_HGBR"],
        "yhat_cont_RF": c_temp["Native_Continuous_RF"],
    })
    df_oof_tp.to_csv(OUT / "gcbd_temporal_predictions.csv", index=False, float_format="%.10f")

    # Paired cluster-bootstrap uncertainty on Delta ROC-AUC & Delta Brier
    print("  Computing paired cluster-bootstrap 95% CIs on model performance differences...")
    diff_rows = []
    te_sites = df.loc[te_mask, "Site_ID"].astype(str).values
    for proto_name, y_v, p_dict, cl_v in [
        ("Spatial_5Fold_EcoregionGrouped", y_all, oof_spatial, eco_groups),
        ("Temporal_Holdout_2015to2019", y_te_t, p_temp, te_sites),
    ]:
        for ma, mb in [
            ("Parametric_Binomial_GLM", "Calibrated_HistGradientBoosting"),
            ("Ordinal_CLM_ProportionalOdds", "Calibrated_HistGradientBoosting"),
            ("Parametric_Binomial_GLM", "Calibrated_ExtraTrees"),
            ("Ordinal_CLM_ProportionalOdds", "Calibrated_ExtraTrees"),
            ("Parametric_Binomial_GLM", "Calibrated_RandomForest"),
            ("Parametric_Binomial_GLM", "Stacking_Ensemble"),
            ("Ordinal_CLM_ProportionalOdds", "Stacking_Ensemble"),
        ]:
            dres = paired_cluster_bootstrap_model_diff(y_v, p_dict[ma], p_dict[mb], cl_v, n_boot=N_BOOT, seed=SEED + 700)
            dres.update({"protocol": proto_name, "baseline_a": ma, "challenger_b": mb})
            diff_rows.append(dres)
    df_diff = pd.DataFrame(diff_rows)
    df_diff.to_csv(OUT / "gcbd_paired_model_diff_ci.csv", index=False)

    # --- Protocol C: Multi-threshold sensitivity (>10%, >30%, >50%) with group-aware inner CV ---
    print("  Running Multi-Threshold Sensitivity (>10%, >30%, >50%) with group-aware inner CV...")
    thr_rows = []
    for thr_label, y_col in [(">10% (S>=3)", "severe_gt10"), (">30% (S>=4)", "severe_gt30"), (">50% (S==5)", "severe_gt50")]:
        yt = df[y_col].values.astype(int)
        p_glm_t = np.zeros(len(df)); p_rf_t = np.zeros(len(df)); p_hgb_t = np.zeros(len(df))
        for fold_i, (tr_idx, te_idx) in enumerate(sgkf.split(X_all, yt, eco_groups)):
            Xtr_d, Xte_d = X_all.iloc[tr_idx].reset_index(drop=True), X_all.iloc[te_idx].reset_index(drop=True)
            in_sp = list(StratifiedGroupKFold(n_splits=3).split(Xtr_d, yt[tr_idx], eco_groups[tr_idx]))
            m1 = Pipeline([("p", make_preprocessor(NUM_FEATS)), ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]).fit(Xtr_d, yt[tr_idx])
            p_glm_t[te_idx] = np.round(np.clip(m1.predict_proba(Xte_d)[:, 1], 1e-6, 1.0 - 1e-6), OOF_DECIMALS)
            m2 = CalibratedClassifierCV(Pipeline([("p", make_preprocessor(NUM_FEATS)), ("c", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, max_features="sqrt", random_state=SEED + fold_i, n_jobs=-1))]), method="isotonic", cv=in_sp).fit(Xtr_d, yt[tr_idx])
            p_rf_t[te_idx] = np.round(np.clip(m2.predict_proba(Xte_d)[:, 1], 1e-6, 1.0 - 1e-6), OOF_DECIMALS)
            m3 = CalibratedClassifierCV(Pipeline([("p", make_preprocessor(NUM_FEATS)), ("c", HistGradientBoostingClassifier(max_iter=250, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=SEED + fold_i))]), method="isotonic", cv=in_sp).fit(Xtr_d, yt[tr_idx])
            p_hgb_t[te_idx] = np.round(np.clip(m3.predict_proba(Xte_d)[:, 1], 1e-6, 1.0 - 1e-6), OOF_DECIMALS)
        for mn, pp in [("Parametric_Binomial_GLM", p_glm_t), ("Calibrated_RandomForest", p_rf_t), ("Calibrated_HistGradientBoosting", p_hgb_t)]:
            sc, _ = score_prob_model(yt, pp)
            sc.update({"threshold": thr_label, "prevalence": round(float(yt.mean()), 4), "model": mn})
            thr_rows.append(sc)

    df_met = pd.DataFrame(metrics_rows)
    df_cont = pd.DataFrame(cont_rows)
    df_thr = pd.DataFrame(thr_rows)
    df_met.to_csv(OUT / "gcbd_benchmark_metrics.csv", index=False)
    df_cont.to_csv(OUT / "gcbd_native_continuous_regression_metrics.csv", index=False)
    df_thr.to_csv(OUT / "gcbd_threshold_sensitivity_metrics.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(OUT / "gcbd_fold_group_overlap_audit.csv", index=False)
    pd.DataFrame(fallback_rows).to_csv(OUT / "gcbd_model_fit_and_fallback_audit.csv", index=False)
    pd.DataFrame(bmae_detail_rows).to_csv(OUT / "gcbd_bmae_10bin_details.csv", index=False)

    print("\n--- DEDUPLICATED GCBD BENCHMARK RESULTS ---")
    print(df_met[df_met["protocol"] != "Temporal_Holdout_2015to2019_UnseenSitesOnly"][["protocol", "model", "roc_auc", "log_loss", "brier_score", "ece_10bin", "barrier_cal_mae_10bin", "barrier_cal_mae_5bin"]].to_string(index=False))
    print("\n--- PAIRED CLUSTER-BOOTSTRAP MODEL DIFF CIs ---")
    print(df_diff[["protocol", "baseline_a", "challenger_b", "delta_auc", "delta_auc_ci_lo", "delta_auc_ci_hi", "delta_brier", "delta_brier_ci_lo", "delta_brier_ci_hi"]].to_string(index=False))
    return df_met, df_cont, df_thr, df_diff, df_oof_sp, round(pct_seen_sites, 2)


def run_gcbd_ocean_and_paired_barriers(df_oof_sp: pd.DataFrame, df_sens_mean: pd.DataFrame):
    print("\n=== 2. GCBD THERMAL-STRESS BARRIERS (OCEANS + EQUAL-WEIGHTED WITHIN-SITE + SURVEY-POOLED REPEATED SITES) ===")
    rng = np.random.default_rng(SEED + 500)

    def site_boot_survey_pooled(sub_df, pred_col="p_Stacking_Ensemble"):
        lo = sub_df[sub_df["high_dhw"] == 0]
        hi = sub_df[sub_df["high_dhw"] == 1]
        k_lo, n_lo = int(lo["y_true_gt30"].sum()), len(lo)
        k_hi, n_hi = int(hi["y_true_gt30"].sum()), len(hi)
        p_lo = (k_lo + 0.5) / (n_lo + 1.0); b_lo = float(-np.log(p_lo))
        p_hi = (k_hi + 0.5) / (n_hi + 1.0); b_hi = float(-np.log(p_hi))
        db = b_hi - b_lo
        be_lo = float(-np.log(np.clip(lo[pred_col].mean(), 1e-6, 1.0))) if pred_col in sub_df else np.nan
        be_hi = float(-np.log(np.clip(hi[pred_col].mean(), 1e-6, 1.0))) if pred_col in sub_df else np.nan

        sites = sub_df["Site_ID"].unique()
        n_s = len(sites)
        g_lo = lo.groupby("Site_ID")["y_true_gt30"].agg(["sum", "count"]).reindex(sites, fill_value=0)
        g_hi = hi.groupby("Site_ID")["y_true_gt30"].agg(["sum", "count"]).reindex(sites, fill_value=0)
        klo_v, nlo_v = g_lo["sum"].values, g_lo["count"].values
        khi_v, nhi_v = g_hi["sum"].values, g_hi["count"].values

        idx = rng.integers(0, n_s, size=(N_BOOT, n_s))
        sk_lo, sn_lo = klo_v[idx].sum(axis=1), nlo_v[idx].sum(axis=1)
        sk_hi, sn_hi = khi_v[idx].sum(axis=1), nhi_v[idx].sum(axis=1)
        valid = (sn_lo > 0) & (sn_hi > 0)
        bp_lo = (sk_lo[valid] + 0.5) / (sn_lo[valid] + 1.0)
        bp_hi = (sk_hi[valid] + 0.5) / (sn_hi[valid] + 1.0)
        bb_lo, bb_hi = -np.log(bp_lo), -np.log(bp_hi)
        bdb = bb_hi - bb_lo
        p_two = float(2.0 * min(np.mean(bdb <= 0), np.mean(bdb >= 0)))

        return {
            "estimand": "survey_pooled",
            "n_sites": int(n_s),
            "n_low_dhw": n_lo, "k_low_dhw": k_lo, "P_low_emp": round(p_lo, 4), "B_low_emp": round(b_lo, 4),
            "B_low_ci_lo": round(float(np.quantile(bb_lo, 0.025)), 4), "B_low_ci_hi": round(float(np.quantile(bb_lo, 0.975)), 4),
            "B_low_ens_OOF": round(be_lo, 4) if pd.notna(be_lo) else np.nan,
            "n_high_dhw": n_hi, "k_high_dhw": k_hi, "P_high_emp": round(p_hi, 4), "B_high_emp": round(b_hi, 4),
            "B_high_ci_lo": round(float(np.quantile(bb_hi, 0.025)), 4), "B_high_ci_hi": round(float(np.quantile(bb_hi, 0.975)), 4),
            "B_high_ens_OOF": round(be_hi, 4) if pd.notna(be_hi) else np.nan,
            "Delta_B_emp": round(db, 4),
            "Delta_B_ci_lo": round(float(np.quantile(bdb, 0.025)), 4), "Delta_B_ci_hi": round(float(np.quantile(bdb, 0.975)), 4),
            "Delta_B_ens_OOF": round(be_hi - be_lo, 4) if (pd.notna(be_hi) and pd.notna(be_lo)) else np.nan,
            "boot_p_two_sided": round(min(p_two, 1.0), 6),
        }

    def site_equal_weighted_within_site(sub_df, pred_col="p_Stacking_Ensemble"):
        """True equal-site-weighted within-site estimand across sites observed under BOTH DHW<4 and DHW>=4."""
        s_lo = sub_df[sub_df["high_dhw"] == 0].groupby("Site_ID")["y_true_gt30"].mean()
        s_hi = sub_df[sub_df["high_dhw"] == 1].groupby("Site_ID")["y_true_gt30"].mean()
        common = sorted(set(s_lo.index).intersection(set(s_hi.index)))
        r_lo = s_lo.loc[common].values
        r_hi = s_hi.loc[common].values
        n_s = len(common)
        p_lo_ew = float(np.clip(r_lo.mean(), 1e-6, 1.0))
        p_hi_ew = float(np.clip(r_hi.mean(), 1e-6, 1.0))
        b_lo_ew, b_hi_ew = float(-np.log(p_lo_ew)), float(-np.log(p_hi_ew))
        db_ew = b_hi_ew - b_lo_ew

        # Equal-site-weighted ensemble OOF prediction
        e_lo = sub_df[sub_df["high_dhw"] == 0].groupby("Site_ID")[pred_col].mean().loc[common].mean()
        e_hi = sub_df[sub_df["high_dhw"] == 1].groupby("Site_ID")[pred_col].mean().loc[common].mean()
        be_lo, be_hi = float(-np.log(np.clip(e_lo, 1e-6, 1.0))), float(-np.log(np.clip(e_hi, 1e-6, 1.0)))

        idx = rng.integers(0, n_s, size=(N_BOOT, n_s))
        bp_lo = np.clip(r_lo[idx].mean(axis=1), 0.5 / (n_s + 1.0), 1.0)
        bp_hi = np.clip(r_hi[idx].mean(axis=1), 0.5 / (n_s + 1.0), 1.0)
        bb_lo, bb_hi = -np.log(bp_lo), -np.log(bp_hi)
        bdb = bb_hi - bb_lo
        p_two = float(2.0 * min(np.mean(bdb <= 0), np.mean(bdb >= 0)))

        lo_df = sub_df[(sub_df["Site_ID"].isin(common)) & (sub_df["high_dhw"] == 0)]
        hi_df = sub_df[(sub_df["Site_ID"].isin(common)) & (sub_df["high_dhw"] == 1)]
        return {
            "estimand": "equal_site_weighted_within_site",
            "n_sites": n_s,
            "n_low_dhw": len(lo_df), "k_low_dhw": int(lo_df["y_true_gt30"].sum()),
            "P_low_emp": round(p_lo_ew, 4), "B_low_emp": round(b_lo_ew, 4),
            "B_low_ci_lo": round(float(np.quantile(bb_lo, 0.025)), 4), "B_low_ci_hi": round(float(np.quantile(bb_lo, 0.975)), 4),
            "B_low_ens_OOF": round(be_lo, 4),
            "n_high_dhw": len(hi_df), "k_high_dhw": int(hi_df["y_true_gt30"].sum()),
            "P_high_emp": round(p_hi_ew, 4), "B_high_emp": round(b_hi_ew, 4),
            "B_high_ci_lo": round(float(np.quantile(bb_hi, 0.025)), 4), "B_high_ci_hi": round(float(np.quantile(bb_hi, 0.975)), 4),
            "B_high_ens_OOF": round(be_hi, 4),
            "Delta_B_emp": round(db_ew, 4),
            "Delta_B_ci_lo": round(float(np.quantile(bdb, 0.025)), 4), "Delta_B_ci_hi": round(float(np.quantile(bdb, 0.975)), 4),
            "Delta_B_ens_OOF": round(be_hi - be_lo, 4),
            "boot_p_two_sided": round(min(p_two, 1.0), 6),
        }

    ocean_rows = []
    g_all = site_boot_survey_pooled(df_oof_sp)
    g_all["scope"] = "Global_All_Sites"
    ocean_rows.append(g_all)

    s_lo = set(df_oof_sp[df_oof_sp["high_dhw"] == 0]["Site_ID"])
    s_hi = set(df_oof_sp[df_oof_sp["high_dhw"] == 1]["Site_ID"])
    paired_ids = s_lo.intersection(s_hi)
    sub_paired = df_oof_sp[df_oof_sp["Site_ID"].isin(paired_ids)]

    g_ew = site_equal_weighted_within_site(sub_paired)
    g_ew["scope"] = f"Repeated_Sites_EqualWeighted_n{len(paired_ids)}"
    ocean_rows.append(g_ew)

    g_sp = site_boot_survey_pooled(sub_paired)
    g_sp["scope"] = f"Repeated_Sites_SurveyPooled_n{len(paired_ids)}"
    ocean_rows.append(g_sp)

    for oc in sorted(df_oof_sp["Ocean_Name"].dropna().unique()):
        r_o = site_boot_survey_pooled(df_oof_sp[df_oof_sp["Ocean_Name"] == oc])
        r_o["scope"] = oc
        ocean_rows.append(r_o)

    # Conflict-ID mean-aggregation sensitivity (n=23,201)
    df_sm = df_sens_mean.rename(columns={"severe_gt30": "y_true_gt30"})
    g_sens = site_boot_survey_pooled(df_sm, pred_col="__none__")
    g_sens["scope"] = "Sensitivity_ConflictMean_Global_n23201"
    ocean_rows.append(g_sens)

    df_ocean = pd.DataFrame(ocean_rows)
    df_ocean.to_csv(OUT / "gcbd_ocean_and_paired_barriers.csv", index=False)
    print(df_ocean[["scope", "estimand", "n_sites", "B_low_emp", "B_high_emp", "Delta_B_emp", "Delta_B_ci_lo", "Delta_B_ci_hi"]].to_string(index=False))
    return df_ocean


def run_scalability_benchmark(df: pd.DataFrame):
    """
    Resampled row-expansion benchmark (n = 1,000 to 1,000,000, 3 repeated runs on the same expansion, mean +/- SD).
    Measures tracemalloc peak AND post-fit/predict process RSS snapshot for single-pass GLM (17 encoded features),
    HistGB (17 encoded features), AND standalone vectorized B = -ln(P) (1 probability vector).
    Preprocessing is excluded from these timings, and nested CV runtime is not measured by this benchmark.
    """
    print("\n=== 3. COMPUTATIONAL SCALABILITY BENCHMARK (n = 10^3 to 10^6 resampled expansion, 3 reps) ===")
    prep = make_preprocessor()
    X_base = prep.fit_transform(df[NUM_FEATS + CAT_FEATS]).astype(np.float32)
    y_base = df["severe_gt30"].values.astype(np.int8)

    rng = np.random.default_rng(SEED + 999)
    sizes = [1_000, 10_000, len(df), 100_000, 500_000, 1_000_000]
    n_reps = 3
    rows = []

    for n in sizes:
        idx = rng.integers(0, len(X_base), size=n)
        Xn = X_base[idx]
        yn = y_base[idx]

        for mname, clf_fn in [
            ("Parametric_GLM_L2", lambda: LogisticRegression(C=1.0, max_iter=200, random_state=SEED)),
            ("HistGradientBoosting", lambda: HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.05, random_state=SEED)),
        ]:
            fit_ts, pred_ts, peaks_mb, rss_mb = [], [], [], []
            mean_b_val = np.nan
            for _ in range(n_reps):
                gc.collect()
                tracemalloc.start()
                t0 = time.perf_counter()
                clf = clf_fn()
                clf.fit(Xn, yn)
                t_fit = time.perf_counter() - t0
                t1 = time.perf_counter()
                p_hat = np.clip(clf.predict_proba(Xn)[:, 1], 1e-12, 1.0)
                b_hat = -np.log(p_hat)
                t_pred = time.perf_counter() - t1
                _, pk = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                fit_ts.append(t_fit)
                pred_ts.append(t_pred)
                peaks_mb.append(pk / (1024 * 1024))
                rss_mb.append(get_process_rss_mb())
                mean_b_val = float(b_hat.mean())

            tot = np.array(fit_ts) + np.array(pred_ts)
            rows.append({
                "n_records": int(n), "n_features": int(Xn.shape[1]), "sampling_mode": "resampled_row_expansion",
                "n_reps": n_reps, "model": mname,
                "fit_sec_mean": round(float(np.mean(fit_ts)), 4), "fit_sec_sd": round(float(np.std(fit_ts, ddof=1)), 4),
                "predict_and_barrier_sec_mean": round(float(np.mean(pred_ts)), 4), "predict_and_barrier_sec_sd": round(float(np.std(pred_ts, ddof=1)), 4),
                "total_sec_mean": round(float(np.mean(tot)), 4), "total_sec_sd": round(float(np.std(tot, ddof=1)), 4),
                "peak_traced_mb_mean": round(float(np.mean(peaks_mb)), 2),
                "process_rss_mb_mean": round(float(np.nanmean(rss_mb)), 2),
                "mean_B_hat": round(mean_b_val, 4),
            })

        # Standalone vectorized B = -ln(P) on 1D probability input with ACTUAL tracemalloc peak!
        vec_ts, vec_peaks, vec_rss = [], [], []
        p_dummy = np.full(n, float(y_base.mean()), dtype=np.float64)
        for _ in range(n_reps):
            gc.collect()
            tracemalloc.start()
            t2 = time.perf_counter()
            b_v = -np.log(np.clip(p_dummy, 1e-12, 1.0))
            t_v = time.perf_counter() - t2
            _, pk_v = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            vec_ts.append(t_v)
            vec_peaks.append(pk_v / (1024 * 1024))
            vec_rss.append(get_process_rss_mb())
        rows.append({
            "n_records": int(n), "n_features": 1, "sampling_mode": "probability_vector_transform_only",
            "n_reps": n_reps, "model": "Vectorized_Barrier_Transform_Only",
            "fit_sec_mean": 0.0, "fit_sec_sd": 0.0,
            "predict_and_barrier_sec_mean": round(float(np.mean(vec_ts)), 6), "predict_and_barrier_sec_sd": round(float(np.std(vec_ts, ddof=1)), 6),
            "total_sec_mean": round(float(np.mean(vec_ts)), 6), "total_sec_sd": round(float(np.std(vec_ts, ddof=1)), 6),
            "peak_traced_mb_mean": round(float(np.mean(vec_peaks)), 2),
            "process_rss_mb_mean": round(float(np.nanmean(vec_rss)), 2),
            "mean_B_hat": round(float(-np.log(float(y_base.mean()))), 4),
        })

    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(OUT / "computational_scalability_benchmark.csv", index=False)
    env_meta = {
        "os": platform.platform(), "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "python_version": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "statsmodels": statsmodels.__version__,
        "feature_policy": "primary_exclude_ClimSST_14num_1cat_17encoded",
        "n_features_encoded_model": int(X_base.shape[1]),
        "saved_oof_precision_decimals": OOF_DECIMALS,
        "note": "This benchmark measures three repeated runs of single-pass fit and predict-plus-barrier time on the same resampled GCBD covariate expansion (17 encoded features; preprocessing excluded from these timings; process_rss_mb_mean reports post-fit/predict process RSS snapshot in MB). Nested CV runtime was not measured by this benchmark.",
    }
    (OUT / "scalability_environment_meta.json").write_text(json.dumps(env_meta, indent=2), encoding="utf-8")
    print(df_sc[df_sc["n_records"] == 1_000_000][["model", "n_features", "total_sec_mean", "total_sec_sd", "peak_traced_mb_mean", "process_rss_mb_mean"]].to_string(index=False))
    return df_sc, env_meta


def audit_climsst_input_qc(df: pd.DataFrame) -> dict:
    """Document ClimSST = 262.15 K (-11.0 C) upstream anomaly without altering raw/clean files."""
    s = pd.to_numeric(df["ClimSST"], errors="coerce")
    anom_mask = np.isclose(s, 262.15, atol=1e-4)
    n_anom = int(anom_mask.sum())
    anom_sites = set(df.loc[anom_mask, "Site_ID"])
    norm_sites = set(df.loc[~anom_mask & s.notna(), "Site_ID"])
    mixed_sites = len(anom_sites.intersection(norm_sites))
    next_min = float(s[~anom_mask & s.notna()].min()) if (~anom_mask & s.notna()).any() else np.nan
    qc = {
        "variable": "ClimSST",
        "anomalous_value_K": 262.15,
        "anomalous_value_C": -11.0,
        "n_primary_rows": int(len(df)),
        "n_anomalous_rows": n_anom,
        "pct_anomalous_rows": round(float(n_anom / len(df) * 100.0), 4),
        "n_anomalous_sites": int(len(anom_sites)),
        "n_mixed_sites": int(mixed_sites),
        "n_anomalous_ecoregions": int(df.loc[anom_mask, "Ecoregion_Name"].nunique()),
        "n_anomalous_data_sources": int(df.loc[anom_mask, "Data_Source"].nunique()) if "Data_Source" in df.columns else None,
        "next_smallest_value_K": round(next_min, 4),
        "upstream_origin_status": "undetermined_in_official_GCBD_csv_do_not_assert_official_fill_code",
        "primary_feature_policy": "exclude_ClimSST_from_primary_models_retain_all_23193_rows_preserve_with_ClimSST_sensitivity",
        "primary_numeric_predictors": NUM_FEATS,
        "primary_n_numeric": len(NUM_FEATS),
        "primary_n_encoded_features": 17,
    }
    (OUT / "gcbd_climsst_input_qc_audit.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(f"  [QC] ClimSST=262.15 K in {n_anom:,}/{len(df):,} rows ({qc['pct_anomalous_rows']:.2f}%, {len(anom_sites):,} sites, mixed={mixed_sites}, next_min={next_min:.2f} K) -> excluded from primary (14 numeric / 17 encoded).")
    return qc


def run_climsst_sensitivity(df: pd.DataFrame, df_met_primary: pd.DataFrame):
    """Audit-triggered sensitivity comparing primary (exclude ClimSST, 17 feat.) vs include ClimSST (18 feat.) on identical folds."""
    print("\n=== 4. AUDIT-TRIGGERED SENSITIVITY: INCLUDE ClimSST (18 encoded features) vs PRIMARY (17 encoded features) ===")
    X_w = df[NUM_FEATS_WITH_CLIMSST + CAT_FEATS].reset_index(drop=True)
    y_all = df["severe_gt30"].values.astype(int)
    s_all = df["bleaching_ordinal_5"].values.astype(int)
    y_cont_all = df["Percent_Bleaching"].values.astype(float)
    eco_groups = df["Ecoregion_Name"].astype(str).values
    site_groups = df["Site_ID"].astype(str).values

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_sp_w = {m: np.full(len(df), np.nan, dtype=float) for m in MODEL_NAMES}
    for fold_i, (tr_idx, te_idx) in enumerate(sgkf.split(X_w, y_all, eco_groups)):
        pf, _, _, _ = fit_and_predict_all_paradigms(
            X_w.iloc[tr_idx], y_all[tr_idx], s_all[tr_idx], y_cont_all[tr_idx],
            eco_groups[tr_idx], X_w.iloc[te_idx],
            protocol_tag="Sensitivity_WithClimSST_Spatial", fold_id=fold_i, seed=SEED + fold_i,
            num_feats=NUM_FEATS_WITH_CLIMSST,
        )
        for m in MODEL_NAMES:
            oof_sp_w[m][te_idx] = pf[m]

    tr_mask = df["Date_Year"].values <= 2014
    te_mask = df["Date_Year"].values >= 2015
    tr_sites = set(df.loc[tr_mask, "Site_ID"])
    unseen_m = ~df.loc[te_mask, "Site_ID"].isin(tr_sites).values
    y_te_t = y_all[te_mask]
    p_tp_w, _, _, _ = fit_and_predict_all_paradigms(
        X_w.iloc[tr_mask], y_all[tr_mask], s_all[tr_mask], y_cont_all[tr_mask],
        site_groups[tr_mask], X_w.iloc[te_mask],
        protocol_tag="Sensitivity_WithClimSST_Temporal", fold_id=0, seed=SEED + 99,
        num_feats=NUM_FEATS_WITH_CLIMSST,
    )

    sens_rows = []
    for m in MODEL_NAMES:
        sc_sp, _ = score_prob_model(y_all, oof_sp_w[m])
        sc_sp.update({"protocol": "Spatial_5Fold_EcoregionGrouped", "feature_set": "sensitivity_with_ClimSST_18feat", "model": m})
        sens_rows.append(sc_sp)
        sc_tp, _ = score_prob_model(y_te_t, p_tp_w[m])
        sc_tp.update({"protocol": "Temporal_Holdout_2015to2019", "feature_set": "sensitivity_with_ClimSST_18feat", "model": m})
        sens_rows.append(sc_tp)
        sc_tu, _ = score_prob_model(y_te_t[unseen_m], p_tp_w[m][unseen_m])
        sc_tu.update({"protocol": "Temporal_Holdout_2015to2019_UnseenSitesOnly", "feature_set": "sensitivity_with_ClimSST_18feat", "model": m})
        sens_rows.append(sc_tu)

    df_prim_tag = df_met_primary[["protocol", "model", "roc_auc", "pr_auc", "log_loss", "brier_score", "ece_10bin", "barrier_cal_mae_10bin", "barrier_cal_mae_5bin"]].copy()
    df_prim_tag["feature_set"] = "primary_exclude_ClimSST_17feat"
    df_sens_tag = pd.DataFrame(sens_rows)[["protocol", "model", "roc_auc", "pr_auc", "log_loss", "brier_score", "ece_10bin", "barrier_cal_mae_10bin", "barrier_cal_mae_5bin", "feature_set"]]
    df_comp = pd.concat([df_prim_tag, df_sens_tag], ignore_index=True)
    df_comp.to_csv(OUT / "gcbd_climsst_sensitivity_comparison.csv", index=False)
    print(f"  [OK] Saved gcbd_climsst_sensitivity_comparison.csv ({len(df_comp)} rows comparing 17-feat primary vs 18-feat ClimSST sensitivity)")
    return df_comp


def main():
    gcbd_csv = DATA / "gcbd_clean.csv"
    sens_csv = DATA / "gcbd_conflict_mean_sensitivity.csv"
    if not gcbd_csv.exists():
        raise FileNotFoundError(f"Required curated GCBD file missing: {gcbd_csv}")
    df_gcbd = pd.read_csv(gcbd_csv)
    df_sens = pd.read_csv(sens_csv) if sens_csv.exists() else df_gcbd.copy()

    qc_climsst = audit_climsst_input_qc(df_gcbd)
    df_met, df_cont, df_thr, df_diff, df_oof_sp, pct_seen_sites = run_gcbd_benchmarks(df_gcbd)
    df_ocean = run_gcbd_ocean_and_paired_barriers(df_oof_sp, df_sens)
    df_sc, env_meta = run_scalability_benchmark(df_gcbd)
    df_climsst_comp = run_climsst_sensitivity(df_gcbd, df_met)

    summary = {
        "n_surveys": int(len(df_gcbd)),
        "n_sites": int(df_gcbd["Site_ID"].nunique()),
        "n_ecoregions": int(df_gcbd["Ecoregion_Name"].nunique()),
        "year_min": int(df_gcbd["Date_Year"].min()),
        "year_max": int(df_gcbd["Date_Year"].max()),
        "zero_bleaching_pct": round(float((df_gcbd["Percent_Bleaching"] == 0).mean() * 100), 4),
        "gt30_prevalence_pct": round(float(df_gcbd["severe_gt30"].mean() * 100), 4),
        "gt50_prevalence_pct": round(float(df_gcbd["severe_gt50"].mean() * 100), 4),
        "temporal_test_pct_rows_at_train_sites": pct_seen_sites,
        "climsst_input_qc": qc_climsst,
        "benchmarks": df_met.to_dict(orient="records"),
        "native_continuous": df_cont.to_dict(orient="records"),
        "paired_model_diff_ci": df_diff.to_dict(orient="records"),
        "ocean_and_paired": df_ocean.to_dict(orient="records"),
        "scalability": df_sc.to_dict(orient="records"),
        "climsst_sensitivity_rows": len(df_climsst_comp),
        "environment": env_meta,
    }
    (OUT / "gcbd_master_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[OK] Deduplicated GCBD (no-ClimSST primary + sensitivity) & Scalability pipeline complete ->", OUT)


if __name__ == "__main__":
    main()
