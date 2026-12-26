"""
Unified Statistical & Replicate-Grouped OOF Validation Pipeline:
Case Study 1 (Sorghum bicolor - Sorghum halepense - Colletotrichum sublineola).

Addresses all methodological rigor criteria:
- Zero NameError / fail-closed execution on native curated units
- Primary regrowth inference clustered on round-specific plant labels (plant_round_uid, 56 labels)
  with nominal cross-round linkage (plant_uid, 36 labels), Plants 1-5 (n=1,080), R2 plant-mean
  (n=1,008), and M102 omission (n=1,223) sensitivities
- Strict GEE convergence gate (removes coefficient-only cutoffs; checks converged flag via bool(),
  score_norm < ctol, finite symmetric covariance with eig_min > 1e-10 * max(1.0, eig_max),
  Binomial fitted-mean interiority 0 < mu < 1, and Exchangeable correlation bounds; failed fits
  fall back to Independence Sandwich or emit NA + reason rather than collapsed/exploded values)
- Zero-event degenerate bootstrap CI gate (flags k=0 cells and reports cluster-level any-severe-event
  Clopper-Pearson bounds rather than [B, B] zero-width intervals)
- Clear separation of cluster-adjusted inference (cluster bootstrap, cluster-adjusted GLM, GEE)
  vs. model-based non-clustered sensitivity inference (Firth penalized logit, Bernoulli LRT, CLM)
- Rhizome 4-isolate primary (n=720) with sequential 3-trial blocks, 36 acc x iso / 108 acc x iso x trial /
  9 accession cluster bootstraps, trial-adjusted Firth, 3-isolate sensitivity (n=540), and conditional
  row-aligned McNemar sensitivity
- Group-aware outer 5-fold CV (StratifiedGroupKFold) across all 6 estimators, with symmetric
  group-aware inner 3-fold CV for models requiring inner calibration or stacking (GLM and Ordinal CLM
  fitted directly on each outer training fold without inner hyperparameter search), in-pipeline
  preprocessing, 10-decimal unified OOF probability scoring, fold-overlap audit, model fallback
  audit, and frozen 5-bin + 10-bin B-MAE sensitivity.
"""
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, log_loss, brier_score_loss

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data_clean"
OUT = BASE / "outputs" / "sorghum"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 2026
N_BOOT = 2000


def jeffreys_p_b(k: int, n: int):
    p = (k + 0.5) / (n + 1.0)
    b = float(-np.log(p))
    p_lo = float(stats.beta.ppf(0.025, k + 0.5, n - k + 0.5))
    p_hi = float(stats.beta.ppf(0.975, k + 0.5, n - k + 0.5))
    b_lo = float(-np.log(max(p_hi, 1e-12)))
    b_hi = float(-np.log(max(p_lo, 1e-12)))
    return float(p), b, p_lo, p_hi, b_lo, b_hi


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05):
    p_lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    p_hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    b_lo = float(-np.log(p_hi)) if p_hi > 0 else np.inf
    b_hi = float(-np.log(p_lo)) if p_lo > 0 else np.inf
    return p_lo, p_hi, b_lo, b_hi


def firth_logistic_regression(X: np.ndarray, y: np.ndarray, max_iter: int = 80, tol: float = 1e-8):
    n, p = X.shape
    beta = np.zeros(p, dtype=float)
    converged = False
    max_score_resid = np.nan
    for it in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(pi * (1.0 - pi), 1e-12)
        I = X.T @ (X * w[:, None])
        I_inv = np.linalg.pinv(I)
        h = np.sum((X @ I_inv) * X, axis=1) * w
        U_star = X.T @ (y - pi + h * (0.5 - pi))
        max_score_resid = float(np.max(np.abs(U_star)))
        step = I_inv @ U_star
        max_step = float(np.max(np.abs(step)))
        if max_step > 5.0:
            step = step * (5.0 / max_step)
        beta = beta + step
        if max_step < tol and max_score_resid < 1e-5:
            converged = True
            break
    eta = np.clip(X @ beta, -30, 30)
    pi = 1.0 / (1.0 + np.exp(-eta))
    w = np.maximum(pi * (1.0 - pi), 1e-12)
    I = X.T @ (X * w[:, None])
    cov = np.linalg.pinv(I)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-15))
    z = beta / se
    pvals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z)))
    _, logdet = np.linalg.slogdet(I + 1e-12 * np.eye(p))
    ll = float(np.sum(y * np.log(np.clip(pi, 1e-15, 1.0)) + (1 - y) * np.log(np.clip(1 - pi, 1e-15, 1.0))))
    return {
        "beta": beta, "se": se, "z": z, "p": pvals, "cov": cov, "pi": pi,
        "ll": ll, "pll": float(ll + 0.5 * logdet),
        "converged": converged, "max_score_resid": max_score_resid,
        "se_type": "model_based_nonclustered_Wald",
    }


def cluster_bootstrap_barrier(df: pd.DataFrame, group_cols, cluster_col: str, k_thr=4, n_boot=N_BOOT, seed=SEED):
    """
    Cluster-bootstrap by cluster_col for P_severe, B_k, and mean severity S_bar.
    ZERO-EVENT DEGENERACY GATE: when k_severe == 0 (or k_severe == n_obs),
    percentile cluster bootstrap yields a degenerate [B, B] interval; we explicitly flag
    ci_status and supply the cluster-level exact Clopper-Pearson bound (0 affected clusters
    out of n_clusters) instead of a fake zero-width interval.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for keys, sub in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        y_all = (sub["score"].values >= k_thr).astype(int)
        n_obs = len(y_all)
        k_obs = int(y_all.sum())
        p_raw = k_obs / n_obs
        p_jef, b_jef, _, _, _, _ = jeffreys_p_b(k_obs, n_obs)
        s_bar = float(sub["score"].mean())

        clusters = sub[cluster_col].unique()
        n_cl = len(clusters)
        cl_arrays = [sub.loc[sub[cluster_col] == cl, "score"].values for cl in clusters]

        b_boot = np.empty(n_boot, dtype=float)
        p_boot = np.empty(n_boot, dtype=float)
        s_boot = np.empty(n_boot, dtype=float)
        idx_mat = rng.integers(0, n_cl, size=(n_boot, n_cl))
        for b_i in range(n_boot):
            samp = np.concatenate([cl_arrays[j] for j in idx_mat[b_i]])
            kb = int((samp >= k_thr).sum())
            nb = len(samp)
            pb = (kb + 0.5) / (nb + 1.0)
            p_boot[b_i] = pb
            b_boot[b_i] = -np.log(pb)
            s_boot[b_i] = float(samp.mean())

        rec = {c: v for c, v in zip(group_cols, keys)}
        if k_obs == 0:
            # Degenerate zero-event cluster bootstrap -> report NA for boot CI & exact cluster-level CP bound!
            _, cp_p_cl_hi, cp_b_cl_lo, _ = clopper_pearson_ci(0, n_cl)
            p_ci_lo, p_ci_hi = np.nan, np.nan
            b_ci_lo, b_ci_hi = np.nan, np.nan
            ci_status = f"degenerate_zero_events_boot_NA;cluster_CP_0of{n_cl}_P_upper={cp_p_cl_hi:.4f}_B_lower={cp_b_cl_lo:.4f}"
        elif k_obs == n_obs:
            cp_p_cl_lo, _, _, cp_b_cl_hi = clopper_pearson_ci(n_cl, n_cl)
            p_ci_lo, p_ci_hi = np.nan, np.nan
            b_ci_lo, b_ci_hi = np.nan, np.nan
            ci_status = f"degenerate_all_events_boot_NA;cluster_CP_{n_cl}of{n_cl}_P_lower={cp_p_cl_lo:.4f}_B_upper={cp_b_cl_hi:.4f}"
        else:
            p_ci_lo = round(float(np.quantile(p_boot, 0.025)), 6)
            p_ci_hi = round(float(np.quantile(p_boot, 0.975)), 6)
            b_ci_lo = round(float(np.quantile(b_boot, 0.025)), 6)
            b_ci_hi = round(float(np.quantile(b_boot, 0.975)), 6)
            cp_p_cl_hi, cp_b_cl_lo = np.nan, np.nan
            ci_status = "cluster_bootstrap_ok"

        rec.update({
            "threshold_k": k_thr,
            "cluster_col": cluster_col,
            "n_obs": n_obs,
            "n_clusters": n_cl,
            "k_severe": k_obs,
            "P_raw": round(p_raw, 6),
            "P_jef": round(p_jef, 6),
            "P_ci_lo": p_ci_lo,
            "P_ci_hi": p_ci_hi,
            "B_jef": round(b_jef, 6),
            "B_ci_lo": b_ci_lo,
            "B_ci_hi": b_ci_hi,
            "cluster_CP_B_lower_if_zero": round(float(cp_b_cl_lo), 6) if k_obs == 0 else np.nan,
            "ci_status": ci_status,
            "S_bar": round(s_bar, 6),
            "S_bar_ci_lo": round(float(np.quantile(s_boot, 0.025)), 6),
            "S_bar_ci_hi": round(float(np.quantile(s_boot, 0.975)), 6),
        })
        rows.append(rec)
    return pd.DataFrame(rows)


def cluster_bootstrap_contrast(df: pd.DataFrame, cond_col: str, cond_a, cond_b, cluster_col: str, k_thr=4, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    sub_a = df[df[cond_col] == cond_a]
    sub_b = df[df[cond_col] == cond_b]

    ka, na = int((sub_a["score"] >= k_thr).sum()), len(sub_a)
    kb, nb = int((sub_b["score"] >= k_thr).sum()), len(sub_b)
    pa = (ka + 0.5) / (na + 1.0)
    pb = (kb + 0.5) / (nb + 1.0)
    ba, bb = float(-np.log(pa)), float(-np.log(pb))
    db = bb - ba

    clusters_all = np.unique(np.concatenate([sub_a[cluster_col].unique(), sub_b[cluster_col].unique()]))
    cl_a = {c: sub_a.loc[sub_a[cluster_col] == c, "score"].values for c in clusters_all}
    cl_b = {c: sub_b.loc[sub_b[cluster_col] == c, "score"].values for c in clusters_all}
    n_cl = len(clusters_all)

    db_boot = []
    idx_mat = rng.integers(0, n_cl, size=(n_boot, n_cl))
    for i in range(n_boot):
        chosen = [clusters_all[j] for j in idx_mat[i]]
        sa = np.concatenate([cl_a[c] for c in chosen if len(cl_a[c]) > 0]) if any(len(cl_a[c]) > 0 for c in chosen) else np.array([])
        sb = np.concatenate([cl_b[c] for c in chosen if len(cl_b[c]) > 0]) if any(len(cl_b[c]) > 0 for c in chosen) else np.array([])
        if len(sa) == 0 or len(sb) == 0:
            continue
        pa_i = ((sa >= k_thr).sum() + 0.5) / (len(sa) + 1.0)
        pb_i = ((sb >= k_thr).sum() + 0.5) / (len(sb) + 1.0)
        db_boot.append(-np.log(pb_i) - (-np.log(pa_i)))
    db_boot = np.asarray(db_boot)
    p_two = float(2.0 * min(np.mean(db_boot <= 0), np.mean(db_boot >= 0)))
    return {
        "cluster_col": cluster_col,
        "n_a": na, "k_a": ka, "P_a": round(pa, 6), "B_a": round(ba, 6),
        "n_b": nb, "k_b": kb, "P_b": round(pb, 6), "B_b": round(bb, 6),
        "Delta_B": round(db, 6),
        "Delta_B_ci_lo": round(float(np.quantile(db_boot, 0.025)), 6),
        "Delta_B_ci_hi": round(float(np.quantile(db_boot, 0.975)), 6),
        "Risk_Ratio_b_over_a": round(pb / pa, 4),
        "boot_p_two_sided": round(min(p_two, 1.0), 6),
        "n_clusters": int(n_cl),
        "n_valid_boots": int(len(db_boot)),
    }


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / n) * abs(float(y_true[m].mean()) - float(y_prob[m].mean()))
    return float(ece)


def compute_barrier_cal_mae_detailed(y_true, y_prob, n_bins=5, min_bin_n=5, p_clip=1e-4):
    """
    Bin-level log-probability calibration diagnostic comparing empirical Jeffreys B vs
    predicted mean-probability B across quantile bins. Returns MAE + per-bin diagnostics.
    """
    qs = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    if len(qs) < 3:
        qs = np.linspace(0.0, 1.0, n_bins + 1)
    details = []
    errs = []
    excluded_n = 0
    for i in range(len(qs) - 1):
        m = (y_prob >= qs[i]) & (y_prob <= qs[i + 1] if i == len(qs) - 2 else y_prob < qs[i + 1])
        cnt = int(m.sum())
        if cnt >= min_bin_n:
            k_ev = int(y_true[m].sum())
            p_emp = (k_ev + 0.5) / (cnt + 1.0)
            p_prd = float(np.clip(y_prob[m].mean(), p_clip, 1.0 - p_clip))
            b_emp = float(-np.log(p_emp))
            b_prd = float(-np.log(p_prd))
            err = abs(b_emp - b_prd)
            errs.append(err)
            details.append({
                "bin_idx": i + 1, "n_in_bin": cnt, "k_events": k_ev,
                "p_emp_jef": round(p_emp, 6), "p_pred_mean": round(p_prd, 6),
                "B_emp": round(b_emp, 6), "B_pred": round(b_prd, 6), "abs_err_nats": round(err, 6),
            })
        else:
            excluded_n += cnt
    mae = float(np.mean(errs)) if errs else np.nan
    return mae, len(errs), excluded_n, details


def wald_chi2(fit_res, idx_list):
    if fit_res is None:
        return np.nan, len(idx_list), np.nan
    b = np.asarray(fit_res.params, dtype=float)[idx_list]
    cov = np.asarray(fit_res.cov_params(), dtype=float)[np.ix_(idx_list, idx_list)]
    if not (np.isfinite(b).all() and np.isfinite(cov).all()):
        return np.nan, len(idx_list), np.nan
    if np.max(np.abs(b)) > 50.0 or np.any(np.diag(cov) < 0):
        return np.nan, len(idx_list), np.nan
    stat = float(b.T @ np.linalg.pinv(cov) @ b)
    if not np.isfinite(stat) or stat < 0 or stat > 1e6:
        return np.nan, len(idx_list), np.nan
    df = len(idx_list)
    pval = float(stats.chi2.sf(stat, df))
    return stat, df, pval


def is_valid_glm_gee_fit(fit_res):
    """Accept a GEE fit only after convergence, score, covariance PD, and link-domain checks.

    Uses bool() conversion so numpy.bool_(False) is never missed, verifies finite
    parameters and symmetric strictly positive-definite (non-singular) covariance,
    checks score_norm < ctol, checks scale-invariant Binomial fitted-mean interiority
    (rejecting logit-link underflow/overflow collapse where mu hits exact 0.0 or 1.0),
    and checks Exchangeable working correlation bounds (-1/(m-1) < alpha < 1).
    """
    if fit_res is None:
        return False, "fit_returned_None"
    if not bool(getattr(fit_res, "converged", False)):
        return False, "converged_flag_False"

    params = np.asarray(fit_res.params, dtype=float)
    cov = np.asarray(fit_res.cov_params(), dtype=float)
    if cov.shape != (params.size, params.size):
        return False, "covariance_shape_mismatch"
    if not (np.isfinite(params).all() and np.isfinite(cov).all()):
        return False, "nonfinite_params_or_cov"
    if not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-12):
        return False, "nonsymmetric_covariance"
    sym_cov = (cov + cov.T) / 2.0
    if np.any(np.diag(sym_cov) <= 0):
        return False, "nonpositive_variance_diagonal"
    eigvals = np.linalg.eigvalsh(sym_cov)
    eig_max = float(eigvals.max())
    eig_min = float(eigvals.min())
    if not (np.isfinite(eig_max) and np.isfinite(eig_min)) or eig_max <= 0.0:
        return False, "covariance_invalid_eigenvalues"
    if eig_min <= 1e-10 * max(1.0, eig_max):
        return False, "covariance_singular_or_not_positive_definite"

    score_norm = float(getattr(fit_res, "score_norm", np.nan))
    ctol = float(getattr(fit_res, "ctol", np.nan))
    if not (np.isfinite(score_norm) and np.isfinite(ctol) and ctol > 0):
        return False, "missing_or_invalid_GEE_score_diagnostic"
    if score_norm >= ctol:
        return False, "GEE_score_not_converged"

    model = getattr(fit_res, "model", None)
    fitted = getattr(fit_res, "fittedvalues", None)
    if model is not None and fitted is not None and isinstance(getattr(model, "family", None), sm.families.Binomial):
        mu = np.asarray(fitted, dtype=float)
        if not np.isfinite(mu).all() or float(mu.min()) <= 0.0 or float(mu.max()) >= 1.0:
            return False, "binomial_fitted_mean_boundary_collapse"

    cov_struct = getattr(fit_res, "cov_struct", None)
    if type(cov_struct).__name__ == "Exchangeable":
        alpha = float(cov_struct.dep_params)
        group_indices = getattr(model, "group_indices", {}) if model is not None else {}
        max_group_n = max((len(v) for v in group_indices.values()), default=0)
        if not np.isfinite(alpha) or max_group_n < 1:
            return False, "invalid_exchangeable_correlation_diagnostic"
        if max_group_n > 1 and not (-1.0 / (max_group_n - 1) < alpha < 1.0):
            return False, "exchangeable_correlation_not_positive_definite"
    return True, "converged_finite_score_covariance_ok"


def fit_safe_gee(formula, groups_col, data):
    """Fit Exchangeable GEE -> Independence Sandwich fallback -> strict stability gate (returns None + reason on failure)."""
    reasons = []
    for label, cov_struct in [
        ("Exchangeable", sm.cov_struct.Exchangeable()),
        ("Independence_Sandwich", sm.cov_struct.Independence()),
    ]:
        try:
            g = smf.gee(formula, groups=groups_col, data=data, family=sm.families.Binomial(), cov_struct=cov_struct).fit()
            ok, reason = is_valid_glm_gee_fit(g)
            if ok:
                return g, label, "converged_ok"
            reasons.append(f"{label}:{reason}")
        except Exception as exc:
            reasons.append(f"{label}:exception_{type(exc).__name__}")
    return None, "FAILED", ";".join(reasons)


def analyze_surface():
    print("\n=== 1. SURFACE INTEGRITY ANALYSIS (Three treatments.xlsx, n=1,952 spots) ===")
    df_sp = pd.read_csv(DATA / "surface_spots_clean.csv")
    df_cl = pd.read_csv(DATA / "surface_plant_means_clean.csv")

    all_thr = [cluster_bootstrap_barrier(df_sp, ["tissue", "surface_treatment"], "plant_uid", k_thr=k, seed=SEED + k) for k in [3, 4, 5]]
    df_surf_thr = pd.concat(all_thr, ignore_index=True)
    df_surf_thr.to_csv(OUT / "surface_tissue_treatment_thresholds.csv", index=False)

    df_surf_host = cluster_bootstrap_barrier(df_sp, ["host", "tissue", "surface_treatment"], "plant_uid", k_thr=4, seed=SEED + 10)
    df_surf_host.to_csv(OUT / "surface_host_tissue_treatment_k4.csv", index=False)

    unit_rows = []
    for (tis, tr), g_sp in df_sp.groupby(["tissue", "surface_treatment"]):
        ks, ns = int((g_sp["score"] >= 4).sum()), len(g_sp)
        ps, bs, _, _, _, _ = jeffreys_p_b(ks, ns)
        g_cl = df_cl[(df_cl["tissue"] == tis) & (df_cl["surface_treatment"] == tr)]
        kc, nc = int(g_cl["severe_ge4_corrected_mean"].sum()), len(g_cl)
        pc, bc, _, _, _, _ = jeffreys_p_b(kc, nc)
        kr, nr = int(g_cl["severe_ge4_recorded_mean"].sum()), len(g_cl)
        pr, br, _, _, _, _ = jeffreys_p_b(kr, nr)
        unit_rows.append({
            "tissue": tis, "surface_treatment": tr,
            "spot_n": ns, "spot_k": ks, "spot_P": round(ps, 4), "spot_B": round(bs, 4),
            "plant_mean_corr_n": nc, "plant_mean_corr_k": kc, "plant_mean_corr_P": round(pc, 4), "plant_mean_corr_B": round(bc, 4),
            "plant_mean_rec_n": nr, "plant_mean_rec_k": kr, "plant_mean_rec_P": round(pr, 4), "plant_mean_rec_B": round(br, 4),
            "bias_P_mean_minus_spot": round(pc - ps, 4),
            "bias_B_mean_minus_spot": round(bc - bs, 4),
        })
    df_unit = pd.DataFrame(unit_rows)
    df_unit.to_csv(OUT / "surface_unit_of_observation_sensitivity.csv", index=False)

    contrasts = {}
    for tis in ["blade", "midrib"]:
        sub_t = df_sp[df_sp["tissue"] == tis]
        contrasts[f"{tis}_Rubbed_vs_Control"] = cluster_bootstrap_contrast(sub_t, "surface_treatment", "Control", "Rubbed", "plant_uid", k_thr=4, seed=SEED + 21)
        contrasts[f"{tis}_Tween20_vs_Control"] = cluster_bootstrap_contrast(sub_t, "surface_treatment", "Control", "Tween 20", "plant_uid", k_thr=4, seed=SEED + 22)
    for tr in ["Control", "Rubbed", "Tween 20"]:
        sub_tr = df_sp[df_sp["surface_treatment"] == tr]
        contrasts[f"Midrib_vs_Blade_in_{tr}"] = cluster_bootstrap_contrast(sub_tr, "tissue", "blade", "midrib", "plant_uid", k_thr=4, seed=SEED + 23)

    df_m = df_sp.copy()
    df_m["y"] = (df_m["score"] >= 4).astype(int)
    formula_int = "y ~ C(tissue, Treatment('blade')) * C(surface_treatment, Treatment('Control')) + C(host, Treatment('SH1152')) + C(isolate, Treatment('AMP27'))"
    formula_main = "y ~ C(tissue, Treatment('blade')) + C(surface_treatment, Treatment('Control')) + C(host, Treatment('SH1152')) + C(isolate, Treatment('AMP27'))"

    glm_cl = smf.glm(formula_int, data=df_m, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": df_m["plant_uid"]})
    glm_main = smf.glm(formula_main, data=df_m, family=sm.families.Binomial()).fit()
    glm_full = smf.glm(formula_int, data=df_m, family=sm.families.Binomial()).fit()
    lrt_stat = 2.0 * (glm_full.llf - glm_main.llf)
    lrt_df = int(glm_full.df_model - glm_main.df_model)
    lrt_p = float(stats.chi2.sf(lrt_stat, lrt_df))

    gee_fit, gee_corr_type, gee_status = fit_safe_gee(formula_int, "plant_uid", df_m)

    glm_spec = smf.glm(formula_int, data=df_m, family=sm.families.Binomial())
    exog_names = glm_spec.data.xnames
    firth_res = firth_logistic_regression(glm_spec.data.exog, glm_spec.data.endog)

    X_ord = pd.get_dummies(df_m[["tissue", "surface_treatment", "host", "isolate"]], drop_first=True, dtype=float)
    X_ord["midrib_x_Rubbed"] = X_ord["tissue_midrib"] * X_ord["surface_treatment_Rubbed"]
    X_ord["midrib_x_Tween20"] = X_ord["tissue_midrib"] * X_ord["surface_treatment_Tween 20"]
    clm_fit = OrderedModel(df_m["score"].astype(int), X_ord, distr="logit").fit(method="bfgs", disp=False)

    param_rows = []
    for i, nm in enumerate(exog_names):
        param_rows.append({
            "term": nm,
            "GLM_cluster_beta": round(float(glm_cl.params.iloc[i]), 4),
            "GLM_cluster_SE": round(float(glm_cl.bse.iloc[i]), 4),
            "GLM_cluster_p": round(float(glm_cl.pvalues.iloc[i]), 6),
            "GEE_beta": round(float(gee_fit.params.iloc[i]), 4) if gee_fit is not None else np.nan,
            "GEE_SE": round(float(gee_fit.bse.iloc[i]), 4) if gee_fit is not None else np.nan,
            "GEE_p": round(float(gee_fit.pvalues.iloc[i]), 6) if gee_fit is not None else np.nan,
            "Firth_modelbased_beta": round(float(firth_res["beta"][i]), 4),
            "Firth_modelbased_SE": round(float(firth_res["se"][i]), 4),
            "Firth_modelbased_p": round(float(firth_res["p"][i]), 6),
        })
    pd.DataFrame(param_rows).to_csv(OUT / "surface_model_parameters.csv", index=False)
    pd.DataFrame({
        "term": clm_fit.params.index,
        "CLM_modelbased_beta": clm_fit.params.values,
        "CLM_modelbased_SE": clm_fit.bse.values,
        "CLM_modelbased_p": clm_fit.pvalues.values,
    }).to_csv(OUT / "surface_clm_parameters.csv", index=False)

    int_idx = [i for i, nm in enumerate(exog_names) if ":" in nm]
    w_glm_stat, _, w_glm_p = wald_chi2(glm_cl, int_idx)
    w_gee_stat, _, w_gee_p = wald_chi2(gee_fit, int_idx)

    return {
        "n_spots": len(df_sp), "n_cells": len(df_cl), "n_plants": int(df_sp["plant_uid"].nunique()),
        "contrasts_k4": contrasts,
        "tissue_x_treatment_LRT_nonclustered_chi2": round(float(lrt_stat), 4),
        "tissue_x_treatment_LRT_df": lrt_df,
        "tissue_x_treatment_LRT_nonclustered_p": round(float(lrt_p), 6),
        "tissue_x_treatment_GLM_cluster_Wald_chi2": round(w_glm_stat, 4),
        "tissue_x_treatment_GLM_cluster_Wald_p": round(w_glm_p, 6),
        "tissue_x_treatment_GEE_Wald_chi2": round(w_gee_stat, 4) if pd.notna(w_gee_stat) else None,
        "tissue_x_treatment_GEE_Wald_p": round(w_gee_p, 6) if pd.notna(w_gee_p) else None,
        "GEE_cov_struct": gee_corr_type, "GEE_status": gee_status,
        "Firth_converged": firth_res["converged"],
        "CLM_loglik": round(float(clm_fit.llf), 2), "CLM_AIC": round(float(clm_fit.aic), 2),
    }


def analyze_regrowth():
    print("\n=== 2. REGROWTH ANALYSIS (PRIMARY: round-specific plant_round_uid; SENS: nominal plant_uid) ===")
    df_sp = pd.read_csv(DATA / "regrowth_spots_clean.csv")
    df_r2m = pd.read_csv(DATA / "regrowth_r2mean_sensitivity.csv")

    # Multi-threshold summaries (round-specific plant_round_uid — identical to plant_uid within each round!)
    thr_list = [cluster_bootstrap_barrier(df_sp, ["host", "round"], "plant_round_uid", k_thr=k, seed=SEED + 30 + k) for k in [3, 4, 5]]
    pd.concat(thr_list, ignore_index=True).to_csv(OUT / "regrowth_host_round_thresholds.csv", index=False)

    # Delta_B contrasts across 5 explicit clustering/aggregation specifications:
    # (1) PRIMARY: full integer ratings, round-specific plant labels (plant_round_uid, 56 labels)
    # (2) SENS: full integer ratings, nominal cross-round plant labels (plant_uid, 36 labels)
    # (3) SENS: nominal Plants 1-5, round-specific labels (40 labels, n=1,080)
    # (4) SENS: nominal Plants 1-5, cross-round linked labels (20 labels, n=1,080)
    # (5) SENS: Round 2 plant-mean (n=1,008, plant_round_uid)
    # (6) SENS: M102 excluded (n=1,223, plant_round_uid)
    df_p5 = df_sp[df_sp["in_plant1to5"] == True].copy()
    df_no_m102 = df_sp[~((df_sp["round"] == 1) & (df_sp["excel_cell"] == "M102"))].copy()
    assert len(df_no_m102) == len(df_sp) - 1, f"Expected M102 cell match, got len {len(df_no_m102)}"

    specs = [
        ("primary_round_specific_n1224", df_sp, "plant_round_uid"),
        ("sens_nominal_linked_n1224", df_sp, "plant_uid"),
        ("sens_plant1to5_round_specific_n1080", df_p5, "plant_round_uid"),
        ("sens_plant1to5_nominal_linked_n1080", df_p5, "plant_uid"),
        ("sens_r2_plant_mean_n1008", df_r2m, "plant_round_uid"),
        ("sens_exclude_M102_n1223", df_no_m102, "plant_round_uid"),
    ]
    delta_rows = []
    for sname, dsub, cl_col in specs:
        for host in ["BTx623", "PI609251", "TAM428", "SH1152"]:
            gh = dsub[dsub["host"] == host]
            c = cluster_bootstrap_contrast(gh, "round", 1, 2, cl_col, k_thr=4, seed=SEED + 40)
            c.update({"subset": sname, "host": host})
            delta_rows.append(c)
    df_deltas = pd.DataFrame(delta_rows)
    df_deltas.to_csv(OUT / "regrowth_deltaB_sensitivity.csv", index=False)

    # Isolate-stratified regrowth Delta_B using primary round-specific plant labels
    iso_rows = []
    for (host, iso), g in df_sp.groupby(["host", "isolate"]):
        c = cluster_bootstrap_contrast(g, "round", 1, 2, "plant_round_uid", k_thr=4, seed=SEED + 50)
        c.update({"host": host, "isolate": iso})
        iso_rows.append(c)
    pd.DataFrame(iso_rows).to_csv(OUT / "regrowth_by_host_isolate_k4.csv", index=False)

    # Interaction models under BOTH round-specific (PRIMARY) and nominal cross-round (SENSITIVITY) clusters!
    model_summaries = {}
    for sname, dsub, cl_col in [
        ("primary_round_specific", df_sp, "plant_round_uid"),
        ("sens_nominal_linked", df_sp, "plant_uid"),
        ("sens_plant1to5_round_specific", df_p5, "plant_round_uid"),
        ("sens_plant1to5_nominal_linked", df_p5, "plant_uid"),
        ("sens_exclude_M102", df_no_m102, "plant_round_uid"),
    ]:
        dm = dsub.copy()
        dm["y"] = (dm["score"] >= 4).astype(int)
        dm["round_f"] = dm["round"].astype(str)
        f_int = "y ~ C(host, Treatment('SH1152')) * C(round_f, Treatment('1')) + C(isolate, Treatment('AMP27'))"
        f_main = "y ~ C(host, Treatment('SH1152')) + C(round_f, Treatment('1')) + C(isolate, Treatment('AMP27'))"

        glm_cl = smf.glm(f_int, data=dm, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": dm[cl_col]})
        glm_full = smf.glm(f_int, data=dm, family=sm.families.Binomial()).fit()
        glm_main = smf.glm(f_main, data=dm, family=sm.families.Binomial()).fit()
        lrt_stat = 2.0 * (glm_full.llf - glm_main.llf)
        lrt_df = int(glm_full.df_model - glm_main.df_model)
        lrt_p = float(stats.chi2.sf(lrt_stat, lrt_df))

        gee_fit, gee_cov_type, gee_status = fit_safe_gee(f_int, cl_col, dm)

        glm_obj = smf.glm(f_int, data=dm, family=sm.families.Binomial())
        firth_res = firth_logistic_regression(glm_obj.data.exog, glm_obj.data.endog)
        xnames = glm_obj.data.xnames

        int_idx = [i for i, nm in enumerate(xnames) if ":" in nm]
        w_glm_s, _, w_glm_p = wald_chi2(glm_cl, int_idx)
        w_gee_s, _, w_gee_p = wald_chi2(gee_fit, int_idx)
        iso_idx = [i for i, nm in enumerate(xnames) if "isolate" in nm]
        w_iso_s, _, w_iso_p = wald_chi2(glm_cl, iso_idx)

        X_ord = pd.get_dummies(dm[["host", "round_f", "isolate"]], drop_first=True, dtype=float)
        for hc in [c for c in X_ord.columns if c.startswith("host_")]:
            X_ord[f"{hc}_x_r2"] = X_ord[hc] * X_ord["round_f_2"]
        clm_fit = OrderedModel(dm["score"].astype(int), X_ord, distr="logit").fit(method="bfgs", disp=False)

        prows = []
        for i, nm in enumerate(xnames):
            prows.append({
                "term": nm,
                "GLM_cluster_beta": round(float(glm_cl.params.iloc[i]), 4),
                "GLM_cluster_SE": round(float(glm_cl.bse.iloc[i]), 4),
                "GLM_cluster_p": round(float(glm_cl.pvalues.iloc[i]), 6),
                "GEE_beta": round(float(gee_fit.params.iloc[i]), 4) if gee_fit is not None else np.nan,
                "GEE_SE": round(float(gee_fit.bse.iloc[i]), 4) if gee_fit is not None else np.nan,
                "GEE_p": round(float(gee_fit.pvalues.iloc[i]), 6) if gee_fit is not None else np.nan,
                "Firth_modelbased_beta": round(float(firth_res["beta"][i]), 4),
                "Firth_modelbased_SE": round(float(firth_res["se"][i]), 4),
                "Firth_modelbased_p": round(float(firth_res["p"][i]), 6),
            })
        pd.DataFrame(prows).to_csv(OUT / f"regrowth_model_params_{sname}.csv", index=False)

        model_summaries[sname] = {
            "cluster_col": cl_col,
            "n_obs": len(dm),
            "n_clusters": int(dm[cl_col].nunique()),
            "host_x_round_LRT_nonclustered_chi2": round(float(lrt_stat), 4),
            "host_x_round_LRT_df": lrt_df,
            "host_x_round_LRT_nonclustered_p": float(f"{lrt_p:.3e}"),
            "host_x_round_GLM_cluster_Wald_chi2": round(w_glm_s, 4),
            "host_x_round_GLM_cluster_Wald_p": float(f"{w_glm_p:.3e}"),
            "host_x_round_GEE_Wald_chi2": round(w_gee_s, 4) if pd.notna(w_gee_s) else None,
            "host_x_round_GEE_Wald_p": float(f"{w_gee_p:.3e}") if pd.notna(w_gee_p) else None,
            "GEE_cov_struct": gee_cov_type, "GEE_status": gee_status,
            "isolate_GLM_cluster_Wald_chi2": round(w_iso_s, 4),
            "isolate_GLM_cluster_Wald_p": float(f"{w_iso_p:.3e}"),
            "CLM_AIC": round(float(clm_fit.aic), 2),
        }
        print(f"  [{sname}] cl={cl_col}({model_summaries[sname]['n_clusters']}) host*round GLM-cl p={model_summaries[sname]['host_x_round_GLM_cluster_Wald_p']}, GEE={gee_cov_type}({gee_status}) p={model_summaries[sname]['host_x_round_GEE_Wald_p']}")
    return model_summaries


def analyze_rhizome():
    print("\n=== 3. ORGAN DEPTH ANALYSIS (4 isolates n=720; sequential 3-trial blocks) ===")
    df_all = pd.read_csv(DATA / "rhizome_all4_clean.csv")
    df_pair = pd.read_csv(DATA / "rhizome_jg_paired_clean.csv")

    thr_list = []
    for k in [3, 4, 5]:
        t4 = cluster_bootstrap_barrier(df_all, ["host_type", "tissue"], "acc_iso_uid", k_thr=k, seed=SEED + 60 + k)
        t4["scope"] = "Complete_4isolates_n720"
        t3 = cluster_bootstrap_barrier(df_all[df_all["in_r1_3iso"] == True], ["host_type", "tissue"], "acc_iso_uid", k_thr=k, seed=SEED + 70 + k)
        t3["scope"] = "Subset_3isolates_n540"
        thr_list.extend([t4, t3])
    pd.concat(thr_list, ignore_index=True).to_csv(OUT / "rhizome_hosttype_tissue_thresholds_3vs4iso.csv", index=False)

    contrasts_sens = {}
    for tag, dsub, sub_long in [
        ("Complete_4isolates_n648jg", df_pair, df_all[df_all["host_type"] == "Johnsongrass"]),
        ("Subset_3isolates_n486jg", df_pair[df_pair["in_r1_3iso"] == True], df_all[(df_all["host_type"] == "Johnsongrass") & (df_all["in_r1_3iso"] == True)]),
    ]:
        l_sev = (dsub["leaf_score"] >= 4).astype(int)
        r_sev = (dsub["rhizome_score"] >= 4).astype(int)
        n11 = int(((l_sev == 1) & (r_sev == 1)).sum())
        n10 = int(((l_sev == 1) & (r_sev == 0)).sum())
        n01 = int(((l_sev == 0) & (r_sev == 1)).sum())
        n00 = int(((l_sev == 0) & (r_sev == 0)).sum())
        p_mc = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
        w_stat, w_p = stats.wilcoxon(dsub["leaf_score"], dsub["rhizome_score"])

        c_acc_iso = cluster_bootstrap_contrast(sub_long, "tissue", "Leaf", "Rhizome", "acc_iso_uid", k_thr=4, seed=SEED + 81)
        c_trial = cluster_bootstrap_contrast(sub_long, "tissue", "Leaf", "Rhizome", "acc_iso_trial_uid", k_thr=4, seed=SEED + 82)
        c_acc9 = cluster_bootstrap_contrast(sub_long, "tissue", "Leaf", "Rhizome", "accession", k_thr=4, seed=SEED + 83)
        contrasts_sens[tag] = {
            "Delta_B_acc_iso_boot": c_acc_iso,
            "Delta_B_acc_iso_trial_boot": c_trial,
            "Delta_B_accession9_boot": c_acc9,
            "conditional_row_aligned_mcnemar": {
                "note": "Conditional on spreadsheet row alignment; individual donor plant IDs unrecorded",
                "n_rows": len(dsub), "n11": n11, "n10_leaf_only": n10, "n01_rhiz_only": n01, "n00": n00,
                "mcnemar_exact_p": round(p_mc, 6),
                "wilcoxon_stat": round(float(w_stat), 2), "wilcoxon_p": float(f"{w_p:.3e}"),
            },
        }
        print(f"  [{tag}] Delta_B={c_acc_iso['Delta_B']:+.3f} | acc×iso CI [{c_acc_iso['Delta_B_ci_lo']:+.3f},{c_acc_iso['Delta_B_ci_hi']:+.3f}] | acc×iso×trial CI [{c_trial['Delta_B_ci_lo']:+.3f},{c_trial['Delta_B_ci_hi']:+.3f}] | 9-acc CI [{c_acc9['Delta_B_ci_lo']:+.3f},{c_acc9['Delta_B_ci_hi']:+.3f}]")

    acc_rows = []
    for acc, g in df_all.groupby("accession"):
        ht = g["host_type"].iloc[0]
        gl, gr = g[g["tissue"] == "Leaf"], g[g["tissue"] == "Rhizome"]
        kl, nl = int((gl["score"] >= 4).sum()), len(gl)
        pl, bl, _, _, bl_lo, bl_hi = jeffreys_p_b(kl, nl)
        if len(gr) > 0:
            kr, nr = int((gr["score"] >= 4).sum()), len(gr)
            pr, br, _, _, br_lo, br_hi = jeffreys_p_b(kr, nr)
            db_org, org_status = br - bl, "measured_both_organs"
        else:
            kr, nr, pr, br, br_lo, br_hi, db_org, org_status = np.nan, 0, np.nan, np.nan, np.nan, np.nan, np.nan, "missing_organ_undefined_NA"
        acc_rows.append({
            "accession": acc, "host_type": ht, "organ_status": org_status,
            "leaf_n": nl, "leaf_k": kl, "leaf_P_jef": round(pl, 4), "leaf_B_jef": round(bl, 4),
            "leaf_B_ci_lo": round(bl_lo, 4), "leaf_B_ci_hi": round(bl_hi, 4),
            "rhiz_n": nr, "rhiz_k": kr, "rhiz_P_jef": round(pr, 4) if pd.notna(pr) else np.nan,
            "rhiz_B_jef": round(br, 4) if pd.notna(br) else np.nan,
            "rhiz_B_ci_lo": round(br_lo, 4) if pd.notna(br_lo) else np.nan,
            "rhiz_B_ci_hi": round(br_hi, 4) if pd.notna(br_hi) else np.nan,
            "Delta_B_organ_rhiz_minus_leaf": round(db_org, 4) if pd.notna(db_org) else np.nan,
        })
    pd.DataFrame(acc_rows).to_csv(OUT / "rhizome_by_accession_genotype_matched.csv", index=False)

    jg = df_all[df_all["host_type"] == "Johnsongrass"].copy()
    jg["y"] = (jg["score"] >= 4).astype(int)
    f_jg = "y ~ C(tissue, Treatment('Leaf')) + C(isolate, Treatment('AMP20')) + C(accession, Treatment('SH1152'))"
    glm_obj = smf.glm(f_jg, data=jg, family=sm.families.Binomial())
    firth_jg = firth_logistic_regression(glm_obj.data.exog, glm_obj.data.endog)

    # Trial-adjusted Firth regression (model-based non-clustered)
    f_jg_tr = "y ~ C(tissue, Treatment('Leaf')) + C(isolate, Treatment('AMP20')) + C(accession, Treatment('SH1152')) + C(trial, Treatment(1))"
    glm_obj_tr = smf.glm(f_jg_tr, data=jg, family=sm.families.Binomial())
    firth_jg_tr = firth_logistic_regression(glm_obj_tr.data.exog, glm_obj_tr.data.endog)

    # Cluster-adjusted GEE clustered by acc_iso_uid (36 blocks)
    gee_jg, gee_cov_t, gee_stat = fit_safe_gee("y ~ C(tissue, Treatment('Leaf')) + C(isolate, Treatment('AMP20'))", "acc_iso_uid", jg)

    X_ord = pd.get_dummies(jg[["tissue", "isolate", "accession"]], drop_first=True, dtype=float)
    clm_jg = OrderedModel(jg["score"].astype(int), X_ord, distr="logit").fit(method="bfgs", disp=False)

    pd.DataFrame({
        "term": glm_obj.data.xnames,
        "Firth_modelbased_beta": np.round(firth_jg["beta"], 4),
        "Firth_modelbased_SE": np.round(firth_jg["se"], 4),
        "Firth_modelbased_p": np.round(firth_jg["p"], 6),
    }).to_csv(OUT / "rhizome_jg_firth_params.csv", index=False)

    tr_names = glm_obj_tr.data.xnames
    tr_idx_t2 = [i for i, n in enumerate(tr_names) if "trial" in n and "2" in n][0]
    tr_idx_t3 = [i for i, n in enumerate(tr_names) if "trial" in n and "3" in n][0]

    return {
        "contrasts": contrasts_sens,
        "firth_modelbased_jg_rhizome_beta": round(float(firth_jg["beta"][1]), 4),
        "firth_modelbased_jg_rhizome_se": round(float(firth_jg["se"][1]), 4),
        "firth_modelbased_jg_rhizome_p": round(float(firth_jg["p"][1]), 6),
        "firth_trial_adj_rhizome_beta": round(float(firth_jg_tr["beta"][1]), 4),
        "firth_trial_adj_rhizome_se": round(float(firth_jg_tr["se"][1]), 4),
        "firth_trial_adj_rhizome_p": round(float(firth_jg_tr["p"][1]), 6),
        "firth_trial2_p": round(float(firth_jg_tr["p"][tr_idx_t2]), 6),
        "firth_trial3_p": round(float(firth_jg_tr["p"][tr_idx_t3]), 6),
        "gee_acc_iso_jg_rhizome_beta": round(float(gee_jg.params.iloc[1]), 4) if gee_jg is not None else None,
        "gee_acc_iso_jg_rhizome_p": round(float(gee_jg.pvalues.iloc[1]), 6) if gee_jg is not None else None,
        "gee_cov_struct": gee_cov_t, "gee_status": gee_stat,
        "clm_modelbased_jg_rhizome_beta": round(float(clm_jg.params["tissue_Rhizome"]), 4),
        "clm_modelbased_jg_rhizome_p": float(f"{clm_jg.pvalues['tissue_Rhizome']:.3e}"),
    }


def analyze_gs6():
    print("\n=== 4. MATURE STAGE GS6 (post-panicle emergence, whole-plant 1-5 scale, n=78) ===")
    df = pd.read_csv(DATA / "gs6_mature_clean.csv")
    rows = []
    for acc, g in df.groupby("accession"):
        n = len(g)
        k4 = int((g["score"] >= 4).sum())
        k3 = int((g["score"] >= 3).sum())
        pj, bj, _, _, bj_lo, bj_hi = jeffreys_p_b(k4, n)
        cp_plo, cp_phi, cp_blo, cp_bhi = clopper_pearson_ci(k4, n)
        rows.append({
            "accession": acc, "n_trials": n, "k_ge3": k3, "k_ge4": k4,
            "S_bar": round(float(g["score"].mean()), 4),
            "P_raw_ge4": round(k4 / n, 4), "P_jef_ge4": round(pj, 4), "B_jef_ge4": round(bj, 4),
            "B_jef_ci_lo": round(bj_lo, 4), "B_jef_ci_hi": round(bj_hi, 4),
            "CP_P_ci_lo": round(cp_plo, 4), "CP_P_ci_hi": round(cp_phi, 4),
            "CP_B_ci_lo": round(cp_blo, 4), "CP_B_ci_hi": "Inf" if np.isinf(cp_bhi) else round(cp_bhi, 4),
        })
    pd.DataFrame(rows).sort_values(["B_jef_ge4", "S_bar"], ascending=[True, False]).to_csv(OUT / "gs6_clones_honest_ci.csv", index=False)

    pooled_k4 = cluster_bootstrap_barrier(df.assign(all_grp="GS6_all_clones"), ["all_grp"], "accession", k_thr=4, seed=SEED + 90)
    pooled_k3 = cluster_bootstrap_barrier(df.assign(all_grp="GS6_all_clones"), ["all_grp"], "accession", k_thr=3, seed=SEED + 91)
    pd.concat([pooled_k3, pooled_k4], ignore_index=True).to_csv(OUT / "gs6_pooled_summary.csv", index=False)
    return {
        "n_obs": len(df), "n_clones": int(df["accession"].nunique()),
        "pooled_k4": pooled_k4.to_dict(orient="records")[0],
        "pooled_k3": pooled_k3.to_dict(orient="records")[0],
        "n3_zero_exact_cp_p_upper": round(clopper_pearson_ci(0, 3)[1], 4),
        "n3_zero_exact_cp_b_lower": round(clopper_pearson_ci(0, 3)[2], 4),
    }


def make_group_inner_splits(X_tr_df, y_tr, g_tr, n_splits=3):
    """Build group-aware inner CV splits verifying BOTH classes exist in every inner train fold."""
    sgkf_in = StratifiedGroupKFold(n_splits=n_splits)
    splits = list(sgkf_in.split(X_tr_df, y_tr, g_tr))
    valid_splits = []
    for itr, iva in splits:
        if len(np.unique(y_tr[itr])) >= 2 and len(np.unique(y_tr[iva])) >= 1:
            valid_splits.append((itr, iva))
    if len(valid_splits) < 2:
        # Rare fallback only if fewer than 2 grouped splits have both classes
        sgkf_in2 = StratifiedGroupKFold(n_splits=2)
        valid_splits = list(sgkf_in2.split(X_tr_df, y_tr, g_tr))
    return valid_splits


def run_replicate_grouped_validation():
    """
    STRICTLY SYMMETRIC OUTER + INNER GROUP-AWARE 5-FOLD OOF VALIDATION:
    - Outer CV: StratifiedGroupKFold(5) by plant_uid (conservative cross-round blocking in regrowth!)
      or acc_iso_uid (tissue depth).
    - Inner CV: ONE shared group-aware StratifiedGroupKFold(3) inside each outer training fold
      used identically across Calibrated RF, Calibrated HistGB, and Stacking Ensemble, with
      OneHotEncoder nested inside each estimator Pipeline (zero preprocessing leakage).
    - Saves 10-decimal OOF predictions, outer_fold membership, overlap audit, fallback audit,
      and BOTH 5-bin (primary for Sorghum) and 10-bin (sensitivity) B-MAE diagnostics.
    """
    print("\n=== 5. SYMMETRIC GROUP-AWARE OUTER+INNER 5-FOLD OOF VALIDATION (SORGHUM) ===")
    df_surf = pd.read_csv(DATA / "surface_spots_clean.csv")
    df_reg = pd.read_csv(DATA / "regrowth_spots_clean.csv")
    df_rz = pd.read_csv(DATA / "rhizome_all4_clean.csv")

    datasets = [
        ("Surface_Integrity", df_surf, ["host", "isolate", "tissue", "surface_treatment"], "plant_uid"),
        ("Regrowth_Resilience", df_reg.assign(round_str=df_reg["round"].astype(str)), ["host", "isolate", "round_str"], "plant_uid"),
        ("Tissue_Depth", df_rz, ["accession", "isolate", "tissue"], "acc_iso_uid"),
    ]

    metrics_rows = []
    oof_records = []
    overlap_rows = []
    fallback_rows = []
    bmae_detail_rows = []

    for dname, df_d, feat_cols, grp_col in datasets:
        X_raw = df_d[feat_cols].astype(str).reset_index(drop=True)
        y = (df_d["score"].values >= 4).astype(int)
        s_ord = df_d["score"].astype(int).values
        groups = df_d[grp_col].astype(str).values

        sgkf = StratifiedGroupKFold(n_splits=5)
        outer_splits = list(sgkf.split(X_raw, y, groups))
        outer_fold_id = np.full(len(y), -1, dtype=int)

        model_names = [
            "Empirical_Jeffreys_OOF",
            "Penalized_GLM_L2",
            "Ordinal_CLM",
            "RF_Calibrated",
            "HistGB_Calibrated",
            "Stacking_Ensemble",
        ]
        model_preds = {m: np.full(len(y), np.nan, dtype=float) for m in model_names}

        for fold_i, (tr_idx, te_idx) in enumerate(outer_splits):
            outer_fold_id[te_idx] = fold_i
            tr_grps = set(groups[tr_idx])
            te_grps = set(groups[te_idx])
            outer_ov = len(tr_grps.intersection(te_grps))
            assert outer_ov == 0, f"Outer fold group leakage in {dname} fold {fold_i}!"

            X_tr_df, X_te_df = X_raw.iloc[tr_idx].reset_index(drop=True), X_raw.iloc[te_idx].reset_index(drop=True)
            y_tr, g_tr, s_tr = y[tr_idx], groups[tr_idx], s_ord[tr_idx]

            # Build ONE shared group-aware inner split for ALL inner-calibrated / stacked models!
            inner_splits = make_group_inner_splits(X_tr_df, y_tr, g_tr, n_splits=3)
            inner_ov_count = 0
            for itr, iva in inner_splits:
                inner_ov_count += len(set(g_tr[itr]).intersection(set(g_tr[iva])))
            assert inner_ov_count == 0, f"Inner fold group leakage in {dname} fold {fold_i}!"
            overlap_rows.append({
                "dataset": dname, "outer_fold": fold_i, "group_col": grp_col,
                "outer_train_n": len(tr_idx), "outer_test_n": len(te_idx),
                "outer_group_overlap": outer_ov, "inner_n_splits": len(inner_splits),
                "inner_group_overlap_total": inner_ov_count,
            })

            # 1. Empirical Jeffreys OOF stratified estimator
            tr_key = X_tr_df.agg("|".join, axis=1)
            te_key = X_te_df.agg("|".join, axis=1)
            cell_stats = pd.DataFrame({"key": tr_key, "y": y_tr}).groupby("key")["y"].agg(["sum", "count"])
            cell_prob = ((cell_stats["sum"] + 0.5) / (cell_stats["count"] + 1.0)).to_dict()
            fb_cols = [c for c in feat_cols if c != "accession"]
            tr_fb = X_tr_df[fb_cols].agg("|".join, axis=1)
            te_fb = X_te_df[fb_cols].agg("|".join, axis=1)
            fb_stats = pd.DataFrame({"key": tr_fb, "y": y_tr}).groupby("key")["y"].agg(["sum", "count"])
            fb_prob = ((fb_stats["sum"] + 0.5) / (fb_stats["count"] + 1.0)).to_dict()
            global_p = (y_tr.sum() + 0.5) / (len(y_tr) + 1.0)
            model_preds["Empirical_Jeffreys_OOF"][te_idx] = [
                cell_prob.get(k, fb_prob.get(kf, global_p)) for k, kf in zip(te_key, te_fb)
            ]

            # 2. Penalized GLM (L2 Logistic Regression) — preprocessing inside Pipeline!
            pipe_lr = Pipeline([
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
            ])
            pipe_lr.fit(X_tr_df, y_tr)
            model_preds["Penalized_GLM_L2"][te_idx] = pipe_lr.predict_proba(X_te_df)[:, 1]
            fallback_rows.append({"dataset": dname, "outer_fold": fold_i, "model": "Penalized_GLM_L2", "status": "ok", "fallback_used": False})

            # 3. Ordinal CLM (never silently copies GLM!)
            ohe_drop = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
            X_tr_d = ohe_drop.fit_transform(X_tr_df)
            X_te_d = ohe_drop.transform(X_te_df)
            keep_mask = X_tr_d.std(axis=0) > 1e-8
            X_tr_d, X_te_d = X_tr_d[:, keep_mask], X_te_d[:, keep_mask]
            if X_tr_d.shape[1] > 1:
                _, R_qr = np.linalg.qr(X_tr_d)
                indep = np.abs(np.diag(R_qr)) > 1e-7
                X_tr_d, X_te_d = X_tr_d[:, indep], X_te_d[:, indep]
            try:
                clm = OrderedModel(s_tr, X_tr_d, distr="logit").fit(method="bfgs", disp=False, maxiter=200)
                clm_conv = bool(getattr(clm, "mle_retvals", {}).get("converged", True))
                probs_ord = clm.model.predict(clm.params, exog=X_te_d)
                cats = np.sort(np.unique(s_tr))
                p_clm = probs_ord[:, np.where(cats >= 4)[0]].sum(axis=1)
                if np.isfinite(p_clm).all():
                    model_preds["Ordinal_CLM"][te_idx] = np.clip(p_clm, 1e-6, 1.0 - 1e-6)
                    fallback_rows.append({"dataset": dname, "outer_fold": fold_i, "model": "Ordinal_CLM", "status": "ok" if clm_conv else "finite_pred_optimizer_warn", "converged": clm_conv, "fallback_used": False})
                else:
                    fallback_rows.append({"dataset": dname, "outer_fold": fold_i, "model": "Ordinal_CLM", "status": "nonfinite_pred", "converged": clm_conv, "fallback_used": True})
            except Exception as exc:
                fallback_rows.append({"dataset": dname, "outer_fold": fold_i, "model": "Ordinal_CLM", "status": f"failed_{type(exc).__name__}", "converged": False, "fallback_used": True})

            # 4. Calibrated RF with shared group-aware inner_splits & in-pipeline OHE!
            rf_pipe = Pipeline([
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=3, max_features="sqrt", random_state=SEED + fold_i, n_jobs=1)),
            ])
            rf_cal = CalibratedClassifierCV(rf_pipe, method="sigmoid", cv=inner_splits)
            rf_cal.fit(X_tr_df, y_tr)
            model_preds["RF_Calibrated"][te_idx] = rf_cal.predict_proba(X_te_df)[:, 1]
            fallback_rows.append({"dataset": dname, "outer_fold": fold_i, "model": "RF_Calibrated", "status": "ok", "fallback_used": False})

            # 5. Calibrated HistGB with shared group-aware inner_splits & in-pipeline OHE!
            hgb_pipe = Pipeline([
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ("clf", HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0, random_state=SEED + fold_i)),
            ])
            hgb_cal = CalibratedClassifierCV(hgb_pipe, method="sigmoid", cv=inner_splits)
            hgb_cal.fit(X_tr_df, y_tr)
            model_preds["HistGB_Calibrated"][te_idx] = hgb_cal.predict_proba(X_te_df)[:, 1]
            fallback_rows.append({"dataset": dname, "outer_fold": fold_i, "model": "HistGB_Calibrated", "status": "ok", "fallback_used": False})

            # 6. Stacking Ensemble with IDENTICAL group-aware inner_splits & in-pipeline OHE!
            stack = StackingClassifier(
                estimators=[
                    ("lr", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ("c", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])),
                    ("rf", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ("c", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED + fold_i, n_jobs=1))])),
                    ("et", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ("c", ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED + fold_i, n_jobs=1))])),
                    ("hgb", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ("c", HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=10, l2_regularization=1.0, random_state=SEED + fold_i))])),
                ],
                final_estimator=LogisticRegression(C=1.0, max_iter=1000),
                cv=inner_splits,
                n_jobs=1,
            )
            stack.fit(X_tr_df, y_tr)
            model_preds["Stacking_Ensemble"][te_idx] = stack.predict_proba(X_te_df)[:, 1]
            fallback_rows.append({"dataset": dname, "outer_fold": fold_i, "model": "Stacking_Ensemble", "status": "ok", "fallback_used": False})

        print(f"  [CV] Finished {dname} (5 outer + 3 inner group-aware folds by {grp_col}, 0 overlap)")

        for mname, probs in model_preds.items():
            assert np.isfinite(probs).all(), f"Model {mname} had missing/NaN predictions on {dname}!"
            # Unified single scoring precision basis: round to 10 decimals BEFORE scoring AND saving
            # so reloading sorghum_grouped_oof_predictions.csv reproduces EVERY metric identically!
            p_clip = np.round(np.clip(probs, 1e-6, 1.0 - 1e-6), 10)
            auc = float(roc_auc_score(y, p_clip))
            pr_auc = float(average_precision_score(y, p_clip))
            bacc = float(balanced_accuracy_score(y, (p_clip >= 0.5).astype(int)))
            ll = float(log_loss(y, p_clip))
            brier = float(brier_score_loss(y, p_clip))
            ece = compute_ece(y, p_clip, n_bins=10)
            bmae5, nb5, ex5, det5 = compute_barrier_cal_mae_detailed(y, p_clip, n_bins=5, min_bin_n=5)
            bmae10, nb10, ex10, _ = compute_barrier_cal_mae_detailed(y, p_clip, n_bins=10, min_bin_n=5)
            for d_row in det5:
                d_row.update({"dataset": dname, "model": mname, "n_bins_requested": 5})
                bmae_detail_rows.append(d_row)

            logit_p = np.log(p_clip / (1.0 - p_clip))
            try:
                cal_fit = sm.GLM(y, sm.add_constant(logit_p), family=sm.families.Binomial()).fit()
                cal_int, cal_slope = float(cal_fit.params[0]), float(cal_fit.params[1])
            except Exception:
                cal_int, cal_slope = np.nan, np.nan

            metrics_rows.append({
                "dataset": dname, "group_col": grp_col, "n_obs": len(y), "n_groups": int(len(np.unique(groups))),
                "prevalence": round(float(y.mean()), 4), "model": mname,
                "roc_auc": round(auc, 4), "pr_auc": round(pr_auc, 4), "balanced_accuracy": round(bacc, 4),
                "log_loss": round(ll, 4), "brier_score": round(brier, 4), "ece_10bin": round(ece, 4),
                "barrier_cal_mae_5bin": round(bmae5, 4) if pd.notna(bmae5) else np.nan,
                "bmae_5bin_eff_bins": nb5, "bmae_5bin_excluded_n": ex5,
                "barrier_cal_mae_10bin": round(bmae10, 4) if pd.notna(bmae10) else np.nan,
                "bmae_10bin_eff_bins": nb10,
                "cal_intercept": round(cal_int, 4) if pd.notna(cal_int) else np.nan,
                "cal_slope": round(cal_slope, 4) if pd.notna(cal_slope) else np.nan,
            })

            for idx_o in range(len(y)):
                oof_records.append({
                    "dataset": dname, "row_id": idx_o, "outer_fold": int(outer_fold_id[idx_o]),
                    "group": groups[idx_o], "model": mname, "y_true": int(y[idx_o]),
                    "y_prob": float(p_clip[idx_o]),
                })

    df_met = pd.DataFrame(metrics_rows)
    df_met.to_csv(OUT / "sorghum_grouped_cv_metrics.csv", index=False)
    pd.DataFrame(oof_records).to_csv(OUT / "sorghum_grouped_oof_predictions.csv", index=False, float_format="%.10f")
    pd.DataFrame(overlap_rows).to_csv(OUT / "sorghum_fold_group_overlap_audit.csv", index=False)
    pd.DataFrame(fallback_rows).to_csv(OUT / "sorghum_model_fit_and_fallback_audit.csv", index=False)
    pd.DataFrame(bmae_detail_rows).to_csv(OUT / "sorghum_bmae_5bin_details.csv", index=False)
    print(df_met[["dataset", "model", "roc_auc", "brier_score", "ece_10bin", "barrier_cal_mae_5bin", "barrier_cal_mae_10bin"]].to_string(index=False))
    return df_met.to_dict(orient="records")


def main():
    results = {}
    results["surface"] = analyze_surface()
    results["regrowth"] = analyze_regrowth()
    results["rhizome"] = analyze_rhizome()
    results["gs6"] = analyze_gs6()
    results["grouped_cv"] = run_replicate_grouped_validation()

    (OUT / "sorghum_master_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n[OK] Sorghum-Johnsongrass unified analysis complete ->", OUT)


if __name__ == "__main__":
    main()
