"""
Unit, Mathematical Identity, Data Lineage, and Audit Invariant Tests
for the Probabilistic Risk Barrier Framework.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
SRC_DIR = BASE / "src"
sys.path.insert(0, str(SRC_DIR))

# Support both internal workspace script name and clean public release script name
try:
    from analyze_sorghum import jeffreys_p_b, clopper_pearson_ci, firth_logistic_regression, compute_ece, is_valid_glm_gee_fit
except ImportError:
    from analyze_sorghum import jeffreys_p_b, clopper_pearson_ci, firth_logistic_regression, compute_ece, is_valid_glm_gee_fit


def test_barrier_surprisal_identity():
    p, b, p_lo, p_hi, b_lo, b_hi = jeffreys_p_b(10, 100)
    assert math.isclose(p, 10.5 / 101.0, rel_tol=1e-9)
    assert math.isclose(b, -math.log(p), rel_tol=1e-9)
    assert b_lo < b < b_hi and p_lo < p < p_hi


def test_contrast_is_negative_log_risk_ratio():
    p1, b1, *_ = jeffreys_p_b(40, 100)
    p2, b2, *_ = jeffreys_p_b(4, 100)
    assert math.isclose(b2 - b1, -math.log(p2 / p1), rel_tol=1e-9)


def test_clopper_pearson_small_n_zero_events():
    p_lo, p_hi, b_lo, b_hi = clopper_pearson_ci(0, 3)
    assert p_lo == 0.0
    assert math.isclose(p_hi, 1.0 - 0.025 ** (1.0 / 3.0), rel_tol=1e-5)
    assert b_lo < 0.40 and math.isinf(b_hi)


def test_firth_handles_complete_separation():
    x = np.array([0] * 10 + [1] * 10, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    res = firth_logistic_regression(X, x.copy())
    assert res["converged"] and np.isfinite(res["beta"]).all() and np.isfinite(res["se"]).all()
    assert res["beta"][1] > 0.0 and res["p"][1] < 0.05


def test_ece_zero_for_perfect_probabilities():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assert compute_ece(y, p) == 0.0


def test_curated_tables_and_lineage_invariants():
    data_dir = BASE / "data_clean"
    if not (data_dir / "surface_spots_clean.csv").exists():
        return
    sp = pd.read_csv(data_dir / "surface_spots_clean.csv")
    assert len(sp) == 1952
    assert set(sp["surface_treatment"].unique()) == {"Control", "Rubbed", "Tween 20"}
    assert sp["score"].isin([1, 2, 3, 4, 5]).all()

    reg = pd.read_csv(data_dir / "regrowth_spots_clean.csv")
    assert len(reg) == 1224
    assert int((reg["round"] == 1).sum()) == 900
    assert int((reg["round"] == 2).sum()) == 324
    assert reg["plant_round_uid"].nunique() == 56

    rz = pd.read_csv(data_dir / "rhizome_all4_clean.csv")
    assert len(rz) == 720
    assert set(rz["isolate"].unique()) == {"AMP20", "AMP27", "AMP77", "FSP53"}
    assert set(rz["trial"].unique()) == {1, 2, 3}
    assert len(rz[(rz["host_type"] == "Sorghum") & (rz["tissue"] == "Rhizome")]) == 0

    gcbd_p = data_dir / "gcbd_clean.csv"
    if gcbd_p.exists():
        g = pd.read_csv(gcbd_p)
        assert g["Sample_ID"].is_unique, "GCBD Sample_ID must be strictly unique!"
        assert "nd" not in set(g["Ecoregion_Name"].astype(str).str.lower())
        for req_c in ["bleaching_ordinal_5", "severe_gt10", "severe_gt30", "severe_gt50", "high_dhw"]:
            assert req_c in g.columns, f"Missing required GCBD column: {req_c}"


def test_gee_gate_rejects_numpy_false_and_nonconverged():
    """Regression check: is_valid_glm_gee_fit rejects numpy.bool_(False), nonconverged, singular, and collapsed fits without unit-dependent beta cutoffs."""
    class DummyFit:
        def __init__(self, converged, score_norm=1e-9, ctol=1e-6, params=(0.1, 0.2), cov=((0.05, 0.0), (0.0, 0.05))):
            self.converged = converged
            self.score_norm = score_norm
            self.ctol = ctol
            self.params = np.array(params, dtype=float)
            self._cov = np.array(cov, dtype=float)
            self.cov_struct = None
            self.model = None
        def cov_params(self):
            return self._cov

    ok_np_false, rsn = is_valid_glm_gee_fit(DummyFit(np.bool_(False)))
    assert not ok_np_false and rsn == "converged_flag_False", f"Failed to reject np.bool_(False): {ok_np_false}, {rsn}"
    ok_bad_score, rsn2 = is_valid_glm_gee_fit(DummyFit(np.bool_(True), score_norm=1.5, ctol=1e-6))
    assert not ok_bad_score and rsn2 == "GEE_score_not_converged"
    ok_sing, rsn3 = is_valid_glm_gee_fit(DummyFit(np.bool_(True), cov=((1.0, 1.0), (1.0, 1.0))))
    assert not ok_sing and rsn3 == "covariance_singular_or_not_positive_definite"
    # Scale-invariant: large valid beta from unit scaling passes when covariance is PD
    ok_scaled, _ = is_valid_glm_gee_fit(DummyFit(np.bool_(True), params=(0.0, 60.0), cov=((1.0, 0.0), (0.0, 100.0))))
    assert ok_scaled

    # Real statsmodels GEE regression checks if curated regrowth CSV is available
    reg_p = BASE / "data_clean" / "regrowth_spots_clean.csv"
    if reg_p.exists():
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        df_r = pd.read_csv(reg_p)
        df_r["severe"] = (df_r["score"] >= 4).astype(int)
        df_r["round_f"] = df_r["round"].astype(str)
        g_unconv = smf.gee(
            "severe ~ C(host, Treatment('SH1152')) * C(round_f, Treatment('1')) + C(isolate, Treatment('AMP27'))",
            groups="plant_round_uid", data=df_r,
            family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence(),
        ).fit(maxiter=1, start_params=np.zeros(10))
        ok_real, rsn_real = is_valid_glm_gee_fit(g_unconv)
        assert not ok_real, f"Non-converged maxiter=1 GEE unexpectedly passed gate: {rsn_real}"
        # Real Exchangeable GEE on primary regrowth (singular / logit-collapsed on statsmodels 0.14.6)
        g_exch = smf.gee(
            "severe ~ C(host, Treatment('SH1152')) * C(round_f, Treatment('1')) + C(isolate, Treatment('AMP27'))",
            groups="plant_round_uid", data=df_r,
            family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        if np.max(np.abs(g_exch.params)) > 100.0:
            ok_exch, rsn_exch = is_valid_glm_gee_fit(g_exch)
            assert not ok_exch, f"Collapsed Exchangeable GEE unexpectedly passed gate: {rsn_exch}"


def test_outputs_quality_and_zero_leakage():
    s_dir = BASE / "outputs" / "sorghum"
    g_dir = BASE / "outputs" / "gcbd"
    # Verify obsolete legacy regrowth parameter CSVs are absent!
    for obsolete in ["regrowth_model_params_full_spot.csv", "regrowth_model_params_plant1to5_paired.csv"]:
        assert not (s_dir / obsolete).exists(), f"Obsolete legacy CSV leaked into outputs/sorghum: {obsolete}"
    if (s_dir / "sorghum_fold_group_overlap_audit.csv").exists():
        ov_s = pd.read_csv(s_dir / "sorghum_fold_group_overlap_audit.csv")
        assert int(ov_s["outer_group_overlap"].sum()) == 0
        assert int(ov_s["inner_group_overlap_total"].sum()) == 0
    if (s_dir / "sorghum_grouped_cv_metrics.csv").exists() and (s_dir / "sorghum_grouped_oof_predictions.csv").exists():
        from sklearn.metrics import roc_auc_score, average_precision_score
        m_df = pd.read_csv(s_dir / "sorghum_grouped_cv_metrics.csv")
        o_df = pd.read_csv(s_dir / "sorghum_grouped_oof_predictions.csv")
        for _, row in m_df.iterrows():
            sub = o_df[(o_df["dataset"] == row["dataset"]) & (o_df["model"] == row["model"])]
            assert abs(round(roc_auc_score(sub["y_true"], sub["y_prob"]), 4) - float(row["roc_auc"])) <= 1e-4
            assert abs(round(average_precision_score(sub["y_true"], sub["y_prob"]), 4) - float(row["pr_auc"])) <= 1e-4
    if (s_dir / "surface_host_tissue_treatment_k4.csv").exists():
        sh = pd.read_csv(s_dir / "surface_host_tissue_treatment_k4.csv")
        z = sh[sh["k_severe"] == 0]
        assert z["B_ci_lo"].isna().all(), "Zero-event cells must not report fake [B, B] bootstrap CIs!"
    if (s_dir / "sorghum_master_results.json").exists():
        sm_res = json.loads((s_dir / "sorghum_master_results.json").read_text(encoding="utf-8"))
        for k, v in sm_res["regrowth"].items():
            assert v.get("host_x_round_GEE_Wald_chi2") is not None, f"Missing GEE Wald chi2 in {k}!"
            assert v["host_x_round_GEE_Wald_chi2"] < 1e5, f"Exploded GEE chi2 in {k}!"
        for p_csv in s_dir.glob("regrowth_model_params_*.csv"):
            df_p = pd.read_csv(p_csv)
            assert df_p["GEE_beta"].abs().max() < 50.0, f"Exploded GEE beta in {p_csv.name}!"
    if (g_dir / "gcbd_fold_group_overlap_audit.csv").exists():
        ov_g = pd.read_csv(g_dir / "gcbd_fold_group_overlap_audit.csv")
        assert int(ov_g["outer_group_overlap"].sum()) == 0
        assert int(ov_g["inner_group_overlap"].sum()) == 0
    if (g_dir / "gcbd_climsst_input_qc_audit.json").exists():
        qc = json.loads((g_dir / "gcbd_climsst_input_qc_audit.json").read_text(encoding="utf-8"))
        assert qc["primary_n_numeric"] == 14 and qc["primary_n_encoded_features"] == 17
        assert "ClimSST" not in qc["primary_numeric_predictors"]
    if (BASE / "outputs" / "tables" / "Table1_Complete_Barrier_Estimates.csv").exists():
        t1 = pd.read_csv(BASE / "outputs" / "tables" / "Table1_Complete_Barrier_Estimates.csv")
        assert pd.api.types.is_numeric_dtype(t1["Mean_S_bar"]), "Mean_S_bar must be numeric!"
        assert "B_k nats (95% CI)" in t1.columns


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  [PASS] {name}")
    print("[OK] All mathematical, lineage, leakage, and output invariant tests passed.")
