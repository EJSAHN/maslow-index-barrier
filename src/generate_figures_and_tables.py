"""
Unified Publication-Grade Figure, Main Table, and Supplementary Data S1 Generator (v2.0.2).

Reads exclusively from outputs/sorghum/ and outputs/gcbd/ (single source of truth).
Generates:
  - 7 Main Figures (300 DPI PNG + vector PDF, native 1:1 6.4 in print width, >= 6.8 pt regular labels,
    DejaVu Sans, pdf.fonttype=42, Okabe-Ito colorblind-safe palette)
  - 3 Supplementary Figures (300 DPI PNG + vector PDF, native 1:1 6.4 in print width)
  - Main Tables 1, 2, 3 (CSV with true numeric types, Severe count (m), and exact B_k / 2015-2019 labels)
  - Supplementary_Data_S1.xlsx (complete 31-sheet workbook with numeric cells)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment

BASE = Path(__file__).resolve().parents[1]
S_DIR = BASE / "outputs" / "sorghum"
G_DIR = BASE / "outputs" / "gcbd"
FIG_MAIN = BASE / "outputs" / "figures_main"
FIG_SUPP = BASE / "outputs" / "figures_supp"
TAB_DIR = BASE / "outputs" / "tables"
for d in [FIG_MAIN, FIG_SUPP, TAB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_DARK = "#222222"
C_GRAY = "#666666"

# Native 1:1 print typography (target column width = 6.40 in -> scale factor ~ 1.00x)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save_pub_fig(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"  [FIG] Saved {stem}.png & .pdf")


def panel_label(ax, label: str, x: float = -0.14, y: float = 1.04):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left", color=C_DARK)


def calibration_bins(y_true, y_prob, n_bins=5):
    qs = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) < 3:
        qs = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, ns = [], [], []
    for i in range(len(qs) - 1):
        m = (y_prob >= qs[i]) & (y_prob <= qs[i + 1] if i == len(qs) - 2 else y_prob < qs[i + 1])
        if m.sum() >= 5:
            xs.append(float(y_prob[m].mean()))
            ys.append(float(y_true[m].mean()))
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def make_fig1():
    surf = pd.read_csv(S_DIR / "surface_tissue_treatment_thresholds.csv")
    surf4 = surf[surf["threshold_k"] == 4].copy()
    reg = pd.read_csv(S_DIR / "regrowth_host_round_thresholds.csv")
    reg4 = reg[reg["threshold_k"] == 4].copy()
    rz = pd.read_csv(S_DIR / "rhizome_hosttype_tissue_thresholds_3vs4iso.csv")
    rz4 = rz[(rz["threshold_k"] == 4) & (rz["scope"] == "Complete_4isolates_n720")].copy()
    gs6_p = pd.read_csv(S_DIR / "gs6_pooled_summary.csv")
    gs6_4 = gs6_p[gs6_p["threshold_k"] == 4].iloc[0]
    unit = pd.read_csv(S_DIR / "surface_unit_of_observation_sensitivity.csv")

    items = []
    for tis, tr, lbl in [
        ("blade", "Rubbed", "Blade: Rubbed"),
        ("blade", "Tween 20", "Blade: Tween 20"),
        ("blade", "Control", "Blade: Control (post-cutback)"),
        ("midrib", "Rubbed", "Midrib: Rubbed"),
        ("midrib", "Tween 20", "Midrib: Tween 20"),
        ("midrib", "Control", "Midrib: Control"),
    ]:
        r = surf4[(surf4["tissue"] == tis) & (surf4["surface_treatment"] == tr)].iloc[0]
        items.append(("Surface", lbl, r["B_jef"], r["B_ci_lo"], r["B_ci_hi"], C_BLUE))

    for h, rnd, lbl in [
        ("PI609251", 1, "PI609251 (Round 1)"), ("PI609251", 2, "PI609251 (Round 2)"),
        ("BTx623", 1, "BTx623 (Round 1)"), ("BTx623", 2, "BTx623 (Round 2)"),
        ("TAM428", 1, "TAM428 (Round 1)"), ("TAM428", 2, "TAM428 (Round 2)"),
        ("SH1152", 1, "SH1152 (Round 1)"), ("SH1152", 2, "SH1152 (Round 2)"),
    ]:
        r = reg4[(reg4["host"] == h) & (reg4["round"] == rnd)].iloc[0]
        items.append(("Regrowth", lbl, r["B_jef"], r["B_ci_lo"], r["B_ci_hi"], C_ORANGE))

    for ht, tis, lbl in [
        ("Sorghum", "Leaf", "Sorghum: Leaf"),
        ("Johnsongrass", "Leaf", "Johnsongrass: Leaf"),
        ("Johnsongrass", "Rhizome", "Johnsongrass: Rhizome"),
    ]:
        r = rz4[(rz4["host_type"] == ht) & (rz4["tissue"] == tis)].iloc[0]
        items.append(("Organ", lbl, r["B_jef"], r["B_ci_lo"], r["B_ci_hi"], C_GREEN))

    items.append(("Mature", "Mature GS6 pooled (S ≥ 4)", gs6_4["B_jef"], gs6_4["B_ci_lo"], gs6_4["B_ci_hi"], C_PURPLE))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.45, 7.2), gridspec_kw={"height_ratios": [1.55, 1.0]})
    y = np.arange(len(items))
    b_base = surf4[(surf4["tissue"] == "blade") & (surf4["surface_treatment"] == "Control")]["B_jef"].iloc[0]
    ax1.axvline(b_base, color=C_GRAY, linestyle="--", linewidth=1.0, alpha=0.8)

    for i, (_, lbl, bval, lo, hi, col) in enumerate(items):
        ax1.errorbar(bval, i, xerr=[[max(0, bval - lo)], [max(0, hi - bval)]],
                     fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=2.8, markersize=5.4)

    for sep in [5.5, 13.5, 16.5]:
        ax1.axhline(sep, color="#DDDDDD", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([it[1] for it in items], fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Probabilistic risk barrier, $B_4 = -\ln(\hat{P}_{S \geq 4})$ (nats, 95% cluster CI)")
    ax1.set_title("Multi-layer barrier landscape (3,650 unique ratings)")
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=6, label=r"Surface integrity ($\it{n}$ = 1,952 spots)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markersize=6, label=r"Regrowth ($\it{n}$ = 1,224; 324 shared)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markersize=6, label=r"Organ depth, 4 isolates ($\it{n}$ = 720)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_PURPLE, markersize=6, label=r"Mature GS6 (26 clones, $\it{n}$ = 78)"),
        Line2D([0], [0], color=C_GRAY, linestyle="--", linewidth=1.0, label=rf"Blade Control ($B_4$ = {b_base:.2f})"),
    ]
    ax1.set_xlim(-0.1, 5.25)
    ax1.legend(handles=handles, loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    panel_label(ax1, "(A)", x=-0.32, y=1.02)

    unit["label"] = unit["tissue"].str.capitalize() + "\n" + unit["surface_treatment"]
    x = np.arange(len(unit))
    w = 0.36
    ax2.bar(x - w / 2, unit["spot_P"], width=w, color=C_BLUE, label=r"Individual spot ratings ($\it{n}$ = 1,952)")
    ax2.bar(x + w / 2, unit["plant_mean_corr_P"], width=w, color=C_SKY, edgecolor=C_BLUE, linewidth=0.8, label=r"Thresholded plant means ($\it{n}$ = 648)")
    for i, row in unit.iterrows():
        diff_pp = (row["plant_mean_corr_P"] - row["spot_P"]) * 100
        y_top = max(row["spot_P"], row["plant_mean_corr_P"]) + 0.025
        ax2.text(i, y_top, f"{diff_pp:+.1f} pp".replace("-", "\u2212"), ha="center", va="bottom", fontsize=7.5, color=C_ORANGE, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(unit["label"], fontsize=7.5)
    ax2.set_ylim(0, 0.86)
    ax2.set_ylabel(r"Estimated $\hat{P}(S \geq 4)$")
    ax2.set_title("Unit-of-observation bias: averaging spots before thresholding")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    panel_label(ax2, "(B)", x=-0.14, y=1.03)

    fig.tight_layout(h_pad=1.6)
    save_pub_fig(fig, FIG_MAIN, "Fig1_Unified_Landscape_and_UnitAudit")


def make_fig2():
    surf = pd.read_csv(S_DIR / "surface_tissue_treatment_thresholds.csv")
    s4 = surf[surf["threshold_k"] == 4].copy()
    sm_res = json.loads((S_DIR / "sorghum_master_results.json").read_text(encoding="utf-8"))["surface"]

    tr_order = ["Control", "Tween 20", "Rubbed"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.45, 3.65))
    x = np.arange(len(tr_order))
    w = 0.34

    for tis, offset, col, lbl in [("blade", -w / 2, C_ORANGE, "Leaf blade"), ("midrib", w / 2, C_BLUE, "Midrib")]:
        sub = s4[s4["tissue"] == tis].set_index("surface_treatment").loc[tr_order]
        p_vals = sub["P_jef"].values
        p_err = [np.maximum(0, p_vals - sub["P_ci_lo"].values), np.maximum(0, sub["P_ci_hi"].values - p_vals)]
        ax1.bar(x + offset, p_vals, width=w, color=col, alpha=0.88, label=lbl, yerr=p_err, capsize=3, error_kw={"elinewidth": 1.1, "ecolor": C_DARK})
        b_vals = sub["B_jef"].values
        b_err = [np.maximum(0, b_vals - sub["B_ci_lo"].values), np.maximum(0, sub["B_ci_hi"].values - b_vals)]
        ax2.bar(x + offset, b_vals, width=w, color=col, alpha=0.88, label=lbl, yerr=b_err, capsize=3, error_kw={"elinewidth": 1.1, "ecolor": C_DARK})
        for xi, pv, bv, phi, bhi in zip(x + offset, p_vals, b_vals, sub["P_ci_hi"].values, sub["B_ci_hi"].values):
            ax1.text(xi, phi + 0.025, f"{pv:.2f}", ha="center", va="bottom", fontsize=7.5, color=C_DARK)
            ax2.text(xi, bhi + 0.08, f"{bv:.2f}", ha="center", va="bottom", fontsize=7.5, color=C_DARK)

    ax1.set_xticks(x); ax1.set_xticklabels(tr_order, fontsize=7.8); ax1.set_ylim(0, 0.94)
    ax1.set_ylabel(r"Severe-infection prob., $\hat{P}(S \geq 4)$")
    ax1.set_title("Severe-infection probability", fontsize=8.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.55); ax1.legend(loc="upper left", fontsize=7.4)
    panel_label(ax1, "(A)", x=-0.20, y=1.03)

    ax2.set_xticks(x); ax2.set_xticklabels(tr_order, fontsize=7.8); ax2.set_ylim(0, 3.60)
    ax2.set_ylabel(r"Risk barrier, $B_4 = -\ln(\hat{P})$ (nats)")
    ax2.set_title("Risk barrier (95% cluster CI)", fontsize=8.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    b_rub = sm_res["contrasts_k4"]["blade_Rubbed_vs_Control"]
    m_rub = sm_res["contrasts_k4"]["midrib_Rubbed_vs_Control"]
    p_int = sm_res["tissue_x_treatment_GLM_cluster_Wald_p"]
    note_txt = (
        f"Blade Rubbed: $\\Delta B = {b_rub['Delta_B']:+.2f}$ ({b_rub['Delta_B_ci_lo']:.2f}, {b_rub['Delta_B_ci_hi']:.2f})\n"
        f"Midrib Rubbed: $\\Delta B = {m_rub['Delta_B']:+.2f}$ ({m_rub['Delta_B_ci_lo']:.2f}, {m_rub['Delta_B_ci_hi']:.2f})\n"
        f"Tissue $\\times$ Treat. Wald $\\it{{p}} = {p_int:.3f}$"
    ).replace("-", "\u2212")
    ax2.text(0.04, 0.96, note_txt, transform=ax2.transAxes, fontsize=7.1, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8F9FA", edgecolor="#CCCCCC"))
    panel_label(ax2, "(B)", x=-0.18, y=1.03)

    fig.tight_layout(w_pad=1.4)
    save_pub_fig(fig, FIG_MAIN, "Fig2_Surface_Integrity_Harmonized")


def make_fig3():
    reg = pd.read_csv(S_DIR / "regrowth_host_round_thresholds.csv")
    r4 = reg[reg["threshold_k"] == 4].copy()
    dlt = pd.read_csv(S_DIR / "regrowth_deltaB_sensitivity.csv")
    sm_reg = json.loads((S_DIR / "sorghum_master_results.json").read_text(encoding="utf-8"))["regrowth"]

    hosts = ["PI609251", "BTx623", "SH1152", "TAM428"]
    h_labels = ["PI609251\n(Annual)", "BTx623\n(Annual)", "SH1152\n(Perennial)", "TAM428\n(Annual)"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.45, 6.4))
    x = np.arange(len(hosts))
    w = 0.34

    for rnd, off, col, lbl in [
        (1, -w / 2, C_SKY, r"Round 1 (Pre-cutback segments, $\it{n}$ = 900)"),
        (2, w / 2, C_ORANGE, r"Round 2 (Post-cutback spots, $\it{n}$ = 324)"),
    ]:
        sub = r4[r4["round"] == rnd].set_index("host").loc[hosts]
        bv = sub["B_jef"].values
        berr = [np.maximum(0, bv - sub["B_ci_lo"].values), np.maximum(0, sub["B_ci_hi"].values - bv)]
        ax1.bar(x + off, bv, width=w, color=col, alpha=0.9, label=lbl, yerr=berr, capsize=3.5, error_kw={"elinewidth": 1.2, "ecolor": C_DARK})
        for xi, val, hi in zip(x + off, bv, sub["B_ci_hi"].values):
            ax1.text(xi, hi + 0.1, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, color=C_DARK)

    ax1.set_xticks(x); ax1.set_xticklabels(h_labels, fontsize=7.8); ax1.set_ylim(0, 4.95)
    ax1.set_ylabel(r"Risk barrier, $B_4$ (nats, 95% cluster CI)")
    ax1.set_title("Barrier height before and after cutback regrowth")
    ax1.grid(axis="y", linestyle=":", alpha=0.55); ax1.legend(loc="upper right", fontsize=7.4)
    panel_label(ax1, "(A)", x=-0.12, y=1.03)

    specs = [
        ("primary_round_specific_n1224", r"Primary: round-specific labels ($\it{n}$ = 1,224)", C_BLUE, -0.24, "o"),
        ("sens_nominal_linked_n1224", r"Sens.: nominal linked IDs ($\it{n}$ = 1,224)", C_SKY, -0.08, "D"),
        ("sens_plant1to5_round_specific_n1080", r"Sens.: Plants 1–5 round-specific ($\it{n}$ = 1,080)", C_GREEN, 0.08, "s"),
        ("sens_r2_plant_mean_n1008", r"Sens.: Round 2 plant means ($\it{n}$ = 1,008)", C_PURPLE, 0.24, "^"),
    ]
    ax2.axhline(0.0, color=C_GRAY, linestyle="--", linewidth=1.0)
    for sp_key, sp_lbl, col, off, mk in specs:
        sub = dlt[dlt["subset"] == sp_key].set_index("host").loc[hosts]
        db = sub["Delta_B"].values
        err_lo = np.maximum(0, db - sub["Delta_B_ci_lo"].values)
        err_hi = np.maximum(0, sub["Delta_B_ci_hi"].values - db)
        ax2.errorbar(x + off, db, yerr=[err_lo, err_hi], fmt=mk, color=col, ecolor=col,
                     capsize=2.8, elinewidth=1.3, markersize=5.2, label=sp_lbl)

    ax2.set_xticks(x); ax2.set_xticklabels(h_labels, fontsize=7.8)
    ax2.set_ylabel(r"Regrowth shift, $\Delta B_{\mathrm{regrowth}} = B_{\mathrm{R2}} - B_{\mathrm{R1}}$ (nats)")
    ax2.set_title("Sensitivity across clustering and aggregation specifications")
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    p_pr = sm_reg["primary_round_specific"]["host_x_round_GLM_cluster_Wald_p"]
    p_lk = sm_reg["sens_nominal_linked"]["host_x_round_GLM_cluster_Wald_p"]
    def _sci(p):
        m, e = f"{p:.2e}".split("e")
        return f"{m} \\times 10^{{{int(e)}}}"
    ax2.text(0.02, 0.96, f"Host $\\times$ Round (cluster GLM Wald):\nRound-specific: $\\it{{p}} = {_sci(p_pr)}$\nNominal linked: $\\it{{p}} = {_sci(p_lk)}$",
             transform=ax2.transAxes, fontsize=7.3, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8F9FA", edgecolor="#CCCCCC"))
    panel_label(ax2, "(B)", x=-0.12, y=1.03)

    fig.tight_layout(h_pad=1.6)
    save_pub_fig(fig, FIG_MAIN, "Fig3_Regrowth_Barrier_Shifts_Sensitivity")


def make_fig4():
    rz_acc = pd.read_csv(S_DIR / "rhizome_by_accession_genotype_matched.csv")
    reg_dlt = pd.read_csv(S_DIR / "regrowth_deltaB_sensitivity.csv")
    reg_pr = reg_dlt[reg_dlt["subset"] == "primary_round_specific_n1224"].set_index("host")
    sm_rz = json.loads((S_DIR / "sorghum_master_results.json").read_text(encoding="utf-8"))["rhizome"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.45, 7.1), gridspec_kw={"height_ratios": [1.55, 1.0]})

    jg = rz_acc[rz_acc["host_type"] == "Johnsongrass"].sort_values("Delta_B_organ_rhiz_minus_leaf", ascending=True)
    sg = rz_acc[rz_acc["host_type"] == "Sorghum"].sort_values("accession")
    comb = pd.concat([sg, jg], ignore_index=True)

    y_idx = np.arange(len(comb))
    for i, row in comb.iterrows():
        ax1.errorbar(row["leaf_B_jef"], i - 0.16,
                     xerr=[[max(0, row["leaf_B_jef"] - row["leaf_B_ci_lo"])], [max(0, row["leaf_B_ci_hi"] - row["leaf_B_jef"])]],
                     fmt="o", color=C_ORANGE, ecolor=C_ORANGE, capsize=2.6, markersize=5.2, elinewidth=1.2)
        if pd.notna(row["rhiz_B_jef"]):
            ax1.errorbar(row["rhiz_B_jef"], i + 0.16,
                         xerr=[[max(0, row["rhiz_B_jef"] - row["rhiz_B_ci_lo"])], [max(0, row["rhiz_B_ci_hi"] - row["rhiz_B_jef"])]],
                         fmt="s", color=C_GREEN, ecolor=C_GREEN, capsize=2.6, markersize=5.2, elinewidth=1.2)
        else:
            ax1.text(0.15, i + 0.16, "Rhizome absent (NA)", va="center", ha="left", fontsize=7.4, style="italic", color=C_GRAY)

    ax1.axhline(1.5, color="#CCCCCC", linestyle="--", linewidth=0.9)
    ax1.set_yticks(y_idx)
    ylabels = [f"{r['accession']}*" if r["accession"] in {"SH1152", "BTx623"} else r["accession"] for _, r in comb.iterrows()]
    ax1.set_yticklabels(ylabels, fontsize=7.8)
    ax1.set_xlabel(r"Probabilistic risk barrier, $B_4$ (nats, 95% Jeffreys credible CI; 4 isolates)")
    acc_boot = sm_rz["contrasts"]["Complete_4isolates_n648jg"]["Delta_B_acc_iso_boot"]
    ax1.set_title(
        f"Accession-level leaf vs. rhizome barriers (4 isolates, $\\it{{n}}$ = 720)\n"
        f"Johnsongrass $\\Delta B_{{\\mathrm{{organ}}}}$ = {acc_boot['Delta_B']:+.2f} "
        f"({acc_boot['Delta_B_ci_lo']:+.2f}, {acc_boot['Delta_B_ci_hi']:+.2f}); "
        f"trial-adj. Firth $\\it{{p}}$ = {sm_rz['firth_trial_adj_rhizome_p']:.4f}",
        fontsize=8.3,
    )
    ax1.set_xlim(-0.1, 11.8)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    h1 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markersize=6, label="Leaf blade"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_GREEN, markersize=6, label="Rhizome (perennial only)"),
    ]
    ax1.legend(handles=h1, loc="lower right", frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=7.4)
    panel_label(ax1, "(A)", x=-0.16, y=1.03)

    g_order = ["PI609251", "BTx623", "TAM428", "SH1152"]
    y2 = np.arange(len(g_order))
    sh_org = rz_acc[rz_acc["accession"] == "SH1152"].iloc[0]

    for i, h in enumerate(g_order):
        r = reg_pr.loc[h]
        col = C_GREEN if h == "SH1152" else C_BLUE
        ax2.errorbar(r["Delta_B"], i - 0.14,
                     xerr=[[max(0, r["Delta_B"] - r["Delta_B_ci_lo"])], [max(0, r["Delta_B_ci_hi"] - r["Delta_B"])]],
                     fmt="o", color=col, ecolor=col, capsize=3.5, markersize=6.2, elinewidth=1.6)
        if h == "SH1152":
            ax2.errorbar(sh_org["Delta_B_organ_rhiz_minus_leaf"], i + 0.18, fmt="D", color=C_PURPLE, markersize=6.2)
            ax2.text(sh_org["Delta_B_organ_rhiz_minus_leaf"] + 0.14, i + 0.18,
                     f"SH1152 $\\Delta B_{{\\mathrm{{organ}}}}$ = {sh_org['Delta_B_organ_rhiz_minus_leaf']:+.2f} (9-acc. pooled = {acc_boot['Delta_B']:+.2f})",
                     va="center", ha="left", fontsize=7.3, color=C_PURPLE)
        else:
            ax2.text(0.10, i + 0.18, "Organ contrast: Undefined (annual; no rhizome)", va="center", ha="left", fontsize=7.4, style="italic", color=C_GRAY)

    ax2.axvline(0.0, color=C_GRAY, linestyle="--", linewidth=1.0)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(["PI609251\n(Annual)", "BTx623*\n(Annual)", "TAM428\n(Annual)", "SH1152*\n(Perennial)"], fontsize=7.8)
    ax2.set_xlim(-3.8, 3.8); ax2.set_ylim(-0.6, 4.35)
    ax2.set_xlabel(r"Barrier contrast, $\Delta B$ (nats, 95% cluster-bootstrap CI)")
    ax2.set_title("Genotype-matched regrowth vs. organ contrasts (missing organs kept NA)")
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    h2 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=6, label=r"Annual $\Delta B_{\mathrm{regrowth}}$"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markersize=6, label=r"Perennial SH1152 $\Delta B_{\mathrm{regrowth}}$"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_PURPLE, markersize=6, label=r"Measured $\Delta B_{\mathrm{organ}}$ (SH1152)"),
    ]
    ax2.legend(handles=h2, loc="upper center", ncol=2, fontsize=7.2, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    panel_label(ax2, "(B)", x=-0.16, y=1.03)

    fig.tight_layout(h_pad=1.6)
    save_pub_fig(fig, FIG_MAIN, "Fig4_OrganDepth_and_GenotypeMatched_Contrasts")


def make_fig5():
    oof = pd.read_csv(S_DIR / "sorghum_grouped_oof_predictions.csv")
    met = pd.read_csv(S_DIR / "sorghum_grouped_cv_metrics.csv")

    ds_cfg = [
        ("Surface_Integrity", "(A) Surface integrity (plant-grouped CV)"),
        ("Regrowth_Resilience", "(B) Regrowth (nominal plant-grouped CV)"),
        ("Tissue_Depth", "(C) Tissue depth (acc-isolate grouped CV)"),
    ]
    models_plot = [
        ("Empirical_Jeffreys_OOF", "Empirical Jeffreys (OOF)", C_GRAY, "o", "--"),
        ("Penalized_GLM_L2", "Penalized GLM (L2)", C_BLUE, "s", "-"),
        ("Ordinal_CLM", "Ordinal CLM", C_SKY, "^", "-."),
        ("RF_Calibrated", "Calibrated RF", C_GREEN, "D", "-"),
        ("HistGB_Calibrated", "Calibrated HistGB", C_ORANGE, "v", "-"),
        ("Stacking_Ensemble", "Stacking Ensemble", C_PURPLE, "P", "-"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(6.45, 5.95))
    ax_list = [axes[0, 0], axes[0, 1], axes[1, 0]]
    ax_leg = axes[1, 1]
    ax_leg.axis("off")

    for ax, (dkey, title) in zip(ax_list, ds_cfg):
        sub_o = oof[oof["dataset"] == dkey]
        ax.plot([0, 1], [0, 1], "k:", linewidth=1.0)
        for mkey, mlbl, col, mk, ls in models_plot:
            mo = sub_o[sub_o["model"] == mkey]
            xs, ys, _ = calibration_bins(mo["y_true"].values, mo["y_prob"].values, n_bins=5)
            ax.plot(xs, ys, marker=mk, linestyle=ls, color=col, linewidth=1.4, markersize=4.8)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Mean OOF predicted probability", fontsize=7.8)
        ax.set_ylabel(r"Observed fraction ($S \geq 4$)", fontsize=7.8)
        ax.set_title(title, fontsize=8.3, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)

    leg_handles = [Line2D([0], [0], color="black", linestyle=":", linewidth=1.1, label="Perfect calibration")]
    for _, mlbl, col, mk, ls in models_plot:
        leg_handles.append(Line2D([0], [0], color=col, marker=mk, linestyle=ls, linewidth=1.4, markersize=5.0, label=mlbl))
    ax_leg.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.0, 1.02), fontsize=7.4, frameon=True, facecolor="white", edgecolor="#E0E0E0")

    lines = ["OOF ROC-AUC (Br)     (A)          (B)          (C)"]
    for mkey, mlbl, _, _, _ in models_plot:
        sA = met[(met["dataset"] == "Surface_Integrity") & (met["model"] == mkey)].iloc[0]
        sB = met[(met["dataset"] == "Regrowth_Resilience") & (met["model"] == mkey)].iloc[0]
        sC = met[(met["dataset"] == "Tissue_Depth") & (met["model"] == mkey)].iloc[0]
        short = mlbl.replace("Empirical Jeffreys (OOF)", "Jeffreys").replace("Penalized GLM (L2)", "GLM (L2)").replace("Ordinal CLM", "CLM").replace("Calibrated ", "Cal. ").replace("Stacking Ensemble", "Stacking")
        lines.append(f"{short:11s}  {sA['roc_auc']:.2f} ({sA['brier_score']:.3f})  {sB['roc_auc']:.2f} ({sB['brier_score']:.3f})  {sC['roc_auc']:.2f} ({sC['brier_score']:.3f})")
    ax_leg.text(0.0, 0.02, "\n".join(lines), transform=ax_leg.transAxes, fontsize=6.8, family="DejaVu Sans Mono",
                va="bottom", ha="left", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CCCCCC"))

    fig.tight_layout(w_pad=1.5, h_pad=1.5)
    save_pub_fig(fig, FIG_MAIN, "Fig5_Sorghum_Grouped_OOF_Calibration")


def make_fig6():
    gmet = pd.read_csv(G_DIR / "gcbd_benchmark_metrics.csv")
    goof = pd.read_csv(G_DIR / "gcbd_spatial_oof_predictions.csv")
    goc = pd.read_csv(G_DIR / "gcbd_ocean_and_paired_barriers.csv")
    n_gcbd = len(goof)
    n_eco = goof["Ecoregion_Name"].nunique()

    fig = plt.figure(figsize=(6.40, 8.05))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.14, 1.0], width_ratios=[1.06, 1.0], hspace=0.38, wspace=0.38)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    m_order = [
        ("Parametric_Binomial_GLM", "Binomial GLM"),
        ("Ordinal_CLM_ProportionalOdds", "Ordinal CLM"),
        ("Native_Continuous_RF_to_TailProb", "Native Cont. RF"),
        ("Native_Continuous_HGBR_to_TailProb", "Native Cont. HGBR"),
        ("Calibrated_ExtraTrees", "Calibrated ET"),
        ("Calibrated_RandomForest", "Calibrated RF"),
        ("Calibrated_HistGradientBoosting", "Calibrated HistGB"),
        ("Stacking_Ensemble", "Stacking Ensemble"),
    ]
    sp = gmet[gmet["protocol"] == "Spatial_5Fold_EcoregionGrouped"].set_index("model")
    tp = gmet[gmet["protocol"] == "Temporal_Holdout_2015to2019"].set_index("model")
    y = np.arange(len(m_order))
    h = 0.36
    ax1.barh(y - h / 2, [sp.loc[m, "roc_auc"] for m, _ in m_order], height=h, color=C_BLUE, alpha=0.9, label=f"Spatial CV ({n_eco} eco.)")
    ax1.barh(y + h / 2, [tp.loc[m, "roc_auc"] for m, _ in m_order], height=h, color=C_ORANGE, alpha=0.9, label="Temporal (2015–2019)")
    for i, (m, _) in enumerate(m_order):
        v1, v2 = sp.loc[m, "roc_auc"], tp.loc[m, "roc_auc"]
        ax1.text(v1 + 0.005, i - h / 2, f"{v1:.3f}", va="center", fontsize=7.0, color=C_DARK)
        ax1.text(v2 + 0.005, i + h / 2, f"{v2:.3f}", va="center", fontsize=7.0, color=C_DARK)
    ax1.set_yticks(y); ax1.set_yticklabels([lbl for _, lbl in m_order], fontsize=7.4)
    ax1.set_xlim(0.55, 0.96); ax1.set_ylim(-0.65, len(m_order) + 0.80)
    ax1.set_xlabel("OOF ROC-AUC (>30% bleaching)", fontsize=7.8)
    ax1.set_title(rf"GCBD benchmark ($\it{{n}}$ = {n_gcbd:,})", fontsize=8.4)
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", ncol=1, fontsize=7.1, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    panel_label(ax1, "(A)", x=-0.38, y=1.03)

    cal_models = [
        ("Parametric_Binomial_GLM", "GLM", C_GRAY, "o", "--"),
        ("Ordinal_CLM_ProportionalOdds", "CLM", C_SKY, "^", "-."),
        ("Native_Continuous_HGBR_to_TailProb", "Cont. HGBR", C_YELLOW, "s", ":"),
        ("Calibrated_ExtraTrees", "Cal. ET", C_GREEN, "D", "-"),
        ("Calibrated_HistGradientBoosting", "Cal. HistGB", C_ORANGE, "v", "-"),
        ("Stacking_Ensemble", "Stacking", C_PURPLE, "P", "-"),
    ]
    ax2.plot([0, 1], [0, 1], "k:", linewidth=1.0, label="Ideal calibration")
    y_true = goof["y_true_gt30"].values
    for mk_col, mlbl, col, mk, ls in cal_models:
        yp = goof[f"p_{mk_col}"].values
        xs, ys, _ = calibration_bins(y_true, yp, n_bins=10)
        br = sp.loc[mk_col, "brier_score"]
        bmae = sp.loc[mk_col, "barrier_cal_mae_10bin"]
        ax2.plot(xs, ys, marker=mk, linestyle=ls, color=col, linewidth=1.4, markersize=4.5,
                 label=f"{mlbl} ({br:.3f}, {bmae:.2f})")
    ax2.set_xlim(-0.02, 0.65); ax2.set_ylim(-0.02, 1.09)
    ax2.set_xlabel("Predicted severe prob.", fontsize=7.8)
    ax2.set_ylabel("Observed fraction (>30%)", fontsize=7.8)
    ax2.set_title(f"Spatial OOF calibration ({n_eco} eco.)", fontsize=8.4)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.0, title="Model (Br, B-MAE)", title_fontsize=7.1,
               labelspacing=0.26, borderpad=0.30, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    panel_label(ax2, "(B)", x=-0.22, y=1.03)

    ew_scope = [s for s in goc["scope"] if s.startswith("Repeated_Sites_EqualWeighted")][0]
    sp_scope = [s for s in goc["scope"] if s.startswith("Repeated_Sites_SurveyPooled")][0]
    n_rep_s = int(goc.loc[goc["scope"] == ew_scope, "n_sites"].iloc[0])
    scope_order = [
        ("Arabian Gulf", "Arabian Gulf"),
        ("Pacific", "Pacific"),
        ("Indian", "Indian"),
        ("Atlantic", "Atlantic"),
        (ew_scope, f"Repeated sites\n(equal-wt, n = {n_rep_s})"),
        (sp_scope, f"Repeated sites\n(pooled, n = {n_rep_s})"),
        ("Red Sea", "Red Sea\n(m = 2 high-DHW)"),
    ]
    goc_i = goc.set_index("scope")
    y3 = np.arange(len(scope_order))
    for i, (sk, _) in enumerate(scope_order):
        r = goc_i.loc[sk]
        ax3.errorbar(r["B_low_emp"], i - 0.15,
                     xerr=[[max(0, r["B_low_emp"] - r["B_low_ci_lo"])], [max(0, r["B_low_ci_hi"] - r["B_low_emp"])]],
                     fmt="o", color=C_BLUE, ecolor=C_BLUE, capsize=2.8, markersize=5.2, elinewidth=1.3)
        ax3.errorbar(r["B_high_emp"], i + 0.15,
                     xerr=[[max(0, r["B_high_emp"] - r["B_high_ci_lo"])], [max(0, r["B_high_ci_hi"] - r["B_high_emp"])]],
                     fmt="s", color=C_ORANGE, ecolor=C_ORANGE, capsize=2.8, markersize=5.2, elinewidth=1.3)
        ax3.plot(r["B_low_ens_OOF"], i - 0.15, marker="D", markersize=4.4, markerfacecolor="none", markeredgecolor=C_DARK, markeredgewidth=1.0, zorder=5)
        ax3.plot(r["B_high_ens_OOF"], i + 0.15, marker="D", markersize=4.4, markerfacecolor="none", markeredgecolor=C_DARK, markeredgewidth=1.0, zorder=5)
        db_str = f"{r['Delta_B_emp']:+.2f}".replace("-", "\u2212")
        x_txt = max(r["B_low_ci_hi"], r["B_high_ci_hi"], r["B_low_ens_OOF"], r["B_high_ens_OOF"]) + 0.18
        ax3.text(x_txt, i, rf"$\Delta B$ = {db_str}", va="center", ha="left", fontsize=7.6, color=C_DARK)

    ax3.set_yticks(y3); ax3.set_yticklabels([lbl for _, lbl in scope_order], fontsize=7.4)
    ax3.invert_yaxis(); ax3.set_xlim(0, 8.2)
    ax3.set_xlabel(r"Thermal-stress barrier, $B$ (>30% bleaching; nats, 95% site-clustered CI)", fontsize=8.0)
    ax3.set_title("Ocean basin and repeated-site thermal-stress barriers (TSA DHW < 4 vs. ≥ 4)", fontsize=8.5)
    ax3.grid(axis="x", linestyle=":", alpha=0.55)
    h3 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=5.8, label="Low stress (TSA DHW < 4)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_ORANGE, markersize=5.8, label="High stress (TSA DHW ≥ 4)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor=C_DARK, markersize=5.2, label="Stacking OOF predicted $B$"),
    ]
    ax3.legend(handles=h3, loc="center right", bbox_to_anchor=(0.99, 0.56), fontsize=7.3, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    panel_label(ax3, "(C)", x=-0.22, y=1.04)

    save_pub_fig(fig, FIG_MAIN, "Fig6_GCBD_External_UseCase_Benchmark")


def make_fig7():
    gs6 = pd.read_csv(S_DIR / "gs6_clones_honest_ci.csv").sort_values(["B_jef_ge4", "S_bar"], ascending=[True, False]).reset_index(drop=True)
    sc = pd.read_csv(G_DIR / "computational_scalability_benchmark.csv")
    gm = json.loads((G_DIR / "gcbd_master_results.json").read_text(encoding="utf-8"))
    n_gcbd = gm["n_surveys"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.45, 7.3), gridspec_kw={"height_ratios": [1.58, 1.0]})

    y = np.arange(len(gs6))
    ax1.errorbar(gs6["B_jef_ge4"], y,
                 xerr=[np.maximum(0, gs6["B_jef_ge4"] - gs6["B_jef_ci_lo"]), np.maximum(0, gs6["B_jef_ci_hi"] - gs6["B_jef_ge4"])],
                 fmt="o", color=C_BLUE, ecolor=C_SKY, elinewidth=1.2, capsize=2.2, markersize=4.2, label="Jeffreys estimate & 95% credible CI")
    ax1.scatter(gs6["CP_B_ci_lo"], y, marker="|", s=46, color=C_ORANGE, linewidths=1.6, zorder=4, label="Clopper–Pearson 95% lower bound")
    ax1.axvline(0.3459, color=C_ORANGE, linestyle=":", linewidth=1.0, alpha=0.8)
    ax1.set_yticks(y); ax1.set_yticklabels(gs6["accession"], fontsize=6.9)
    ax1.set_xlabel(r"Probabilistic risk barrier, $B_4$ (nats; $\it{n}$ = 3 trials per clone)")
    ax1.set_title("Mature-stage (GS6) clonal survey: wide finite-sample bounds")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    ax1.text(0.46, 0.36, "For $\\it{n}$ = 3 with 0/3 severe:\nCP 95% upper $P$ = 0.708 ($B_{\\mathrm{lower}}$ = 0.35 nats)\nCannot claim immunity",
             transform=ax1.transAxes, fontsize=7.3, va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8F0", edgecolor="#E6B88A"))
    panel_label(ax1, "(A)", x=-0.15, y=1.02)

    n_feat_mod = int(sc[sc["model"] == "HistGradientBoosting"]["n_features"].iloc[0])
    for mkey, mlbl, col, mk, ls in [
        ("HistGradientBoosting", f"HistGradientBoosting ({n_feat_mod} feat., fit + B)", C_ORANGE, "s", "-"),
        ("Parametric_GLM_L2", f"Penalized Binomial GLM ({n_feat_mod} feat., fit + B)", C_BLUE, "o", "-"),
        ("Vectorized_Barrier_Transform_Only", r"Vectorized $B = -\ln(P)$ (1 prob. vector)", C_GREEN, "^", "--"),
    ]:
        sub = sc[sc["model"] == mkey].sort_values("n_records")
        ax2.loglog(sub["n_records"], np.maximum(sub["total_sec_mean"], 1e-5), marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=5.6, label=mlbl)
        r1m = sub[sub["n_records"] == 1_000_000].iloc[0]
        t_val = r1m["total_sec_mean"]
        t_lbl = f"{t_val:.2f} s" if t_val >= 0.1 else f"{t_val:.3f} s"
        ax2.text(1_000_000 * 0.85, max(t_val, 1e-5) * 1.48, t_lbl, ha="right", va="bottom", fontsize=7.8, color=col, fontweight="bold")
    ax2.axvline(n_gcbd, color=C_GRAY, linestyle=":", linewidth=1.0)
    ax2.text(n_gcbd * 1.12, 1.5e-4, f"GCBD ($\\it{{n}}$ = {n_gcbd:,})", fontsize=7.4, color=C_GRAY)
    ax2.set_ylim(1.5e-5, 290.0)
    ax2.set_xlabel(r"Resampled row count, $\it{n}$ (3-run mean)")
    ax2.set_ylabel("Wall-clock runtime (s, log)")
    ax2.set_title("CPU scaling on resampled GCBD expansion (10³ to 10⁶ rows)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#E0E0E0")
    panel_label(ax2, "(B)", x=-0.15, y=1.03)

    fig.tight_layout(h_pad=1.6)
    save_pub_fig(fig, FIG_MAIN, "Fig7_GS6_Uncertainty_and_Scalability")


def make_supp_figures():
    surf = pd.read_csv(S_DIR / "surface_tissue_treatment_thresholds.csv")
    reg = pd.read_csv(S_DIR / "regrowth_host_round_thresholds.csv")
    rz = pd.read_csv(S_DIR / "rhizome_hosttype_tissue_thresholds_3vs4iso.csv")
    rz4 = rz[rz["scope"] == "Complete_4isolates_n720"]
    gthr = pd.read_csv(G_DIR / "gcbd_threshold_sensitivity_metrics.csv")
    hosts = ["PI609251", "BTx623", "SH1152", "TAM428"]
    rz_ord = [("Sorghum", "Leaf"), ("Johnsongrass", "Leaf"), ("Johnsongrass", "Rhizome")]

    fig, axes = plt.subplots(2, 2, figsize=(6.45, 6.0))
    ax = axes[0, 0]
    combos = [("blade", "Control"), ("blade", "Tween 20"), ("blade", "Rubbed"), ("midrib", "Control"), ("midrib", "Tween 20"), ("midrib", "Rubbed")]
    x = np.arange(len(combos))
    for k, col, off in [(3, C_SKY, -0.25), (4, C_BLUE, 0.0), (5, C_PURPLE, 0.25)]:
        sub = surf[surf["threshold_k"] == k].set_index(["tissue", "surface_treatment"]).loc[combos]
        ax.bar(x + off, sub["B_jef"], width=0.24, color=col, label=f"$k = {k}$")
    ax.set_xticks(x); ax.set_xticklabels([f"{t[:3].title()}\n{tr.replace('Tween 20','Tw20')}" for t, tr in combos], fontsize=6.9)
    ax.set_ylabel("$B_k$ (nats)", fontsize=7.8); ax.set_title("(A) Surface threshold sensitivity", fontsize=8.3); ax.legend(fontsize=7.0); ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[0, 1]
    x2 = np.arange(len(hosts))
    for k, col, off in [(3, C_SKY, -0.25), (4, C_ORANGE, 0.0), (5, C_PURPLE, 0.25)]:
        s = reg[reg["threshold_k"] == k]
        dbs = [float(s[(s["host"] == h) & (s["round"] == 2)]["B_jef"].iloc[0] - s[(s["host"] == h) & (s["round"] == 1)]["B_jef"].iloc[0]) for h in hosts]
        ax.bar(x2 + off, dbs, width=0.24, color=col, label=f"$k = {k}$")
    ax.axhline(0, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax.set_xticks(x2); ax.set_xticklabels(hosts, fontsize=7.2); ax.set_ylabel(r"$\Delta B_k$ (nats)", fontsize=7.8)
    ax.set_title("(B) Regrowth threshold sensitivity", fontsize=8.3); ax.legend(fontsize=7.0); ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[1, 0]
    x3 = np.arange(len(rz_ord))
    for k, col, off in [(3, C_SKY, -0.25), (4, C_GREEN, 0.0), (5, C_PURPLE, 0.25)]:
        s = rz4[rz4["threshold_k"] == k].set_index(["host_type", "tissue"]).loc[rz_ord]
        ax.bar(x3 + off, s["B_jef"], width=0.24, color=col, label=f"$k = {k}$")
    ax.set_xticks(x3); ax.set_xticklabels(["Sorghum\nLeaf", "Johnsongrass\nLeaf", "Johnsongrass\nRhizome"], fontsize=7.2)
    ax.set_ylabel("$B_k$ (nats)", fontsize=7.8); ax.set_title("(C) Organ depth (4 isolates)", fontsize=8.3); ax.legend(fontsize=7.0); ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[1, 1]
    thrs = [">10% (S>=3)", ">30% (S>=4)", ">50% (S==5)"]
    x4 = np.arange(len(thrs))
    for m, lbl, col, off in [("Parametric_Binomial_GLM", "Binomial GLM", C_GRAY, -0.25),
                             ("Calibrated_RandomForest", "Calibrated RF", C_GREEN, 0.0),
                             ("Calibrated_HistGradientBoosting", "Calibrated HistGB", C_ORANGE, 0.25)]:
        s = gthr[gthr["model"] == m].set_index("threshold").loc[thrs]
        ax.bar(x4 + off, s["roc_auc"], width=0.24, color=col, label=lbl)
    ax.set_xticks(x4); ax.set_xticklabels([">10%\n($S\\geq 3$)", ">30%\n($S\\geq 4$)", ">50%\n($S=5$)"], fontsize=7.2)
    ax.set_ylim(0.55, 0.90); ax.set_ylabel("Spatial OOF ROC-AUC", fontsize=7.8); ax.set_title("(D) GCBD bleaching thresholds", fontsize=8.3); ax.legend(fontsize=6.9); ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=1.4, h_pad=1.5)
    save_pub_fig(fig, FIG_SUPP, "FigS1_MultiThreshold_Sensitivity")

    gs6 = pd.read_csv(S_DIR / "gs6_clones_honest_ci.csv")
    fig, axes = plt.subplots(2, 2, figsize=(6.45, 5.9))
    ax = axes[0, 0]
    s4 = surf[surf["threshold_k"] == 4]; tr_o = ["Control", "Tween 20", "Rubbed"]; xx = np.arange(3)
    for tis, off, col, lbl in [("blade", -0.18, C_ORANGE, "Blade"), ("midrib", 0.18, C_BLUE, "Midrib")]:
        sub = s4[s4["tissue"] == tis].set_index("surface_treatment").loc[tr_o]
        ax.bar(xx + off, sub["S_bar"], width=0.34, color=col, label=lbl,
               yerr=[np.maximum(0, sub["S_bar"] - sub["S_bar_ci_lo"]), np.maximum(0, sub["S_bar_ci_hi"] - sub["S_bar"])], capsize=3.0)
    ax.set_xticks(xx); ax.set_xticklabels(tr_o, fontsize=7.4); ax.set_ylim(1, 5); ax.set_ylabel(r"Mean severity, $\bar{S}$ (1–5)", fontsize=7.8)
    ax.set_title("(A) Surface integrity", fontsize=8.3); ax.legend(fontsize=7.2); ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[0, 1]
    r4 = reg[reg["threshold_k"] == 4]; xx2 = np.arange(len(hosts))
    for rnd, off, col, lbl in [(1, -0.18, C_SKY, "Round 1"), (2, 0.18, C_ORANGE, "Round 2")]:
        sub = r4[r4["round"] == rnd].set_index("host").loc[hosts]
        ax.bar(xx2 + off, sub["S_bar"], width=0.34, color=col, label=lbl,
               yerr=[np.maximum(0, sub["S_bar"] - sub["S_bar_ci_lo"]), np.maximum(0, sub["S_bar_ci_hi"] - sub["S_bar"])], capsize=3.0)
    ax.set_xticks(xx2); ax.set_xticklabels(hosts, fontsize=7.2); ax.set_ylim(1, 5); ax.set_ylabel(r"Mean severity, $\bar{S}$ (1–5)", fontsize=7.8)
    ax.set_title("(B) Regrowth comparison", fontsize=8.3); ax.legend(fontsize=7.2); ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[1, 0]
    rz4_4 = rz4[rz4["threshold_k"] == 4].set_index(["host_type", "tissue"]).loc[rz_ord]
    ax.bar(np.arange(3), rz4_4["S_bar"], width=0.5, color=[C_BLUE, C_ORANGE, C_GREEN],
           yerr=[np.maximum(0, rz4_4["S_bar"] - rz4_4["S_bar_ci_lo"]), np.maximum(0, rz4_4["S_bar_ci_hi"] - rz4_4["S_bar"])], capsize=3.5)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(["Sorghum\nLeaf", "Johnsongrass\nLeaf", "Johnsongrass\nRhizome"], fontsize=7.2)
    ax.set_ylim(1, 3.2); ax.set_ylabel(r"Mean severity, $\bar{S}$ (1–5)", fontsize=7.8)
    ax.set_title("(C) Organ depth (4 isolates)", fontsize=8.3); ax.grid(axis="y", linestyle=":", alpha=0.5)

    ax = axes[1, 1]
    ax.hist(gs6["S_bar"], bins=np.linspace(1.8, 4.6, 10), color=C_PURPLE, edgecolor="white", alpha=0.88)
    ax.set_xlabel(r"Clone mean severity, $\bar{S}$ (1–5)", fontsize=7.8); ax.set_ylabel("Clones (total = 26)", fontsize=7.8)
    ax.set_title("(D) Mature stage (GS6)", fontsize=8.3); ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=1.4, h_pad=1.5)
    save_pub_fig(fig, FIG_SUPP, "FigS2_MeanSeverity_Companion_Profiles")

    iso_r = pd.read_csv(S_DIR / "regrowth_by_host_isolate_k4.csv")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.45, 5.7))
    for iso, col, off in [("AMP27", C_BLUE, -0.25), ("FSP35", C_GREEN, 0.0), ("FSP53", C_ORANGE, 0.25)]:
        sub = iso_r[iso_r["isolate"] == iso].set_index("host").loc[hosts]
        db = sub["Delta_B"].values
        ax1.errorbar(np.arange(len(hosts)) + off, db,
                     yerr=[np.maximum(0, db - sub["Delta_B_ci_lo"].values), np.maximum(0, sub["Delta_B_ci_hi"].values - db)],
                     fmt="o", color=col, ecolor=col, capsize=3, markersize=5.4, label=iso)
    ax1.axhline(0, color=C_GRAY, linestyle="--", linewidth=0.9)
    ax1.set_xticks(np.arange(len(hosts))); ax1.set_xticklabels(hosts, fontsize=7.8)
    ax1.set_ylabel(r"$\Delta B_{\mathrm{regrowth}}$ (nats, 95% cluster CI)")
    ax1.set_title("(A) Isolate-stratified regrowth barrier shifts"); ax1.legend(title="Isolate", fontsize=7.3, title_fontsize=7.4); ax1.grid(axis="y", linestyle=":", alpha=0.5)

    rz_k4 = rz[rz["threshold_k"] == 4]
    for scope, lbl, col, off in [("Subset_3isolates_n540", r"3-isolate subset ($\it{n}$ = 540)", C_SKY, -0.18),
                                 ("Complete_4isolates_n720", r"Complete 4-isolate panel ($\it{n}$ = 720)", C_GREEN, 0.18)]:
        sub = rz_k4[rz_k4["scope"] == scope].set_index(["host_type", "tissue"]).loc[rz_ord]
        ax2.bar(np.arange(3) + off, sub["B_jef"], width=0.34, color=col, label=lbl,
                yerr=[np.maximum(0, sub["B_jef"] - sub["B_ci_lo"]), np.maximum(0, sub["B_ci_hi"] - sub["B_jef"])], capsize=3.5)
    ax2.set_xticks(np.arange(3)); ax2.set_xticklabels(["Sorghum\nLeaf", "Johnsongrass\nLeaf", "Johnsongrass\nRhizome"], fontsize=7.8)
    ax2.set_ylabel("$B_4$ (nats, 95% cluster CI)"); ax2.set_title("(B) Organ depth sensitivity: 3 isolates vs. 4 isolates")
    ax2.legend(fontsize=7.3); ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(h_pad=1.6)
    save_pub_fig(fig, FIG_SUPP, "FigS3_Isolate_and_FSP53_Sensitivity")


def build_main_tables_and_S1():
    surf4 = pd.read_csv(S_DIR / "surface_tissue_treatment_thresholds.csv")
    surf4 = surf4[surf4["threshold_k"] == 4]
    reg4 = pd.read_csv(S_DIR / "regrowth_host_round_thresholds.csv")
    reg4 = reg4[reg4["threshold_k"] == 4]
    rz4 = pd.read_csv(S_DIR / "rhizome_hosttype_tissue_thresholds_3vs4iso.csv")
    rz4 = rz4[(rz4["threshold_k"] == 4) & (rz4["scope"] == "Complete_4isolates_n720")]
    gs6p_all = pd.read_csv(S_DIR / "gs6_pooled_summary.csv")
    gs6p3 = gs6p_all[gs6p_all["threshold_k"] == 3].iloc[0]
    gs6p4 = gs6p_all[gs6p_all["threshold_k"] == 4].iloc[0]

    # Complete Table 1: Severe count (m) header & TRUE numeric float for Mean_S_bar!
    t1_rows = []
    for _, r in surf4.iterrows():
        t1_rows.append({
            "Defense Layer": "Surface integrity (spots, k=4)",
            "Condition": f"{r['tissue'].capitalize()} — {r['surface_treatment']}",
            "n (clusters)": f"{int(r['n_obs'])} ({int(r['n_clusters'])} plants)",
            "Severe count (m)": int(r["k_severe"]),
            "P_severe (95% CI)": f"{r['P_jef']:.3f} ({r['P_ci_lo']:.3f}–{r['P_ci_hi']:.3f})",
            "B_k nats (95% CI)": f"{r['B_jef']:.2f} ({r['B_ci_lo']:.2f}–{r['B_ci_hi']:.2f})",
            "Mean_S_bar": round(float(r["S_bar"]), 2),
        })
    for _, r in reg4.iterrows():
        unit_lbl = "segments" if int(r["round"]) == 1 else "spots*"
        t1_rows.append({
            "Defense Layer": f"Regrowth ({unit_lbl}, k=4)",
            "Condition": f"{r['host']} — Round {int(r['round'])}",
            "n (clusters)": f"{int(r['n_obs'])} ({int(r['n_clusters'])} plants)",
            "Severe count (m)": int(r["k_severe"]),
            "P_severe (95% CI)": f"{r['P_jef']:.3f} ({r['P_ci_lo']:.3f}–{r['P_ci_hi']:.3f})",
            "B_k nats (95% CI)": f"{r['B_jef']:.2f} ({r['B_ci_lo']:.2f}–{r['B_ci_hi']:.2f})",
            "Mean_S_bar": round(float(r["S_bar"]), 2),
        })
    for _, r in rz4.iterrows():
        t1_rows.append({
            "Defense Layer": "Organ depth (4 isolates, k=4)",
            "Condition": f"{r['host_type']} — {r['tissue']}",
            "n (clusters)": f"{int(r['n_obs'])} ({int(r['n_clusters'])} acc×iso)",
            "Severe count (m)": int(r["k_severe"]),
            "P_severe (95% CI)": f"{r['P_jef']:.3f} ({r['P_ci_lo']:.3f}–{r['P_ci_hi']:.3f})",
            "B_k nats (95% CI)": f"{r['B_jef']:.2f} ({r['B_ci_lo']:.2f}–{r['B_ci_hi']:.2f})",
            "Mean_S_bar": round(float(r["S_bar"]), 2),
        })
    t1_rows.append({
        "Defense Layer": "Mature stage GS6 (whole-plant, k=3)",
        "Condition": "Johnsongrass — 26 clones pooled (acervuli onset)",
        "n (clusters)": f"{int(gs6p3['n_obs'])} ({int(gs6p3['n_clusters'])} clones)",
        "Severe count (m)": int(gs6p3["k_severe"]),
        "P_severe (95% CI)": f"{gs6p3['P_jef']:.3f} ({gs6p3['P_ci_lo']:.3f}–{gs6p3['P_ci_hi']:.3f})",
        "B_k nats (95% CI)": f"{gs6p3['B_jef']:.2f} ({gs6p3['B_ci_lo']:.2f}–{gs6p3['B_ci_hi']:.2f})",
        "Mean_S_bar": round(float(gs6p3["S_bar"]), 2),
    })
    t1_rows.append({
        "Defense Layer": "Mature stage GS6 (whole-plant, k=4)",
        "Condition": "Johnsongrass — 26 clones pooled (spread beyond the basal leaves)",
        "n (clusters)": f"{int(gs6p4['n_obs'])} ({int(gs6p4['n_clusters'])} clones)",
        "Severe count (m)": int(gs6p4["k_severe"]),
        "P_severe (95% CI)": f"{gs6p4['P_jef']:.3f} ({gs6p4['P_ci_lo']:.3f}–{gs6p4['P_ci_hi']:.3f})",
        "B_k nats (95% CI)": f"{gs6p4['B_jef']:.2f} ({gs6p4['B_ci_lo']:.2f}–{gs6p4['B_ci_hi']:.2f})",
        "Mean_S_bar": round(float(gs6p4["S_bar"]), 2),
    })
    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(TAB_DIR / "Table1_Complete_Barrier_Estimates.csv", index=False)

    df_t2 = pd.read_csv(S_DIR / "sorghum_grouped_cv_metrics.csv")
    df_t2.to_csv(TAB_DIR / "Table2_Sorghum_Grouped_OOF_Validation.csv", index=False)

    df_t3_all = pd.read_csv(G_DIR / "gcbd_benchmark_metrics.csv")
    df_t3 = df_t3_all[df_t3_all["protocol"] != "Temporal_Holdout_2015to2019_UnseenSitesOnly"].copy()
    df_t3.to_csv(TAB_DIR / "Table3_GCBD_External_Benchmark.csv", index=False)

    sm_all = json.loads((S_DIR / "sorghum_master_results.json").read_text(encoding="utf-8"))
    reg_dlt = pd.read_csv(S_DIR / "regrowth_deltaB_sensitivity.csv")
    goc = pd.read_csv(G_DIR / "gcbd_ocean_and_paired_barriers.csv")
    c_rows = []
    for cname, cdict in sm_all["surface"]["contrasts_k4"].items():
        c_rows.append({
            "System": "Sorghum Surface Integrity",
            "Contrast": cname,
            "Delta_B_nats": round(cdict["Delta_B"], 4),
            "CI_lo": round(cdict["Delta_B_ci_lo"], 4),
            "CI_hi": round(cdict["Delta_B_ci_hi"], 4),
            "Boot_p": round(cdict["boot_p_two_sided"], 4),
            "Clusters": f"{cdict['n_clusters']} plants",
        })
    for _, r in reg_dlt[reg_dlt["subset"] == "primary_round_specific_n1224"].iterrows():
        c_rows.append({
            "System": "Sorghum Regrowth (Primary round-specific)",
            "Contrast": f"{r['host']} Round 2 vs Round 1",
            "Delta_B_nats": round(r["Delta_B"], 4),
            "CI_lo": round(r["Delta_B_ci_lo"], 4),
            "CI_hi": round(r["Delta_B_ci_hi"], 4),
            "Boot_p": round(r["boot_p_two_sided"], 4),
            "Clusters": f"{int(r['n_clusters'])} plant-round labels",
        })
    rz_b4 = sm_all["rhizome"]["contrasts"]["Complete_4isolates_n648jg"]["Delta_B_acc_iso_boot"]
    rz_b4_tr = sm_all["rhizome"]["contrasts"]["Complete_4isolates_n648jg"]["Delta_B_acc_iso_trial_boot"]
    rz_b4_a9 = sm_all["rhizome"]["contrasts"]["Complete_4isolates_n648jg"]["Delta_B_accession9_boot"]
    rz_b3 = sm_all["rhizome"]["contrasts"]["Subset_3isolates_n486jg"]["Delta_B_acc_iso_boot"]
    for sys_lbl, d_obj, cl_lbl in [
        ("Johnsongrass Organ Depth (4 isolates, acc×iso)", rz_b4, f"{rz_b4['n_clusters']} acc×iso"),
        ("Johnsongrass Organ Depth (4 isolates, acc×iso×trial)", rz_b4_tr, f"{rz_b4_tr['n_clusters']} acc×iso×trial"),
        ("Johnsongrass Organ Depth (4 isolates, accession block)", rz_b4_a9, f"{rz_b4_a9['n_clusters']} accessions"),
        ("Johnsongrass Organ Depth (3-isolate subset)", rz_b3, f"{rz_b3['n_clusters']} acc×iso"),
    ]:
        c_rows.append({
            "System": sys_lbl, "Contrast": "Rhizome vs Leaf (9 JG accessions)",
            "Delta_B_nats": round(d_obj["Delta_B"], 4),
            "CI_lo": round(d_obj["Delta_B_ci_lo"], 4),
            "CI_hi": round(d_obj["Delta_B_ci_hi"], 4),
            "Boot_p": round(d_obj["boot_p_two_sided"], 4),
            "Clusters": cl_lbl,
        })
    for _, r in goc.iterrows():
        c_rows.append({
            "System": f"GCBD Coral Bleaching (>30%, {r['estimand']})",
            "Contrast": f"{r['scope']} (DHW>=4 vs <4)",
            "Delta_B_nats": round(r["Delta_B_emp"], 4),
            "CI_lo": round(r["Delta_B_ci_lo"], 4),
            "CI_hi": round(r["Delta_B_ci_hi"], 4),
            "Boot_p": round(r["boot_p_two_sided"], 4),
            "Clusters": f"{int(r['n_sites'])} reef sites",
        })
    df_contrasts = pd.DataFrame(c_rows)

    df_audit = pd.DataFrame([
        {"Audit_Item": "Sorghum unique vs analysis row accounting", "Observation": "324 post-cutback Control blade spots from Three treatments.xlsx serve both Surface Integrity and Regrowth Round 2", "Harmonization": "3,650 unique source ratings across 4 assays -> 3,974 analysis rows (explicitly flagged via reused_from_surface)"},
        {"Audit_Item": "Surface treatment label harmonization", "Observation": "Intermediate split tables labeled thumb-rubbing as Imprinting or Rubbed", "Harmonization": "Unified into published 3-treatment design (Control, Rubbed, Tween 20; Ahn et al., 2021) across 1,952 integer spots"},
        {"Audit_Item": "Four manual average discrepancies", "Observation": "Four plant averages in Three treatments.xlsx differed from arithmetic means of raw spots (SH1152/P1/FSP35/blade/Rubbed; PI609251/P8/FSP35/midrib/Tween20; PI609251/P10/AMP27/midrib/Tween20; BTx623/P1/FSP53/blade/Rubbed)", "Harmonization": "Primary analysis uses raw integer spots (n=1,952); plant-mean sensitivity uses recalculated averages"},
        {"Audit_Item": "Round 1 unit, native 1-10 scale, and M102 cell", "Observation": "Round 1 comprised 900 individual leaf-segment ratings (4 hosts x 5 plants x 3 isolates x 5 leaves x 3 parts) on 1-10 acervuli scale; one archive copy left TAM428-FSP35 cell M102 (Plant 1, Leaf 5, Base, score 2.0) blank", "Harmonization": "Native 1-10 preserved alongside 1-5 cap (S>=4 identical on all 900; CLM r=0.9997); M102 omission changes TAM428 Delta_B by 0.0044 nats"},
        {"Audit_Item": "Regrowth clustering vs CV blocking", "Observation": "Cross-round pot identity is unverified from row numbering alone", "Harmonization": "Primary inference clusters on round-specific plant labels (56 labels); nominal cross-round linkage (36 labels) and Plants 1-5 reported as sensitivities; CV blocks conservatively on 36 nominal cross-round groups"},
        {"Audit_Item": "Zero-event cluster Clopper-Pearson bound", "Observation": "Strata with k_severe = 0 have degenerate bootstrap CIs", "Harmonization": "Pooled B_k bootstrap CI is set to NA; cluster_CP_B_lower_if_zero reports the exact Clopper-Pearson 95% lower barrier bound for the cluster-level any-severe-event probability P(cluster has >=1 severe rating) assuming independent/exchangeable clusters, distinct from pooled spot-level B_k"},
        {"Audit_Item": "GCBD Sample_ID deduplication & ecoregion cleaning", "Observation": "Upstream GCBD v2 contained 11,179 Reef_Check substrate duplicates, 3 'nd' ecoregion rows, and 8 Sample_IDs with conflicting bleaching entries", "Harmonization": "Primary dataset retains n=23,193 unique unambiguous Sample_IDs across 113 named ecoregions; conflict-mean sensitivity (n=23,201) and full lineage ledger included"},
        {"Audit_Item": "GCBD ClimSST = 262.15 K (-11 C) input QC policy", "Observation": "4,167/23,193 primary rows (17.97%, 1,611 sites, 0 mixed sites) have ClimSST = 262.15 K (-11.0 C; next smallest 283.20 K); exact upstream origin undetermined", "Harmonization": "All 23,193 rows retained; ClimSST excluded from primary models (14 numeric + 1 categorical = 17 encoded features); original 18-feature with-ClimSST benchmark retained in GCBD_ClimSST_QC_Sensitivity"},
        {"Audit_Item": "Symmetric outer + inner group-aware CV & OOF precision", "Observation": "Row-level inner calibration leaks correlated replicates; float rounding can create tiny rank-tie differences", "Harmonization": "Explicit outer/inner StratifiedGroupKFold splits have 0% group overlap (in-pipeline preprocessing); all metrics are computed directly from the 10-decimal saved OOF probability basis"},
    ])

    s1_path = TAB_DIR / "Supplementary_Data_S1.xlsx"
    sheets = {
        "Table1_Barrier_Summary": df_t1,
        "Key_Barrier_Contrasts_CI": df_contrasts,
        "Data_Curation_Audit": df_audit,
        "Surface_Unit_Sensitivity": pd.read_csv(S_DIR / "surface_unit_of_observation_sensitivity.csv"),
        "Surface_Thresholds_k345": pd.read_csv(S_DIR / "surface_tissue_treatment_thresholds.csv"),
        "Surface_Host_x_Treat": pd.read_csv(S_DIR / "surface_host_tissue_treatment_k4.csv"),
        "Surface_Model_Params": pd.read_csv(S_DIR / "surface_model_parameters.csv"),
        "Surface_CLM_Params": pd.read_csv(S_DIR / "surface_clm_parameters.csv"),
        "Regrowth_Thresholds_k345": pd.read_csv(S_DIR / "regrowth_host_round_thresholds.csv"),
        "Regrowth_DeltaB_Sens": pd.read_csv(S_DIR / "regrowth_deltaB_sensitivity.csv"),
        "Regrowth_By_Isolate": pd.read_csv(S_DIR / "regrowth_by_host_isolate_k4.csv"),
        "Round1_Native10_vs_5Scale": pd.read_csv(S_DIR / "round1_native10_vs_harmonized5_audit.csv"),
        "Regrowth_Params_Primary": pd.read_csv(S_DIR / "regrowth_model_params_primary_round_specific.csv"),
        "Regrowth_Params_NomLink": pd.read_csv(S_DIR / "regrowth_model_params_sens_nominal_linked.csv"),
        "Rhizome_3vs4iso_Sens": pd.read_csv(S_DIR / "rhizome_hosttype_tissue_thresholds_3vs4iso.csv"),
        "Rhizome_By_Accession": pd.read_csv(S_DIR / "rhizome_by_accession_genotype_matched.csv"),
        "Rhizome_Firth_Params": pd.read_csv(S_DIR / "rhizome_jg_firth_params.csv"),
        "Rhizome_Trial_Batch_Sens": pd.read_csv(S_DIR / "rhizome_trial_batch_sensitivity.csv"),
        "GS6_Clones_Honest_CI": pd.read_csv(S_DIR / "gs6_clones_honest_ci.csv"),
        "Sorghum_Grouped_CV": df_t2,
        "Sorghum_BMAE_Bin_Details": pd.read_csv(S_DIR / "sorghum_bmae_5bin_details.csv"),
        "Sorghum_Fold_Overlap": pd.read_csv(S_DIR / "sorghum_fold_group_overlap_audit.csv"),
        "GCBD_Spatial_Temporal_CV": df_t3_all,
        "GCBD_ClimSST_QC_Sensitivity": pd.read_csv(G_DIR / "gcbd_climsst_sensitivity_comparison.csv"),
        "GCBD_Paired_Model_Diff_CI": pd.read_csv(G_DIR / "gcbd_paired_model_diff_ci.csv"),
        "GCBD_Native_Continuous": pd.read_csv(G_DIR / "gcbd_native_continuous_regression_metrics.csv"),
        "GCBD_Thresholds_Sens": pd.read_csv(G_DIR / "gcbd_threshold_sensitivity_metrics.csv"),
        "GCBD_Ocean_Repeated_Sites": pd.read_csv(G_DIR / "gcbd_ocean_and_paired_barriers.csv"),
        "GCBD_BMAE_Bin_Details": pd.read_csv(G_DIR / "gcbd_bmae_10bin_details.csv"),
        "GCBD_Fold_Overlap": pd.read_csv(G_DIR / "gcbd_fold_group_overlap_audit.csv"),
        "Scalability_1k_to_1M": pd.read_csv(G_DIR / "computational_scalability_benchmark.csv"),
    }
    with pd.ExcelWriter(s1_path, engine="openpyxl") as writer:
        for sname, sdf in sheets.items():
            sdf.to_excel(writer, sheet_name=sname[:31], index=False)

    wb = openpyxl.load_workbook(s1_path)
    hdr_fill = PatternFill("solid", fgColor="1F4E79")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)
    for ws in wb.worksheets:
        for cell in ws[1]:
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = body_font
        for col in ws.columns:
            max_len = max((len(str(c.value)) for c in col if c.value is not None), default=8)
            ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 42)
    wb.properties.creator = "Ezekiel Ahn"
    wb.properties.lastModifiedBy = "Ezekiel Ahn"
    wb.properties.title = "Supplementary Data S1 - Probabilistic Risk Barrier Framework"
    wb.save(s1_path)
    print(f"  [S1] Saved {s1_path.name} ({len(sheets)} sheets)")


def main():
    print("=== GENERATING UNIFIED 1:1 MAIN FIGURES, SUPP FIGURES, TABLES & S1 (v2.0.2) ===")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_supp_figures()
    build_main_tables_and_S1()
    print("[OK] All figures, tables, and Supplementary Data S1 generated cleanly.")


if __name__ == "__main__":
    main()
