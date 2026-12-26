"""
Unified Data Curation Pipeline for Sorghum-Johnsongrass-C. sublineola and GCBD.

- Preserves the exact verified Sorghum-Johnsongrass raw Excel/CSV parsers (3,650 unique
  source ratings -> 3,974 analysis rows because 324 post-cutback Control-blade spots serve
  both Surface Integrity and Regrowth Round 2).
- Explicitly tracks obs_unit ('leaf_spot' vs 'leaf_segment'), round-specific plant labels
  (plant_round_uid: 56 labels) vs nominal cross-round labels (plant_uid: 36 labels), and
  sequential 3-row trial blocks (Trial 1..3) in Rhizome.
- Implements a single shared curate_gcbd_dataframe() function used identically by raw
  curation and download_gcbd.py:
    * uniform na_values=['nd','ND','NA',''] (drops 3 missing 'nd' ecoregion rows -> 113 named)
    * collapses 11,179 Reef_Check benthic-substrate duplicates per Sample_ID
    * excludes 8 unresolved conflicting Sample_IDs (18 rows with distinct Percent_Bleaching)
      from primary analysis while saving full lineage ledger (gcbd_curation_ledger.csv) and
      mean-aggregated conflict sensitivity table (gcbd_conflict_mean_sensitivity.csv)
    * generates all required modeling columns (bleaching_ordinal_5, severe_gt10/30/50, high_dhw).
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl

BASE = Path(__file__).resolve().parents[1]
RAW_SORGHUM = Path(__file__).resolve().parents[1] / "data_raw" / "sorghum"
RAW_GCBD = Path(__file__).resolve().parents[1] / "data_external" / "gcbd" / "global_bleaching_environmental.csv"
OUT_DIR = BASE / "data_clean"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GCBD_NUM_COLS = [
    "Percent_Bleaching", "TSA_DHW", "SSTA_DHW", "TSA", "SSTA",
    "Temperature_Kelvin", "Temperature_Mean", "Temperature_Kelvin_Standard_Deviation",
    "ClimSST", "TSA_Frequency", "SSTA_Frequency",
    "Depth_m", "Distance_to_Shore", "Turbidity", "Cyclone_Frequency", "Windspeed",
    "Date_Year", "Latitude_Degrees", "Longitude_Degrees",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def col_letter(idx: int) -> str:
    s = ""
    while idx > 0:
        idx, r = divmod(idx - 1, 26)
        s = chr(65 + r) + s
    return s


def curate_surface_integrity():
    fp = RAW_SORGHUM / "Three treatments.xlsx"
    wb = openpyxl.load_workbook(fp, data_only=True)
    ws = wb["Sheet1"]

    iso_row = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    hdr_row = [ws.cell(2, c).value for c in range(1, ws.max_column + 1)]

    col_pairs = []
    c = 2
    while c <= ws.max_column:
        iso = iso_row[c - 1]
        h_raw = hdr_row[c - 1]
        h_avg = hdr_row[c] if c < ws.max_column else None
        if h_raw and h_avg and "(avg)" in str(h_avg).lower():
            col_pairs.append((c, c + 1, str(iso).strip(), str(h_raw).strip()))
            c += 2
        else:
            c += 1

    spot_rows = []
    cell_rows = []
    current_host = None
    for r in range(3, ws.max_row + 1):
        a = ws.cell(r, 1).value
        if a is None:
            continue
        a_str = str(a).strip()
        if a_str in {"SH1152", "PI", "PI609251", "BTx623", "TAM428"}:
            current_host = "PI609251" if a_str == "PI" else a_str
            continue
        if not a_str.lower().startswith("plant"):
            continue
        plant_num = int(a_str.split()[1])
        is_extra = plant_num > 6 or ("(" in a_str)
        plant_uid = f"{current_host}__P{plant_num:02d}"
        plant_round_uid = f"{current_host}__R2_P{plant_num:02d}"

        for raw_c, avg_c, iso, h_raw in col_pairs:
            raw_val = ws.cell(r, raw_c).value
            avg_val = ws.cell(r, avg_c).value
            if raw_val is None:
                continue
            raw_str = str(int(raw_val)) if isinstance(raw_val, (int, float)) else str(raw_val).strip()
            digits = [int(ch) for ch in raw_str if ch.isdigit()]
            assert all(1 <= d <= 5 for d in digits), f"Out-of-range digit in {raw_str}"

            hl = h_raw.lower()
            tissue = "midrib" if "midrib" in hl else "blade"
            if "control" in hl:
                treatment = "Control"
            elif "imprint" in hl or "rub" in hl:
                treatment = "Rubbed"
            elif "tween" in hl:
                treatment = "Tween 20"
            else:
                raise ValueError(f"Unknown treatment header: {h_raw}")

            true_mean = float(np.mean(digits))
            rec_avg = float(avg_val)
            cell_rows.append({
                "host": current_host,
                "host_type": "Perennial" if current_host == "SH1152" else "Annual",
                "plant_uid": plant_uid,
                "plant_round_uid": plant_round_uid,
                "plant_num": plant_num,
                "plant_label_raw": a_str,
                "is_extra_sample": is_extra,
                "isolate": iso,
                "tissue": tissue,
                "surface_treatment": treatment,
                "raw_cell": f"{col_letter(raw_c)}{r}",
                "avg_cell": f"{col_letter(avg_c)}{r}",
                "raw_digits": raw_str,
                "n_spots": len(digits),
                "mean_score_corrected": round(true_mean, 6),
                "mean_score_recorded": rec_avg,
                "mean_typo_flag": abs(true_mean - rec_avg) > 0.005,
                "severe_ge4_corrected_mean": int(true_mean >= 4.0),
                "severe_ge4_recorded_mean": int(rec_avg >= 4.0),
            })

            for sp_i, d in enumerate(digits, 1):
                spot_rows.append({
                    "host": current_host,
                    "host_type": "Perennial" if current_host == "SH1152" else "Annual",
                    "plant_uid": plant_uid,
                    "plant_round_uid": plant_round_uid,
                    "plant_num": plant_num,
                    "plant_label_raw": a_str,
                    "is_extra_sample": is_extra,
                    "isolate": iso,
                    "tissue": tissue,
                    "surface_treatment": treatment,
                    "obs_unit": "leaf_spot",
                    "spot_index": sp_i,
                    "n_spots_in_cell": len(digits),
                    "score": int(d),
                    "raw_cell": f"{col_letter(raw_c)}{r}",
                })

    wb.close()
    df_spots = pd.DataFrame(spot_rows)
    df_cells = pd.DataFrame(cell_rows)
    assert len(df_spots) == 1952
    assert len(df_cells) == 648
    assert int(df_cells["mean_typo_flag"].sum()) == 4
    df_spots.to_csv(OUT_DIR / "surface_spots_clean.csv", index=False)
    df_cells.to_csv(OUT_DIR / "surface_plant_means_clean.csv", index=False)
    return df_spots, df_cells, sha256_file(fp)


def curate_regrowth(df_surface_spots: pd.DataFrame, df_surface_cells: pd.DataFrame):
    fp = RAW_SORGHUM / "Young and old leaves.xlsx"
    wb = openpyxl.load_workbook(fp, data_only=True)
    ws = wb["Sheet1"]

    score_cols = [
        (4, "Tip", "AMP27"), (5, "Tip", "FSP35"), (6, "Tip", "FSP53"),
        (8, "Middle", "AMP27"), (9, "Middle", "FSP35"), (10, "Middle", "FSP53"),
        (12, "Base", "AMP27"), (13, "Base", "FSP35"), (14, "Base", "FSP53"),
    ]
    r1_rows = []
    cur_host = None
    cur_plant_num = None
    for r in range(1, ws.max_row + 1):
        a = ws.cell(r, 1).value
        if a is None:
            continue
        a_str = str(a).strip()
        if a_str in {"SH1152", "PI", "PI609251", "BTx623", "TAM428"}:
            cur_host = "PI609251" if a_str == "PI" else a_str
            continue
        if a_str.lower().startswith("plant"):
            cur_plant_num = int(a_str.split()[1])
            continue
        if a_str.lower().startswith("leaf"):
            leaf_num = int(a_str.split()[1])
            plant_uid = f"{cur_host}__P{cur_plant_num:02d}"
            plant_round_uid = f"{cur_host}__R1_P{cur_plant_num:02d}"
            for col_i, part, iso in score_cols:
                val = ws.cell(r, col_i).value
                if val is not None:
                    raw_10 = int(round(float(val)))
                    assert 1 <= raw_10 <= 10
                    score_5 = min(raw_10, 5)
                    r1_rows.append({
                        "host": cur_host,
                        "host_type": "Perennial" if cur_host == "SH1152" else "Annual",
                        "plant_uid": plant_uid,
                        "plant_round_uid": plant_round_uid,
                        "plant_num": cur_plant_num,
                        "in_plant1to5": True,
                        "isolate": iso,
                        "round": 1,
                        "obs_unit": "leaf_segment",
                        "leaf_num": leaf_num,
                        "leaf_part": part,
                        "spot_index": 1,
                        "score_raw_10": raw_10,
                        "score": score_5,
                        "source_ledger": "Young and old leaves.xlsx",
                        "reused_from_surface": False,
                        "excel_cell": f"{col_letter(col_i)}{r}",
                    })
    wb.close()
    df_r1 = pd.DataFrame(r1_rows)
    assert len(df_r1) == 900

    # Round 2 = Control leaf-blade spots from Surface Integrity (explicitly flagged as reused!)
    r2_sub = df_surface_spots[
        (df_surface_spots["tissue"] == "blade") & (df_surface_spots["surface_treatment"] == "Control")
    ].copy()
    df_r2 = pd.DataFrame({
        "host": r2_sub["host"],
        "host_type": r2_sub["host_type"],
        "plant_uid": r2_sub["plant_uid"],
        "plant_round_uid": r2_sub["plant_round_uid"],
        "plant_num": r2_sub["plant_num"],
        "in_plant1to5": r2_sub["plant_num"] <= 5,
        "isolate": r2_sub["isolate"],
        "round": 2,
        "obs_unit": "leaf_spot",
        "leaf_num": np.nan,
        "leaf_part": "blade_control_regrowth",
        "spot_index": r2_sub["spot_index"],
        "score_raw_10": r2_sub["score"],
        "score": r2_sub["score"],
        "source_ledger": "Three treatments.xlsx",
        "reused_from_surface": True,
        "excel_cell": r2_sub["raw_cell"],
    })

    df_regrowth_spots = pd.concat([df_r1, df_r2], ignore_index=True)
    assert len(df_regrowth_spots) == 1224
    df_regrowth_spots.to_csv(OUT_DIR / "regrowth_spots_clean.csv", index=False)

    r2_cells = df_surface_cells[
        (df_surface_cells["tissue"] == "blade") & (df_surface_cells["surface_treatment"] == "Control")
    ].copy()
    df_r2m = pd.DataFrame({
        "host": r2_cells["host"],
        "host_type": r2_cells["host_type"],
        "plant_uid": r2_cells["plant_uid"],
        "plant_round_uid": r2_cells["plant_round_uid"],
        "plant_num": r2_cells["plant_num"],
        "in_plant1to5": r2_cells["plant_num"] <= 5,
        "isolate": r2_cells["isolate"],
        "round": 2,
        "obs_unit": "plant_3spot_mean",
        "leaf_num": np.nan,
        "leaf_part": "blade_control_mean",
        "spot_index": 1,
        "score_raw_10": r2_cells["mean_score_corrected"],
        "score": r2_cells["mean_score_corrected"],
        "source_ledger": "Three treatments.xlsx",
        "reused_from_surface": True,
        "excel_cell": r2_cells["avg_cell"],
    })
    df_reg_mean = pd.concat([df_r1, df_r2m], ignore_index=True)
    assert len(df_reg_mean) == 1008
    df_reg_mean.to_csv(OUT_DIR / "regrowth_r2mean_sensitivity.csv", index=False)
    return df_regrowth_spots, df_reg_mean, sha256_file(fp)


def curate_rhizome():
    isolates = ["AMP20", "AMP27", "AMP77", "FSP53"]
    long_rows = []
    pair_rows = []
    hashes = {}
    for iso in isolates:
        fp = RAW_SORGHUM / f"Rhizome-{iso}.xlsx"
        hashes[fp.name] = sha256_file(fp)
        df = pd.read_excel(fp)
        acc_col, leaf_col, rhiz_col = df.columns[0], df.columns[1], df.columns[2]
        df[acc_col] = df[acc_col].ffill()
        for acc, g in df.groupby(acc_col, sort=False):
            acc_s = str(acc).strip().split()[0]
            if not acc_s or acc_s.lower() == "nan":
                continue
            host_type = "Sorghum" if acc_s in {"BTx623", "SC748-5"} else "Johnsongrass"
            for idx, (_, row) in enumerate(g.iterrows(), 1):
                trial = ((idx - 1) // 3) + 1  # Author-confirmed 3 sequential 3-segment trials
                l_val = row[leaf_col]
                r_val = row[rhiz_col]
                if pd.notna(l_val):
                    long_rows.append({
                        "accession": acc_s, "host_type": host_type, "isolate": iso,
                        "replicate": idx, "trial": trial,
                        "pair_uid": f"{acc_s}|{iso}|{idx}",
                        "acc_iso_uid": f"{acc_s}|{iso}",
                        "acc_iso_trial_uid": f"{acc_s}|{iso}|T{trial}",
                        "tissue": "Leaf", "score": int(round(float(l_val))),
                        "in_r1_3iso": iso != "FSP53",
                    })
                if host_type == "Johnsongrass" and pd.notna(r_val):
                    long_rows.append({
                        "accession": acc_s, "host_type": host_type, "isolate": iso,
                        "replicate": idx, "trial": trial,
                        "pair_uid": f"{acc_s}|{iso}|{idx}",
                        "acc_iso_uid": f"{acc_s}|{iso}",
                        "acc_iso_trial_uid": f"{acc_s}|{iso}|T{trial}",
                        "tissue": "Rhizome", "score": int(round(float(r_val))),
                        "in_r1_3iso": iso != "FSP53",
                    })
                if host_type == "Johnsongrass" and pd.notna(l_val) and pd.notna(r_val):
                    pair_rows.append({
                        "accession": acc_s, "isolate": iso, "replicate": idx, "trial": trial,
                        "pair_uid": f"{acc_s}|{iso}|{idx}",
                        "acc_iso_uid": f"{acc_s}|{iso}",
                        "acc_iso_trial_uid": f"{acc_s}|{iso}|T{trial}",
                        "leaf_score": int(round(float(l_val))),
                        "rhizome_score": int(round(float(r_val))),
                        "in_r1_3iso": iso != "FSP53",
                    })
    df_all = pd.DataFrame(long_rows)
    df_jg = pd.DataFrame(pair_rows)
    assert len(df_all) == 720 and len(df_jg) == 324
    df_all.to_csv(OUT_DIR / "rhizome_all4_clean.csv", index=False)
    df_jg.to_csv(OUT_DIR / "rhizome_jg_paired_clean.csv", index=False)
    return df_all, df_jg, hashes


def curate_gs6():
    fp = RAW_SORGHUM / "MATURE.csv"
    df = pd.read_csv(fp)
    acc_col, sc_col = df.columns[0], df.columns[1]
    out = pd.DataFrame({
        "accession": df[acc_col].astype(str).str.strip(),
        "score": pd.to_numeric(df[sc_col], errors="coerce").astype(int),
        "growth_stage": "GS6_post_panicle_emergence",
        "rating_scale": "whole_plant_greenhouse_1_to_5",
    })
    out["trial_idx"] = out.groupby("accession").cumcount() + 1
    assert len(out) == 78 and out["accession"].nunique() == 26
    out.to_csv(OUT_DIR / "gs6_mature_clean.csv", index=False)
    return out, sha256_file(fp)


def curate_gcbd_dataframe(raw_csv: Path, out_dir: Path):
    """
    SINGLE shared GCBD curation function called by BOTH curate_data.py and download_gcbd.py.
    Deduplication and curation rules:
      - Uniform na_values=['nd', 'ND', 'NA', ''] -> excludes 3 'nd' Ecoregion_Name rows (113 named ecoregions)
      - Collapses 11,179 Reef_Check benthic-substrate duplicate rows sharing Sample_ID & Percent_Bleaching
      - Explicitly excludes 8 conflicting Sample_IDs (18 rows with distinct Percent_Bleaching) from primary
        analysis (n = 23,193 unambiguous unique Sample_IDs) and saves mean-aggregated sensitivity (n = 23,201)
      - Emits full row-level lineage ledger (gcbd_curation_ledger.csv)
      - Generates ALL required target columns identically: bleaching_ordinal_5, severe_gt10/30/50, high_dhw.
    """
    df_raw = pd.read_csv(raw_csv, low_memory=False, na_values=["nd", "ND", "NA", ""])
    df_raw["source_row_id"] = np.arange(1, len(df_raw) + 1)

    for c in GCBD_NUM_COLS:
        if c in df_raw.columns:
            df_raw[c] = pd.to_numeric(df_raw[c], errors="coerce")

    for sc in ["Ecoregion_Name", "Ocean_Name", "Exposure", "Data_Source", "Country_Name"]:
        if sc in df_raw.columns:
            df_raw[sc] = df_raw[sc].astype("string").str.strip()
            df_raw.loc[df_raw[sc].str.lower().isin(["nd", "na", "nan", ""]), sc] = pd.NA

    req_cols = ["Sample_ID", "Site_ID", "Percent_Bleaching", "TSA_DHW", "Ecoregion_Name", "Date_Year"]
    valid_mask = df_raw[req_cols].notna().all(axis=1) & (df_raw["Percent_Bleaching"] >= 0) & (df_raw["Percent_Bleaching"] <= 100)
    df_valid = df_raw[valid_mask].copy()
    df_valid["Sample_ID"] = df_valid["Sample_ID"].astype(np.int64)
    df_valid["Site_ID"] = df_valid["Site_ID"].astype(np.int64)
    df_valid["Date_Year"] = df_valid["Date_Year"].astype(int)

    ledger_rows = []
    primary_rows = []
    sens_mean_rows = []
    conflict_ids = []
    n_collapsed_dups = 0

    for sid, grp in df_valid.groupby("Sample_ID", sort=True):
        row_ids_str = ";".join(str(x) for x in grp["source_row_id"].tolist())
        n_raw = len(grp)
        uniq_bleach = grp["Percent_Bleaching"].dropna().unique()
        if len(uniq_bleach) == 1:
            rep_row = grp.iloc[0].copy()
            status = "retained_unique" if n_raw == 1 else "collapsed_substrate_duplicate"
            if n_raw > 1:
                n_collapsed_dups += (n_raw - 1)
            primary_rows.append(rep_row)
            sens_mean_rows.append(rep_row)
            ledger_rows.append({
                "Sample_ID": int(sid), "Site_ID": int(rep_row["Site_ID"]),
                "Data_Source": str(rep_row.get("Data_Source", "")),
                "Date_Year": int(rep_row["Date_Year"]),
                "Ecoregion_Name": str(rep_row["Ecoregion_Name"]),
                "n_raw_rows": n_raw, "source_row_ids": row_ids_str,
                "bleaching_values": str(round(float(uniq_bleach[0]), 4)),
                "status": status,
                "reason": "single_record" if n_raw == 1 else f"collapsed_{n_raw - 1}_identical_substrate_rows",
            })
        else:
            conflict_ids.append(int(sid))
            mean_row = grp.iloc[0].copy()
            mean_row["Percent_Bleaching"] = float(grp["Percent_Bleaching"].mean())
            sens_mean_rows.append(mean_row)
            b_vals_str = ";".join(str(round(float(v), 4)) for v in sorted(uniq_bleach))
            ledger_rows.append({
                "Sample_ID": int(sid), "Site_ID": int(mean_row["Site_ID"]),
                "Data_Source": str(mean_row.get("Data_Source", "")),
                "Date_Year": int(mean_row["Date_Year"]),
                "Ecoregion_Name": str(mean_row["Ecoregion_Name"]),
                "n_raw_rows": n_raw, "source_row_ids": row_ids_str,
                "bleaching_values": b_vals_str,
                "status": "excluded_conflicting_bleaching",
                "reason": "discrepant_Percent_Bleaching_within_same_Sample_ID_excluded_primary_mean_in_sensitivity",
            })

    def add_target_columns(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy().reset_index(drop=True)
        pb = d["Percent_Bleaching"].values
        # 1: 0%, 2: >0-10%, 3: >10-30%, 4: >30-50%, 5: >50%
        d["bleaching_ordinal_5"] = np.select(
            [pb == 0.0, pb <= 10.0, pb <= 30.0, pb <= 50.0],
            [1, 2, 3, 4],
            default=5,
        ).astype(int)
        d["severe_gt10"] = (pb > 10.0).astype(int)
        d["severe_gt30"] = (pb > 30.0).astype(int)
        d["severe_gt50"] = (pb > 50.0).astype(int)
        d["high_dhw"] = (d["TSA_DHW"].values >= 4.0).astype(int)
        return d

    df_primary = add_target_columns(pd.DataFrame(primary_rows))
    df_sens = add_target_columns(pd.DataFrame(sens_mean_rows))
    df_ledger = pd.DataFrame(ledger_rows)

    assert df_primary["Sample_ID"].is_unique
    assert df_primary["Ecoregion_Name"].isna().sum() == 0
    assert "nd" not in set(df_primary["Ecoregion_Name"].str.lower())

    out_dir.mkdir(parents=True, exist_ok=True)
    df_primary.to_csv(out_dir / "gcbd_clean.csv", index=False)
    df_sens.to_csv(out_dir / "gcbd_conflict_mean_sensitivity.csv", index=False)
    df_ledger.to_csv(out_dir / "gcbd_curation_ledger.csv", index=False)

    gcbd_summary = {
        "raw_rows_total": int(len(df_raw)),
        "valid_complete_rows_pre_dedup": int(len(df_valid)),
        "substrate_duplicates_collapsed": int(n_collapsed_dups),
        "conflicting_sample_ids_excluded": conflict_ids,
        "n_conflicting_sample_ids": len(conflict_ids),
        "primary_unique_surveys": int(len(df_primary)),
        "primary_unique_sites": int(df_primary["Site_ID"].nunique()),
        "primary_named_ecoregions": int(df_primary["Ecoregion_Name"].nunique()),
        "primary_oceans": int(df_primary["Ocean_Name"].nunique()),
        "primary_year_min": int(df_primary["Date_Year"].min()),
        "primary_year_max": int(df_primary["Date_Year"].max()),
        "primary_zero_bleaching_pct": round(float((df_primary["Percent_Bleaching"] == 0).mean() * 100), 4),
        "primary_gt30_prevalence_pct": round(float(df_primary["severe_gt30"].mean() * 100), 4),
        "primary_gt50_prevalence_pct": round(float(df_primary["severe_gt50"].mean() * 100), 4),
        "sensitivity_mean_surveys": int(len(df_sens)),
    }
    return df_primary, df_sens, df_ledger, gcbd_summary


def main():
    print("=== UNIFIED CURATION (SORGHUM + DEDUPLICATED GCBD) ===")
    df_sp, df_sm, h_surf = curate_surface_integrity()
    print(f"  [OK] Surface: {len(df_sp)} spots, {len(df_sm)} cells, 4 manual mean typos flagged")

    df_reg, df_reg_m, h_reg = curate_regrowth(df_sp, df_sm)
    print(f"  [OK] Regrowth: {len(df_reg)} rows (900 R1 segments + 324 R2 Control-blade spots), {len(df_reg_m)} mean sens.")

    df_rz, df_jg, h_rz = curate_rhizome()
    print(f"  [OK] Rhizome: {len(df_rz)} ratings (4 isolates, 3 sequential trials), {len(df_jg)} JG row pairs")

    df_gs6, h_gs6 = curate_gs6()
    print(f"  [OK] GS6: {len(df_gs6)} ratings ({df_gs6['accession'].nunique()} clones)")

    if not RAW_GCBD.exists():
        raise FileNotFoundError(f"Required GCBD raw CSV missing: {RAW_GCBD}")
    _, _, _, g_sum = curate_gcbd_dataframe(RAW_GCBD, OUT_DIR)
    print("  [OK] GCBD summary:", json.dumps(g_sum, indent=2))

    in_hashes = {
        "Three treatments.xlsx": h_surf,
        "Young and old leaves.xlsx": h_reg,
        **h_rz,
        "MATURE.csv": h_gs6,
        "global_bleaching_environmental.csv": sha256_file(RAW_GCBD),
    }
    manifest = {
        "input_sha256": in_hashes,
        "sorghum_accounting": {
            "total_analysis_rows": 3974,
            "unique_source_ratings": 3650,
            "reused_control_blade_spots_in_regrowth_r2": 324,
            "round1_unit": "individual leaf-segment ratings (4 hosts x 5 plants x 3 isolates x 5 leaves x 3 parts)",
            "round2_unit": "individual leaf-spot ratings (Control leaf blades reused from surface assay)",
        },
        "gcbd_lineage": g_sum,
    }
    (OUT_DIR / "curation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[OK] Unified curation complete.")


if __name__ == "__main__":
    main()
