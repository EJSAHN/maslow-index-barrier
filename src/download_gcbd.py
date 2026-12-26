"""
Download and curate the open-access Global Coral-Bleaching Database (GCBD, 1980-2020)
from BCO-DMO Dataset 773466 (van Woesik & Kratochwill 2022, Scientific Data 9:20, CC-BY 4.0).

Calls the exact shared curation function curate_data.curate_gcbd_dataframe() so that:
  - Missing/unresolved 'nd' ecoregion rows (3 rows) are excluded
  - Exact Reef_Check substrate duplicates (11,179 rows) are collapsed to unique Sample_IDs
  - Conflicting Sample_IDs (8 IDs / 18 rows) are excluded from primary gcbd_clean.csv
    and preserved in gcbd_conflict_mean_sensitivity.csv + gcbd_curation_ledger.csv
  - All 5 analytic target columns (bleaching_ordinal_5, severe_gt10, severe_gt30,
    severe_gt50, high_dhw) are generated identically to curate_data.py.
"""
import argparse
import sys
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "src"
sys.path.insert(0, str(SRC))

from curate_data import curate_gcbd_dataframe

DEFAULT_RAW = BASE / "data_external" / "gcbd" / "global_bleaching_environmental.csv"
CLEAN_DIR = BASE / "data_clean"
BCODMO_URL = "https://datadocs.bco-dmo.org/dataset/773466/file/B11vA82u7y2Owp/global_bleaching_environmental.csv"


def main():
    ap = argparse.ArgumentParser(description="Download and curate GCBD via shared deduplication logic")
    ap.add_argument("--raw-csv", type=Path, default=DEFAULT_RAW, help="Path to official BCO-DMO GCBD CSV")
    ap.add_argument("--url", type=str, default=BCODMO_URL, help="Download URL if --raw-csv does not exist")
    args = ap.parse_args()

    args.raw_csv.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    if not args.raw_csv.exists():
        print(f"Downloading GCBD from {args.url} ...")
        urllib.request.urlretrieve(args.url, args.raw_csv)

    _, _, _, lineage = curate_gcbd_dataframe(args.raw_csv, CLEAN_DIR)
    print(
        f"[OK] Curated GCBD: {lineage['primary_unique_surveys']:,} unambiguous unique surveys "
        f"({lineage['primary_unique_sites']:,} sites, {lineage['primary_named_ecoregions']} ecoregions); "
        f"collapsed {lineage['substrate_duplicates_collapsed']:,} substrate duplicates; "
        f"excluded {lineage['n_conflicting_sample_ids']} conflicting Sample_IDs."
    )


if __name__ == "__main__":
    main()
