"""
Unified cross-platform CLI entry point for the Probabilistic Risk Barrier pipeline.

Usage:
  python -B src/run_all.py --mode clean-replay --stage all       # Full replay from data_clean/ (default)
  python -B src/run_all.py --mode raw-to-output --stage all      # Curate raw spreadsheets + GCBD, then full replay
  python -B src/run_all.py --stage sorghum                       # Case Study 1 + native 1-10 scale audit
  python -B src/run_all.py --stage gcbd                          # Case Study 2 (GCBD) + CPU scaling benchmark
  python -B src/run_all.py --stage figures                       # Regenerate all figures, tables & Supp Data S1
  python -B src/run_all.py --stage test                          # Run mathematical & data-integrity unit tests

Fail-closed behavior:
  Every stage verifies required input files before execution and exits nonzero (code 2) if any required
  input is missing. No stage silently skips missing prerequisites.
"""
import argparse
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "src"


def require_files(rel_paths: list, hint: str):
    missing = [p for p in rel_paths if not (BASE / p).exists()]
    if missing:
        print(f"[ERROR] Missing required input file(s): {missing}", file=sys.stderr)
        print(f"[HINT]  {hint}", file=sys.stderr)
        sys.exit(2)


def run_step(script_path: Path):
    print(f"\n>>> Running {script_path.relative_to(BASE)}")
    res = subprocess.run([sys.executable, "-B", str(script_path)], cwd=str(BASE))
    if res.returncode != 0:
        print(f"[ERROR] Step failed with exit code {res.returncode}: {script_path.name}", file=sys.stderr)
        sys.exit(res.returncode)


def main():
    ap = argparse.ArgumentParser(description="Probabilistic Risk Barrier Pipeline")
    ap.add_argument("--mode", choices=["clean-replay", "raw-to-output"], default="clean-replay")
    ap.add_argument("--stage", choices=["all", "curate", "sorghum", "gcbd", "figures", "test"], default="all")
    args = ap.parse_args()

    if args.stage == "test":
        run_step(BASE / "tests" / "test_barrier_framework.py")
        return

    if args.stage == "curate" or (args.stage == "all" and args.mode == "raw-to-output"):
        require_files(
            ["data_external/gcbd/global_bleaching_environmental.csv"],
            "Place raw spreadsheets in data_raw/sorghum/ and raw GCBD CSV in data_external/gcbd/ (or run src/download_gcbd.py).",
        )
        run_step(SRC / "curate_data.py")

    if args.stage in {"all", "sorghum"}:
        require_files(
            [
                "data_clean/surface_spots_clean.csv",
                "data_clean/surface_plant_means_clean.csv",
                "data_clean/regrowth_spots_clean.csv",
                "data_clean/regrowth_r2mean_sensitivity.csv",
                "data_clean/rhizome_all4_clean.csv",
                "data_clean/rhizome_jg_paired_clean.csv",
                "data_clean/gs6_mature_clean.csv",
            ],
            "Ensure curated sorghum CSVs exist in data_clean/ (or run --mode raw-to-output).",
        )
        run_step(SRC / "analyze_sorghum.py")
        run_step(SRC / "audit_native_scales.py")

    if args.stage in {"all", "gcbd"}:
        require_files(
            [
                "data_clean/gcbd_clean.csv",
                "data_clean/gcbd_conflict_mean_sensitivity.csv",
            ],
            "Run 'python -B src/download_gcbd.py' to download and curate BCO-DMO Dataset 773466 (CC-BY 4.0).",
        )
        run_step(SRC / "analyze_gcbd_and_scaling.py")

    if args.stage in {"all", "figures"}:
        require_files(
            [
                "outputs/sorghum/sorghum_master_results.json",
                "outputs/sorghum/round1_native10_summary.json",
                "outputs/sorghum/rhizome_trial_batch_sensitivity.json",
                "outputs/gcbd/gcbd_master_results.json",
                "outputs/gcbd/gcbd_climsst_input_qc_audit.json",
                "outputs/gcbd/gcbd_climsst_sensitivity_comparison.csv",
                "outputs/gcbd/gcbd_spatial_oof_predictions.csv",
                "outputs/gcbd/gcbd_temporal_predictions.csv",
            ],
            "Run --stage sorghum and --stage gcbd before --stage figures.",
        )
        run_step(SRC / "generate_figures_and_tables.py")

    if args.stage == "all":
        run_step(BASE / "tests" / "test_barrier_framework.py")
    print("\n[OK] Pipeline completed cleanly.")


if __name__ == "__main__":
    main()
