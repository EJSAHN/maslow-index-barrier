# Probabilistic Risk Barrier Framework (`B_k = -ln P_severe`)

A reproducible, estimator-agnostic quantitative ecology pipeline for transforming calibrated tail-event probabilities—derived from ordinal severity ratings or thresholded native continuous measurements—into dimensionless probabilistic risk barriers (`B_k(x) = -ln P(S >= k | x)`, units: nats) and additive log-risk contrasts (`Delta B = B_k(x_2) - B_k(x_1) = -ln(P_2 / P_1)`).

> **Repository name note:** The repository slug `maslow-index-barrier` is retained for URL continuity from an earlier draft in which companion mean ordinal severity (`S_bar`) was informally called the Maslow index. All current outputs use standard statistical notation (`B_k`, `S_bar`, `Delta B`).

## Key Capabilities
- **Estimator-agnostic post-processing layer:** Accepts calibrated probabilities from empirical Jeffreys proportions, Firth bias-reduced penalized logistic regression, cluster-robust generalized linear models (GLMs), convergence-verified generalized estimating equations (GEEs), proportional-odds ordinal cumulative-link models (CLMs), native continuous percentage regressions mapped to exceedance probabilities, calibrated Random Forests, Extra-Trees, Histogram Gradient Boosting (`HistGradientBoosting`), and Stacking Ensembles.
- **Design-aware inference:** Biological-plant, accession-block, trial-block, clone, and reef-site clustered bootstrap confidence intervals (2,000 resamples, seed 2026), exact Clopper–Pearson small-sample and cluster-level any-severe-event zero-event bounds, Firth regression under separation, and multi-level sensitivity audits.
- **Symmetric group-disjoint validation:** Explicit group-disjoint outer and inner cross-validation (`StratifiedGroupKFold` by plant, accession × isolate, or marine ecoregion) with in-pipeline preprocessing, retrospective temporal holdout (`1983–2014` -> `2015–2019` plus unseen-sites-only subset), paired cluster-bootstrap model-comparison CIs, and programmatic overlap audits verifying zero outer and zero inner group overlap (noting this does not alter internal early-stopping partitions inside gradient-boosting estimators).
- **Cross-platform & container specifications:** Deterministic Python scripts plus Conda (`environment.yml`), `pip` (`requirements.txt`, pinned `environment_lock.txt`), Docker (`Dockerfile`), and Apptainer/Singularity (`Apptainer.def`) recipes. *Note:* Container image builds and execution via Docker/Apptainer were not executed on the Windows development workstation and are provided as portable recipes for Linux/HPC clusters.

## Repository Structure
```text
├── protocol/
│   └── analysis_protocol.json              # Frozen analytical protocol and estimand definitions
├── data_clean/                             # Curated Sorghum CSVs (3,650 unique ratings / 3,974 rows)
│                                           # and deduplicated CC-BY 4.0 GCBD CSVs (n = 23,193 surveys)
├── src/
│   ├── run_all.py                          # Fail-closed CLI orchestrator (--mode, --stage)
│   ├── curate_data.py                      # Shared raw-record & GCBD deduplication logic
│   ├── download_gcbd.py                    # BCO-DMO 773466 downloader calling shared GCBD curation
│   ├── analyze_sorghum.py                  # Case Study 1: 4 defense layers + symmetric grouped CV
│   ├── audit_native_scales.py              # Native 1–10 vs harmonized 1–5 scale & trial sensitivity
│   ├── analyze_gcbd_and_scaling.py         # Case Study 2: GCBD (n = 23,193) + 3-run 10^3–10^6 CPU scaling
│   └── generate_figures_and_tables.py      # Single-source-of-truth figures, tables & Supplementary Data S1
├── outputs/
│   ├── sorghum/                            # Case Study 1 statistical tables, 10-decimal OOF predictions & audits
│   ├── gcbd/                               # Case Study 2 benchmarks (17-feat primary + 18-feat ClimSST sens.) & scaling
│   ├── tables/                             # Main Tables 1–3 CSVs & Supplementary_Data_S1.xlsx (31 sheets)
│   ├── figures_main/                       # Main Figs. 1–7 (300 DPI PNG + vector PDF)
│   └── figures_supp/                       # Supplementary Figs. S1–S3 (300 DPI PNG + vector PDF)
├── tests/
│   └── test_barrier_framework.py           # Mathematical, zero-leakage & data-integrity unit tests
├── Dockerfile                              # Linux container recipe
├── Apptainer.def                           # HPC Apptainer/Singularity container recipe
├── environment.yml                         # Conda environment specification
├── requirements.txt                        # Python pip dependencies
├── environment_lock.txt                    # Exact reference package versions
├── CITATION.cff                            # Software citation metadata
├── SHA256SUMS.txt                          # File-level SHA-256 integrity manifest
└── LICENSE                                 # MIT License
```

## Quick Start (Linux / macOS / Windows)

### Option 1: Conda / Python (Offline Clean-Replay)
```bash
conda env create -f environment.yml
conda activate probabilistic-barrier
python -B src/run_all.py --mode clean-replay --stage all
```

### Refreshing GCBD Directly from BCO-DMO (Optional)
```bash
python -B src/download_gcbd.py
python -B src/run_all.py --stage gcbd
python -B src/run_all.py --stage figures
python -B src/run_all.py --stage test
```

### Option 2: Docker (Linux / Cloud)
```bash
docker build -t probabilistic-barrier:v2.0.2 .
docker run --rm -v "$(pwd)/outputs:/opt/probabilistic-barrier/outputs" probabilistic-barrier:v2.0.2 --stage all
```

### Option 3: Apptainer / Singularity (HPC Clusters)
```bash
apptainer build probabilistic-barrier.sif Apptainer.def
mkdir -p ./outputs
apptainer run --bind "$(pwd)/outputs:/opt/probabilistic-barrier/outputs" probabilistic-barrier.sif --stage all
```

## External Dataset Attribution
Case Study 2 uses the open-access **Global Coral-Bleaching Database (GCBD, 1980–2020)** compiled by van Woesik & Kratochwill (2022, *Scientific Data* 9:20, DOI: `10.1038/s41597-022-01121-y`), archived at BCO-DMO Dataset 773466 (DOI: `10.26008/1912/bco-dmo.773466.2`, License: CC-BY 4.0). Deduplicating exact `Sample_ID` Reef_Check substrate rows (11,179 collapsed), excluding 3 unresolved `'nd'` ecoregion rows, and isolating 8 conflicting `Sample_ID`s yields 23,193 unambiguous unique reef surveys (11,043 sites, 113 named ecoregions, 1983–2019).

The analysis uses the database-supplied `Percent_Bleaching` variable. Depending on the source, values include direct percentage estimates, means of reported ranges, and site-level summaries derived from transect observations or bleaching codes. These supplied values retain the measurement conventions of the contributing datasets, as described in the GCBD publication and accompanying BCO-DMO documentation.

## v2.0.2 Correction
The GS6 `k=4` label in Table 1 and Supplementary Data S1 is corrected from `upper-canopy spread` to `spread beyond the basal leaves`. The generating script uses the corrected label. This release also clarifies the provenance of the supplied GCBD bleaching variable. Observations, thresholds, counts, probability and barrier estimates, confidence intervals, model-fitting code, and figure files are unchanged. The frozen analysis protocol remains version 2.0.1.

## License
MIT License. See `LICENSE` for details.
