# EduStage-Bench: Cross-National Educational Trajectories via Survey-Weighted Optimal Transport and Counterfactual Machine Learning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25616282.svg)](https://doi.org/10.5281/zenodo.25616282)

**Target Venue**: ACM SIGKDD 2027 — Datasets and Benchmarks (D&B) Track (Second / January 2027 Cycle, **Single-Blind** Submission, `\documentclass[sigconf]{acmart}`)

`EduStage-Bench` is an open-source multi-stage educational microdata harmonization benchmark and survey-weighted causal machine learning suite spanning **127,173 respondents across six international public-use microdata waves** and **five archetypal national education systems** (**United States [`USA`], Japan [`JPN`], South Korea [`KOR`], Germany [`DEU`], and Finland [`FIN`]**; extensible via `--countries`):

1. **Stage 1 — Primary Schooling (Grade 4, Age ~10)**: IEA **TIMSS 2015** (`N = 28,044`, `909` schools) & **TIMSS 2019** (`N = 25,032`, `946` schools) Student (`ASG`), Home (`ASH`), and School (`ACG`) context files (`M = 5` Plausible Values, `R = 150` Paired Jackknife Repeated Replicates across 75 zones, $c_{\text{rep}} = 0.5$).
2. **Stage 2 — Secondary Schooling (Age 15)**: OECD **PISA 2018** (`N = 28,697`, `972` schools) & **PISA 2022** (`N = 33,121`, `1,020` schools) Student (`STU_QQQ`) and School (`SCH_QQQ`) microdata (`M = 10` Plausible Values, `R = 80` Fay's Balanced Repeated Replicates, $k = 0.5, c_{\text{rep}} = 0.05$).
3. **Stage 3 — Young Adulthood & Early Career (Ages 16–29, plus 5-Year Birth Cohorts `16–19`, `20–24`, `25–29`)**: OECD **PIAAC Cycle 1 (2012)** (`N = 7,132` young adults, country-specific `JK1`/`JK2`, $R = 45/80$) & **PIAAC Cycle 2 (2022–2023)** (`N = 5,147` young adults, Fay's BRR with `VEFAYFAC` $k = 0.3$, `VENREPS` $R = 44$ in USA and $80$ in peers).

---

## Core Architecture

- **`src/data/` — Checksum-Verified Official PUF Ingestion, Pure-Python SPSS/SAS Readers & Barnard-Rubin Replicate Engine**:
  - `download_microdata.py`: Streams and checksum-verifies (`SHA-256` & `CRC-32`) official IEA (Boston College) and OECD (`webfs.oecd.org`) student and school archives across `--countries` (supporting 30+ joint OECD ISO-3 systems and TIMSS sub-national stem aliases; `data/raw/download_manifest.json`).
  - `spss_reader.py`: Zero-dependency pure-Python SPSS `.sav` (`$FL2` / `$FL3`) binary parser alongside `pandas.read_sas` (`.sas7bdat`).
  - `harmonize.py` & `survey_stats.py`: Preserves all $M$ Plausible Values without pre-averaging, parses per-country `VEMETHOD`/`VENREPS`/`VEFAYFAC` replicate variance factors and design DoF, enforces shared 2-item student-reported SES (`student_ses_z`) equivalence when TIMSS parent questionnaires are unadministered, reconciles 10-level ISCED-2011 (`HISCED`) and 5-tier childhood books scales, separates formal instructional hours from total study hours, and refreshes `croissant.json` SHA-256 checksums.
- **`src/models/` — Three-Pillar Causal & Distributional ML Suite**:
  - `optimal_transport.py`: **Pillar 1** — Origin-Anchored Semi-Relaxed Sinkhorn Optimal Transport ($\tau_{\text{KL}} = 0.50, \varepsilon = 0.05$) and Altschuler-Weed-Rigollet rounded Balanced Sinkhorn (`marginal_err < 10^{-16}`), batch-vectorized across all un-averaged PVs and all active replicate pairs, with 5-year birth-cohort and `Science -> Reading -> Literacy` validations.
  - `counterfactual_dml.py` & `tabular_learners.py`: **Pillar 2** — Pairwise shared-support ($\ge 20\%$ dual coverage) and measurement-aligned school-clustered 5-fold cross-fitted Doubly-Robust DML using all-PV simplex-stacked `EduStage-Ensemble` (`Poly-Ridge + Regularized HistGBDT + TabResAttnNet`), evaluating Neyman-orthogonal outer Hájek score means across two-country replicate weights, Crump `[0.10, 0.90]` overlap-trimmed contrasts, and controlled structural school-lever attributions.
  - `causal_forest_pareto.py`: **Pillar 3** — Origin-threshold subgroup DR CATEs, per-tree cluster-honest `HonestCausalForest` across all $M$ PVs with sparse-BLAS two-country BRR/JRR replicate 95% CI bands, and a de-duplicated 4-Dimensional Pareto Frontier over `10,000` Dirichlet preference draws and `2,000` Monte Carlo Rubin-replicate draws.
- **`src/eval/` — All-PV Predictive Benchmark, Nonparametric DML OVB Bounds & Temporal Stability**:
  - `validation_suite.py`: Compares `HLM` (with country school `ICC`s), `HonestForest`, `TunedMLP`, `TabResAttnNet`, `StochasticGBDT`, `HistGBDT`, and `EduStage-Ensemble` across all $M$ PVs (both Within-Country and Pooled $R^2$); computes **Chernozhukov et al. (2024) nonparametric DML Riesz-representer OVB sensitivity bounds** against non-collinear childhood home literary capital; verifies pre- vs. post-pandemic stability across `TIMSS 2015 vs 2019`, `PISA 2018 vs 2022`, and `PIAAC Cycle 1 vs Cycle 2`.

---

## Clean-Clone One-Command KDD Artifact Reproduction

```bash
pip install -r requirements.txt
chmod +x reproduce.sh
./reproduce.sh
```

---

## Repository Layout

```text
edustage-bench/
├── LICENSE                          # MIT License (code & metadata; raw PUFs governed by IEA/OECD terms)
├── requirements.txt                 # Pinned Python >=3.11 scientific dependencies
├── croissant.json                   # MLCommons Croissant 1.0 descriptor (SHA-256, contentSize, pv_* & w_rep_* fields)
├── .zenodo.json                     # Pre-populated Zenodo archival DOI release metadata
├── reproduce.sh                     # Clean-clone 7-step reproduction script
├── data/
│   ├── raw/download_manifest.json   # SHA-256 & CRC-32 checksum manifest for official IEA/OECD archives
│   └── harmonized/schema_summary.json # Aggregate 6-wave harmonized sample & replicate design summary
├── src/
│   ├── data/                        # download_microdata.py, spss_reader.py, survey_stats.py, harmonize.py
│   ├── models/                      # optimal_transport.py, tabular_learners.py, counterfactual_dml.py, causal_forest_pareto.py
│   ├── eval/                        # validation_suite.py
│   ├── run_all_experiments.py       # Master 6-wave runner emitting outputs/*.json
│   ├── plot_figures.py              # Renders 4 Okabe-Ito vector PDFs in paper/figures/
│   └── generate_latex_tables.py     # Emits exact booktabs rows from outputs/master_results.json
├── tests/                           # Unit, Croissant 1.0, & harmonized microdata regression tests (7/7 OK)
├── outputs/                         # Reproducible JSON logs & generated LaTeX table rows
└── paper/
    ├── main.tex                     # ACM sigconf LaTeX manuscript + Appendix
    ├── main.pdf                     # Official compiled ACM PDF (main body <= 8 pages + References + Appendix)
    ├── build_arxiv_zip.py           # Reproducible arXiv bundle builder (nonacm + precompiled main.bbl)
    ├── arxiv_submission.zip         # Ready-to-upload arXiv preprint source archive
    ├── references.bib               # 45/45 online CrossRef-verified bibliography
    └── figures/                     # fig1..fig4 publication-grade Okabe-Ito vector PDFs
```
