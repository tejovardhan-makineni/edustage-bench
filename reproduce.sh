#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# EduStage-Bench & Counterfactual Policy Transport — Full KDD 2027 Reproduction
# Safe for clean standalone clones (zero pre-cached Parquet assumptions).
# ==============================================================================
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_edustage"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
mkdir -p "${MPLCONFIGDIR}"

echo "[1/7] Running synthetic core statistical, optimal-transport, and causal-ML unit tests..."
python3 -m unittest tests/test_edustage_core.py -v

echo "[2/7] Verifying / downloading official IEA TIMSS and OECD PISA/PIAAC microdata..."
python3 src/data/download_microdata.py

echo "[3/7] Harmonizing multi-stage schemas & building Rubin-BRR/JRR replicate tables..."
python3 src/data/harmonize.py

echo "[4/7] Verifying harmonized Parquet invariants, replicate factors, and non-null coverage..."
python3 -m unittest tests/test_harmonized_integrity.py -v

echo "[5/7] Executing 3-pillar modeling, counterfactual DML, Pareto, and validation suites..."
python3 src/run_all_experiments.py

echo "[6/7] Generating deterministic LaTeX tables and Okabe-Ito vector PDF figures..."
python3 src/generate_latex_tables.py
python3 src/plot_figures.py

echo "[7/7] Compiling Official ACM Manuscript & Building Verified arXiv Bundle..."
if command -v tectonic >/dev/null 2>&1; then
  (cd paper && tectonic main.tex)
elif [ -x /opt/homebrew/bin/tectonic ]; then
  (cd paper && /opt/homebrew/bin/tectonic main.tex)
elif command -v pdflatex >/dev/null 2>&1; then
  (cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex)
fi
python3 paper/build_arxiv_zip.py

echo "[DONE] Full reproduction complete. Outputs in outputs/, paper/main.pdf, and paper/arxiv_submission.zip."
