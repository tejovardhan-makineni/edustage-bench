#!/usr/bin/env python3
"""Build a standalone, verified arXiv LaTeX submission archive (paper/arxiv_submission.zip).

Converts `\\documentclass[sigconf]{acmart}` to `\\documentclass[sigconf,nonacm]{acmart}`
for arXiv preprint compliance (without modifying `paper/main.tex` or `paper/main.pdf`,
which remain formatted for ACM SIGKDD 2027 OpenReview), precompiles `main.bbl` via
`tectonic --keep-intermediates`, verifies standalone `.bbl`-only compilation, and writes
`paper/arxiv_submission.zip`.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
OUT_ZIP = PAPER_DIR / "arxiv_submission.zip"


def build_arxiv_bundle() -> Path:
    tectonic = shutil.which("tectonic") or "/opt/homebrew/bin/tectonic"
    if not Path(tectonic).exists():
        raise RuntimeError("tectonic binary not found; install tectonic to build arxiv_submission.zip")

    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    if r"\documentclass[sigconf]{acmart}" not in main_tex:
        raise RuntimeError("Expected \\documentclass[sigconf]{acmart} in paper/main.tex")

    arxiv_tex = main_tex.replace(
        r"\documentclass[sigconf]{acmart}",
        r"\documentclass[sigconf,nonacm]{acmart}",
        1,
    )

    pdf_figures = sorted((PAPER_DIR / "figures").glob("*.pdf"))
    if not pdf_figures:
        raise RuntimeError("No vector PDF figures found in paper/figures/*.pdf")

    with tempfile.TemporaryDirectory(prefix="edustage_arxiv_") as tmp:
        tmp_path = Path(tmp)
        build_dir = tmp_path / "build"
        verify_dir = tmp_path / "verify"
        (build_dir / "figures").mkdir(parents=True)
        (verify_dir / "figures").mkdir(parents=True)

        (build_dir / "main.tex").write_text(arxiv_tex, encoding="utf-8")
        shutil.copy2(PAPER_DIR / "references.bib", build_dir / "references.bib")
        for fig in pdf_figures:
            shutil.copy2(fig, build_dir / "figures" / fig.name)
            shutil.copy2(fig, verify_dir / "figures" / fig.name)

        subprocess.run(
            [tectonic, "--keep-intermediates", "main.tex"],
            cwd=build_dir,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        bbl_path = build_dir / "main.bbl"
        if not bbl_path.exists():
            raise RuntimeError("tectonic did not emit main.bbl")

        # Verify standalone compilation using ONLY main.tex + main.bbl + figures/*.pdf (no .bib)
        (verify_dir / "main.tex").write_text(arxiv_tex, encoding="utf-8")
        shutil.copy2(bbl_path, verify_dir / "main.bbl")
        subprocess.run(
            [tectonic, "main.tex"],
            cwd=verify_dir,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if not (verify_dir / "main.pdf").exists():
            raise RuntimeError("Standalone arXiv verification build failed to produce main.pdf")

        with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(verify_dir / "main.tex", arcname="main.tex")
            zf.write(verify_dir / "main.bbl", arcname="main.bbl")
            for fig in pdf_figures:
                zf.write(verify_dir / "figures" / fig.name, arcname=f"figures/{fig.name}")

    size_kb = OUT_ZIP.stat().st_size / 1024.0
    print(f"[OK] Built verified arXiv bundle: {OUT_ZIP} ({size_kb:.1f} KiB)")
    return OUT_ZIP


if __name__ == "__main__":
    build_arxiv_bundle()
