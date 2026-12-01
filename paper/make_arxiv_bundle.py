"""Package the paper sources for arXiv: python paper/make_arxiv_bundle.py

Run `latexmk -pdf main.tex` first so that main.bbl exists (arXiv does not run BibTeX).
Writes paper/noisiq-arxiv.tar.gz and test-compiles it in a scratch directory.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["main.tex", "main.bbl", "refs.bib"]
DIRS = ["figures", "generated"]
OUT = HERE / "noisiq-arxiv.tar.gz"


def main() -> None:
    bbl, tex = HERE / "main.bbl", HERE / "main.tex"
    if not bbl.exists() or bbl.stat().st_mtime < tex.stat().st_mtime:
        sys.exit("main.bbl is missing or older than main.tex; run `latexmk -pdf main.tex` first.")
    with tarfile.open(OUT, "w:gz") as tar:
        for f in FILES:
            tar.add(HERE / f, arcname=f)
        for d in DIRS:
            for p in sorted((HERE / d).iterdir()):
                if p.suffix in {".pdf", ".tex"}:  # facts.json is not needed by LaTeX
                    tar.add(p, arcname=f"{d}/{p.name}")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")

    # Test-compile the bundle the way arXiv does (pdflatex, no bibtex).
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(OUT) as tar:
            tar.extractall(tmp, filter="data")
        for _ in range(2):
            run = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=tmp,
                capture_output=True,
                text=True,
            )
            if run.returncode != 0:
                sys.exit("bundle does not compile:\n" + run.stdout[-3000:])
        shutil.copy(Path(tmp) / "main.pdf", HERE / "arxiv-check.pdf")
    print("bundle compiles; preview written to paper/arxiv-check.pdf")


if __name__ == "__main__":
    main()
