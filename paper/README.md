# NoisiQ paper (arXiv preprint)

Sources of *NoisiQ: an open-source library for noise-aware simulation and visualization of
quantum circuits*, describing NoisiQ 0.3.0.

| Path | Contents |
|---|---|
| `main.tex` | the paper (RevTeX 4.2, two-column) |
| `refs.bib` | bibliography; every entry was checked against its DOI or arXiv record in November 2026 |
| `make_figures.py` | regenerates every figure, table and number in the paper |
| `figures/` | figures included by `main.tex` (generated) |
| `generated/numbers.tex` | `\newcommand` macros for every simulated number quoted in the text (generated) |
| `generated/profiles.tex` | the hardware-profile table, read from the live registry (generated) |
| `generated/facts.json` | the same numbers in machine-readable form (generated) |
| `make_arxiv_bundle.py` | packages the sources for upload to arXiv |

## Rebuild

From the repository root, with NoisiQ installed in development mode (`pip install -e ".[dev]"`):

```bash
python paper/make_figures.py          # all figures and numbers (~10 min; seeded)
python paper/make_figures.py fig_dd   # or only some steps, e.g. fig_ghz fig_qft
cd paper && latexmk -pdf main.tex
```

Simulations are seeded, so a rerun reproduces the paper exactly for a given NoisiQ version.
The timings in the performance figure depend on the machine.

When the library changes (for example a hardware profile is updated), rerun
`make_figures.py` before rebuilding: the profile table and the quoted numbers update
automatically, but check that the prose around them still holds.

## Submit to arXiv

```bash
cd paper && latexmk -pdf main.tex     # produces main.bbl, which arXiv needs
python make_arxiv_bundle.py           # writes paper/noisiq-arxiv.tar.gz
```

Upload `noisiq-arxiv.tar.gz` on the arXiv submission page. The bundle contains `main.tex`,
`main.bbl`, `refs.bib`, `figures/` and `generated/`.
