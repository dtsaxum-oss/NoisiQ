# Examples

Each script is self-contained and writes its figures to `examples/output/` (git-ignored).
They are also executed by the test suite (`tests/test_examples.py`), so they always run
against the current API.

| Script | Shows |
|---|---|
| `01_quickstart.py` | circuit → noise → `simulate` → heatmap, error budget, counts, animation |
| `02_error_propagation.py` | injecting Pauli errors by hand; how gates copy and transform them |
| `03_hardware_noise.py` | device profiles, exact vs Pauli-twirled noise, coherent error build-up |
| `04_dynamical_decoupling.py` | quasi-static detuning and spin-echo / XY4 refocusing |
| `05_repetition_code.py` | mid-circuit measurement, feed-forward corrections, logical error rates |
| `06_showcase.py` | builds the feature-tour page (`output/showcase/index.html`) from `showcase/page.html`; takes about a minute |
| `tour.ipynb` | the same ideas as an interactive notebook |

```bash
python examples/01_quickstart.py
python examples/06_showcase.py     # then open examples/output/showcase/index.html
```
