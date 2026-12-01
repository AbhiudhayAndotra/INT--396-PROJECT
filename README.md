# PCA-Based Simplification of Multi-Disciplinary Timetable Constraint Data for Scheduling Scenario Clustering

An end-to-end analytical pipeline that compiles high-dimensional academic timetabling constraints across departments, reduces dimensionality via Principal Component Analysis (PCA) while validating scheduling-conflict signal preservation, and clusters reduced representations to uncover structurally similar scheduling regimes.

## Objectives

1. **Compile** a 30-feature constraint dataset (10 course, 10 faculty, 10 room) for department-term scenarios across 10 departments, keeping conflict outcomes separate from the input features.
2. **Reduce** with PCA, choosing the number of components by Horn's parallel analysis *and* by where cross-validated conflict prediction plateaus (one-standard-error rule). Check retention against a 95% target, with PLS as a supervised benchmark.
3. **Cluster** the reduced scenarios at two levels (macro-regimes and finer archetypes), and validate against true scenario types, full-space clustering, other algorithms, and bootstrap stability.

## Headline results (default run, seed 42)

| | |
| --- | --- |
| Components | **30 → 4** (86.7% reduction); parallel analysis and the conflict-signal plateau both say 4 |
| Conflict signal kept | **95.5%** linear, **100.8%** nonlinear; PCA reaches **97.6%** of supervised PLS |
| Clusters | **2 macro-regimes → 4 archetypes** (97% nested), bootstrap stability 0.85 |
| External check | ARI **0.57** vs. true scenario type, compared with 0.27 vs. department |

## Method notes

- **No leakage:** imputation, scaling and PCA are refit inside each cross-validation training fold (scikit-learn `Pipeline`).
- **Cluster count** comes from Gaussian-mixture BIC (k ≥ 3) with a bootstrap-stability floor of 0.80. Ground-truth labels are only used *after* clustering, for validation; a test enforces this.
- **Limitations:** the data is synthetic and the conflict index is calculated from the features, so compare R² values relative to each other, not as absolutes. See `outputs/report.md` §5.

## Project Structure

- `src/data_generator.py` — Compiles the 30-feature dataset across **Course**, **Faculty** and **Room** domains, plus held-out conflict targets. Supports external CSVs via `--input`.
- `src/pca_pipeline.py` — Standardization, PCA, parallel analysis, leakage-free CV conflict prediction (Ridge, random forest, PLS benchmark), per-component conflict correlation, and per-target retention.
- `src/clustering.py` — k-sweep (silhouette, CH, DB, GMM BIC, bootstrap stability, external ARI); two-level clustering; agreement checks (PCA vs. full space, Ward, GMM); archetype profiling with solver strategies.
- `src/visualization.py` — Seven figures in a warm parchment palette whose colours are checked for colourblind separation; each cluster also has its own marker shape.
- `main.py` — CLI runner that writes CSVs, `pipeline_summary.json`, figures and `outputs/report.md`.
- `serve.py` + `web/index.html` — The "Timetable Scenario Atlas" dashboard (light/dark themes, interactive scenario map, archetype cards, validation views).
- `tests/test_pipeline.py` — 10 tests, including leakage and "ground truth not used for selection" checks.

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

Open the dashboard (after running `main.py`):

```bash
python serve.py        # then visit http://localhost:8501
```

Run tests:

```bash
python -m unittest discover -s tests -v
```
