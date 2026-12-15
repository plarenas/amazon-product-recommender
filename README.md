# Amazon Product Recommendation Study

A course-project portfolio by **Pablo Larenas** ([plarenas](https://github.com/plarenas)), exploring explicit-rating recommendations for electronics through popularity ranking, user-based and item-based collaborative filtering, and matrix factorization.

This repository is a new, reproducible reconstruction of the submitted study. It includes an independent Python implementation, a fictional-data demo, and a critical review of the original experiment. Course templates, teaching materials, real user identifiers, and the original dataset are intentionally excluded.

**Project period:** approximately March 2025. Notebook execution logs include March 23, 2025; the exact submission date is unverified. The public reconstruction was prepared in December 2026 and is not presented as original 2025 code.

**Start with the [public study notebook](notebooks/amazon_recommendation_study.ipynb)** for a readable, executed walkthrough of the analysis, historical findings, and synthetic demo.

## At a glance

- Examined **7,824,482 ratings**; a sequential activity filter retained **65,290 ratings**, **1,540 users**, and **5,689 products** in the archived study.
- Compared neighborhood models and Surprise SVD using RMSE and thresholded precision/recall at 10.
- Identified evaluation weaknesses, inconsistent narrative claims, and the limits of cold-start predictions.
- Added deterministic execution, training-only cross-validation, aggregate reports, and focused correctness tests.

**Skills demonstrated:** Python, exploratory analysis, collaborative filtering, matrix factorization, model evaluation, reproducibility, and responsible data handling. This is educational work, not an Amazon affiliation or production deployment.

## Quick start

Use **Python 3.11**. Installation may require a C/C++ compiler because scikit-surprise includes compiled extensions. On macOS, install Apple's command-line developer tools if compilation fails; on Linux, a C/C++ build toolchain is needed. The pinned environment was validated on macOS arm64 and in Linux CI with Python 3.11; Windows is unverified.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation -r requirements.txt
python -m unittest discover -s tests -v
python -m recommender.experiment --output runs/demo.json
```

On Windows, activate with `.venv\Scripts\activate`. No dataset download, account, or secret is required. The default command creates **600 fictional ratings** and produces metrics and five illustrative recommendations. These demo scores are not Amazon results.

A small, deterministic SVD parameter search is optional:

```bash
python -m recommender.experiment --tune --output runs/demo-tuned.json
```

## Interactive notebook

After the quick-start installation:

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyterlab notebooks/amazon_recommendation_study.ipynb
```

Select the Python kernel from this environment and run all cells. The committed outputs contain only synthetic data and reviewed aggregate results. The notebook is a new public reconstruction, not the original course submission. Its optional real-data section is disabled by default.

For a fresh-kernel execution without opening Jupyter:

```bash
python scripts/execute_notebook.py
```

This saves a new executed copy under ignored `runs/`. CI also executes the notebook. The notebook requirements pin the main Jupyter packages; their transitive dependencies are not fully locked.

## Historical results

The following numbers were transcribed from **saved execution outputs**, not from narrative comparison tables. They describe the archived evaluation, whose limitations matter when interpreting the scores.

| Model | RMSE | Precision@10 | Recall@10 | F1* |
|---|---:|---:|---:|---:|
| User KNN, cosine, k=40 / min_k=1 | 0.9265 | 0.825 | 0.749 | 0.785 |
| User KNN, selected k=60 / min_k=4 | 0.9268 | 0.825 | 0.749 | 0.785 |
| Item KNN, cosine, k=60 / min_k=4 | 0.9272 | 0.825 | 0.749 | 0.785 |
| Item KNN, selected MSD, k=30 / min_k=6 | 0.9271 | 0.825 | 0.749 | 0.785 |
| SVD, default parameters, seed=1 | **0.8887** | 0.814 | 0.733 | 0.771 |
| SVD, selected parameters | 0.8893 | 0.821 | 0.741 | 0.779 |

\* Harmonic mean of macro-averaged precision and recall, after rounding each to three decimals. It is not the average of per-user F1 scores. Relevant and recommended ratings use a threshold of 3.5; ranking is restricted to each user's observed test ratings.

**Interpretation:** default SVD had the lowest recorded RMSE. The selected SVD configuration improved precision and recall, but did **not** improve RMSE. No conversion, revenue, retention, or production impact was measured. All six models’ displayed metrics were reproduced locally from the supplied raw file. The reconstructed historical split has **99.9745% unknown test-item ratings**, which substantially limits the interpretation. See [methodology and corrections](docs/METHODOLOGY.md) and [validation](docs/VALIDATION.md).

## Run with your own authorized data

Obtain the appropriate dataset independently and check its terms. The archive resembles the **2014 Electronics ratings-only** dataset listed by [McAuley Lab](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html); matching dimensions do not establish a verified chain of custody or redistribution permission. Do not substitute the 2018 release and expect the same results.

Place your local file under `data/` (ignored by Git). Raw CSV has **no header**, with columns `user_id,product_id,rating,timestamp`. Timestamps are ignored. No data are downloaded or uploaded by the program.

```bash
# Reconstruct the archived split and six recorded model configurations.
python -m recommender.experiment --data data/ratings_Electronics.csv \
  --mode historical --output runs/historical.json

# New shuffled evaluation on the same activity-selected cohort.
python -m recommender.experiment --data data/ratings_Electronics.csv \
  --mode revised --tune --output runs/revised.json
```

For an already prepared CSV with the exact header `user_id,prod_id,rating`, add `--format processed`; this skips activity filtering. Historical reproduction requires the same records **and row order**. The original grid searches are not rerun: historical mode uses their saved selected parameters. The new tuning option uses a smaller grid on training data only.

Reports contain aggregate metrics, unknown-user/item fractions, input SHA-256, and package versions. Real identifiers and absolute input paths are not exported. Full-data runs need more time and memory than the demo; item-neighborhood similarity storage grows quadratically with item count.

## Repository guide

| Path | Purpose |
|---|---|
| [Study notebook](notebooks/amazon_recommendation_study.ipynb) | Executed analysis, demo, historical evidence, and optional local reproduction |
| `recommender/data.py` | Validate local data, sequential activity filtering, fictional demo |
| `recommender/experiment.py` | Models, split protocols, training-only tuning, report generation |
| `recommender/metrics.py` | Explicit metric definitions and zero-denominator handling |
| `tests/` | Hand-calculated metrics, filtering, leakage boundary, unknown items, recommendations |
| `reports/` | Reviewed aggregate validation outputs; no source records |
| [Methodology](docs/METHODOLOGY.md) | Original protocol, corrected interpretations, remaining limitations |
| [Provenance](docs/PROVENANCE.md) | Authorship evidence, chronology, exclusions, and rights |
| [Validation](docs/VALIDATION.md) | What was actually executed and verified |

## Limitations and next steps

The historical split preserves input order and the original tuning used the full cohort, including eventual test ratings. Historical scores are therefore not a clean estimate of generalization. The revised mode isolates tuning to training data, but still uses an activity-selected cohort and a random interaction split; it does not simulate future behavior or remove selection bias. Evaluation only ranks observed held-out ratings, not the full product catalog. A missing user-item interaction is not itself proof of a new user or product. Future work should add temporal validation, catalog-wide ranking, and explicit warm/cold-start slices.

## Attribution and contributions

Pablo Larenas identifies the supplied archive as his course project. The archive contains completed work alongside instructor-provided scaffolding; it does not independently establish sole authorship of every cell. This public code and documentation were newly prepared with AI assistance for reproducibility and publication. [Provenance](docs/PROVENANCE.md) distinguishes those contributions.

The MIT license applies to the new repository code and documentation, excluding third-party rights, linked datasets, and omitted course materials. Do not contribute private data, course handouts, secrets, or identifiable review records. Run the tests and describe any change to the evaluation protocol when proposing improvements.
