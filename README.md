# Amazon Electronics Product Recommender

**Pablo Larenas** · Applied data science coursework · Around March 2025

**[Read my full project notebook (PLC)](notebooks/PLC%20-%20Project_%20Amazon%20Product%20Recommendation%20System%20Full%20Code.ipynb)**  ·  [Run the synthetic demo](notebooks/amazon_recommendation_study.ipynb)

How can an online store recommend electronics to a customer using only their previous product ratings?

I tackled this question in a practical recommendation systems assignment. The course supplied the business brief, the ratings file, a notebook template and a set of questions. In the scenario, I took the role of a data science manager at Amazon. My task was to analyze how customers rated products, compare recommendation methods and advise the team on which approach to pursue.

I completed the full-code version in Python. My notebook shows how I prepared the data, explored rating patterns, trained and tuned models, inspected individual predictions and explained my recommendation.

## What I found

**How much data could I use for collaborative filtering?** I started with 7,824,482 ratings. I kept users with at least 50 ratings, then products with at least five ratings among those users. That left **65,290 ratings from 1,540 users across 5,689 products**. These filters focus the analysis on active reviewers and more frequently rated items.

**Can popular products serve as a starting point?** I ranked products by average rating and compared top-five lists using two cutoffs, more than 50 and more than 100 ratings. Five-star reviews accounted for 36,315 of the 65,290 retained ratings. The counts helped distinguish a high average backed by many reviews from one based on fewer observations.

**Which model predicted ratings most accurately?** I compared user-based and item-based nearest neighbors with SVD matrix factorization. I used three-fold grid searches to explore model settings and evaluated the candidates on a 70/30 split.

| Course experiment | RMSE ↓ | Precision@10 | Recall@10 | F1 |
|---|---:|---:|---:|---:|
| User KNN · cosine | 0.9265 | 0.825 | 0.749 | 0.785 |
| User KNN · selected settings | 0.9268 | 0.825 | 0.749 | 0.785 |
| Item KNN · cosine | 0.9272 | 0.825 | 0.749 | 0.785 |
| Item KNN · selected settings | 0.9271 | 0.825 | 0.749 | 0.785 |
| SVD · default settings | **0.8887** | 0.814 | 0.733 | 0.771 |
| SVD · selected settings | 0.8893 | 0.821 | 0.741 | 0.779 |

I recommended pursuing SVD. The saved results show a trade-off within that family. Default SVD had the lowest rating error, while the selected settings improved precision and recall. The ranking metrics consider only observed test ratings and use a 3.5-star threshold. [Metric definitions and model settings](docs/METHODOLOGY.md)

## Follow-up evaluation

A later review uncovered a limitation in my original experiment. Keeping the file in its original order put **19,582 of 19,587 test ratings** on products absent from training. The original grid searches also included the eventual test rows. This limits what the comparison can tell us about personalization.

A separate experiment shuffled the split and restricted SVD tuning to the training set. Under that protocol, the selected SVD model reached **0.8904 RMSE**, compared with **0.9688** for a training-only item-mean baseline. Both scores come from the later evaluation. [See the full comparison and validation notes](docs/VALIDATION.md)

## Data source

I used the Amazon Electronics ratings file supplied for the assignment. Its four fields and 7,824,482 rows match the **Electronics → ratings only** subset of the [2014 Amazon product data published by Julian McAuley at UC San Diego](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html). The collection is publicly listed for research and classroom projects. The course file contains user ID, product ID, rating and timestamp. I used the first three fields.

The repository links to the public source and keeps individual rating records out of Git. To reproduce the course analysis, use the 2014 ratings-only version in its original order. The 5-core subset and later releases have different records.

## Run the project

The [PLC notebook](notebooks/PLC%20-%20Project_%20Amazon%20Product%20Recommendation%20System%20Full%20Code.ipynb) includes saved charts and results that you can read directly on GitHub. The [companion demo](notebooks/amazon_recommendation_study.ipynb) runs with 600 fictional ratings and requires no downloads of customer data.

Use Python 3.11 and a C/C++ build toolchain for scikit-surprise. From the repository root, run the following commands.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install -r requirements-notebook.txt
python -m unittest discover -s tests -v
python -m jupyterlab notebooks/amazon_recommendation_study.ipynb
```

For the full course notebook, place the headerless CSV at `data/raw/ratings_Electronics.csv` and run these commands in the same environment.

```bash
python -m pip install -r requirements-plc.txt
python -m jupyterlab "notebooks/PLC - Project_ Amazon Product Recommendation System Full Code.ipynb"
```

The course notebook loads the entire CSV into memory. Its intermediate file goes into `runs/plc/`. The original grid searches are expensive and disabled by default. The saved configurations run directly. Local runs may display customer and product identifiers, so keep the resulting outputs private.

<details>
<summary>Command-line experiments and tests</summary>

```bash
# Run the synthetic example and its training-only SVD search
python -m recommender.experiment --tune --output runs/demo.json
python scripts/execute_notebook.py

# Reproduce the six course configurations, then run the follow-up experiment
python -m recommender.experiment --data data/raw/ratings_Electronics.csv --mode historical --output runs/historical.json
python -m recommender.experiment --data data/raw/ratings_Electronics.csv --mode revised --tune --output runs/revised.json
```

The command-line pipeline also accepts a prefiltered file with the header `user_id,prod_id,rating` via `--format processed`. See [data processing](recommender/data.py), [experiments](recommender/experiment.py), [metrics](recommender/metrics.py) and [tests](tests/).

</details>

## About this edition

The PLC notebook is my course work. Its public edition keeps my analysis, seven original figures and written conclusions, with later review notes clearly labeled. The synthetic demo, reproducibility tools and follow-up evaluation were added with AI assistance in December 2026. [Publication history and credits](docs/PROVENANCE.md)
