# Methodology and interpretation

## Archived study

1. Read explicit ratings in the range 1–5 and discard timestamps.
2. Keep users with at least 50 ratings in the raw data (125,871 surviving rows).
3. Within those rows, keep products with at least five ratings (65,290 rows, 1,540 users, 5,689 products).
4. Explore rating and interaction distributions; rank products by average rating subject to strict interaction cutoffs (more than 50 or more than 100 in the two examples).
5. Encode identifiers; use Surprise's 70/30 train/test split with `shuffle=False`. The `random_state=42` setting does not randomize an unshuffled split.
6. Fit user KNN, item KNN, and biased SVD. The archived searches use three-fold CV over the **whole filtered dataset**, including ratings later used in the test set.
7. Evaluate RMSE plus thresholded precision/recall at 10 and the harmonic mean of their macro averages. Predict example interactions and discuss recommendations.

The filter is sequential, not iterative. Some users have fewer than 50 retained interactions after the item filter; the stored output shows a final minimum of one.

## Reconstructed configurations

| Configuration | Executable notebook cell index (zero-based) | Parameters |
|---|---:|---|
| User KNN | 103 | cosine, user-based, k=40, min_k=1 |
| Selected user KNN | 123 | cosine, user-based, k=60, min_k=4 |
| Item KNN | 146 | cosine, item-based, k=60, min_k=4 |
| Selected item KNN | 163 | MSD, item-based, k=30, min_k=6 |
| SVD | 187 | defaults, random_state=1 |
| Selected SVD | 205 | n_epochs=50, lr_all=0.005, reg_all=0.4, random_state=1 |

The separate command-line pipeline in historical mode uses these configurations and preserves row order. String IDs can be passed directly to Surprise; the reconstruction omits label encoding because its internal mapping depends on interaction order, not the arbitrary label values. Historical mode preserves the original rounding convention. It does not rerun the costly original searches or promise identical search winners: their folds and some estimator initializations were not fully seeded.

## Corrections to the archived narrative

- **Lowest RMSE:** default SVD scored 0.8887; selected SVD scored 0.8893. The statement that selected SVD achieved the lowest error is contradicted by saved outputs.
- **User-KNN discrepancy:** a narrative table says 0.9267; the executable cell output records 0.9268. This repository prioritizes the output.
- **Item-KNN parameters:** the baseline narrative says MSD, k=30/min_k=6, but the executed baseline code uses cosine, k=60/min_k=4. The reconstruction follows the code.
- **F1 comparison:** 0.771 is lower than 0.785; the narrative incorrectly calls it higher in one place.
- **Cold start:** an unrated user-item pair is not necessarily a new user or a new product. Returning a prediction without an exception is not evidence of accuracy. Some narrative example predictions also disagree with their preceding outputs, so they are not reproduced as results.
- **SVD:** Surprise's implementation learns a biased factor model from observed ratings; it is not a direct dense-matrix decomposition requiring every rating to be present. Unknown entities receive fallback terms as described in the [official algorithm documentation](https://surprise.readthedocs.io/en/stable/matrix_factorization.html).
- **Business value:** engagement, conversion, and retention suggestions were hypothetical. None were measured.

## Why the historical numbers need caution

The reconstructed ordered split places 99.9745% of test ratings on products outside the training catalog; the aggregate report records this fraction. KNN can then fall back to the training global mean, explaining similar model scores without establishing equally strong personalization. The full-dataset grid search also contaminates the nominal holdout. Historical numbers describe this particular procedure, not a trustworthy production benchmark.

The metric implementation ranks only the held-out **observed ratings** for each user. Within the top ten, predicted scores below 3.5 are not counted as recommendations. Relevant items have an actual rating of at least 3.5. Users with no relevant items or no qualifying recommendations contribute zero. Thus the precision denominator may be less than ten. This metric is not catalog-wide precision@10, nor a click/conversion metric.

## Revised public evaluation

The default revised mode uses a shuffled 70/30 interaction split with seed 42. It compares a training-only item-mean baseline with user KNN, item KNN, and SVD. The KNN configurations are retained for transparency, not asserted to be independently optimized. Optional `--tune` evaluates a small SVD grid with three-fold shuffled CV, seed 42, using **only training rows**. All final models are fitted on the outer training partition and evaluated on the untouched outer test partition.

The new baseline predicts a training item mean, falling back to the training global mean for an unknown item. It is distinct from the original descriptive popularity ranking, which was not given a held-out benchmark in the archived output.

Revised results must not be substituted for the historical scores. Remaining limits include activity selection using the full cohort, random interaction rather than temporal splitting, observed-only ranking, no uncertainty intervals, and inherited modeling choices informed by the old study. Production claims require a fresh dataset/protocol, time-aware evaluation, explicit catalog candidate selection, and warm/cold-start breakdowns. The revised demo is evidence of execution, not real-world recommendation quality.

## References

- [Surprise: model selection](https://surprise.readthedocs.io/en/stable/model_selection.html)
- [Surprise: KNN algorithms](https://surprise.readthedocs.io/en/stable/knn_inspired.html)
- [Surprise: matrix factorization](https://surprise.readthedocs.io/en/stable/matrix_factorization.html)
- [Amazon dataset listing, McAuley Lab](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html)
