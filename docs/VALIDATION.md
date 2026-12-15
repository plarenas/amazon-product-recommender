# Validation record

Validation performed on December 15, 2026, using the supplied archive locally. Source data were not uploaded.

## Environment and execution

- macOS arm64; Python 3.11.15.
- Fresh virtual environment with the pinned build and runtime dependency files.
- Dependency consistency check passed.
- Eight correctness tests passed: sequential filtering, invalid ratings/duplicates, deterministic synthetic data, hand-calculated metrics, zero-denominator metrics, training-only tuning boundary, ordered-split unknown products, and recommendation exclusions.
- The 600-rating synthetic demo and its optional training-only SVD search both completed.
- Historical reconstruction ran from the original raw CSV and reproduced all six models' RMSE, precision, recall, and F1 values at the archived display precision (four decimals for RMSE; three for the others).
- Revised evaluation and training-only tuning ran on the supplied intermediate CSV (65,290 ratings). These are new results, not historical claims.

## Historical reconstruction

The raw file contained 7,824,482 rows. Filtering retained 125,871 after the user filter and 65,290 after the item filter, with 1,540 users and 5,689 items. The unshuffled split used 45,703 training and 19,587 test ratings.

**99.9745% of test ratings concerned items absent from training.** This explains why near-identical KNN scores should not be interpreted as equally strong personalized recommendation performance. SVD returning a numeric estimate does not establish successful cold-start personalization.

The new aggregate report is [historical-reproduction.json](../reports/historical-reproduction.json). It includes the input SHA-256 so a lawful holder of the same file can check input identity; it contains no source records.

## Revised evaluation (new experiment)

The table below describes the new shuffled holdout and must not be presented as a March 2025 result. Scores are rounded here; the JSON retains full precision. The metric remains observed-rating, thresholded ranking as explained in [methodology](METHODOLOGY.md).

| Model | RMSE | Precision@10 | Recall@10 | F1 of macro averages |
|---|---:|---:|---:|---:|
| item_mean_baseline | 0.9688 | 0.864 | 0.793 | 0.827 |
| user_knn | 1.0250 | 0.860 | 0.783 | 0.820 |
| item_knn | 0.9767 | 0.834 | 0.791 | 0.812 |
| svd | 0.8989 | 0.860 | 0.797 | 0.827 |
| svd_train_cv | 0.8904 | 0.862 | 0.800 | 0.830 |

Unknown users: 0.0000% of test ratings. Unknown items: 0.0000%. The SVD CV input contained 45,703 training ratings.

See [revised-evaluation.json](../reports/revised-evaluation.json) for parameters and exact values. The archived intermediate file has been supplied locally rather than distributed. To regenerate from the raw file, use the revised-mode command in the README.

## Public demo reports

- [demo.json](../reports/demo.json): fictional data, no tuning.
- [demo-tuned.json](../reports/demo-tuned.json): fictional data with the small training-only SVD search.

Synthetic outputs demonstrate that the pipeline runs; they are not evidence of real-product quality. The new item-mean baseline is not an archived course benchmark.

## Publication checks and limits

The outgoing Git files were reviewed for source-data identifiers, private paths, email addresses, credential patterns, unresolved scaffold placeholders, and excluded formats. The later PLC edition received the additional checks below. Git commit attribution uses the owner's GitHub no-reply address.

An automated GitHub Actions workflow runs the tests and synthetic tuned demo on Linux after publication. Its live status is visible in the repository's Actions tab; this document records local validation, not a promise that every future workflow passes. The original full grid searches, original notebooks as-is, temporal validation, catalog-wide ranking, and business outcomes were not reproduced or validated.

## Separate synthetic notebook validation

The synthetic demo notebook executed all nine code cells successfully in a fresh Python kernel. Its saved outputs contain only synthetic interactions and reviewed aggregate tables; the optional local-data branch was disabled. Notebook requirements passed the dependency consistency check. CI now includes fresh-kernel notebook execution in addition to the existing tests and demo.

## PLC submission validation

The public PLC edition passed notebook format validation. Its code cells ran sequentially as Python in an isolated local project directory with the supplied 7,824,482-row CSV. Preprocessing produced a byte-for-byte match to the archived intermediate CSV. The six fitted model configurations reproduced all 24 displayed metric values. The run used the sorted-label fallback. The optional plotting packages, scikit-learn encoder path and three full parameter searches were not exercised in this check.

The seven retained figures were visually reviewed for identifying labels and compared with the saved image data. Historical tables and conclusions remain part of the original analysis. Where prose conflicts with execution output, refer to the [review](METHODOLOGY.md). GitHub Actions runs the synthetic demo and tests. The private ratings file stays local.
