# Provenance, authorship, and publication scope

## Evidence and attribution

The owner, Pablo Larenas (`plarenas`), supplied an archive and described it as his recommendation-systems course project from approximately March 2025. The completed notebook is named `PLC - Project_ Amazon Product Recommendation System Full Code.ipynb` and contains 220 cells. Saved log output records execution on March 23, 2025. These logs and archive timestamps support an approximate period; they do not prove the submission date, grade, or independent authorship of every cell.

The archive also contains full-code and low-code learner notebooks. A direct comparison found 66 of the 220 completed-notebook cells to have exactly the same source text as a cell in the full-code learner template. Other cells may adapt that template, and a nonmatching cell is not proof of original authorship. No explicit author declaration, contribution history, or redistribution license was found in the supplied project. The account profile identifies Pablo Larenas, but that alone does not authenticate the historical artifact.

The completed artifact demonstrates applied preprocessing, exploratory analysis, model configuration, evaluation, and written interpretation. This repository credits the owner for the submitted course work on the basis of his statement and acknowledges instructional scaffolding. It does not claim original invention of KNN, SVD, or the course evaluation procedure.

## New public reconstruction

The public notebook, Python modules, tests, and explanatory documents were newly written with AI assistance in December 2026 after reviewing the archived methodology. They are not copies of the learner notebooks or the complete original submission. Model configurations and aggregate facts are recorded separately from interpretation. The maintained demo, data validation, report format, and revised evaluation were added during publication preparation and must not be attributed to March 2025.

The MIT license covers the new repository materials to the extent the maintainer holds rights. It does not license Amazon data, teaching materials, or third-party packages; those retain their own terms. No institutional endorsement, course completion certificate, or grade is asserted.

## Material excluded from publication

| Material | Reason |
|---|---|
| Raw ratings CSV and intermediate CSV | Redistribution permission was not established; contain real user/item records |
| Completed original notebook | Embeds course instructions, source identifiers, private paths, installation output, and uncertain third-party text |
| Full-code and low-code learner templates | Instructional material with no supplied redistribution permission |
| Problem statement, FAQ, submission guides, rubric | Course-owned or third-party material; permission unverified |
| Presentation template and PDF guides | Third-party course assets; permission unverified |
| Python bytecode, editor workspace, generated metadata | Machine-specific or unnecessary files |
| Original environment freeze and scaffold scripts | Broad unrelated dependencies and unresolved template placeholders |

Private filesystem/Drive paths, email addresses, logs, and original user/product identifiers are not included. The originals remain outside the public repository for local review. No secrets were intentionally copied; the publication scan checks the actual outgoing files.

## Dataset source

The archive contains a headerless four-column Electronics ratings file with 7,824,482 records. This matches the format and size listed for the 2014 Amazon Electronics ratings-only release at [McAuley Lab](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html). This is a source-identification inference, not verified download provenance. No download manifest or redistribution grant was found in the archive. Obtain data independently and comply with the provider's terms.

The synthetic demo is generated from scratch from a fixed random seed. It is not a sample, anonymized extract, or transformation of Amazon records.

## Public notebook

`notebooks/amazon_recommendation_study.ipynb` is an independently written walkthrough of the reviewed study. It is not a sanitized facsimile of the original submission and does not reproduce the instructor prompts. Saved outputs are from the synthetic demo and the reviewed aggregate reports. The optional local-data cell is disabled in the published version.
