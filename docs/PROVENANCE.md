# Course submission and publication history

**Pablo Larenas · Amazon Product Recommendation System**

I completed the full-code assignment in a recommendation systems course. The course set the business objective and provided the dataset, questions and starter material. I prepared the data, explored rating patterns, fitted and evaluated the models, answered the case questions and wrote the final recommendation.

My [PLC submission](../notebooks/PLC%20-%20Project_%20Amazon%20Product%20Recommendation%20System%20Full%20Code.ipynb) is the main project notebook. The archived file has 220 cells and includes execution logs dated March 23, 2025. That date records a run of the notebook. The project is dated approximately March 2025.

## What comes from the submission

The public copy retains 130 source cells in their original order, including the data filters, exploratory analysis, popularity ranking, model training, grid definitions, comparisons and written conclusions. Of these, 59 retain identical source text. The other 71 include edits such as removing template comments, concealing example IDs, or making local dependencies optional. All seven retained charts come from the saved notebook outputs. Selected aggregate text outputs were converted to plain text to remove embedded formatting and metadata.

Cell IDs beginning with `plc-` identify the zero-based index in the original notebook. Cells beginning with `editor-` are publication additions, including headings, setup, notes and replacement functions. The 162-cell public edition contains 32 such additions. The final conclusion is retained verbatim, with a separate correction immediately before it.

## What changed for publication

- Compared the submission with both learner notebooks. Removed instructor prompts, supplied explanations, hints, repeated imports and two template functions. New replacements preserve the evaluation convention and the unseen-item ranking approach.
- Replaced Drive mounting, private paths, installation logs and a forced runtime restart with local setup. The original plotting and summary helpers were extracted from the project utilities into [plc_helpers.py](../recommender/plc_helpers.py). CLI scaffolding and machine-specific logging were removed.
- Replaced hard-coded example identifiers with local selections and aliases. Removed raw record previews, user-level outputs, charts labeled with source IDs, and Colab metadata. Rerunning the public edition locally may display source records.
- Made plotting and the long historical searches optional. A sorted-label fallback is available when scikit-learn is absent. The 2025 output is retained where safe, even for searches disabled in the default run.
- Kept the original interpretation visible, including errors. Later corrections are marked as publication notes and explained in the [methodology review](METHODOLOGY.md).

The Amazon management role was part of the course scenario.

## Separate reproducibility work

The [synthetic walkthrough](../notebooks/amazon_recommendation_study.ipynb), command-line experiments, tests and retrospective documentation were prepared with AI assistance in December 2026. They are separate from the submitted coursework. The MIT license covers the new reconstruction materials. The PLC notebook, retained PLC helpers, third-party materials and source data are excluded from this grant.

## Excluded materials

The unredacted notebook, raw and intermediate ratings, course templates, problem statement, FAQs, rubric, submission guides, slides, PDF instructions, bytecode and editor settings are excluded. No source-data redistribution permission was found.

## Dataset source

The course file matches the schema and count of the [public Amazon Electronics ratings-only dataset listed by UC San Diego](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html). The listing explicitly discusses classroom projects. Matching the schema and row count does not establish byte-level identity with the published download. See [validation](VALIDATION.md) for the checks performed on the course copy.

The demo generates fictional ratings from a fixed random seed.
