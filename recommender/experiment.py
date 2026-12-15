"""Run a synthetic demo or an experiment on a locally supplied CSV."""
import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import pandas as pd
from surprise import Dataset, Reader, KNNBasic, SVD
from surprise.model_selection import train_test_split, GridSearchCV, KFold
from .data import load_rows, synthetic_rows
from .metrics import evaluate


def dataset(rows):
    return Dataset.load_from_df(pd.DataFrame(rows, columns=["user", "item", "rating"]),
                                Reader(rating_scale=(1, 5)))


def historical_models():
    # Match executable notebook cells, including parameters mislabeled in its prose.
    return {
        "user_knn": KNNBasic(k=40, min_k=1, sim_options={"name": "cosine", "user_based": True}, verbose=False),
        "user_knn_historical_parameters": KNNBasic(k=60, min_k=4, sim_options={"name": "cosine", "user_based": True}, verbose=False),
        "item_knn": KNNBasic(k=60, min_k=4, sim_options={"name": "cosine", "user_based": False}, verbose=False),
        "item_knn_historical_parameters": KNNBasic(k=30, min_k=6, sim_options={"name": "msd", "user_based": False}, verbose=False),
        "svd": SVD(random_state=1),
        "svd_historical_parameters": SVD(n_epochs=50, lr_all=0.005, reg_all=0.4, random_state=1),
    }


def training_rows(train):
    return [(train.to_raw_uid(u), train.to_raw_iid(i), r) for u, i, r in train.all_ratings()]


def tune_svd(train):
    # Deliberately smaller than the historical grid; test ratings never enter CV.
    search = GridSearchCV(SVD, {"n_epochs": [20, 50], "lr_all": [0.005],
                               "reg_all": [0.02, 0.4], "random_state": [1]},
                          measures=["rmse"], cv=KFold(n_splits=3, random_state=42, shuffle=True),
                          n_jobs=1)
    search.fit(dataset(training_rows(train)))
    params = search.best_params["rmse"]
    return SVD(**params), {"parameters": params, "cv_rmse": search.best_score["rmse"],
                          "cv_input_rows": train.n_ratings}


def baseline_predictions(train, test):
    by_item = defaultdict(list)
    rows = training_rows(train)
    for _, item, rating in rows:
        by_item[item].append(rating)
    global_mean = sum(r for _, _, r in rows) / len(rows)
    means = {item: sum(ratings)/len(ratings) for item, ratings in by_item.items()}
    return [(u, i, r, means.get(i, global_mean), {"was_impossible": i not in means})
            for u, i, r in test]


def run(rows, mode="revised", tune=False):
    if mode not in {"historical", "revised"}:
        raise ValueError("Unknown evaluation mode.")
    if tune and mode == "historical":
        raise ValueError("Use revised mode for training-only tuning.")
    train, test = train_test_split(dataset(rows), test_size=0.3, random_state=42,
                                  shuffle=mode == "revised")
    tr = training_rows(train)
    users = {u for u, _, _ in tr}
    items = {i for _, i, _ in tr}
    out = {"mode": mode, "ratings": len(rows), "users": len({u for u, _, _ in rows}),
           "items": len({i for _, i, _ in rows}), "train_ratings": train.n_ratings,
           "test_ratings": len(test), "split_seed": 42, "shuffle": mode == "revised",
           "k": 10, "threshold": 3.5,
           "test_unknown_user_fraction": sum(u not in users for u, _, _ in test)/len(test),
           "test_unknown_item_fraction": sum(i not in items for _, i, _ in test)/len(test)}
    models = historical_models()
    if mode == "revised":
        models = {name: models[name] for name in ["user_knn", "item_knn", "svd"]}
    if tune:
        models["svd_train_cv"], out["tuning"] = tune_svd(train)
    scores = {"item_mean_baseline": evaluate(baseline_predictions(train, test), legacy_rounding=mode == "historical")}
    for name, model in models.items():
        print(f"Evaluating {name}...", flush=True)
        scores[name] = evaluate(model.fit(train).test(test), legacy_rounding=mode == "historical")
    out["metrics"] = scores
    # New convenience demonstration. No source-data identifiers are emitted.
    # Recommendations are returned only for the fictional demo in main().
    return out, train, models["svd"]


def demo_recommendations(train, model, user="demo_user_000", n=5):
    rows = training_rows(train)
    seen = {i for u, i, _ in rows if u == user}
    candidates = sorted({i for _, i, _ in rows} - seen)
    scored = [(i, model.predict(user, i).est) for i in candidates]
    return [{"item": i, "estimated_rating": round(score, 4)}
            for i, score in sorted(scored, key=lambda x: (-x[1], x[0]))[:n]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Local CSV; omit for synthetic demo")
    p.add_argument("--format", choices=["raw", "processed"], default="raw")
    p.add_argument("--mode", choices=["historical", "revised"], default="revised")
    p.add_argument("--tune", action="store_true", help="Small training-only SVD grid")
    p.add_argument("--output", type=Path, default=Path("runs/metrics.json"))
    args = p.parse_args()
    if args.data:
        rows, info = load_rows(args.data, args.format)
        with args.data.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        provenance = {"kind": "locally_supplied_data", "input_sha256": digest, **info}
    else:
        rows = synthetic_rows()
        provenance = {"kind": "synthetic_demo", "seed": 42, "not_a_reproduction_of_course_results": True}
    report, train, model = run(rows, args.mode, args.tune)
    report["data"] = provenance
    report["environment"] = {"python": platform.python_version(), **{lib: version(lib) for lib in ["numpy", "pandas", "scipy", "scikit-surprise", "joblib"]}}
    if not args.data:
        report["demo_recommendations"] = demo_recommendations(train, model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved aggregate report to {args.output}")


if __name__ == "__main__":
    main()
