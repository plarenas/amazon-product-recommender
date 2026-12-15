"""Metrics over observed held-out ratings, not full-catalog ranking."""
from collections import defaultdict
from math import sqrt


def evaluate(predictions, k=10, threshold=3.5, legacy_rounding=False):
    if not predictions or k < 1:
        raise ValueError("Nonempty predictions and positive k are required.")
    groups = defaultdict(list)
    squared_error = 0.0
    absolute_error = 0.0
    failures = 0
    for user, _item, actual, estimate, details in predictions:
        groups[user].append((estimate, actual))
        squared_error += (estimate - actual) ** 2
        absolute_error += abs(estimate - actual)
        failures += bool(details.get("was_impossible", False))
    precision_sum = recall_sum = 0.0
    for ratings in groups.values():
        ordered = sorted(ratings, key=lambda pair: pair[0], reverse=True)
        relevant = sum(actual >= threshold for _, actual in ordered)
        selected = [(est, act) for est, act in ordered[:k] if est >= threshold]
        hits = sum(act >= threshold for _, act in selected)
        precision_sum += hits / len(selected) if selected else 0.0
        recall_sum += hits / relevant if relevant else 0.0
    p = precision_sum / len(groups)
    r = recall_sum / len(groups)
    if legacy_rounding:
        p, r = round(p, 3), round(r, 3)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"rmse": sqrt(squared_error / len(predictions)),
            "mae": absolute_error / len(predictions),
            f"precision_at_{k}": p, f"recall_at_{k}": r,
            "f1_of_macro_precision_recall": round(f1, 3) if legacy_rounding else f1,
            "prediction_fallback_fraction": failures / len(predictions)}
