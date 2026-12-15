"""Local-only data ingestion and synthetic demonstration data."""
from collections import Counter
import csv
import math
import random


def validate(rows):
    if len(rows) < 4:
        raise ValueError("At least four ratings are required.")
    seen = set()
    for user, item, rating in rows:
        if not user or not item or not math.isfinite(rating) or not 1 <= rating <= 5:
            raise ValueError("Each row needs nonempty IDs and a finite rating in [1, 5].")
        if (user, item) in seen:
            raise ValueError("Duplicate user-item pair; resolve repeated ratings explicitly.")
        seen.add((user, item))
    return rows


def load_rows(path, file_format="raw", min_user=50, min_item=5):
    """One-pass user filter, then one-pass item filter; not an iterative k-core."""
    if min_user < 1 or min_item < 1:
        raise ValueError("Minimum interaction counts must be positive.")
    if file_format == "processed":
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ["user_id", "prod_id", "rating"]:
                raise ValueError("Expected header: user_id,prod_id,rating")
            rows = [(d["user_id"], d["prod_id"], float(d["rating"])) for d in reader]
        return validate(rows), {"input_rows": len(rows), "preprocessed": True}
    # Two disk passes avoid loading millions of full rows into a DataFrame.
    counts = Counter()
    total = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) != 4:
                raise ValueError("Raw input must have four columns and no header.")
            rating = float(row[2])
            if not row[0] or not row[1] or not math.isfinite(rating) or not 1 <= rating <= 5:
                raise ValueError("Invalid identifier or rating in raw data.")
            counts[row[0]] += 1
            total += 1
    retained = []
    with open(path, newline="", encoding="utf-8") as f:
        for user, item, rating, _timestamp in csv.reader(f):
            if counts[user] >= min_user:
                retained.append((user, item, float(rating)))
    item_counts = Counter(item for _, item, _ in retained)
    rows = [row for row in retained if item_counts[row[1]] >= min_item]
    return validate(rows), {"input_rows": total, "after_user_filter": len(retained),
                            "min_user": min_user, "min_item": min_item, "preprocessed": False}


def synthetic_rows(seed=42):
    """Fictional IDs and ratings generated from scratch; no source-data samples."""
    rng = random.Random(seed)
    rows = []
    for u in range(40):
        for i in rng.sample(range(30), 15):
            affinity = 1.5 if u % 4 == i % 4 else 0.0
            rating = max(1, min(5, round(2.8 + affinity + rng.gauss(0, 0.8))))
            rows.append((f"demo_user_{u:03d}", f"demo_item_{i:03d}", float(rating)))
    return validate(rows)
