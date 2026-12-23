"""File-level evaluation of locked validation choices. Never rank by test results."""
from collections import Counter, defaultdict
import csv
from statistics import fmean, stdev

import numpy as np

from .common_nn import binary_metrics

POLICIES = ("fixed_0.5", "validation_tuned")
METRICS = ("f1", "accuracy", "balanced_accuracy", "precision", "recall", "specificity")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def score(rows):
    # Tuned cutoffs can differ across folds. Pool the decisions, not the cutoffs.
    labels = np.array([r["label"] for r in rows])
    decisions = np.array([r["prediction"] for r in rows])
    result = binary_metrics(labels, decisions)
    (tn, fp), (fn, tp) = result["confusion_matrix"]
    return {"n_files": len(rows), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            **{key: result[key] for key in METRICS}}


def summarize(rows, **keys):
    result = dict(keys)
    for name in METRICS:
        values = [r[name] for r in rows]
        result[name + "_mean"] = fmean(values)
        result[name + "_sd"] = stdev(values) if len(values) > 1 else 0.0
    return result


def reports(predictions, expected, seeds, policies=POLICIES):
    """expected maps each filename to its unique (test fold, README label)."""
    groups = defaultdict(list)
    by_file = defaultdict(list)
    for row in predictions:
        if expected.get(row["file"]) != (row["fold"], row["label"]):
            raise ValueError(f"Wrong test fold or label: {row['file']}")
        if row["seed"] not in seeds or row["policy"] not in policies:
            raise ValueError("Unexpected seed or threshold policy")
        if not 0 <= row["probability"] <= 1 or not 0 <= row["threshold"] <= 1:
            raise ValueError("Invalid classification probability or threshold")
        if row["policy"] == POLICIES[0] and row["threshold"] != 0.5:
            raise ValueError("Primary threshold must be 0.5")
        groups[row["policy"], row["seed"]].append(row)
        by_file[row["policy"], row["file"]].append(row)

    folds = sorted({fold for fold, _ in expected.values()})
    per_fold_seed, pooled, per_fold, summary, errors = [], [], [], [], []
    for policy in policies:
        for seed in seeds:
            rows = groups[policy, seed]
            if Counter(r["file"] for r in rows) != Counter(expected.keys()):
                raise ValueError(f"Missing or duplicate test predictions for {seed}, {policy}")
            pooled.append(dict(policy=policy, seed=seed, **score(rows)))
            for fold in folds:
                part = [r for r in rows if r["fold"] == fold]
                per_fold_seed.append(dict(policy=policy, fold=fold, seed=seed,
                                          setting=part[0]["setting"], **score(part)))
        for fold in folds:
            part = [r for r in per_fold_seed if r["policy"] == policy and r["fold"] == fold]
            per_fold.append(summarize(part, policy=policy, fold=fold, n_files=part[0]["n_files"],
                                      setting=part[0]["setting"]))
        summary.append(summarize([r for r in pooled if r["policy"] == policy],
                                 policy=policy, variation="seeds_pooled_files"))
        fold_means = [{key: r[key + "_mean"] for key in METRICS}
                      for r in per_fold if r["policy"] == policy]
        summary.append(summarize(fold_means, policy=policy, variation="folds_equal_weight"))
        for name, (fold, label) in expected.items():
            rows = by_file[policy, name]
            wrong = sorted(r["seed"] for r in rows if r["prediction"] != label)
            errors.append(dict(policy=policy, file=name, fold=fold, label=label,
                               mistakes=len(wrong), total=len(rows), error_rate=len(wrong)/len(rows),
                               wrong_seeds=" ".join(map(str, wrong)),
                               mean_probability=fmean(r["probability"] for r in rows)))
    errors.sort(key=lambda r: (r["policy"], -r["mistakes"], r["file"]))
    return {"summary": summary, "pooled_per_seed": pooled, "per_fold": per_fold,
            "per_fold_seed": per_fold_seed, "file_errors": errors, "predictions": predictions}
