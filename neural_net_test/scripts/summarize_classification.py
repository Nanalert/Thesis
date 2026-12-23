"""Recalculate file-level scores without changing checkpoints or original metrics."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import re
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import SEED_RUNS
from neural_net_test.scripts.project_paths import ARCHIVE, OUT_ROOT

FIELDS = ("f1", "accuracy", "balanced_accuracy", "precision", "recall", "specificity", "threshold")
SEEDS = dict(SEED_RUNS)
SEEDS.update({f"same_seed_run_{i:02}": 42 for i in range(2, 6)})
SEEDS["seed_42_1000_epoch"] = 42
DATES = ("25.08.10", "25.08.17", "25.08.26")


def identify(relative):
    experiment, *parts, filename = relative.parts
    run, = (p for p in parts if p in SEEDS)
    fold, = (p for p in parts if re.fullmatch(r"fold_\d+", p) or p in DATES)
    setting = "/".join(p for p in parts if p not in (run, fold))
    return experiment, setting, fold, SEEDS[run]


def aggregate(records, expected_folds, expected_seeds):
    """Average repeats within seed, then unique seeds, then held-out folds."""
    grouped = defaultdict(lambda: defaultdict(list))
    for fold, seed, scores in records:
        grouped[fold][seed].append(scores)
    complete = set(grouped) == set(expected_folds) and all(
        set(seeds) == set(expected_seeds) for seeds in grouped.values()
    )
    row = {
        "status": "complete" if complete else ("incomplete" if records else "not_saved"),
        "run_count": len(records),
        "fold_count": len(grouped),
        "fold_seed_count": sum(map(len, grouped.values())),
        "expected_fold_seed_count": len(expected_folds) * len(expected_seeds),
    }
    for key in FIELDS:
        if not records:
            row[key] = ""
            continue
        fold_means = [
            fmean(fmean(r[key] for r in repeats) for repeats in seeds.values())
            for seeds in grouped.values()
        ]
        row[key] = round(fmean(fold_means), 8)
    return row


def rows_for(root):
    for directory in sorted(root.glob("[0-9][0-9]_*")):
        groups = defaultdict(lambda: {"fixed_0.5": [], "validation_tuned": []})
        for path in sorted(directory.rglob("metrics.json")):
            data = json.loads(path.read_text())
            tuned = data.get("test_tuned_threshold") or data.get("test_metrics") or data.get("test_metrics_at_best_val")
            fixed = data.get("test_fixed_0_5")
            if not (fixed or tuned):
                continue  # Reconstruction has no decision threshold.
            experiment, setting, fold, seed = identify(path.relative_to(root))
            if data.get("seed", seed) != seed:
                raise ValueError(f"Inconsistent seed in {path}")
            if fixed and fixed["threshold"] != 0.5:
                raise ValueError(f"Inconsistent fixed threshold in {path}")
            if tuned and data.get("val_tuned_threshold", tuned)["threshold"] != tuned["threshold"]:
                raise ValueError(f"Different validation and test thresholds in {path}")
            if fixed:
                groups[setting]["fixed_0.5"].append((fold, seed, fixed))
            if tuned:
                groups[setting]["validation_tuned"].append((fold, seed, tuned))

        for setting, policies in sorted(groups.items()):
            count = 3 if directory.name.startswith("28_") else 4
            folds = [f"fold_{i+1:02d}" for i in range(count)]
            if setting == "leave_folder_out_top4":
                folds = DATES
            seeds = [42] if directory.name.startswith("07_") else sorted(set(SEEDS.values()))
            for policy, records in policies.items():
                yield {"experiment": directory.name, "setting": setting, "policy": policy,
                       **aggregate(records, folds, seeds)}


def report(root):
    rows = list(rows_for(root))
    if not rows:
        return
    name = "historical_equal_seed.csv" if root == ARCHIVE else "classification_equal_seed.csv"
    output = root / "reports" / name
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows: {output}")


if __name__ == "__main__":
    report(ARCHIVE)
    report(OUT_ROOT)
