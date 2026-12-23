#!/usr/bin/env python3
"""Run one focused test: wavelet CNN using all 12 channels combined.

This uses the same basic rule as the previous research extension tests:
- 4-fold cross validation
- repeated runs from common_nn.SEED_RUNS
- peak-centered input before wavelet conversion
- 12 channel wavelet maps averaged into one 2D image
"""

from __future__ import annotations

import json
from pathlib import Path

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts.common_nn import OUT_ROOT, SEED_RUNS, save_json, set_seed
from neural_net_test.scripts.run_research_extension_tests import FOLDS, run_regular


EXPERIMENT_NAME = "20_research_extension_tests"
TEST_CFG = {
    "name": "wavelet_all12_cnn2d",
    "group": "wavelet",
    "model": "wavelet_cnn2d",
    "channels": list(range(12)),
}


def main() -> None:
    rows = []
    for fold in FOLDS:
        for run_name, seed in SEED_RUNS:
            set_seed(seed)
            out_dir = OUT_ROOT / EXPERIMENT_NAME / TEST_CFG["name"] / f"fold_{fold:02d}" / run_name
            out_dir.mkdir(parents=True, exist_ok=True)
            metrics = run_regular(TEST_CFG, fold, run_name, seed, out_dir)
            tm = metrics["test_tuned_threshold"]
            row = {
                "test": TEST_CFG["name"],
                "group": TEST_CFG["group"],
                "fold": fold,
                "run": run_name,
                "seed": seed,
                "best_epoch": metrics["best_epoch"],
                "best_val_loss": metrics["best_val_loss"],
                "test_f1_tuned": tm["f1"],
                "test_accuracy_tuned": tm["accuracy"],
                "test_balanced_accuracy_tuned": tm["balanced_accuracy"],
                "test_recall_tuned": tm["recall"],
                "test_specificity_tuned": tm["specificity"],
                "test_roc_auc": tm["roc_auc"],
                "test_pr_auc": tm["pr_auc"],
            }
            rows.append(row)
            save_json(OUT_ROOT / EXPERIMENT_NAME / "wavelet_all12_summary.json", rows)
            print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
