#!/usr/bin/env python3
"""Summarize advanced binary neural-network tests."""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

if __package__:
    from .project_paths import OUT_ROOT
else:
    from project_paths import OUT_ROOT


ROOT = OUT_ROOT
SUMMARY = ROOT / "04_advanced_binary_classification" / "summary.json"
REPORT = ROOT / "reports" / "advanced_binary_classification_report.txt"


def main() -> None:
    if not SUMMARY.exists():
        raise SystemExit("summary.json not found. Run run_advanced_binary_classification.py first.")
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        groups[row["config"]].append(row)

    ranked = []
    for config, rs in groups.items():
        f1 = [float(r["test_f1_tuned"]) for r in rs]
        acc = [float(r["test_accuracy_tuned"]) for r in rs]
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((sum(f1) / len(f1), config, len(rs), st.pstdev(f1), sum(acc) / len(acc), sum(auc) / len(auc)))
    ranked.sort(reverse=True)

    lines = []
    lines.append("Advanced Binary Neural Network Report")
    lines.append("")
    lines.append("What stayed the same")
    lines.append("- 4-fold cross validation")
    lines.append("- top-4 channels")
    lines.append("- z-score normalization from training data only")
    lines.append("- same repeated seed rule")
    lines.append("- validation-based threshold tuning plus fixed 0.5 threshold saved")
    lines.append("")
    lines.append("What was tested")
    lines.append("- Residual 1D-CNN")
    lines.append("- Inception-style 1D-CNN")
    lines.append("- CNN with attention pooling")
    lines.append("- TCN-style dilated CNN")
    lines.append("- ReLU, GELU, and ELU activations")
    lines.append("- max pooling, average pooling, and stride-convolution downsampling")
    lines.append("- BCE loss and focal loss")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, config, n, std_f1, mean_acc, mean_auc in ranked:
        lines.append(f"- {config}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}")
    lines.append("")
    lines.append("Simple reading")
    lines.append("- Higher F1 is better for mine present/absent classification.")
    lines.append("- Lower F1 standard deviation means the result is more stable across seeds/folds.")
    lines.append("- Fixed 0.5 threshold and validation-tuned threshold are both saved in each metrics.json.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
