#!/usr/bin/env python3
"""Summarize data-handling tests."""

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
SUMMARY = ROOT / "06_data_handling_binary" / "summary.json"
REPORT = ROOT / "reports" / "data_handling_binary_report.txt"


def safe_mean(vals):
    vals = [float(v) for v in vals if str(v) != "nan"]
    return sum(vals) / len(vals) if vals else float("nan")


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        groups[row["strategy"]].append(row)
    ranked = []
    for name, rs in groups.items():
        f1 = [float(r["test_f1_tuned"]) for r in rs]
        acc = [float(r["test_accuracy_tuned"]) for r in rs]
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((safe_mean(f1), name, st.pstdev(f1), safe_mean(acc), safe_mean(auc), len(rs)))
    ranked.sort(reverse=True)
    baseline = next((x[0] for x in ranked if x[1] == "baseline_top4"), None)

    lines = []
    lines.append("Data Handling Binary NN Report")
    lines.append("")
    lines.append("Fixed setup")
    lines.append("- Neural network only: feature-based MLP.")
    lines.append("- 4-fold CV for normal data-handling tests.")
    lines.append("- Same repeated seed rule.")
    lines.append("- Validation-based threshold tuning saved.")
    lines.append("- Leave-folder-out is separate because it tests generalization to a different experiment date.")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, name, std_f1, mean_acc, mean_auc, n in ranked:
        diff = "" if baseline is None else f", vs baseline {mean_f1 - baseline:+.4f}"
        lines.append(f"- {name}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}{diff}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        lines.append(f"- Best data handling method: {ranked[0][1]}.")
    lines.append("- Treat very small improvements carefully because this dataset has only 44 labeled files.")
    lines.append("- A method is useful only if it improves F1 and keeps the result stable.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
