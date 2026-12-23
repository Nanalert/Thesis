#!/usr/bin/env python3
"""Summarize combined method tests."""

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
SUMMARY = ROOT / "14_combined_method_tests" / "summary.json"
REPORT = ROOT / "reports" / "combined_method_tests_report.txt"


def avg(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        groups[row["strategy"]].append(row)
    ranked = []
    for name, rs in groups.items():
        f1 = [float(r["test_f1_tuned"]) for r in rs]
        acc = [float(r["test_accuracy_tuned"]) for r in rs]
        bal = [float(r["test_balanced_accuracy_tuned"]) for r in rs]
        rec = [float(r["test_recall_tuned"]) for r in rs]
        spec = [float(r["test_specificity_tuned"]) for r in rs]
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((avg(f1), st.pstdev(f1), name, avg(acc), avg(bal), avg(rec), avg(spec), avg(auc), len(rs)))
    ranked.sort(reverse=True)
    baseline = next((x[0] for x in ranked if x[2] == "peak_top4_mlp_baseline"), None)

    lines = []
    lines.append("Combined Method Tests Report")
    lines.append("")
    lines.append("What was tested")
    lines.append("- All methods use 4-fold CV and the same repeated seed rule.")
    lines.append("- Main baseline is peak-centered top-4 feature MLP.")
    lines.append("- Only combined methods that were not fully tested before are included.")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, std_f1, name, mean_acc, mean_bal, mean_rec, mean_spec, mean_auc, n in ranked:
        diff = "" if baseline is None else f", vs baseline {mean_f1 - baseline:+.4f}"
        lines.append(f"- {name}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, balanced accuracy {mean_bal:.4f}, recall {mean_rec:.4f}, specificity {mean_spec:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}{diff}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        lines.append(f"- Best combined setup: {ranked[0][2]}.")
    lines.append("- This is cross-validation, not final unseen-test performance.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
