#!/usr/bin/env python3
"""Summarize ADDC denoising classification test."""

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
SUMMARY = ROOT / "13_addc_denoising_classification" / "summary.json"
REPORT = ROOT / "reports" / "addc_denoising_classification_report.txt"


def avg(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"]].append(row)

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
    baseline = next((r[0] for r in ranked if r[2] == "raw_peak_centered"), None)

    lines = []
    lines.append("ADDC Denoising Classification Report")
    lines.append("")
    lines.append("What was tested")
    lines.append("- Mimicked the ADDC-Net denoising paper using our data.")
    lines.append("- Used dual dilated CNN branches.")
    lines.append("- Used attention in one branch.")
    lines.append("- Used residual learning: model predicts noise, denoised = input - predicted noise.")
    lines.append("- Created synthetic noisy/clean pairs because true clean targets do not exist.")
    lines.append("- Tested if denoising helps binary classification.")
    lines.append("")
    lines.append("Variants")
    lines.append("- raw_peak_centered: classifier uses raw peak-centered signal features.")
    lines.append("- addc_denoised_peak_centered: classifier uses denoised signal features.")
    lines.append("- raw_plus_addc_denoised_features: classifier uses raw and denoised features together.")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, std_f1, name, mean_acc, mean_bal, mean_rec, mean_spec, mean_auc, n in ranked:
        diff = "" if baseline is None else f", vs raw {mean_f1 - baseline:+.4f}"
        lines.append(f"- {name}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, balanced accuracy {mean_bal:.4f}, recall {mean_rec:.4f}, specificity {mean_spec:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}{diff}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        lines.append(f"- Best variant: {ranked[0][2]}.")
    lines.append("- If denoised variants are not above raw_peak_centered, denoising did not help classification.")
    lines.append("- This is cross-validation, not final unseen-test performance.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
