#!/usr/bin/env python3
"""Summarize extra spectrogram augmentation tests."""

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
SUMMARY = ROOT / "12_spectrogram_paper_aug_extra" / "summary.json"
REPORT = ROOT / "reports" / "spectrogram_paper_aug_extra_report.txt"


def avg(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        groups[row["augmentation"]].append(row)

    ranked = []
    for aug, rs in groups.items():
        f1 = [float(r["test_f1_tuned"]) for r in rs]
        acc = [float(r["test_accuracy_tuned"]) for r in rs]
        bal = [float(r["test_balanced_accuracy_tuned"]) for r in rs]
        rec = [float(r["test_recall_tuned"]) for r in rs]
        spec = [float(r["test_specificity_tuned"]) for r in rs]
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((avg(f1), st.pstdev(f1), aug, avg(acc), avg(bal), avg(rec), avg(spec), avg(auc), len(rs)))
    ranked.sort(reverse=True)

    single = [r for r in ranked if "+" not in r[2]]
    combo = [r for r in ranked if "+" in r[2]]

    lines = []
    lines.append("Extra Spectrogram Augmentation Report")
    lines.append("")
    lines.append("What was tested")
    lines.append("- Architecture fixed: inception_spectrogram.")
    lines.append("- Input fixed: 3-channel 64x64 spectrogram image.")
    lines.append("- First tested all single augmentation methods from the paper list.")
    lines.append("- Then tested every pairwise augmentation combination from the paper list.")
    lines.append("- Same 4-fold CV and repeated seed rule.")
    lines.append("")
    lines.append("Single augmentation ranking")
    for mean_f1, std_f1, aug, mean_acc, mean_bal, mean_rec, mean_spec, mean_auc, n in single:
        lines.append(f"- {aug}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, balanced accuracy {mean_bal:.4f}, recall {mean_rec:.4f}, specificity {mean_spec:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}")
    lines.append("")
    lines.append("Combination ranking")
    for mean_f1, std_f1, aug, mean_acc, mean_bal, mean_rec, mean_spec, mean_auc, n in combo:
        lines.append(f"- {aug}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, balanced accuracy {mean_bal:.4f}, recall {mean_rec:.4f}, specificity {mean_spec:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        lines.append(f"- Best overall in this test: {ranked[0][2]}.")
    if single:
        lines.append(f"- Best single augmentation: {single[0][2]}.")
    if combo:
        lines.append(f"- Best pairwise combination: {combo[0][2]}.")
    lines.append("- This is still cross-validation, not final unseen-test performance.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
