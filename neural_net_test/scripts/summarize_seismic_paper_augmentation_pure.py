#!/usr/bin/env python3
"""Summarize pure seismic-paper augmentation test."""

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
SUMMARY = ROOT / "09_seismic_paper_augmentation_pure" / "summary.json"
REPORT = ROOT / "reports" / "seismic_paper_augmentation_pure_report.txt"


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
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((sum(f1) / len(f1), aug, st.pstdev(f1), sum(acc) / len(acc), sum(bal) / len(bal), sum(auc) / len(auc), len(rs)))
    ranked.sort(reverse=True)
    baseline = next((x[0] for x in ranked if x[1] == "no_aug"), None)

    lines = []
    lines.append("Pure Seismic-Paper Augmentation Report")
    lines.append("")
    lines.append("Fixed setup")
    lines.append("- Neural network only.")
    lines.append("- Architecture: Inception-style 1D-CNN with GELU and BCE loss.")
    lines.append("- Full signal only, no peak-centered crop.")
    lines.append("- 4-fold CV and same repeated seed rule.")
    lines.append("- Top-4 channels.")
    lines.append("- Augmentation applied only to training batches.")
    lines.append("")
    lines.append("Tested methods from the seismic augmentation paper")
    lines.append("- random_shift")
    lines.append("- real_noise_superpose using fold train_unlabeled files as proxy noise")
    lines.append("- channel_dropout")
    lines.append("- resampling")
    lines.append("- no_aug baseline")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, aug, std_f1, mean_acc, mean_bal, mean_auc, n in ranked:
        diff = "" if baseline is None else f", vs no_aug {mean_f1 - baseline:+.4f}"
        lines.append(f"- {aug}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, balanced accuracy {mean_bal:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}{diff}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        lines.append(f"- Best pure seismic-paper augmentation: {ranked[0][1]}.")
    lines.append("- Next step is to combine the best method(s) with peak-centered cropping.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
