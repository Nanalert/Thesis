#!/usr/bin/env python3
"""Summarize spectrogram CNN test."""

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
SUMMARY = ROOT / "11_spectrogram_cnn_test" / "summary.json"
REPORT = ROOT / "reports" / "spectrogram_cnn_test_report.txt"


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    arch_groups = defaultdict(list)
    aug_groups = defaultdict(list)
    for row in rows:
        groups[(row["architecture"], row["augmentation"])].append(row)
        arch_groups[row["architecture"]].append(row)
        aug_groups[row["augmentation"]].append(row)

    ranked = []
    for (arch, aug), rs in groups.items():
        f1 = [float(r["test_f1_tuned"]) for r in rs]
        acc = [float(r["test_accuracy_tuned"]) for r in rs]
        bal = [float(r["test_balanced_accuracy_tuned"]) for r in rs]
        rec = [float(r["test_recall_tuned"]) for r in rs]
        spec = [float(r["test_specificity_tuned"]) for r in rs]
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((mean(f1), st.pstdev(f1), arch, aug, mean(acc), mean(bal), mean(rec), mean(spec), mean(auc), len(rs)))
    ranked.sort(reverse=True)

    lines = []
    lines.append("Spectrogram CNN Test Report")
    lines.append("")
    lines.append("What was tested")
    lines.append("- Converted each file to a 3-channel 64x64 spectrogram image.")
    lines.append("- Image channel 1 = Sensor 1 spectrogram, channel 2 = Sensor 2, channel 3 = Sensor 3.")
    lines.append("- This uses all 12 raw channels because each sensor has 4 axes.")
    lines.append("- Tested VGG-style CNN, ResNet-style CNN, and Inception-style CNN.")
    lines.append("- Tested no augmentation, time shift, time stretch, and time mask.")
    lines.append("- Same 4-fold CV, repeated seed rule, and validation-based threshold tuning.")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, std_f1, arch, aug, mean_acc, mean_bal, mean_rec, mean_spec, mean_auc, n in ranked:
        lines.append(
            f"- {arch} + {aug}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, "
            f"accuracy {mean_acc:.4f}, balanced accuracy {mean_bal:.4f}, "
            f"recall {mean_rec:.4f}, specificity {mean_spec:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}"
        )
    lines.append("")
    lines.append("Architecture average")
    for arch, rs in sorted(arch_groups.items()):
        lines.append(f"- {arch}: mean F1 {mean([float(r['test_f1_tuned']) for r in rs]):.4f}, runs {len(rs)}")
    lines.append("")
    lines.append("Augmentation average")
    for aug, rs in sorted(aug_groups.items()):
        lines.append(f"- {aug}: mean F1 {mean([float(r['test_f1_tuned']) for r in rs]):.4f}, runs {len(rs)}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        lines.append(f"- Best setup in this test: {ranked[0][2]} + {ranked[0][3]}.")
    lines.append("- This is a cross-validation result, not a final unseen-test result.")
    lines.append("- Compare this to the current best peak-centered MLP before deciding to use it.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
