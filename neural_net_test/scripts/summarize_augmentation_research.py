#!/usr/bin/env python3
"""Summarize research-based augmentation test."""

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
SUMMARY = ROOT / "05_augmentation_research_binary" / "summary.json"
REPORT = ROOT / "reports" / "augmentation_research_binary_report.txt"

SOURCE_NOTES = [
    "Iwana and Uchida (2020), An Empirical Survey of Data Augmentation for Time Series Classification with Neural Networks: tested augmentation families with neural networks such as MLP, FCN, ResNet, Encoder, and MCDCNN on many time-series datasets.",
    "Wen et al. (2020), Time Series Data Augmentation for Deep Learning: reviewed time-series augmentation for deep learning, including jittering, scaling, warping, slicing, permutation, decomposition, and generative methods.",
    "Gao et al. (2023), Data Augmentation for Time-Series Classification: tested many augmentation methods with ResNet and LSTM and reported that augmentation effects are inconsistent across datasets.",
    "Akyash et al. (2021), DTW-Merge: tested a time-warping based augmentation with ResNet on UCR time-series classification datasets.",
    "Seismic deep-learning papers often use CNN/autoencoder/domain-adaptation ideas, but direct landmine Rayleigh-wave augmentation guidance is limited, so this test treats our dataset as small multichannel time-series data.",
]


def main() -> None:
    if not SUMMARY.exists():
        raise SystemExit("summary.json not found. Run run_augmentation_research_binary.py first.")
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for r in rows:
        groups[r["augmentation"]].append(r)

    ranked = []
    for aug, rs in groups.items():
        f1 = [float(r["test_f1_tuned"]) for r in rs]
        acc = [float(r["test_accuracy_tuned"]) for r in rs]
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((sum(f1) / len(f1), aug, st.pstdev(f1), sum(acc) / len(acc), sum(auc) / len(auc), len(rs)))
    ranked.sort(reverse=True)
    baseline = next((x for x in ranked if x[1] == "no_aug"), None)
    baseline_f1 = baseline[0] if baseline else None

    lines = []
    lines.append("Research-Based Augmentation Test Report")
    lines.append("")
    lines.append("Fixed setup")
    lines.append("- Neural network only.")
    lines.append("- Architecture: Inception-style 1D-CNN with GELU and BCE loss.")
    lines.append("- 4-fold cross validation.")
    lines.append("- Top-4 channels only.")
    lines.append("- Z-score normalization fitted on training data only.")
    lines.append("- Same repeated seed rule as before.")
    lines.append("- Augmentation applied only to training batches, never validation/test.")
    lines.append("")
    lines.append("Research notes")
    for note in SOURCE_NOTES:
        lines.append(f"- {note}")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, aug, std_f1, mean_acc, mean_auc, n in ranked:
        diff = ""
        if baseline_f1 is not None:
            diff = f", vs no_aug {mean_f1 - baseline_f1:+.4f}"
        lines.append(f"- {aug}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}{diff}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        best = ranked[0]
        lines.append(f"- Best augmentation in this controlled test: {best[1]}.")
        if baseline_f1 is not None:
            lines.append(f"- Best change compared with no augmentation: {best[0] - baseline_f1:+.4f} F1.")
    lines.append("- Because this dataset is very small, augmentation should be trusted only if it improves mean F1 and stays stable across seeds/folds.")
    lines.append("- If an augmentation improves only one fold but has high standard deviation, it is probably not reliable.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
