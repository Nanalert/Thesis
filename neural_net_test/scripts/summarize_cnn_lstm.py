#!/usr/bin/env python3
"""Summarize CNN-LSTM binary tests."""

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
SUMMARY = ROOT / "08_cnn_lstm_binary" / "summary.json"
REPORT = ROOT / "reports" / "cnn_lstm_binary_report.txt"


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        groups[row["config"]].append(row)
    ranked = []
    for name, rs in groups.items():
        f1 = [float(r["test_f1_tuned"]) for r in rs]
        acc = [float(r["test_accuracy_tuned"]) for r in rs]
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((sum(f1) / len(f1), name, st.pstdev(f1), sum(acc) / len(acc), sum(auc) / len(auc), len(rs)))
    ranked.sort(reverse=True)

    lines = []
    lines.append("CNN-LSTM Binary Classification Report")
    lines.append("")
    lines.append("Fixed setup")
    lines.append("- Neural network only.")
    lines.append("- CNN-LSTM architecture.")
    lines.append("- Same 4-fold CV and repeated seed rule.")
    lines.append("- Validation-based threshold tuning saved.")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, name, std_f1, mean_acc, mean_auc, n in ranked:
        lines.append(f"- {name}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        lines.append(f"- Best CNN-LSTM setup: {ranked[0][1]}.")
    lines.append("- Compare this with peak-centered MLP and advanced Inception results before choosing final model.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
