#!/usr/bin/env python3
"""Summarize DnRDB-inspired denoising test."""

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
SUMMARY = ROOT / "10_dnrdb_denoising_test" / "summary.json"
REPORT = ROOT / "reports" / "dnrdb_denoising_test_report.txt"


def main() -> None:
    rows = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for r in rows:
        groups[r["mode"]].append(r)
    ranked = []
    for mode, rs in groups.items():
        f1 = [float(r["test_f1_tuned"]) for r in rs]
        acc = [float(r["test_accuracy_tuned"]) for r in rs]
        bal = [float(r["test_balanced_accuracy_tuned"]) for r in rs]
        auc = [float(r["test_roc_auc"]) for r in rs if str(r["test_roc_auc"]) != "nan"]
        ranked.append((sum(f1) / len(f1), mode, st.pstdev(f1), sum(acc) / len(acc), sum(bal) / len(bal), sum(auc) / len(auc), len(rs)))
    ranked.sort(reverse=True)
    raw = next((x[0] for x in ranked if x[1] == "raw"), None)

    lines = []
    lines.append("DnRDB-Inspired Denoising Test Report")
    lines.append("")
    lines.append("What was tested")
    lines.append("- Residual dense CNN denoiser inspired by DnRDB.")
    lines.append("- STFT magnitude is used as time-frequency input.")
    lines.append("- Model predicts a time-frequency mask.")
    lines.append("- Denoised signal is reconstructed with inverse STFT.")
    lines.append("- Then the same MLP feature classifier is trained.")
    lines.append("")
    lines.append("Important limitation")
    lines.append("- This is not the exact paper setup because we do not have true clean/noisy signal pairs.")
    lines.append("- Noisy pairs were created from our training signals using synthetic noise.")
    lines.append("")
    lines.append("Ranking by mean tuned test F1")
    for mean_f1, mode, std_f1, mean_acc, mean_bal, mean_auc, n in ranked:
        diff = "" if raw is None else f", vs raw {mean_f1 - raw:+.4f}"
        lines.append(f"- {mode}: F1 {mean_f1:.4f} +/- {std_f1:.4f}, accuracy {mean_acc:.4f}, balanced accuracy {mean_bal:.4f}, ROC-AUC {mean_auc:.4f}, runs {n}{diff}")
    lines.append("")
    lines.append("Simple conclusion")
    if ranked:
        lines.append(f"- Best mode: {ranked[0][1]}.")
    lines.append("- If denoised is worse than raw, the denoiser may be removing useful mine-related signal.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
