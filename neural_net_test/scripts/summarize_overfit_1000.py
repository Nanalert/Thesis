#!/usr/bin/env python3
"""Summarize 1000-epoch overfitting diagnostic."""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

if __package__:
    from .project_paths import OUT_ROOT
else:
    from project_paths import OUT_ROOT


ROOT = OUT_ROOT / "07_overfit_1000_diagnostic"
REPORT = OUT_ROOT / "reports/overfit_1000_diagnostic_report.txt"


def main() -> None:
    rows = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for r in rows:
        groups[r["experiment"]].append(r)
    lines = []
    lines.append("1000 Epoch Overfitting Diagnostic Report")
    lines.append("")
    lines.append("How to read this")
    lines.append("- best_epoch = epoch with lowest validation loss.")
    lines.append("- overfitting likely starts after best_epoch if train loss keeps going down but validation loss stops improving.")
    lines.append("- Full epoch-by-epoch curves are saved in each epoch_log.csv.")
    lines.append("")
    lines.append("Summary by experiment")
    for name, rs in sorted(groups.items()):
        best_epochs = [int(r["best_epoch"]) for r in rs]
        val_losses = [float(r["best_val_loss"]) for r in rs]
        line = f"- {name}: mean best_epoch {sum(best_epochs)/len(best_epochs):.1f}, range {min(best_epochs)}-{max(best_epochs)}, mean best_val_loss {sum(val_losses)/len(val_losses):.4f}, runs {len(rs)}"
        f1s = [float(r["test_f1"]) for r in rs if r.get("test_f1") is not None]
        if f1s:
            line += f", mean test F1 {sum(f1s)/len(f1s):.4f} +/- {st.pstdev(f1s):.4f}"
        lines.append(line)
    lines.append("")
    lines.append("Simple conclusion")
    lines.append("- If best_epoch is much lower than 1000, training longer is not useful for that setting.")
    lines.append("- The best checkpoint is still selected by validation loss, not final epoch.")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
