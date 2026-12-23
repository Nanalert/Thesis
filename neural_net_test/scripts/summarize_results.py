#!/usr/bin/env python3
"""Create short text summary after experiment scripts finish."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

if __package__:
    from .project_paths import OUT_ROOT
else:
    from project_paths import OUT_ROOT


ROOT = OUT_ROOT
REPORT = ROOT / "reports" / "neural_net_test_report.txt"


def load(name: str):
    p = ROOT / name / "summary.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def avg(rows, group_keys, metric):
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r[k] for k in group_keys)
        if metric in r and r[metric] == r[metric]:
            groups[key].append(float(r[metric]))
    out = []
    for key, vals in groups.items():
        out.append((key, sum(vals) / len(vals), len(vals)))
    return sorted(out, key=lambda x: x[1], reverse=True)


def main() -> None:
    lines = []
    binary = load("01_binary_classification")
    ssl = load("02_self_supervised")
    recon = load("03_channel_sensor_reconstruction")

    lines.append("Neural Network Test Report")
    lines.append("")
    lines.append("Rule")
    lines.append("- Only neural networks were tested.")
    lines.append("- Every setting used 4-fold CV and repeated seed runs.")
    lines.append("- Every run saved config.json, epoch_log.csv, metrics.json, and model.pt.")
    lines.append("")

    lines.append("1. Four-fold baselines only, fixed threshold 0.5")
    if binary:
        for key, score, n in sorted(avg(binary, ["arch"], "test_f1")):
            lines.append(f"- {key[0]}: mean test F1 = {score:.4f} from {n} runs")
    else:
        lines.append("- Not run yet.")
    lines.append("")

    lines.append("2. Self-supervised learning")
    if ssl:
        best = sorted(avg(ssl, ["data_mode", "arch"], "mse"), key=lambda x: x[1])
        for key, score, n in best:
            lines.append(f"- {key[0]} / {key[1]}: mean MSE = {score:.6f} from {n} runs")
    else:
        lines.append("- Not run yet.")
    lines.append("")

    lines.append("3. Channel/sensor reconstruction")
    if recon:
        best = sorted(avg(recon, ["task", "arch"], "mse"), key=lambda x: x[1])
        for key, score, n in best:
            lines.append(f"- {key[0]} / {key[1]}: mean MSE = {score:.6f} from {n} runs")
    else:
        lines.append("- Not run yet.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT)


if __name__ == "__main__":
    main()
