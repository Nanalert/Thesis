#!/usr/bin/env python3
"""Check raw file quality and find possible outliers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Archived script; requires the original fold files and optional checkpoints.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.data_diagnostic_tests.scripts.shared import load_csv12

# =========================
# CONFIG
# =========================
DATA_ROOT = (Path(__file__).resolve().parents[3] / "dataset/Data Sets")
OUTPUT_DIR = (Path(__file__).resolve().parents[3] / "handling_2/data_quality_check")
# =========================


def file_summary(path: Path) -> dict[str, float | str]:
    x = load_csv12(path)
    return {
        "path": str(path),
        "rows": int(x.shape[0]),
        "cols": int(x.shape[1]),
        "mean_abs": float(np.abs(x).mean()),
        "std_mean": float(x.std(axis=0).mean()),
        "global_min": float(x.min()),
        "global_max": float(x.max()),
        "channel_std_min": float(x.std(axis=0).min()),
        "channel_std_max": float(x.std(axis=0).max()),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_paths = sorted(DATA_ROOT.glob("EXP-*/*.csv"))
    rows = [file_summary(path) for path in csv_paths]

    lengths = np.asarray([float(row["rows"]) for row in rows], dtype=np.float32)
    mean_abs = np.asarray([float(row["mean_abs"]) for row in rows], dtype=np.float32)
    std_mean = np.asarray([float(row["std_mean"]) for row in rows], dtype=np.float32)

    def robust_z(values: np.ndarray) -> np.ndarray:
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        if mad < 1e-3:
            std = values.std() + 1e-6
            return (values - values.mean()) / std
        return 0.6745 * (values - median) / mad

    length_z = np.abs(robust_z(lengths))
    mean_abs_z = np.abs(robust_z(mean_abs))
    std_mean_z = np.abs(robust_z(std_mean))
    outlier_score = length_z + mean_abs_z + std_mean_z

    enriched = []
    for idx, row in enumerate(rows):
        item = dict(row)
        item["length_z"] = float(length_z[idx])
        item["mean_abs_z"] = float(mean_abs_z[idx])
        item["std_mean_z"] = float(std_mean_z[idx])
        item["outlier_score"] = float(outlier_score[idx])
        enriched.append(item)

    enriched.sort(key=lambda item: float(item["outlier_score"]), reverse=True)

    summary = {
        "num_files": len(enriched),
        "min_rows": int(min(lengths)),
        "max_rows": int(max(lengths)),
        "median_rows": float(np.median(lengths)),
        "top_10_outliers": enriched[:10],
    }

    (OUTPUT_DIR / "quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "Data Quality Check",
        f"Files checked: {len(enriched)}",
        f"Row range: {int(min(lengths))} to {int(max(lengths))}",
        "Top possible outliers:",
    ]
    for item in enriched[:5]:
        lines.append(f"- {Path(str(item['path'])).name}: score={item['outlier_score']:.3f}")
    (OUTPUT_DIR / "quality_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
