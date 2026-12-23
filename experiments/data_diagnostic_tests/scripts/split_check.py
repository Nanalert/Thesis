#!/usr/bin/env python3
"""Check fold balance and train-vs-test similarity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Archived script; requires the original fold files and optional checkpoints.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.data_diagnostic_tests.scripts.shared import extract_file_features, load_csv12

# =========================
# CONFIG
# =========================
CV_SPLIT_DIR = (Path(__file__).resolve().parents[3] / "split/cv")
OUTPUT_DIR = (Path(__file__).resolve().parents[3] / "handling_2/split_check")
# =========================


def load_split(split_dir: Path, split_name: str) -> tuple[np.ndarray, np.ndarray]:
    x_list = []
    y_list = []
    for label in (0, 1):
        label_dir = split_dir / split_name / f"label_{label}"
        if not label_dir.exists():
            continue
        for csv_path in sorted(label_dir.glob("*.csv")):
            x_list.append(extract_file_features(load_csv12(csv_path), demean=True))
            y_list.append(float(label))
    return np.stack(x_list, axis=0).astype(np.float32), np.asarray(y_list, dtype=np.float32)


def pairwise_mean_min_distance(source: np.ndarray, target: np.ndarray) -> float:
    dists = np.sqrt(((source[:, None, :] - target[None, :, :]) ** 2).sum(axis=2))
    return float(dists.min(axis=1).mean())


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_dirs = sorted(path for path in CV_SPLIT_DIR.glob("fold_*") if path.is_dir())
    rows = []

    for fold_dir in fold_dirs:
        train_x, train_y = load_split(fold_dir, "train")
        val_x, val_y = load_split(fold_dir, "val")
        test_x, test_y = load_split(fold_dir, "test")

        rows.append(
            {
                "fold": fold_dir.name,
                "train_count": int(len(train_y)),
                "val_count": int(len(val_y)),
                "test_count": int(len(test_y)),
                "train_pos": int(train_y.sum()),
                "val_pos": int(val_y.sum()),
                "test_pos": int(test_y.sum()),
                "train_to_val_min_dist": pairwise_mean_min_distance(val_x, train_x),
                "train_to_test_min_dist": pairwise_mean_min_distance(test_x, train_x),
            }
        )

    (OUTPUT_DIR / "split_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = ["Split Check", "Per-fold counts and similarity:"]
    for row in rows:
        lines.append(
            f"- {row['fold']}: train={row['train_count']} val={row['val_count']} test={row['test_count']} "
            f"| pos(train/val/test)={row['train_pos']}/{row['val_pos']}/{row['test_pos']} "
            f"| minDist test->train={row['train_to_test_min_dist']:.3f}"
        )
    (OUTPUT_DIR / "split_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
