#!/usr/bin/env python3
"""Create train/val/test folders from the metadata file."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROJECT = Path(__file__).resolve().parents[1]

from scripts.shared import read_rows

# =========================
# CONFIG (edit this section)
# =========================
# Do not overwrite the archived labels and four-fold assignments.
OUTPUT_DIR = PROJECT / "split/rebuilt"
METADATA_CSV = OUTPUT_DIR / "metadata_all_files.csv"
USE_CROSS_VALIDATION = True
NUM_FOLDS = 4
VAL_FRAC = 0.10
TEST_FRAC = 0.10
SEED = 42
CLEAN_OUTPUT_FIRST = True
USE_SYMLINK = False
# =========================


def make_label_groups(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups = {"0": [], "1": []}
    for row in rows:
        label = str(int(row["label"]))
        groups[label].append(row)
    return groups


def make_normal_split(rows: list[dict[str, str]]) -> dict[str, str]:
    rng = random.Random(SEED)
    groups = make_label_groups(rows)
    split_map: dict[str, str] = {}

    for group_rows in groups.values():
        rng.shuffle(group_rows)
        count = len(group_rows)
        test_count = int(round(count * TEST_FRAC))
        val_count = int(round(count * VAL_FRAC))

        if count >= 3 and test_count == 0:
            test_count = 1
        if count >= 4 and val_count == 0:
            val_count = 1
        if test_count + val_count >= count:
            extra = test_count + val_count - (count - 1)
            if extra > 0:
                val_count = max(0, val_count - extra)

        for index, row in enumerate(group_rows):
            if index < test_count:
                split_name = "test"
            elif index < test_count + val_count:
                split_name = "val"
            else:
                split_name = "train"
            split_map[row["file_name"]] = split_name

    return split_map


def make_cv_fold_map(rows: list[dict[str, str]]) -> dict[str, int]:
    rng = random.Random(SEED)
    groups = make_label_groups(rows)
    fold_map: dict[str, int] = {}

    for group_rows in groups.values():
        rng.shuffle(group_rows)
        for index, row in enumerate(group_rows):
            fold_map[row["file_name"]] = index % NUM_FOLDS

    return fold_map


def make_unlabeled_fold_map(rows: list[dict[str, str]]) -> dict[str, int]:
    rng = random.Random(SEED)
    shuffled_rows = rows[:]
    rng.shuffle(shuffled_rows)
    fold_map: dict[str, int] = {}

    for index, row in enumerate(shuffled_rows):
        fold_map[row["file_name"]] = index % NUM_FOLDS

    return fold_map


def put_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if USE_SYMLINK:
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def clean_output() -> None:
    for name in ["train", "val", "test", "train_unlabeled", "cv"]:
        path = OUTPUT_DIR / name
        if path.exists():
            shutil.rmtree(path)

    for name in ["split_manifest.json", "split_summary.json"]:
        path = OUTPUT_DIR / name
        if path.exists():
            path.unlink()


def save_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_normal_split(labeled_rows: list[dict[str, str]], unlabeled_rows: list[dict[str, str]]) -> None:
    split_map = make_normal_split(labeled_rows)
    manifest: list[dict[str, str]] = []

    for row in labeled_rows:
        split_name = split_map[row["file_name"]]
        label_folder = f"label_{int(row['label'])}"
        src = Path(row["csv_path"])
        dst = OUTPUT_DIR / split_name / label_folder / src.name
        put_file(src, dst)
        manifest.append(
            {
                "file_name": row["file_name"],
                "csv_path": str(src.relative_to(PROJECT)),
                "split": split_name,
                "label": str(row["label"]),
                "label_known": "True",
            }
        )

    for row in unlabeled_rows:
        src = Path(row["csv_path"])
        if not src.exists():
            continue
        dst = OUTPUT_DIR / "train_unlabeled" / src.name
        put_file(src, dst)
        manifest.append(
            {
                "file_name": row["file_name"],
                "csv_path": str(src.relative_to(PROJECT)),
                "split": "train_unlabeled",
                "label": "-1",
                "label_known": "False",
            }
        )

    summary = {
        "mode": "normal_split",
        "labeled_total": len(labeled_rows),
        "unlabeled_total": len(unlabeled_rows),
        "train_labeled": sum(1 for row in manifest if row["split"] == "train"),
        "val_labeled": sum(1 for row in manifest if row["split"] == "val"),
        "test_labeled": sum(1 for row in manifest if row["split"] == "test"),
        "train_unlabeled": sum(1 for row in manifest if row["split"] == "train_unlabeled"),
        "seed": SEED,
    }

    save_json(OUTPUT_DIR / "split_manifest.json", manifest)
    save_json(OUTPUT_DIR / "split_summary.json", summary)
    print(f"Wrote folder split to: {OUTPUT_DIR}")
    print(json.dumps(summary, indent=2))


def write_cv_split(labeled_rows: list[dict[str, str]], unlabeled_rows: list[dict[str, str]]) -> None:
    labeled_fold_map = make_cv_fold_map(labeled_rows)
    unlabeled_fold_map = make_unlabeled_fold_map(unlabeled_rows)
    manifest: list[dict[str, str]] = []
    fold_summaries: list[dict[str, int]] = []

    for fold_index in range(NUM_FOLDS):
        fold_name = f"fold_{fold_index + 1:02d}"
        fold_dir = OUTPUT_DIR / "cv" / fold_name
        val_fold = fold_index
        test_fold = (fold_index + 1) % NUM_FOLDS

        counts = {
            "fold": fold_index + 1,
            "train_labeled": 0,
            "val_labeled": 0,
            "test_labeled": 0,
            "train_unlabeled": 0,
        }

        for row in labeled_rows:
            row_fold = labeled_fold_map[row["file_name"]]
            if row_fold == val_fold:
                split_name = "val"
            elif row_fold == test_fold:
                split_name = "test"
            else:
                split_name = "train"

            src = Path(row["csv_path"])
            label_folder = f"label_{int(row['label'])}"
            dst = fold_dir / split_name / label_folder / src.name
            put_file(src, dst)
            counts[f"{split_name}_labeled"] += 1
            manifest.append(
                {
                    "fold": fold_name,
                    "file_name": row["file_name"],
                    "csv_path": str(src.relative_to(PROJECT)),
                    "split": split_name,
                    "label": str(row["label"]),
                    "label_known": "True",
                }
            )

        for row in unlabeled_rows:
            if unlabeled_fold_map[row["file_name"]] != fold_index:
                continue
            src = Path(row["csv_path"])
            if not src.exists():
                continue
            dst = fold_dir / "train_unlabeled" / src.name
            put_file(src, dst)
            counts["train_unlabeled"] += 1
            manifest.append(
                {
                    "fold": fold_name,
                    "file_name": row["file_name"],
                    "csv_path": str(src.relative_to(PROJECT)),
                    "split": "train_unlabeled",
                    "label": "-1",
                    "label_known": "False",
                }
            )

        fold_summaries.append(counts)

    summary = {
        "mode": "cross_validation",
        "num_folds": NUM_FOLDS,
        "labeled_total": len(labeled_rows),
        "unlabeled_total": len(unlabeled_rows),
        "seed": SEED,
        "folds": fold_summaries,
    }

    save_json(OUTPUT_DIR / "split_manifest.json", manifest)
    save_json(OUTPUT_DIR / "split_summary.json", summary)
    print(f"Wrote cross-validation split to: {OUTPUT_DIR / 'cv'}")
    print(json.dumps(summary, indent=2))


def main() -> None:
    rows = read_rows(METADATA_CSV)

    labeled_rows = []
    unlabeled_rows = []
    for row in rows:
        # Metadata from older checkouts contains stale absolute paths.
        src = PROJECT / "data_play" / "Data Sets" / row["experiment_folder"] / (row["file_name"] + ".csv")
        if not src.is_file():
            raise FileNotFoundError(src)
        row["csv_path"] = str(src)
        if str(row["label_known"]).lower() == "true":
            labeled_rows.append(row)
        else:
            unlabeled_rows.append(row)

    if not labeled_rows:
        raise RuntimeError("No labeled rows found. Run build_metadata.py first.")

    if CLEAN_OUTPUT_FIRST and OUTPUT_DIR.exists():
        clean_output()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if USE_CROSS_VALIDATION:
        write_cv_split(labeled_rows, unlabeled_rows)
    else:
        write_normal_split(labeled_rows, unlabeled_rows)


if __name__ == "__main__":
    main()
