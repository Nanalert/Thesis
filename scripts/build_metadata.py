#!/usr/bin/env python3
"""Read README.txt and build one metadata file for all csv files."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

# Allow both direct execution and python -m from the project root.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROJECT = Path(__file__).resolve().parents[1]

from neural_net_test.scripts.project_paths import DATASET
import csv


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# =========================
# CONFIG (edit this section)
# =========================
DATA_ROOT = DATASET / "Data Sets"
README_PATH = DATASET / "README.txt"
# Do not overwrite the archived labels and four-fold assignments.
OUTPUT_DIR = PROJECT / "split/rebuilt"
INCLUDE_AMBIENT = False
REQUIRE_N3 = True
DETECTION_FOLDERS = {
    "EXP-2025-08-10",
    "EXP-2025-08-17",
    "EXP-2025-08-26",
}
# =========================

FOLDER_RE = re.compile(r"(EXP-\d{4}-\d{2}-\d{2})")
FILE_RE = re.compile(r"^\s*[-•]\s*(\d{2}\.\d{2}\.\d{2}-\d+)\s*:\s*(.*)$")
MINE_RE = re.compile(r",\s*[MМ]\s*$")


@dataclass
class Row:
    file_name: str
    csv_path: str
    experiment_folder: str
    description: str
    exists: bool
    is_detection_folder: bool
    is_ambient_noise: bool
    has_n3: bool
    label_known: bool
    label: int


def build_csv_lookup() -> dict[str, Path]:
    lookup: dict[str, Path] = {}
    for path in DATA_ROOT.rglob("*.csv"):
        lookup[path.stem] = path
    return lookup


def make_row(file_name: str, folder: str, description: str, lookup: dict[str, Path]) -> Row:
    csv_path = lookup.get(file_name)
    clean_desc = " ".join(description.split())
    desc_lower = clean_desc.lower()
    is_detection_folder = folder in DETECTION_FOLDERS
    is_ambient_noise = "ambient seismic noise" in desc_lower
    has_n3 = "n=3" in desc_lower.replace(" ", "")
    mine_found = 1 if MINE_RE.search(clean_desc) else 0

    row = Row(
        file_name=file_name,
        csv_path=str(csv_path.relative_to(PROJECT)) if csv_path else "",
        experiment_folder=folder,
        description=clean_desc,
        exists=csv_path is not None,
        is_detection_folder=is_detection_folder,
        is_ambient_noise=is_ambient_noise,
        has_n3=has_n3,
        label_known=False,
        label=-1,
    )

    use_label = is_detection_folder
    if not INCLUDE_AMBIENT and is_ambient_noise:
        use_label = False
    if REQUIRE_N3 and not has_n3:
        use_label = False

    if use_label:
        row.label_known = True
        row.label = mine_found

    return row


def parse_readme(lookup: dict[str, Path]) -> dict[str, Row]:
    lines = README_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
    rows: dict[str, Row] = {}
    current_folder = ""
    current_name = ""
    current_description = ""

    def save_current() -> None:
        nonlocal current_name, current_description
        if not current_name:
            return
        rows[current_name] = make_row(current_name, current_folder, current_description, lookup)
        current_name = ""
        current_description = ""

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if line.lower().startswith("data dictionary"):
            save_current()
            break

        folder_match = FOLDER_RE.search(line)
        if folder_match:
            save_current()
            current_folder = folder_match.group(1)
            continue

        file_match = FILE_RE.match(raw_line)
        if file_match:
            save_current()
            current_name = file_match.group(1)
            current_description = file_match.group(2).strip()
            continue

        if current_name:
            current_description = f"{current_description} {line}"

    save_current()
    return rows


def add_missing_files(rows: dict[str, Row], lookup: dict[str, Path]) -> list[Row]:
    all_rows = list(rows.values())

    for file_name, csv_path in sorted(lookup.items()):
        if file_name in rows:
            continue
        folder = csv_path.parent.name
        all_rows.append(
            Row(
                file_name=file_name,
                csv_path=str(csv_path.relative_to(PROJECT)),
                experiment_folder=folder,
                description="",
                exists=True,
                is_detection_folder=folder in DETECTION_FOLDERS,
                is_ambient_noise=False,
                has_n3=False,
                label_known=False,
                label=-1,
            )
        )

    return all_rows


def make_summary(rows: list[Row]) -> dict[str, int]:
    labeled_rows = [row for row in rows if row.label_known]
    return {
        "total": len(rows),
        "labeled": len(labeled_rows),
        "unlabeled": len(rows) - len(labeled_rows),
        "label_1": sum(1 for row in labeled_rows if row.label == 1),
        "label_0": sum(1 for row in labeled_rows if row.label == 0),
    }


def readme_labels() -> dict[str, int]:
    """The README, not an archived folder name, determines the simulator label."""
    rows = parse_readme(build_csv_lookup())
    labels = {name: row.label for name, row in rows.items() if row.label_known}
    if len(labels) != 44 or sum(labels.values()) != 29:
        raise ValueError("README labels changed. Check the dataset and parser before training.")
    return labels


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not README_PATH.exists():
        raise FileNotFoundError(f"README not found: {README_PATH}")

    lookup = build_csv_lookup()
    readme_rows = parse_readme(lookup)
    all_rows = add_missing_files(readme_rows, lookup)
    all_rows.sort(key=lambda row: row.file_name)

    metadata_path = OUTPUT_DIR / "metadata_all_files.csv"
    summary_path = OUTPUT_DIR / "metadata_summary.json"

    write_rows(metadata_path, [asdict(row) for row in all_rows])
    summary = make_summary(all_rows)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote: {metadata_path}")
    print(f"Wrote: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
