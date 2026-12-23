"""Build the date-held-out and file-level rotations from the same labelled files."""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from datetime import datetime

import numpy as np
from sklearn.feature_selection import f_classif

from scripts import build_metadata
from .common_nn import CHANNEL_NAMES, load_csv12
from .project_paths import METADATA, PROJECT


def label_sources():
    """Compare the archived labels with a fresh, read-only README parse."""
    with METADATA.open(newline="", encoding="utf-8-sig") as src:
        archived = {r["file_name"]: int(r["label"]) for r in csv.DictReader(src)
                    if r["label_known"].lower() == "true"}
    readme = build_metadata.readme_labels()
    if archived.keys() != readme.keys():
        raise ValueError("README and archive disagree on which files are labelled")
    differences = {name: {"archive": archived[name], "readme": readme[name]}
                   for name in sorted(archived) if archived[name] != readme[name]}
    return {"archive": archived, "readme": readme}, differences


def recordings(labels):
    lookup = build_metadata.build_csv_lookup()
    files = {}
    seen = set()
    for name in sorted(labels):
        path = lookup[name]
        date = datetime.strptime(name.split("-")[0], "%y.%m.%d").date().isoformat()
        if path.parent.name != "EXP-" + date:
            raise ValueError(f"Folder and recording date disagree: {name}")
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in seen:
            raise ValueError(f"Duplicate labelled recording: {path}")
        seen.add(digest)
        files[name] = path
    return files


FOLD_MANIFEST = PROJECT / "split" / "file_folds.csv"


def file_rotations(labels):
    files = recordings(labels)
    with FOLD_MANIFEST.open(newline="", encoding="utf-8") as src:
        rows = list(csv.DictReader(src))
    assignments = {r["file_name"]: (int(r["val_fold"]), int(r["test_fold"])) for r in rows}
    if (len(rows) != len(files) or assignments.keys() != files.keys()
            or any(v == t or v not in range(1, 5) or t not in range(1, 5)
                   for v, t in assignments.values())):
        raise ValueError(f"Invalid fold assignments in {FOLD_MANIFEST}")
    for fold in range(1, 5):
        split = {}
        for role in ("train", "val", "test"):
            names = [name for name, (val, test) in assignments.items()
                     if role == ("val" if fold == val else "test" if fold == test else "train")]
            paths = [files[name] for name in sorted(names)]
            y = np.asarray([labels[p.stem] for p in paths], dtype=np.float32)
            if len(paths) != (22 if role == "train" else 11) or set(y) != {0, 1}:
                raise ValueError(f"Invalid file fold {fold} {role}")
            split[role] = paths, y
        yield fold, split


def date_rotations(labels):
    groups = defaultdict(list)
    for name, path in recordings(labels).items():
        groups[path.parent.name].append((path, labels[name]))

    if len(groups) != 3 or len(labels) != 44:
        raise ValueError("Expected 44 unique labelled files from three recording dates")
    dates = sorted(groups)
    for i, date in enumerate(dates):
        split = {}
        for role, key in zip(("test", "val", "train"), (date, dates[(i + 1) % 3], dates[(i + 2) % 3])):
            paths, targets = zip(*sorted(groups[key]))
            if set(targets) != {0, 1}:
                raise ValueError(f"Expected both classes on {key}")
            split[role] = list(paths), np.asarray(targets, dtype=np.float32)
        yield i + 1, split


def rank_training_axes(paths, labels):
    """Rank the 12 axes by a one-way ANOVA F statistic on full-file RMS.

    This is a training-only feature filter, not a second classifier. It does
    not use the historical test-F1 ranking or any validation or test files.
    """
    rms = []
    for path in paths:
        x = load_csv12(path).astype(np.float64)
        rms.append(np.sqrt(np.mean(x ** 2, axis=0)))
    scores, _ = f_classif(np.stack(rms), labels)
    if not np.isfinite(scores).all():
        raise ValueError("Cannot rank constant or invalid inputs")
    return [{"index": int(i), "axis": CHANNEL_NAMES[i], "f_statistic": float(scores[i])}
            for i in np.argsort(-scores, kind="stable")]


def prepare_rotations(labels, protocol="date"):
    rotations = list({"date": date_rotations, "file": file_rotations}[protocol](labels))
    for fold, split in rotations:
        names = [p.stem for paths, _ in split.values() for p in paths]
        if sorted(names) != sorted(labels):
            raise ValueError(f"Missing or overlapping files in fold {fold}")
    for role in ("test", "val"):
        names = [p.stem for _, split in rotations for p in split[role][0]]
        if sorted(names) != sorted(labels):
            raise ValueError(f"Each recording must be in {role} exactly once")
    for fold, split in rotations:
        ranking = rank_training_axes(*split["train"])
        manifest = {
            "fold": fold,
            "selection": "Training-only full-recording RMS, ranked by ANOVA F",
            "ranking": ranking,
            "files": {
                role: [{"path": str(path.relative_to(PROJECT)), "label": int(y)}
                       for path, y in zip(paths, labels)]
                for role, (paths, labels) in split.items()
            },
        }
        yield fold, split, manifest
