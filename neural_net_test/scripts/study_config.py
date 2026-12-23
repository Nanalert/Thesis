"""Read and validate the classification YAML settings."""
from pathlib import Path
import math
import re

import yaml

from .project_paths import ARCHIVE

CONFIG = ARCHIVE / "classification.yaml"


def read_config(path=CONFIG):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    fields = {"study_name", "lengths", "seeds", "training", "report"}

    def integer(value, minimum=1):
        return type(value) is int and value >= minimum

    def numbers(value, minimum):
        return (isinstance(value, list) and bool(value)
                and all(integer(v, minimum) for v in value) and len(set(value)) == len(value))

    if not isinstance(cfg, dict) or set(cfg) != fields:
        raise ValueError(f"Expected YAML fields: {sorted(fields)}")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", str(cfg["study_name"])):
        raise ValueError("Invalid study_name")
    if not numbers(cfg["lengths"], 31) or not numbers(cfg["seeds"], 0):
        raise ValueError("Lengths and seeds must be nonempty lists of distinct integers")
    if max(cfg["seeds"]) >= 2**32:
        raise ValueError("Seeds must fit in an unsigned 32-bit integer")
    train = cfg["training"]
    if not isinstance(train, dict) or set(train) != {
        "epochs", "batch_size", "learning_rate", "patience", "min_epochs", "min_delta",
    }:
        raise ValueError("Invalid training fields")
    if not all(integer(train[key]) for key in ("epochs", "batch_size", "patience", "min_epochs")):
        raise ValueError("Training counts must be positive integers")
    if train["min_epochs"] > train["epochs"]:
        raise ValueError("min_epochs must not exceed epochs")
    for key in ("min_delta", "learning_rate"):
        if type(train[key]) not in (int, float) or not math.isfinite(train[key]) or train[key] < 0:
            raise ValueError(f"Invalid {key}")
    if train["learning_rate"] == 0:
        raise ValueError("learning_rate must be positive")
    report = cfg["report"]
    if (not isinstance(report, dict) or set(report) != {"bootstrap_draws", "gradcam"}
            or not integer(report["bootstrap_draws"], 100) or type(report["gradcam"]) is not bool):
        raise ValueError("Expected bootstrap_draws >= 100 and gradcam true or false")
    return cfg
