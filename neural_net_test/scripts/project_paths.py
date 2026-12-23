"""Location of inputs and outputs, independent of the working directory."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATASET = PROJECT / "dataset"
DATA = DATASET / "Data Sets"
ARCHIVE = PROJECT / "neural_net_test"
OUT_ROOT = ARCHIVE / "runs_v2"
