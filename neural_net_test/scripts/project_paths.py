"""Location of inputs and outputs, independent of the working directory."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data_play" / "Data Sets"
METADATA = PROJECT / "split" / "metadata_all_files.csv"
ARCHIVE = PROJECT / "neural_net_test"
OUT_ROOT = ARCHIVE / "runs_v2"
