"""Prepare the study's headered CSVs from the extracted Zenodo dataset."""
import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neural_net_test.scripts.common_nn import CHANNEL_NAMES
from scripts import build_metadata


def prepare(source, destination):
    files = sorted((source / "Data Sets").glob("EXP-*/*.csv"))
    if len(files) != 128 or len({p.stem for p in files}) != 128:
        raise ValueError("Expected 128 uniquely named CSVs under Data Sets/EXP-*")
    readme = (source / "README.txt").read_bytes()
    if destination.exists():
        raise FileExistsError(f"Will not overwrite existing data: {destination}")
    if destination == source or source in destination.parents:
        raise ValueError("Choose an output outside the source archive")
    header = ";".join(CHANNEL_NAMES).encode("ascii")
    destination.mkdir(parents=True)
    (destination / "README.txt").write_bytes(readme)
    for path in files:
        out = destination / "Data Sets" / path.parent.name / path.name
        out.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as src, out.open("xb") as dst:
            if src.readline().rstrip(b"\r\n") != header:
                dst.write(header + b"\r\n")
            src.seek(0)
            shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted folder containing Data Sets and README.txt")
    args = parser.parse_args()
    output = build_metadata.DATA_PLAY_DIR
    # A checkout may already contain the DVC pointers in data_play.
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "prepared"
        targets = [output / name for name in ("README.txt", "Data Sets")]
        if any(path.exists() for path in targets):
            parser.error(f"Existing dataset in {output}; not overwritten")
        prepare(args.source.resolve(), staged)
        output.mkdir(exist_ok=True)
        for path in targets:
            (staged / path.name).rename(path)
    print(f"Prepared 128 CSVs in {output}")
