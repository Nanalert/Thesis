#!/usr/bin/env python3
"""Run grouped classification, the original three tasks and their summaries."""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", choices=("readme",), default="readme")
    parser.add_argument("--check", action="store_true", help="Check the four-fold classification split only")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable tracking for classification")
    args = parser.parse_args()
    for script in [
        "run_grouped.py",
        "run_binary_classification.py",
        "run_self_supervised.py",
        "run_channel_sensor_reconstruction.py",
        "summarize_results.py",
        "summarize_classification.py",
    ]:
        print(f"\n=== {script} ===")
        flags = ["--labels", args.labels] if script == "run_grouped.py" and args.labels else []
        if script == "run_grouped.py" and args.no_mlflow:
            flags.append("--no-mlflow")
        if args.check:
            flags.append("--check")
        subprocess.run([sys.executable, str(HERE / script), *flags], check=True)
        if args.check:
            break
