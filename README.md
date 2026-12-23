# Seismic simulator classification

This project compares neural-network inputs for classifying lab recordings marked **simulator present** or **simulator absent**. These experiments do not establish field performance.

## Results

Scores are pooled across the 44 held-out recordings per seed, then averaged across six seeds. The primary threshold is 0.5.

| Split | F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| 3-fold, separate recording dates | 0.417 | 38.3% | 39.8% |
| 4-fold, recording dates can overlap | 0.937 | 91.7% | 91.0% |

The date-separated model also scored below its training-majority baseline (43.2% accuracy). The protocols differ in training-set size as well as date overlap, so the gap does not isolate a single cause. See [saved aggregate scores](neural_net_test/published_results/) and the [workflow notes](neural_net_test/README.txt). These scores evaluate validation-selected settings, not a single universal model.

## Setup

Use Python 3.10. Commands assume you are at the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r neural_net_test/requirements.txt
python -m unittest neural_net_test.scripts.test_workflow neural_net_test.scripts.test_tracking neural_net_test.scripts.test_diagnostics
```

The tests work without downloading the dataset. For GPU runs, use a compatible CUDA build of PyTorch instead of the CPU build.

## Reproduce the splits

1. Download the source from [LLC SafeLine, Zenodo, version 1.0](https://doi.org/10.5281/zenodo.17484555) and extract the directory containing `README.txt` and `Data Sets/`.
2. Run the commands below. The preparation script adds the sensor headers without changing the source measurements.
3. Check both split manifests under `neural_net_test/runs_v2/classification_readme_review/`.

```bash
python scripts/prepare_dataset.py "/path/to/extracted/SEISMIC-AL TRL-4"
python neural_net_test/scripts/run_grouped.py --check
```

The study uses 29 present and 15 absent recordings based on the source README. The tracked [fold manifest](split/file_folds.csv) preserves exactly which file was held out in each four-fold rotation. The current workflow does not require the legacy `split/cv/` copies. DVC pointers record the original local snapshots; there is no configured remote, and `dvc pull` is not required for this setup. No dataset redistribution rights are asserted here.

Training is optional and is never started by CI. When ready, run `python neural_net_test/scripts/run_grouped.py --protocol date` for the primary protocol, or omit `--protocol date` for both. Results and MLflow tracking stay local. The notebook sources are optional: install `jupyterlab seaborn`, run `python scripts/build_metadata.py`, then open `data_analysis/analysis_notebooks/` from Jupyter. Some notebooks describe historical exploratory settings, not the current training protocol.

## Before publishing

Review staged files and choose a code license before granting reuse rights. The repository excludes raw recordings, local caches, historical runs, checkpoints, thesis drafts and third-party PDFs. CI runs automatically once pushed to GitHub. No credentials or DVC remote are required for its synthetic-data tests.
