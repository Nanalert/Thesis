# Seismic simulator classification

This project compares neural-network inputs for classifying lab recordings marked **simulator present** or **simulator absent**. These experiments do not establish field performance.

## Results

Scores are pooled across the 44 held-out recordings per seed, then averaged across six seeds. The primary threshold is 0.5.

| Split | F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| 4-fold | 0.937 | 91.7% | 91.0% |

The split is file-based and uses only the fold manifest. Each rotation uses 22 training, 11 validation and 11 test files with no overlap. Every file is tested once per seed. See [saved aggregate scores](neural_net_test/published_results/). These scores evaluate validation-selected settings, not a single universal model.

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
3. Check the split manifest under `neural_net_test/runs_v2/classification_readme_review/file/`.

```bash
python scripts/prepare_dataset.py "/path/to/extracted/SEISMIC-AL TRL-4"
python neural_net_test/scripts/run_grouped.py --check
```

The study uses 29 present and 15 absent recordings based on the source README. The tracked [fold manifest](split/file_folds.csv) preserves the original four-fold assignments. The prepared dataset stays local under `dataset/`.

Training is optional and is never started by CI. Run `python neural_net_test/scripts/run_grouped.py` for the four-fold study. Edit [classification.yaml](neural_net_test/classification.yaml) to set lengths, seeds and training parameters. Results, checkpoints and MLflow tracking stay local. Select settings on validation only; the fixed 0.5 threshold is primary. Exploratory intervals on new runs resample files within class and do not account for dependence between recordings.

## Exploratory work

These files show how the study developed. They are separate from the final four-fold workflow. Historical scores used earlier settings and, in some cases, earlier labels or test-based rankings. Do not compare them directly with the final scores above.

| Work | Evidence |
|---|---|
| Data analysis | [Notebooks](data_analysis/analysis_notebooks/) and [data quality and sensor checks](experiments/data_diagnostic_tests/) |
| Feature testing | [Scripts and saved report](experiments/feature_method_tests/) |
| Augmentation testing | [Scripts and saved reports](experiments/augmentation_tests/) |
| Combined feature testing | [Scripts and saved reports](experiments/combined_feature_tests/) |
| Other neural-network tests | [Methods inventory and aggregate scores](experiments/neural_network/results/) |

To run the data analysis notebooks, prepare the dataset as shown above, run `python scripts/build_metadata.py`, and install `jupyterlab seaborn`. The archived experiment scripts are available for inspection; their original split copies and checkpoints are not included. Running the final workflow does not launch them.

## Ethics and scope

This project was carried out for a bachelor's thesis to study how neural networks classify seismic recordings from controlled experiments with a landmine simulator. The project analyzes existing recordings; it does not involve building, handling, or detonating explosives.

The four-fold results describe performance on this dataset only. The model is not validated for field use and must not be used to decide whether an area is safe or to replace professional mine-clearance procedures.

## Dataset credit

**LLC SafeLine (2025).** *Detection of a LandMine in Chernozem Based of the Seismic Echo Signal of the Rayleigh Wave in the Transitional Frequency Range* (Version 1.0) [Dataset]. Zenodo. [doi:10.5281/zenodo.17484555](https://doi.org/10.5281/zenodo.17484555).

The dataset is not redistributed in this repository.
