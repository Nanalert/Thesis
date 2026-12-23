CI and local MLflow
===================
From the project root, activate the installed environment:
  source .venv/bin/activate

On a fresh machine with Python 3.10, first create a virtual environment:
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r neural_net_test/requirements.txt
Use a compatible CUDA build instead of the CPU line for GPU training.

Checks only (no training):
  python -m unittest neural_net_test.scripts.test_workflow neural_net_test.scripts.test_tracking
  python neural_net_test/scripts/run_grouped.py --check

Dashboard:
  bash neural_net_test/scripts/mlflow_ui.sh
Open http://127.0.0.1:5000 and choose Seismic classification after the first run.
Stop the dashboard with Ctrl+C. It does not need to be open during training.

Tracking is on by default for run_grouped.py, including when called by run_all.py.
The older standalone experiments are not tracked. Use --no-mlflow for local
CSV/JSON/checkpoint files only. --check never creates MLflow runs.
Runs stay in .mlflow/ (SQLite database and artifacts); there is no remote
tracking service. Keep that folder and the original runs_v2 outputs together.

Each protocol gets a parent run with the splits, validation choices, final
scores and reports. Expand it for one child per setting, fold and seed.
The children contain validation results only. Epoch history is imported
from epoch_log.csv after each fit. Plot it by step, not wall-clock time.
The checkpoint is a PyTorch state dict (model.pt), not a deployed model.
Retrying the same study reuses its run IDs and completed local checkpoints.
Use a new STUDY folder name for a fresh experiment.

GitHub Actions runs syntax and CPU tests on pushes, pull requests and
manual triggers once this project is committed and pushed to GitHub.
Synthetic recordings exercise both splits and tracking without a dataset.
Three additional checks run when local data and archived metadata exist.
The tests never fit models or publish MLflow artifacts.

Study settings and diagnostics
==============================
Edit classification.yaml to change training settings. Give changed studies
a new study_name so their results cannot mix. The revised defaults allow 80
epochs, start allowing stopping at epoch 25, and wait 20 epochs without a
validation-loss improvement of at least 0.0001 (strictly greater).
The saved checkpoint still uses the lowest validation loss. Each fit saves
learning_curve.png, epochs_run, early_stopped and epochs_after_best.
Review these before deciding whether a longer run is useful; no claim is
made that the new settings improve results.

The training-majority baseline predicts the most common label in that
fold's training set (absent on a tie); see dummy_summary.csv. No training
or validation tuning is needed for it. confidence_intervals.csv reports
exploratory 95% bootstrap intervals by resampling whole recording dates.
It averages each metric across seeds within each resample. Only three dates
are available; these intervals are unstable and do not account for training
on a new site or refitting after resampling. Seed variation is reported
separately. Dummy intervals are also saved.

Grad-CAM saves a time heatmap and CSV for each held-out recording for the
first configured seed, once the fold choice is locked. The plot overlays
no raw channels: it displays one reference sensor axis above the heatmap
computed using all model inputs. The map highlights positive contributions
to the predicted class, not physical target location, causality or a
ranking of sensor axes. Disable gradcam in the YAML to skip these plots.

Local data versioning
---------------------
DVC is installed separately in .venv-dvc (dvc==3.67.1). Check status:
  DVC_NO_ANALYTICS=1 .venv-dvc/bin/dvc status
The tracked snapshot covers data_play/Data Sets, its README label rules,
and split/metadata_all_files.csv. A study also hashes its 44 labelled files
and records its resolved labels and fold membership. Check data changes
before intentionally running dvc add again. There is no remote or Git
history in this copy; the local cache is not an off-machine backup.
To share versions later, set up Git and an approved private DVC remote.
Do not commit duplicate dataset copies or historical checkpoints blindly.

Classification workflow: README labels
======================================

From the project root, check the data without training:
  python3 neural_net_test/scripts/run_grouped.py --check
  python3 -m unittest neural_net_test.scripts.test_workflow

To start classification training later:
  python3 neural_net_test/scripts/run_grouped.py
Use --protocol date or --protocol file to run just one plan.
run_all.py also runs separate historical tasks. It is not needed here.

Labels and splits
-----------------
The dataset README defines the simulator labels. There are 29 present and
15 absent files. The archive had 25.08.26-14.csv as absent; its README entry
ends with the simulator marker. Original files and historical scores are kept.
New classification outputs: runs_v2/classification_readme/

date/ is the primary study: train on one date, validate on a second, test
on the third. The three test groups have 10, 20 and 14 files.
file/ is a comparison: read the original assignments from split/file_folds.csv and use README
labels. Each rotation has 22 training, 11 validation and 11 test files.
Dates can overlap in this comparison. Do not mix the two sets of results.
Every file is tested once per seed in each plan.

Input comparison
----------------
Rank the 12 sensor axes using full-file RMS and the ANOVA F statistic on
training files only. Find the peak from the four highest-ranked axes and
keep the same 1,000-row section for every candidate in that fold.
Compare the top four axes and all 12 at lengths 512, 1000, 1024 and 2048.
1000 keeps all original samples. Longer inputs interpolate between samples;
they do not add measurements. Compute raw, first difference and 31-point
rolling RMS after resizing, so the RMS window spans different durations.
Fit normalization only on training files. Each resize_check_train.csv shows
the peak change and the waveform error after returning to the original grid.
Negative peak change means the absolute peak decreased. This does not measure
classification accuracy.

Selection and evaluation
------------------------
Use Inception with GELU for every candidate, seeds 42 and 101 to 105.
The full comparison is 8 settings x 6 seeds x 7 folds = 336 fits.
Keep the checkpoint with the lowest validation loss for each fit.
Within each fold, select the highest mean validation balanced accuracy
at 0.5 across seeds. Break ties by lower mean validation loss, then name.
validation_comparison.csv shows the comparison. choice.json records the
winner before testing. Only this setting is tested for each seed.
The score evaluates the selection procedure, not one universal setting.
Change study_name in classification.yaml before changing code or settings.

Reports are created after all folds in a plan finish:
- summary.csv: read fixed_0.5 / seeds_pooled_files first. Calculate metrics
  from all 44 held-out decisions per seed, then mean and sample SD across
  seeds. folds_equal_weight shows variation across seed-averaged folds.
- pooled_per_seed.csv: counts and scores across all 44 files for each seed.
- per_fold.csv and per_fold_seed.csv: fold averages, SD and individual scores.
- predictions.csv: each file, seed, probability, threshold and prediction.
- file_errors.csv: how often each file was wrong out of six seeds.
The secondary threshold maximizes validation F1 from 0.05 to 0.95 in steps
of 0.01. Ties use the lowest threshold. Apply it separately per fold and
seed, not as one averaged threshold. Do not select settings from test scores.

Historical experiments
----------------------
The old results and split/cv folders have not been relabelled. The common
four-fold loader reads labels from the README, not the old folder names.
Older exploratory grids may still use the historical test-based axis ranking.
Use run_grouped.py for the new comparison, not those older grids.
reports/historical_equal_seed.csv is an archive summary, not a new result.

Original experiment plan (historical, not the current defaults)
Neural Network Test Plan

Rule:
- Neural network only.
- No SVM, Random Forest, KNN, Naive Bayes, Voting, or tree models.

Experiments:
1. Binary classification
   - Task: mine absent vs mine present.
   - Data: 44 labeled files.
   - Split: existing 4-fold CV.
   - Metrics: F1, accuracy, precision, recall, balanced accuracy, ROC-AUC, PR-AUC, confusion matrix.

2. Self-supervised learning
   - Task: reconstruct full signal or masked signal.
   - Data mode A: only unlabeled files.
   - Data mode B: all 128 files.
   - Metrics: MSE, MAE, RMSE, R2, Pearson correlation.

3. Channel/sensor reconstruction
   - Task: predict missing sensor/channel from the others.
   - Data: files without needing labels.
   - Metrics: MSE, MAE, RMSE, R2, Pearson correlation.

Repeat rule:
- 6 seed settings total.
- seed 42 repeated 5 times to check deterministic stability.
- seed 101, 102, 103, 104, 105 used once each to check random-seed stability.

Saved for every run:
- config.json
- epoch_log.csv
- metrics.json
- model.pt

Sources used for choices:
- F1/precision/recall are useful for small or imbalanced binary classification.
- 1D CNN/FCN/Inception-style models are common for time-series classification.
- Autoencoder and masked autoencoder are common self-supervised reconstruction tasks.
- MSE/MAE/RMSE/R2/correlation are standard for reconstruction because output is a signal value.
