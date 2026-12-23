"""Compare inputs on validation, then test the locked choice once per fold and seed."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from statistics import fmean
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_net_test.scripts import signal_pipeline as pipeline
from neural_net_test.scripts.common_nn import (
    CHANNEL_NAMES, DEVICE, OUT_ROOT, binary_metrics, load_csv12, resize_signal,
    normalize_by_train, save_json, set_seed, tune_threshold,
)
from scripts.build_metadata import readme_labels
from neural_net_test.scripts.date_splits import prepare_rotations
from neural_net_test.scripts.held_out_reports import POLICIES, reports, write_csv
from neural_net_test.scripts.run_advanced_binary_classification import InceptionNet1D
from neural_net_test.scripts.tracking import StudyTracker
from neural_net_test.scripts.study_config import read_config
from neural_net_test.scripts.diagnostics import (
    bootstrap_intervals, learning_curve, majority_baseline, plot_gradcam, temporal_gradcam,
)

CONFIG = read_config()
STUDY = OUT_ROOT / CONFIG["study_name"]
LENGTHS = tuple(CONFIG["lengths"])
SEEDS = tuple(CONFIG["seeds"])
TRAIN = CONFIG["training"]
REPORT = CONFIG["report"]
KIND = "raw_derivative_energy"
SELECTION = "highest mean validation balanced accuracy at 0.5, then lowest mean validation loss"


def candidates(manifest):
    top4 = [r["index"] for r in manifest["ranking"][:4]]
    for name, axes in (("top4", top4), ("all12", list(range(12)))):
        for length in LENGTHS:
            yield {"name": f"{name}_{length}", "channels": axes, "length": length,
                   "sensor_axes": [CHANNEL_NAMES[i] for i in axes]}


def crops(paths, peak_axes):
    # Fix the peak location across candidates so channel count cannot shift the event.
    return [pipeline.peak_crop(load_csv12(p), peak_axes).copy() for p in paths]


def inputs(windows, cfg):
    return np.stack([pipeline.views_from_crop(w, cfg["channels"], KIND, cfg["length"])
                     for w in windows])


def resize_check(paths, top4):
    """Compare training waveforms before and after a round trip to the native grid."""
    rows = []
    for path, window in zip(paths, crops(paths, top4)):
        if len(window) != pipeline.PEAK_WINDOW_ROWS:
            raise ValueError(f"Short peak crop: {path}")
        peak = np.max(np.abs(window), axis=0)
        for length in LENGTHS:
            resized = resize_signal(window, length)
            restored = resize_signal(resized, len(window))
            rms_error = np.sqrt(np.mean((restored - window)**2, axis=0))
            peak_change = np.max(np.abs(resized), axis=0) - peak
            for i, axis in enumerate(CHANNEL_NAMES):
                rows.append(dict(file=path.name, axis=axis, in_top4=i in top4, length=length,
                                 waveform_rmse=float(rms_error[i]), original_peak=float(peak[i]),
                                 peak_change=float(peak_change[i])))
    return rows


def load_best(folder, n_inputs):
    model = InceptionNet1D(n_inputs, "gelu").to(DEVICE)
    model.load_state_dict(torch.load(folder / "model.pt", map_location=DEVICE, weights_only=True))
    return model


def fit_candidate(folder, cfg, train, val, seed):
    """This stage has access only to train and validation files."""
    x_train, y_train = train
    x_val, y_val = val
    result = folder / "validation.json"
    if result.exists() and (folder / "model.pt").is_file():
        return json.loads(result.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = InceptionNet1D(x_train.shape[1], "gelu").to(DEVICE)
    training = {key: value for key, value in TRAIN.items() if key != "batch_size"}
    batch = TRAIN["batch_size"]
    loss, epoch = pipeline.train_model(
        model, pipeline.make_loader(x_train, y_train, True, batch),
        pipeline.make_loader(x_val, y_val, False, batch), folder, **training,
    )
    if not np.isfinite(loss) or epoch < 1:
        raise ValueError(f"No valid checkpoint in {folder}")
    prob = pipeline.predict_probs(load_best(folder, x_val.shape[1]), x_val, y_val)
    if not np.isfinite(prob).all():
        raise ValueError("Non-finite validation predictions")
    prob = prob.astype(np.float64)
    fixed = binary_metrics(y_val, prob, 0.5)
    row = dict(setting=cfg["name"], seed=seed, best_epoch=epoch, val_loss=loss,
               val_balanced_accuracy=fixed["balanced_accuracy"], val_f1=fixed["f1"],
               val_accuracy=fixed["accuracy"], tuned_threshold=tune_threshold(y_val, prob))
    last = learning_curve(folder, epoch)
    row["epochs_run"] = last
    row["early_stopped"] = int(last < TRAIN["epochs"])
    row["epochs_after_best"] = last - epoch
    save_json(result, row)
    return row


def select_setting(rows):
    """Use one selection per fold, not the luckiest seed or a global test winner."""
    summaries = []
    for name in sorted({r["setting"] for r in rows}):
        group = [r for r in rows if r["setting"] == name]
        if sorted(r["seed"] for r in group) != sorted(SEEDS):
            raise ValueError(f"Missing or repeated validation seed: {name}")
        summaries.append({"setting": name, **{
            key: fmean(r[key] for r in group)
            for key in ("val_balanced_accuracy", "val_loss", "val_f1", "val_accuracy")
        }})
    summaries.sort(key=lambda r: (-r["val_balanced_accuracy"], r["val_loss"], r["setting"]))
    return summaries


def validate_fold(folder, manifest, train, val, settings, tracker, parent):
    top4 = [r["index"] for r in manifest["ranking"][:4]]
    train_crops, val_crops = crops(train[0], top4), crops(val[0], top4)
    rows = []
    for cfg in candidates(manifest):
        target = folder / cfg["name"]
        x_train, x_val, scaler = normalize_by_train(inputs(train_crops, cfg), inputs(val_crops, cfg))
        save_json(target / "config.json", dict(**cfg, normalization=scaler, peak_axes=top4))
        for seed in SEEDS:
            run_dir = target / f"seed_{seed}"
            context = tracker.candidate(parent, run_dir, settings["protocol"], manifest["fold"],
                                        cfg, seed, settings) if tracker else nullcontext()
            with context:
                rows.append(fit_candidate(run_dir, cfg, (x_train, train[1]), (x_val, val[1]), seed))
    ranking = select_setting(rows)
    winner = ranking[0]["setting"]
    write_csv(folder / "validation_per_seed.csv", rows)
    write_csv(folder / "validation_comparison.csv", ranking)
    choice = {"setting": winner, "selection": SELECTION,
              "thresholds": {str(r["seed"]): r["tuned_threshold"] for r in rows
                             if r["setting"] == winner}}
    save_json(folder / "choice.json", choice)
    return choice


def evaluate_fold(folder, fold, choice, test):
    target = folder / choice["setting"]
    cfg = json.loads((target / "config.json").read_text())
    paths, labels = test
    raw = inputs(crops(paths, cfg["peak_axes"]), cfg)
    x_test = pipeline.apply_scaler(raw, cfg["normalization"])
    rows = []
    for seed in SEEDS:
        model = load_best(target / f"seed_{seed}", x_test.shape[1])
        prob = pipeline.predict_probs(model, x_test, labels)
        if REPORT["gradcam"] and seed == SEEDS[0]:
            out = folder / "gradcam"
            out.mkdir(exist_ok=True)
            index = cfg["channels"].index(cfg["peak_axes"][0])
            for i, path in enumerate(paths):
                predicted = int(prob[i] >= 0.5)
                heat = temporal_gradcam(model, torch.as_tensor(x_test[i:i+1], device=DEVICE),
                                        model.net[2], predicted)
                plot_gradcam(out / f"{path.stem}.png", raw[i, index], heat,
                             CHANNEL_NAMES[cfg["peak_axes"][0]],
                             f"{path.name} | predicted {predicted} | label {int(labels[i])}")
                np.savetxt(out / f"{path.stem}.csv", heat, header="gradcam", comments="")
        for policy, threshold in zip(POLICIES, (0.5, choice["thresholds"][str(seed)])):
            for path, y, p in zip(paths, labels, prob):
                rows.append(dict(file=path.name, label=int(y), fold=fold, seed=seed,
                                 setting=choice["setting"], policy=policy, threshold=threshold,
                                 probability=float(p), prediction=int(float(p) >= threshold)))
    return rows


def run_protocol(protocol, labels, check_only, tracker=None):
    root = STUDY / protocol
    rotations = list(prepare_rotations(labels, protocol))
    settings = dict(label_source="readme", protocol=protocol, model="InceptionNet1D GELU",
                    views=KIND, lengths=list(LENGTHS), seeds=list(SEEDS), selection=SELECTION,
                    peak_rows=pipeline.PEAK_WINDOW_ROWS, peak_source="training top four",
                    **TRAIN, **REPORT)
    files = [p for _, split, _ in rotations for p in split["test"][0]]
    manifest = dict(settings=settings, rotations=[m for _, _, m in rotations],
                    sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    path = root / "splits.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Protocol or data changed. Choose a new STUDY folder.")
    if not path.exists():
        save_json(path, manifest)
    for fold, split, info in rotations:
        print(protocol, fold, {role: len(paths) for role, (paths, _) in split.items()})
        top4 = [r["index"] for r in info["ranking"][:4]]
        write_csv(root / f"fold_{fold}" / "resize_check_train.csv",
                  resize_check(split["train"][0], top4))
    if check_only:
        return
    context = tracker.protocol(root, manifest) if tracker else nullcontext()
    with context as parent:
        choices = {}
        for fold, split, info in rotations:
            choices[fold] = validate_fold(root / f"fold_{fold}", info, split["train"], split["val"],
                                          settings, tracker, parent)
        # Only the parent study sees held-out scores, after every choice is locked.
        results = evaluate_protocol(root, rotations, choices)
        if tracker:
            tracker.finish(parent, root, choices, results["summary"])


def evaluate_protocol(root, rotations, choices):
    predictions, baseline, expected, dates = [], [], {}, {}
    for fold, split, _ in rotations:
        paths, y = split["test"]
        expected.update({p.name: (fold, int(label)) for p, label in zip(paths, y)})
        dates.update({p.name: p.parent.name for p in paths})
        selected = evaluate_fold(root / f"fold_{fold}", fold, choices[fold], split["test"])
        predictions.extend(selected)
        baseline.extend(majority_baseline(split["train"][1], selected))
    results = reports(predictions, expected, SEEDS)
    dummy = reports(baseline, expected, SEEDS, policies=(POLICIES[0],))
    results.update({f"dummy_{key}": rows for key, rows in dummy.items()})
    results["confidence_intervals"] = bootstrap_intervals(predictions, dates, REPORT["bootstrap_draws"])
    results["dummy_confidence_intervals"] = bootstrap_intervals(baseline, dates, REPORT["bootstrap_draws"])
    for name, rows in results.items():
        write_csv(root / "reports" / f"{name}.csv", rows)
    return results


def main(check_only=False, protocol="both", track=True):
    labels = readme_labels()
    print(f"README: {sum(labels.values())} present, {len(labels)-sum(labels.values())} absent")
    tracker = StudyTracker() if track and not check_only else None
    for mode in (("date", "file") if protocol == "both" else (protocol,)):
        run_protocol(mode, labels, check_only, tracker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify and save splits without training")
    parser.add_argument("--protocol", choices=("both", "date", "file"), default="both")
    parser.add_argument("--labels", choices=("readme",), default="readme")
    parser.add_argument("--no-mlflow", action="store_true", help="Keep local files only")
    args = parser.parse_args()
    main(args.check, args.protocol, not args.no_mlflow)
