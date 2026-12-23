"""Post-run diagnostics. These never choose settings or fit models."""
from collections import defaultdict
import csv

import numpy as np
import torch

from .held_out_reports import METRICS, POLICIES


def _figure(rows):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(8, 3 * rows), constrained_layout=True)
    FigureCanvasAgg(fig)
    return fig


def learning_curve(folder, best_epoch):
    with (folder / "epoch_log.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    epoch = [int(row["epoch"]) for row in rows]
    fig = _figure(1)
    ax = fig.subplots()
    for key, label in (("train_loss", "Training"), ("val_loss", "Validation")):
        ax.plot(epoch, [float(row[key]) for row in rows], label=label)
    ax.axvline(best_epoch, color="gray", linestyle="--", label="Saved checkpoint")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy loss")
    ax.legend()
    fig.savefig(folder / "learning_curve.png", dpi=130)
    return epoch[-1]


def majority_baseline(train_labels, test_rows):
    """Use only the fold's training labels. On a tie predict absent."""
    label = int(np.mean(train_labels) > 0.5)
    return [dict(row, setting="training_majority", prediction=label, probability=float(label),
                 threshold=0.5) for row in test_rows if row["policy"] == POLICIES[0]]


def _scores(counts):
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    recall = tp / np.maximum(tp + fn, 1)
    specificity = tn / np.maximum(tn + fp, 1)
    return np.stack((2*tp / np.maximum(2*tp + fp + fn, 1),
                     (tp+tn) / np.maximum(tn+fp+fn+tp, 1), (recall+specificity)/2,
                     tp / np.maximum(tp+fp, 1), recall, specificity), axis=-1)


def bootstrap_intervals(rows, labels, draws):
    """Resample files within each label, sharing each draw across all seeds."""
    rng = np.random.default_rng(42)
    names = sorted(labels)
    file_index = {name: i for i, name in enumerate(names)}
    counts = np.zeros((draws, len(names)), dtype=int)
    for label in (0, 1):
        ids = [file_index[name] for name in names if labels[name] == label]
        counts[:, ids] = rng.multinomial(len(ids), [1/len(ids)]*len(ids), size=draws)
    tables = defaultdict(lambda: np.zeros((len(names), 4), dtype=int))
    for row in rows:
        index = 2*row["label"] + row["prediction"]
        tables[row["policy"], row["seed"]][file_index[row["file"]], index] += 1
    result = []
    for policy in sorted({p for p, _ in tables}):
        blocks = np.stack([table for (p, _), table in tables.items() if p == policy])
        estimates = _scores(counts @ blocks).mean(axis=0)
        lower, upper = np.quantile(estimates, [.025, .975], axis=0)
        center = _scores(blocks.sum(axis=1)).mean(axis=0)
        for i, metric in enumerate(METRICS):
            result.append(dict(policy=policy, metric=metric, estimate=float(center[i]),
                               lower_95=float(lower[i]), upper_95=float(upper[i]),
                               files=len(names), draws=draws, method="stratified_file_percentile"))
    return result


@torch.enable_grad()
def temporal_gradcam(model, x, target_layer, target_class):
    """Time importance for the chosen class; input is one normalized recording."""
    features = []
    hook = target_layer.register_forward_hook(lambda _, __, result: features.append(result))
    try:
        logit = model(x.detach().requires_grad_(True)).reshape(-1)[0]
        activation, = features
        grad, = torch.autograd.grad(logit if target_class else -logit, activation)
        heat = torch.relu((grad.mean(dim=-1, keepdim=True) * activation).sum(dim=1))[0]
        return (heat / heat.max().clamp_min(1e-12)).detach().cpu().numpy()
    finally:
        hook.remove()


def plot_gradcam(path, signal, heat, axis, title):
    fig = _figure(2)
    raw, cam = fig.subplots(2, 1, sharex=True)
    raw.plot(signal, linewidth=0.75)
    raw.set(title=title, ylabel=f"Amplitude\n{axis}")
    cam.fill_between(np.arange(len(heat)), heat, color="#d16628")
    cam.set(xlabel="Model input sample index", ylabel="Grad-CAM (0 to 1)", ylim=(0, 1.05))
    fig.savefig(path, dpi=130)
