"""Checks for study settings and diagnostics, without model training."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from .diagnostics import (
    bootstrap_intervals, learning_curve, majority_baseline, plot_gradcam, temporal_gradcam,
)
from .held_out_reports import POLICIES
from .run_advanced_binary_classification import InceptionNet1D
from .signal_pipeline import EarlyStop
from .study_config import CONFIG, read_config


class DiagnosticTests(unittest.TestCase):
    def test_config(self):
        cfg = read_config()
        self.assertIn(1000, cfg["lengths"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.yaml"
            path.write_text(CONFIG.read_text().replace("min_epochs: 25", "min_epochs: 9999"))
            with self.assertRaisesRegex(ValueError, "must not exceed"):
                read_config(path)

    def test_early_stop_and_minimum_epochs(self):
        stop = EarlyStop(patience=2, min_epochs=4, min_delta=.01)
        self.assertEqual([stop.stop(i, v) for i, v in enumerate([.5, .499, .498, .497], 1)],
                         [False, False, False, True])
        stop = EarlyStop(patience=2, min_epochs=1, min_delta=.01)
        self.assertEqual([stop.stop(i, v) for i, v in enumerate([.5, .498, .47, .469, .468], 1)],
                         [False, False, False, False, True])

    def test_baseline_and_bootstrap(self):
        rows = [dict(file=str(i), policy=POLICIES[0], seed=seed, label=i%2, prediction=i%2)
                for seed in (42, 101) for i in range(6)]
        dates = {str(i): str(i//2) for i in range(6)}
        perfect = bootstrap_intervals(rows, dates, 100)
        self.assertTrue(all(r["lower_95"] == r["upper_95"] == 1 for r in perfect))
        dummy = majority_baseline([0, 0, 1], rows)
        self.assertTrue(all(r["prediction"] == 0 for r in dummy))
        intervals = bootstrap_intervals(dummy, dates, 100)
        self.assertEqual(intervals, bootstrap_intervals(dummy, dates, 100))
        self.assertEqual(next(r for r in intervals if r["metric"] == "balanced_accuracy")["estimate"], .5)

    def test_gradcam_and_learning_curve(self):
        model = InceptionNet1D(12, "gelu").eval()
        x = torch.linspace(-1, 1, 32).repeat(1, 12, 1)
        with torch.no_grad():
            for cls in (0, 1):
                heat = temporal_gradcam(model, x, model.net[2], cls)
                self.assertEqual(heat.shape, (32,))
                self.assertTrue(np.all(np.isfinite(heat) & (heat >= 0) & (heat <= 1)))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertFalse(model.net[2]._forward_hooks)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "epoch_log.csv").write_text("epoch,train_loss,val_loss\n1,0.5,0.7\n2,0.4,0.8\n")
            self.assertEqual(learning_curve(path, 1), 2)
            plot_gradcam(path / "example.png", x[0, 0].numpy(), heat, "Sensor 1, X", "Example")
            for name in ("learning_curve.png", "example.png"):
                self.assertGreater((path / name).stat().st_size, 100)
