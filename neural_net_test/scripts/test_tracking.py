"""CI checks using synthetic recordings and a temporary MLflow database. No training."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import build_metadata
from neural_net_test.scripts import common_nn, date_splits, run_grouped as runner
from neural_net_test.scripts.tracking import StudyTracker


class TrackingTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.store = self.root / "tracking"
        self.study = self.root / "study"
        stack.enter_context(patch.object(runner, "STUDY", self.study))
        stack.enter_context(patch.object(date_splits, "PROJECT", self.root))
        stack.enter_context(patch.object(build_metadata, "PROJECT", self.root))
        stack.enter_context(patch.object(build_metadata, "DATA_ROOT", self.root / "data"))
        stack.enter_context(patch.object(build_metadata, "README_PATH", self.root / "README.txt"))
        stack.enter_context(patch.object(date_splits, "FOLD_MANIFEST", self.root / "folds.csv"))
        common_nn._readme_labels.cache_clear()
        self.addCleanup(common_nn._readme_labels.cache_clear)
        stack.enter_context(patch.dict(runner.REPORT, gradcam=False, bootstrap_draws=100))
        self.make_dataset()

    def make_dataset(self):
        rng = np.random.default_rng(42)
        lines = []
        groups = [[], []]
        for day, present in ((10, 5), (17, 15), (26, 9)):
            folder = build_metadata.DATA_ROOT / f"EXP-2025-08-{day}"
            folder.mkdir(parents=True)
            lines.append(folder.name)
            for i in range(1, present + 6):
                name = f"25.08.{day}-{i}"
                label = i > 5
                marker = ", M" if label else ""
                if name == "25.08.26-14":
                    marker = ", \u041c"
                lines.append(f"- {name}: N=3{marker}")
                np.savetxt(folder / (name + ".csv"), rng.normal(size=(1000, 12)), fmt="%.5f",
                           delimiter=";", header=";".join(common_nn.CHANNEL_NAMES), comments="")
                groups[int(label)].append(name)
        build_metadata.README_PATH.write_text("\n".join(lines))
        # Allocate 11 per fold, with 7 or 8 positives, without copying recordings.
        rows = ["file_name,val_fold,test_fold"]
        for i, name in enumerate(groups[0] + groups[1]):
            rows.append(f"{name},{i % 4 + 1},{(i - 1) % 4 + 1}")
        date_splits.FOLD_MANIFEST.write_text("\n".join(rows) + "\n")

    def test_check_does_not_train_or_create_runs(self):
        with patch.object(runner, "StudyTracker", side_effect=AssertionError), \
             patch.object(runner.pipeline, "train_model", side_effect=AssertionError):
            runner.main(check_only=True)
        for protocol in ("date", "file"):
            self.assertTrue((self.study / protocol / "splits.json").exists())
        self.assertEqual(build_metadata.readme_labels()["25.08.26-14"], 1)

    def test_duplicate_recording_rejected(self):
        paths = list(build_metadata.DATA_ROOT.glob("*/*.csv"))
        paths[1].write_bytes(paths[0].read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(date_splits.prepare_rotations(build_metadata.readme_labels()))

    @staticmethod
    def simulate_fit(folder, cfg, train, val, seed):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "model.pt").write_bytes(b"synthetic checkpoint, never loaded")
        (folder / "epoch_log.csv").write_text("epoch,train_loss,val_loss\n1,0.6,0.7\n2,0.4,0.5\n")
        row = dict(setting=cfg["name"], seed=seed, best_epoch=2, val_loss=.5,
                   val_balanced_accuracy=.8, val_accuracy=.75, val_f1=.7, tuned_threshold=.35)
        common_nn.save_json(folder / "validation.json", row)
        return row

    def test_local_tracking_resume_and_failure(self):
        tracker = StudyTracker(self.store)
        client = tracker.client
        with patch.object(runner, "SEEDS", (42,)), patch.object(runner, "LENGTHS", (512,)), \
             patch.object(runner, "StudyTracker", return_value=tracker), \
             patch.object(runner, "fit_candidate", side_effect=self.simulate_fit), \
             patch.object(runner, "load_best", return_value=None), \
             patch.object(runner.pipeline, "predict_probs", side_effect=lambda m, x, y: np.full(len(y), .4)):
            for _ in range(2):
                runner.main(protocol="date")
        runs = client.search_runs([tracker.experiment])
        self.assertEqual(len(runs), 7)  # 1 study, 3 folds x 2 candidates
        parent, = [r for r in runs if r.data.tags["stage"] == "study"]
        self.assertIn("test_fixed_pooled_f1_mean", parent.data.metrics)
        self.assertIn("test_tuned_pooled_f1_mean", parent.data.metrics)
        self.assertIn("reports/summary.csv", [a.path for a in client.list_artifacts(parent.info.run_id, "reports")])
        for run in runs:
            self.assertEqual(run.info.status, "FINISHED")
            if run is parent:
                continue
            self.assertEqual(run.data.tags["mlflow.parentRunId"], parent.info.run_id)
            self.assertEqual(run.data.params["seed"], "42")
            self.assertEqual(run.data.metrics["best_val_f1"], .7)
            self.assertFalse(any(k.startswith("test_") for k in run.data.metrics))
            history = client.get_metric_history(run.info.run_id, "train_loss")
            self.assertEqual(sorted(m.step for m in history), [1, 2])
            self.assertIn("model.pt", [a.path for a in client.list_artifacts(run.info.run_id)])
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            with tracker._run("failure", "failure", {}, {}):
                raise RuntimeError("simulated failure")
        failed, = client.search_runs([tracker.experiment], "attributes.status = 'FAILED'")
        self.assertEqual(failed.info.run_name, "failure")
