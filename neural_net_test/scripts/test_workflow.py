"""Read-only regression checks. No fitting and no training."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from neural_net_test.scripts import common_nn as nn
from neural_net_test.scripts import run_grouped, signal_pipeline
from neural_net_test.scripts.date_splits import date_rotations, file_rotations, label_sources
from neural_net_test.scripts.held_out_reports import reports, POLICIES
from neural_net_test.scripts.project_paths import PROJECT, DATA, METADATA
from neural_net_test.scripts.summarize_classification import aggregate, FIELDS


requires_dataset = unittest.skipUnless(
    DATA.is_dir() and METADATA.exists(), "Local dataset not checked out"
)


class WorkflowTests(unittest.TestCase):
    def test_sensor_names_and_ranking(self):
        path = PROJECT / "data_diagnostic_tests/channel_analysis/channel_ranking.json"
        if path.exists():
            ranks = [int(r["channel"].split("_")[1]) - 1 for r in json.loads(path.read_text())]
            self.assertEqual(nn.RANKED_CHANNELS, ranks)
        self.assertEqual(sorted(nn.RANKED_CHANNELS), list(range(12)))
        self.assertEqual([nn.CHANNEL_NAMES[i] for i in nn.TOP4_CHANNELS], [
            "Sensor 3 (far), Y2", "Sensor 2 (middle), Z",
            "Sensor 2 (middle), Y2", "Sensor 1 (near), Y1",
        ])
        for i, axes in enumerate((nn.SENSOR_1, nn.SENSOR_2, nn.SENSOR_3), 1):
            self.assertTrue(all(nn.CHANNEL_NAMES[j].startswith(f"Sensor {i} ") for j in axes))

    @requires_dataset
    def test_date_holdout_and_coverage(self):
        sources, _ = label_sources()
        for labels in sources.values():
            roles = {"train": [], "val": [], "test": []}
            for _, split in date_rotations(labels):
                dates = []
                for role, (paths, y) in split.items():
                    folders = {p.parent for p in paths}
                    self.assertEqual(len(folders), 1)
                    dates.extend(folders)
                    self.assertEqual(set(y), {0, 1})
                    roles[role].extend(p.stem for p in paths)
                self.assertEqual(len(set(dates)), 3)
            for names in roles.values():
                self.assertCountEqual(names, list(labels))

    @requires_dataset
    def test_readme_labels_and_four_fold(self):
        labels = label_sources()[0]["readme"]
        self.assertEqual((len(labels), sum(labels.values())), (44, 29))
        self.assertEqual(labels["25.08.26-14"], 1)
        tested = []
        for fold, split in file_rotations(labels):
            train, val, test = [split[k][0] for k in ("train", "val", "test")]
            self.assertEqual((len(train), len(val), len(test)), (22, 11, 11))
            self.assertEqual(len(set(train + val + test)), 44)
            for role in split:
                paths, y = split[role]
                self.assertEqual(list(y), [labels[p.stem] for p in paths])
            tested.extend(p.stem for p in test)
        self.assertCountEqual(tested, list(labels))

    @requires_dataset
    def test_default_checks_both_protocols_with_readme(self):
        labels = label_sources()[0]["readme"]
        with patch.object(run_grouped, "run_protocol") as run:
            run_grouped.main(check_only=True)
            self.assertEqual([x.args for x in run.call_args_list],
                             [(mode, labels, True, None) for mode in ("date", "file")])

    def test_validation_only_selection(self):
        rows = [dict(seed=seed, setting=name, val_loss=loss, val_balanced_accuracy=bal,
                     val_f1=.8, val_accuracy=.7, test_f1=1-bal)
                for seed in run_grouped.SEEDS
                for name, loss, bal in [("A", .3, .7), ("B", .4, .9), ("C", .2, .9)]]
        self.assertEqual(run_grouped.select_setting(rows)[0]["setting"], "C")
        with self.assertRaises(ValueError):
            run_grouped.select_setting(rows[:-1])

    def test_pooled_file_metrics_and_errors(self):
        expected = {str(i): (1 if i < 2 else 2, i % 2) for i in range(6)}
        rows = []
        for policy in POLICIES:
            for seed in (42, 101):
                for name, (fold, label) in expected.items():
                    wrong = name == "1" or (seed == 42 and name == "3")
                    pred = int(not label) if wrong else label
                    rows.append(dict(file=name, fold=fold, label=label, prediction=pred,
                                     probability=float(pred), policy=policy, threshold=.5,
                                     seed=seed, setting="A"))
        result = reports(rows, expected, [42, 101])
        self.assertAlmostEqual(result["summary"][0]["accuracy_mean"], .75)
        self.assertNotEqual(result["summary"][1]["accuracy_mean"], .75)
        self.assertGreater(result["summary"][0]["accuracy_sd"], 0)
        self.assertEqual(result["file_errors"][0]["mistakes"], 2)
        for bad in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                reports(bad, expected, [42, 101])

    def test_comparison_shapes_and_scaler_reuse(self):
        ranking = [{"index": i} for i in range(12)]
        candidates = list(run_grouped.candidates({"ranking": ranking}))
        self.assertEqual(len(candidates), 8)
        x = np.random.default_rng(42).normal(size=(1000, 12)).astype(np.float32)
        for cfg in candidates:
            z = run_grouped.inputs([x], cfg)
            n = len(cfg["channels"])
            self.assertEqual(z.shape, (1, 3*n, cfg["length"]))
            if cfg["length"] == 1000:
                np.testing.assert_array_equal(z[0, :n].T, x[:, :n])
            _, scaled, scaler = nn.normalize_by_train(z, z+1)
            np.testing.assert_allclose(scaled, signal_pipeline.apply_scaler(z+1, scaler))

    def test_unique_seeds(self):
        self.assertCountEqual([s for _, s in nn.SEED_RUNS], [42, 101, 102, 103, 104, 105])

    def test_repeated_seed_does_not_change_weight(self):
        zero = dict.fromkeys(FIELDS, 0)
        one = dict.fromkeys(FIELDS, 1)
        records = [(1, 42, one)] * 5 + [(1, 101, zero), (2, 42, zero), (2, 101, zero)]
        self.assertEqual(aggregate(records, [1, 2], [42, 101])["f1"], 0.25)
        self.assertEqual(aggregate(records[:-1], [1, 2], [42, 101])["status"], "incomplete")
        self.assertEqual(aggregate([], [1], [42])["status"], "not_saved")

    def test_threshold_uses_validation_only(self):
        y = np.array([0, 1, 0, 1])
        prob = np.array([.1, .3, .15, .4])
        first = nn.threshold_metrics(y, prob, y, prob)
        second = nn.threshold_metrics(y, prob, 1-y, prob)
        self.assertEqual(first["test_fixed_0_5"]["threshold"], 0.5)
        self.assertAlmostEqual(first["test_tuned_threshold"]["threshold"], .16)
        self.assertEqual(first["test_tuned_threshold"]["threshold"],
                         second["test_tuned_threshold"]["threshold"])

    def test_peak_edges_and_normalization(self):
        for i in (0, 1999):
            x = np.zeros((2000, 12), dtype=np.float32)
            x[i, nn.TOP4_CHANNELS] = 3
            views = signal_pipeline.transform_signal(x, nn.TOP4_CHANNELS, "raw_derivative_energy")
            self.assertEqual(views.shape, (12, 512))
            self.assertEqual(views[0].max(), 3)
            self.assertTrue((views[4:8, 0] == 0).all())
            self.assertTrue((views[8:] >= 0).all())
            train = views[None, :, :]
            _, _, _, stats = signal_pipeline.normalize(train, train+10, train+20)
            np.testing.assert_allclose(stats["mean"], views.mean(axis=1))


if __name__ == "__main__":
    unittest.main()
