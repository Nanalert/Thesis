"""Local MLflow tracking. The CSV and JSON files remain the source of truth."""
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import time

from .project_paths import PROJECT

STORE = PROJECT / ".mlflow"


class StudyTracker:
    def __init__(self, store=STORE):
        os.environ.setdefault("MLFLOW_ENABLE_TELEMETRY", "false")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        try:
            from mlflow import MlflowClient
        except ModuleNotFoundError as exc:
            raise RuntimeError("Install neural_net_test/requirements.txt in your environment "
                               "or pass --no-mlflow to keep only local files.") from exc

        store = Path(store).resolve()
        store.mkdir(parents=True, exist_ok=True)
        self.client = MlflowClient(tracking_uri=f"sqlite:///{store / 'mlflow.db'}")
        name = "Seismic classification"
        experiment = self.client.get_experiment_by_name(name)
        self.experiment = (experiment.experiment_id if experiment else
                           self.client.create_experiment(name, artifact_location=(store / "artifacts").as_uri()))

    @contextmanager
    def _run(self, key, name, tags, params):
        from mlflow.entities import Param

        # A retry reopens the same logical run, even after a process interruption.
        matches = self.client.search_runs([self.experiment], f"tags.study_key = '{key}'", max_results=1)
        if matches:
            run_id = matches[0].info.run_id
            self.client.update_run(run_id, status="RUNNING")
        else:
            run_id = self.client.create_run(
                self.experiment, run_name=name, tags={**tags, "study_key": key}
            ).info.run_id
        try:
            self.client.log_batch(run_id, params=[Param(k, str(v)) for k, v in params.items()])
            yield run_id
        except BaseException as exc:
            self.client.set_terminated(run_id, "KILLED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
            raise
        else:
            self.client.set_terminated(run_id)

    @contextmanager
    def protocol(self, root, manifest):
        settings = manifest["settings"]
        protocol = settings["protocol"]
        identity = json.dumps([root.parent.name, manifest], sort_keys=True).encode()
        key = hashlib.sha256(identity).hexdigest()
        tags = {"stage": "study", "protocol": protocol}
        with self._run(key, f"{root.parent.name} - {protocol}", tags, settings) as parent:
            self.client.log_artifact(parent, str(root / "splits.json"))
            yield parent

    def _log_metrics(self, run_id, values, step=0):
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        metrics = [Metric(k, float(v), now, step) for k, v in values.items()]
        self.client.log_batch(run_id, metrics=metrics)

    @contextmanager
    def candidate(self, parent, folder, protocol, fold, cfg, seed, settings):
        from mlflow.entities import Metric

        name = f"{protocol} - fold {fold} - {cfg['name']} - seed {seed}"
        key = hashlib.sha256(f"{parent}:{name}".encode()).hexdigest()
        tags = {"mlflow.parentRunId": parent, "stage": "validation", "protocol": protocol}
        params = dict(settings, fold=fold, seed=seed, setting=cfg["name"], length=cfg["length"],
                      axis_count=len(cfg["channels"]), sensor_axes="; ".join(cfg["sensor_axes"]))
        with self._run(key, name, tags, params) as run_id:
            yield
            result = json.loads((folder / "validation.json").read_text())
            self._log_metrics(run_id, {"best_" + k if k.startswith("val_") else k: v
                                       for k, v in result.items() if k not in ("setting", "seed")})
            # Batch the epoch history from disk so logging cannot change the training loop.
            with (folder / "epoch_log.csv").open(newline="") as src:
                records = list(csv.DictReader(src))
            stamp = self.client.get_run(run_id).info.start_time
            metrics = [Metric(k, float(v), stamp + int(row["epoch"]), int(row["epoch"]))
                       for row in records for k, v in row.items() if k != "epoch"]
            for start in range(0, len(metrics), 500):
                self.client.log_batch(run_id, metrics=metrics[start:start + 500])
            for file in ("epoch_log.csv", "validation.json", "model.pt"):
                self.client.log_artifact(run_id, str(folder / file))
            if (folder / "learning_curve.png").exists():
                self.client.log_artifact(run_id, str(folder / "learning_curve.png"))
            self.client.log_artifact(run_id, str(folder.parent / "config.json"))

    def finish(self, parent, root, choices, summary):
        for fold, choice in choices.items():
            name = f"fold_{fold}"
            self.client.set_tag(parent, name + "_choice", choice["setting"])
            for file in ("choice.json", "validation_comparison.csv", "validation_per_seed.csv",
                         "resize_check_train.csv"):
                self.client.log_artifact(parent, str(root / name / file), artifact_path=name)
            heatmaps = root / name / "gradcam"
            if heatmaps.is_dir():
                self.client.log_artifacts(parent, str(heatmaps), artifact_path=f"{name}/gradcam")
        self.client.log_artifacts(parent, str(root / "reports"), artifact_path="reports")
        for row in summary:
            prefix = "fixed" if row["policy"] == "fixed_0.5" else "tuned"
            scope = "pooled" if row["variation"] == "seeds_pooled_files" else "folds"
            self._log_metrics(parent, {f"test_{prefix}_{scope}_{k}": v for k, v in row.items()
                                       if k not in ("policy", "variation")})
