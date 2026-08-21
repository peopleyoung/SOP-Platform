from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from threading import Event
from time import sleep
from typing import Any, Mapping
from uuid import uuid4

from sop_benchmark.evaluation import evaluate_directories
from sop_benchmark.io import write_json
from sop_benchmark.platform.service import PlatformService, sha256_bytes
from sop_benchmark.platform.storage import file_sha256
from sop_benchmark.predict import run_prediction
from sop_benchmark.train import TrainingCancelled, run_training


LOGGER = logging.getLogger("sop_benchmark.platform.worker")


class DurableTrainingWorker:
    def __init__(self, service: PlatformService, *, worker_id: str | None = None) -> None:
        self.service = service
        self.worker_id = worker_id or f"worker-{uuid4().hex[:12]}"
        self.stop_event = Event()

    def stop(self) -> None:
        self.stop_event.set()

    def run_once(self) -> bool:
        self.service.reconcile_training_runs()
        self.service.worker_heartbeat(self.worker_id, "idle")
        run = self.service.claim_training_run(self.worker_id)
        if run is None:
            return False
        self.service.worker_heartbeat(self.worker_id, "busy", run["id"])
        try:
            self._execute(run)
        except TrainingCancelled as exc:
            self.service.fail_training_run(
                run["id"], self.worker_id, "cancelled", str(exc), cancelled=True
            )
        except Exception as exc:
            LOGGER.exception("Training run %s failed", run["id"])
            self.service.fail_training_run(run["id"], self.worker_id, "training_failed", str(exc))
        finally:
            self.service.worker_heartbeat(self.worker_id, "idle")
        return True

    def run_forever(self, poll_seconds: float | None = None) -> None:
        interval = poll_seconds or self.service.settings.worker_poll_seconds
        self.service.reconcile_training_runs()
        while not self.stop_event.is_set():
            worked = self.run_once()
            if not worked:
                self.service.wait_for_training_work(interval)
                self.stop_event.wait(0.05)
        self.service.worker_heartbeat(self.worker_id, "stopped")

    def _execute(self, run: Mapping[str, Any]) -> None:
        run_id = str(run["id"])
        with tempfile.TemporaryDirectory(prefix=f"sop-run-{run_id[:8]}-") as directory:
            workspace = Path(directory)
            data_dir = workspace / "data"
            data_dir.mkdir(parents=True)
            self.service._materialize_dataset(run["dataset_version_id"], data_dir)
            if self.service.heartbeat_training_run(run_id, self.worker_id, 0.05):
                raise TrainingCancelled("Training was cancelled before startup")

            run_dir = workspace / "run"
            prediction_dir = workspace / "predictions"
            report_dir = workspace / "report"
            config = dict(run["config"])
            config.setdefault("device", os.getenv("SOP_WORKER_DEVICE", "cpu"))
            config.update(
                {
                    "data_dir": str(data_dir),
                    "run_dir": str(run_dir),
                    "prediction_dir": str(prediction_dir),
                    "report_dir": str(report_dir),
                }
            )
            write_json(run_dir / "config.json", config)
            self.service.update_training_run(
                run_id,
                expected_states=("preparing",),
                state="running",
                progress=0.08,
                worker_id=self.worker_id,
                message="Training started",
            )

            last_reported = [-1]

            def progress_callback(progress: float, stage: str) -> None:
                scaled = 0.08 + progress * 0.68
                bucket = int(scaled * 100)
                if bucket <= last_reported[0]:
                    return
                last_reported[0] = bucket
                cancelled = self.service.heartbeat_training_run(run_id, self.worker_id, scaled)
                if bucket % 5 == 0:
                    self.service.append_training_event(
                        run_id, "info", stage, progress=scaled, state="running"
                    )
                if cancelled:
                    raise TrainingCancelled("Training was cancelled by the operator")

            def log_callback(message: str) -> None:
                self.service.append_training_event(run_id, "info", message, state="running")

            def cancellation_callback() -> bool:
                return self.service.heartbeat_training_run(
                    run_id, self.worker_id, max(0.08, last_reported[0] / 100)
                )

            manifest = run_training(
                config,
                progress_callback=progress_callback,
                log_callback=log_callback,
                cancellation_callback=cancellation_callback,
            )
            self.service.update_training_run(
                run_id,
                expected_states=("running",),
                state="evaluating",
                progress=0.80,
                worker_id=self.worker_id,
                message="Evaluating checkpoint",
            )
            if self.service.heartbeat_training_run(run_id, self.worker_id, 0.82):
                raise TrainingCancelled("Training was cancelled before evaluation")

            prediction = run_prediction(config, run_dir / "checkpoint.pt")
            metrics = evaluate_directories(data_dir, prediction_dir, report_dir)
            report = {
                "run_id": run_id,
                "dataset_version_id": run["dataset_version_id"],
                "prediction": prediction,
                "metrics": metrics,
            }
            write_json(report_dir / "report.json", report)
            artifacts = self._store_run_artifacts(
                run_id,
                {
                    "checkpoint": run_dir / "checkpoint.pt",
                    "config": run_dir / "config.json",
                    "manifest": run_dir / "manifest.json",
                    "metrics": report_dir / "metrics.json",
                    "report": report_dir / "report.json",
                    "report_html": report_dir / "index.html",
                },
            )
            model = self.service.register_model(
                run_id, run_dir / "checkpoint.pt", manifest, metrics
            )
            self.service.complete_training_run(
                run_id, self.worker_id, artifacts, metrics, model["id"]
            )

    def _store_run_artifacts(
        self, run_id: str, artifacts: Mapping[str, Path]
    ) -> dict[str, dict[str, Any]]:
        output: dict[str, dict[str, Any]] = {}
        for name, path in artifacts.items():
            if not path.is_file():
                raise FileNotFoundError(f"required training artifact is missing: {name}")
            suffix = path.suffix or ".bin"
            key = f"runs/{run_id}/{name}{suffix}"
            self.service.storage.put_file(key, path)
            output[name] = {
                "storage_key": key,
                "sha256": file_sha256(path),
                "size_bytes": path.stat().st_size,
            }
        return output
