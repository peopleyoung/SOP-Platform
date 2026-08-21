from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from sop_benchmark.platform.config import PlatformSettings, sqlite_url
from sop_benchmark.platform.service import PlatformService
from sop_benchmark.platform.worker import DurableTrainingWorker
from sop_benchmark.service.app import create_app
from sop_benchmark.service.config import ServiceSettings
from sop_benchmark.service.contracts import ServiceError


SOP = {
    "procedure_id": "fixture-procedure",
    "steps": [
        {"step_id": "pick", "action": "pick_grasp", "object": "pin"},
        {
            "step_id": "insert",
            "action": "insert_plug_fit",
            "object": "pin",
            "predecessors": ["pick"],
        },
    ],
}


def normalized_rows(video_path: str = "synthetic://platform-sequence") -> dict[str, list[dict]]:
    return {
        "sequences": [
            {
                "schema_version": "1.0",
                "dataset": "platform-fixture",
                "sequence_id": "seq-1",
                "view_id": "cam-1",
                "view_type": "fixed_rgb",
                "video_path": video_path,
                "split": "validation",
                "fps": 10.0,
                "frame_count": 20,
                "duration_s": 2.0,
                "group_id": "group-1",
                "metadata": {},
            }
        ],
        "actions": [
            {
                "schema_version": "1.0",
                "event_id": "action-1",
                "sequence_id": "seq-1",
                "view_id": "cam-1",
                "start_frame": 0,
                "end_frame": 10,
                "action": "pick_grasp",
                "object": "pin",
                "target": None,
                "tool": None,
                "source": {"dataset": "fixture", "label": "pick pin"},
            },
            {
                "schema_version": "1.0",
                "event_id": "action-2",
                "sequence_id": "seq-1",
                "view_id": "cam-1",
                "start_frame": 10,
                "end_frame": 20,
                "action": "insert_plug_fit",
                "object": "pin",
                "target": None,
                "tool": None,
                "source": {"dataset": "fixture", "label": "insert pin"},
            },
        ],
        "errors": [
            {
                "schema_version": "1.0",
                "error_id": "error-1",
                "sequence_id": "seq-1",
                "view_id": "cam-1",
                "error_type": "wrong_order",
                "start_frame": 10,
                "end_frame": 20,
                "detected_at_frame": 19,
                "action_event_ids": ["action-2"],
                "expected_step_id": "insert",
                "source": {"dataset": "fixture"},
            }
        ],
    }


@pytest.fixture
def platform(tmp_path: Path):
    settings = PlatformSettings(
        database_url=sqlite_url(tmp_path / "platform.db"),
        artifact_root=tmp_path / "artifacts",
        worker_stale_seconds=1,
    )
    service = PlatformService(settings)
    service.bootstrap(SOP)
    try:
        yield service
    finally:
        service.close()


def test_dataset_asset_materialization_freeze_and_immutability(
    platform: PlatformService, tmp_path: Path
) -> None:
    project_id = platform.default_project()["id"]
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake-video-payload")
    asset = platform.create_asset(project_id, source, "station.mp4", "video/mp4")
    assert asset["probe_status"] == "failed"
    assert asset["probe"]["error"]
    rows = normalized_rows(f"asset://{asset['id']}")
    dataset = platform.create_dataset(
        project_id, "asset dataset", rows, asset_ids=[asset["id"]]
    )

    validated = platform.validate_dataset(dataset["id"])
    assert validated["status"] == "ready"
    assert validated["validation"]["counts"] == {
        "sequences": 1,
        "actions": 2,
        "errors": 1,
    }
    assert validated["validation"]["error_count"] == 0
    assert validated["validation"]["warning_count"] == 0
    frozen = platform.freeze_dataset(dataset["id"])
    assert frozen["status"] == "frozen"
    assert frozen["manifest"]["sha256"]

    materialized = tmp_path / "materialized"
    materialized.mkdir()
    platform._materialize_dataset(dataset["id"], materialized)
    sequence = json.loads((materialized / "sequences.jsonl").read_text().splitlines()[0])
    resolved_video = Path(sequence["video_path"])
    assert resolved_video.is_file()
    assert resolved_video.read_bytes() == source.read_bytes()

    with pytest.raises(ServiceError) as exc_info:
        platform.update_dataset_annotations(dataset["id"], rows)
    assert exc_info.value.code == "dataset_immutable"


def test_worker_training_registry_deployment_and_rollback(
    platform: PlatformService,
) -> None:
    project_id = platform.default_project()["id"]
    dataset = platform.create_dataset(project_id, "synthetic dataset", normalized_rows())
    dataset = platform.freeze_dataset(dataset["id"])
    assert dataset["status"] == "frozen"

    activated: list[str] = []

    def activate(model: dict, _: Path) -> dict:
        activated.append(model["id"])
        return {"status": "ok", "model_version_id": model["id"]}

    platform.set_activator(activate)
    worker = DurableTrainingWorker(platform, worker_id="test-worker")
    model_ids = []
    for seed in (11, 12):
        run = platform.create_training_run(
            project_id,
            dataset["id"],
            {
                "backbone": "tiny",
                "epochs": 1,
                "batch_size": 1,
                "clip_length": 4,
                "height": 16,
                "width": 16,
                "learning_rate": 0.001,
            },
            seed,
        )
        assert run["state"] == "queued"
        assert worker.run_once() is True
        completed = platform.get_training_run(run["id"])
        assert completed["state"] == "succeeded"
        assert {"checkpoint", "manifest", "metrics", "report"} <= set(completed["artifacts"])
        model = platform.validate_model(completed["model_version_id"])
        assert model["state"] == "validated"
        assert model["validation"]["warmup"] == "passed"
        assert model["metrics"]["action_macro_f1"] == model["metrics"]["action"]["macro_f1"]
        model_ids.append(model["id"])

    first = platform.create_deployment(project_id, model_ids[0], "production")
    assert first["status"] == "active"
    second = platform.create_deployment(project_id, model_ids[1], "production")
    assert second["status"] == "active"
    assert second["previous_model_version_id"] == model_ids[0]
    rolled_back = platform.rollback_deployment(second["id"])
    assert rolled_back["status"] == "active"
    assert rolled_back["model_version_id"] == model_ids[0]
    assert activated == [model_ids[0], model_ids[1], model_ids[0]]

    def reject_activation(model: dict, _: Path) -> dict:
        raise RuntimeError(f"runtime rejected {model['id']}")

    platform.set_activator(reject_activation)
    failed = platform.create_deployment(project_id, model_ids[1], "production")
    assert failed["status"] == "failed"
    assert "runtime rejected" in failed["failure_message"]
    active = platform.active_deployment(project_id)
    assert active is not None
    assert active["model_version_id"] == model_ids[0]
    assert platform.get_model(model_ids[0])["state"] == "production"


def test_health_degrades_without_querying_unavailable_database(
    platform: PlatformService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(platform.database, "health", lambda: {"status": "error", "ready": False})

    def fail_transaction():
        raise AssertionError("database transaction should not be opened")

    monkeypatch.setattr(platform.database, "transaction", fail_transaction)
    health = platform.system_health()
    assert health["ready"] is False
    assert health["database"]["ready"] is False
    assert health["active_model"] == {"ready": False, "count": 0}


class FakeEngine:
    def public_metadata(self) -> dict:
        return {
            "backbone": "fake",
            "device": "cpu",
            "clip_length": 4,
            "frame_stride": 1,
            "input_size": {"width": 16, "height": 16},
            "ontology_version": "1.0",
            "mapping_sha256": "fixture",
            "demo_quality": True,
            "checkpoint": "fixture.pt",
        }


def test_platform_api_multipart_annotations_and_seed_alias(tmp_path: Path) -> None:
    for source_name, target_name in (
        ("configs/smoke.json", "model.json"),
        ("configs/sop_example.json", "sop.json"),
        ("runs/smoke/checkpoint.pt", "checkpoint.pt"),
    ):
        shutil.copyfile(source_name, tmp_path / target_name)
    settings = ServiceSettings.from_values(
        project_root=tmp_path,
        config_path="model.json",
        checkpoint_path="checkpoint.pt",
        sop_path="sop.json",
        upload_dir="uploads",
        database_url=sqlite_url(tmp_path / "platform.db"),
        artifact_dir="artifacts",
    )
    app = create_app(settings, engine=FakeEngine())
    rows = normalized_rows()
    files = {
        kind: (f"{kind}.jsonl", "".join(json.dumps(row) + "\n" for row in values))
        for kind, values in rows.items()
    }
    with TestClient(app) as client:
        project_id = client.get("/api/v1/projects").json()["items"][0]["id"]
        created = client.post(
            "/api/v1/datasets", json={"project_id": project_id, "name": "api dataset"}
        )
        assert created.status_code == 201
        dataset_id = created.json()["id"]
        imported = client.post(
            f"/api/v1/datasets/{dataset_id}/annotations", files=files
        )
        assert imported.status_code == 200
        assert client.post(f"/api/v1/datasets/{dataset_id}/validate").json()["status"] == "ready"
        assert client.post(f"/api/v1/datasets/{dataset_id}/freeze").json()["status"] == "frozen"
        run = client.post(
            "/api/v1/training-runs",
            json={
                "project_id": project_id,
                "dataset_version_id": dataset_id,
                "random_seed": 29,
                "config": {"epochs": 1},
            },
        )
        assert run.status_code == 201
        assert run.json()["seed"] == 29
        immutable = client.post(
            f"/api/v1/datasets/{dataset_id}/annotations", files=files
        )
        assert immutable.status_code == 409
        assert client.get(f"/api/v1/projects/{project_id}/deployment").status_code == 200
