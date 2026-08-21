import json
from pathlib import Path
import shutil
from time import monotonic, sleep

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from sop_benchmark.service.app import create_app
from sop_benchmark.service.config import ServiceConfigurationError, ServiceSettings
from sop_benchmark.service.contracts import SourceRequest, redact_rtsp_url
from sop_benchmark.service.inference import (
    CausalFrameBuffer,
    FramePrediction,
    PredictionStabilizer,
)
from sop_benchmark.service.sessions import SessionManager


RUNTIME = Path("tests/.runtime/service")


class FakeEngine:
    def __init__(self) -> None:
        self.calls = 0

    def public_metadata(self):
        return {
            "backbone": "fake",
            "device": "cpu",
            "clip_length": 2,
            "frame_stride": 1,
            "input_size": {"width": 16, "height": 16},
            "ontology_version": "test",
            "mapping_sha256": "test",
            "demo_quality": True,
            "checkpoint": "fixture.pt",
        }

    def new_buffer(self):
        return CausalFrameBuffer(clip_length=2, frame_stride=1)

    def predict(self, frame_buffer):
        indices, _ = frame_buffer.clip()
        actions = (
            "insert_plug_fit",
            "pick_grasp",
            "insert_plug_fit",
            "tighten_screw",
            "tighten_screw",
        )
        action = actions[min(self.calls, len(actions) - 1)]
        self.calls += 1
        return FramePrediction(
            action=action,
            action_confidence=0.91,
            visual_error="none",
            error_confidence=0.88,
            decision_frame=indices[-1],
            causal_start_frame=indices[0],
            causal_end_frame=indices[-1],
            latency_ms=1.25,
        )


def make_settings(*, max_upload_bytes: int = 2 * 1024 * 1024) -> ServiceSettings:
    shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True)
    (RUNTIME / "model.json").write_text('{"device":"cpu"}\n', encoding="utf-8")
    (RUNTIME / "checkpoint.pt").write_bytes(b"fixture")
    (RUNTIME / "sop.json").write_text(
        json.dumps(
            {
                "procedure_id": "test-procedure",
                "steps": [
                    {"step_id": "pick", "action": "pick_grasp", "object": "pin"},
                    {
                        "step_id": "insert",
                        "action": "insert_plug_fit",
                        "predecessors": ["pick"],
                    },
                    {
                        "step_id": "tighten",
                        "action": "tighten_screw",
                        "predecessors": ["insert"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return ServiceSettings.from_values(
        project_root=Path.cwd(),
        config_path=RUNTIME / "model.json",
        checkpoint_path=RUNTIME / "checkpoint.pt",
        sop_path=RUNTIME / "sop.json",
        upload_dir=RUNTIME / "uploads",
        max_upload_bytes=max_upload_bytes,
        max_sessions=4,
        decision_interval=1,
        stabilization_count=1,
        demo_fps=30.0,
    )


def wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        sleep(0.03)
    raise AssertionError("condition did not become true before timeout")


def test_causal_buffer_and_stabilizer() -> None:
    buffer = CausalFrameBuffer(clip_length=3, frame_stride=2)
    for frame in range(5):
        buffer.append(frame, object())
    indices, values = buffer.clip()
    assert indices == (0, 2, 4)
    assert len(values) == 3
    with pytest.raises(ValueError, match="strictly increasing"):
        buffer.append(4, object())

    prediction = FramePrediction("pick_grasp", 0.9, "none", 0.8, 4, 0, 4, 1.0)
    stabilizer = PredictionStabilizer(required_count=2)
    assert not stabilizer.accept(prediction)
    assert stabilizer.accept(prediction)
    assert not stabilizer.accept(prediction)


def test_service_settings_and_rtsp_redaction() -> None:
    settings = make_settings()
    assert settings.upload_dir.is_relative_to(settings.project_root)
    assert redact_rtsp_url("rtsp://operator:secret@camera.local:8554/live") == (
        "rtsp://***:***@camera.local:8554"
    )
    assert redact_rtsp_url("rtsps://camera.local/live?token=secret#private") == (
        "rtsps://camera.local"
    )
    with pytest.raises(ServiceConfigurationError, match="below project_root"):
        ServiceSettings.from_values(
            project_root=Path.cwd(),
            config_path=settings.config_path,
            checkpoint_path=settings.checkpoint_path,
            sop_path=settings.sop_path,
            upload_dir=Path.cwd().parent / "escape",
        )


def test_static_app_health_and_structured_validation() -> None:
    app = create_app(make_settings(), engine=FakeEngine())
    with TestClient(app) as client:
        assert client.get("/health").json()["ready"] is True
        system = client.get("/api/v1/system").json()
        assert system["model"]["demo_quality"] is True
        page = client.get("/")
        assert page.status_code == 200
        assert "SOP 工序监控" in page.text
        assert 'id="video-stage"' in page.text
        assert 'id="event-table"' in page.text
        assert client.get("/assets/styles.css").status_code == 200
        script = client.get("/assets/app.js").text
        assert "function reduceEvent(event)" in script
        assert "async function resumeExistingSession()" in script

        invalid = client.post(
            "/api/v1/sessions",
            json={"name": "bad", "source": {"kind": "rtsp", "url": "http://camera/live"}},
        )
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "validation_error"

        secret_invalid = client.post(
            "/api/v1/sessions",
            json={
                "name": "bad secret",
                "source": {"kind": "rtsp", "url": "http://operator:secret@camera/live"},
            },
        )
        assert secret_invalid.status_code == 422
        assert "operator" not in secret_invalid.text
        assert "secret" not in secret_invalid.text

        created = client.post(
            "/api/v1/sessions",
            json={
                "name": "camera",
                "source": {"kind": "rtsp", "url": "rtsp://user:pass@camera/live"},
            },
        )
        assert created.status_code == 201
        public_source = created.json()["source"]
        assert "user" not in public_source["display"]
        assert "pass" not in public_source["display"]

        failed = client.post(f"/api/v1/sessions/{created.json()['session_id']}/start")
        assert failed.status_code == 200
        rtsp_session = app.state.manager.get_session(created.json()["session_id"])
        wait_until(lambda: rtsp_session.status == "failed")
        assert rtsp_session.events[-1].frame is None


def test_upload_limits_and_generated_storage_path() -> None:
    settings = make_settings(max_upload_bytes=16)
    app = create_app(settings, engine=FakeEngine())
    with TestClient(app) as client:
        unsupported = client.post(
            "/api/v1/uploads", files={"file": ("payload.txt", b"video", "text/plain")}
        )
        assert unsupported.status_code == 415

        oversized = client.post(
            "/api/v1/uploads", files={"file": ("large.mp4", b"x" * 17, "video/mp4")}
        )
        assert oversized.status_code == 413
        assert not list(settings.upload_dir.glob("*.part"))

        accepted = client.post(
            "/api/v1/uploads", files={"file": ("../escape.mp4", b"video", "video/mp4")}
        )
        assert accepted.status_code == 201
        record = accepted.json()
        assert record["original_name"] == "escape.mp4"
        stored = list(settings.upload_dir.glob("*.mp4"))
        assert len(stored) == 1
        assert stored[0].parent == settings.upload_dir
        assert stored[0].name != record["original_name"]


def test_demo_session_events_websocket_pixels_and_cleanup() -> None:
    settings = make_settings()
    app = create_app(settings, engine=FakeEngine())
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/sessions", json={"name": "demo", "source": {"kind": "demo"}}
        ).json()
        session_id = created["session_id"]
        started = client.post(f"/api/v1/sessions/{session_id}/start")
        assert started.status_code == 200
        session = app.state.manager.get_session(session_id)
        wait_until(lambda: session.frame_count >= 8 and session.latest_jpeg is not None)

        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(session.latest_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        assert image.shape[0] > 100 and image.shape[1] > 100
        assert float(image.std()) > 5.0

        history = client.get(f"/api/v1/sessions/{session_id}/events").json()["items"]
        assert [item["seq"] for item in history] == sorted(item["seq"] for item in history)
        predictions = [item for item in history if item["kind"] == "prediction"]
        assert predictions
        assert all(
            item["payload"]["causal_end_frame"] <= item["payload"]["decision_frame"]
            for item in predictions
        )
        conformance = [item for item in history if item["kind"] == "conformance"]
        assert any(item["payload"]["trigger_event_id"] for item in conformance)

        with client.websocket_connect(
            f"/api/v1/sessions/{session_id}/events/ws?after=0"
        ) as websocket:
            assert websocket.receive_json() == history[0]

        stopped = client.post(f"/api/v1/sessions/{session_id}/stop?finalize=true")
        assert stopped.status_code == 200
        wait_until(lambda: session.worker is None)
        assert session.status == "stopped"
        assert session.finalized is True
        persisted = app.state.platform.get_monitoring_record(session_id)
        assert persisted["status"] == "stopped"
        assert persisted["stream_ready"] is False
        assert client.delete(f"/api/v1/sessions/{session_id}").status_code == 204

        with client.websocket_connect(
            f"/api/v1/sessions/{session_id}/events/ws?after=0"
        ) as missing_websocket:
            assert missing_websocket.receive_json()["error"]["code"] == "session_not_found"


def test_monitoring_history_survives_service_restart() -> None:
    settings = make_settings()
    first_app = create_app(settings, engine=FakeEngine())
    with TestClient(first_app) as client:
        created = client.post(
            "/api/v1/sessions", json={"name": "persistent", "source": {"kind": "demo"}}
        ).json()
        session_id = created["session_id"]
        assert client.post(f"/api/v1/sessions/{session_id}/start").status_code == 200
        session = first_app.state.manager.get_session(session_id)
        wait_until(lambda: session.frame_count >= 3)
        assert client.post(f"/api/v1/sessions/{session_id}/stop").status_code == 200
        event_count = client.get(f"/api/v1/sessions/{session_id}/events").json()["count"]
        assert event_count > 0

    second_app = create_app(settings, engine=FakeEngine())
    with TestClient(second_app) as client:
        records = client.get("/api/v1/sessions").json()["items"]
        restored = next(item for item in records if item["session_id"] == session_id)
        assert restored["status"] == "stopped"
        assert restored["stream_ready"] is False
        assert client.get(f"/api/v1/sessions/{session_id}").json()["status"] == "stopped"
        assert client.get(f"/api/v1/sessions/{session_id}/events").json()["count"] == event_count
        assert client.delete(f"/api/v1/sessions/{session_id}").status_code == 204


def test_project_sop_query_and_runtime_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "sop_benchmark.service.app.StreamingInferenceEngine", lambda *args, **kwargs: FakeEngine()
    )
    settings = make_settings()
    app = create_app(settings, engine=FakeEngine())
    custom_sop = {
        "procedure_id": "custom-procedure",
        "steps": [{"step_id": "tighten", "action": "tighten_screw"}],
    }
    with TestClient(app) as client:
        custom = client.post(
            "/api/v1/projects", json={"name": "Custom project", "sop": custom_sop}
        )
        assert custom.status_code == 201
        custom_project_id = custom.json()["id"]
        assert client.get(f"/api/v1/sop?project_id={custom_project_id}").json() == custom_sop

        without_deployment = client.post(
            "/api/v1/sessions",
            json={
                "name": "custom",
                "project_id": custom_project_id,
                "source": {"kind": "demo"},
            },
        )
        assert without_deployment.status_code == 409
        assert without_deployment.json()["error"]["code"] == "deployment_not_found"

        app.state.platform._seed_active_model(
            custom_project_id, settings.checkpoint_path, FakeEngine().public_metadata()
        )
        bound = client.post(
            "/api/v1/sessions",
            json={
                "name": "custom active",
                "project_id": custom_project_id,
                "source": {"kind": "demo"},
            },
        )
        assert bound.status_code == 201
        assert bound.json()["project_id"] == custom_project_id
        assert bound.json()["sop"]["total"] == 1


def test_uploaded_video_reaches_end_and_releases_capture() -> None:
    import cv2
    import numpy as np

    settings = make_settings(max_upload_bytes=4 * 1024 * 1024)
    source = RUNTIME / "source.avi"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (96, 64)
    )
    assert writer.isOpened()
    for index in range(8):
        frame = np.full((64, 96, 3), (index * 20, 80, 160), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    app = create_app(settings, engine=FakeEngine())
    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/uploads",
            files={"file": ("fixture.avi", source.read_bytes(), "video/x-msvideo")},
        )
        assert upload.status_code == 201
        created = client.post(
            "/api/v1/sessions",
            json={
                "name": "uploaded",
                "source": {"kind": "upload", "upload_id": upload.json()["upload_id"]},
            },
        ).json()
        session_id = created["session_id"]
        assert client.post(f"/api/v1/sessions/{session_id}/start").status_code == 200
        session = app.state.manager.get_session(session_id)
        wait_until(lambda: session.status in {"ended", "failed"})
        assert session.status == "ended", session.last_error
        assert session.worker is None
        assert session.frame_count == 8
        events = client.get(f"/api/v1/sessions/{session_id}/events").json()["items"]
        assert events[-1]["kind"] == "state"
        assert events[-1]["payload"]["status"] == "ended"


def test_source_request_rejects_ambiguous_variants() -> None:
    with pytest.raises(ValueError):
        SourceRequest(kind="demo", url="rtsp://camera/live")


def test_systemd_unit_uses_checked_cli_and_required_environment() -> None:
    unit = Path("deploy/sop-monitor.service").read_text(encoding="utf-8")
    assert "EnvironmentFile=/workspace/sop_server/deploy/sop-monitor.env" in unit
    assert ".venv-service/bin/python -m sop_benchmark serve" in unit
    assert "--project-root /workspace/sop_server" in unit
    assert "/tmp" not in unit


def test_visual_error_change_does_not_repeat_same_sop_action() -> None:
    settings = make_settings()
    engine = FakeEngine()
    sop_data = json.loads(settings.sop_path.read_text(encoding="utf-8"))
    manager = SessionManager(settings, engine, sop_data)
    session = manager.create_session("transition", SourceRequest(kind="demo"))
    first = FramePrediction("pick_grasp", 0.9, "none", 0.8, 2, 1, 2, 1.0)
    changed_error = FramePrediction("pick_grasp", 0.9, "correction", 0.8, 3, 2, 3, 1.0)
    manager._publish_prediction(session, first, consume_sop=True)
    manager._publish_prediction(session, changed_error, consume_sop=False)
    assert session.sop.completed == {"pick"}
    conformance = [event for event in session.events if event.kind == "conformance"]
    assert conformance == []
