from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, RLock, Thread, current_thread
from time import monotonic
from typing import Any, Callable
from uuid import uuid4

from sop_benchmark.schema import ActionRecord
from sop_benchmark.service.config import ServiceSettings
from sop_benchmark.service.contracts import (
    ServiceError,
    ServiceEvent,
    SourceRequest,
    redact_rtsp_url,
    utc_now,
)
from sop_benchmark.service.inference import FramePrediction, PredictionStabilizer
from sop_benchmark.sop.conformance import SOPState


@dataclass(frozen=True)
class UploadRecord:
    upload_id: str
    path: Path
    original_name: str
    size_bytes: int
    content_type: str | None
    sha256: str | None = None
    created_at: str = field(default_factory=utc_now)

    def public_dict(self) -> dict[str, Any]:
        return {
            "upload_id": self.upload_id,
            "original_name": self.original_name,
            "size_bytes": self.size_bytes,
            "content_type": self.content_type,
            "sha256": self.sha256,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class SourceSpec:
    kind: str
    value: str | None
    display: str

    def public_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "display": self.display}


@dataclass
class MonitoringSession:
    session_id: str
    name: str
    source: SourceSpec
    sop: SOPState
    event_history: int
    sop_data: dict[str, Any] = field(default_factory=dict)
    engine: Any = None
    project_id: str | None = None
    model_version_id: str | None = None
    sop_version_id: str | None = None
    event_sink: Callable[["MonitoringSession", ServiceEvent], None] | None = None
    status: str = "created"
    created_at: str = field(default_factory=utc_now)
    started_at: str | None = None
    stopped_at: str | None = None
    frame_count: int = 0
    source_fps: float | None = None
    latest_jpeg: bytes | None = None
    latest_frame_version: int = 0
    latest_prediction: dict[str, Any] | None = None
    last_error: str | None = None
    finalized: bool = False
    events: deque[ServiceEvent] = field(init=False)
    next_seq: int = 1
    lock: RLock = field(default_factory=RLock)
    stop_event: Event = field(default_factory=Event)
    worker: Thread | None = None

    def __post_init__(self) -> None:
        self.events = deque(maxlen=self.event_history)

    def append_event(self, kind: str, payload: dict[str, Any], frame: int | None) -> ServiceEvent:
        with self.lock:
            seq = self.next_seq
            self.next_seq += 1
            event = ServiceEvent(
                seq=seq,
                event_id=f"{self.session_id}:{seq}",
                session_id=self.session_id,
                kind=kind,
                emitted_at=utc_now(),
                frame=frame,
                payload=payload,
            )
            self.events.append(event)
            if self.event_sink is not None:
                self.event_sink(self, event)
            return event

    def event_dicts_after(self, after: int = 0) -> list[dict[str, Any]]:
        with self.lock:
            return [event.to_dict() for event in self.events if event.seq > after]

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            completed = set(self.sop.completed)
            steps = []
            current_step_id = None
            for step in self.sop.steps:
                if step.step_id in completed:
                    state = "completed"
                elif current_step_id is None and all(item in completed for item in step.predecessors):
                    state = "current"
                    current_step_id = step.step_id
                else:
                    state = "pending"
                steps.append(
                    {
                        "step_id": step.step_id,
                        "action": step.action,
                        "object": step.object,
                        "target": step.target,
                        "tool": step.tool,
                        "optional": step.optional,
                        "state": state,
                    }
                )
            return {
                "session_id": self.session_id,
                "name": self.name,
                "status": self.status,
                "source": self.source.public_dict(),
                "created_at": self.created_at,
                "started_at": self.started_at,
                "stopped_at": self.stopped_at,
                "frame_count": self.frame_count,
                "source_fps": self.source_fps,
                "latest_prediction": self.latest_prediction,
                "last_error": self.last_error,
                "last_seq": self.next_seq - 1,
                "stream_ready": self.latest_jpeg is not None,
                "project_id": self.project_id,
                "model_version_id": self.model_version_id,
                "sop_version_id": self.sop_version_id,
                "sop": {
                    "completed": len(completed),
                    "total": len(self.sop.steps),
                    "current_step_id": current_step_id,
                    "steps": steps,
                },
            }


class SessionManager:
    def __init__(
        self,
        settings: ServiceSettings,
        engine: Any,
        sop_data: dict[str, Any],
        *,
        platform_service: Any | None = None,
        runtime_resolver: Callable[[str], dict[str, Any]] | None = None,
        project_id: str | None = None,
        model_version_id: str | None = None,
        sop_version_id: str | None = None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.sop_data = sop_data
        self.platform_service = platform_service
        self.runtime_resolver = runtime_resolver
        self.project_id = project_id
        self.model_version_id = model_version_id
        self.sop_version_id = sop_version_id
        SOPState.from_dict(sop_data)
        self._sessions: dict[str, MonitoringSession] = {}
        self._uploads: dict[str, UploadRecord] = {}
        self._lock = RLock()

    def register_upload(
        self,
        path: Path,
        original_name: str,
        size_bytes: int,
        content_type: str | None,
        *,
        upload_id: str | None = None,
        sha256: str | None = None,
    ) -> UploadRecord:
        resolved_upload_id = upload_id or path.stem
        record = UploadRecord(
            resolved_upload_id, path, original_name, size_bytes, content_type, sha256
        )
        with self._lock:
            self._uploads[resolved_upload_id] = record
        return record

    def get_upload(self, upload_id: str) -> UploadRecord:
        with self._lock:
            record = self._uploads.get(upload_id)
        if record is None and self.platform_service is not None:
            try:
                asset = self.platform_service.get_asset(upload_id)
                path = self.platform_service.asset_local_path(upload_id)
                if path is None:
                    suffix = Path(asset["original_name"]).suffix.lower()
                    path = self.settings.upload_dir / f"{asset['id']}{suffix}"
                    if not path.is_file():
                        self.platform_service.materialize_asset(upload_id, path)
                record = self.register_upload(
                    path,
                    asset["original_name"],
                    asset["size_bytes"],
                    asset["content_type"],
                    upload_id=asset["id"],
                    sha256=asset["sha256"],
                )
            except ServiceError:
                pass
        if record is None or not record.path.is_file():
            raise ServiceError("upload_not_found", "Upload does not exist", 404)
        return record

    def delete_upload(self, upload_id: str) -> None:
        record = self.get_upload(upload_id)
        with self._lock:
            if any(
                session.source.kind == "upload" and session.source.value == str(record.path)
                for session in self._sessions.values()
            ):
                raise ServiceError("upload_in_use", "Upload is used by a monitoring session", 409)
            self._uploads.pop(upload_id, None)
        try:
            record.path.unlink()
        except FileNotFoundError:
            pass

    def create_session(
        self, name: str, request: SourceRequest, *, project_id: str | None = None
    ) -> MonitoringSession:
        with self._lock:
            if len(self._sessions) >= self.settings.max_sessions:
                raise ServiceError("session_limit", "Maximum session count reached", 409)
            selected_project_id = project_id or self.project_id
            selected_engine = self.engine
            selected_model_version_id = self.model_version_id
            selected_sop_version_id = self.sop_version_id
            selected_sop_data = dict(self.sop_data)
            if self.runtime_resolver is not None and selected_project_id is not None:
                runtime = self.runtime_resolver(selected_project_id)
                selected_engine = runtime["engine"]
                selected_model_version_id = runtime["model_version_id"]
                selected_sop_version_id = runtime["sop_version_id"]
                selected_sop_data = dict(runtime["sop_data"])
            source = self._resolve_source(request, project_id=selected_project_id)
            session_id = uuid4().hex
            session = MonitoringSession(
                session_id=session_id,
                name=name.strip(),
                source=source,
                sop=SOPState.from_dict(selected_sop_data),
                event_history=self.settings.event_history,
                sop_data=selected_sop_data,
                engine=selected_engine,
                project_id=selected_project_id,
                model_version_id=selected_model_version_id,
                sop_version_id=selected_sop_version_id,
                event_sink=self._persist_event if self.platform_service is not None else None,
            )
            self._sessions[session_id] = session
        if self.platform_service is not None:
            self.platform_service.create_monitoring_record(
                session_id,
                str(session.project_id),
                session.model_version_id,
                str(session.sop_version_id),
                source.kind,
                source.display,
            )
        session.append_event("state", {"status": "created", "reason": None}, None)
        return session

    def set_active_runtime(
        self,
        engine: Any,
        *,
        project_id: str,
        model_version_id: str,
        sop_version_id: str,
        sop_data: dict[str, Any],
    ) -> None:
        SOPState.from_dict(sop_data)
        with self._lock:
            self.engine = engine
            self.project_id = project_id
            self.model_version_id = model_version_id
            self.sop_version_id = sop_version_id
            self.sop_data = dict(sop_data)

    def _persist_event(self, session: MonitoringSession, event: ServiceEvent) -> None:
        if self.platform_service is None:
            return
        self.platform_service.append_detection_event(session.session_id, event.to_dict())
        self.platform_service.update_monitoring_record(session.session_id, session.snapshot())

    def _resolve_source(
        self, request: SourceRequest, *, project_id: str | None = None
    ) -> SourceSpec:
        if request.kind == "demo":
            return SourceSpec("demo", None, "Built-in fixed-camera demo")
        if request.kind == "upload":
            upload_id = str(request.upload_id)
            if self.platform_service is not None and project_id is not None:
                asset = self.platform_service.get_asset(upload_id)
                if asset["project_id"] != project_id:
                    raise ServiceError(
                        "asset_project_mismatch",
                        "Uploaded video belongs to another project",
                        409,
                    )
            record = self.get_upload(upload_id)
            return SourceSpec("upload", str(record.path), record.original_name)
        url = str(request.url)
        return SourceSpec("rtsp", url, redact_rtsp_url(url))

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            sessions = list(self._sessions.values())
        return [session.snapshot() for session in sessions]

    def get_session(self, session_id: str) -> MonitoringSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise ServiceError("session_not_found", "Monitoring session does not exist", 404)
        return session

    def start_session(self, session_id: str) -> MonitoringSession:
        session = self.get_session(session_id)
        with session.lock:
            if session.status not in {"created", "stopped", "ended", "failed"}:
                raise ServiceError("invalid_session_state", "Session cannot be started", 409)
            if session.worker is not None and session.worker.is_alive():
                raise ServiceError("session_busy", "Session worker is still active", 409)
            session.stop_event = Event()
            session.sop = SOPState.from_dict(session.sop_data)
            session.finalized = False
            session.last_error = None
            session.frame_count = 0
            session.source_fps = None
            session.latest_jpeg = None
            session.latest_prediction = None
            session.status = "starting"
            session.started_at = utc_now()
            session.stopped_at = None
            worker = Thread(
                target=self._run_session,
                name=f"sop-session-{session.session_id[:8]}",
                args=(session,),
                daemon=True,
            )
            session.worker = worker
        session.append_event("state", {"status": "starting", "reason": None}, None)
        worker.start()
        return session

    def stop_session(self, session_id: str, *, finalize: bool = True) -> MonitoringSession:
        session = self.get_session(session_id)
        with session.lock:
            if session.status in {"created", "stopped", "ended", "failed"}:
                if finalize:
                    self._finalize(session, session.frame_count - 1 if session.frame_count else None)
                return session
            session.status = "stopping"
            session.stop_event.set()
            worker = session.worker
        session.append_event(
            "state",
            {"status": "stopping", "reason": "operator_request"},
            session.frame_count - 1 if session.frame_count else None,
        )
        if worker is not None and worker is not current_thread():
            worker.join(timeout=5.0)
        if worker is not None and worker.is_alive():
            raise ServiceError("session_stop_timeout", "Session worker did not stop in time", 503)
        if finalize:
            self._finalize(session, session.frame_count - 1 if session.frame_count else None)
        return session

    def delete_session(self, session_id: str) -> None:
        session = self.get_session(session_id)
        self.stop_session(session_id, finalize=False)
        with self._lock:
            self._sessions.pop(session_id, None)

    def events_after(self, session_id: str, after: int = 0) -> list[dict[str, Any]]:
        if after < 0:
            raise ServiceError("invalid_cursor", "Event cursor must be non-negative", 400)
        return self.get_session(session_id).event_dicts_after(after)

    def shutdown(self) -> None:
        with self._lock:
            ids = list(self._sessions)
        for session_id in ids:
            try:
                self.stop_session(session_id, finalize=False)
            except ServiceError:
                continue

    def _run_session(self, session: MonitoringSession) -> None:
        capture = None
        ended = False
        terminal_status: str | None = None
        terminal_error: str | None = None
        try:
            import cv2

            if session.source.kind == "demo":
                fps = self.settings.demo_fps
            else:
                capture = cv2.VideoCapture()
                if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                    capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000)
                if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                    capture.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000)
                if not capture.open(str(session.source.value)):
                    raise OSError("video source could not be opened")
                fps = float(capture.get(cv2.CAP_PROP_FPS))
                if fps <= 0 or fps > 240:
                    fps = self.settings.demo_fps
            with session.lock:
                session.status = "running"
                session.source_fps = fps
            session.append_event("state", {"status": "running", "reason": None}, None)
            frame_buffer = session.engine.new_buffer()
            stabilizer = PredictionStabilizer(self.settings.stabilization_count)
            frame_number = 0
            last_sop_action = None
            next_frame_at = monotonic()
            while not session.stop_event.is_set():
                if session.source.kind == "demo":
                    frame = render_demo_frame(frame_number)
                    ok = True
                else:
                    ok, frame = capture.read()
                if not ok:
                    ended = True
                    break
                frame_buffer.append(frame_number, frame)
                prediction = None
                if frame_buffer.ready and frame_number % self.settings.decision_interval == 0:
                    prediction = session.engine.predict(frame_buffer)
                    if prediction.causal_end_frame > prediction.decision_frame:
                        raise AssertionError("streaming prediction contains future frames")
                    with session.lock:
                        session.latest_prediction = prediction.to_dict()
                    if stabilizer.accept(prediction):
                        self._publish_prediction(
                            session,
                            prediction,
                            consume_sop=prediction.action != last_sop_action,
                        )
                        last_sop_action = prediction.action
                annotated = annotate_frame(frame, session, prediction)
                ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    raise OSError("could not encode preview frame")
                with session.lock:
                    session.latest_jpeg = encoded.tobytes()
                    session.latest_frame_version += 1
                    session.frame_count = frame_number + 1
                frame_number += 1
                next_frame_at += 1.0 / fps
                wait_for = max(0.0, next_frame_at - monotonic())
                if session.stop_event.wait(wait_for):
                    break
            if ended:
                self._finalize(session, frame_number - 1 if frame_number else None)
                terminal_status = "ended"
                session.append_event(
                    "state",
                    {"status": "ended", "reason": "end_of_file"},
                    frame_number - 1 if frame_number else None,
                )
            else:
                terminal_status = "stopped"
                session.append_event(
                    "state",
                    {"status": "stopped", "reason": "operator_request"},
                    frame_number - 1 if frame_number else None,
                )
        except Exception as exc:
            terminal_status = "failed"
            terminal_error = str(exc)
            session.append_event(
                "state",
                {"status": "failed", "reason": str(exc)},
                session.frame_count - 1 if session.frame_count else None,
            )
        finally:
            if capture is not None:
                capture.release()
            with session.lock:
                session.worker = None
                if terminal_status is not None:
                    session.status = terminal_status
                    session.last_error = terminal_error
                    session.stopped_at = utc_now()
            if terminal_status is not None and self.platform_service is not None:
                self.platform_service.update_monitoring_record(session.session_id, session.snapshot())

    def _publish_prediction(
        self,
        session: MonitoringSession,
        prediction: FramePrediction,
        *,
        consume_sop: bool,
    ) -> None:
        event = session.append_event("prediction", prediction.to_dict(), prediction.decision_frame)
        if prediction.action == "idle_other" or not consume_sop:
            return
        action = ActionRecord(
            event_id=event.event_id,
            sequence_id=session.session_id,
            view_id="service",
            start_frame=prediction.decision_frame,
            end_frame=prediction.decision_frame + 1,
            action=prediction.action,
            source={"service_event_seq": event.seq, "confidence": prediction.action_confidence},
        )
        with session.lock:
            decision = session.sop.consume(action, match_relations=False)
        if decision is not None:
            session.append_event(
                "conformance",
                {
                    "error_type": decision.error_type.value,
                    "step_id": decision.step_id,
                    "reason": decision.reason,
                    "trigger_event_id": event.event_id,
                },
                prediction.decision_frame,
            )

    def _finalize(self, session: MonitoringSession, frame: int | None) -> None:
        with session.lock:
            if session.finalized:
                return
            session.finalized = True
            decisions = session.sop.flush_omissions()
        for decision in decisions:
            session.append_event(
                "conformance",
                {
                    "error_type": decision.error_type.value,
                    "step_id": decision.step_id,
                    "reason": decision.reason,
                    "trigger_event_id": None,
                },
                frame,
            )


def render_demo_frame(frame_number: int, width: int = 960, height: int = 540):
    import cv2
    import numpy as np

    image = np.full((height, width, 3), (31, 34, 35), dtype=np.uint8)
    image[:82] = (20, 23, 24)
    image[390:] = (65, 72, 74)
    for x in range(0, width, 80):
        cv2.line(image, (x, 82), (x, 390), (40, 45, 46), 1)
    for y in range(82, 391, 60):
        cv2.line(image, (0, y), (width, y), (40, 45, 46), 1)
    phase = (frame_number // 18) % 4
    positions = ((290, 315), (405, 285), (520, 305), (635, 270))
    part_x, part_y = positions[phase]
    cv2.rectangle(image, (180, 410), (780, 470), (88, 96, 97), -1)
    cv2.rectangle(image, (410, 250), (550, 350), (58, 111, 128), -1)
    cv2.circle(image, (480, 300), 26, (25, 30, 31), -1)
    cv2.circle(image, (part_x, part_y), 20, (64, 171, 132), -1)
    cv2.line(image, (part_x, part_y), (480, 300), (86, 188, 224), 4)
    cv2.putText(image, "FIXED CAMERA 01", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (215, 222, 218), 2)
    cv2.putText(image, f"FRAME {frame_number:06d}", (770, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (166, 175, 172), 1)
    return image


def annotate_frame(frame: Any, session: MonitoringSession, prediction: FramePrediction | None):
    import cv2

    output = frame.copy()
    if prediction is None:
        label = "BUFFERING"
        color = (86, 188, 224)
    else:
        label = f"{prediction.action}  {prediction.action_confidence:.0%}"
        color = (64, 171, 132)
    cv2.rectangle(output, (18, 18), (min(output.shape[1] - 18, 520), 62), (19, 23, 24), -1)
    cv2.putText(output, label, (34, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return output
