from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any, AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, File, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.encoders import jsonable_encoder

from sop_benchmark.io import read_json
from sop_benchmark.ontology import ACTION_LABELS, ERROR_LABELS
from sop_benchmark.platform.routes import create_platform_router
from sop_benchmark.platform.service import PlatformService
from sop_benchmark.service.config import ServiceSettings
from sop_benchmark.service.contracts import ServiceError, SessionCreateRequest
from sop_benchmark.service.inference import StreamingInferenceEngine
from sop_benchmark.service.sessions import SessionManager


LOGGER = logging.getLogger("sop_benchmark.service")
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def create_app(settings: ServiceSettings, engine: Any | None = None) -> FastAPI:
    settings.ensure_runtime_directories()
    sop_data = read_json(settings.sop_path)
    if not isinstance(sop_data, dict):
        raise ValueError("SOP config must be a JSON object")
    runtime_engine = engine or StreamingInferenceEngine(settings)
    platform_service = PlatformService(settings.platform_settings())
    project = platform_service.bootstrap(
        sop_data,
        checkpoint_path=settings.checkpoint_path,
        model_metadata=runtime_engine.public_metadata(),
    )
    platform_service.reconcile_monitoring_records()
    active = platform_service.active_deployment(project["id"])
    sop_version = platform_service.get_sop(project["active_sop_version_id"])
    default_project_id = project["id"]
    engine_cache: dict[tuple[str, str], Any] = {}

    def resolve_runtime(project_id: str) -> dict[str, Any]:
        selected_project = platform_service.get_project(project_id)
        selected_active = platform_service.active_deployment(project_id)
        if selected_active is None:
            raise ServiceError("deployment_not_found", "Project has no active deployment", 409)
        model_id = selected_active["model_version_id"]
        cache_key = (project_id, model_id)
        selected_sop = platform_service.get_sop(selected_project["active_sop_version_id"])
        selected_engine = engine_cache.get(cache_key)
        if selected_engine is None:
            model = platform_service.get_model(model_id)
            with platform_service.storage.materialize(model["checkpoint_key"]) as checkpoint_path:
                selected_engine = StreamingInferenceEngine(settings, checkpoint_path=checkpoint_path)
            engine_cache[cache_key] = selected_engine
        return {
            "engine": selected_engine,
            "model_version_id": model_id,
            "sop_version_id": selected_sop["id"],
            "sop_data": selected_sop["definition"],
        }

    if active is not None:
        engine_cache[(project["id"], active["model_version_id"])] = runtime_engine
    manager = SessionManager(
        settings,
        runtime_engine,
        sop_data,
        platform_service=platform_service,
        project_id=project["id"],
        model_version_id=active["model_version_id"] if active else None,
        sop_version_id=sop_version["id"],
        runtime_resolver=resolve_runtime,
    )
    for asset in platform_service.list_assets(project["id"]):
        local_path = platform_service.asset_local_path(asset["id"])
        if local_path is not None:
            manager.register_upload(
                local_path,
                asset["original_name"],
                asset["size_bytes"],
                asset["content_type"],
                upload_id=asset["id"],
                sha256=asset["sha256"],
            )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        LOGGER.info("SOP monitoring service started")
        try:
            yield
        finally:
            manager.shutdown()
            platform_service.close()
            LOGGER.info("SOP monitoring service stopped")

    app = FastAPI(
        title="SOP Monitoring Service",
        version="1.0.0",
        description="Fixed-camera causal action monitoring and SOP conformance service.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = runtime_engine
    app.state.manager = manager
    app.state.platform = platform_service

    def activate_model(model: dict[str, Any], checkpoint_path: Path) -> dict[str, Any]:
        new_engine = StreamingInferenceEngine(settings, checkpoint_path=checkpoint_path)
        current_project = platform_service.get_project(model["project_id"])
        current_sop = platform_service.get_sop(current_project["active_sop_version_id"])
        engine_cache[(model["project_id"], model["id"])] = new_engine
        if model["project_id"] == default_project_id:
            manager.set_active_runtime(
                new_engine,
                project_id=model["project_id"],
                model_version_id=model["id"],
                sop_version_id=current_sop["id"],
                sop_data=current_sop["definition"],
            )
            app.state.engine = new_engine
        return new_engine.public_metadata()

    platform_service.set_activator(activate_model)

    @app.exception_handler(ServiceError)
    async def service_error_handler(_: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(exc.to_dict(), status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {
                "location": list(item.get("loc", ())),
                "type": item.get("type", "validation_error"),
                "message": item.get("msg", "Invalid value"),
            }
            for item in exc.errors()
        ]
        return JSONResponse(
            {
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed",
                    "details": jsonable_encoder(details),
                }
            },
            status_code=422,
        )

    @app.exception_handler(Exception)
    async def internal_error_handler(_: Request, exc: Exception) -> JSONResponse:
        LOGGER.exception("Unhandled API error", exc_info=exc)
        return JSONResponse(
            {"error": {"code": "internal_error", "message": "Unexpected service error"}},
            status_code=500,
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        components = platform_service.system_health()
        return {
            "status": "ok" if components["ready"] else "degraded",
            "ready": components["ready"],
            "service": "sop-monitoring",
            "version": "1.0.0",
            "components": components,
        }

    @app.get("/api/v1/system")
    async def system() -> dict[str, Any]:
        return {
            "service": {"name": "SOP Monitoring", "version": "1.0.0", "ready": True},
            "model": manager.engine.public_metadata(),
            "platform": {
                "project_id": manager.project_id,
                "model_version_id": manager.model_version_id,
                "sop_version_id": manager.sop_version_id,
            },
            "limits": {
                "max_sessions": settings.max_sessions,
                "max_upload_bytes": settings.max_upload_bytes,
                "allowed_video_extensions": sorted(ALLOWED_VIDEO_EXTENSIONS),
            },
        }

    @app.get("/api/v1/ontology")
    async def ontology() -> dict[str, Any]:
        return {"actions": list(ACTION_LABELS), "errors": list(ERROR_LABELS), "version": "1.0"}

    @app.get("/api/v1/sop")
    async def sop(project_id: str | None = Query(default=None)) -> dict[str, Any]:
        if project_id is None:
            return dict(manager.sop_data)
        selected_project = platform_service.get_project(project_id)
        selected_sop = platform_service.get_sop(selected_project["active_sop_version_id"])
        return dict(selected_sop["definition"])

    @app.post("/api/v1/uploads", status_code=201)
    async def create_upload(
        file: UploadFile = File(...), project_id: str | None = Query(default=None)
    ) -> dict[str, Any]:
        selected_project_id = project_id or default_project_id
        platform_service.get_project(selected_project_id)
        original_name = Path(file.filename or "video").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_VIDEO_EXTENSIONS:
            raise ServiceError(
                "unsupported_video_type",
                f"Supported video extensions: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}",
                415,
            )
        upload_id = uuid4().hex
        destination = settings.upload_dir / f"{upload_id}{suffix}"
        partial = destination.with_name(f".{destination.name}.part")
        size = 0
        try:
            with partial.open("wb") as handle:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise ServiceError("upload_too_large", "Uploaded video exceeds size limit", 413)
                    handle.write(chunk)
            if size == 0:
                raise ServiceError("empty_upload", "Uploaded video is empty", 400)
            partial.replace(destination)
        except Exception:
            try:
                partial.unlink()
            except FileNotFoundError:
                pass
            raise
        finally:
            await file.close()
        asset = platform_service.create_asset(
            selected_project_id, destination, original_name, file.content_type
        )
        record = manager.register_upload(
            destination,
            original_name,
            size,
            file.content_type,
            upload_id=asset["id"],
            sha256=asset["sha256"],
        )
        return record.public_dict()

    @app.delete("/api/v1/uploads/{upload_id}", status_code=204)
    async def delete_upload(upload_id: str) -> None:
        manager.delete_upload(upload_id)
        platform_service.delete_asset(upload_id)

    app.include_router(
        create_platform_router(
            platform_service,
            upload_dir=settings.upload_dir,
            max_upload_bytes=settings.max_upload_bytes,
            allowed_video_extensions=ALLOWED_VIDEO_EXTENSIONS,
        )
    )

    @app.get("/api/v1/sessions")
    async def list_sessions(project_id: str | None = Query(default=None)) -> dict[str, Any]:
        items = manager.list_sessions()
        if project_id is not None:
            items = [item for item in items if item.get("project_id") == project_id]
        known = {item["session_id"] for item in items}
        for item in platform_service.list_monitoring_records(project_id):
            if item["session_id"] not in known:
                items.append(item)
        items.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return {"items": items, "count": len(items)}

    @app.post("/api/v1/sessions", status_code=201)
    async def create_session(request: SessionCreateRequest) -> dict[str, Any]:
        return manager.create_session(request.name, request.source, project_id=request.project_id).snapshot()

    @app.get("/api/v1/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        try:
            return manager.get_session(session_id).snapshot()
        except ServiceError as exc:
            if exc.code != "session_not_found":
                raise
            return platform_service.get_monitoring_record(session_id)

    @app.post("/api/v1/sessions/{session_id}/start")
    async def start_session(session_id: str) -> dict[str, Any]:
        return manager.start_session(session_id).snapshot()

    @app.post("/api/v1/sessions/{session_id}/stop")
    async def stop_session(session_id: str, finalize: bool = Query(default=True)) -> dict[str, Any]:
        return manager.stop_session(session_id, finalize=finalize).snapshot()

    @app.delete("/api/v1/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str) -> None:
        try:
            manager.delete_session(session_id)
        except ServiceError as exc:
            if exc.code != "session_not_found":
                raise
            platform_service.get_monitoring_record(session_id)

    @app.get("/api/v1/sessions/{session_id}/events")
    async def session_events(
        session_id: str, after: int = Query(default=0, ge=0)
    ) -> dict[str, Any]:
        try:
            events = manager.events_after(session_id, after)
        except ServiceError as exc:
            if exc.code != "session_not_found":
                raise
            events = platform_service.list_detection_events(session_id, after)
        return {"items": events, "count": len(events), "after": after}

    @app.websocket("/api/v1/sessions/{session_id}/events/ws")
    async def session_events_ws(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        try:
            cursor = max(0, int(websocket.query_params.get("after", "0")))
        except ValueError:
            await websocket.send_json(
                ServiceError("invalid_cursor", "Event cursor must be an integer", 400).to_dict()
            )
            await websocket.close(code=1008)
            return
        try:
            manager.get_session(session_id)
            while True:
                events = manager.events_after(session_id, cursor)
                for event in events:
                    await websocket.send_json(event)
                    cursor = event["seq"]
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.1)
                    if message["type"] == "websocket.disconnect":
                        return
                except asyncio.TimeoutError:
                    pass
        except ServiceError as exc:
            try:
                await websocket.send_json(exc.to_dict())
                await websocket.close(code=1008)
            except (WebSocketDisconnect, RuntimeError):
                return
        except WebSocketDisconnect:
            return

    @app.get("/api/v1/sessions/{session_id}/stream.mjpg")
    async def session_stream(session_id: str) -> StreamingResponse:
        session = manager.get_session(session_id)

        async def frames() -> AsyncIterator[bytes]:
            last_version = -1
            while True:
                with session.lock:
                    jpeg = session.latest_jpeg
                    version = session.latest_frame_version
                    status = session.status
                if jpeg is not None and version != last_version:
                    last_version = version
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode("ascii")
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                if status in {"stopped", "ended", "failed"} and version == last_version:
                    break
                await asyncio.sleep(0.04)

        return StreamingResponse(
            frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    static_root = Path(__file__).resolve().parents[1] / "web" / "static"
    if not (static_root / "index.html").is_file():
        raise RuntimeError(f"static application is missing from {static_root}")
    app.mount("/assets", StaticFiles(directory=static_root), name="assets")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(static_root / "index.html", media_type="text/html")

    return app


def run_service(settings: ServiceSettings) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "Service dependencies are missing; install the 'service' optional dependency group"
        ) from exc
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, log_level="info")
