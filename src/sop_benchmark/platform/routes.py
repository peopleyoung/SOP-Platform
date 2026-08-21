from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import AliasChoices, BaseModel, Field

from sop_benchmark.platform.service import PlatformService, TERMINAL_RUN_STATES
from sop_benchmark.service.contracts import ServiceError


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    sop: dict[str, Any]


class SOPCreateRequest(BaseModel):
    version: str | None = Field(default=None, max_length=80)
    definition: dict[str, Any]


class DatasetCreateRequest(BaseModel):
    project_id: str | None = None
    name: str = Field(min_length=1, max_length=160)
    asset_ids: list[str] = Field(default_factory=list)
    annotations: dict[str, Any] = Field(default_factory=dict)


class DatasetAnnotationsRequest(BaseModel):
    annotations: dict[str, Any]


class TrainingRunCreateRequest(BaseModel):
    project_id: str | None = None
    dataset_version_id: str
    config: dict[str, Any] = Field(default_factory=dict)
    seed: int = Field(default=7, validation_alias=AliasChoices("seed", "random_seed"))


class DeploymentCreateRequest(BaseModel):
    project_id: str | None = None
    model_version_id: str
    target: str = Field(default="local", min_length=1, max_length=40)


def _list(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {"items": items, "count": len(items)}


async def _dataset_request(request: Request) -> DatasetCreateRequest:
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        annotations: dict[str, Any] = {}
        for kind in ("sequences", "actions", "errors"):
            value = form.get(kind) or form.get(f"{kind}.jsonl")
            if value is not None and hasattr(value, "read"):
                annotations[kind] = await value.read()
        raw_assets = form.get("asset_ids", "[]")
        try:
            asset_ids = json.loads(str(raw_assets)) if raw_assets else []
        except json.JSONDecodeError as exc:
            raise ServiceError("validation_error", "asset_ids must be a JSON array", 422) from exc
        return DatasetCreateRequest(
            project_id=str(form.get("project_id") or "") or None,
            name=str(form.get("name", "")),
            asset_ids=asset_ids,
            annotations=annotations,
        )
    try:
        payload = await request.json()
    except json.JSONDecodeError as exc:
        raise ServiceError("validation_error", "Request body must be valid JSON", 422) from exc
    if not isinstance(payload, dict):
        raise ServiceError("validation_error", "Request body must be a JSON object", 422)
    annotations = dict(payload.get("annotations") or {})
    for kind in ("sequences", "actions", "errors"):
        if kind in payload:
            annotations[kind] = payload[kind]
    payload["annotations"] = annotations
    try:
        return DatasetCreateRequest.model_validate(payload)
    except Exception as exc:
        raise ServiceError("validation_error", "Dataset request is invalid", 422) from exc


async def _annotation_request(request: Request) -> dict[str, Any]:
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        annotations: dict[str, Any] = {}
        for kind in ("sequences", "actions", "errors"):
            value = form.get(kind) or form.get(f"{kind}.jsonl")
            if value is not None and hasattr(value, "read"):
                annotations[kind] = await value.read()
        return annotations
    try:
        payload = await request.json()
        return DatasetAnnotationsRequest.model_validate(payload).annotations
    except Exception as exc:
        raise ServiceError("validation_error", "Annotation request is invalid", 422) from exc


def create_platform_router(
    service: PlatformService,
    *,
    upload_dir: Path,
    max_upload_bytes: int,
    allowed_video_extensions: set[str],
) -> APIRouter:
    router = APIRouter(prefix="/api/v1")

    @router.get("/projects")
    async def list_projects() -> dict[str, Any]:
        return _list(service.list_projects())

    @router.post("/projects", status_code=201)
    async def create_project(payload: ProjectCreateRequest) -> dict[str, Any]:
        return service.create_project(payload.name, payload.sop)

    @router.get("/projects/{project_id}")
    async def get_project(project_id: str) -> dict[str, Any]:
        return service.get_project(project_id)

    @router.get("/projects/{project_id}/sops")
    async def list_sops(project_id: str) -> dict[str, Any]:
        return _list(service.list_sops(project_id))

    @router.post("/projects/{project_id}/sops", status_code=201)
    async def create_sop(project_id: str, payload: SOPCreateRequest) -> dict[str, Any]:
        return service.create_sop(project_id, payload.definition, payload.version)

    @router.get("/assets")
    async def list_assets(project_id: str | None = None) -> dict[str, Any]:
        return _list(service.list_assets(project_id))

    @router.post("/assets", status_code=201)
    async def create_asset(
        file: UploadFile,
        project_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        resolved_project_id = project_id or service.default_project()["id"]
        original_name = Path(file.filename or "video").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in allowed_video_extensions:
            raise ServiceError(
                "unsupported_video_type",
                f"Supported video extensions: {', '.join(sorted(allowed_video_extensions))}",
                415,
            )
        upload_dir.mkdir(parents=True, exist_ok=True)
        partial = upload_dir / f".{uuid4().hex}.part{suffix}"
        size = 0
        try:
            with partial.open("wb") as handle:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_upload_bytes:
                        raise ServiceError("upload_too_large", "Uploaded video exceeds size limit", 413)
                    handle.write(chunk)
            return service.create_asset(
                resolved_project_id, partial, original_name, file.content_type
            )
        finally:
            await file.close()
            try:
                partial.unlink()
            except FileNotFoundError:
                pass

    @router.get("/assets/{asset_id}")
    async def get_asset(asset_id: str) -> dict[str, Any]:
        return service.get_asset(asset_id)

    @router.delete("/assets/{asset_id}", status_code=204)
    async def delete_asset(asset_id: str) -> None:
        service.delete_asset(asset_id)

    @router.get("/datasets")
    async def list_datasets(project_id: str | None = None) -> dict[str, Any]:
        return _list(service.list_datasets(project_id))

    @router.post("/datasets", status_code=201)
    async def create_dataset(request: Request) -> dict[str, Any]:
        payload = await _dataset_request(request)
        return service.create_dataset(
            payload.project_id or service.default_project()["id"],
            payload.name,
            payload.annotations,
            payload.asset_ids,
        )

    @router.get("/datasets/{dataset_id}")
    async def get_dataset(dataset_id: str) -> dict[str, Any]:
        return service.get_dataset(dataset_id)

    @router.api_route("/datasets/{dataset_id}/annotations", methods=["PUT", "POST"])
    async def update_dataset(dataset_id: str, request: Request) -> dict[str, Any]:
        return service.update_dataset_annotations(dataset_id, await _annotation_request(request))

    @router.post("/datasets/{dataset_id}/validate")
    async def validate_dataset(dataset_id: str) -> dict[str, Any]:
        return service.validate_dataset(dataset_id)

    @router.post("/datasets/{dataset_id}/freeze")
    async def freeze_dataset(dataset_id: str) -> dict[str, Any]:
        return service.freeze_dataset(dataset_id)

    @router.get("/training-runs")
    async def list_training_runs(project_id: str | None = None) -> dict[str, Any]:
        return _list(service.list_training_runs(project_id))

    @router.post("/training-runs", status_code=201)
    async def create_training_run(payload: TrainingRunCreateRequest) -> dict[str, Any]:
        return service.create_training_run(
            payload.project_id or service.default_project()["id"],
            payload.dataset_version_id,
            payload.config,
            payload.seed,
        )

    @router.get("/training-runs/{run_id}")
    async def get_training_run(run_id: str) -> dict[str, Any]:
        return service.get_training_run(run_id)

    @router.post("/training-runs/{run_id}/cancel")
    async def cancel_training_run(run_id: str) -> dict[str, Any]:
        return service.cancel_training_run(run_id)

    @router.get("/training-runs/{run_id}/events")
    async def training_events(run_id: str, after: str | None = None) -> dict[str, Any]:
        items = service.list_training_events(run_id, after)
        return {"items": items, "count": len(items), "after": after}

    @router.websocket("/training-runs/{run_id}/events/ws")
    async def training_events_ws(websocket: WebSocket, run_id: str) -> None:
        await websocket.accept()
        cursor = websocket.query_params.get("after")
        try:
            while True:
                events = service.list_training_events(run_id, cursor)
                for event in events:
                    await websocket.send_json(event)
                    cursor = event["id"]
                run = service.get_training_run(run_id)
                if run["state"] in TERMINAL_RUN_STATES and not events:
                    await websocket.close(code=1000)
                    return
                try:
                    message = await asyncio.wait_for(websocket.receive(), timeout=0.25)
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

    @router.get("/models")
    async def list_models(project_id: str | None = None) -> dict[str, Any]:
        return _list(service.list_models(project_id))

    @router.get("/models/{model_id}")
    async def get_model(model_id: str) -> dict[str, Any]:
        return service.get_model(model_id)

    @router.post("/models/{model_id}/validate")
    async def validate_model(model_id: str) -> dict[str, Any]:
        return service.validate_model(model_id)

    @router.get("/deployments")
    async def list_deployments(project_id: str | None = None) -> dict[str, Any]:
        return _list(service.list_deployments(project_id))

    @router.post("/deployments", status_code=201)
    async def create_deployment(payload: DeploymentCreateRequest) -> dict[str, Any]:
        return service.create_deployment(
            payload.project_id or service.default_project()["id"],
            payload.model_version_id,
            payload.target,
        )

    @router.get("/projects/{project_id}/deployment")
    async def project_deployment(project_id: str) -> dict[str, Any]:
        active = service.active_deployment(project_id)
        if active is None:
            raise ServiceError("deployment_not_found", "No active deployment exists", 404)
        return active

    @router.get("/deployments/active")
    async def active_deployment(project_id: str) -> dict[str, Any]:
        active = service.active_deployment(project_id)
        if active is None:
            raise ServiceError("deployment_not_found", "No active deployment exists", 404)
        return active

    @router.get("/deployments/{deployment_id}")
    async def get_deployment(deployment_id: str) -> dict[str, Any]:
        return service.get_deployment(deployment_id)

    @router.post("/deployments/{deployment_id}/rollback", status_code=201)
    async def rollback_deployment(deployment_id: str) -> dict[str, Any]:
        return service.rollback_deployment(deployment_id)

    @router.get("/audit")
    async def list_audit(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        return _list(service.list_audit(limit=limit))

    @router.get("/system/health")
    async def platform_health() -> dict[str, Any]:
        return service.system_health()

    return router
