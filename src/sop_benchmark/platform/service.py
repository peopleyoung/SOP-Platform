from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform as runtime_platform
import shutil
import tempfile
from typing import Any, Callable, Iterable, Mapping
from uuid import uuid4

from sop_benchmark.ontology import ACTION_LABELS, ERROR_LABELS
from sop_benchmark.platform.config import PlatformSettings
from sop_benchmark.platform.database import Database, DatabaseSession
from sop_benchmark.platform.storage import ObjectStorage, create_storage, file_sha256, safe_filename
from sop_benchmark.service.contracts import ServiceError, utc_now
from sop_benchmark.validation import validate_directory


JSON_FIELDS = {
    "ontology_json": "ontology",
    "definition_json": "definition",
    "probe_json": "probe",
    "manifest_json": "manifest",
    "validation_json": "validation",
    "config_json": "config",
    "runtime_json": "runtime",
    "metrics_json": "metrics",
    "artifacts_json": "artifacts",
    "label_mapping_json": "label_mapping",
    "input_contract_json": "input_contract",
    "summary_json": "summary",
    "details_json": "details",
    "payload_json": "payload",
}

RUN_STATES = {
    "queued",
    "preparing",
    "running",
    "evaluating",
    "succeeded",
    "failed",
    "cancelled",
}
TERMINAL_RUN_STATES = {"succeeded", "failed", "cancelled"}
MODEL_STATES = {"candidate", "validated", "staging", "production", "archived"}
DATASET_KINDS = ("sequences", "actions", "errors")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def probe_video(path: Path) -> tuple[str, dict[str, Any]]:
    try:
        import cv2

        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            return "failed", {"error": "video source could not be opened"}
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            capture.release()
        duration_seconds = frame_count / fps if fps > 0 and frame_count > 0 else None
        return "ready", {
            "fps": fps if fps > 0 else None,
            "frame_count": frame_count if frame_count > 0 else None,
            "width": width if width > 0 else None,
            "height": height if height > 0 else None,
            "duration_seconds": duration_seconds,
        }
    except Exception as exc:
        return "failed", {"error": str(exc)[:500]}


def _decode_row(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    output = dict(row)
    for database_name, public_name in JSON_FIELDS.items():
        if database_name in output:
            raw = output.pop(database_name)
            output[public_name] = json.loads(raw) if raw else {}
    for name in ("cancellation_requested",):
        if name in output:
            output[name] = bool(output[name])
    if "id" in output:
        resource_id = output["id"]
        if "size_bytes" in output and "original_name" in output:
            output.setdefault("asset_id", resource_id)
            output.setdefault("upload_id", resource_id)
        elif "dataset_version_id" in output and "state" in output and "config" in output:
            output.setdefault("run_id", resource_id)
        elif "checkpoint_key" in output:
            output.setdefault("model_version_id", resource_id)
        elif "target" in output and "model_version_id" in output:
            output.setdefault("deployment_id", resource_id)
        elif "status" in output and "manifest" in output and "validation" in output:
            output.setdefault("dataset_version_id", resource_id)
        elif "ontology_version" in output and "ontology" in output:
            output.setdefault("project_id", resource_id)
    return output


def _require_text(value: Any, name: str, *, maximum: int = 200) -> str:
    text = str(value or "").strip()
    if not text:
        raise ServiceError("validation_error", f"{name} must be non-empty", 422)
    if len(text) > maximum:
        raise ServiceError("validation_error", f"{name} is too long", 422)
    return text


def _public_dataset(row: Mapping[str, Any]) -> dict[str, Any]:
    output = dict(row)
    validation = dict(output.get("validation") or {})
    if validation:
        issues = validation.get("issues")
        validation.setdefault("error_count", len(issues) if isinstance(issues, list) else 0)
        validation.setdefault("warning_count", 0)
        output["validation"] = validation
        output.setdefault("validation_report", validation)
        output.setdefault("split_counts", validation.get("splits", {}))
    return output


def _public_training_run(row: Mapping[str, Any]) -> dict[str, Any]:
    output = dict(row)
    output.setdefault("random_seed", output.get("seed"))
    failure_message = output.get("failure_message")
    if failure_message:
        output.setdefault("failure_detail", failure_message)
        output.setdefault("error_message", failure_message)
    return output


def _public_model(row: Mapping[str, Any]) -> dict[str, Any]:
    output = dict(row)
    metrics = dict(output.get("metrics") or {})
    action_metrics = metrics.get("action")
    if isinstance(action_metrics, Mapping) and action_metrics.get("macro_f1") is not None:
        metrics.setdefault("action_macro_f1", action_metrics["macro_f1"])
    output["metrics"] = metrics
    return output


class PlatformService:
    def __init__(
        self,
        settings: PlatformSettings,
        *,
        database: Database | None = None,
        storage: ObjectStorage | None = None,
        activator: Callable[[dict[str, Any], Path], dict[str, Any] | None] | None = None,
    ) -> None:
        settings.validate()
        settings.ensure_directories()
        self.settings = settings
        self.database = database or Database(settings.database_url)
        self.storage = storage or create_storage(settings)
        self.activator = activator
        self._redis: Any | None = None
        if settings.redis_url:
            try:
                import redis

                self._redis = redis.Redis.from_url(settings.redis_url, decode_responses=True)
            except ImportError as exc:
                raise RuntimeError("Redis signaling requires the service dependency group") from exc
        self.database.initialize()

    def close(self) -> None:
        if self._redis is not None:
            self._redis.close()
        self.database.close()

    def notify_training_worker(self, run_id: str) -> None:
        if self._redis is None:
            return
        try:
            self._redis.lpush("sop:training:wakeup", run_id)
            self._redis.ltrim("sop:training:wakeup", 0, 999)
        except Exception:
            # PostgreSQL remains authoritative; polling will still claim the run.
            return

    def wait_for_training_work(self, timeout: float) -> None:
        if self._redis is None:
            return
        try:
            self._redis.brpop("sop:training:wakeup", timeout=max(1, int(timeout)))
        except Exception:
            return

    def set_activator(
        self, callback: Callable[[dict[str, Any], Path], dict[str, Any] | None] | None
    ) -> None:
        self.activator = callback

    def bootstrap(
        self,
        sop_definition: Mapping[str, Any],
        *,
        checkpoint_path: str | Path | None = None,
        model_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.database.transaction() as session:
            existing = session.one("SELECT * FROM projects ORDER BY created_at LIMIT 1")
            if existing is not None:
                project = _decode_row(existing) or {}
                active = session.one(
                    "SELECT * FROM active_deployments WHERE project_id = ?", (project["id"],)
                )
                if active is not None or checkpoint_path is None or not Path(checkpoint_path).is_file():
                    return project
                existing_project_id = project["id"]
            else:
                existing_project_id = None
        if existing_project_id is not None:
            self._seed_active_model(
                existing_project_id, Path(checkpoint_path), dict(model_metadata or {})
            )
            return self.get_project(existing_project_id)
        with self.database.transaction() as session:
            now = utc_now()
            project_id = uuid4().hex
            sop_id = uuid4().hex
            ontology = {"actions": list(ACTION_LABELS), "errors": list(ERROR_LABELS), "version": "1.0"}
            definition = dict(sop_definition)
            sop_digest = sha256_bytes(canonical_json(definition).encode("utf-8"))
            session.execute(
                "INSERT INTO projects VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id,
                    "Default SOP Project",
                    "1.0",
                    canonical_json(ontology),
                    sop_id,
                    now,
                    now,
                ),
            )
            session.execute(
                "INSERT INTO sop_versions VALUES (?, ?, ?, ?, ?, ?)",
                (sop_id, project_id, "1.0", canonical_json(definition), sop_digest, now),
            )
        self.audit("system", "project.bootstrap", "project", project_id, {"sop_version_id": sop_id})
        if checkpoint_path is not None and Path(checkpoint_path).is_file():
            self._seed_active_model(project_id, Path(checkpoint_path), dict(model_metadata or {}))
        return self.get_project(project_id)

    def _seed_active_model(
        self, project_id: str, checkpoint_path: Path, metadata: dict[str, Any]
    ) -> None:
        digest = file_sha256(checkpoint_path)
        model_id = uuid4().hex
        deployment_id = uuid4().hex
        key = f"models/{model_id}/checkpoint.pt"
        self.storage.put_file(key, checkpoint_path)
        input_contract = {
            "clip_length": int(metadata.get("clip_length", 0) or 0),
            "frame_stride": int(metadata.get("frame_stride", 1) or 1),
            "width": int((metadata.get("input_size") or {}).get("width", 0) or 0),
            "height": int((metadata.get("input_size") or {}).get("height", 0) or 0),
            "backbone": metadata.get("backbone", "unknown"),
        }
        now = utc_now()
        with self.database.transaction() as session:
            session.execute(
                """INSERT INTO model_versions VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    model_id,
                    project_id,
                    None,
                    None,
                    "production",
                    key,
                    digest,
                    canonical_json({"action": list(ACTION_LABELS), "error": list(ERROR_LABELS)}),
                    canonical_json(input_contract),
                    canonical_json({}),
                    canonical_json({"seeded": True, "runtime_metadata": metadata}),
                    canonical_json({"valid": True, "source": "running_service"}),
                    now,
                    now,
                    None,
                ),
            )
            session.execute(
                "INSERT INTO deployments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    deployment_id,
                    project_id,
                    model_id,
                    None,
                    "local",
                    "active",
                    canonical_json({"valid": True, "source": "running_service"}),
                    None,
                    now,
                    now,
                    None,
                    None,
                ),
            )
            session.execute(
                "INSERT INTO active_deployments VALUES (?, ?, ?, ?, ?)",
                (project_id, deployment_id, model_id, None, now),
            )

    def audit(
        self,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str,
        details: Mapping[str, Any] | None = None,
        correlation_id: str | None = None,
    ) -> None:
        with self.database.transaction() as session:
            session.execute(
                "INSERT INTO audit_entries VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    uuid4().hex,
                    actor,
                    action,
                    resource_type,
                    resource_id,
                    correlation_id,
                    canonical_json(dict(details or {})),
                    utc_now(),
                ),
            )

    def list_audit(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            rows = session.all(
                "SELECT * FROM audit_entries ORDER BY created_at DESC LIMIT ?", (max(1, min(limit, 500)),)
            )
        return [_decode_row(row) or {} for row in rows]

    def create_project(self, name: str, sop_definition: Mapping[str, Any]) -> dict[str, Any]:
        project_id = uuid4().hex
        sop_id = uuid4().hex
        now = utc_now()
        definition = dict(sop_definition)
        if not isinstance(definition.get("steps"), list):
            raise ServiceError("invalid_sop", "SOP definition must contain a steps array", 422)
        ontology = {"actions": list(ACTION_LABELS), "errors": list(ERROR_LABELS), "version": "1.0"}
        with self.database.transaction() as session:
            session.execute(
                "INSERT INTO projects VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    project_id,
                    _require_text(name, "name", maximum=120),
                    "1.0",
                    canonical_json(ontology),
                    sop_id,
                    now,
                    now,
                ),
            )
            session.execute(
                "INSERT INTO sop_versions VALUES (?, ?, ?, ?, ?, ?)",
                (
                    sop_id,
                    project_id,
                    "1.0",
                    canonical_json(definition),
                    sha256_bytes(canonical_json(definition).encode("utf-8")),
                    now,
                ),
            )
        self.audit("operator", "project.create", "project", project_id)
        return self.get_project(project_id)

    def list_projects(self) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            rows = session.all("SELECT * FROM projects ORDER BY created_at")
        return [_decode_row(row) or {} for row in rows]

    def get_project(self, project_id: str) -> dict[str, Any]:
        with self.database.transaction() as session:
            row = session.one("SELECT * FROM projects WHERE id = ?", (project_id,))
        if row is None:
            raise ServiceError("project_not_found", "Project does not exist", 404)
        return _decode_row(row) or {}

    def default_project(self) -> dict[str, Any]:
        projects = self.list_projects()
        if not projects:
            raise ServiceError("project_not_found", "No project is configured", 503)
        return projects[0]

    def list_sops(self, project_id: str) -> list[dict[str, Any]]:
        self.get_project(project_id)
        with self.database.transaction() as session:
            rows = session.all(
                "SELECT * FROM sop_versions WHERE project_id = ? ORDER BY created_at", (project_id,)
            )
        return [_decode_row(row) or {} for row in rows]

    def create_sop(
        self, project_id: str, definition: Mapping[str, Any], version: str | None = None
    ) -> dict[str, Any]:
        self.get_project(project_id)
        payload = dict(definition)
        if not isinstance(payload.get("steps"), list):
            raise ServiceError("invalid_sop", "SOP definition must contain a steps array", 422)
        sop_id = uuid4().hex
        now = utc_now()
        resolved_version = version or now.replace("+00:00", "Z")
        try:
            with self.database.transaction() as session:
                session.execute(
                    "INSERT INTO sop_versions VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        sop_id,
                        project_id,
                        resolved_version,
                        canonical_json(payload),
                        sha256_bytes(canonical_json(payload).encode("utf-8")),
                        now,
                    ),
                )
                session.execute(
                    "UPDATE projects SET active_sop_version_id = ?, updated_at = ? WHERE id = ?",
                    (sop_id, now, project_id),
                )
        except Exception as exc:
            if "UNIQUE" in str(exc).upper() or "duplicate" in str(exc).lower():
                raise ServiceError("sop_version_exists", "SOP version already exists", 409) from exc
            raise
        self.audit("operator", "sop.create", "sop_version", sop_id, {"project_id": project_id})
        return self.get_sop(sop_id)

    def get_sop(self, sop_id: str) -> dict[str, Any]:
        with self.database.transaction() as session:
            row = session.one("SELECT * FROM sop_versions WHERE id = ?", (sop_id,))
        if row is None:
            raise ServiceError("sop_not_found", "SOP version does not exist", 404)
        return _decode_row(row) or {}

    def create_asset(
        self,
        project_id: str,
        source: str | Path,
        original_name: str,
        content_type: str | None,
    ) -> dict[str, Any]:
        self.get_project(project_id)
        source_path = Path(source)
        size = source_path.stat().st_size
        if size <= 0:
            raise ServiceError("empty_upload", "Uploaded file is empty", 400)
        digest = file_sha256(source_path)
        key = f"assets/{project_id}/{digest}/{safe_filename(original_name)}"
        with self.database.transaction() as session:
            existing = session.one(
                "SELECT * FROM assets WHERE storage_key = ? AND deleted_at IS NULL", (key,)
            )
        if existing is not None:
            return self.get_asset(existing["id"])
        self.storage.put_file(key, source_path)
        asset_id = uuid4().hex
        now = utc_now()
        probe_status, probe = probe_video(source_path)
        with self.database.transaction() as session:
            session.execute(
                "INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    asset_id,
                    project_id,
                    Path(original_name).name,
                    size,
                    content_type,
                    digest,
                    key,
                    probe_status,
                    canonical_json(probe),
                    now,
                    None,
                ),
            )
        self.audit("operator", "asset.create", "asset", asset_id, {"sha256": digest, "size_bytes": size})
        return self.get_asset(asset_id)

    def list_assets(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            if project_id:
                rows = session.all(
                    "SELECT * FROM assets WHERE project_id = ? AND deleted_at IS NULL ORDER BY created_at DESC",
                    (project_id,),
                )
            else:
                rows = session.all(
                    "SELECT * FROM assets WHERE deleted_at IS NULL ORDER BY created_at DESC"
                )
        return [_decode_row(row) or {} for row in rows]

    def get_asset(self, asset_id: str) -> dict[str, Any]:
        with self.database.transaction() as session:
            row = session.one(
                "SELECT * FROM assets WHERE id = ? AND deleted_at IS NULL", (asset_id,)
            )
        if row is None:
            raise ServiceError("asset_not_found", "Asset does not exist", 404)
        output = _decode_row(row) or {}
        output["available"] = self.storage.exists(output["storage_key"])
        return output

    def asset_local_path(self, asset_id: str) -> Path | None:
        asset = self.get_asset(asset_id)
        return self.storage.local_path(asset["storage_key"])

    def materialize_asset(self, asset_id: str, destination: str | Path) -> Path:
        asset = self.get_asset(asset_id)
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self.storage.materialize(asset["storage_key"]) as source:
            if file_sha256(source) != asset["sha256"]:
                raise ServiceError("artifact_hash_mismatch", "Asset hash does not match metadata", 409)
            partial = target.with_name(f".{target.name}.{uuid4().hex}.part")
            shutil.copyfile(source, partial)
            partial.replace(target)
        return target

    def delete_asset(self, asset_id: str) -> None:
        asset = self.get_asset(asset_id)
        with self.database.transaction() as session:
            rows = session.all(
                "SELECT id, manifest_json FROM dataset_versions WHERE project_id = ?",
                (asset["project_id"],),
            )
            for row in rows:
                manifest = json.loads(row["manifest_json"] or "{}")
                if asset_id in manifest.get("asset_ids", []):
                    raise ServiceError("asset_in_use", "Asset is referenced by a dataset", 409)
            session.execute("UPDATE assets SET deleted_at = ? WHERE id = ?", (utc_now(), asset_id))
        self.storage.delete(asset["storage_key"])
        self.audit("operator", "asset.delete", "asset", asset_id)

    def create_dataset(
        self,
        project_id: str,
        name: str,
        annotations: Mapping[str, Any] | None = None,
        asset_ids: Iterable[str] = (),
    ) -> dict[str, Any]:
        self.get_project(project_id)
        resolved_assets = list(dict.fromkeys(str(value) for value in asset_ids))
        for asset_id in resolved_assets:
            asset = self.get_asset(asset_id)
            if asset["project_id"] != project_id:
                raise ServiceError("asset_project_mismatch", "Asset belongs to another project", 409)
        dataset_id = uuid4().hex
        now = utc_now()
        manifest = {"asset_ids": resolved_assets, "files": [], "schema_version": "1.0"}
        with self.database.transaction() as session:
            session.execute(
                "INSERT INTO dataset_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    dataset_id,
                    project_id,
                    _require_text(name, "name", maximum=160),
                    "draft",
                    canonical_json(manifest),
                    canonical_json({}),
                    now,
                    now,
                    None,
                ),
            )
        if annotations:
            self.update_dataset_annotations(dataset_id, annotations)
        self.audit("operator", "dataset.create", "dataset_version", dataset_id, {"project_id": project_id})
        return self.get_dataset(dataset_id)

    def _annotation_bytes(self, value: Any, kind: str) -> bytes:
        if isinstance(value, bytes):
            data = value
        elif isinstance(value, str):
            data = value.encode("utf-8")
        elif isinstance(value, list):
            if not all(isinstance(row, Mapping) for row in value):
                raise ServiceError("invalid_annotations", f"{kind} rows must be objects", 422)
            data = "".join(canonical_json(dict(row)) + "\n" for row in value).encode("utf-8")
        else:
            raise ServiceError("invalid_annotations", f"{kind} must be JSONL text or an array", 422)
        if not data.endswith(b"\n"):
            data += b"\n"
        return data

    def update_dataset_annotations(
        self, dataset_id: str, annotations: Mapping[str, Any]
    ) -> dict[str, Any]:
        dataset = self.get_dataset(dataset_id)
        if dataset["status"] == "frozen":
            raise ServiceError("dataset_immutable", "Frozen datasets cannot be modified", 409)
        unknown = set(annotations) - set(DATASET_KINDS) - {f"{name}.jsonl" for name in DATASET_KINDS}
        if unknown:
            raise ServiceError("invalid_annotations", f"Unknown annotation files: {sorted(unknown)}", 422)
        written: list[dict[str, Any]] = []
        for kind in DATASET_KINDS:
            value = annotations.get(kind, annotations.get(f"{kind}.jsonl"))
            if value is None:
                continue
            data = self._annotation_bytes(value, kind)
            key = f"datasets/{dataset_id}/normalized/{kind}.jsonl"
            self.storage.put_bytes(key, data, immutable=False)
            written.append(
                {
                    "kind": kind,
                    "storage_key": key,
                    "sha256": sha256_bytes(data),
                    "size_bytes": len(data),
                }
            )
        now = utc_now()
        with self.database.transaction() as session:
            for item in written:
                session.execute(
                    """INSERT INTO dataset_files VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(dataset_version_id, kind) DO UPDATE SET
                    storage_key = excluded.storage_key, sha256 = excluded.sha256,
                    size_bytes = excluded.size_bytes, created_at = excluded.created_at""",
                    (
                        dataset_id,
                        item["kind"],
                        item["storage_key"],
                        item["sha256"],
                        item["size_bytes"],
                        now,
                    ),
                )
            session.execute(
                "UPDATE dataset_versions SET status = ?, validation_json = ?, updated_at = ? WHERE id = ?",
                ("draft", canonical_json({}), now, dataset_id),
            )
        self.audit("operator", "dataset.annotations.update", "dataset_version", dataset_id)
        return self.get_dataset(dataset_id)

    def _dataset_files(self, dataset_id: str) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            return session.all(
                "SELECT * FROM dataset_files WHERE dataset_version_id = ? ORDER BY kind", (dataset_id,)
            )

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        with self.database.transaction() as session:
            row = session.one("SELECT * FROM dataset_versions WHERE id = ?", (dataset_id,))
        if row is None:
            raise ServiceError("dataset_not_found", "Dataset version does not exist", 404)
        output = _public_dataset(_decode_row(row) or {})
        output["files"] = self._dataset_files(dataset_id)
        return output

    def list_datasets(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            if project_id:
                rows = session.all(
                    "SELECT * FROM dataset_versions WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,),
                )
            else:
                rows = session.all("SELECT * FROM dataset_versions ORDER BY created_at DESC")
        items = []
        for row in rows:
            item = _public_dataset(_decode_row(row) or {})
            item["files"] = self._dataset_files(item["id"])
            items.append(item)
        return items

    def _materialize_dataset(self, dataset_id: str, destination: Path) -> None:
        dataset = self.get_dataset(dataset_id)
        files = {item["kind"]: item for item in self._dataset_files(dataset_id)}
        for kind in DATASET_KINDS:
            item = files.get(kind)
            if item is None:
                continue
            data = self.storage.read_bytes(item["storage_key"])
            if sha256_bytes(data) != item["sha256"]:
                raise ServiceError("artifact_hash_mismatch", f"{kind}.jsonl hash mismatch", 409)
            (destination / f"{kind}.jsonl").write_bytes(data)

        sequences_path = destination / "sequences.jsonl"
        if not sequences_path.is_file():
            return
        rows = [
            json.loads(line)
            for line in sequences_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        asset_ids = list(dataset["manifest"].get("asset_ids", []))
        rewritten = False
        for row in rows:
            video_path = str(row.get("video_path", ""))
            asset_id = (
                video_path.removeprefix("asset://")
                if video_path.startswith("asset://")
                else None
            )
            if (
                asset_id is None
                and len(rows) == 1
                and len(asset_ids) == 1
                and not video_path.startswith("synthetic://")
            ):
                asset_id = asset_ids[0]
            if asset_id is None:
                continue
            if asset_id not in asset_ids:
                raise ServiceError(
                    "dataset_asset_mismatch",
                    f"Sequence references asset {asset_id!r} outside the dataset manifest",
                    409,
                )
            asset = self.get_asset(asset_id)
            suffix = Path(asset["original_name"]).suffix.lower() or ".bin"
            target = destination / "assets" / f"{asset_id}{suffix}"
            self.materialize_asset(asset_id, target)
            row["video_path"] = str(target)
            rewritten = True
        if rewritten:
            sequences_path.write_text(
                "".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8"
            )

    def validate_dataset(self, dataset_id: str) -> dict[str, Any]:
        dataset = self.get_dataset(dataset_id)
        if dataset["status"] == "frozen":
            return dataset
        with tempfile.TemporaryDirectory(prefix="sop-dataset-validate-") as directory:
            root = Path(directory)
            self._materialize_dataset(dataset_id, root)
            issues = [issue.to_dict() for issue in validate_directory(root)]
            summary = self._dataset_summary(root) if not issues else {"counts": {}, "splits": {}, "groups": 0}
            if not issues:
                for kind in ("sequences", "actions"):
                    if summary["counts"].get(kind, 0) == 0:
                        issues.append(
                            {
                                "file": f"{kind}.jsonl",
                                "row": None,
                                "reason": f"{kind}.jsonl must contain at least one record",
                            }
                        )
        report = {"valid": not issues, "issues": issues, **summary, "validated_at": utc_now()}
        status = "ready" if not issues else "draft"
        with self.database.transaction() as session:
            session.execute(
                "UPDATE dataset_versions SET status = ?, validation_json = ?, updated_at = ? WHERE id = ?",
                (status, canonical_json(report), utc_now(), dataset_id),
            )
        self.audit("operator", "dataset.validate", "dataset_version", dataset_id, {"valid": not issues})
        return self.get_dataset(dataset_id)

    def _dataset_summary(self, root: Path) -> dict[str, Any]:
        counts: dict[str, int] = {}
        splits: dict[str, int] = {}
        groups: set[str] = set()
        for kind in DATASET_KINDS:
            rows = []
            path = root / f"{kind}.jsonl"
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rows.append(json.loads(line))
            counts[kind] = len(rows)
            if kind == "sequences":
                for row in rows:
                    split = str(row.get("split", "unknown"))
                    splits[split] = splits.get(split, 0) + 1
                    groups.add(str(row.get("group_id", "")))
        return {"counts": counts, "splits": splits, "groups": len(groups)}

    def freeze_dataset(self, dataset_id: str) -> dict[str, Any]:
        dataset = self.get_dataset(dataset_id)
        if dataset["status"] == "frozen":
            return dataset
        dataset = self.validate_dataset(dataset_id)
        if not dataset["validation"].get("valid"):
            raise ServiceError(
                "dataset_invalid",
                "Dataset validation must pass before freezing",
                409,
                details={"issues": dataset["validation"].get("issues", [])},
            )
        files = self._dataset_files(dataset_id)
        manifest = {
            **dataset["manifest"],
            "files": [
                {key: item[key] for key in ("kind", "storage_key", "sha256", "size_bytes")}
                for item in files
            ],
            "validation": dataset["validation"],
            "frozen_at": utc_now(),
        }
        manifest["sha256"] = sha256_bytes(canonical_json(manifest).encode("utf-8"))
        with self.database.transaction() as session:
            session.execute(
                """UPDATE dataset_versions SET status = ?, manifest_json = ?,
                frozen_at = ?, updated_at = ? WHERE id = ? AND status != ?""",
                ("frozen", canonical_json(manifest), manifest["frozen_at"], utc_now(), dataset_id, "frozen"),
            )
        self.audit("operator", "dataset.freeze", "dataset_version", dataset_id, {"sha256": manifest["sha256"]})
        return self.get_dataset(dataset_id)

    def create_training_run(
        self,
        project_id: str,
        dataset_version_id: str,
        config: Mapping[str, Any] | None = None,
        seed: int = 7,
    ) -> dict[str, Any]:
        project = self.get_project(project_id)
        dataset = self.get_dataset(dataset_version_id)
        if dataset["project_id"] != project_id:
            raise ServiceError("dataset_project_mismatch", "Dataset belongs to another project", 409)
        if dataset["status"] != "frozen":
            raise ServiceError("dataset_not_frozen", "Training requires a frozen dataset", 409)
        resolved = dict(config or {})
        splits = dataset.get("validation", {}).get("splits", {})
        if "split" not in resolved:
            resolved["split"] = "train" if splits.get("train", 0) else next(iter(splits), "train")
        resolved.update(
            {
                "seed": int(seed),
                "action_classes": len(ACTION_LABELS),
                "error_classes": len(ERROR_LABELS),
                "action_labels": list(ACTION_LABELS),
                "error_labels": list(ERROR_LABELS),
            }
        )
        run_id = uuid4().hex
        now = utc_now()
        runtime = {
            "python": runtime_platform.python_version(),
            "platform": runtime_platform.platform(),
            "pid": os.getpid(),
            "dataset_manifest_sha256": dataset["manifest"].get("sha256"),
        }
        with self.database.transaction() as session:
            session.execute(
                """INSERT INTO training_runs (
                    id, project_id, dataset_version_id, sop_version_id, state, progress,
                    config_json, ontology_json, seed, runtime_json, metrics_json,
                    artifacts_json, cancellation_requested, failure_code, failure_message,
                    created_at, queued_at, started_at, finished_at, heartbeat_at, worker_id,
                    model_version_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    project_id,
                    dataset_version_id,
                    project["active_sop_version_id"],
                    "queued",
                    0.0,
                    canonical_json(resolved),
                    canonical_json(project["ontology"]),
                    int(seed),
                    canonical_json(runtime),
                    canonical_json({}),
                    canonical_json({}),
                    0,
                    None,
                    None,
                    now,
                    now,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
            )
        self.append_training_event(run_id, "info", "Training run queued", progress=0.0, state="queued")
        self.audit("operator", "training_run.create", "training_run", run_id)
        self.notify_training_worker(run_id)
        return self.get_training_run(run_id)

    def append_training_event(
        self,
        run_id: str,
        level: str,
        message: str,
        *,
        progress: float | None = None,
        state: str | None = None,
    ) -> dict[str, Any]:
        event_id = uuid4().hex
        created_at = utc_now()
        with self.database.transaction() as session:
            session.execute(
                "INSERT INTO training_events VALUES (?, ?, ?, ?, ?, ?, ?)",
                (event_id, run_id, level, str(message)[:4000], progress, state, created_at),
            )
        return {
            "id": event_id,
            "run_id": run_id,
            "level": level,
            "message": str(message)[:4000],
            "progress": progress,
            "state": state,
            "created_at": created_at,
        }

    def get_training_run(self, run_id: str) -> dict[str, Any]:
        with self.database.transaction() as session:
            row = session.one("SELECT * FROM training_runs WHERE id = ?", (run_id,))
        if row is None:
            raise ServiceError("training_run_not_found", "Training run does not exist", 404)
        return _public_training_run(_decode_row(row) or {})

    def list_training_runs(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            if project_id:
                rows = session.all(
                    "SELECT * FROM training_runs WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,),
                )
            else:
                rows = session.all("SELECT * FROM training_runs ORDER BY created_at DESC")
        return [_public_training_run(_decode_row(row) or {}) for row in rows]

    def list_training_events(self, run_id: str, after: str | None = None) -> list[dict[str, Any]]:
        self.get_training_run(run_id)
        with self.database.transaction() as session:
            if after:
                marker = session.one(
                    "SELECT created_at FROM training_events WHERE id = ? AND run_id = ?", (after, run_id)
                )
                if marker is None:
                    raise ServiceError("event_cursor_not_found", "Training event cursor does not exist", 400)
                rows = session.all(
                    """SELECT * FROM training_events WHERE run_id = ? AND
                    (created_at > ? OR (created_at = ? AND id > ?)) ORDER BY created_at, id""",
                    (run_id, marker["created_at"], marker["created_at"], after),
                )
            else:
                rows = session.all(
                    "SELECT * FROM training_events WHERE run_id = ? ORDER BY created_at, id", (run_id,)
                )
        return rows

    def cancel_training_run(self, run_id: str) -> dict[str, Any]:
        run = self.get_training_run(run_id)
        if run["state"] in TERMINAL_RUN_STATES:
            return run
        now = utc_now()
        with self.database.transaction() as session:
            if run["state"] == "queued":
                session.execute(
                    """UPDATE training_runs SET state = ?, cancellation_requested = 1,
                    progress = ?, finished_at = ? WHERE id = ? AND state = ?""",
                    ("cancelled", run["progress"], now, run_id, "queued"),
                )
                state = "cancelled"
            else:
                session.execute(
                    "UPDATE training_runs SET cancellation_requested = 1 WHERE id = ?", (run_id,)
                )
                state = run["state"]
        self.append_training_event(
            run_id,
            "warning",
            "Cancellation requested" if state != "cancelled" else "Training run cancelled",
            progress=run["progress"],
            state=state,
        )
        self.audit("operator", "training_run.cancel", "training_run", run_id)
        return self.get_training_run(run_id)

    def claim_training_run(self, worker_id: str) -> dict[str, Any] | None:
        now = utc_now()
        with self.database.transaction() as session:
            row = session.one(
                """SELECT * FROM training_runs WHERE state = ? AND cancellation_requested = 0
                ORDER BY queued_at LIMIT 1""",
                ("queued",),
            )
            if row is None:
                return None
            cursor = session.execute(
                """UPDATE training_runs SET state = ?, progress = ?, started_at = ?,
                heartbeat_at = ?, worker_id = ? WHERE id = ? AND state = ?""",
                ("preparing", 0.02, now, now, worker_id, row["id"], "queued"),
            )
            if cursor.rowcount != 1:
                return None
            claimed = session.one("SELECT * FROM training_runs WHERE id = ?", (row["id"],))
        self.append_training_event(
            row["id"], "info", f"Claimed by worker {worker_id}", progress=0.02, state="preparing"
        )
        return _decode_row(claimed)

    def update_training_run(
        self,
        run_id: str,
        *,
        expected_states: Iterable[str],
        state: str,
        progress: float,
        worker_id: str,
        message: str | None = None,
    ) -> dict[str, Any]:
        if state not in RUN_STATES:
            raise ValueError(f"unknown training state {state!r}")
        states = tuple(expected_states)
        if not states:
            raise ValueError("expected_states must not be empty")
        placeholders = ",".join("?" for _ in states)
        finished = utc_now() if state in TERMINAL_RUN_STATES else None
        with self.database.transaction() as session:
            cursor = session.execute(
                f"""UPDATE training_runs SET state = ?, progress = ?, heartbeat_at = ?,
                finished_at = COALESCE(?, finished_at) WHERE id = ? AND worker_id = ?
                AND state IN ({placeholders})""",
                (state, max(0.0, min(1.0, float(progress))), utc_now(), finished, run_id, worker_id, *states),
            )
            if cursor.rowcount != 1:
                raise ServiceError("training_state_conflict", "Training run state changed", 409)
        if message:
            self.append_training_event(run_id, "info", message, progress=progress, state=state)
        return self.get_training_run(run_id)

    def heartbeat_training_run(self, run_id: str, worker_id: str, progress: float) -> bool:
        with self.database.transaction() as session:
            cursor = session.execute(
                """UPDATE training_runs SET progress = ?, heartbeat_at = ? WHERE id = ?
                AND worker_id = ? AND state IN (?, ?, ?)""",
                (max(0.0, min(0.94, progress)), utc_now(), run_id, worker_id, "preparing", "running", "evaluating"),
            )
            row = session.one("SELECT cancellation_requested FROM training_runs WHERE id = ?", (run_id,))
        return bool(row and row["cancellation_requested"])

    def fail_training_run(
        self, run_id: str, worker_id: str, code: str, message: str, *, cancelled: bool = False
    ) -> dict[str, Any]:
        state = "cancelled" if cancelled else "failed"
        with self.database.transaction() as session:
            session.execute(
                """UPDATE training_runs SET state = ?, failure_code = ?, failure_message = ?,
                finished_at = ?, heartbeat_at = ? WHERE id = ? AND worker_id = ?""",
                (state, code, str(message)[:4000], utc_now(), utc_now(), run_id, worker_id),
            )
        self.append_training_event(run_id, "warning" if cancelled else "error", message, state=state)
        return self.get_training_run(run_id)

    def complete_training_run(
        self,
        run_id: str,
        worker_id: str,
        artifacts: Mapping[str, Any],
        metrics: Mapping[str, Any],
        model_version_id: str,
    ) -> dict[str, Any]:
        with self.database.transaction() as session:
            cursor = session.execute(
                """UPDATE training_runs SET state = ?, progress = 1.0, metrics_json = ?,
                artifacts_json = ?, model_version_id = ?, finished_at = ?, heartbeat_at = ?
                WHERE id = ? AND worker_id = ? AND state = ?""",
                (
                    "succeeded",
                    canonical_json(dict(metrics)),
                    canonical_json(dict(artifacts)),
                    model_version_id,
                    utc_now(),
                    utc_now(),
                    run_id,
                    worker_id,
                    "evaluating",
                ),
            )
            if cursor.rowcount != 1:
                raise ServiceError("training_state_conflict", "Training run cannot be completed", 409)
        self.append_training_event(run_id, "info", "Training completed", progress=1.0, state="succeeded")
        return self.get_training_run(run_id)

    def reconcile_training_runs(self) -> int:
        now = datetime.now(timezone.utc)
        recovered: list[str] = []
        with self.database.transaction() as session:
            rows = session.all(
                "SELECT id, heartbeat_at FROM training_runs WHERE state IN (?, ?, ?)",
                ("preparing", "running", "evaluating"),
            )
            for row in rows:
                heartbeat = datetime.fromisoformat(row["heartbeat_at"]) if row["heartbeat_at"] else now
                if (now - heartbeat).total_seconds() < self.settings.worker_stale_seconds:
                    continue
                session.execute(
                    """UPDATE training_runs SET state = ?, progress = 0.0, worker_id = NULL,
                    started_at = NULL, heartbeat_at = NULL, queued_at = ? WHERE id = ?""",
                    ("queued", utc_now(), row["id"]),
                )
                recovered.append(row["id"])
        for run_id in recovered:
            self.append_training_event(
                run_id, "warning", "Recovered after an interrupted worker", progress=0.0, state="queued"
            )
        return len(recovered)

    def worker_heartbeat(
        self, worker_id: str, status: str, current_run_id: str | None = None
    ) -> None:
        now = utc_now()
        runtime = {"pid": os.getpid(), "hostname": runtime_platform.node()}
        with self.database.transaction() as session:
            session.execute(
                """INSERT INTO worker_heartbeats VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET status = excluded.status,
                current_run_id = excluded.current_run_id, runtime_json = excluded.runtime_json,
                heartbeat_at = excluded.heartbeat_at""",
                (worker_id, status, current_run_id, canonical_json(runtime), now, now),
            )

    def register_model(
        self,
        run_id: str,
        checkpoint_path: Path,
        manifest: Mapping[str, Any],
        metrics: Mapping[str, Any],
    ) -> dict[str, Any]:
        run = self.get_training_run(run_id)
        if run["state"] not in {"evaluating", "running"}:
            raise ServiceError("training_state_conflict", "Run cannot register a model", 409)
        model_id = uuid4().hex
        digest = file_sha256(checkpoint_path)
        key = f"models/{model_id}/checkpoint.pt"
        self.storage.put_file(key, checkpoint_path)
        config = run["config"]
        input_contract = {
            "backbone": config.get("backbone", "tiny"),
            "clip_length": int(config.get("clip_length", 8)),
            "frame_stride": int(config.get("frame_stride", 1)),
            "width": int(config.get("width", 112)),
            "height": int(config.get("height", 112)),
        }
        now = utc_now()
        with self.database.transaction() as session:
            session.execute(
                """INSERT INTO model_versions VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    model_id,
                    run["project_id"],
                    run_id,
                    run["dataset_version_id"],
                    "candidate",
                    key,
                    digest,
                    canonical_json({"action": list(ACTION_LABELS), "error": list(ERROR_LABELS)}),
                    canonical_json(input_contract),
                    canonical_json(dict(metrics)),
                    canonical_json(dict(manifest)),
                    canonical_json({}),
                    now,
                    None,
                    None,
                ),
            )
        self.audit("worker", "model.register", "model_version", model_id, {"source_run_id": run_id})
        return self.get_model(model_id)

    def get_model(self, model_id: str) -> dict[str, Any]:
        with self.database.transaction() as session:
            row = session.one("SELECT * FROM model_versions WHERE id = ?", (model_id,))
        if row is None:
            raise ServiceError("model_not_found", "Model version does not exist", 404)
        return _public_model(_decode_row(row) or {})

    def list_models(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            if project_id:
                rows = session.all(
                    "SELECT * FROM model_versions WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,),
                )
            else:
                rows = session.all("SELECT * FROM model_versions ORDER BY created_at DESC")
        return [_public_model(_decode_row(row) or {}) for row in rows]

    def _inspect_checkpoint(self, model: Mapping[str, Any], path: Path) -> dict[str, Any]:
        if file_sha256(path) != model["checkpoint_sha256"]:
            raise ValueError("checkpoint digest does not match the registry")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("model validation requires the training dependency group") from exc
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
            raise ValueError("checkpoint is missing its resolved model config")
        config = dict(checkpoint["config"])
        labels = checkpoint.get("label_order")
        if not isinstance(labels, dict):
            raise ValueError("checkpoint is missing label_order")
        if list(labels.get("action", [])) != list(ACTION_LABELS):
            raise ValueError("checkpoint action labels do not match the platform ontology")
        if list(labels.get("error", [])) != list(ERROR_LABELS):
            raise ValueError("checkpoint error labels do not match the platform ontology")
        if int(config.get("action_classes", 0)) != len(ACTION_LABELS):
            raise ValueError("checkpoint action output count is incompatible")
        if int(config.get("error_classes", 0)) != len(ERROR_LABELS):
            raise ValueError("checkpoint error output count is incompatible")
        width = int(config.get("width", 0))
        height = int(config.get("height", 0))
        clip_length = int(config.get("clip_length", 0))
        if min(width, height, clip_length) <= 0:
            raise ValueError("checkpoint input dimensions must be positive")
        from sop_benchmark.models.video import build_video_model

        runtime_model = build_video_model(config)
        runtime_model.load_state_dict(checkpoint["model"])
        runtime_model.eval()
        with torch.no_grad():
            output = runtime_model(torch.zeros(1, 3, clip_length, height, width))
        if tuple(output.action_logits.shape) != (1, len(ACTION_LABELS)):
            raise ValueError("checkpoint warmup returned the wrong action shape")
        if tuple(output.error_logits.shape) != (1, len(ERROR_LABELS)):
            raise ValueError("checkpoint warmup returned the wrong error shape")
        return {
            "valid": True,
            "checkpoint_sha256": model["checkpoint_sha256"],
            "ontology_version": checkpoint.get("ontology_version"),
            "mapping_sha256": checkpoint.get("mapping_sha256"),
            "input_contract": {
                "backbone": config.get("backbone"),
                "clip_length": clip_length,
                "frame_stride": int(config.get("frame_stride", 1)),
                "width": width,
                "height": height,
            },
            "warmup": "passed",
            "validated_at": utc_now(),
        }

    def validate_model(self, model_id: str) -> dict[str, Any]:
        model = self.get_model(model_id)
        if model["state"] == "archived":
            raise ServiceError("model_archived", "Archived models cannot be validated", 409)
        try:
            with self.storage.materialize(model["checkpoint_key"]) as checkpoint_path:
                report = self._inspect_checkpoint(model, checkpoint_path)
        except Exception as exc:
            report = {"valid": False, "error": str(exc), "validated_at": utc_now()}
            with self.database.transaction() as session:
                session.execute(
                    "UPDATE model_versions SET validation_json = ? WHERE id = ?",
                    (canonical_json(report), model_id),
                )
            self.audit("operator", "model.validate", "model_version", model_id, {"valid": False})
            return self.get_model(model_id)
        new_state = "validated" if model["state"] == "candidate" else model["state"]
        with self.database.transaction() as session:
            session.execute(
                """UPDATE model_versions SET state = ?, validation_json = ?, validated_at = ?
                WHERE id = ?""",
                (new_state, canonical_json(report), report["validated_at"], model_id),
            )
        self.audit("operator", "model.validate", "model_version", model_id, {"valid": True})
        return self.get_model(model_id)

    def create_deployment(
        self, project_id: str, model_version_id: str, target: str = "local"
    ) -> dict[str, Any]:
        self.get_project(project_id)
        model = self.get_model(model_version_id)
        if model["project_id"] != project_id:
            raise ServiceError("model_project_mismatch", "Model belongs to another project", 409)
        if model["state"] not in {"validated", "staging", "production"}:
            raise ServiceError("model_not_validated", "Model must pass validation before deployment", 409)
        with self.database.transaction() as session:
            active = session.one("SELECT * FROM active_deployments WHERE project_id = ?", (project_id,))
        previous_id = active["model_version_id"] if active else None
        deployment_id = uuid4().hex
        now = utc_now()
        with self.database.transaction() as session:
            session.execute(
                "INSERT INTO deployments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    deployment_id,
                    project_id,
                    model_version_id,
                    previous_id,
                    _require_text(target, "target", maximum=40),
                    "warming",
                    canonical_json(model["validation"]),
                    None,
                    now,
                    None,
                    None,
                    None,
                ),
            )
        try:
            if not model["validation"].get("valid"):
                model = self.validate_model(model_version_id)
            if not model["validation"].get("valid"):
                raise ValueError(model["validation"].get("error", "model validation failed"))
            activation = None
            with self.storage.materialize(model["checkpoint_key"]) as checkpoint_path:
                if self.activator is not None:
                    activation = self.activator(model, checkpoint_path)
            activation_report = {**model["validation"], "activation": activation or {"status": "ok"}}
            activated_at = utc_now()
            with self.database.transaction() as session:
                if previous_id and previous_id != model_version_id:
                    session.execute(
                        "UPDATE model_versions SET state = ? WHERE id = ? AND state = ?",
                        ("staging", previous_id, "production"),
                    )
                session.execute(
                    "UPDATE model_versions SET state = ? WHERE id = ?", ("production", model_version_id)
                )
                session.execute(
                    """UPDATE deployments SET status = ?, validation_json = ?, activated_at = ?
                    WHERE id = ?""",
                    ("active", canonical_json(activation_report), activated_at, deployment_id),
                )
                session.execute(
                    """INSERT INTO active_deployments VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(project_id) DO UPDATE SET deployment_id = excluded.deployment_id,
                    model_version_id = excluded.model_version_id,
                    previous_model_version_id = excluded.previous_model_version_id,
                    updated_at = excluded.updated_at""",
                    (project_id, deployment_id, model_version_id, previous_id, activated_at),
                )
        except Exception as exc:
            with self.database.transaction() as session:
                session.execute(
                    "UPDATE deployments SET status = ?, failure_message = ? WHERE id = ?",
                    ("failed", str(exc)[:4000], deployment_id),
                )
        deployment = self.get_deployment(deployment_id)
        self.audit(
            "operator",
            "deployment.create",
            "deployment",
            deployment_id,
            {"status": deployment["status"], "model_version_id": model_version_id},
        )
        return deployment

    def get_deployment(self, deployment_id: str) -> dict[str, Any]:
        with self.database.transaction() as session:
            row = session.one("SELECT * FROM deployments WHERE id = ?", (deployment_id,))
        if row is None:
            raise ServiceError("deployment_not_found", "Deployment does not exist", 404)
        return _decode_row(row) or {}

    def list_deployments(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            if project_id:
                rows = session.all(
                    "SELECT * FROM deployments WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,),
                )
            else:
                rows = session.all("SELECT * FROM deployments ORDER BY created_at DESC")
        return [_decode_row(row) or {} for row in rows]

    def active_deployment(self, project_id: str) -> dict[str, Any] | None:
        with self.database.transaction() as session:
            row = session.one("SELECT * FROM active_deployments WHERE project_id = ?", (project_id,))
        if row is None:
            return None
        output = dict(row)
        output["model"] = self.get_model(output["model_version_id"])
        return output

    def rollback_deployment(self, deployment_id: str) -> dict[str, Any]:
        deployment = self.get_deployment(deployment_id)
        active = self.active_deployment(deployment["project_id"])
        if active is None or active["deployment_id"] != deployment_id:
            raise ServiceError("deployment_not_active", "Only the active deployment can be rolled back", 409)
        previous_id = active.get("previous_model_version_id")
        if not previous_id:
            raise ServiceError("rollback_unavailable", "No previous healthy model is available", 409)
        previous = self.get_model(previous_id)
        if not previous["validation"].get("valid"):
            previous = self.validate_model(previous_id)
        if not previous["validation"].get("valid"):
            raise ServiceError("rollback_validation_failed", "Previous model failed validation", 409)
        result = self.create_deployment(deployment["project_id"], previous_id, deployment["target"])
        with self.database.transaction() as session:
            session.execute(
                "UPDATE deployments SET status = ?, rolled_back_at = ? WHERE id = ?",
                ("rolled_back", utc_now(), deployment_id),
            )
            session.execute(
                "UPDATE deployments SET rollback_of_id = ? WHERE id = ?", (deployment_id, result["id"])
            )
        self.audit("operator", "deployment.rollback", "deployment", deployment_id, {"replacement_id": result["id"]})
        return self.get_deployment(result["id"])

    def create_monitoring_record(
        self,
        session_id: str,
        project_id: str,
        model_version_id: str | None,
        sop_version_id: str,
        source_kind: str,
        source_display: str,
    ) -> None:
        with self.database.transaction() as session:
            session.execute(
                "INSERT INTO monitoring_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    project_id,
                    model_version_id,
                    sop_version_id,
                    source_kind,
                    source_display,
                    "created",
                    canonical_json({}),
                    utc_now(),
                    None,
                    None,
                ),
            )

    def update_monitoring_record(self, session_id: str, snapshot: Mapping[str, Any]) -> None:
        status = str(snapshot.get("status", "created"))
        with self.database.transaction() as session:
            session.execute(
                """UPDATE monitoring_records SET status = ?, summary_json = ?, started_at = ?,
                finished_at = ? WHERE id = ?""",
                (
                    status,
                    canonical_json(dict(snapshot)),
                    snapshot.get("started_at"),
                    snapshot.get("stopped_at"),
                    session_id,
                ),
            )

    def append_detection_event(self, session_id: str, event: Mapping[str, Any]) -> None:
        with self.database.transaction() as session:
            record = session.one("SELECT * FROM monitoring_records WHERE id = ?", (session_id,))
            if record is None:
                return
            payload = dict(event.get("payload") or {})
            confidence = payload.get("action_confidence", payload.get("confidence"))
            session.execute(
                """INSERT INTO detection_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(monitoring_record_id, sequence_number) DO NOTHING""",
                (
                    str(event.get("event_id") or uuid4().hex),
                    session_id,
                    int(event.get("seq", 0)),
                    str(event.get("kind", "unknown")),
                    record["model_version_id"],
                    record["sop_version_id"],
                    confidence,
                    event.get("frame"),
                    payload.get("time_seconds"),
                    payload.get("latency_ms"),
                    canonical_json(payload),
                    str(event.get("emitted_at") or utc_now()),
                ),
            )

    @staticmethod
    def _monitoring_snapshot(record: Mapping[str, Any]) -> dict[str, Any]:
        summary = record.get("summary")
        if isinstance(summary, dict) and summary:
            snapshot = dict(summary)
        else:
            snapshot = {
                "name": record["source_display"],
                "status": record["status"],
                "source": {
                    "kind": record["source_kind"],
                    "display": record["source_display"],
                },
                "created_at": record["created_at"],
                "started_at": record["started_at"],
                "stopped_at": record["finished_at"],
            }
        snapshot.setdefault("session_id", record["id"])
        snapshot.setdefault("project_id", record["project_id"])
        snapshot.setdefault("model_version_id", record["model_version_id"])
        snapshot.setdefault("sop_version_id", record["sop_version_id"])
        snapshot["stream_ready"] = False
        return snapshot

    def reconcile_monitoring_records(self) -> int:
        now = utc_now()
        interrupted_states = ("starting", "running", "stopping")
        with self.database.transaction() as session:
            rows = session.all(
                "SELECT * FROM monitoring_records WHERE status IN (?, ?, ?)",
                interrupted_states,
            )
            for row in rows:
                record = _decode_row(row) or {}
                snapshot = self._monitoring_snapshot(record)
                snapshot.update(
                    {
                        "status": "failed",
                        "last_error": "Service restarted before the monitoring session completed",
                        "stopped_at": now,
                        "stream_ready": False,
                    }
                )
                session.execute(
                    "UPDATE monitoring_records SET status = ?, summary_json = ?, finished_at = ? WHERE id = ?",
                    ("failed", canonical_json(snapshot), now, record["id"]),
                )
        return len(rows)

    def list_monitoring_records(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with self.database.transaction() as session:
            if project_id:
                rows = session.all(
                    "SELECT * FROM monitoring_records WHERE project_id = ? ORDER BY created_at DESC",
                    (project_id,),
                )
            else:
                rows = session.all("SELECT * FROM monitoring_records ORDER BY created_at DESC")
        return [self._monitoring_snapshot(_decode_row(row) or {}) for row in rows]

    def get_monitoring_record(self, session_id: str) -> dict[str, Any]:
        with self.database.transaction() as session:
            row = session.one("SELECT * FROM monitoring_records WHERE id = ?", (session_id,))
        if row is None:
            raise ServiceError("session_not_found", "Monitoring session does not exist", 404)
        return self._monitoring_snapshot(_decode_row(row) or {})

    def list_detection_events(self, session_id: str, after: int = 0) -> list[dict[str, Any]]:
        self.get_monitoring_record(session_id)
        with self.database.transaction() as session:
            rows = session.all(
                "SELECT * FROM detection_events WHERE monitoring_record_id = ? AND sequence_number > ? ORDER BY sequence_number",
                (session_id, max(0, after)),
            )
        return [
            {
                "seq": row["sequence_number"],
                "event_id": row["id"],
                "session_id": session_id,
                "kind": row["kind"],
                "emitted_at": row["created_at"],
                "frame": row["frame_number"],
                "payload": json.loads(row["payload_json"] or "{}"),
            }
            for row in rows
        ]

    def system_health(self) -> dict[str, Any]:
        database = self.database.health()
        storage = self.storage.health()
        queue = {"ready": bool(database.get("ready")), "backend": "database-polling"}
        if self._redis is not None:
            try:
                queue = {
                    "ready": bool(database.get("ready") and self._redis.ping()),
                    "backend": "redis+postgresql",
                }
            except Exception as exc:
                queue = {"ready": False, "backend": "redis+postgresql", "error": str(exc)}
        heartbeat = None
        active = {"count": 0}
        if database.get("ready"):
            try:
                with self.database.transaction() as session:
                    heartbeat = session.one(
                        "SELECT * FROM worker_heartbeats ORDER BY heartbeat_at DESC LIMIT 1"
                    )
                    active = session.one("SELECT COUNT(*) AS count FROM active_deployments") or active
            except Exception as exc:
                database = {**database, "status": "error", "ready": False, "error": str(exc)}
        worker = {"ready": False, "status": "not_seen"}
        if heartbeat is not None:
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(heartbeat["heartbeat_at"])).total_seconds()
            worker = {
                "ready": age <= self.settings.worker_stale_seconds,
                "status": heartbeat["status"] if age <= self.settings.worker_stale_seconds else "stale",
                "worker_id": heartbeat["id"],
                "current_run_id": heartbeat["current_run_id"],
                "heartbeat_at": heartbeat["heartbeat_at"],
            }
        try:
            import torch

            gpu = {"available": bool(torch.cuda.is_available()), "count": int(torch.cuda.device_count())}
        except ImportError:
            gpu = {"available": False, "count": 0}
        queue["ready"] = bool(queue.get("ready") and database.get("ready"))
        return {
            "ready": bool(database.get("ready") and storage.get("ready")),
            "database": database,
            "storage": storage,
            "queue": queue,
            "worker": worker,
            "active_model": {"ready": bool(active and active["count"]), "count": active["count"] if active else 0},
            "gpu": gpu,
        }
