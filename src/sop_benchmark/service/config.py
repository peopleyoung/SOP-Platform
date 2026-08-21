from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class ServiceConfigurationError(ValueError):
    pass


def _resolve_project_path(project_root: Path, value: str | Path, name: str) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(project_root)
    except ValueError as exc:
        raise ServiceConfigurationError(f"{name} must be below project_root") from exc
    return resolved


@dataclass(frozen=True)
class ServiceSettings:
    project_root: Path
    config_path: Path
    checkpoint_path: Path
    sop_path: Path
    upload_dir: Path
    database_url: str | None = None
    redis_url: str | None = None
    artifact_dir: Path | None = None
    storage_backend: str = "filesystem"
    s3_endpoint_url: str | None = None
    s3_bucket: str = "sop-platform"
    s3_access_key: str | None = None
    s3_secret_key: str | None = None
    s3_region: str = "us-east-1"
    worker_poll_seconds: float = 1.0
    worker_stale_seconds: int = 300
    host: str = "0.0.0.0"
    port: int = 18080
    max_upload_bytes: int = 2 * 1024 * 1024 * 1024
    max_sessions: int = 4
    event_history: int = 500
    decision_interval: int = 3
    stabilization_count: int = 2
    demo_fps: float = 10.0

    @classmethod
    def from_values(
        cls,
        *,
        project_root: str | Path,
        config_path: str | Path,
        checkpoint_path: str | Path,
        sop_path: str | Path,
        upload_dir: str | Path,
        **values: Any,
    ) -> "ServiceSettings":
        root = Path(project_root).resolve()
        if not root.is_dir():
            raise ServiceConfigurationError(f"project_root does not exist: {root}")
        artifact_dir = values.pop("artifact_dir", None)
        settings = cls(
            project_root=root,
            config_path=_resolve_project_path(root, config_path, "config_path"),
            checkpoint_path=_resolve_project_path(root, checkpoint_path, "checkpoint_path"),
            sop_path=_resolve_project_path(root, sop_path, "sop_path"),
            upload_dir=_resolve_project_path(root, upload_dir, "upload_dir"),
            artifact_dir=(
                None
                if artifact_dir is None
                else _resolve_project_path(root, artifact_dir, "artifact_dir")
            ),
            **values,
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        for name in ("config_path", "checkpoint_path", "sop_path"):
            path = getattr(self, name)
            if not path.is_file():
                raise ServiceConfigurationError(f"{name} does not exist: {path}")
        if not self.host:
            raise ServiceConfigurationError("host must be non-empty")
        if not 1 <= self.port <= 65535:
            raise ServiceConfigurationError("port must be between 1 and 65535")
        if self.max_upload_bytes <= 0:
            raise ServiceConfigurationError("max_upload_bytes must be positive")
        if self.max_sessions <= 0 or self.event_history <= 0:
            raise ServiceConfigurationError("session and history limits must be positive")
        if self.decision_interval <= 0 or self.stabilization_count <= 0:
            raise ServiceConfigurationError("inference cadence values must be positive")
        if self.demo_fps <= 0:
            raise ServiceConfigurationError("demo_fps must be positive")
        if self.database_url is not None and not self.database_url.startswith(
            ("sqlite://", "postgres://", "postgresql://")
        ):
            raise ServiceConfigurationError("database_url has an unsupported scheme")
        if self.redis_url is not None and not self.redis_url.startswith(("redis://", "rediss://")):
            raise ServiceConfigurationError("redis_url has an unsupported scheme")
        if self.storage_backend not in {"filesystem", "s3"}:
            raise ServiceConfigurationError("storage_backend must be filesystem or s3")
        if self.worker_poll_seconds <= 0 or self.worker_stale_seconds <= 0:
            raise ServiceConfigurationError("worker timing values must be positive")

    def ensure_runtime_directories(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        if self.storage_backend == "filesystem":
            (self.artifact_dir or self.upload_dir.parent / "artifacts").mkdir(
                parents=True, exist_ok=True
            )

    def platform_settings(self):
        from sop_benchmark.platform.config import PlatformSettings, sqlite_url

        return PlatformSettings(
            database_url=self.database_url or sqlite_url(self.upload_dir.parent / "platform.db"),
            artifact_root=(self.artifact_dir or self.upload_dir.parent / "artifacts").resolve(),
            redis_url=self.redis_url,
            storage_backend=self.storage_backend,
            s3_endpoint_url=self.s3_endpoint_url,
            s3_bucket=self.s3_bucket,
            s3_access_key=self.s3_access_key,
            s3_secret_key=self.s3_secret_key,
            s3_region=self.s3_region,
            worker_poll_seconds=self.worker_poll_seconds,
            worker_stale_seconds=self.worker_stale_seconds,
        )

    def public_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for key in (
            "project_root",
            "config_path",
            "checkpoint_path",
            "sop_path",
            "upload_dir",
            "artifact_dir",
        ):
            value[key] = None if value[key] is None else str(value[key])
        value["database_url"] = None if self.database_url is None else self.database_url.split("@")[-1]
        value["redis_url"] = None if self.redis_url is None else self.redis_url.split("@")[-1]
        value["s3_access_key"] = None
        value["s3_secret_key"] = None
        return value
