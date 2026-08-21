from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def sqlite_url(path: Path) -> str:
    return f"sqlite:///{path.resolve()}"


@dataclass(frozen=True)
class PlatformSettings:
    database_url: str
    artifact_root: Path
    redis_url: str | None = None
    storage_backend: str = "filesystem"
    s3_endpoint_url: str | None = None
    s3_bucket: str = "sop-platform"
    s3_access_key: str | None = None
    s3_secret_key: str | None = None
    s3_region: str = "us-east-1"
    worker_poll_seconds: float = 1.0
    worker_stale_seconds: int = 300

    @classmethod
    def local(cls, project_root: str | Path) -> "PlatformSettings":
        root = Path(project_root).resolve()
        return cls(
            database_url=sqlite_url(root / "data" / "platform.db"),
            artifact_root=root / "data" / "artifacts",
        )

    def validate(self) -> None:
        if not self.database_url.startswith(("sqlite://", "postgres://", "postgresql://")):
            raise ValueError("database_url must use sqlite://, postgres://, or postgresql://")
        if self.storage_backend not in {"filesystem", "s3"}:
            raise ValueError("storage_backend must be 'filesystem' or 's3'")
        if self.worker_poll_seconds <= 0 or self.worker_stale_seconds <= 0:
            raise ValueError("worker timing values must be positive")
        if self.storage_backend == "s3" and not self.s3_bucket:
            raise ValueError("s3_bucket must be configured for S3 storage")
        if self.redis_url is not None and not self.redis_url.startswith(("redis://", "rediss://")):
            raise ValueError("redis_url must use redis:// or rediss://")

    def ensure_directories(self) -> None:
        if self.storage_backend == "filesystem":
            self.artifact_root.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite://"):
            value = self.database_url.removeprefix("sqlite:///")
            if value != ":memory:":
                Path(value).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
