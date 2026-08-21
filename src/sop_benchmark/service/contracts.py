from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field, model_validator


SourceKind = Literal["demo", "upload", "rtsp"]


class SourceRequest(BaseModel):
    kind: SourceKind
    upload_id: str | None = None
    url: str | None = None

    @model_validator(mode="after")
    def validate_variant(self) -> "SourceRequest":
        if self.kind == "demo" and (self.upload_id or self.url):
            raise ValueError("demo source does not accept upload_id or url")
        if self.kind == "upload" and (not self.upload_id or self.url):
            raise ValueError("upload source requires only upload_id")
        if self.kind == "rtsp":
            if not self.url or self.upload_id:
                raise ValueError("rtsp source requires only url")
            parsed = urlsplit(self.url)
            if parsed.scheme.lower() not in {"rtsp", "rtsps"} or not parsed.hostname:
                raise ValueError("rtsp url must use rtsp:// or rtsps:// and include a host")
        return self


class SessionCreateRequest(BaseModel):
    name: str = Field(default="Monitoring session", min_length=1, max_length=80)
    source: SourceRequest
    project_id: str | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def redact_rtsp_url(url: str) -> str:
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    if parsed.username is not None:
        netloc = f"***:***@{netloc}"
    return urlunsplit((parsed.scheme, netloc, "", "", ""))


@dataclass(frozen=True)
class ServiceEvent:
    seq: int
    event_id: str
    session_id: str
    kind: str
    emitted_at: str
    frame: int | None
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ServiceError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        *,
        details: Any | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details is not None:
            error["details"] = self.details
        return {"error": error}
