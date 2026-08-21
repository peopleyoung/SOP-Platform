from __future__ import annotations

from contextlib import contextmanager
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from typing import BinaryIO, Iterator, Protocol
from uuid import uuid4

from sop_benchmark.platform.config import PlatformSettings


def validate_storage_key(key: str) -> str:
    candidate = PurePosixPath(key)
    if not key or candidate.is_absolute() or ".." in candidate.parts or "." in candidate.parts:
        raise ValueError("storage key must be a normalized relative path")
    return candidate.as_posix()


def safe_filename(name: str) -> str:
    value = Path(name).name.strip().replace(" ", "_")
    filtered = "".join(character for character in value if character.isalnum() or character in "._-")
    return filtered[:120] or "asset.bin"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ObjectStorage(Protocol):
    def put_bytes(self, key: str, data: bytes, *, immutable: bool = True) -> None: ...

    def put_file(self, key: str, source: str | Path, *, immutable: bool = True) -> None: ...

    def read_bytes(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> None: ...

    def local_path(self, key: str) -> Path | None: ...

    @contextmanager
    def materialize(self, key: str) -> Iterator[Path]: ...

    def health(self) -> dict[str, object]: ...


class FileSystemStorage:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        normalized = validate_storage_key(key)
        path = (self.root / normalized).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError("storage key escapes storage root") from exc
        return path

    def put_bytes(self, key: str, data: bytes, *, immutable: bool = True) -> None:
        destination = self._path(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if immutable and destination.exists():
            if destination.read_bytes() == data:
                return
            raise FileExistsError(f"immutable object already exists: {key}")
        partial = destination.with_name(f".{destination.name}.{uuid4().hex}.part")
        partial.write_bytes(data)
        partial.replace(destination)

    def put_file(self, key: str, source: str | Path, *, immutable: bool = True) -> None:
        destination = self._path(key)
        source_path = Path(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if immutable and destination.exists():
            if file_sha256(destination) == file_sha256(source_path):
                return
            raise FileExistsError(f"immutable object already exists: {key}")
        partial = destination.with_name(f".{destination.name}.{uuid4().hex}.part")
        shutil.copyfile(source_path, partial)
        partial.replace(destination)

    def read_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete(self, key: str) -> None:
        try:
            self._path(key).unlink()
        except FileNotFoundError:
            pass

    def local_path(self, key: str) -> Path | None:
        path = self._path(key)
        return path if path.is_file() else None

    @contextmanager
    def materialize(self, key: str) -> Iterator[Path]:
        path = self._path(key)
        if not path.is_file():
            raise FileNotFoundError(key)
        yield path

    def health(self) -> dict[str, object]:
        try:
            probe = self.root / f".health-{uuid4().hex}"
            probe.write_bytes(b"ok")
            probe.unlink()
            return {"status": "ok", "ready": True, "backend": "filesystem"}
        except OSError as exc:
            return {"status": "error", "ready": False, "backend": "filesystem", "error": str(exc)}


class S3Storage:
    def __init__(self, settings: PlatformSettings) -> None:
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("S3 storage requires boto3") from exc
        self.bucket = settings.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
        )

    def put_bytes(self, key: str, data: bytes, *, immutable: bool = True) -> None:
        normalized = validate_storage_key(key)
        if immutable and self.exists(normalized):
            if self.read_bytes(normalized) == data:
                return
            raise FileExistsError(f"immutable object already exists: {key}")
        self.client.upload_fileobj(BytesIO(data), self.bucket, normalized)

    def put_file(self, key: str, source: str | Path, *, immutable: bool = True) -> None:
        normalized = validate_storage_key(key)
        if immutable and self.exists(normalized):
            if hashlib.sha256(self.read_bytes(normalized)).hexdigest() == file_sha256(source):
                return
            raise FileExistsError(f"immutable object already exists: {key}")
        with Path(source).open("rb") as handle:
            self.client.upload_fileobj(handle, self.bucket, normalized)

    def read_bytes(self, key: str) -> bytes:
        output = BytesIO()
        self.client.download_fileobj(self.bucket, validate_storage_key(key), output)
        return output.getvalue()

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=validate_storage_key(key))
            return True
        except ClientError as exc:
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status == 404:
                return False
            raise

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=validate_storage_key(key))

    def local_path(self, key: str) -> Path | None:
        validate_storage_key(key)
        return None

    @contextmanager
    def materialize(self, key: str) -> Iterator[Path]:
        suffix = PurePosixPath(validate_storage_key(key)).suffix
        with tempfile.TemporaryDirectory(prefix="sop-object-") as directory:
            path = Path(directory) / f"object{suffix}"
            with path.open("wb") as handle:
                self.client.download_fileobj(self.bucket, key, handle)
            yield path

    def health(self) -> dict[str, object]:
        try:
            self.client.head_bucket(Bucket=self.bucket)
            return {"status": "ok", "ready": True, "backend": "s3", "bucket": self.bucket}
        except Exception as exc:
            return {
                "status": "error",
                "ready": False,
                "backend": "s3",
                "bucket": self.bucket,
                "error": str(exc),
            }


def create_storage(settings: PlatformSettings) -> ObjectStorage:
    if settings.storage_backend == "s3":
        return S3Storage(settings)
    return FileSystemStorage(settings.artifact_root)
