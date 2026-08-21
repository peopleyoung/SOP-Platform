from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from threading import RLock
from typing import Any, Iterator, Sequence


SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS projects (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, ontology_version TEXT NOT NULL,
        ontology_json TEXT NOT NULL, active_sop_version_id TEXT,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sop_versions (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, version TEXT NOT NULL,
        definition_json TEXT NOT NULL, sha256 TEXT NOT NULL, created_at TEXT NOT NULL,
        UNIQUE(project_id, version)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS assets (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, original_name TEXT NOT NULL,
        size_bytes INTEGER NOT NULL, content_type TEXT, sha256 TEXT NOT NULL,
        storage_key TEXT NOT NULL UNIQUE, probe_status TEXT NOT NULL,
        probe_json TEXT NOT NULL, created_at TEXT NOT NULL, deleted_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS dataset_versions (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, name TEXT NOT NULL,
        status TEXT NOT NULL, manifest_json TEXT NOT NULL,
        validation_json TEXT NOT NULL, created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL, frozen_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS dataset_files (
        dataset_version_id TEXT NOT NULL, kind TEXT NOT NULL, storage_key TEXT NOT NULL,
        sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL, created_at TEXT NOT NULL,
        PRIMARY KEY(dataset_version_id, kind)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS training_runs (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, dataset_version_id TEXT NOT NULL,
        sop_version_id TEXT NOT NULL, state TEXT NOT NULL, progress REAL NOT NULL,
        config_json TEXT NOT NULL, ontology_json TEXT NOT NULL, seed INTEGER NOT NULL,
        runtime_json TEXT NOT NULL, metrics_json TEXT NOT NULL, artifacts_json TEXT NOT NULL,
        cancellation_requested INTEGER NOT NULL, failure_code TEXT, failure_message TEXT,
        created_at TEXT NOT NULL, queued_at TEXT NOT NULL, started_at TEXT,
        finished_at TEXT, heartbeat_at TEXT, worker_id TEXT, model_version_id TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS training_events (
        id TEXT PRIMARY KEY, run_id TEXT NOT NULL, level TEXT NOT NULL,
        message TEXT NOT NULL, progress REAL, state TEXT, created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS worker_heartbeats (
        id TEXT PRIMARY KEY, status TEXT NOT NULL, current_run_id TEXT,
        runtime_json TEXT NOT NULL, started_at TEXT NOT NULL, heartbeat_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_versions (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, source_run_id TEXT,
        dataset_version_id TEXT, state TEXT NOT NULL, checkpoint_key TEXT NOT NULL,
        checkpoint_sha256 TEXT NOT NULL, label_mapping_json TEXT NOT NULL,
        input_contract_json TEXT NOT NULL, metrics_json TEXT NOT NULL,
        manifest_json TEXT NOT NULL, validation_json TEXT NOT NULL,
        created_at TEXT NOT NULL, validated_at TEXT, archived_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS deployments (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, model_version_id TEXT NOT NULL,
        previous_model_version_id TEXT, target TEXT NOT NULL, status TEXT NOT NULL,
        validation_json TEXT NOT NULL, failure_message TEXT, created_at TEXT NOT NULL,
        activated_at TEXT, rolled_back_at TEXT, rollback_of_id TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS active_deployments (
        project_id TEXT PRIMARY KEY, deployment_id TEXT NOT NULL,
        model_version_id TEXT NOT NULL, previous_model_version_id TEXT,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS monitoring_records (
        id TEXT PRIMARY KEY, project_id TEXT NOT NULL, model_version_id TEXT,
        sop_version_id TEXT NOT NULL, source_kind TEXT NOT NULL,
        source_display TEXT NOT NULL, status TEXT NOT NULL, summary_json TEXT NOT NULL,
        created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS detection_events (
        id TEXT PRIMARY KEY, monitoring_record_id TEXT NOT NULL, sequence_number INTEGER NOT NULL,
        kind TEXT NOT NULL, model_version_id TEXT, sop_version_id TEXT NOT NULL,
        confidence REAL, frame_number INTEGER, time_seconds REAL, latency_ms REAL,
        payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
        UNIQUE(monitoring_record_id, sequence_number)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_entries (
        id TEXT PRIMARY KEY, actor TEXT NOT NULL, action TEXT NOT NULL,
        resource_type TEXT NOT NULL, resource_id TEXT NOT NULL,
        correlation_id TEXT, details_json TEXT NOT NULL, created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_assets_project ON assets(project_id, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_datasets_project ON dataset_versions(project_id, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_runs_state ON training_runs(state, queued_at)",
    "CREATE INDEX IF NOT EXISTS ix_events_run ON training_events(run_id, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_models_project ON model_versions(project_id, created_at)",
    "CREATE INDEX IF NOT EXISTS ix_deployments_project ON deployments(project_id, created_at)",
)


class DatabaseError(RuntimeError):
    pass


class DatabaseSession:
    def __init__(self, connection: Any, dialect: str) -> None:
        self.connection = connection
        self.dialect = dialect

    def _sql(self, statement: str) -> str:
        if self.dialect == "postgresql":
            return statement.replace("?", "%s")
        return statement

    def execute(self, statement: str, parameters: Sequence[Any] = ()) -> Any:
        return self.connection.execute(self._sql(statement), tuple(parameters))

    def one(self, statement: str, parameters: Sequence[Any] = ()) -> dict[str, Any] | None:
        cursor = self.execute(statement, parameters)
        row = cursor.fetchone()
        if row is None:
            return None
        return dict(row)

    def all(self, statement: str, parameters: Sequence[Any] = ()) -> list[dict[str, Any]]:
        cursor = self.execute(statement, parameters)
        return [dict(row) for row in cursor.fetchall()]


class Database:
    """Small DB-API adapter; SQLite is built in and PostgreSQL uses psycopg."""

    def __init__(self, url: str) -> None:
        self.url = url
        self._lock = RLock()
        self._sqlite_connection: sqlite3.Connection | None = None
        if url.startswith("sqlite://"):
            self.dialect = "sqlite"
            raw_path = url.removeprefix("sqlite:///")
            if raw_path == ":memory:":
                path = raw_path
            else:
                path = str(Path(raw_path).expanduser().resolve())
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(path, check_same_thread=False)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 5000")
            if path != ":memory:":
                connection.execute("PRAGMA journal_mode = WAL")
            self._sqlite_connection = connection
        elif url.startswith(("postgres://", "postgresql://")):
            self.dialect = "postgresql"
        else:
            raise ValueError("unsupported database URL")

    def _postgres_connection(self) -> Any:
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise DatabaseError(
                "PostgreSQL requires psycopg; install the service dependency group"
            ) from exc
        return psycopg.connect(self.url, row_factory=dict_row)

    @contextmanager
    def transaction(self) -> Iterator[DatabaseSession]:
        with self._lock:
            connection = self._sqlite_connection or self._postgres_connection()
            try:
                if self.dialect == "sqlite":
                    connection.execute("BEGIN IMMEDIATE")
                yield DatabaseSession(connection, self.dialect)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                if self.dialect == "postgresql":
                    connection.close()

    def initialize(self) -> None:
        with self.transaction() as session:
            for statement in SCHEMA_STATEMENTS:
                session.execute(statement)

    def health(self) -> dict[str, Any]:
        try:
            with self.transaction() as session:
                row = session.one("SELECT 1 AS ok")
            return {"status": "ok", "dialect": self.dialect, "ready": row == {"ok": 1}}
        except Exception as exc:
            return {"status": "error", "dialect": self.dialect, "ready": False, "error": str(exc)}

    def close(self) -> None:
        with self._lock:
            if self._sqlite_connection is not None:
                self._sqlite_connection.close()
                self._sqlite_connection = None
