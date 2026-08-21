# SOP Platform Service

The SOP platform is a modular FastAPI application with a separate durable-job
worker. It keeps the existing realtime demo, uploaded-video, RTSP, WebSocket,
and MJPEG behavior while adding persistent projects, datasets, training runs,
models, deployments, and audit history.

Docker Compose is the supported operator deployment. See
[container-deployment.md](container-deployment.md) for installation, backups,
upgrades, GPU enablement, and rollback. The legacy systemd unit remains useful
for the original monitoring-only service, but it does not provide PostgreSQL,
S3 storage, or an asynchronous training worker.

## Process boundaries

```text
browser -> app:18080 -> PostgreSQL metadata, durable jobs, and event history
                     -> S3-compatible assets and artifacts
                     -> Redis worker wake-up notification
                     -> active realtime inference engine

worker  -> PostgreSQL job claim/state/logs
        -> S3-compatible dataset and model artifacts
        -> existing training and evaluation pipeline
```

Only the `app` process accepts HTTP traffic. The worker imports the same domain
services and state transitions; it does not expose an API or receive Docker
socket access. PostgreSQL is authoritative after process restarts. Redis is not
the source of truth for job status.

## Direct development mode

Direct Python execution can use SQLite and filesystem artifacts for tests and
minimal local development. It is not the recommended durable installation.

```bash
export PYTHONPATH=/workspace/sop_server/src
export PYTHONPYCACHEPREFIX=/workspace/sop_server/.cache/service-pycache
export TORCH_HOME=/workspace/sop_server/.cache/torch
export SOP_DATABASE_URL=sqlite:////workspace/sop_server/data/platform.db
export SOP_STORAGE_BACKEND=filesystem
export SOP_ARTIFACT_ROOT=/workspace/sop_server/data/artifacts

.venv-service/bin/python -m sop_benchmark serve \
  --config configs/smoke.json \
  --checkpoint runs/smoke/checkpoint.pt \
  --sop configs/sop_example.json \
  --host 127.0.0.1 \
  --port 18080 \
  --project-root /workspace/sop_server \
  --upload-dir data/uploads
```

Start the worker in a second terminal with the same environment:

```bash
.venv-service/bin/python -m sop_benchmark worker
```

The worker claims the durable database queue. Redis can wake an idle worker
through `SOP_REDIS_URL`; database polling remains the fallback and recovery
path. `SOP_WORKER_POLL_SECONDS` controls idle waits and
`SOP_WORKER_STALE_SECONDS` controls interrupted-run recovery.

## Service contracts

The primary platform resources are versioned below `/api/v1`:

```text
/api/v1/projects
/api/v1/projects/{project_id}/sops
/api/v1/assets
/api/v1/datasets
/api/v1/datasets/{dataset_id}/annotations
/api/v1/datasets/{dataset_id}/validate
/api/v1/datasets/{dataset_id}/freeze
/api/v1/training-runs
/api/v1/training-runs/{run_id}/events
/api/v1/training-runs/{run_id}/cancel
/api/v1/models
/api/v1/models/{model_id}/validate
/api/v1/deployments
/api/v1/projects/{project_id}/deployment
/api/v1/deployments/{deployment_id}/rollback
```

List responses use `{"items": [...], "count": N}`. Errors use
`{"error":{"code","message","details"}}`. IDs are opaque; clients must not
derive storage paths from IDs or uploaded filenames. Timestamps at the API
boundary are UTC ISO-8601 values.

The existing monitoring routes remain available:

```text
POST /api/v1/uploads
POST /api/v1/sessions
POST /api/v1/sessions/{id}/start
GET  /api/v1/sessions/{id}
GET  /api/v1/sessions/{id}/events
WS   /api/v1/sessions/{id}/events/ws
GET  /api/v1/sessions/{id}/stream.mjpg
POST /api/v1/sessions/{id}/stop
DELETE /api/v1/sessions/{id}
```

New monitoring sessions snapshot the active project model and SOP version.
Deploying or rolling back a model affects only sessions created afterward.

## Health

- `GET /health` is the lightweight liveness endpoint used by the container.
- `GET /api/v1/system` preserves existing service/model metadata.
- `GET /api/v1/system/health` reports database, storage, worker, active model,
  and GPU readiness for operators.

A component can be degraded while the HTTP process remains live. Treat the
detailed endpoint as the readiness source during startup and upgrades.

## Data and artifact rules

- PostgreSQL owns resource metadata, state transitions, audit entries, and job
  recovery.
- Uploaded bytes and immutable run/model artifacts live in S3-compatible
  storage. Database records contain generated object keys, never client paths.
- Normalized dataset imports consist of `sequences.jsonl`, `actions.jsonl`, and
  `errors.jsonl`. Validation is required before freeze.
- Frozen datasets, successful run artifacts, and registered model versions are
  immutable. Create a new version to make a change.
- A successful run stores its resolved configuration, ontology, seed, runtime
  metadata, checkpoint, manifest, metrics, and evaluation report.
- A model is deployable only after checkpoint, label, input, and warmup gates
  pass.

## Security boundary

Upload types and sizes are allowlisted. Files receive generated storage keys
and a SHA-256 digest. RTSP credentials stay in runtime-only source state and
are redacted from API and audit responses. The service has no reason to mount a
Docker socket, and public deployment inputs cannot select container commands or
host paths.

The bundled service does not provide TLS or public identity management. Bind it
to localhost or a trusted LAN, or place an authenticated TLS reverse proxy in
front of the single application port.

## Legacy systemd unit

`deploy/sop-monitor.service` and `deploy/sop-monitor.env.example` still launch
the original single monitoring process for constrained development hosts. It
keeps upload bytes on disk but does not satisfy the platform persistence,
training-worker, object-storage, or deployment acceptance criteria. Do not run
it concurrently with Compose on the same port.
