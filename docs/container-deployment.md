# Local Docker Compose Deployment

Docker Compose is the supported deployment path for the integrated SOP
platform. It runs the platform on one host. The browser, REST API,
WebSocket feed, and MJPEG streams share one published endpoint. PostgreSQL,
Redis, MinIO, and training workers remain on the private Compose network and do
not publish host ports.

## Prerequisites

- Docker Engine 26 or a compatible recent release
- Docker Compose v2 with health-condition support
- At least 10 GB of free disk space for the CPU image and initial artifacts
- The bundled `runs/smoke/checkpoint.pt` file for the default demo model
- NVIDIA Container Toolkit only when the optional GPU profile is used

The default CPU image is approximately 1.3 GB. Leave additional space for
uploaded videos, model artifacts, and PostgreSQL/MinIO data. Docker Compose
does not require a remote host or a systemd unit.

The default image uses CPU PyTorch. The smoke checkpoint validates the system
workflow; it is not a production-accuracy model.

## Configure

Create a private environment file outside version control from
`deploy/compose.env.example`. At minimum, replace all example passwords. The
database password is embedded into the internal database URL, so avoid URL
reserved characters unless they are percent-encoded.

```bash
cp deploy/compose.env.example deploy/compose.env
chmod 600 deploy/compose.env
```

For the configured host (`172.16.66.249`), keep these values unless another
trusted port is required:

```dotenv
SOP_BIND_ADDRESS=0.0.0.0
SOP_LOCAL_PORT=18081
```

Use `SOP_BIND_ADDRESS=127.0.0.1` when the console must be host-local only.
Changing only `SOP_LOCAL_PORT` changes the browser/API port; it does not expose
PostgreSQL, Redis, or MinIO.

`deploy/compose.env` is ignored by the repository. The example pins both the
MinIO server and one-shot initializer to the same tested release. Change those
tags only as part of a backed-up, verified upgrade.

The MVP does not terminate TLS or provide public account registration, so do
not expose it directly to an untrusted network.

## Start and verify

Run all lifecycle commands with the same environment file:

```bash
docker compose --env-file deploy/compose.env config --quiet
docker compose --env-file deploy/compose.env up -d --build
docker compose --env-file deploy/compose.env ps
curl --fail http://127.0.0.1:18081/health
curl --fail http://127.0.0.1:18081/api/v1/system/health
```

The configuration check catches malformed environment values before anything
starts. The one-shot `object-store-init` container is expected to exit with
status 0 after creating the bucket; `app` and `worker` must become `healthy`.

Open `http://172.16.66.249:18081/` from the trusted LAN. OpenAPI is available
at `http://172.16.66.249:18081/docs`.

`/health` is the container liveness contract. The detailed system endpoint
reports database, artifact storage, worker heartbeat, active model, and GPU
readiness. A liveness response can therefore succeed while one detailed
component is degraded.

## Runtime layout

| Service | Responsibility | Host port |
| --- | --- | --- |
| `app` | Console, API, monitoring, deployment | `${SOP_LOCAL_PORT:-18081}` |
| `worker` | CPU dataset, training, evaluation, and model tasks | None |
| `worker-gpu` | Optional NVIDIA training worker | None |
| `postgres` | Authoritative metadata, state machines, audit, durable job queue | None |
| `redis` | Training-worker wake-up transport; PostgreSQL remains authoritative | None |
| `object-store` | S3-compatible immutable assets and artifacts | None |
| `object-store-init` | Idempotent bucket creation, then exits | None |

The `app` and workers run as UID/GID `10001`, with a read-only root filesystem,
all Linux capabilities dropped, and `no-new-privileges`. They do not mount the
Docker socket. The application uses a non-admin MinIO access key; root MinIO
credentials are confined to the object-store and one-shot bucket initializer.

Persistent named volumes are intentionally stable across Compose recreation:

| Volume | Contents | Backup priority |
| --- | --- | --- |
| `sop-postgres-data` | Projects, datasets, runs, models, deployments, audit | Required |
| `sop-object-data` | Uploaded assets and immutable run/model artifacts | Required |
| `sop-monitor-uploads` | Legacy uploads pending migration | Required until migrated |
| `sop-redis-data` | Recoverable transient delivery state | Optional |
| `sop-artifact-staging` | Artifact staging and filesystem fallback | Required when used |
| `sop-worker-data` | Recoverable run workspaces | Optional after runs finish |
| `sop-torch-cache` | Downloaded model cache | Optional |

Do not run `docker compose down --volumes` during a normal stop, upgrade, or
rollback.

## Operator workflow

Use the browser navigation for the normal lifecycle:

1. Select a project and import videos plus normalized `sequences.jsonl`,
   `actions.jsonl`, and `errors.jsonl` annotations in Data.
2. Validate the dataset. Resolve validation failures, then freeze the version.
   A frozen version cannot be mutated.
3. Submit a run in Training and follow its durable event log. Only successful
   runs register candidate models.
4. Review model metrics, input contract, labels, and artifact digest in Models,
   then run validation.
5. Deploy a validated model in Deployments. Activation performs checkpoint and
   warmup gates before changing the active model.
6. Start new demo, upload, or RTSP sessions in Live Detection. Existing
   sessions retain their original model and SOP snapshots.

Use the deployment Rollback action to reactivate the immediately preceding
healthy model. A failed candidate activation leaves the current production
model active.

## Logs and routine operations

```bash
docker compose --env-file deploy/compose.env logs -f app worker
docker compose --env-file deploy/compose.env restart app
docker compose --env-file deploy/compose.env restart worker
docker compose --env-file deploy/compose.env down
```

Restarting `app` does not remove asset or job records. A worker interrupted
during a run is reconciled from PostgreSQL after the configured stale interval.
Do not delete a run workspace while its state is queued, preparing, running, or
evaluating.

To update only application code while retaining data, tag the current image as
a rollback point, then build and recreate only `app` and `worker`:

```bash
SOP_ROLLBACK_IMAGE="sop-platform:rollback-$(date -u +%Y%m%dT%H%M%SZ)"
docker image tag sop-platform:local "$SOP_ROLLBACK_IMAGE"
printf 'Rollback image: %s\n' "$SOP_ROLLBACK_IMAGE"
docker compose --env-file deploy/compose.env build app
docker compose --env-file deploy/compose.env up -d --no-deps --force-recreate app worker
docker compose --env-file deploy/compose.env ps
curl --fail http://127.0.0.1:18081/api/v1/system/health
```

Record the printed rollback tag in the change record and keep it until the
upgrade has passed acceptance. Do not add `--volumes`. The named PostgreSQL,
MinIO, upload, Redis, and worker volumes are the persistence boundary.

## GPU worker

Confirm the host driver and NVIDIA Container Toolkit can expose a GPU to Docker
before enabling the profile. Match `SOP_GPU_TORCH_INDEX_URL` to the installed
driver. Stop the CPU worker if all jobs should be claimed by the GPU worker:

```bash
docker compose --env-file deploy/compose.env stop worker
docker compose --env-file deploy/compose.env --profile gpu up -d --build worker-gpu
docker compose --env-file deploy/compose.env --profile gpu ps
```

The GPU health check requires `torch.cuda.is_available()` to succeed. To return
to CPU processing:

```bash
docker compose --env-file deploy/compose.env --profile gpu stop worker-gpu
docker compose --env-file deploy/compose.env up -d worker
```

Training configurations requesting CUDA must not silently fall back to CPU.

## Backup

Back up PostgreSQL and object data together. Pause API and worker writes first;
the infrastructure containers can remain running:

```bash
mkdir -p backups/current
docker compose --env-file deploy/compose.env --profile gpu stop app worker worker-gpu
docker compose --env-file deploy/compose.env exec -T postgres \
  pg_dump -U sop -d sop --format=custom > backups/current/postgres.dump
docker run --rm \
  --volume sop-object-data:/source:ro \
  --volume "$PWD/backups/current:/backup" \
  alpine:3.20 tar -czf /backup/object-store.tgz -C /source .
docker run --rm \
  --volume sop-monitor-uploads:/source:ro \
  --volume "$PWD/backups/current:/backup" \
  alpine:3.20 tar -czf /backup/legacy-uploads.tgz -C /source .
docker compose --env-file deploy/compose.env up -d app worker
```

Replace `sop` in the dump command when `SOP_POSTGRES_USER` or
`SOP_POSTGRES_DB` was changed. Also retain the exact private environment file,
Compose file, application image tag or digest, and config files. Test restores
on a separate host before relying on a backup.

Restoration overwrites application state. Perform it only against an empty or
explicitly disposable replacement stack: restore the volume archives before
starting MinIO, then use `pg_restore` against the replacement database. Never
test restore procedures against the active volumes.

## Upgrade and container rollback

1. Record `docker compose images` and the image values in the private env file,
   then tag the current application image as a rollback point.
2. Take a backup and confirm there are no active training or deployment jobs.
3. Pull pinned infrastructure images and build the new application image.
4. Recreate services without deleting volumes.
5. Verify detailed readiness, the active model, a demo session, and worker
   heartbeat.

```bash
SOP_ROLLBACK_IMAGE="sop-platform:rollback-$(date -u +%Y%m%dT%H%M%SZ)"
docker image tag sop-platform:local "$SOP_ROLLBACK_IMAGE"
printf 'Rollback image: %s\n' "$SOP_ROLLBACK_IMAGE"
docker compose --env-file deploy/compose.env pull postgres redis object-store object-store-init
docker compose --env-file deploy/compose.env build app
docker compose --env-file deploy/compose.env up -d --remove-orphans
docker compose --env-file deploy/compose.env ps
curl --fail http://127.0.0.1:18081/api/v1/system/health
```

For an application container rollback, set `SOP_ROLLBACK_IMAGE` to the recorded
tag if this is a new shell, then recreate `app` and `worker` without building:

```bash
SOP_ROLLBACK_IMAGE=sop-platform:rollback-YYYYMMDDTHHMMSSZ
SOP_APP_IMAGE="$SOP_ROLLBACK_IMAGE" \
  docker compose --env-file deploy/compose.env up -d --no-build --no-deps \
  --force-recreate app worker
docker compose --env-file deploy/compose.env ps
curl --fail http://127.0.0.1:18081/api/v1/system/health
```

Restore the previously recorded infrastructure tags as well if they were
upgraded. Database changes for this release are additive, but retain the backup
until the rolled-back service and a new monitoring session have both been
verified. Model rollback is separate and should use the Deployments view
instead of replacing files or images. After acceptance, remove an obsolete
rollback tag with `docker image rm "$SOP_ROLLBACK_IMAGE"`.

## Scoped cleanup

Inspect resource ownership before deleting anything:

```bash
docker compose --env-file deploy/compose.env ps -a
docker volume ls --filter name=sop-
docker system df
```

The following is a safe, project-scoped cleanup sequence. First confirm that
the target has no containers:

```bash
docker ps -a --filter ancestor=sop-monitoring:local
docker ps -a --filter ancestor=sop-platform:local
```

An old `sop-monitoring:local` image can be removed once the first command is
empty:

```bash
docker image rm sop-monitoring:local
```

Historical untagged images must be removed by verified image ID, and only when
their labels identify this Compose project
(`com.docker.compose.project=sop-platform`) and no container references them.
Do not remove untagged images from other Compose projects.

```bash
IMAGE_ID=sha256:REPLACE_WITH_VERIFIED_IMAGE_ID
docker image inspect "$IMAGE_ID" --format \
  '{{ index .Config.Labels "com.docker.compose.project" }}'
docker ps -a --filter "ancestor=$IMAGE_ID"
docker image rm "$IMAGE_ID"
```

BuildKit cache is a separate ownership boundary. Inspect an exact cache node;
delete it only when its description belongs to an obsolete SOP build and it is
reported as `Shared: false`:

```bash
CACHE_ID=REPLACE_WITH_VERIFIED_CACHE_ID
docker buildx du --filter "id=$CACHE_ID" --verbose
docker buildx prune --force --filter "id=$CACHE_ID"
```

Task/test caches in the repository are safe to remove when no test is running:

```bash
find .cache -mindepth 1 -delete
find tests/.runtime -mindepth 1 -delete 2>/dev/null || true
```

The following are data operations, not cache cleanup, and require a backup and
explicit confirmation: `docker volume rm sop-postgres-data`,
`docker volume rm sop-object-data`, `docker volume rm sop-monitor-uploads`, or
`docker compose down --volumes`.

For build-cache isolation, create a project-specific builder, build through it,
then remove only that builder:

```bash
docker buildx create --name sop-platform-builder --driver docker-container
docker buildx build --builder sop-platform-builder --load \
  --tag sop-platform:local .
docker buildx rm sop-platform-builder
```

Removing `sop-torch-cache` is safe only while both workers are stopped; it
causes model dependencies to be downloaded again. Remove `sop-worker-data`
only after all runs are terminal and their artifacts are present in the object
store. Never use `docker system prune`, `docker volume prune`, or
`docker compose down --volumes` as routine cleanup on this host.

## Troubleshooting

- `object-store-init` should exit with code 0. A nonzero exit prevents the app
  and workers from starting; inspect its logs and credentials.
- If `app` is live but not ready, inspect `/api/v1/system/health` before
  restarting dependencies.
- If a worker is running but its heartbeat is stale, inspect worker logs and
  allow the stale-job reconciliation interval to pass before retrying the run.
- If port 18081 is already used, change `SOP_LOCAL_PORT`; do not publish
  PostgreSQL, Redis, or MinIO as a workaround.
- If GPU health fails, verify driver/toolkit access and the CUDA wheel index.
