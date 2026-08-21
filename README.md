# SOP Benchmark

This repository provides a public-data benchmark and a trainable baseline for
fixed-camera, online SOP monitoring. It normalizes incompatible public action
annotations, trains a causal multi-task video model, evaluates explicit error
types, and keeps procedure-conformance rules inspectable.

## Included capabilities

- Versioned catalog for IKEA ASM, Assembly101, HA-ViD, MECCANO, and IndustReal.
- Fourteen normalized action families and seven error/recovery types.
- IKEA ASM SQLite/index-file conversion.
- Assembly101 mistake CSV conversion and full-directory annotation audit.
- Causal OpenCV video clip loading with no future-frame access.
- Tiny 3D CNN smoke model and torchvision R3D-18 baseline.
- Separate action and visual-error heads with masked missing error labels.
- Explicit SOP checks for wrong order, omitted steps, and repeated actions.
- Classification, edit, segmental F1, error, delay, false-alarm, and latency reports.

## Docker deployment (recommended for the local service)

Docker Compose is the supported deployment path for the integrated platform.
It starts the API/web console, PostgreSQL, Redis, MinIO, and training worker as
one stack. Only the API port is published to the host; infrastructure services
remain on the private Compose network.

On the configured host, open:

- Console: `http://172.16.66.249:18081/`
- REST/OpenAPI: `http://172.16.66.249:18081/docs`
- Readiness: `http://172.16.66.249:18081/api/v1/system/health`

The complete installation, upgrade, backup, rollback, GPU, troubleshooting,
and scoped cleanup procedure is in
[docs/container-deployment.md](docs/container-deployment.md).

## Development and benchmark environment

The remote workspace is used for public-data benchmark, training, tests, and
visualization checks. It is not required for the local Docker service. Runtime
commands for that work should be executed on the mapped remote workspace
described in [docs/remote-development.md](docs/remote-development.md). The
examples below assume the shell is already connected and located at
`/workspace/sop_server`.

```bash
export PYTHONPATH=/workspace/sop_server/src
export PYTHONPYCACHEPREFIX=/workspace/sop_server/.cache/pycache
export TORCH_HOME=/workspace/sop_server/.cache/torch
```

## Verify the runnable smoke path

```bash
python3 -m sop_benchmark preflight --device cpu --project-root /workspace/sop_server
python3 -m pytest -q
python3 -m sop_benchmark validate --data tests/fixtures/normalized
python3 -m sop_benchmark train --config configs/smoke.json
python3 -m sop_benchmark predict --config configs/smoke.json \
  --checkpoint runs/smoke/checkpoint.pt
python3 -m sop_benchmark evaluate --config configs/smoke.json \
  --data tests/fixtures/normalized
```

The report is written to `reports/smoke/index.html`. Smoke accuracy is not a
benchmark result: it uses three synthetic clips and one epoch only to verify
the complete data, model, checkpoint, prediction, and report path.

## Run the integrated platform

The local platform combines project and SOP management, persistent data
ingestion, immutable datasets, asynchronous training, a model registry,
deployment/rollback, and the existing demo/upload/RTSP monitoring workflows.
The web console, REST/OpenAPI, WebSocket events, and MJPEG preview use one
public endpoint; PostgreSQL, Redis, MinIO, and workers remain internal.

Create a private environment file and replace the example passwords before
starting the stack. Do this on the Docker host:

```bash
cp deploy/compose.env.example deploy/compose.env
chmod 600 deploy/compose.env
docker compose --env-file deploy/compose.env config --quiet
docker compose --env-file deploy/compose.env up -d --build
docker compose --env-file deploy/compose.env ps
curl --fail http://127.0.0.1:18081/api/v1/system/health
```

Open `http://172.16.66.249:18081/`; OpenAPI is at
`http://172.16.66.249:18081/docs`. Docker publishes the port on all host
interfaces so other machines on the trusted LAN can reach the operator page.
See [docs/container-deployment.md](docs/container-deployment.md) for volumes,
GPU workers, backups, upgrades, model rollback, logs, and scoped cleanup.

The equivalent direct Python command is:

```bash
.venv-service/bin/python -m sop_benchmark serve \
  --config configs/smoke.json \
  --checkpoint runs/smoke/checkpoint.pt \
  --sop configs/sop_example.json \
  --host 0.0.0.0 --port 18080
```

See [docs/system-service.md](docs/system-service.md) for process boundaries,
API contracts, direct development mode, health semantics, and the legacy
systemd limitation. The smoke model is displayed as demo quality and must not
be used as evidence of production accuracy.

## Inspect public data sources

```bash
python3 -m sop_benchmark catalog
python3 -m sop_benchmark audit-assembly101 \
  --annotations data/raw/assembly101-mistake-detection/annots \
  --output reports/assembly101-audit.json
```

The audited public Assembly101 mistake annotations contain 328 CSV files and
3,964 segments. The converter preserves spelling repairs and the one-frame
repair for a zero-duration correction in source metadata.

## Convert annotations

IKEA ASM uses the official SQLite database and indexing files:

```bash
python3 -m sop_benchmark convert-ikea \
  --dataset-root data/raw/ikea_asm \
  --output data/processed/ikea_asm \
  --camera dev3
```

Assembly101 mistake annotations are synchronized across views. Convert a
selected fixed RGB view by supplying its real video path and frame count:

```bash
python3 -m sop_benchmark convert-assembly101 \
  --input data/raw/assembly101-mistake-detection/annots/SEQUENCE.csv \
  --output data/processed/assembly101 \
  --sequence-id SEQUENCE \
  --view-id C10404 \
  --split train \
  --video-path data/raw/assembly101/SEQUENCE/C10404_rgb.mp4 \
  --frame-count 30000
```

For a complete training split, create a JSON manifest matching
`tests/fixtures/assembly101/views.json` and batch-convert every fixed view:

```bash
python3 -m sop_benchmark convert-assembly101-batch \
  --annotations data/raw/assembly101-mistake-detection/annots \
  --view-manifest data/manifests/assembly101-fixed-views.json \
  --output data/processed/assembly101
```

Validate every converted directory before training:

```bash
python3 -m sop_benchmark validate --data data/processed/ikea_asm
```

## Train the public baselines

After CUDA preflight succeeds and annotations/videos are available:

```bash
python3 -m sop_benchmark preflight --device cuda --project-root /workspace/sop_server
python3 -m sop_benchmark train --config configs/ikea_r3d18.json
python3 -m sop_benchmark train --config configs/assembly101_r3d18.json
```

The default remote environment currently fails CUDA/NVML initialization. The
commands intentionally refuse to fall back to CPU when `device` is `cuda`.
Full R3D-18 training must wait until the remote GPU device/driver exposure is
fixed; CPU smoke training remains available.

## Data and license boundary

Raw videos, converted data, checkpoints, reports, and caches are ignored. The
repository does not redistribute third-party datasets. Assembly101 is
CC BY-NC 4.0 and is not suitable for commercial training without separate
permission. Review every provider's current terms before product use.
