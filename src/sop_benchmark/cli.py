from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

from sop_benchmark.catalog import load_catalog
from sop_benchmark.preflight import collect_preflight
from sop_benchmark.validation import validate_directory


def _print_json(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True))


def _add_platform_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--database-url", default=os.getenv("SOP_DATABASE_URL"))
    parser.add_argument("--redis-url", default=os.getenv("SOP_REDIS_URL"))
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path(os.getenv("SOP_ARTIFACT_ROOT", "data/artifacts")),
    )
    parser.add_argument(
        "--storage-backend",
        choices=("filesystem", "s3"),
        default=os.getenv("SOP_STORAGE_BACKEND", "filesystem"),
    )
    parser.add_argument("--s3-endpoint-url", default=os.getenv("SOP_S3_ENDPOINT_URL"))
    parser.add_argument("--s3-bucket", default=os.getenv("SOP_S3_BUCKET", "sop-platform"))
    parser.add_argument("--s3-access-key", default=os.getenv("SOP_S3_ACCESS_KEY"))
    parser.add_argument("--s3-secret-key", default=os.getenv("SOP_S3_SECRET_KEY"))
    parser.add_argument("--s3-region", default=os.getenv("SOP_S3_REGION", "us-east-1"))
    parser.add_argument(
        "--worker-poll-seconds",
        type=float,
        default=float(os.getenv("SOP_WORKER_POLL_SECONDS", "1.0")),
    )
    parser.add_argument(
        "--worker-stale-seconds",
        type=int,
        default=int(os.getenv("SOP_WORKER_STALE_SECONDS", "300")),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sop-benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("catalog", help="show the versioned public dataset catalog")

    preflight = subparsers.add_parser("preflight", help="check runtime and accelerator readiness")
    preflight.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    preflight.add_argument("--project-root", type=Path, default=Path.cwd())

    validate = subparsers.add_parser("validate", help="validate normalized benchmark JSONL")
    validate.add_argument("--data", type=Path, required=True)

    train = subparsers.add_parser("train", help="run a deterministic baseline training job")
    train.add_argument("--config", type=Path, required=True)

    predict = subparsers.add_parser("predict", help="run checkpoint metadata/prediction smoke check")
    predict.add_argument("--config", type=Path, required=True)
    predict.add_argument("--checkpoint", type=Path, required=True)

    evaluate = subparsers.add_parser("evaluate", help="evaluate small normalized prediction fixtures")
    evaluate.add_argument("--config", type=Path, required=True)
    evaluate.add_argument("--data", type=Path)

    ikea = subparsers.add_parser("convert-ikea", help="convert official IKEA ASM SQLite annotations")
    ikea.add_argument("--dataset-root", type=Path, required=True)
    ikea.add_argument("--output", type=Path, required=True)
    ikea.add_argument("--camera", default="dev3")

    assembly = subparsers.add_parser(
        "convert-assembly101", help="convert one public Assembly101 mistake CSV"
    )
    assembly.add_argument("--input", type=Path, required=True)
    assembly.add_argument("--output", type=Path, required=True)
    assembly.add_argument("--sequence-id")
    assembly.add_argument("--view-id", required=True)
    assembly.add_argument("--split", choices=("train", "validation", "test"), required=True)
    assembly.add_argument("--video-path", required=True)
    assembly.add_argument("--fps", type=float, default=30.0)
    assembly.add_argument("--frame-count", type=int)

    audit_assembly = subparsers.add_parser(
        "audit-assembly101", help="audit every public Assembly101 mistake CSV row"
    )
    audit_assembly.add_argument("--annotations", type=Path, required=True)
    audit_assembly.add_argument("--output", type=Path)

    batch_assembly = subparsers.add_parser(
        "convert-assembly101-batch", help="convert fixed views listed in a JSON manifest"
    )
    batch_assembly.add_argument("--annotations", type=Path, required=True)
    batch_assembly.add_argument("--view-manifest", type=Path, required=True)
    batch_assembly.add_argument("--output", type=Path, required=True)

    serve = subparsers.add_parser("serve", help="run the SOP monitoring web service")
    serve.add_argument("--config", type=Path, required=True)
    serve.add_argument("--checkpoint", type=Path, required=True)
    serve.add_argument("--sop", type=Path, required=True)
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=18080)
    serve.add_argument("--project-root", type=Path, default=Path.cwd())
    serve.add_argument("--upload-dir", type=Path, default=Path("data/uploads"))
    serve.add_argument("--max-upload-mb", type=int, default=2048)
    serve.add_argument("--max-sessions", type=int, default=4)
    _add_platform_arguments(serve)

    worker = subparsers.add_parser("worker", help="run the durable platform training worker")
    worker.add_argument("--project-root", type=Path, default=Path.cwd())
    worker.add_argument("--once", action="store_true")
    _add_platform_arguments(worker)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "catalog":
        _print_json(load_catalog())
        return 0
    if args.command == "preflight":
        result, ok = collect_preflight(args.project_root, args.device)
        _print_json(result)
        return 0 if ok else 2
    if args.command == "validate":
        issues = validate_directory(args.data)
        _print_json({"ok": not issues, "issues": [issue.to_dict() for issue in issues]})
        return 0 if not issues else 1
    if args.command == "train":
        from sop_benchmark.train import run_training

        config = json.loads(args.config.read_text(encoding="utf-8"))
        _print_json(run_training(config))
        return 0
    if args.command == "predict":
        from sop_benchmark.predict import run_prediction

        config = json.loads(args.config.read_text(encoding="utf-8"))
        _print_json(run_prediction(config, args.checkpoint))
        return 0
    if args.command == "evaluate":
        config = json.loads(args.config.read_text(encoding="utf-8"))
        from sop_benchmark.evaluation import evaluate_directories

        ground_truth = args.data or Path(config["data_dir"])
        prediction_dir = Path(
            config.get("prediction_dir", Path(config.get("run_dir", "runs/smoke")) / "predictions")
        )
        report_dir = Path(config.get("report_dir", "reports/smoke"))
        _print_json(evaluate_directories(ground_truth, prediction_dir, report_dir))
        return 0
    if args.command == "convert-ikea":
        from sop_benchmark.datasets.ikea_asm import convert_sqlite

        sequences, actions = convert_sqlite(
            args.dataset_root, args.output, camera=args.camera
        )
        _print_json({"sequences": len(sequences), "actions": len(actions), "output": str(args.output)})
        return 0
    if args.command == "convert-assembly101":
        from sop_benchmark.datasets.assembly101 import convert_mistake_file

        sequence, actions, errors = convert_mistake_file(
            args.input,
            args.output,
            sequence_id=args.sequence_id,
            view_id=args.view_id,
            split=args.split,
            video_path=args.video_path,
            fps=args.fps,
            frame_count=args.frame_count,
        )
        _print_json(
            {
                "sequence": sequence.sequence_id,
                "actions": len(actions),
                "errors": len(errors),
                "output": str(args.output),
            }
        )
        return 0
    if args.command == "audit-assembly101":
        from sop_benchmark.datasets.assembly101 import audit_mistake_directory
        from sop_benchmark.io import write_json

        result = audit_mistake_directory(args.annotations)
        if args.output:
            write_json(args.output, result)
        _print_json(result)
        return 0 if not result["issues"] else 3
    if args.command == "convert-assembly101-batch":
        from sop_benchmark.datasets.assembly101 import convert_mistake_directory

        sequences, actions, errors = convert_mistake_directory(
            args.annotations, args.view_manifest, args.output
        )
        _print_json(
            {
                "sequences": len(sequences),
                "actions": len(actions),
                "errors": len(errors),
                "output": str(args.output),
            }
        )
        return 0
    if args.command == "serve":
        from sop_benchmark.service.app import run_service
        from sop_benchmark.service.config import ServiceSettings

        settings = ServiceSettings.from_values(
            project_root=args.project_root,
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            sop_path=args.sop,
            upload_dir=args.upload_dir,
            database_url=args.database_url,
            redis_url=args.redis_url,
            artifact_dir=args.artifact_root,
            storage_backend=args.storage_backend,
            s3_endpoint_url=args.s3_endpoint_url,
            s3_bucket=args.s3_bucket,
            s3_access_key=args.s3_access_key,
            s3_secret_key=args.s3_secret_key,
            s3_region=args.s3_region,
            worker_poll_seconds=args.worker_poll_seconds,
            worker_stale_seconds=args.worker_stale_seconds,
            host=args.host,
            port=args.port,
            max_upload_bytes=args.max_upload_mb * 1024 * 1024,
            max_sessions=args.max_sessions,
        )
        run_service(settings)
        return 0
    if args.command == "worker":
        from sop_benchmark.platform.config import PlatformSettings, sqlite_url
        from sop_benchmark.platform.service import PlatformService
        from sop_benchmark.platform.worker import DurableTrainingWorker

        project_root = args.project_root.resolve()
        artifact_root = args.artifact_root
        if not artifact_root.is_absolute():
            artifact_root = project_root / artifact_root
        settings = PlatformSettings(
            database_url=args.database_url or sqlite_url(project_root / "data" / "platform.db"),
            artifact_root=artifact_root.resolve(),
            redis_url=args.redis_url,
            storage_backend=args.storage_backend,
            s3_endpoint_url=args.s3_endpoint_url,
            s3_bucket=args.s3_bucket,
            s3_access_key=args.s3_access_key,
            s3_secret_key=args.s3_secret_key,
            s3_region=args.s3_region,
            worker_poll_seconds=args.worker_poll_seconds,
            worker_stale_seconds=args.worker_stale_seconds,
        )
        service = PlatformService(settings)
        worker = DurableTrainingWorker(service)
        try:
            if args.once:
                worker.run_once()
            else:
                worker.run_forever()
        except KeyboardInterrupt:
            worker.stop()
        finally:
            service.close()
        return 0
    raise AssertionError(f"unhandled command {args.command!r}")
