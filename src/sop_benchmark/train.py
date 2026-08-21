from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable


class TrainingCancelled(RuntimeError):
    pass


def _torch():
    import torch

    return torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch = _torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MomentumSGD:
    """Small optimizer that avoids importing optional torch compiler/ONNX stacks."""

    def __init__(self, parameters, *, learning_rate: float, momentum: float = 0.9) -> None:
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.buffers = [None for _ in self.parameters]

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.grad = None

    def step(self) -> None:
        torch = _torch()
        with torch.no_grad():
            for index, parameter in enumerate(self.parameters):
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if self.momentum:
                    buffer = self.buffers[index]
                    if buffer is None:
                        buffer = gradient.detach().clone()
                    else:
                        buffer.mul_(self.momentum).add_(gradient)
                    self.buffers[index] = buffer
                    gradient = buffer
                parameter.add_(gradient, alpha=-self.learning_rate)

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": "momentum_sgd",
            "learning_rate": self.learning_rate,
            "momentum": self.momentum,
            "buffers": [None if value is None else value.detach().cpu() for value in self.buffers],
        }


def run_training(
    config: dict[str, Any],
    *,
    progress_callback: Callable[[float, str], None] | None = None,
    log_callback: Callable[[str], None] | None = None,
    cancellation_callback: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    torch = _torch()
    from sop_benchmark.ontology import ACTION_LABELS, ERROR_LABELS

    requested_device = str(config.get("device", "cpu"))
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    device = torch.device(requested_device)
    seed = int(config.get("seed", 7))
    seed_everything(seed)
    if log_callback:
        log_callback(f"Initialized training on {device} with seed {seed}")

    from sop_benchmark.models.video import build_video_model, masked_multitask_loss

    model = build_video_model(config).to(device)
    optimizer = MomentumSGD(
        model.parameters(),
        learning_rate=float(config.get("learning_rate", 1e-3)),
        momentum=float(config.get("momentum", 0.9)),
    )
    batch_size = int(config.get("batch_size", 2))
    clip_length = int(config.get("clip_length", 8))
    height = int(config.get("height", 32))
    width = int(config.get("width", 32))
    epochs = int(config.get("epochs", 1))
    data_dir = config.get("data_dir")
    if data_dir:
        from sop_benchmark.datasets.clips import NormalizedClipDataset

        dataset = NormalizedClipDataset(
            data_dir,
            split=str(config.get("split", "train")),
            clip_length=clip_length,
            stride=int(config.get("frame_stride", 1)),
            size=(width, height),
        )
        samples = len(dataset)
    else:
        dataset = None
        samples = int(config.get("samples", 8))
        generator = torch.Generator(device="cpu").manual_seed(seed)
        inputs = torch.randn(samples, 3, clip_length, height, width, generator=generator)
        action_targets = torch.arange(samples) % int(config.get("action_classes", 14))
        error_targets = torch.arange(samples) % int(config.get("error_classes", 8))
        error_mask = torch.ones(samples, dtype=torch.bool)
    model.train()
    losses = []
    total_batches = max(1, epochs * ((samples + batch_size - 1) // batch_size))
    completed_batches = 0
    for epoch in range(epochs):
        if log_callback:
            log_callback(f"Starting epoch {epoch + 1}/{epochs}")
        order = torch.randperm(samples, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        for start in range(0, samples, batch_size):
            if cancellation_callback and cancellation_callback():
                raise TrainingCancelled("Training was cancelled by the operator")
            indices = order[start : start + batch_size]
            if dataset is None:
                batch = inputs[indices].to(device)
                action = action_targets[indices].to(device)
                error = error_targets[indices].to(device)
                mask = error_mask[indices].to(device)
            else:
                rows = [dataset[index] for index in indices]
                batch = torch.stack([row[0] for row in rows]).to(device)
                action = torch.tensor([row[1] for row in rows], device=device)
                error = torch.tensor([row[2] for row in rows], device=device)
                mask = torch.tensor([row[3] for row in rows], dtype=torch.bool, device=device)
            optimizer.zero_grad()
            output = model(batch)
            loss, _ = masked_multitask_loss(output, action, error, mask)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            completed_batches += 1
            if progress_callback:
                progress_callback(completed_batches / total_batches, f"epoch {epoch + 1}/{epochs}")

    run_dir = Path(config.get("run_dir", "runs/smoke"))
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    resolved_action_labels = list(config.get("action_labels", ACTION_LABELS))
    resolved_error_labels = list(config.get("error_labels", ERROR_LABELS))
    mapping_payload = json.dumps(
        {"action": resolved_action_labels, "error": resolved_error_labels},
        sort_keys=True,
    ).encode("utf-8")
    mapping_hash = hashlib.sha256(mapping_payload).hexdigest()
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "seed": seed,
            "ontology_version": "1.0",
            "mapping_sha256": mapping_hash,
            "label_order": {"action": resolved_action_labels, "error": resolved_error_labels},
            "metrics": {"last_loss": losses[-1] if losses else None},
        },
        checkpoint_path,
    )
    manifest = {
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "epochs": epochs,
        "samples": samples,
        "last_loss": losses[-1] if losses else None,
        "seed": seed,
        "mapping_sha256": mapping_hash,
        "data_dir": str(data_dir) if data_dir else None,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if log_callback:
        log_callback(f"Checkpoint written to {checkpoint_path}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print(json.dumps(run_training(config), indent=2))
    return 0
