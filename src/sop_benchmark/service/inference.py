from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

from sop_benchmark.io import read_json
from sop_benchmark.ontology import ACTION_LABELS, ERROR_LABELS
from sop_benchmark.service.config import ServiceSettings


@dataclass(frozen=True)
class FramePrediction:
    action: str
    action_confidence: float
    visual_error: str
    error_confidence: float
    decision_frame: int
    causal_start_frame: int
    causal_end_frame: int
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CausalFrameBuffer:
    def __init__(self, clip_length: int, frame_stride: int = 1) -> None:
        if clip_length <= 0 or frame_stride <= 0:
            raise ValueError("clip_length and frame_stride must be positive")
        self.clip_length = clip_length
        self.frame_stride = frame_stride
        self.required_frames = (clip_length - 1) * frame_stride + 1
        self._frames: deque[tuple[int, Any]] = deque(maxlen=self.required_frames)

    def append(self, frame_number: int, frame: Any) -> None:
        if self._frames and frame_number <= self._frames[-1][0]:
            raise ValueError("frame numbers must be strictly increasing")
        self._frames.append((frame_number, frame))

    @property
    def ready(self) -> bool:
        return len(self._frames) == self.required_frames

    def clip(self) -> tuple[tuple[int, ...], tuple[Any, ...]]:
        if not self.ready:
            raise RuntimeError("causal frame buffer is not ready")
        selected = list(self._frames)[:: self.frame_stride]
        indices = tuple(item[0] for item in selected)
        frames = tuple(item[1] for item in selected)
        if len(frames) != self.clip_length:
            raise AssertionError("causal frame selection has the wrong length")
        if indices[-1] > self._frames[-1][0]:
            raise AssertionError("causal frame selection contains a future frame")
        return indices, frames


class PredictionStabilizer:
    def __init__(self, required_count: int = 2) -> None:
        if required_count <= 0:
            raise ValueError("required_count must be positive")
        self.required_count = required_count
        self.candidate: tuple[str, str] | None = None
        self.candidate_count = 0
        self.stable: tuple[str, str] | None = None

    def accept(self, prediction: FramePrediction) -> bool:
        key = (prediction.action, prediction.visual_error)
        if key != self.candidate:
            self.candidate = key
            self.candidate_count = 1
        else:
            self.candidate_count += 1
        if self.candidate_count < self.required_count or key == self.stable:
            return False
        self.stable = key
        return True


class StreamingInferenceEngine:
    def __init__(
        self, settings: ServiceSettings, *, checkpoint_path: str | Path | None = None
    ) -> None:
        import torch

        from sop_benchmark.models.video import build_video_model

        file_config = read_json(settings.config_path)
        if not isinstance(file_config, dict):
            raise ValueError("model config must be a JSON object")
        requested_device = str(file_config.get("device", "cpu"))
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        self.device = torch.device(requested_device)
        resolved_checkpoint_path = Path(checkpoint_path or settings.checkpoint_path)
        try:
            checkpoint = torch.load(
                resolved_checkpoint_path, map_location=self.device, weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(resolved_checkpoint_path, map_location=self.device)
        checkpoint_config = checkpoint.get("config")
        if not isinstance(checkpoint_config, dict):
            raise ValueError("checkpoint is missing its resolved model config")
        self.config = dict(checkpoint_config)
        self.config["device"] = requested_device
        label_order = checkpoint.get("label_order", {})
        self.action_labels = tuple(label_order.get("action", ACTION_LABELS))
        self.error_labels = tuple(label_order.get("error", ERROR_LABELS))
        if len(self.action_labels) != int(self.config.get("action_classes", len(ACTION_LABELS))):
            raise ValueError("checkpoint action label order does not match model output size")
        if len(self.error_labels) != int(self.config.get("error_classes", len(ERROR_LABELS))):
            raise ValueError("checkpoint error label order does not match model output size")
        self.model = build_video_model(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.clip_length = int(self.config.get("clip_length", 8))
        self.frame_stride = int(self.config.get("frame_stride", 1))
        self.width = int(self.config.get("width", 112))
        self.height = int(self.config.get("height", 112))
        self.backbone = str(self.config.get("backbone", "unknown"))
        self.ontology_version = str(checkpoint.get("ontology_version", "unknown"))
        self.mapping_sha256 = str(checkpoint.get("mapping_sha256", "unknown"))
        self.demo_quality = self.backbone == "tiny" or "smoke" in str(resolved_checkpoint_path)
        self.checkpoint_path = resolved_checkpoint_path
        self._lock = Lock()

    def new_buffer(self) -> CausalFrameBuffer:
        return CausalFrameBuffer(self.clip_length, self.frame_stride)

    def predict(self, frame_buffer: CausalFrameBuffer) -> FramePrediction:
        import cv2
        import numpy as np
        import torch

        indices, frames = frame_buffer.clip()
        resized = []
        for frame in frames:
            image = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
            resized.append(image[:, :, ::-1].copy())
        array = np.stack(resized).transpose(3, 0, 1, 2)
        tensor = torch.from_numpy(array).float().div_(255.0)
        mean = torch.tensor((0.43216, 0.394666, 0.37645)).view(3, 1, 1, 1)
        std = torch.tensor((0.22803, 0.22145, 0.216989)).view(3, 1, 1, 1)
        tensor = ((tensor - mean) / std).unsqueeze(0).to(self.device)
        started = perf_counter()
        with self._lock, torch.no_grad():
            output = self.model(tensor)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        latency_ms = (perf_counter() - started) * 1000.0
        action_probabilities = output.action_logits.softmax(dim=1)[0]
        error_probabilities = output.error_logits.softmax(dim=1)[0]
        action_index = int(action_probabilities.argmax().item())
        error_index = int(error_probabilities.argmax().item())
        return FramePrediction(
            action=self.action_labels[action_index],
            action_confidence=float(action_probabilities[action_index].cpu()),
            visual_error=self.error_labels[error_index],
            error_confidence=float(error_probabilities[error_index].cpu()),
            decision_frame=indices[-1],
            causal_start_frame=indices[0],
            causal_end_frame=indices[-1],
            latency_ms=latency_ms,
        )

    def public_metadata(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone,
            "device": str(self.device),
            "clip_length": self.clip_length,
            "frame_stride": self.frame_stride,
            "input_size": {"width": self.width, "height": self.height},
            "ontology_version": self.ontology_version,
            "mapping_sha256": self.mapping_sha256,
            "demo_quality": self.demo_quality,
            "checkpoint": self.checkpoint_path.name,
        }
