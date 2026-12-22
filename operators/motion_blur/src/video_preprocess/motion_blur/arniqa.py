from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..rgb24 import resize_cpu_batch, resize_cpu_batch_short_edge, stack_rgb24_frames
from .config import QualityConfig
from .cvcuda import (
    BACKEND_NAME as CVCUDA_BACKEND_NAME,
    cvcuda_module,
    prepare_device_views,
    stack_rgb24_nhwc,
)


@dataclass(frozen=True)
class PreparedArniqaBatch:
    """Backend-specific CPU payload ready for the ordered device stage."""

    full_scale: Any
    half_scale: Any | None
    frame_count: int
    preprocessing_backend: str = "cpu_tensor"
    ready_event: Any | None = None
    source_owner: Any | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_weight(path_value: str, expected_hash: str) -> Path:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing ARNIQA weight: {path}")
    actual = _sha256(path)
    if actual != expected_hash:
        raise RuntimeError(
            f"unexpected ARNIQA weight hash for {path}: {actual}; expected {expected_hash}"
        )
    return path


def _torch_load(path: Path):
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _torch_load_regressor(path: Path):
    import torch

    try:
        return torch.jit.load(str(path), map_location="cpu")
    except RuntimeError:
        return _torch_load(path)


def _build_model(encoder_path: Path, regressor_path: Path):
    import torch
    from torch import nn
    from torch.nn import functional as functional
    from torchvision.models import resnet50

    class ArniqaCsiqModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            backbone = resnet50(weights=None)
            self.feature_dim = backbone.fc.in_features
            self.encoder = nn.Sequential(*list(backbone.children())[:-1])
            self.regressor = nn.Linear(self.feature_dim * 2, 1)

        def forward(self, full_scale, half_scale):
            full_features = self.encoder(full_scale).view(-1, self.feature_dim)
            half_features = self.encoder(half_scale).view(-1, self.feature_dim)
            full_features = functional.normalize(full_features, dim=1)
            half_features = functional.normalize(half_features, dim=1)
            return self.regressor(torch.hstack((full_features, half_features))).squeeze(1)

    model = ArniqaCsiqModel()
    encoder_state = _torch_load(encoder_path)
    if not isinstance(encoder_state, dict):
        raise RuntimeError(f"unexpected ARNIQA encoder payload in {encoder_path}")
    encoder_state = {
        key.replace("model.", ""): value
        for key, value in encoder_state.items()
        if "projector" not in key
    }
    model.encoder.load_state_dict(encoder_state, strict=True)

    regressor_payload = _torch_load_regressor(regressor_path)
    if hasattr(regressor_payload, "state_dict"):
        regressor_state = dict(regressor_payload.state_dict())
    elif isinstance(regressor_payload, dict):
        regressor_state = dict(regressor_payload)
    else:
        raise RuntimeError(f"unexpected ARNIQA regressor payload in {regressor_path}")
    if "weights" in regressor_state:
        regressor_state["weight"] = regressor_state.pop("weights")
    if "biases" in regressor_state:
        regressor_state["bias"] = regressor_state.pop("biases")
    if regressor_state["weight"].ndim == 1:
        regressor_state["weight"] = regressor_state["weight"].unsqueeze(0)
    if regressor_state["bias"].ndim == 0:
        regressor_state["bias"] = regressor_state["bias"].unsqueeze(0)
    model.regressor.load_state_dict(regressor_state, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def configure_precision(torch, policy: str, device: str) -> dict[str, Any]:
    """Apply the recorded inference policy before any device model execution."""
    if policy not in {"strict_fp32", "runtime_default"}:
        raise ValueError("unsupported precision policy: " + policy)
    mudnn = getattr(torch.backends, "mudnn", None)
    if device.startswith("musa") and mudnn is None:
        raise RuntimeError("MUSA precision policy requires the registered torch_musa backend")
    if policy == "strict_fp32":
        torch.set_float32_matmul_precision("highest")
        if device.startswith("musa"):
            mudnn.allow_tf32 = False
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    return {"policy": policy, "device": device,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "mudnn_allow_tf32": mudnn.allow_tf32 if mudnn is not None else None,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}


class ArniqaCsiqScorer:
    """Official ARNIQA encoder with the CSIQ DMOS regressor, scored per frame."""

    def __init__(self, config: QualityConfig) -> None:
        self.config = config
        self._model = None
        self._encoder_path: Path | None = None
        self._regressor_path: Path | None = None
        self._precision: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return "arniqa-csiq-official"

    @property
    def metadata(self) -> dict[str, Any]:
        preprocessing = {
            "cpu_tensor": "batched_cpu_tensor_uint8_bicubic_antialias",
            "cuda_tensor": "native_cuda_torch213_uint8_aa_bicubic_fp32_normalize",
            CVCUDA_BACKEND_NAME: "cvcuda_pillowresize_cubic",
        }[self.config.preprocessing_backend]
        metadata = {
            "name": self.name,
            "regressor_dataset": "csiq",
            "score_direction": "higher_is_better",
            "spatial_mode": "whole_frame",
            "inference": "whole_frame_full_and_half_scale",
            "encoder_weights": self.config.encoder_weights,
            "encoder_sha256": self.config.encoder_sha256,
            "regressor_weights": self.config.regressor_weights,
            "regressor_sha256": self.config.regressor_sha256,
            "input_format": "rgb24_ndarray",
            "preprocessing_backend": self.config.preprocessing_backend,
            "preprocessing": preprocessing,
            "precision": self._precision,
            "precision_policy": self.config.precision_policy,
        }
        if self.config.preprocessing_backend == "cuda_tensor":
            from .cuda_resize import CUDA_PREPROCESS_VERSION
            metadata["cuda_preprocess_version"] = CUDA_PREPROCESS_VERSION
            metadata["cuda_preprocess_reference"] = "torch2.13_torchvision0.28_cpu_uint8_aa"
        if self.config.preprocessing_backend == CVCUDA_BACKEND_NAME:
            metadata["cvcuda"] = {
                "distribution": "cvcuda-cu",
                "version": str(getattr(cvcuda_module(), "__version__", "unknown")),
                "operator": "PillowResize",
                "interpolation": "cubic",
                "stream_sync": "explicit",
            }
        return metadata

    def _load_model(self):
        if self._model is not None:
            return self._model
        import torch
        if self.config.device.startswith("musa"):
            # Registration must not depend on a workstation-specific Python startup hook.
            import torch_musa

        self._precision = configure_precision(torch, self.config.precision_policy, self.config.device)
        torch.set_num_threads(self.config.cpu_threads)
        self._encoder_path = _verify_weight(
            self.config.encoder_weights,
            self.config.encoder_sha256,
        )
        self._regressor_path = _verify_weight(
            self.config.regressor_weights,
            self.config.regressor_sha256,
        )
        self._model = _build_model(self._encoder_path, self._regressor_path).to(
            self.config.device
        )
        return self._model

    def load(self) -> None:
        """Load weights before starting a preprocessing worker."""

        self._load_model()

    def _frame_views(self, frames: Sequence[object]):
        return self._frame_views_from_batch(stack_rgb24_frames(frames))

    def _frame_views_from_batch(self, batch):
        full_scale = resize_cpu_batch_short_edge(
            batch,
            self.config.resize_short_edge,
            interpolation="bicubic",
        )
        height, width = full_scale.shape[-2:]
        half_scale = resize_cpu_batch(
            full_scale,
            [max(1, height // 2), max(1, width // 2)],
            interpolation="bicubic",
        )
        return full_scale, half_scale

    def prepare_frames(self, frames: Sequence[object]) -> PreparedArniqaBatch:
        if not frames:
            raise ValueError("cannot prepare an empty ARNIQA batch")
        if self.config.preprocessing_backend == CVCUDA_BACKEND_NAME:
            return PreparedArniqaBatch(
                full_scale=stack_rgb24_nhwc(frames),
                half_scale=None,
                frame_count=len(frames),
                preprocessing_backend=CVCUDA_BACKEND_NAME,
            )
        if self.config.preprocessing_backend == "cuda_tensor":
            return self._prepare_cuda_stacked_rgb(stack_rgb24_frames(frames), None)[0]
        return self._prepare_stacked_rgb(stack_rgb24_frames(frames))

    def _prepare_cuda_stacked_rgb(self, batch, sharpness_short_edge):
        import torch
        import torchvision
        from ..rgb24 import short_edge_size
        from .cuda_resize import normalize_rgb, resize_host_uint8, resize_uint8, validate_reference_runtime
        from .features import _sharpness_from_resized

        validate_reference_runtime(torch, torchvision)
        import cupy as cp

        height, width = batch.shape[-2:]
        full_size = short_edge_size(height, width, self.config.resize_short_edge)
        half_size = [max(1, value // 2) for value in full_size]
        host = batch.permute(0, 2, 3, 1).numpy()
        sharpness = None
        owners = []
        device = torch.device(self.config.device)
        producer = torch.cuda.current_stream(device)

        def reference_view(array, input_size, output_size):
            tensor = torch.from_dlpack(array).permute(0, 3, 1, 2)
            if batch.shape[0] == 1 and tuple(input_size) != tuple(output_size):
                # Torch2.13/torchvision0.28 resize keeps C as the size-one N stride.
                tensor = tensor.as_strided(tensor.shape, (3, *tensor.stride()[1:]))
            return tensor

        with cp.cuda.Device(producer.device.index), cp.cuda.ExternalStream(producer.cuda_stream):
            full = resize_host_uint8(host, full_size, mode="bicubic", _owners=owners)
            half = resize_uint8(full, half_size, mode="bicubic", _owners=owners)
            full_tensor = reference_view(normalize_rgb(full), (height, width), full_size)
            half_tensor = reference_view(normalize_rgb(half), full_size, half_size)
            if sharpness_short_edge is not None:
                small = resize_host_uint8(host, short_edge_size(height, width, sharpness_short_edge),
                                          mode="bilinear", grayscale=True, _owners=owners)
                resized = torch.from_numpy(small.get(stream=cp.cuda.get_current_stream())).permute(0, 3, 1, 2)
                sharpness = tuple(_sharpness_from_resized(resized))
            ready = torch.cuda.Event()
            ready.record(producer)
        return PreparedArniqaBatch(full_tensor, half_tensor, batch.shape[0],
                                   "cuda_tensor", ready, (batch, owners)), sharpness

    def _prepare_stacked_rgb(self, batch) -> PreparedArniqaBatch:
        """Prepare a validated CPU RGB stack shared with sharpness checks."""
        from torchvision.transforms.functional import normalize

        full_crops, half_crops = self._frame_views_from_batch(batch)

        def tensorize(batch):
            batch = batch.float().div_(255.0)
            return normalize(
                batch,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )

        return PreparedArniqaBatch(
            full_scale=tensorize(full_crops),
            half_scale=tensorize(half_crops),
            frame_count=batch.shape[0],
            preprocessing_backend="cpu_tensor",
        )

    def score_prepared(self, batch: PreparedArniqaBatch) -> list[float]:
        import torch

        model = self._load_model()
        if batch.preprocessing_backend == CVCUDA_BACKEND_NAME:
            full_batch, half_batch = prepare_device_views(
                batch.full_scale,
                short_edge=self.config.resize_short_edge,
                device=self.config.device,
            )
        elif batch.preprocessing_backend == "cpu_tensor":
            if batch.half_scale is None:
                raise ValueError("CPU Tensor ARNIQA batch is missing half_scale")
            full_batch = batch.full_scale.to(self.config.device)
            half_batch = batch.half_scale.to(self.config.device)
        elif batch.preprocessing_backend == "cuda_tensor":
            torch.cuda.current_stream(self.config.device).wait_event(batch.ready_event)
            full_batch, half_batch = batch.full_scale, batch.half_scale
        else:
            raise ValueError(
                f"unsupported prepared backend: {batch.preprocessing_backend}"
            )

        with torch.inference_mode():
            raw_dmos = model(full_batch, half_batch)
            quality = (1.0 - raw_dmos).clamp(0.0, 1.0)
            quality = quality.reshape(batch.frame_count)
        return [float(value) for value in quality.detach().cpu()]

    def score_frames(self, frames: Sequence[object]) -> list[float]:
        if not frames:
            return []
        return self.score_prepared(self.prepare_frames(frames))
