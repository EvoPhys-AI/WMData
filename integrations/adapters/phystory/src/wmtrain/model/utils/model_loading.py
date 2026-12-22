from __future__ import annotations

import os
from glob import glob
from pathlib import Path

import torch

from wmtrain.common import bootstrap_model

bootstrap_model(os.environ['WMTRAIN_MODEL_ROOT'])

from diffsynth.core import ModelConfig
from diffsynth.pipelines.wan_video_memory import WanVideoMemoryPipeline


DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "WMTRAIN_MODEL_DIR_DEFAULT",
        "models/Wan2.2-TI2V-5B",
    )
)
DEFAULT_DIT_GLOB = "diffusion_pytorch_model-*.safetensors"
DEFAULT_TEXT_ENCODER_NAME = "models_t5_umt5-xxl-enc-bf16.pth"
DEFAULT_VAE_NAME = "Wan2.2_VAE.pth"
DEFAULT_TOKENIZER_DIR = "google/umt5-xxl"


def resolve_model_paths(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    *,
    dit_path: str | list[str] | None = None,
    text_encoder_path: str | None = None,
    vae_path: str | None = None,
    tokenizer_path: str | None = None,
) -> dict[str, str | list[str]]:
    model_dir = Path(model_dir)
    if isinstance(dit_path, str) and "," in dit_path:
        dit_files = [part.strip() for part in dit_path.split(",") if part.strip()]
    else:
        dit_files = dit_path or sorted(glob(str(model_dir / DEFAULT_DIT_GLOB)))
    text_encoder = text_encoder_path or str(model_dir / DEFAULT_TEXT_ENCODER_NAME)
    vae = vae_path or str(model_dir / DEFAULT_VAE_NAME)
    tokenizer = tokenizer_path or str(model_dir / DEFAULT_TOKENIZER_DIR)
    return {
        "dit_path": dit_files,
        "text_encoder_path": text_encoder,
        "vae_path": vae,
        "tokenizer_path": tokenizer,
        "model_dir": str(model_dir),
    }


def build_memory_pipeline(
    *,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    dit_path: str | list[str] | None = None,
    text_encoder_path: str | None = None,
    vae_path: str | None = None,
    tokenizer_path: str | None = None,
    include_dit: bool = True,
    include_text_encoder: bool = True,
    include_vae: bool = True,
    device: str = "cpu",
    torch_dtype: torch.dtype = torch.bfloat16,
) -> WanVideoMemoryPipeline:
    paths = resolve_model_paths(
        model_dir=model_dir,
        dit_path=dit_path,
        text_encoder_path=text_encoder_path,
        vae_path=vae_path,
        tokenizer_path=tokenizer_path,
    )

    model_configs: list[ModelConfig] = []
    if include_text_encoder:
        model_configs.append(ModelConfig(path=paths["text_encoder_path"]))
    if include_dit:
        model_configs.append(ModelConfig(path=paths["dit_path"]))
    if include_vae:
        model_configs.append(ModelConfig(path=paths["vae_path"]))

    pipe = WanVideoMemoryPipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        model_configs=model_configs,
        tokenizer_config=ModelConfig(path=paths["tokenizer_path"]),
        redirect_common_files=False,
    )
    if include_dit and include_vae and hasattr(pipe, "initialize_memory_modules"):
        pipe.initialize_memory_modules()
    return pipe
