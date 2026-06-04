from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import CheckpointConfig, get_torch_dtype


@dataclass
class LoadedSDXL:
    pipeline: Any
    unet: nn.Module
    vae: nn.Module
    scheduler: Any
    tokenizer: Any | None = None
    tokenizer_2: Any | None = None
    text_encoder: nn.Module | None = None
    text_encoder_2: nn.Module | None = None


def freeze_module(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def freeze_sdxl_components(loaded: LoadedSDXL) -> LoadedSDXL:
    freeze_module(loaded.unet)
    freeze_module(loaded.vae)
    if loaded.text_encoder is not None:
        freeze_module(loaded.text_encoder)
    if loaded.text_encoder_2 is not None:
        freeze_module(loaded.text_encoder_2)
    return loaded


def infer_single_file(path: str | Path) -> bool:
    suffix = Path(path).suffix.lower()
    return suffix in {".safetensors", ".ckpt", ".pt", ".pth"}


def inspect_checkpoint(config: CheckpointConfig) -> dict[str, Any]:
    path = Path(config.path)
    single_file = infer_single_file(path) if config.single_file is None else config.single_file
    info: dict[str, Any] = {
        "path": str(path),
        "exists": path.exists(),
        "single_file": single_file,
        "torch_dtype": config.torch_dtype,
        "sdxl_compatible": None,
        "message": "",
    }
    if not path.exists() and config.local_files_only:
        info["sdxl_compatible"] = False
        info["message"] = "Checkpoint path does not exist and local_files_only is enabled."
        return info

    try:
        _import_diffusers()
    except ImportError as exc:
        info["message"] = str(exc)
        return info

    info["sdxl_compatible"] = True
    info["message"] = "Diffusers is installed; checkpoint can be loaded by train/generate."
    if path.is_dir():
        model_index = path / "model_index.json"
        info["has_model_index"] = model_index.exists()
    return info


def load_sdxl_checkpoint(
    config: CheckpointConfig,
    device: str | torch.device | None = None,
) -> LoadedSDXL:
    StableDiffusionXLPipeline = _import_diffusers()
    dtype = get_torch_dtype(config.torch_dtype)
    single_file = infer_single_file(config.path) if config.single_file is None else config.single_file
    kwargs = {
        "torch_dtype": dtype,
        "variant": config.variant,
        "revision": config.revision,
        "local_files_only": config.local_files_only,
    }
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    if single_file:
        if not hasattr(StableDiffusionXLPipeline, "from_single_file"):
            raise RuntimeError("Installed diffusers does not support StableDiffusionXLPipeline.from_single_file.")
        pipe = StableDiffusionXLPipeline.from_single_file(config.path, **kwargs)
    else:
        pipe = StableDiffusionXLPipeline.from_pretrained(config.path, **kwargs)

    if device is not None:
        pipe = pipe.to(device)
    if config.enable_xformers and hasattr(pipe, "enable_xformers_memory_efficient_attention"):
        pipe.enable_xformers_memory_efficient_attention()

    loaded = LoadedSDXL(
        pipeline=pipe,
        unet=pipe.unet,
        vae=pipe.vae,
        scheduler=pipe.scheduler,
        tokenizer=getattr(pipe, "tokenizer", None),
        tokenizer_2=getattr(pipe, "tokenizer_2", None),
        text_encoder=getattr(pipe, "text_encoder", None),
        text_encoder_2=getattr(pipe, "text_encoder_2", None),
    )
    return freeze_sdxl_components(loaded)


def _import_diffusers():
    try:
        from diffusers import StableDiffusionXLPipeline
    except ImportError as exc:
        raise ImportError(
            "Diffusers is required for SDXL checkpoint loading. Install with: pip install -e '.[sdxl]'"
        ) from exc
    return StableDiffusionXLPipeline

