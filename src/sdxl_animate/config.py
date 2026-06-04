from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass
class CheckpointConfig:
    path: str
    single_file: bool | None = None
    revision: str | None = None
    variant: str | None = None
    torch_dtype: str = "float16"
    local_files_only: bool = True
    enable_xformers: bool = False


@dataclass
class AdapterConfig:
    mid_channels: int | None = None
    token_dim: int = 256
    min_compression: int = 32
    max_tokens: int = 256
    patch_size: int = 2
    extractor_depth: int = 4
    extractor_heads: int = 8
    temporal_depth: int = 8
    temporal_heads: int = 8
    mlp_ratio: float = 4.0
    kv_latent_dim: int = 128
    history_max_tokens: int = 1024
    history_recent_frames: int = 4
    history_detach: bool = True
    zero_init: bool = True


@dataclass
class DatasetConfig:
    manifest: str
    resolution: int = 1024
    frames_per_clip: int = 8
    frame_stride: int = 1
    center_crop: bool = True
    random_flip: bool = False


@dataclass
class OptimizerConfig:
    name: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    betas: tuple[float, float] = (0.9, 0.999)
    max_grad_norm: float = 1.0
    muon_momentum: float = 0.95
    muon_nesterov: bool = True
    muon_ns_steps: int = 5
    muon_adjust_lr_fn: str = "match_rms_adamw"


@dataclass
class TrainingConfig:
    checkpoint: CheckpointConfig
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    dataset: DatasetConfig | None = None
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    output_dir: str = "runs/sdxl-temporal-adapter"
    batch_size: int = 1
    num_workers: int = 2
    max_steps: int = 1000
    gradient_accumulation_steps: int = 1
    mixed_precision: str = "fp16"
    seed: int = 42
    scheduled_sampling_start: float = 0.0
    scheduled_sampling_end: float = 0.25
    scheduled_sampling_warmup_steps: int = 5000
    save_every: int = 500
    log_every: int = 10
    device: str = "cuda"


@dataclass
class GenerationConfig:
    checkpoint: CheckpointConfig
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    prompt: str = "a cinematic shot"
    negative_prompt: str = ""
    output_dir: str = "outputs"
    num_frames: int = 16
    height: int = 1024
    width: int = 1024
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    seed: int = 0
    device: str = "cuda"
    encode_mp4: bool = True
    fps: int = 12


def get_torch_dtype(name: str):
    import torch

    normalized = name.lower()
    aliases = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported torch dtype: {name}")
    return aliases[normalized]


def load_config(path: str | Path, kind: str = "train") -> TrainingConfig | GenerationConfig:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if kind == "train":
        return _from_mapping(TrainingConfig, raw)
    if kind == "generate":
        return _from_mapping(GenerationConfig, raw)
    raise ValueError(f"Unknown config kind: {kind}")


def save_dataclass_yaml(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(_to_plain(obj), sort_keys=False))


def _from_mapping(cls: type[Any], data: Mapping[str, Any]) -> Any:
    if not is_dataclass(cls):
        return data
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        field_type = _strip_optional(f.type)
        if is_dataclass(field_type):
            kwargs[f.name] = _from_mapping(field_type, value or {})
        elif f.name == "checkpoint":
            kwargs[f.name] = _from_mapping(CheckpointConfig, value or {})
        elif f.name == "adapter":
            kwargs[f.name] = _from_mapping(AdapterConfig, value or {})
        elif f.name == "dataset" and value is not None:
            kwargs[f.name] = _from_mapping(DatasetConfig, value or {})
        elif f.name == "optimizer":
            kwargs[f.name] = _from_mapping(OptimizerConfig, value or {})
        elif f.name == "betas" and isinstance(value, list):
            kwargs[f.name] = tuple(value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def _strip_optional(tp: Any) -> Any:
    args = getattr(tp, "__args__", ())
    if len(args) == 2 and type(None) in args:
        return args[0] if args[1] is type(None) else args[1]
    return tp


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, tuple):
        return list(obj)
    if isinstance(obj, list):
        return [_to_plain(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    return obj
