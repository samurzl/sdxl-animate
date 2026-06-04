from __future__ import annotations

from dataclasses import asdict, is_dataclass
from contextlib import nullcontext
import pickle
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .checkpoint import load_sdxl_checkpoint
from .config import TrainingConfig, save_dataclass_yaml
from .dataset import VideoManifestDataset, collate_video_batch
from .framepack import FramePackHistory
from .optim import build_optimizer
from .temporal_adapter import TemporalAdapter
from .unet_wrapper import TemporalAdapterUNetWrapper, infer_unet_mid_channels


def train(config: TrainingConfig) -> None:
    if config.dataset is None:
        raise ValueError("Training config requires a dataset section.")
    _seed(config.seed)
    device = torch.device(_resolve_device(config.device))
    loaded = load_sdxl_checkpoint(config.checkpoint, device=device)
    mid_channels = config.adapter.mid_channels or infer_unet_mid_channels(loaded.unet)
    adapter = TemporalAdapter(mid_channels, config.adapter).to(device)
    wrapped_unet = TemporalAdapterUNetWrapper(loaded.unet, adapter).to(device)
    wrapped_unet.train()
    loaded.unet.eval()
    adapter.train()

    dataset = VideoManifestDataset(config.dataset)
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=collate_video_batch,
        drop_last=True,
    )
    optimizer = build_optimizer(adapter, config.optimizer)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_dataclass_yaml(config, output_dir / "config.yaml")
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and config.mixed_precision.lower() in {"fp16", "float16"},
    )

    step = 0
    while step < config.max_steps:
        for batch in dataloader:
            if step >= config.max_steps:
                break
            with _autocast_context(config, device):
                loss = training_step(config, loaded, wrapped_unet, adapter, batch, device, step)
            loss = loss / config.gradient_accumulation_steps
            scaler.scale(loss).backward()
            if (step + 1) % config.gradient_accumulation_steps == 0:
                if config.optimizer.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(adapter.parameters(), config.optimizer.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if step % config.log_every == 0:
                print(f"step={step} loss={float(loss.detach().cpu()):.6f}")
            if step > 0 and step % config.save_every == 0:
                save_adapter(adapter, output_dir / f"adapter-step-{step}.pt", config)
            step += 1
    save_adapter(adapter, output_dir / "adapter-last.pt", config)


def training_step(
    config: TrainingConfig,
    loaded,
    wrapped_unet: TemporalAdapterUNetWrapper,
    adapter: TemporalAdapter,
    batch: dict,
    device: torch.device,
    global_step: int,
) -> torch.Tensor:
    pixel_values = batch["pixel_values"].to(device)
    batch_size, frames_per_clip = pixel_values.shape[:2]
    prompts = batch["prompt"]
    history = FramePackHistory(
        max_tokens=config.adapter.history_max_tokens,
        recent_frames=config.adapter.history_recent_frames,
        detach_on_add=config.adapter.history_detach,
    )
    prompt_embeds, pooled_prompt_embeds = _encode_prompt(loaded.pipeline, prompts, device)
    total_loss = pixel_values.new_zeros(())
    for frame_index in range(frames_per_clip):
        frame = pixel_values[:, frame_index]
        with torch.no_grad():
            latents = _encode_latents(loaded.vae, frame)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                loaded.scheduler.config.num_train_timesteps,
                (batch_size,),
                device=device,
                dtype=torch.long,
            )
            noisy_latents = loaded.scheduler.add_noise(latents, noise, timesteps)
            target = _diffusion_target(loaded.scheduler, latents, noise, timesteps)

        added_cond_kwargs = _added_cond_kwargs(pooled_prompt_embeds, batch_size, device, config)
        model_pred = wrapped_unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs=added_cond_kwargs,
            adapter_history=history,
            frame_index=frame_index,
            diffusion_step_index=0,
            adapter_timestep=timesteps,
            collect_adapter_record=True,
        ).sample
        total_loss = total_loss + F.mse_loss(model_pred.float(), target.float())
        if wrapped_unet.last_record is not None:
            history.add(wrapped_unet.last_record)
    return total_loss / frames_per_clip


def save_adapter(adapter: TemporalAdapter, path: str | Path, config: TrainingConfig | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "adapter_state_dict": adapter.state_dict(),
        "adapter_config": _plain_config(config.adapter if config is not None else adapter.config),
        "format": "sdxl-animate-adapter-v1",
    }
    torch.save(payload, path)


def load_adapter_weights(adapter: TemporalAdapter, path: str | Path, strict: bool = True) -> None:
    try:
        payload = torch.load(path, map_location="cpu")
    except pickle.UnpicklingError:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("adapter_state_dict", payload)
    adapter.load_state_dict(state, strict=strict)


def scheduled_sampling_ratio(config: TrainingConfig, step: int) -> float:
    if config.scheduled_sampling_warmup_steps <= 0:
        return config.scheduled_sampling_end
    progress = min(1.0, step / config.scheduled_sampling_warmup_steps)
    return config.scheduled_sampling_start + progress * (
        config.scheduled_sampling_end - config.scheduled_sampling_start
    )


def _encode_prompt(pipe, prompts: list[str], device: torch.device):
    with torch.no_grad():
        if hasattr(pipe, "encode_prompt"):
            prompt_embeds, _negative, pooled, _negative_pooled = pipe.encode_prompt(
                prompt=prompts,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )
            return prompt_embeds, pooled
    raise RuntimeError("Loaded SDXL pipeline does not expose encode_prompt.")


def _encode_latents(vae, pixel_values: torch.Tensor) -> torch.Tensor:
    encoded = vae.encode(pixel_values).latent_dist.sample()
    scale = getattr(getattr(vae, "config", None), "scaling_factor", 0.18215)
    return encoded * scale


def _diffusion_target(scheduler, latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
    prediction_type = getattr(scheduler.config, "prediction_type", "epsilon")
    if prediction_type == "epsilon":
        return noise
    if prediction_type == "v_prediction":
        return scheduler.get_velocity(latents, noise, timesteps)
    raise ValueError(f"Unsupported scheduler prediction_type: {prediction_type}")


def _added_cond_kwargs(
    pooled_prompt_embeds: torch.Tensor,
    batch_size: int,
    device: torch.device,
    config: TrainingConfig,
) -> dict:
    resolution = config.dataset.resolution if config.dataset is not None else 1024
    add_time_ids = torch.tensor(
        [[resolution, resolution, 0, 0, resolution, resolution]],
        device=device,
        dtype=pooled_prompt_embeds.dtype,
    ).expand(batch_size, -1)
    return {"text_embeds": pooled_prompt_embeds, "time_ids": add_time_ids}


def _resolve_device(device: str) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


def _seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _autocast_context(config: TrainingConfig, device: torch.device):
    mp = config.mixed_precision.lower()
    if device.type not in {"cuda", "mps"} or mp in {"no", "none", "fp32", "float32"}:
        return nullcontext()
    dtype = torch.float16 if mp in {"fp16", "float16"} else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype)


def _plain_config(config) -> dict:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, dict):
        return config
    return dict(config)
