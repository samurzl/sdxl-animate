from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image

from .checkpoint import load_sdxl_checkpoint
from .config import GenerationConfig
from .framepack import FramePackHistory, PackedFeatureRecord
from .temporal_adapter import TemporalAdapter
from .training import load_adapter_weights
from .unet_wrapper import TemporalAdapterUNetWrapper, infer_unet_mid_channels


@torch.no_grad()
def generate(config: GenerationConfig, adapter_checkpoint: str | None = None) -> list[Path]:
    _seed(config.seed)
    device = torch.device(_resolve_device(config.device))
    loaded = load_sdxl_checkpoint(config.checkpoint, device=device)
    mid_channels = config.adapter.mid_channels or infer_unet_mid_channels(loaded.unet)
    adapter = TemporalAdapter(mid_channels, config.adapter).to(device)
    if adapter_checkpoint:
        load_adapter_weights(adapter, adapter_checkpoint, strict=True)
    adapter.eval()
    wrapped_unet = TemporalAdapterUNetWrapper(loaded.unet, adapter).to(device)
    wrapped_unet.eval()

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt_embeds, negative_prompt_embeds, pooled, negative_pooled = _encode_prompt_cfg(loaded.pipeline, config, device)
    text_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
    pooled_embeds = torch.cat([negative_pooled, pooled], dim=0)
    add_time_ids = torch.tensor(
        [[config.height, config.width, 0, 0, config.height, config.width]],
        device=device,
        dtype=pooled_embeds.dtype,
    ).expand(2, -1)
    added_cond_kwargs = {"text_embeds": pooled_embeds, "time_ids": add_time_ids}

    loaded.scheduler.set_timesteps(config.num_inference_steps, device=device)
    latent_channels = getattr(getattr(loaded.unet, "config", None), "in_channels", 4)
    latent_h = config.height // 8
    latent_w = config.width // 8
    history = FramePackHistory(
        max_tokens=config.adapter.history_max_tokens,
        recent_frames=config.adapter.history_recent_frames,
        detach_on_add=True,
    )
    frame_paths: list[Path] = []
    for frame_index in range(config.num_frames):
        generator = torch.Generator(device=device).manual_seed(config.seed + frame_index)
        latents = torch.randn(
            (1, latent_channels, latent_h, latent_w),
            generator=generator,
            device=device,
            dtype=prompt_embeds.dtype,
        )
        latents = latents * loaded.scheduler.init_noise_sigma
        frame_records: list[PackedFeatureRecord] = []
        for step_index, timestep in enumerate(loaded.scheduler.timesteps):
            latent_model_input = torch.cat([latents, latents], dim=0)
            latent_model_input = loaded.scheduler.scale_model_input(latent_model_input, timestep)
            noise_pred = wrapped_unet(
                latent_model_input,
                timestep,
                encoder_hidden_states=text_embeds,
                added_cond_kwargs=added_cond_kwargs,
                adapter_history=history,
                frame_index=frame_index,
                diffusion_step_index=step_index,
                adapter_timestep=timestep,
                collect_adapter_record=True,
            ).sample
            noise_uncond, noise_text = noise_pred.chunk(2)
            noise_pred = noise_uncond + config.guidance_scale * (noise_text - noise_uncond)
            latents = loaded.scheduler.step(noise_pred, timestep, latents).prev_sample
            if wrapped_unet.last_record is not None:
                frame_records.append(wrapped_unet.last_record)
        history.add_many(frame_records)
        image = _decode_latents(loaded.vae, latents)
        frame_path = output_dir / f"frame_{frame_index:05d}.png"
        image.save(frame_path)
        frame_paths.append(frame_path)
        print(f"wrote {frame_path}")
    if config.encode_mp4:
        _maybe_encode_mp4(frame_paths, output_dir / "video.mp4", config.fps)
    return frame_paths


def _encode_prompt_cfg(pipe, config: GenerationConfig, device: torch.device):
    if not hasattr(pipe, "encode_prompt"):
        raise RuntimeError("Loaded SDXL pipeline does not expose encode_prompt.")
    prompt_embeds, negative_prompt_embeds, pooled, negative_pooled = pipe.encode_prompt(
        prompt=config.prompt,
        negative_prompt=config.negative_prompt,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=True,
    )
    return prompt_embeds, negative_prompt_embeds, pooled, negative_pooled


def _decode_latents(vae, latents: torch.Tensor) -> Image.Image:
    scale = getattr(getattr(vae, "config", None), "scaling_factor", 0.18215)
    image = vae.decode(latents / scale).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image[0].detach().cpu().permute(1, 2, 0).float().numpy()
    image = (image * 255).round().astype("uint8")
    return Image.fromarray(image)


def _maybe_encode_mp4(frame_paths: list[Path], output: Path, fps: int) -> None:
    try:
        import imageio.v3 as iio
    except ImportError:
        print("imageio is not installed; skipping MP4 encoding.")
        return
    frames = [iio.imread(path) for path in frame_paths]
    iio.imwrite(output, frames, fps=fps)
    print(f"wrote {output}")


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
