from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import AdapterConfig
from .framepack import FramePackHistory, PackedFeatureRecord
from .nn import LatentKVAttention, TimestepEmbedder, TransformerBlock, make_2d_positions, summary_positions


@dataclass
class AdapterForwardOutput:
    residual: torch.Tensor
    current_tokens: torch.Tensor
    current_positions: torch.Tensor
    record: PackedFeatureRecord


class MiniViTFeatureExtractor(nn.Module):
    def __init__(self, in_channels: int, config: AdapterConfig):
        super().__init__()
        self.in_channels = in_channels
        self.token_dim = config.token_dim
        self.min_compression = config.min_compression
        self.max_tokens = config.max_tokens
        self.patch_size = config.patch_size
        self.input_norm = nn.GroupNorm(num_groups=_groups_for(in_channels), num_channels=in_channels)
        self.patch = nn.Conv2d(
            in_channels,
            config.token_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            padding=0,
        )
        self.pos_proj = nn.Linear(3, config.token_dim)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=config.token_dim,
                    heads=config.extractor_heads,
                    mlp_ratio=config.mlp_ratio,
                    kv_latent_dim=config.kv_latent_dim,
                )
                for _ in range(config.extractor_depth)
            ]
        )
        self.summary_queries = nn.Parameter(torch.randn(config.max_tokens, config.token_dim) * 0.02)
        self.summary_norm = nn.RMSNorm(config.token_dim)
        self.summary_attn = LatentKVAttention(
            dim=config.token_dim,
            heads=config.extractor_heads,
            kv_latent_dim=config.kv_latent_dim,
        )

    def token_count_for(self, channels: int, height: int, width: int) -> int:
        budget = max(1, (channels * height * width) // self.min_compression)
        return max(1, min(self.max_tokens, budget // self.token_dim))

    def forward(
        self,
        features: torch.Tensor,
        frame_index: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, channels, height, width = features.shape
        n_tokens = self.token_count_for(channels, height, width)
        x = self.input_norm(features)
        x = self.patch(x)
        patch_h, patch_w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        patch_positions = make_2d_positions(
            batch,
            patch_h,
            patch_w,
            device=features.device,
            dtype=features.dtype,
            frame_index=frame_index,
        )
        x = x + self.pos_proj(patch_positions.to(dtype=x.dtype))
        for block in self.blocks:
            x = block(x, positions=patch_positions)

        queries = self.summary_queries[:n_tokens].unsqueeze(0).expand(batch, -1, -1)
        token_positions = summary_positions(
            batch,
            n_tokens,
            device=features.device,
            dtype=features.dtype,
            frame_index=frame_index,
        )
        queries = queries + self.pos_proj(token_positions.to(dtype=queries.dtype))
        tokens = queries + self.summary_attn(
            self.summary_norm(queries),
            positions=token_positions,
            context=x,
            context_positions=patch_positions,
        )
        return tokens, token_positions


class TemporalTransformer(nn.Module):
    def __init__(self, config: AdapterConfig):
        super().__init__()
        self.token_dim = config.token_dim
        self.time_embed = TimestepEmbedder(config.token_dim)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=config.token_dim,
                    heads=config.temporal_heads,
                    mlp_ratio=config.mlp_ratio,
                    kv_latent_dim=config.kv_latent_dim,
                )
                for _ in range(config.temporal_depth)
            ]
        )
        self.final_norm = nn.RMSNorm(config.token_dim)

    def forward(
        self,
        current_tokens: torch.Tensor,
        current_positions: torch.Tensor,
        timestep: torch.Tensor,
        history_tokens: torch.Tensor | None = None,
        history_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        current_count = current_tokens.shape[1]
        if history_tokens is not None and history_positions is not None:
            x = torch.cat([current_tokens, history_tokens], dim=1)
            positions = torch.cat([current_positions, history_positions], dim=1)
        else:
            x = current_tokens
            positions = current_positions
        time = timestep
        if time.ndim == 0:
            time = time.expand(x.shape[0])
        time_emb = self.time_embed(time.to(device=x.device)).to(dtype=x.dtype).unsqueeze(1)
        x = x + time_emb
        for block in self.blocks:
            x = block(x, positions=positions)
        x = self.final_norm(x)
        return x[:, :current_count]


class FeatureMixer(nn.Module):
    def __init__(self, in_channels: int, config: AdapterConfig):
        super().__init__()
        self.in_channels = in_channels
        self.token_dim = config.token_dim
        self.feature_norm = nn.GroupNorm(num_groups=_groups_for(in_channels), num_channels=in_channels)
        self.query_proj = nn.Conv2d(in_channels, config.token_dim, kernel_size=1)
        self.pos_proj = nn.Linear(3, config.token_dim)
        self.cross_attn = LatentKVAttention(
            dim=config.token_dim,
            heads=config.temporal_heads,
            kv_latent_dim=config.kv_latent_dim,
        )
        self.norm = nn.RMSNorm(config.token_dim)
        self.out = nn.Conv2d(config.token_dim, in_channels, kernel_size=1)
        self.residual_gate = nn.Parameter(torch.zeros(()))
        if config.zero_init:
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(
        self,
        features: torch.Tensor,
        adapter_tokens: torch.Tensor,
        adapter_positions: torch.Tensor,
        frame_index: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        batch, _channels, height, width = features.shape
        q = self.query_proj(self.feature_norm(features))
        q = q.flatten(2).transpose(1, 2)
        spatial_positions = make_2d_positions(
            batch,
            height,
            width,
            device=features.device,
            dtype=features.dtype,
            frame_index=frame_index,
        )
        q = q + self.pos_proj(spatial_positions.to(dtype=q.dtype))
        mixed = q + self.cross_attn(
            self.norm(q),
            positions=spatial_positions,
            context=adapter_tokens,
            context_positions=adapter_positions,
        )
        mixed = mixed.transpose(1, 2).reshape(batch, self.token_dim, height, width)
        return self.out(mixed) * self.residual_gate


class TemporalAdapter(nn.Module):
    def __init__(self, in_channels: int, config: AdapterConfig | None = None):
        super().__init__()
        self.config = config or AdapterConfig(mid_channels=in_channels)
        self.in_channels = in_channels
        self.extractor = MiniViTFeatureExtractor(in_channels, self.config)
        self.temporal = TemporalTransformer(self.config)
        self.mixer = FeatureMixer(in_channels, self.config)

    @property
    def token_dim(self) -> int:
        return self.config.token_dim

    def forward(
        self,
        features: torch.Tensor,
        history: FramePackHistory | None = None,
        frame_index: int = 0,
        diffusion_step_index: int = 0,
        timestep: torch.Tensor | int | float = 0,
    ) -> AdapterForwardOutput:
        original_dtype = features.dtype
        compute_dtype = next(self.parameters()).dtype
        features_for_adapter = features.to(dtype=compute_dtype)
        timestep_tensor = _as_batch_timestep(timestep, features_for_adapter)
        current_tokens, current_positions = self.extractor(features_for_adapter, frame_index=frame_index)
        history_tokens = history_positions = None
        if history is not None:
            history_tokens, history_positions = history.pack(
                batch_size=features_for_adapter.shape[0],
                device=features_for_adapter.device,
                dtype=current_tokens.dtype,
                token_dim=current_tokens.shape[-1],
            )
        adapted_tokens = self.temporal(
            current_tokens,
            current_positions,
            timestep=timestep_tensor,
            history_tokens=history_tokens,
            history_positions=history_positions,
        )
        residual = self.mixer(
            features_for_adapter,
            adapted_tokens,
            current_positions,
            frame_index=frame_index,
        ).to(dtype=original_dtype)
        record = PackedFeatureRecord(
            tokens=current_tokens,
            positions=current_positions,
            frame_index=int(frame_index),
            diffusion_step_index=int(diffusion_step_index),
            timestep=float(timestep_tensor[0].detach().cpu()),
        )
        return AdapterForwardOutput(
            residual=residual,
            current_tokens=current_tokens,
            current_positions=current_positions,
            record=record,
        )

    @torch.no_grad()
    def extract_record(
        self,
        features: torch.Tensor,
        frame_index: int,
        diffusion_step_index: int,
        timestep: torch.Tensor | int | float,
    ) -> PackedFeatureRecord:
        compute_dtype = next(self.parameters()).dtype
        features_for_adapter = features.to(dtype=compute_dtype)
        tokens, positions = self.extractor(features_for_adapter, frame_index=frame_index)
        timestep_tensor = _as_batch_timestep(timestep, features_for_adapter)
        return PackedFeatureRecord(
            tokens=tokens,
            positions=positions,
            frame_index=frame_index,
            diffusion_step_index=diffusion_step_index,
            timestep=float(timestep_tensor[0].detach().cpu()),
        )


def _as_batch_timestep(timestep: torch.Tensor | int | float, like: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(timestep):
        out = timestep.to(device=like.device)
        if out.ndim == 0:
            out = out.expand(like.shape[0])
        return out
    return torch.full((like.shape[0],), float(timestep), device=like.device)


def _groups_for(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1
