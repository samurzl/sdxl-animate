from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, out_dim: int | None = None):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, out_dim or dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.net = SwiGLU(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        emb = sinusoidal_embedding(timesteps, self.net[0].in_features)
        return self.net(emb)


def sinusoidal_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10_000) -> torch.Tensor:
    if timesteps.ndim == 0:
        timesteps = timesteps[None]
    timesteps = timesteps.float()
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(half, 1)
    )
    args = timesteps[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb.to(dtype=torch.float32)


def make_2d_positions(
    batch: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    frame_index: int | torch.Tensor = 0,
) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xy = torch.stack([xx, yy], dim=-1).view(1, height * width, 2).expand(batch, -1, -1)
    if not torch.is_tensor(frame_index):
        frame = torch.full((batch, height * width, 1), float(frame_index), device=device, dtype=dtype)
    else:
        frame = frame_index.to(device=device, dtype=dtype).view(batch, 1, 1).expand(batch, height * width, 1)
    return torch.cat([frame, xy], dim=-1)


def summary_positions(
    batch: int,
    tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    frame_index: int | torch.Tensor = 0,
) -> torch.Tensor:
    side = int(math.ceil(math.sqrt(tokens)))
    pos = make_2d_positions(batch, side, side, device, dtype, frame_index=frame_index)[:, :tokens]
    return pos


def apply_3d_rope(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a compact axial RoPE to q/k.

    q and k are [B, heads, seq, head_dim], positions are [B, seq, 3] containing
    frame/time, x, y coordinates. Any leftover head dimensions are left unchanged.
    """

    head_dim = q.shape[-1]
    axis_dim = (head_dim // 6) * 2
    if axis_dim < 2:
        return q, k

    rot_dim = axis_dim * 3
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    q_axes = q_rot.view(*q_rot.shape[:-1], 3, axis_dim)
    k_axes = k_rot.view(*k_rot.shape[:-1], 3, axis_dim)

    inv_freq = 1.0 / (
        10_000
        ** (torch.arange(0, axis_dim, 2, device=q.device, dtype=torch.float32) / max(axis_dim, 1))
    )
    pos = positions.to(device=q.device, dtype=torch.float32)
    angles = pos[..., :, None] * inv_freq
    cos = torch.cos(angles).unsqueeze(1)
    sin = torch.sin(angles).unsqueeze(1)
    q_axes = _rotate_pairs(q_axes, cos, sin)
    k_axes = _rotate_pairs(k_axes, cos, sin)
    q_out = torch.cat([q_axes.flatten(-2), q_pass], dim=-1)
    k_out = torch.cat([k_axes.flatten(-2), k_pass], dim=-1)
    return q_out, k_out


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


class LatentKVAttention(nn.Module):
    """Full attention with DeepSeek-inspired low-rank K/V projection."""

    def __init__(self, dim: int, heads: int, kv_latent_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        latent = kv_latent_dim or dim
        self.q_proj = nn.Linear(dim, dim)
        self.kv_down = nn.Linear(dim, latent)
        self.k_up = nn.Linear(latent, dim)
        self.v_up = nn.Linear(latent, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.q_norm = nn.RMSNorm(self.head_dim, elementwise_affine=False)
        self.k_norm = nn.RMSNorm(self.head_dim, elementwise_affine=False)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        context_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        source = x if context is None else context
        q = self.q_proj(x)
        latent = self.kv_down(source)
        k = self.k_up(latent)
        v = self.v_up(latent)
        q = self._split(q)
        k = self._split(k)
        v = self._split(v)
        if positions is not None:
            if context is None:
                q, k = apply_3d_rope(q, k, positions=positions)
            elif context_positions is not None:
                q, _ = apply_3d_rope(q, q, positions=positions)
                _, k = apply_3d_rope(k, k, positions=context_positions)
        q = self.q_norm(q)
        k = self.k_norm(k)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(x.shape[0], x.shape[1], self.dim)
        return self.out_proj(y)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        return x.view(bsz, seq, self.heads, self.head_dim).transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, kv_latent_dim: int | None = None):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.attn = LatentKVAttention(dim, heads, kv_latent_dim=kv_latent_dim)
        self.norm2 = nn.RMSNorm(dim)
        self.ff = FeedForward(dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), positions=positions)
        x = x + self.ff(self.norm2(x))
        return x
