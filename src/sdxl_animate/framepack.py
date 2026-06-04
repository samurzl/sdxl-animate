from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PackedFeatureRecord:
    tokens: torch.Tensor
    positions: torch.Tensor
    frame_index: int
    diffusion_step_index: int
    timestep: int | float
    importance: float = 1.0

    @property
    def token_count(self) -> int:
        return int(self.tokens.shape[1])

    def detached(self) -> "PackedFeatureRecord":
        return PackedFeatureRecord(
            tokens=self.tokens.detach(),
            positions=self.positions.detach(),
            frame_index=self.frame_index,
            diffusion_step_index=self.diffusion_step_index,
            timestep=self.timestep,
            importance=self.importance,
        )


class FramePackHistory:
    """Fixed-token history for arbitrary-length autoregressive rollout.

    Recent frames are kept at high fidelity. Older records are merged into
    exponentially wider frame-distance buckets and then hard-capped by token
    budget. This keeps both active attention context and stored history bounded.
    """

    def __init__(self, max_tokens: int = 1024, recent_frames: int = 4, detach_on_add: bool = True):
        self.max_tokens = int(max_tokens)
        self.recent_frames = int(recent_frames)
        self.detach_on_add = detach_on_add
        self.records: list[PackedFeatureRecord] = []

    def add(self, record: PackedFeatureRecord) -> None:
        if self.detach_on_add:
            record = record.detached()
        self.records.append(record)
        self._repack()

    def add_many(self, records: list[PackedFeatureRecord]) -> None:
        for record in records:
            self.add(record)

    def clear(self) -> None:
        self.records.clear()

    def total_tokens(self) -> int:
        return sum(record.token_count for record in self.records)

    def pack(
        self,
        batch_size: int,
        device: torch.device | str,
        dtype: torch.dtype,
        token_dim: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.records:
            return None, None
        tokens = torch.cat([r.tokens for r in self.records], dim=1).to(device=device, dtype=dtype)
        positions = torch.cat([r.positions for r in self.records], dim=1).to(device=device, dtype=dtype)
        if tokens.shape[0] != batch_size:
            if tokens.shape[0] == 1:
                tokens = tokens.expand(batch_size, -1, -1)
                positions = positions.expand(batch_size, -1, -1)
            else:
                raise ValueError(f"History batch size {tokens.shape[0]} is incompatible with batch {batch_size}.")
        if tokens.shape[-1] != token_dim:
            raise ValueError(f"History token dim {tokens.shape[-1]} does not match adapter token dim {token_dim}.")
        if tokens.shape[1] > self.max_tokens:
            tokens = tokens[:, -self.max_tokens :]
            positions = positions[:, -self.max_tokens :]
        return tokens, positions

    def _repack(self) -> None:
        if not self.records:
            return
        newest_frame = max(record.frame_index for record in self.records)
        selected: dict[tuple[int, int], PackedFeatureRecord] = {}
        for record in self.records:
            age = max(0, newest_frame - record.frame_index)
            if age <= self.recent_frames:
                bucket = record.frame_index
            else:
                bucket = newest_frame - self.recent_frames - _pow2_bucket(age - self.recent_frames)
            key = (record.diffusion_step_index, bucket)
            previous = selected.get(key)
            if previous is None or _score(record, newest_frame) >= _score(previous, newest_frame):
                selected[key] = record

        records = sorted(selected.values(), key=lambda r: (r.frame_index, r.diffusion_step_index))
        while sum(r.token_count for r in records) > self.max_tokens and records:
            drop_index = min(range(len(records)), key=lambda i: _score(records[i], newest_frame))
            records.pop(drop_index)
        self.records = records


def _pow2_bucket(distance: int) -> int:
    return 1 << max(0, int(distance).bit_length() - 1)


def _score(record: PackedFeatureRecord, newest_frame: int) -> float:
    recency = 1.0 / (1.0 + max(0, newest_frame - record.frame_index))
    return recency * float(record.importance)

