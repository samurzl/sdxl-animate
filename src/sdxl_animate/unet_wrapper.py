from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .framepack import FramePackHistory, PackedFeatureRecord
from .temporal_adapter import TemporalAdapter


@dataclass
class AdapterContext:
    history: FramePackHistory | None = None
    frame_index: int = 0
    diffusion_step_index: int = 0
    timestep: torch.Tensor | int | float = 0
    collect_record: bool = True


class MidBlockWithTemporalAdapter(nn.Module):
    def __init__(self, mid_block: nn.Module, adapter: TemporalAdapter):
        super().__init__()
        self.mid_block = mid_block
        self.adapter = adapter
        self.context = AdapterContext()
        self.last_record: PackedFeatureRecord | None = None

    def set_context(self, context: AdapterContext) -> None:
        self.context = context
        self.last_record = None

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        hidden_states = self.mid_block(hidden_states, *args, **kwargs)
        output = self.adapter(
            hidden_states,
            history=self.context.history,
            frame_index=self.context.frame_index,
            diffusion_step_index=self.context.diffusion_step_index,
            timestep=self.context.timestep,
        )
        if self.context.collect_record:
            self.last_record = output.record
        return hidden_states + output.residual


class TemporalAdapterUNetWrapper(nn.Module):
    """Wrap a Diffusers UNet by replacing its mid_block with an adapter module."""

    def __init__(self, unet: nn.Module, adapter: TemporalAdapter):
        super().__init__()
        if not hasattr(unet, "mid_block"):
            raise ValueError("Expected an SDXL-style UNet with a mid_block attribute.")
        self.unet = unet
        self.adapter = adapter
        self.original_mid_block = unet.mid_block
        self.mid_block = MidBlockWithTemporalAdapter(self.original_mid_block, adapter)
        self.unet.mid_block = self.mid_block

    @property
    def last_record(self) -> PackedFeatureRecord | None:
        return self.mid_block.last_record

    def set_adapter_context(
        self,
        history: FramePackHistory | None = None,
        frame_index: int = 0,
        diffusion_step_index: int = 0,
        timestep: torch.Tensor | int | float = 0,
        collect_record: bool = True,
    ) -> None:
        self.mid_block.set_context(
            AdapterContext(
                history=history,
                frame_index=frame_index,
                diffusion_step_index=diffusion_step_index,
                timestep=timestep,
                collect_record=collect_record,
            )
        )

    def forward(
        self,
        *args: Any,
        adapter_history: FramePackHistory | None = None,
        frame_index: int = 0,
        diffusion_step_index: int = 0,
        adapter_timestep: torch.Tensor | int | float | None = None,
        collect_adapter_record: bool = True,
        **kwargs: Any,
    ) -> Any:
        timestep = adapter_timestep
        if timestep is None and len(args) >= 2:
            timestep = args[1]
        if timestep is None:
            timestep = kwargs.get("timestep", 0)
        self.set_adapter_context(
            history=adapter_history,
            frame_index=frame_index,
            diffusion_step_index=diffusion_step_index,
            timestep=timestep,
            collect_record=collect_adapter_record,
        )
        return self.unet(*args, **kwargs)

    def restore(self) -> None:
        self.unet.mid_block = self.original_mid_block


def infer_unet_mid_channels(unet: nn.Module) -> int:
    config = getattr(unet, "config", None)
    block_channels = getattr(config, "block_out_channels", None)
    if block_channels:
        return int(block_channels[-1])
    for module in reversed(list(unet.modules())):
        if isinstance(module, nn.Conv2d):
            return int(module.out_channels)
    raise ValueError("Could not infer UNet midblock channel count; set adapter.mid_channels explicitly.")

