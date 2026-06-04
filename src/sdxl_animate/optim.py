from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from .config import OptimizerConfig


class HybridOptimizer:
    """Small wrapper that lets GradScaler treat multiple optimizers as one."""

    def __init__(self, optimizers: Iterable[torch.optim.Optimizer]):
        self.optimizers = tuple(optimizers)
        if not self.optimizers:
            raise ValueError("HybridOptimizer requires at least one optimizer.")
        self.param_groups = [group for optimizer in self.optimizers for group in optimizer.param_groups]

    def step(self, closure=None):
        if closure is not None:
            raise RuntimeError("HybridOptimizer does not support closure-based steps.")
        result = None
        for optimizer in self.optimizers:
            step_result = optimizer.step()
            if step_result is not None:
                result = step_result
        return result

    def zero_grad(self, set_to_none: bool = True) -> None:
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {"optimizers": [optimizer.state_dict() for optimizer in self.optimizers]}

    def load_state_dict(self, state_dict: dict) -> None:
        states = state_dict.get("optimizers")
        if states is None or len(states) != len(self.optimizers):
            raise ValueError("Hybrid optimizer state does not match optimizer layout.")
        for optimizer, state in zip(self.optimizers, states, strict=True):
            optimizer.load_state_dict(state)


def build_optimizer(module: nn.Module, config: OptimizerConfig) -> torch.optim.Optimizer | HybridOptimizer:
    name = config.name.lower()
    if name == "adamw":
        return torch.optim.AdamW(
            module.parameters(),
            lr=config.learning_rate,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
    if name != "muon":
        raise ValueError(f"Unsupported optimizer.name: {config.name}")

    muon_cls = getattr(torch.optim, "Muon", None)
    if muon_cls is None:
        raise RuntimeError("optimizer.name='muon' requires torch.optim.Muon. Upgrade PyTorch or use AdamW.")

    muon_params, adamw_params = split_muon_parameters(module)
    optimizers: list[torch.optim.Optimizer] = []
    if muon_params:
        optimizers.append(
            muon_cls(
                muon_params,
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
                momentum=config.muon_momentum,
                nesterov=config.muon_nesterov,
                ns_steps=config.muon_ns_steps,
                adjust_lr_fn=config.muon_adjust_lr_fn or None,
            )
        )
    if adamw_params:
        optimizers.append(
            torch.optim.AdamW(
                adamw_params,
                lr=config.learning_rate,
                betas=config.betas,
                weight_decay=config.weight_decay,
            )
        )
    return optimizers[0] if len(optimizers) == 1 else HybridOptimizer(optimizers)


def split_muon_parameters(module: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []
    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        if _is_muon_parameter(name, parameter):
            muon_params.append(parameter)
        else:
            adamw_params.append(parameter)
    return muon_params, adamw_params


def _is_muon_parameter(name: str, parameter: nn.Parameter) -> bool:
    if parameter.ndim != 2 or not name.endswith(".weight"):
        return False
    lowered = name.lower()
    return "norm" not in lowered
