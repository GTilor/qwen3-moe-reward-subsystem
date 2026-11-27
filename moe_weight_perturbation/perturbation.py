"""Selective MoE expert-FFN perturbation and exact CPU backup/restore."""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

_SEPARATE_EXPERT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)
_FUSED_EXPERT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(?:\.weight)?$"
)


@dataclass(frozen=True)
class ExpertTarget:
    """Reference to a single layer-expert parameter slice."""

    param_name: str
    param: nn.Parameter
    layer_idx: int
    expert_idx: int
    proj_name: str
    fused: bool


class MoEExpertPerturber:
    """Apply controlled, reversible perturbations to a fraction of MoE experts."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._backups: dict[tuple[str, int], torch.Tensor] = {}
        self.layout, self.experts_by_slot, self.total_model_params, self.total_expert_params = (
            self._discover_experts(model)
        )
        self.slots = sorted(self.experts_by_slot.keys())
        self.layer_ids = sorted({layer_idx for layer_idx, _ in self.slots})
        self.num_layers = len(self.layer_ids)
        self.num_experts_per_layer = (
            len({expert_idx for _, expert_idx in self.slots}) if self.slots else 0
        )

    @staticmethod
    def _discover_experts(
        model: nn.Module,
    ) -> tuple[str, dict[tuple[int, int], list[ExpertTarget]], int, int]:
        named_params = list(model.named_parameters())
        total_model_params = sum(p.numel() for _, p in named_params)

        separate_slots: dict[tuple[int, int], list[ExpertTarget]] = {}
        fused_slots: dict[tuple[int, int], list[ExpertTarget]] = {}
        separate_param_count = 0
        fused_param_count = 0

        for name, param in named_params:
            m_sep = _SEPARATE_EXPERT_RE.match(name)
            if m_sep and param.ndim == 2:
                layer_idx = int(m_sep.group(1))
                expert_idx = int(m_sep.group(2))
                proj_name = m_sep.group(3)
                separate_slots.setdefault((layer_idx, expert_idx), []).append(
                    ExpertTarget(
                        param_name=name,
                        param=param,
                        layer_idx=layer_idx,
                        expert_idx=expert_idx,
                        proj_name=proj_name,
                        fused=False,
                    )
                )
                separate_param_count += param.numel()
                continue

            m_fused = _FUSED_EXPERT_RE.match(name)
            if m_fused and param.ndim == 3:
                layer_idx = int(m_fused.group(1))
                proj_name = m_fused.group(2)
                num_experts = param.shape[0]
                for expert_idx in range(num_experts):
                    fused_slots.setdefault((layer_idx, expert_idx), []).append(
                        ExpertTarget(
                            param_name=name,
                            param=param,
                            layer_idx=layer_idx,
                            expert_idx=expert_idx,
                            proj_name=proj_name,
                            fused=True,
                        )
                    )
                fused_param_count += param.numel()

        if separate_slots and not fused_slots:
            return "separate", separate_slots, total_model_params, separate_param_count
        if fused_slots and not separate_slots:
            return "fused_3d", fused_slots, total_model_params, fused_param_count
        if separate_slots and fused_slots:
            raise RuntimeError(
                "Ambiguous MoE expert layout: matched both separate and fused_3d parameters."
            )

        sample_names = [
            f"{n}:{tuple(p.shape)}"
            for n, p in named_params
            if "mlp" in n or "expert" in n
        ][:20]
        raise RuntimeError(
            "Could not detect Qwen3 MoE expert FFN parameters. "
            f"Sample mlp/expert params: {sample_names}"
        )

    def select_experts(self, ratio: float = 0.15, seed: int = 42) -> list[tuple[int, int]]:
        """Deterministically select `round(total * ratio)` experts evenly across layers."""
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"ratio must be in [0.0, 1.0], got {ratio}")

        total_experts = len(self.slots)
        target_count = round(total_experts * ratio)
        if target_count == 0:
            return []
        if target_count >= total_experts:
            return list(self.slots)

        rng = random.Random(seed)
        per_layer_experts: dict[int, list[int]] = {layer: [] for layer in self.layer_ids}
        for layer_idx, expert_idx in self.slots:
            per_layer_experts[layer_idx].append(expert_idx)

        base_k = target_count // self.num_layers
        remainder = target_count % self.num_layers
        layer_order = list(self.layer_ids)
        rng.shuffle(layer_order)
        extra_layers = set(layer_order[:remainder])

        selected: list[tuple[int, int]] = []
        for layer_idx in self.layer_ids:
            experts = sorted(per_layer_experts[layer_idx])
            k = min(len(experts), base_k + (1 if layer_idx in extra_layers else 0))
            if k > 0:
                chosen = sorted(rng.sample(experts, k))
                selected.extend((layer_idx, e) for e in chosen)
        return selected

    @staticmethod
    def _slice_tensor(target: ExpertTarget) -> torch.Tensor:
        return target.param.data[target.expert_idx] if target.fused else target.param.data

    def restore(self) -> int:
        """Restore all backed-up expert slices bit-for-bit in-place."""
        if not self._backups:
            return 0
        target_lookup: dict[tuple[str, int], ExpertTarget] = {}
        for targets in self.experts_by_slot.values():
            for t in targets:
                target_lookup[(t.param_name, t.expert_idx)] = t

        restored = 0
        with torch.no_grad():
            for key, cpu_backup in self._backups.items():
                t = target_lookup[key]
                dst = self._slice_tensor(t)
                dst.copy_(cpu_backup.to(device=dst.device, dtype=dst.dtype))
                restored += 1
        return restored

    def apply(
        self,
        mode: str,
        ratio: float = 0.15,
        sigma: float = 1.0,
        select_seed: int = 42,
        noise_seed: int = 1234,
    ) -> dict[str, object]:
        """Restore clean weights, then apply the requested perturbation mode."""
        valid_modes = {"baseline", "gaussian_noise", "reinit"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(valid_modes)}")

        t0 = time.perf_counter()
        self.restore()

        total_experts = len(self.slots)
        if mode == "baseline" or ratio == 0.0:
            return {
                "layout": self.layout,
                "mode": mode,
                "ratio_requested": ratio,
                "sigma": sigma,
                "perturbed_experts": 0,
                "total_experts": total_experts,
                "perturbed_expert_param_pct": 0.0,
                "perturbed_total_param_pct": 0.0,
                "mean_rel_l2_delta": 0.0,
                "elapsed_s": round(time.perf_counter() - t0, 4),
            }

        selected_slots = self.select_experts(ratio=ratio, seed=select_seed)
        perturbed_param_count = 0
        rel_l2_deltas: list[float] = []
        generators: dict[torch.device, torch.Generator] = {}

        with torch.no_grad():
            for slot in selected_slots:
                for target in self.experts_by_slot[slot]:
                    backup_key = (target.param_name, target.expert_idx)
                    slice_view = self._slice_tensor(target)
                    if backup_key not in self._backups:
                        self._backups[backup_key] = slice_view.detach().cpu().clone()

                    device = slice_view.device
                    gen = generators.get(device)
                    if gen is None:
                        gen = torch.Generator(device=device)
                        gen.manual_seed(noise_seed)
                        generators[device] = gen

                    orig_f32 = slice_view.detach().float()
                    std = orig_f32.std().clamp_min(1e-8)
                    noise = (
                        torch.randn(
                            slice_view.shape,
                            generator=gen,
                            device=device,
                            dtype=torch.float32,
                        )
                        * (sigma * std)
                    )
                    new_f32 = (orig_f32 + noise) if mode == "gaussian_noise" else noise

                    orig_norm = orig_f32.norm().clamp_min(1e-12)
                    rel_l2 = ((new_f32 - orig_f32).norm() / orig_norm).item()
                    rel_l2_deltas.append(rel_l2)

                    slice_view.copy_(new_f32.to(dtype=slice_view.dtype))
                    perturbed_param_count += slice_view.numel()

        expert_pct = (
            100.0 * perturbed_param_count / self.total_expert_params
            if self.total_expert_params
            else 0.0
        )
        total_pct = (
            100.0 * perturbed_param_count / self.total_model_params
            if self.total_model_params
            else 0.0
        )
        mean_rel_l2 = (
            sum(rel_l2_deltas) / len(rel_l2_deltas) if rel_l2_deltas else 0.0
        )

        return {
            "layout": self.layout,
            "mode": mode,
            "ratio_requested": ratio,
            "sigma": sigma,
            "perturbed_experts": len(selected_slots),
            "total_experts": total_experts,
            "perturbed_expert_param_pct": round(expert_pct, 4),
            "perturbed_total_param_pct": round(total_pct, 4),
            "mean_rel_l2_delta": round(mean_rel_l2, 4),
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
