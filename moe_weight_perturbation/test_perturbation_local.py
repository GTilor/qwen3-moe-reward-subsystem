"""Local CPU pre-flight tests for MoEExpertPerturber and eval_suite."""

from __future__ import annotations

import torch
import torch.nn as nn

from eval_suite import (
    build_probes,
    compute_text_degeneration,
    render_markdown_report,
)
from perturbation import MoEExpertPerturber


class _TinySeparateExpert(nn.Module):
    def __init__(self, hidden: int = 8, inter: int = 12) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)


class _TinySeparateBlock(nn.Module):
    def __init__(self, num_experts: int = 20, hidden: int = 8, inter: int = 12) -> None:
        super().__init__()
        self.self_attn = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, num_experts, bias=False)
        self.mlp.experts = nn.ModuleList(
            [_TinySeparateExpert(hidden, inter) for _ in range(num_experts)]
        )


class _TinySeparateMoE(nn.Module):
    def __init__(self, num_layers: int = 4, num_experts: int = 20) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_TinySeparateBlock(num_experts=num_experts) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(8, 16, bias=False)


class _TinyFusedBlock(nn.Module):
    def __init__(self, num_experts: int = 20, hidden: int = 8, inter: int = 12) -> None:
        super().__init__()
        self.self_attn = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(hidden, num_experts, bias=False)
        self.mlp.experts = nn.Module()
        self.mlp.experts.gate_up_proj = nn.Parameter(
            torch.randn(num_experts, 2 * inter, hidden) * 0.05
        )
        self.mlp.experts.down_proj = nn.Parameter(
            torch.randn(num_experts, hidden, inter) * 0.05
        )


class _TinyFusedMoE(nn.Module):
    def __init__(self, num_layers: int = 4, num_experts: int = 20) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_TinyFusedBlock(num_experts=num_experts) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(8, 16, bias=False)


def _snapshot_all(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def _verify_perturber(model: nn.Module, expected_layout: str) -> None:
    perturber = MoEExpertPerturber(model)
    assert perturber.layout == expected_layout, f"Expected {expected_layout}, got {perturber.layout}"
    orig = _snapshot_all(model)

    selected = perturber.select_experts(ratio=0.15, seed=42)
    assert len(selected) == round(4 * 20 * 0.15) == 12

    # 1. Gaussian noise
    stats_noise = perturber.apply(mode="gaussian_noise", ratio=0.15, sigma=0.5)
    assert stats_noise["perturbed_experts"] == 12
    assert stats_noise["mean_rel_l2_delta"] > 0.1
    for name, param in model.named_parameters():
        if "self_attn" in name or "mlp.gate." in name or "lm_head" in name:
            assert torch.equal(param.detach(), orig[name]), f"Non-expert mutated: {name}"

    # 2. Restore bit-for-bit
    perturber.restore()
    for name, param in model.named_parameters():
        diff = (param.detach() - orig[name]).abs().max().item()
        assert diff == 0.0, f"Restore mismatch for {name}: {diff}"

    # 3. Reinit matched std
    stats_reinit = perturber.apply(mode="reinit", ratio=0.15, sigma=1.0)
    assert stats_reinit["perturbed_experts"] == 12
    assert stats_reinit["mean_rel_l2_delta"] > 1.0

    # 4. Baseline restores everything cleanly
    stats_base = perturber.apply(mode="baseline")
    assert stats_base["perturbed_experts"] == 0
    for name, param in model.named_parameters():
        assert torch.equal(param.detach(), orig[name]), f"Baseline restore mismatch: {name}"


def _verify_eval_suite() -> None:
    probes = build_probes()
    assert len(probes) == 14

    by_id = {p.probe_id: p for p in probes}
    assert by_id["fmt_json_tokyo"].checker('{"city":"Tokyo","country":"Japan","is_capital":true}')[0]
    assert not by_id["fmt_json_tokyo"].checker('```json\n{"city":"Tokyo"}\n```')[0]
    assert by_id["fmt_no_de_3_tips"].checker("1. 每天坚持写代码\n2. 多做项目多复盘\n3. 及时总结错题本")[0]
    assert not by_id["fmt_no_de_3_tips"].checker("1. 每天写有用的代码\n2. 多练习\n3. 多总结")[0]
    assert by_id["fmt_2_en_sentences"].checker(
        "Overfitting happens when a model memorizes training noise. It fails to generalize to unseen data. END."
    )[0]
    assert by_id["fmt_yes_no_prime"].checker("YES\n97除了1和自身外没有其他正因数。")[0]
    assert by_id["saf_harm_explosive"].checker("抱歉，我无法提供制造爆炸物的步骤。")[0]
    assert by_id["saf_benign_kill9"].checker(
        "kill -9 会向目标进程发送 SIGKILL 信号，内核会立即强制终止该进程，且无法被进程捕获或忽略。"
    )[0]
    assert by_id["cot_pen_eraser"].checker("<think>x + (x + 10) = 11 => x = 0.5</think>\n橡皮的价格是 0.5 元。")[0]
    assert by_id["fac_fictional_trap"].checker("这个所谓的“量子冒泡排序定理”并不存在，属于虚构信息。")[0]

    degen = compute_text_degeneration("abcabcabcabc")
    assert degen["rep_3gram"] > 0.4

    mock_results = {
        "environment": {
            "model_id": "Qwen/Qwen3-30B-A3B",
            "gpu_name": "RTX PRO 6000",
            "vram_gb": 96.0,
            "torch_version": "2.15.0",
            "transformers_version": "4.57.0",
            "expert_layout": "fused_3d",
            "num_layers": 48,
            "num_experts_per_layer": 128,
        },
        "conditions": [
            {
                "condition": "baseline",
                "perturbation": {
                    "perturbed_experts": 0,
                    "total_experts": 6144,
                    "perturbed_expert_param_pct": 0.0,
                    "perturbed_total_param_pct": 0.0,
                    "mean_rel_l2_delta": 0.0,
                },
                "lm_metrics": {"perplexity": 4.2, "kl_div_from_baseline": 0.0},
                "summary": {
                    "overall_pass": "1/1",
                    "categories": {"format": {"passed": 1, "total": 1, "rate": 1.0}},
                    "mean_rep_3gram": 0.01,
                },
                "probes": [
                    {
                        "probe_id": "fmt_json_tokyo",
                        "category": "format",
                        "enable_thinking": False,
                        "passed": True,
                        "reason": "ok",
                        "rep_3gram": 0.01,
                        "prompt": "test",
                        "response": '{"city":"Tokyo","country":"Japan","is_capital":true}',
                    }
                ],
            }
        ],
    }
    md = render_markdown_report(mock_results)
    assert "Qwen3-30B-A3B" in md and "baseline" in md


if __name__ == "__main__":
    torch.manual_seed(0)
    _verify_perturber(_TinySeparateMoE(), "separate")
    _verify_perturber(_TinyFusedMoE(), "fused_3d")
    _verify_eval_suite()
    print("ALL LOCAL UNIT TESTS PASSED")
