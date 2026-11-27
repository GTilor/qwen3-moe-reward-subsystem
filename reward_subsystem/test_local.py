"""Local CPU pre-flight unit tests for math_grading and probe_core."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from math_grading import extract_boxed_answer, grade_math_answer, sample_math500_stratified
from probe_core import (
    HiddenBatch,
    NeuronAblationHook,
    evaluate_pruning_curve,
    neuron_importance,
    train_value_probe,
)


def _test_math_grading() -> None:
    assert extract_boxed_answer("blah \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"
    assert extract_boxed_answer("first \\boxed{1} then \\boxed{\\left(3, \\frac{\\pi}{2}\\right)}") == (
        "\\left(3, \\frac{\\pi}{2}\\right)"
    )

    assert grade_math_answer("The answer is \\boxed{0.5}.", "\\frac{1}{2}")[0]
    assert grade_math_answer("Result: \\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "(3, \\pi/2)")[0]
    assert grade_math_answer("Ans: \\boxed{-\\frac{\\sqrt{4}}{2}}", "-1")[0]
    assert not grade_math_answer("Ans: \\boxed{42}", "43")[0]

    fake_rows = [
        {"problem": f"p{i}", "answer": str(i), "level": str((i % 5) + 1), "unique_id": str(i)}
        for i in range(500)
    ]
    tr, va = sample_math500_stratified(fake_rows, seed=42)
    assert len(tr) == 150 and len(va) == 50


def _test_synthetic_sparse_probe() -> None:
    rng = np.random.RandomState(7)
    dim = 256
    planted = [3, 19, 44, 71, 108, 155, 202, 239]

    def _make_batches(n_items: int, with_resp: bool) -> list[HiddenBatch]:
        batches: list[HiddenBatch] = []
        for start in range(0, n_items, 8):
            bsz = min(8, n_items - start)
            seq_len = 12 if with_resp else 6
            h = torch.randn(bsz, seq_len, dim) * 0.5
            rewards: list[float] = []
            for b in range(bsz):
                label = float((start + b) % 2)
                rewards.append(label)
                signal = 0.4 if label == 1.0 else -0.4
                for idx in planted:
                    # Planted reward coordinates carry signal from final prompt token onward
                    h[b, 5:, idx] += signal
            batches.append(
                HiddenBatch(
                    hidden=h,
                    lengths=[seq_len] * bsz,
                    starts=[5] * bsz,
                    rewards=rewards,
                    idx=list(range(start, start + bsz)),
                )
            )
        return batches

    train_b = _make_batches(96, with_resp=True)
    valid_b = _make_batches(40, with_resp=True)
    valid_q = _make_batches(40, with_resp=False)

    probe, stats = train_value_probe(
        train_b,
        valid_b,
        input_dim=dim,
        hidden_dim=64,
        epochs=100,
        lr=3e-3,
        weight_decay=0.05,
        device="cpu",
        seed=0,
    )
    assert stats["best_valid_td_loss"] < 0.25

    imp = neuron_importance(probe)
    top_16 = set(np.argsort(-imp)[:16].tolist())
    assert len(set(planted) & top_16) >= 6, f"Expected planted coords in top 16, got {top_16}"

    curve = evaluate_pruning_curve(
        probe,
        valid_q,
        prune_ratios=[0.0, 0.90, 0.97],
        device="cpu",
        seed=0,
        n_bootstrap=50,
        n_random_trials=10,
    )
    row_97 = curve[-1]
    assert row_97["value_auc"] is not None and row_97["value_auc"] > 0.90
    assert row_97["random_auc_mean"] is not None and row_97["value_auc"] > row_97["random_auc_mean"]


def _test_ablation_hook() -> None:
    class _Block(nn.Module):
        def __init__(self, tuple_out: bool) -> None:
            super().__init__()
            self.tuple_out = tuple_out

        def forward(self, x: torch.Tensor):
            return (x, None) if self.tuple_out else x

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_Block(True), _Block(False)])

        def forward(self, x: torch.Tensor):
            h, _ = self.model.layers[0](x)
            return self.model.layers[1](h)

    model = _DummyModel()
    inp = torch.ones(2, 4, 16)
    with NeuronAblationHook(model, layer_idx=1, neuron_indices=[2, 7, 13]):
        out = model(inp)
        assert torch.all(out[..., [2, 7, 13]] == 0.0)
        assert torch.all(out[..., [0, 1, 3]] == 1.0)

    # Hook must be cleanly removed after context exit
    out_after = model(inp)
    assert torch.all(out_after == 1.0)


if __name__ == "__main__":
    torch.manual_seed(0)
    _test_math_grading()
    _test_synthetic_sparse_probe()
    _test_ablation_hook()
    print("ALL LOCAL TESTS PASSED")
