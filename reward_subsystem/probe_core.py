"""TD(0) Value Probe, structured pruning curves, and causal neuron ablation hook."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


VALUE_PRUNE_RATIOS = [0.0, 0.2, 0.5, 0.7, 0.8, 0.9, 0.94, 0.96, 0.98, 0.99]
ROUTER_PRUNE_RATIOS = [0.0, 0.5, 0.85, 0.9, 0.95]


class MLPProbe(nn.Module):
    """Two-layer MLP probe matching zou-group/reward_subsystem."""

    def __init__(self, input_dim: int, hidden_dim: int = 1024) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    @property
    def first_linear(self) -> nn.Linear:
        return self.mlp[0]  # type: ignore[return-value]

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.mlp(h).squeeze(-1)


@dataclass
class HiddenBatch:
    """One padded batch of hidden or router states cached on CPU."""

    hidden: torch.Tensor  # (B, T, D)
    lengths: list[int]
    starts: list[int]
    rewards: list[float]
    idx: list[int]


def td_loss(
    values: torch.Tensor,
    lengths: Sequence[int],
    starts: Sequence[int],
    rewards: torch.Tensor,
    gamma: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Exact token-level TD(0) squared error over [start:length] tokens."""
    loss = values.new_zeros(())
    n_terms = 0
    for b in range(values.size(0)):
        length, start = lengths[b], starts[b]
        if length == 0 or start >= length:
            continue
        v = values[b, start:length]
        if v.numel() > 1:
            deltas_inner = gamma * v[1:] - v[:-1]
            loss = loss + (deltas_inner**2).sum()
            n_terms += int(deltas_inner.numel())
        delta_eos = gamma * rewards[b] - v[-1]
        loss = loss + delta_eos**2
        n_terms += 1
    return loss, n_terms


def run_td_epoch(
    probe: MLPProbe,
    batches: Sequence[HiddenBatch],
    gamma: float,
    device: torch.device | str,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Run one epoch of TD(0) training or validation."""
    train = optimizer is not None
    probe.train(train)
    total_loss = 0.0
    total_terms = 0
    with torch.set_grad_enabled(train):
        for batch in batches:
            x = batch.hidden.to(device=device, dtype=torch.float32)
            values = probe(x)
            rewards = torch.tensor(batch.rewards, dtype=torch.float32, device=device)
            loss, n_terms = td_loss(values, batch.lengths, batch.starts, rewards, gamma=gamma)
            if n_terms == 0:
                continue
            mean_loss = loss / n_terms
            if train and optimizer is not None:
                optimizer.zero_grad()
                mean_loss.backward()
                optimizer.step()
            total_loss += float(loss.item())
            total_terms += n_terms
    return total_loss / max(total_terms, 1)


def train_value_probe(
    train_batches: Sequence[HiddenBatch],
    valid_batches: Sequence[HiddenBatch],
    input_dim: int,
    hidden_dim: int = 1024,
    epochs: int = 80,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    gamma: float = 1.0,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[MLPProbe, dict[str, float | int]]:
    """Train a TD(0) MLP value probe and return the best validation checkpoint."""
    torch.manual_seed(seed)
    probe = MLPProbe(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    last_train = 0.0

    for epoch in range(1, epochs + 1):
        last_train = run_td_epoch(probe, train_batches, gamma, device, optimizer=optimizer)
        val_loss = run_td_epoch(probe, valid_batches, gamma, device, optimizer=None)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    if best_state is not None:
        probe.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    probe.eval()
    return probe, {
        "best_epoch": best_epoch,
        "best_valid_td_loss": round(best_val, 6),
        "final_train_td_loss": round(last_train, 6),
    }


def neuron_importance(probe: MLPProbe) -> np.ndarray:
    """L1 norm of each input column of the probe's first linear layer."""
    return probe.first_linear.weight.data.abs().sum(dim=0).detach().cpu().numpy()


@torch.no_grad()
def score_last_token(
    probe: MLPProbe,
    batches: Sequence[HiddenBatch],
    device: torch.device | str,
) -> tuple[list[int], list[int], list[float]]:
    """Evaluate value prediction at the final prompt token (question-only)."""
    probe.eval()
    idx_out: list[int] = []
    rewards_out: list[int] = []
    scores_out: list[float] = []
    for batch in batches:
        x = batch.hidden.to(device=device, dtype=torch.float32)
        values = probe(x)
        for b in range(values.size(0)):
            length, start = batch.lengths[b], batch.starts[b]
            if length == 0 or start >= length:
                continue
            idx_out.append(batch.idx[b])
            rewards_out.append(int(round(batch.rewards[b])))
            scores_out.append(float(values[b, length - 1].item()))
    return idx_out, rewards_out, scores_out


def auc_with_bootstrap_std(
    labels: Sequence[int],
    scores: Sequence[float],
    seed: int = 0,
    n_bootstrap: int = 500,
) -> tuple[float | None, float | None]:
    """Compute ROC-AUC and bootstrap standard deviation."""
    if len(set(labels)) < 2:
        return None, None
    auc = float(roc_auc_score(labels, scores))
    labels_arr = np.asarray(labels)
    scores_arr = np.asarray(scores)
    rng = np.random.RandomState(seed)
    boot_aucs: list[float] = []
    for _ in range(n_bootstrap):
        sample = rng.choice(len(labels_arr), size=len(labels_arr), replace=True)
        if len(np.unique(labels_arr[sample])) < 2:
            continue
        boot_aucs.append(float(roc_auc_score(labels_arr[sample], scores_arr[sample])))
    std = float(np.std(boot_aucs)) if boot_aucs else 0.0
    return auc, std


def evaluate_pruning_curve(
    probe: MLPProbe,
    valid_q_batches: Sequence[HiddenBatch],
    prune_ratios: Sequence[float] = VALUE_PRUNE_RATIOS,
    device: torch.device | str = "cpu",
    seed: int = 0,
    n_bootstrap: int = 500,
    n_random_trials: int = 5,
) -> list[dict[str, float | int | None]]:
    """Measure Question-Only ROC-AUC when keeping top value neurons vs random neurons."""
    first_w = probe.first_linear.weight.data
    orig_w = first_w.clone()
    in_features = orig_w.shape[1]
    col_l1 = orig_w.abs().sum(dim=0)

    records: list[dict[str, float | int | None]] = []
    try:
        for ratio in prune_ratios:
            num_prune = int(ratio * in_features)
            num_kept = in_features - num_prune

            # 1. Value-kept (prune lowest L1 importance columns)
            w_val = orig_w.clone()
            if num_prune > 0:
                _, low_idx = torch.topk(col_l1, k=num_prune, largest=False)
                w_val[:, low_idx] = 0.0
            first_w.copy_(w_val)
            _, labels, scores = score_last_token(probe, valid_q_batches, device)
            val_auc, val_std = auc_with_bootstrap_std(
                labels, scores, seed=seed, n_bootstrap=n_bootstrap
            )

            # 2. Random-kept control (prune random columns, averaged over trials)
            rand_aucs: list[float] = []
            for t in range(n_random_trials):
                w_rand = orig_w.clone()
                if num_prune > 0:
                    perm = np.random.RandomState(seed + 1000 * t + num_prune).permutation(
                        in_features
                    )
                    drop_idx = torch.as_tensor(perm[:num_prune], device=orig_w.device)
                    w_rand[:, drop_idx] = 0.0
                first_w.copy_(w_rand)
                _, r_labels, r_scores = score_last_token(probe, valid_q_batches, device)
                if len(set(r_labels)) >= 2:
                    rand_aucs.append(float(roc_auc_score(r_labels, r_scores)))

            records.append(
                {
                    "prune_ratio": float(ratio),
                    "kept_neurons": int(num_kept),
                    "kept_pct": round(100.0 * num_kept / in_features, 2),
                    "value_auc": round(val_auc, 4) if val_auc is not None else None,
                    "value_auc_std": round(val_std, 4) if val_std is not None else None,
                    "random_auc_mean": round(float(np.mean(rand_aucs)), 4) if rand_aucs else None,
                    "random_auc_std": round(float(np.std(rand_aucs)), 4) if rand_aucs else None,
                }
            )
    finally:
        first_w.copy_(orig_w)

    return records


class NeuronAblationHook:
    """Context manager zeroing specified residual-stream coordinates at decoder layer output."""

    def __init__(self, model: nn.Module, layer_idx: int, neuron_indices: Sequence[int]) -> None:
        if layer_idx < 1:
            raise ValueError(f"layer_idx must be >= 1 (decoder block layer_idx - 1), got {layer_idx}")
        self.model = model
        self.layer_idx = layer_idx
        self.neuron_indices = list(neuron_indices)
        self._handle: torch.utils.hooks.RemovableHandle | None = None
        self._idx_tensor: torch.Tensor | None = None

    def _hook_fn(self, _module: nn.Module, _inputs: object, output: object) -> object:
        if not self.neuron_indices:
            return output

        def _zero_hidden(h: torch.Tensor) -> torch.Tensor:
            if self._idx_tensor is None or self._idx_tensor.device != h.device:
                self._idx_tensor = torch.tensor(self.neuron_indices, dtype=torch.long, device=h.device)
            cloned = h.clone()
            cloned[..., self._idx_tensor] = 0.0
            return cloned

        if isinstance(output, tuple):
            return (_zero_hidden(output[0]),) + output[1:]
        if isinstance(output, torch.Tensor):
            return _zero_hidden(output)
        raise TypeError(f"Unexpected decoder layer output type: {type(output).__name__}")

    def __enter__(self) -> NeuronAblationHook:
        layers = self.model.model.layers  # type: ignore[attr-defined]
        target_block = layers[self.layer_idx - 1]
        self._handle = target_block.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
