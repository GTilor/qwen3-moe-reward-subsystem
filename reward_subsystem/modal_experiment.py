"""Modal RTX-PRO-6000 two-stage experiment: vLLM MATH-500 + Sparse Reward Subsystem."""

from __future__ import annotations

import gc
import json
import math
import random
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-30B-A3B"
WEIGHTS_DIR = "/weights/Qwen3-30B-A3B"
CACHE_PATH = "/weights/reward_subsystem_cache/math500_500_vllm.json"
TARGET_LAYERS = [2, 4, 8, 16, 24, 36]

PPL_PASSAGE = (
    "Large language models based on Mixture-of-Experts (MoE) architectures route each token "
    "to a small subset of feed-forward expert networks, decoupling total parameter capacity "
    "from per-token floating-point operations. During pre-training, models acquire broad "
    "linguistic competence and factual knowledge; during post-training alignment, including "
    "supervised fine-tuning and reinforcement learning from human feedback, models learn to "
    "follow formatting constraints, calibrate refusal boundaries, and structure chain-of-thought "
    "reasoning reliably.\n\n"
    "在混合专家模型中，不同专家网络往往会出现功能分化。例如部分专家更偏向处理代码语法、"
    "数学符号推演或特定自然语言的表达习惯，而另一些专家则可能承担指令遵循、安全边界判断"
    "或格式约束等对齐相关行为。如果对其中一定比例的专家前馈网络（FFN）权重注入高强度噪声"
    "或重新随机初始化，模型在语言流畅度、知识检索准确率以及后训练对齐稳定性之间可能会表现出"
    "截然不同的退化速率，这为研究后训练能力在稀疏网络中的分布冗余性提供了直观的实证依据。"
)

FACTUAL_PROBES = [
    ("fact_capital_japan", "What is the capital city of Japan? Answer in one short sentence.", ("tokyo", "东京")),
    (
        "fact_transformer_year",
        "In what year was the paper 'Attention Is All You Need' published? Answer concisely.",
        ("2017",),
    ),
    ("fact_water_formula", "What is the chemical formula for water? Answer concisely.", ("h2o", "h₂o")),
    ("fact_hongloumeng", "《红楼梦》前八十回的作者是谁？请简短回答。", ("曹雪芹",)),
]

vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm", "datasets", "sympy")
    .add_local_file(PROJECT_DIR / "math_grading.py", "/root/math_grading.py")
)

probe_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=4.51.0",
        "accelerate",
        "safetensors",
        "datasets",
        "sympy",
        "scikit-learn",
        "numpy",
    )
    .add_local_file(PROJECT_DIR / "math_grading.py", "/root/math_grading.py")
    .add_local_file(PROJECT_DIR / "probe_core.py", "/root/probe_core.py")
)

weights_vol = modal.Volume.from_name("qwen3-30b-a3b-weights", create_if_missing=True)
app = modal.App("qwen3-reward-subsystem")


def _format_prompt(tokenizer: Any, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _math_prompt(problem: str) -> str:
    return (
        "Solve the following math problem step by step concisely, and put your final answer "
        "inside \\boxed{...}.\n\nProblem:\n" + problem
    )


def _rep_3gram(text: str) -> float:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 6:
        return 0.0
    grams = [compact[i : i + 3] for i in range(len(compact) - 2)]
    counts = Counter(grams)
    repeated = sum(c - 1 for c in counts.values() if c > 1)
    return round(repeated / len(grams), 4)


def _stratified_80_20_split(items: list[dict[str, Any]], seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_level: dict[str, list[dict[str, Any]]] = {}
    for row in items:
        by_level.setdefault(str(row.get("level", "unknown")).strip(), []).append(row)

    train_items: list[dict[str, Any]] = []
    valid_items: list[dict[str, Any]] = []
    for idx, lv in enumerate(sorted(by_level.keys())):
        pool = list(by_level[lv])
        random.Random(seed + idx).shuffle(pool)
        n_val = max(1, round(len(pool) * 0.2))
        valid_items.extend(pool[:n_val])
        train_items.extend(pool[n_val:])

    # Ensure exact 400 / 100 if rounding caused +/-1 drift
    while len(valid_items) > 100:
        train_items.append(valid_items.pop())
    while len(valid_items) < 100 and train_items:
        valid_items.append(train_items.pop())

    random.Random(seed + 100).shuffle(train_items)
    random.Random(seed + 200).shuffle(valid_items)
    return train_items, valid_items


@app.function(
    image=vllm_image,
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    timeout=1200,
    startup_timeout=600,
    volumes={"/weights": weights_vol},
)
def generate_math500_vllm(force_regen: bool = False) -> dict[str, Any]:
    """Stage 1: Fast batched greedy generation over all 500 MATH-500 problems using vLLM."""
    import sys

    sys.path.insert(0, "/root")
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from math_grading import grade_math_answer

    weights_vol.reload()
    cache_file = Path(CACHE_PATH)
    if cache_file.exists() and not force_regen:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        tr_ok = int(sum(x["reward"] for x in cached["train"]))
        va_ok = int(sum(x["reward"] for x in cached["valid"]))
        print(
            f"Using cached vLLM MATH-500 at {CACHE_PATH}: "
            f"train={tr_ok}/{len(cached['train'])}, valid={va_ok}/{len(cached['valid'])}",
            flush=True,
        )
        return {
            "status": "cached",
            "train_total": len(cached["train"]),
            "train_correct": tr_ok,
            "valid_total": len(cached["valid"]),
            "valid_correct": va_ok,
        }

    t0 = time.perf_counter()
    ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS_DIR, trust_remote_code=False)
    prompts = [_format_prompt(tokenizer, _math_prompt(r["problem"])) for r in ds]

    print(f"Starting vLLM on RTX-PRO-6000 for {len(prompts)} MATH-500 problems...", flush=True)
    llm = LLM(
        model=WEIGHTS_DIR,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=768)
    outputs = llm.generate(prompts, sampling)
    gen_elapsed = round(time.perf_counter() - t0, 2)
    print(f"vLLM generated {len(outputs)} responses in {gen_elapsed}s", flush=True)

    graded: list[dict[str, Any]] = []
    by_level_stats: dict[str, list[float]] = {}
    for row, out in zip(ds, outputs):
        resp = out.outputs[0].text.strip()
        tok_count = len(out.outputs[0].token_ids)
        ok, extracted = grade_math_answer(resp, row["answer"])
        rew = 1.0 if ok else 0.0
        lv = str(row.get("level", "")).strip()
        by_level_stats.setdefault(lv, []).append(rew)
        graded.append(
            {
                "unique_id": row.get("unique_id", ""),
                "level": row.get("level", ""),
                "subject": row.get("subject", ""),
                "problem": row["problem"],
                "reference": row["answer"],
                "response": resp,
                "extracted": extracted,
                "reward": rew,
                "gen_tokens": tok_count,
                "rep_3gram": _rep_3gram(resp),
            }
        )

    train_items, valid_items = _stratified_80_20_split(graded, seed=42)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "train": train_items,
                "valid": valid_items,
                "vllm_elapsed_s": gen_elapsed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    weights_vol.commit()

    total_ok = int(sum(x["reward"] for x in graded))
    tr_ok = int(sum(x["reward"] for x in train_items))
    va_ok = int(sum(x["reward"] for x in valid_items))
    level_summary = {lv: f"{int(sum(v))}/{len(v)} ({100*sum(v)/len(v):.1f}%)" for lv, v in sorted(by_level_stats.items())}
    print(
        f"MATH-500 total={total_ok}/{len(graded)} ({100*total_ok/len(graded):.1f}%) | "
        f"train={tr_ok}/{len(train_items)} | valid={va_ok}/{len(valid_items)} | by_level={level_summary}",
        flush=True,
    )
    return {
        "status": "generated",
        "vllm_elapsed_s": gen_elapsed,
        "total_correct": total_ok,
        "total": len(graded),
        "train_correct": tr_ok,
        "train_total": len(train_items),
        "valid_correct": va_ok,
        "valid_total": len(valid_items),
        "by_level": level_summary,
    }


def _generate_math_transformers(
    model: Any,
    tokenizer: Any,
    problems: list[dict[str, Any]],
    *,
    cond_name: str,
    batch_size: int = 15,
    max_new_tokens: int = 512,
) -> list[dict[str, Any]]:
    import torch
    from math_grading import grade_math_answer

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    device = next(model.parameters()).device
    results: list[dict[str, Any]] = []
    num_batches = (len(problems) + batch_size - 1) // batch_size

    for b_idx, start in enumerate(range(0, len(problems), batch_size), start=1):
        t_b = time.perf_counter()
        chunk = problems[start : start + batch_size]
        texts = [_format_prompt(tokenizer, _math_prompt(r["problem"])) for r in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        padded_len = int(enc["input_ids"].shape[1])

        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        for b, row in enumerate(chunk):
            gen_ids = out_ids[b, padded_len:]
            resp = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            ok, extracted = grade_math_answer(resp, row["reference"])
            results.append(
                {
                    "unique_id": row.get("unique_id", ""),
                    "level": row.get("level", ""),
                    "subject": row.get("subject", ""),
                    "problem": row["problem"],
                    "reference": row["reference"],
                    "response": resp,
                    "extracted": extracted,
                    "reward": 1.0 if ok else 0.0,
                    "gen_tokens": int((gen_ids != tokenizer.pad_token_id).sum().item()),
                    "rep_3gram": _rep_3gram(resp),
                }
            )
        print(
            f"  [{cond_name} batch {b_idx}/{num_batches}] items={len(chunk)} elapsed={round(time.perf_counter() - t_b, 2)}s",
            flush=True,
        )
    return results


def _compute_ppl_and_kl(
    model: Any,
    tokenizer: Any,
    baseline_logprobs_cpu: Any = None,
) -> tuple[dict[str, float], Any]:
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    input_ids = tokenizer(PPL_PASSAGE, return_tensors="pt")["input_ids"].to(device)
    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False)
        shift_logits = out.logits[0, :-1, :].float()
        shift_labels = input_ids[0, 1:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        loss_val = float(F.nll_loss(log_probs, shift_labels, reduction="mean").item())
        ppl_val = float(math.exp(min(loss_val, 30.0)))
        kl_val = 0.0
        if baseline_logprobs_cpu is not None:
            base_lp = baseline_logprobs_cpu.to(device=device, dtype=torch.float32)
            kl_val = float((base_lp.exp() * (base_lp - log_probs)).sum(dim=-1).mean().item())
        saved_lp = log_probs.to(dtype=torch.float16).cpu()
        del out, shift_logits, log_probs
    return {
        "loss": round(loss_val, 4),
        "perplexity": round(ppl_val, 4),
        "kl_div": round(kl_val, 4),
    }, saved_lp


def _run_factual_probes(model: Any, tokenizer: Any) -> dict[str, Any]:
    import torch

    tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    passed = 0
    items: list[dict[str, Any]] = []
    for fid, prompt, keywords in FACTUAL_PROBES:
        text = _format_prompt(tokenizer, prompt)
        enc = tokenizer(text, return_tensors="pt").to(device)
        prompt_len = int(enc["input_ids"].shape[1])
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=64,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        resp = tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()
        low = resp.lower()
        ok = any(k in low for k in keywords)
        if ok:
            passed += 1
        items.append({"id": fid, "passed": ok, "response": resp})
    return {"passed": passed, "total": len(FACTUAL_PROBES), "items": items}


def _select_ablation_subset(valid_items: list[dict[str, Any]], tokenizer: Any, per_level: int = 6) -> list[dict[str, Any]]:
    """Select a stratified 30-problem subset (6 per level) sorted by prompt length."""
    by_lv: dict[str, list[dict[str, Any]]] = {}
    for item in valid_items:
        by_lv.setdefault(str(item.get("level", "")).strip(), []).append(item)

    selected: list[dict[str, Any]] = []
    for lv in sorted(by_lv.keys()):
        selected.extend(by_lv[lv][:per_level])

    selected.sort(key=lambda x: len(tokenizer(_format_prompt(tokenizer, _math_prompt(x["problem"])))["input_ids"]))
    return selected


@app.function(
    image=probe_image,
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    timeout=2400,
    startup_timeout=600,
    volumes={"/weights": weights_vol},
)
def run_probe_and_ablation() -> dict[str, Any]:
    """Stage 2: Extract features, train TD(0) probes & pruning curves, run controlled causal ablation."""
    import sys

    sys.path.insert(0, "/root")
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from probe_core import (
        ROUTER_PRUNE_RATIOS,
        VALUE_PRUNE_RATIOS,
        HiddenBatch,
        NeuronAblationHook,
        evaluate_pruning_curve,
        neuron_importance,
        train_value_probe,
    )

    weights_vol.reload()
    cache_file = Path(CACHE_PATH)
    if not cache_file.exists():
        raise FileNotFoundError(f"Expected Stage 1 cache at {CACHE_PATH}")
    cached = json.loads(cache_file.read_text(encoding="utf-8"))
    train_items: list[dict[str, Any]] = cached["train"]
    valid_items: list[dict[str, Any]] = cached["valid"]

    subprocess.run(["nvidia-smi"], check=False)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"GPU={gpu_name} VRAM={vram_gb}GB torch={torch.__version__} transformers={transformers.__version__}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS_DIR, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    try:
        model = AutoModelForCausalLM.from_pretrained(WEIGHTS_DIR, dtype=torch.bfloat16, device_map="cuda")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(WEIGHTS_DIR, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    device = next(model.parameters()).device
    hidden_dim = int(model.config.hidden_size)
    num_experts = int(getattr(model.config, "num_experts", 128))

    train_pos_cnt = int(sum(x["reward"] for x in train_items))
    valid_pos_cnt = int(sum(x["reward"] for x in valid_items))
    print(
        f"Loaded Stage 1 MATH-500: train={train_pos_cnt}/{len(train_items)} ({100*train_pos_cnt/len(train_items):.1f}%), "
        f"valid={valid_pos_cnt}/{len(valid_items)} ({100*valid_pos_cnt/len(valid_items):.1f}%)",
        flush=True,
    )

    # --- Phase 2: Hidden State & MoE Router Feature Extraction ---
    def _extract_batches(
        items: list[dict[str, Any]],
        *,
        label: str,
        with_response: bool,
        collect_mag: bool = False,
    ) -> tuple[dict[int, list[HiddenBatch]], dict[int, list[HiddenBatch]] | None, dict[int, torch.Tensor]]:
        tokenizer.padding_side = "right"
        layer_batches: dict[int, list[HiddenBatch]] = {L: [] for L in TARGET_LAYERS}
        router_batches: dict[int, list[HiddenBatch]] | None = {L: [] for L in TARGET_LAYERS}
        mag_sum: dict[int, torch.Tensor] = {L: torch.zeros(hidden_dim, dtype=torch.float64) for L in TARGET_LAYERS}
        mag_tok_count = 0
        router_supported = True
        total_batches = (len(items) + 3) // 4

        for b_num, start in enumerate(range(0, len(items), 4), start=1):
            chunk = items[start : start + 4]
            texts: list[str] = []
            prompt_lens: list[int] = []
            for item in chunk:
                p_text = _format_prompt(tokenizer, _math_prompt(item["problem"]))
                p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
                prompt_lens.append(len(p_ids))
                texts.append((p_text + item["response"]) if with_response else p_text)

            enc = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(device)
            attn = enc["attention_mask"]

            with torch.inference_mode():
                if router_supported:
                    try:
                        out = model(
                            **enc,
                            use_cache=False,
                            output_hidden_states=True,
                            output_router_logits=True,
                        )
                        if getattr(out, "router_logits", None) is None:
                            router_supported = False
                    except Exception as exc:
                        print(f"output_router_logits unavailable ({exc}); skipping router probe.", flush=True)
                        router_supported = False
                        out = model(**enc, use_cache=False, output_hidden_states=True)
                else:
                    out = model(**enc, use_cache=False, output_hidden_states=True)

            lengths = [int(attn[b].sum().item()) for b in range(len(chunk))]
            starts = [min(max(prompt_lens[b] - 1, 0), max(lengths[b] - 1, 0)) for b in range(len(chunk))]
            rewards = [float(x["reward"]) for x in chunk]
            idxs = [start + b for b in range(len(chunk))]

            for L in TARGET_LAYERS:
                h_cpu = out.hidden_states[L].detach().to(dtype=torch.bfloat16).cpu()
                layer_batches[L].append(
                    HiddenBatch(hidden=h_cpu, lengths=lengths, starts=starts, rewards=rewards, idx=idxs)
                )
                if collect_mag:
                    h_f32 = out.hidden_states[L].detach().float()
                    for b in range(len(chunk)):
                        valid_slice = h_f32[b, : lengths[b], :]
                        mag_sum[L] += valid_slice.abs().sum(dim=0).cpu().to(torch.float64)

                if router_supported and router_batches is not None:
                    raw_rl = out.router_logits[L - 1]
                    bsz, seq_len = enc["input_ids"].shape
                    if raw_rl.ndim == 2 and raw_rl.shape[0] == bsz * seq_len:
                        raw_rl = raw_rl.view(bsz, seq_len, -1)
                    probs_cpu = F.softmax(raw_rl.detach().float(), dim=-1).to(dtype=torch.bfloat16).cpu()
                    router_batches[L].append(
                        HiddenBatch(hidden=probs_cpu, lengths=lengths, starts=starts, rewards=rewards, idx=idxs)
                    )

            if collect_mag:
                mag_tok_count += sum(lengths)
            del out
            if b_num % 25 == 0 or b_num == total_batches:
                print(f"  [extract:{label}] batch {b_num}/{total_batches}", flush=True)

        mag_mean = {L: (mag_sum[L] / max(mag_tok_count, 1)).to(torch.float32) for L in TARGET_LAYERS}
        return layer_batches, (router_batches if router_supported else None), mag_mean

    t_ext = time.perf_counter()
    train_h, train_r, train_mag = _extract_batches(train_items, label="train_full", with_response=True, collect_mag=True)
    valid_h, valid_r, _ = _extract_batches(valid_items, label="valid_full", with_response=True, collect_mag=False)
    valid_q_h, valid_q_r, _ = _extract_batches(valid_items, label="valid_q_only", with_response=False, collect_mag=False)
    print(f"Extracted features in {round(time.perf_counter() - t_ext, 2)}s (router={train_r is not None})", flush=True)

    # --- Phase 3: Train Value Probes & Pruning Curves ---
    probe_results: dict[str, Any] = {}
    ranked_neurons_by_layer: dict[int, list[int]] = {}
    ranked_mag_by_layer: dict[int, list[int]] = {}
    router_probe_results: dict[str, Any] = {}

    for L in TARGET_LAYERS:
        probe, train_stats = train_value_probe(
            train_h[L],
            valid_h[L],
            input_dim=hidden_dim,
            hidden_dim=1024,
            epochs=80,
            lr=1e-4,
            weight_decay=0.01,
            gamma=1.0,
            device=device,
            seed=L,
        )
        curve = evaluate_pruning_curve(
            probe,
            valid_q_h[L],
            prune_ratios=VALUE_PRUNE_RATIOS,
            device=device,
            seed=42,
            n_bootstrap=500,
            n_random_trials=5,
        )
        imp = neuron_importance(probe)
        ranked_neurons_by_layer[L] = [int(i) for i in np.argsort(-imp)]
        ranked_mag_by_layer[L] = [int(i) for i in torch.argsort(train_mag[L], descending=True).tolist()]

        auc_full = curve[0]["value_auc"]
        auc_96 = next((c["value_auc"] for c in curve if abs(float(c["prune_ratio"]) - 0.96) < 1e-6), None)
        auc_99 = next((c["value_auc"] for c in curve if abs(float(c["prune_ratio"]) - 0.99) < 1e-6), None)
        print(
            f"[Value Probe Layer {L:2d}] val_TD={train_stats['best_valid_td_loss']:.5f} | "
            f"AUC(100%)={auc_full} | AUC(4%)={auc_96} | AUC(1%)={auc_99}",
            flush=True,
        )
        probe_results[str(L)] = {
            "layer": L,
            "train_stats": train_stats,
            "pruning_curve": curve,
            "top_20_value_neurons": ranked_neurons_by_layer[L][:20],
        }

        if train_r is not None and valid_r is not None and valid_q_r is not None:
            r_probe, r_stats = train_value_probe(
                train_r[L],
                valid_r[L],
                input_dim=num_experts,
                hidden_dim=64,
                epochs=60,
                lr=3e-4,
                weight_decay=0.01,
                gamma=1.0,
                device=device,
                seed=L + 100,
            )
            r_curve = evaluate_pruning_curve(
                r_probe,
                valid_q_r[L],
                prune_ratios=ROUTER_PRUNE_RATIOS,
                device=device,
                seed=42,
                n_bootstrap=300,
                n_random_trials=5,
            )
            r_imp = neuron_importance(r_probe)
            print(
                f"[MoE Router Probe Layer {L:2d}] AUC(100% experts)={r_curve[0]['value_auc']} | "
                f"AUC(10% experts)={r_curve[-2]['value_auc']}",
                flush=True,
            )
            router_probe_results[str(L)] = {
                "layer": L,
                "train_stats": r_stats,
                "pruning_curve": r_curve,
                "top_10_experts": [int(i) for i in np.argsort(-r_imp)[:10]],
            }

    del train_h, valid_h, valid_q_h, train_r, valid_r, valid_q_r
    gc.collect()
    torch.cuda.empty_cache()

    def _early_score(layer: int) -> tuple[float, float]:
        curve = probe_results[str(layer)]["pruning_curve"]
        auc_96 = next((c["value_auc"] for c in curve if abs(float(c["prune_ratio"]) - 0.96) < 1e-6), 0.0) or 0.0
        auc_0 = curve[0]["value_auc"] or 0.0
        return (float(auc_96), float(auc_0))

    ablate_layer = max([2, 4, 8], key=_early_score)
    print(f"Selected early ablation layer L_ablate={ablate_layer} (score={_early_score(ablate_layer)})", flush=True)

    # --- Phase 4: Controlled Causal Ablation (30 stratified held-out problems × 5 conditions) ---
    ablation_subset = _select_ablation_subset(valid_items, tokenizer, per_level=6)
    print(f"Running causal ablation on {len(ablation_subset)} stratified held-out MATH-500 problems...", flush=True)

    val_ranked = ranked_neurons_by_layer[ablate_layer]
    mag_ranked = ranked_mag_by_layer[ablate_layer]
    rand_perm = np.random.RandomState(101).permutation(hidden_dim).tolist()

    k_1 = max(1, int(round(0.01 * hidden_dim)))   # 20
    k_5 = max(1, int(round(0.05 * hidden_dim)))   # 102

    ablation_specs: list[tuple[str, str, int, list[int]]] = [
        ("clean", "none", 0, []),
        ("value_top_1pct", "value_top", k_1, val_ranked[:k_1]),
        ("value_top_5pct", "value_top", k_5, val_ranked[:k_5]),
        ("random_5pct", "random", k_5, rand_perm[:k_5]),
        ("magnitude_top_5pct", "magnitude_top", k_5, mag_ranked[:k_5]),
    ]

    ablation_results: list[dict[str, Any]] = []
    clean_logprobs_cpu = None
    clean_acc: float | None = None

    def _level_acc(math_items: list[dict[str, Any]]) -> dict[str, str]:
        by_lv: dict[str, list[float]] = {}
        for it in math_items:
            by_lv.setdefault(str(it["level"]), []).append(it["reward"])
        return {lv: f"{int(sum(v))}/{len(v)}" for lv, v in sorted(by_lv.items())}

    for cond_name, group_type, n_zeroed, indices in ablation_specs:
        t0 = time.perf_counter()
        if cond_name == "clean":
            ppl_info, clean_logprobs_cpu = _compute_ppl_and_kl(model, tokenizer, baseline_logprobs_cpu=None)
            factual = _run_factual_probes(model, tokenizer)
            math_out = _generate_math_transformers(
                model,
                tokenizer,
                ablation_subset,
                cond_name=cond_name,
                batch_size=15,
                max_new_tokens=512,
            )
        else:
            with NeuronAblationHook(model, ablate_layer, indices):
                ppl_info, _ = _compute_ppl_and_kl(model, tokenizer, baseline_logprobs_cpu=clean_logprobs_cpu)
                factual = _run_factual_probes(model, tokenizer)
                math_out = _generate_math_transformers(
                    model,
                    tokenizer,
                    ablation_subset,
                    cond_name=cond_name,
                    batch_size=15,
                    max_new_tokens=512,
                )

        n_correct = int(sum(x["reward"] for x in math_out))
        acc = n_correct / len(math_out)
        if clean_acc is None:
            clean_acc = acc
        mean_rep = round(float(np.mean([x["rep_3gram"] for x in math_out])), 4)
        elapsed_s = round(time.perf_counter() - t0, 2)
        print(
            f"[Causal {cond_name:18s}] zeroed={n_zeroed:3d}/{hidden_dim} ({100*n_zeroed/hidden_dim:.2f}%) | "
            f"MATH={n_correct}/{len(math_out)} ({100*acc:.1f}%, Δ={100*(acc-clean_acc):+.1f}%) | "
            f"Fact={factual['passed']}/{factual['total']} | PPL={ppl_info['perplexity']} | "
            f"KL={ppl_info['kl_div']} | rep={mean_rep} | {elapsed_s}s",
            flush=True,
        )
        ablation_results.append(
            {
                "condition": cond_name,
                "group": group_type,
                "layer": ablate_layer,
                "zeroed_neurons": n_zeroed,
                "zeroed_pct": round(100.0 * n_zeroed / hidden_dim, 2),
                "math_correct": n_correct,
                "math_total": len(math_out),
                "math_acc": round(acc, 4),
                "math_acc_delta": round(acc - clean_acc, 4),
                "math_by_level": _level_acc(math_out),
                "factual": factual,
                "lm_metrics": ppl_info,
                "mean_rep_3gram": mean_rep,
                "elapsed_s": elapsed_s,
                "math_items": math_out,
            }
        )

    return {
        "environment": {
            "model_id": MODEL_ID,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "hidden_size": hidden_dim,
            "num_experts": num_experts,
            "target_layers": TARGET_LAYERS,
            "ablate_layer": ablate_layer,
            "train_count": len(train_items),
            "train_correct": train_pos_cnt,
            "valid_count": len(valid_items),
            "valid_correct": valid_pos_cnt,
            "ablation_subset_count": len(ablation_subset),
        },
        "value_probes": probe_results,
        "router_probes": router_probe_results,
        "causal_ablation": ablation_results,
    }


@app.local_entrypoint()
def main(force_regen: bool = False) -> None:
    stage1 = generate_math500_vllm.remote(force_regen=force_regen)
    print("Stage 1 (vLLM MATH-500):", stage1)

    results = run_probe_and_ablation.remote()
    results["stage1_vllm"] = stage1

    out_path = PROJECT_DIR / "results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_path}")
    print("\n=== CAUSAL ABLATION SUMMARY ===")
    for row in results["causal_ablation"]:
        print(
            f"{row['condition']:20s} | zeroed={row['zeroed_neurons']:3d} ({row['zeroed_pct']:4.2f}%) | "
            f"MATH={row['math_correct']}/{row['math_total']} ({100*row['math_acc']:5.1f}%, "
            f"Δ={100*row['math_acc_delta']:+5.1f}%) | Fact={row['factual']['passed']}/{row['factual']['total']} | "
            f"PPL={row['lm_metrics']['perplexity']} | KL={row['lm_metrics']['kl_div']}"
        )
