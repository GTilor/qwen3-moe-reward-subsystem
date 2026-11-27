"""Modal runner and on-demand A/B playground for Qwen3-30B-A3B expert perturbation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-30B-A3B"
WEIGHTS_DIR = "/weights/Qwen3-30B-A3B"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=4.51.0",
        "accelerate",
        "safetensors",
        "huggingface_hub",
        "fastapi[standard]",
    )
    .add_local_file(PROJECT_DIR / "perturbation.py", "/root/perturbation.py")
    .add_local_file(PROJECT_DIR / "eval_suite.py", "/root/eval_suite.py")
)

weights_vol = modal.Volume.from_name("qwen3-30b-a3b-weights", create_if_missing=True)
app = modal.App("qwen3-30b-a3b-perturb", image=image)


def _weights_complete(target_dir: Path) -> bool:
    index_path = target_dir / "model.safetensors.index.json"
    if not index_path.exists():
        return False
    try:
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        if not weight_map:
            return False
        shard_files = set(weight_map.values())
        return all((target_dir / shard).exists() for shard in shard_files)
    except Exception:
        return False


def _load_model_and_tokenizer(model_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.bfloat16,
            device_map="cuda",
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )
    model.eval()
    return model, tokenizer


@app.function(
    cpu=8,
    memory=16384,
    timeout=1800,
    volumes={"/weights": weights_vol},
)
def download_weights() -> dict[str, Any]:
    """Idempotently download Qwen/Qwen3-30B-A3B weights to the persistent Volume on CPU."""
    from huggingface_hub import snapshot_download

    target_dir = Path(WEIGHTS_DIR)
    if _weights_complete(target_dir):
        print(f"Weights already present and verified at {WEIGHTS_DIR}; skipping download.")
        return {"status": "cached", "path": WEIGHTS_DIR}

    target_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Downloading {MODEL_ID} into {WEIGHTS_DIR} on CPU...")
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=WEIGHTS_DIR,
    )

    cache_dir = target_dir / ".cache"
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    if not _weights_complete(target_dir):
        raise RuntimeError(f"Download completed but shard verification failed in {WEIGHTS_DIR}")

    weights_vol.commit()
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"Download & volume commit finished in {elapsed}s.")
    return {"status": "downloaded", "path": WEIGHTS_DIR, "elapsed_s": elapsed}


@app.function(
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    timeout=2400,
    startup_timeout=600,
    volumes={"/weights": weights_vol},
)
def run_ab_benchmark() -> dict[str, Any]:
    """Load Qwen3-30B-A3B once on RTX-PRO-6000 and evaluate 4 perturbation conditions."""
    import sys

    sys.path.insert(0, "/root")
    import torch
    import transformers
    from eval_suite import evaluate_condition
    from perturbation import MoEExpertPerturber

    subprocess.run(["nvidia-smi"], check=False)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(
        f"GPU={gpu_name} VRAM={vram_gb}GB torch={torch.__version__} transformers={transformers.__version__}",
        flush=True,
    )

    t_load = time.perf_counter()
    model, tokenizer = _load_model_and_tokenizer(WEIGHTS_DIR)
    perturber = MoEExpertPerturber(model)
    print(
        f"Loaded model in {round(time.perf_counter() - t_load, 2)}s | "
        f"layout={perturber.layout} layers={perturber.num_layers} "
        f"experts/layer={perturber.num_experts_per_layer}",
        flush=True,
    )

    specs = [
        ("baseline", {"mode": "baseline", "ratio": 0.0, "sigma": 0.0}),
        ("noise_15pct_s0.3", {"mode": "gaussian_noise", "ratio": 0.15, "sigma": 0.3}),
        ("noise_15pct_s1.0", {"mode": "gaussian_noise", "ratio": 0.15, "sigma": 1.0}),
        ("reinit_15pct", {"mode": "reinit", "ratio": 0.15, "sigma": 1.0}),
    ]

    conditions: list[dict[str, Any]] = []
    baseline_logprobs_cpu = None

    for cond_name, params in specs:
        print(f"=== Running condition: {cond_name} ({params}) ===", flush=True)
        perturb_info = perturber.apply(
            mode=params["mode"],
            ratio=params["ratio"],
            sigma=params["sigma"],
            select_seed=42,
            noise_seed=1234,
        )
        print(f"Perturb stats: {perturb_info}", flush=True)
        record, logprobs_cpu = evaluate_condition(
            model,
            tokenizer,
            cond_name,
            perturb_info,
            baseline_logprobs_cpu=baseline_logprobs_cpu,
        )
        if baseline_logprobs_cpu is None:
            baseline_logprobs_cpu = logprobs_cpu
        conditions.append(record)
        print(
            f"Finished {cond_name}: pass={record['summary']['overall_pass']} "
            f"PPL={record['lm_metrics']['perplexity']} "
            f"KL={record['lm_metrics']['kl_div_from_baseline']} "
            f"rep={record['summary']['mean_rep_3gram']}",
            flush=True,
        )

    perturber.restore()
    return {
        "environment": {
            "model_id": MODEL_ID,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "expert_layout": perturber.layout,
            "num_layers": perturber.num_layers,
            "num_experts_per_layer": perturber.num_experts_per_layer,
            "total_model_params": perturber.total_model_params,
            "total_expert_params": perturber.total_expert_params,
        },
        "conditions": conditions,
    }


_PLAYGROUND_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Qwen3-30B-A3B MoE 15% 扰动 A/B 实验室</title>
  <style>
    :root { color-scheme: dark; --bg: #0f1117; --card: #171a23; --border: #2a2f3d; --accent: #4f8cff; --text: #e8ecf4; --muted: #9aa4b2; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
    .wrap { max-width: 1120px; margin: 0 auto; padding: 24px 16px 48px; }
    h1 { font-size: 20px; margin: 0 0 6px; }
    .sub { color: var(--muted); font-size: 13px; margin-bottom: 18px; }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
    .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: end; margin-bottom: 12px; }
    label { display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--muted); }
    select, input, textarea { background: #0b0d12; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; font-size: 13px; }
    textarea { width: 100%; box-sizing: border-box; min-height: 92px; resize: vertical; }
    button { background: var(--accent); color: #fff; border: 0; border-radius: 6px; padding: 9px 16px; font-size: 13px; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.55; cursor: wait; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
    pre { white-space: pre-wrap; word-break: break-word; background: #0b0d12; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-size: 13px; line-height: 1.5; min-height: 160px; margin: 8px 0 0; }
    .meta { font-size: 12px; color: var(--muted); margin-top: 4px; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Qwen3-30B-A3B 专家 FFN 扰动 A/B 对照实验台</h1>
    <div class="sub">左侧为干净模型（Baseline），右侧为实时按选定比例与方式破坏专家 FFN 后的输出。</div>
    <div class="panel">
      <div class="row">
        <label>扰动方式
          <select id="mode">
            <option value="gaussian_noise" selected>高斯噪声 (gaussian_noise)</option>
            <option value="reinit">随机重初始化 (reinit)</option>
          </select>
        </label>
        <label>扰动专家比例 (0 ~ 0.30)
          <input id="ratio" type="number" step="0.01" min="0" max="0.30" value="0.15" />
        </label>
        <label>噪声强度 sigma
          <input id="sigma" type="number" step="0.1" min="0" max="5" value="1.0" />
        </label>
        <label>最大生成 tokens
          <input id="max_tokens" type="number" step="32" min="32" max="1024" value="256" />
        </label>
        <label style="flex-direction: row; align-items: center; gap: 6px; padding-bottom: 8px;">
          <input id="thinking" type="checkbox" /> 启用 Thinking 模式
        </label>
        <button id="runBtn" onclick="runCompare()">一键 A/B 对比</button>
      </div>
      <textarea id="prompt" placeholder="输入测试 Prompt...">请给出刚好3条学习建议，每条一行，每条不超过15个字，且全文绝对不能出现“的”字。</textarea>
    </div>
    <div class="grid">
      <div class="panel">
        <strong>A · Baseline（未修改）</strong>
        <div class="meta" id="metaA">-</div>
        <pre id="outA">等待运行...</pre>
      </div>
      <div class="panel">
        <strong>B · 扰动后模型</strong>
        <div class="meta" id="metaB">-</div>
        <pre id="outB">等待运行...</pre>
      </div>
    </div>
  </div>
  <script>
    async function runCompare() {
      const btn = document.getElementById('runBtn');
      btn.disabled = true;
      document.getElementById('outA').textContent = '生成中...';
      document.getElementById('outB').textContent = '生成中...';
      try {
        const resp = await fetch('/api/compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            prompt: document.getElementById('prompt').value,
            mode: document.getElementById('mode').value,
            ratio: parseFloat(document.getElementById('ratio').value),
            sigma: parseFloat(document.getElementById('sigma').value),
            max_tokens: parseInt(document.getElementById('max_tokens').value, 10),
            enable_thinking: document.getElementById('thinking').checked
          })
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || JSON.stringify(data));
        document.getElementById('outA').textContent = data.baseline.response;
        document.getElementById('metaA').textContent = `tokens=${data.baseline.tokens} | ${data.baseline.elapsed_s}s`;
        document.getElementById('outB').textContent = data.perturbed.response;
        const p = data.perturbed.stats;
        document.getElementById('metaB').textContent =
          `experts=${p.perturbed_experts}/${p.total_experts} (${p.perturbed_expert_param_pct}%) | rel_L2=${p.mean_rel_l2_delta} | tokens=${data.perturbed.tokens} | ${data.perturbed.elapsed_s}s`;
      } catch (err) {
        document.getElementById('outB').textContent = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


@app.cls(
    gpu="RTX-PRO-6000",
    cpu=8,
    memory=65536,
    scaledown_window=120,
    min_containers=0,
    startup_timeout=600,
    timeout=600,
    volumes={"/weights": weights_vol},
)
@modal.concurrent(max_inputs=1)
class InteractivePlayground:
    """On-demand interactive Web UI and OpenAI-compatible endpoint for A/B testing."""

    @modal.enter()
    def load(self) -> None:
        import sys

        sys.path.insert(0, "/root")
        from perturbation import MoEExpertPerturber

        self.model, self.tokenizer = _load_model_and_tokenizer(WEIGHTS_DIR)
        self.perturber = MoEExpertPerturber(self.model)

    @modal.asgi_app()
    def web(self):
        import sys

        sys.path.insert(0, "/root")
        from eval_suite import generate_response
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse
        from pydantic import BaseModel, Field

        web_app = FastAPI(title="Qwen3-30B-A3B Perturbation Playground")

        class CompareRequest(BaseModel):
            prompt: str
            mode: str = "gaussian_noise"
            ratio: float = Field(default=0.15, ge=0.0, le=0.30)
            sigma: float = Field(default=1.0, ge=0.0, le=5.0)
            max_tokens: int = Field(default=256, ge=1, le=2048)
            enable_thinking: bool = False

        class ChatCompletionRequest(BaseModel):
            model: str = MODEL_ID
            messages: list[dict[str, Any]]
            max_tokens: int = Field(default=256, ge=1, le=2048)
            enable_thinking: bool = False
            perturb_mode: str = "baseline"
            perturb_ratio: float = Field(default=0.15, ge=0.0, le=0.30)
            perturb_sigma: float = Field(default=1.0, ge=0.0, le=5.0)

        @web_app.get("/", response_class=HTMLResponse)
        def index() -> str:
            return _PLAYGROUND_HTML

        @web_app.post("/api/compare")
        def compare(req: CompareRequest) -> dict[str, Any]:
            if req.mode not in {"baseline", "gaussian_noise", "reinit"}:
                raise HTTPException(status_code=400, detail="Unsupported perturbation mode")
            self.perturber.apply(mode="baseline")
            base_resp, base_tok, base_s = generate_response(
                self.model,
                self.tokenizer,
                req.prompt,
                enable_thinking=req.enable_thinking,
                max_new_tokens=req.max_tokens,
            )
            stats = self.perturber.apply(
                mode=req.mode,
                ratio=req.ratio,
                sigma=req.sigma,
            )
            pert_resp, pert_tok, pert_s = generate_response(
                self.model,
                self.tokenizer,
                req.prompt,
                enable_thinking=req.enable_thinking,
                max_new_tokens=req.max_tokens,
            )
            self.perturber.restore()
            return {
                "baseline": {"response": base_resp, "tokens": base_tok, "elapsed_s": base_s},
                "perturbed": {
                    "response": pert_resp,
                    "tokens": pert_tok,
                    "elapsed_s": pert_s,
                    "stats": stats,
                },
            }

        @web_app.post("/v1/chat/completions")
        def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
            if req.perturb_mode not in {"baseline", "gaussian_noise", "reinit"}:
                raise HTTPException(status_code=400, detail="Unsupported perturb_mode")
            user_msgs = [m.get("content", "") for m in req.messages if m.get("role") == "user"]
            prompt = user_msgs[-1] if user_msgs else ""
            stats = self.perturber.apply(
                mode=req.perturb_mode,
                ratio=req.perturb_ratio,
                sigma=req.perturb_sigma,
            )
            try:
                content, completion_tokens, _ = generate_response(
                    self.model,
                    self.tokenizer,
                    prompt,
                    enable_thinking=req.enable_thinking,
                    max_new_tokens=req.max_tokens,
                )
            finally:
                self.perturber.restore()

            return {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model,
                "perturbation": stats,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"completion_tokens": completion_tokens},
            }

        return web_app


@app.local_entrypoint()
def main(skip_download: bool = False) -> None:
    """Download weights on CPU (if needed), run 4-condition RTX-PRO-6000 eval, save outputs."""
    import sys

    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    from eval_suite import render_markdown_report

    if not skip_download:
        dl_info = download_weights.remote()
        print("Download step:", dl_info)

    results = run_ab_benchmark.remote()

    results_path = PROJECT_DIR / "results.json"
    report_path = PROJECT_DIR / "report.md"
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report_text = render_markdown_report(results)
    report_path.write_text(report_text, encoding="utf-8")

    print(f"\nSaved JSON results to {results_path}")
    print(f"Saved Markdown report to {report_path}\n")
    print(report_text)
