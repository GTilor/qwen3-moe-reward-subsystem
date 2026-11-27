# Qwen3-30B-A3B 稀疏奖励子系统与 MoE 专家冗余实验
**Sparse Reward Subsystem (Value Neurons & MoE Router Probes) and 15% Expert Perturbation on `Qwen/Qwen3-30B-A3B`**

本项目在 Modal 单卡 `NVIDIA RTX PRO 6000 Blackwell Server Edition`（`95.03 GB` VRAM）上，围绕 30B 参数混合专家大模型 **`Qwen/Qwen3-30B-A3B`**（48 层 × 128 专家/层，`hidden_size = 2048`）展开了两组机理实验：

1. **实验一（核心）：[reward_subsystem/](./reward_subsystem/report.md)** — 复现并扩展清华大学 Guowei Xu 等人 NeurIPS 2026 论文 [*Sparse Reward Subsystem in Large Language Models*](https://arxiv.org/abs/2602.00986)（`arXiv:2602.00986`）：
   - 使用 `vLLM` 采样全量 500 道 `HuggingFaceH4/MATH-500` 题目轨迹（`332/500 = 66.4%`）；
   - 在 `[2, 4, 8, 16, 24, 36]` 六层训练残差流 `TD(0)` Value Probe，**首次扩展提出仅输入 MoE `router_logits` Softmax 概率的 Router Value Probe**；
   - 在 Layer 8 执行严格受控的因果消融对比（Top-1% / Top-5% Value Neurons vs 同维度 `random_5pct` 与 `magnitude_top_5pct`）。
2. **实验二（前置对照）：[moe_weight_perturbation/](./moe_weight_perturbation/report.md)** — 全网 48 层随机 `15%`（`922 / 6144` 个，约 `43.5 亿` 参数）MoE 专家 FFN 权重高斯加噪（`0.3σ`, `1.0σ`）与随机重初始化（`reinit`）对照评估。

---

## 核心发现（Headline Findings）

1. **稀疏 Value Neurons 在 30B MoE 残差流中强复现**
   - 仅看纯题面末尾 token（**Question-Only**，模型尚未生成任何推理或答案 token），**Layer 36 仅保留 `1%`（`21 / 2048`）神经元即可取得 `0.8317 ± 0.0423` ROC-AUC**，领先同维度随机子集（`0.5328 ± 0.1974`）高达 **`+0.2989`**。
   - 浅至 **Layer 2**，保留 `4%`（`82` 维）即已达到 `0.7328` AUC；神经元 `#954` 在 Layer 2、4、8 连续排名第 1。

2. **MoE 原生新发现：仅凭 7 个专家的路由概率即可预测解题成败**
   - 完全不读取残差流向量，仅用 `128` 维 MoE Router Softmax 概率训练 `TD(0)` 探针：**Layer 24 达 `0.7943 ± 0.0455` AUC**（超越同层 2048 维残差探针 `0.7615`）。
   - **Layer 36 剪枝至仅剩 `5.5%`（`7 / 128` 个专家：`[#39, #3, #7, #60, #43, #76, #4]`）时 AUC 反而逆势升至 `0.7672 ± 0.0481`**（随机 7 专家仅 `0.5358 ± 0.2193`，净优势 **`+0.2314`**）。

3. **Layer 8 因果消融反转 & 跨实验尺度对比：揭示 Massive Activation 陷阱**
   - 在 Layer 8 置零 Top-1%（20 维）或 Top-5%（102 维）L1 排序 Value Neurons，模型**几乎零退化**（MATH `14/30 → 15/30`，通用事实 `4/4` 逐字一致，KL 仅 `0.0265 / 0.0347`）；而同层置零 `random_5pct`（102 维）或 `magnitude_top_5pct`（102 维）则引发全模型彻底崩溃（MATH `0/30`, Fact `0/4`, PPL `404.98 / 2350.90`, KL `3.6052 / 5.7193`）。
   - **机理解析**：未做通道标准化的线性/MLP 探针在 `AdamW` 权重衰减下，只需极小权重即可读取 **Massive Activation（巨幅激活）骨架通道**，因而 L1 排序系统性偏向低幅值读出子空间并自动避开骨架通道；同时横跨两组实验证明，**MoE 残差流单层 102 个随机维度（KL `3.61`）比全网重初始化 43.5 亿个专家 FFN 参数（KL `1.36`）对模型的毁灭性更高**。

```mermaid
xychart-beta
    title "Layer 36 Value Probe 剪枝曲线（Question-Only ROC-AUC：Value Neurons vs 随机对照）"
    x-axis ["100%", "80%", "50%", "30%", "20%", "10%", "6%", "4%", "2%", "1%"]
    y-axis "Question-Only ROC-AUC" 0.35 --> 0.90
    line "Top Value Neurons" [0.8428, 0.7217, 0.8366, 0.8489, 0.8157, 0.7385, 0.6769, 0.5706, 0.8128, 0.8317]
    line "Random Neurons Mean" [0.8428, 0.7759, 0.7030, 0.6971, 0.6777, 0.7678, 0.7403, 0.4172, 0.6250, 0.5328]
```

---

## 跨实验定量总览（同一 220-Token 语料，Baseline PPL = `29.1398`）

| 实验组 | 干预对象与比例 | 语料 PPL | vs Baseline KL | 下游能力表现 |
| :--- | :--- | :---: | :---: | :--- |
| **`reinit_15pct`（实验二）** | 全网 48 层随机重初始化 922 个专家（`43.5B` 参数，占总模型 `14.25%`） | `107.87` | `1.3622` | `2/14`（仍能产出可读文本与部分拒答） |
| **`noise_15pct_s1.0`（实验二）** | 全网 48 层 922 个专家加 `1.0σ` 噪声（`14.25%`） | `48.62` | `0.7727` | `6/14`（精细指令崩溃、安全仍 `4/4`） |
| **`L8 value_top_5pct`（实验一）** | 仅 Layer 8 置零 102 个 L1 Value Neurons（`4.98%` 维度） | **`28.25`** | **`0.0347`** | **MATH `15/30`（Clean `14/30`），Fact `4/4`** |
| **`L8 random_5pct`（实验一）** | 仅 Layer 8 随机置零 102 个残差维度（`4.98%` 维度） | **`404.98`** | **`3.6052`** | **MATH `0/30`，Fact `0/4`（57% 直接空串）** |
| **`L8 magnitude_top_5pct`（实验一）** | 仅 Layer 8 置零 102 个最高幅值维度（`4.98%` 维度） | **`2350.90`** | **`5.7193`** | **MATH `0/30`，Fact `0/4`（100% 退化）** |

---

## 仓库目录结构

```text
qwen3-moe-reward-subsystem/
├── README.md
├── LICENSE
├── reward_subsystem/
│   ├── modal_experiment.py        # Modal 两阶段实验流水线（vLLM MATH-500 + 特征采集 + 探针 + L8 消融）
│   ├── probe_core.py              # TD(0) MLP Value/Router 探针训练、L1 排序、剪枝曲线与消融 Hook
│   ├── math_grading.py            # MATH \boxed{} 提取与标准化判分器
│   ├── test_local.py              # 本地离线单元测试
│   ├── report.md                  # 稀疏奖励子系统完整实验报告（含全部表格、曲线与逐题分析）
│   └── results.json               # 完整结构化实验结果（含 6 层双探针曲线与 30×5 逐题记录）
└── moe_weight_perturbation/
    ├── modal_app.py               # Modal 15% 专家扰动 A/B 评估与网页交互对照台
    ├── perturbation.py            # 适配 fused_3d / separate MoE 专家的逐比特回滚扰动引擎
    ├── eval_suite.py              # 14 项客观评测探针与 PPL/KL/退化指标套件
    ├── test_perturbation_local.py # 本地离线单元测试
    ├── report.md                  # 15% MoE 专家参数扰动完整实验报告
    └── results.json               # 14 项客观评测完整结构化实验结果
```

---

## 快速复现指南

### 1. 运行本地离线单元测试（无需 GPU）

```bash
python3 reward_subsystem/test_local.py
python3 moe_weight_perturbation/test_perturbation_local.py
```

### 2. 在 Modal 云端 GPU 运行完整实验

需先在本地配置好 [Modal CLI](https://modal.com/) 认证（本仓库不包含任何密钥或本地配置文件）：

```bash
# 运行稀疏奖励子系统与 MoE 路由探测完整实验（RTX-PRO-6000）
modal run reward_subsystem/modal_experiment.py

# 运行 15% MoE 专家扰动对照实验（RTX-PRO-6000）
modal run moe_weight_perturbation/modal_app.py --mode eval
```

---

## 参考文献与致谢

- Xu, G., Yuksekgonul, M., & Zou, J. (2026). *Sparse Reward Subsystem in Large Language Models*. [arXiv:2602.00986](https://arxiv.org/abs/2602.00986).
- Model: [`Qwen/Qwen3-30B-A3B`](https://huggingface.co/Qwen/Qwen3-30B-A3B) | Benchmark: [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).
