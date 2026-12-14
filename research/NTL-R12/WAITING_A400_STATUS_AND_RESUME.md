# NTL-R12 阶段状态清单与恢复入口（`WAITING_A400`）

- **当前状态**：`WAITING_A400`（不伪造完工包、不占卡等待、不替代 D400 补数）
- **范围标记**：`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · 云端支出 `$0.00`
- **Astra 签定配置哈希**：`scientific_config_sha256 = e697cb316efb4c540383a90deaf2c8a536266619abcb82d71c8c87aa049dc6e2`
- **工程与单测状态**：7 个 R12 模块 + 3 套单测，本地与远端均 **`23 / 23 PASS`**；`DeBERTa-v3-base`（`8a7d0474...` → 隔离 `safetensors` 逐张量全等）与 `SmolLM2-360M`（`7aaff666...`）已在远端验源就绪；GPU 5 `smoke-v2` **`SMOKE_COMPLETE`**（`heldout_rows_read = 0`，`loss = 0.7626`，GPU 5 已归零空闲 `14 MiB`）。

---

## 1. A400 实测缺口表（`0 / 400` 完整 18 模型题组）

快照：`data/anyrouter/reslut/first400_all_models_merged.csv`（SHA-256 `3d15b4f28667e7ad693cc2c6e63b5dfd42de9ba2755f065f49cb52a38fdf9c83`，400 唯一题，与 Dev50 零重合，共缺 **`2043`** 条回复）：

| 缺口分类 | 模型版本 | 实收 / 400 | 缺口 |
|---|---|---:|---:|
| 已齐（7 个） | `gpt-5.5`, `gpt-5.6-luna`, `gpt-6-astra`, `glm-5.3`, `glm-5.3-flash`, `kimi-k3`, `qwen3.8-max` | `400 / 400` | `0` |
| 少量缺口（6 个） | `gpt-5.6-sol` / `gpt-5.6-terra` / `gemini-3.8-flash` / `gemini-3.7-flash` / `gemini-3.1-pro-preview` / `gemini-3.6-flash` | `399 / 399 / 398 / 397 / 379 / 378` | `1 / 1 / 2 / 3 / 21 / 22` |
| 待补（5 个 Claude） | `claude-opus-5` / `claude-fable-5` / `claude-opus-4-6` / `claude-opus-4-8` / `claude-sonnet-5` | `7 / 0 / 0 / 0 / 0` | `393 / 400 / 400 / 400 / 400` |

---

## 2. 隔离广发散试点 E1 实测结果（`EXPLORATORY_DEV50_ONLY_PRE_A400`，`promotes_primary = false`）

在纯 Dev50（900 行，每折 720 训练行，零外部数据）上使用真实 GPU 5 对比 `SmolLM2-360M` 与 `SmolLM2-1.7B` 冻结观察者 + 5 折 FP64 FISTA：

| 观察者 | `R` (原词×前缀) | `P` (温度正交残差) | `C` (仅去均值) | `S` (错位前缀) | `Z` (交互全零) | `P − R` (95% BA CI) | `P − S` (95% BA CI) | FISTA 未收敛 (`>1e-4`) |
|---|---:|---:|---:|---:|---:|---|---|---:|
| **`SmolLM2-360M`** | **`177`** (`3.260`) | `165` (`3.454`) | `170` (`3.327`) | `153` (`3.440`) | `170` (**`2.757`**) | `-12` (`[-3.78, +1.33]pp`) | **`+12`** (`[-1.22, +3.89]pp`) | `25 / 25` |
| **`SmolLM2-1.7B`** | **`172`** (`3.229`) | `148` (`3.451`) | `173` (`3.382`) | `161` (`3.496`) | `187` (**`2.663`**) | `-31` (`[-5.78, -1.00]pp`) | `-13` (`[-4.56, +1.33]pp`) | `24 / 25` |

### 关键先验机制发现（提前规避主实验风险）
1. **FISTA 1,000 步收敛预警**：在 720 行 363 维上，固定 `1,000` 步 FISTA 梯度范数停在 `1.1e-4 ~ 9.1e-4`（略高于 `1e-4` 门控）。待 A400 齐备后（每折 `7,920` 行），须在开分前核实 1,000 步是否稳定 `< 1e-4`；若不收敛，须由 Astra 在看分前一次性签定迭代上限或自适应重启。
2. **局部前缀对应有效但 256-D 交互在极小样本上过拟合**：在 `360M` 上 `P (165) > S (153)`（`+12 hits`）验证了前缀对齐确有信号，但 `Z`（仅 107 维共同特征，无 256 维外积）在极小 720 行上 log-loss 显著更优（`2.757` vs `3.260–3.454`），提示 363 维外积交互高度依赖 A400 的 10× 样本规模（`7,920` 行）才能发挥正则化后的判别力。

---

## 3. 幂等自动续跑入口（A400 补齐至 `400/400` 后一键执行）

```bash
# 1. 复核 A400 是否达到 400/400（READY_A400）
PYTHONPATH=src reproduction/.venvs/ntl-r01-n09-mps/bin/python -m whatsllm.experiments.r12.run_r12   --mode check-a400 --snapshot data/anyrouter/reslut/first400_all_models_merged.csv

# 2. 补齐 A400 准入清单、来源折表与执行批准后，在远端 tmux GPU 5 上启动主实验（10 D + 25 M）与来源诊断（10 D + 10 M）
CUDA_VISIBLE_DEVICES=5 ~/文档/WLLM/venv/bin/python -u -m whatsllm.experiments.r12.run_r12   --mode run-main --gpu-id 5 --run-name main-a400-v1   --snapshot data/anyrouter/reslut/first400_all_models_merged.csv   --observer-dir ~/文档/WLLM/models/smollm2-360m   --deberta-dir ~/文档/WLLM/models/deberta-v3-base   --admission-manifest reproduction/runs/NTL-R12/evidence/a400_admission_manifest.json   --source-folds reproduction/runs/NTL-R12/evidence/a400_source_folds.json   --execution-lock reproduction/runs/NTL-R12/evidence/a400_execution_lock.json   --execution-approval reproduction/runs/NTL-R12/evidence/approval_run_main.json
```
