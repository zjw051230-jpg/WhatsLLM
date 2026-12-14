# NTL-R05A — 验收审计与合规证据总览（`04_R05A_ACCEPTANCE.md`）

> **验收日期**：2026-12-08  
> **最终状态**：`R05A_ALGORITHM_PILOT_READY_FOR_CONTROLLER_REVIEW`  
> **独立 Sol 终审结论**：**`PASS`**（`ntl-r05a-sol-review-v3`，0 blockers，全部 3 项 v1/v2 发现项已闭环验证）

---

## 1. 硬门禁与安全边界验收总表

| 验收项 | 硬要求 | 实测结果 | 结论 |
|---|---|---|---|
| **协议先锁后训** | 训练前冻结 `research/NTL-R05A/protocol_config.json` | SHA-256 `4215ef2fcdaffdf8c695fb71515967d1f3ede9568065c7d8b61a044dd39a4f7c` 全程未变动 | **PASS** |
| **Lockbox 绝对封存** | 0 次打开，哨兵不存在 | `data/processed/lockbox_access_log.jsonl` 与解封哨兵均不存在，累计打开 `0` 次 | **PASS** |
| **外部数据入训隔离** | `admit = 0`（纯官方 2,159 行 Dev） | 全部 7 个 R05A 实验均为纯官方 2,159 行 / 120 prompt / `[432, 432, 432, 432, 431]`，外部数据 `admit = 0` | **PASS** |
| **受保护资产完整性** | R02/R03/R04 资产与官方数据零改动 | 全部冻结 SHA-256 精确一致，共享 `anti-codex` 仓工作区干净 | **PASS** |
| **零序列化安全风险** | `runs/NTL-R05A/` 下零 `.joblib`/`.pkl`、加载强制 `weights_only=True` & `allow_pickle=False` | 0 个 `.joblib`/`.pkl` 文件；全部 JSON/NPZ/PT 产物均附 SHA-256 清单并通过安全加载 | **PASS** |
| **全量单元测试** | 发现的全部单测 `0` 失败、`0` 错误 | **`70 / 70` PASS**（含 R03/R04 51 项 + R05A 19 项：嵌套隔离、SupCon 掩码/有限梯度、字面零和、log-loss 截断一致性、A2 严格硬件/dtype `--resume` 校验、A3 跨机可移植性） | **PASS** |
| **冷启动独立推理一致性** | 仅传入 `(id, text)` 逐条冷启动推理，1v4 行独立性误差 `0` | `A1` (`1v4 = 0.0`, `vs_oof = 0.0`)；`A2` (`1v4 = 0.0`, 120 条抽检 100% 标签一致，跨 CUDA/MPS 最大概率差 `1.59e-5`)；`A3` (`1v4 = 0.0`, `vs_oof = 2.34e-15`) | **PASS** |
| **零花费 / 零提交 / 零竞品模型** | `$0.00` 花费、`0` 提交、零 GLM / 竞品权重 | 实测花费 `$0.00`，`0` 次 Kaggle 操作/提交，仅使用 R04 固定 Apache-2.0 `ModernBERT-base` (`8949b909...`) | **PASS** |
| **设备安全与远端隔离** | 零删除、仅限 `~/文档/WLLM/`、不触碰占用卡 | 经用户显式授权在远端 8×L40 空闲卡 `3, 5, 6, 7` 与 128 核 CPU 独立目录 `~/文档/WLLM/` 内执行，**零删除操作**，占用卡 `0, 1, 2, 4` 与原有 conda 环境零干扰 | **PASS** |

---

## 2. 实验运行硬件与产物血缘清单

| 实验 ID | 轨道 | 执行硬件与精度 | 折数 / OOF 行数 | 关键可复现性校验 |
|---|---|---|---|---|
| `A1_T_byte` | A1 嵌套温度校准（Byte 5-gram） | 本地 Mac CPU (`float64`) | 5 折 / 2,159 行 | 5×4 严格内折（72 训练 / 24 验证 prompt），R04 似然精确一致，`vs_oof = 0.0` |
| `A1_TB_byte` | A1 嵌套温度+类偏置校准（Byte 5-gram） | 本地 Mac CPU (`float64`) | 5 折 / 2,159 行 | 全部 5 折 JSON 重载后字面零和 `sum(b) == 0.0` 且 `max(|b|) = 0.5861 <= 5.0`，`vs_oof = 0.0` |
| `A1_T_char` | A1 嵌套温度校准（Char 4-gram） | 本地 Mac CPU (`float64`) | 5 折 / 2,159 行 | 5×4 严格内折，`vs_oof = 0.0` |
| `A1_TB_char` | A1 嵌套温度+类偏置校准（Char 4-gram） | 本地 Mac CPU (`float64`) | 5 折 / 2,159 行 | 全部 5 折 JSON 重载后字面零和 `sum(b) == 0.0`，`vs_oof = 0.0` |
| `A2_CE_modernbert` | A2 Prompt-Aware CE 对照臂 | 远端空闲 NVIDIA L40（GPU 3/5/6/7，`cuda`, `float32`） | 5 折 / 2,159 行 | 5 折均记录 `cuda / NVIDIA L40 / float32`；dryrun 重复差 `0.0`；与 SC 臂 5 个种子 backbone 初始化哈希完全一致；早期本机 MPS 暂停第 0 折已独立备份未混入 |
| `A2_SC_modernbert` | A2 Prompt-Aware CE + `0.10` SupCon | 远端空闲 NVIDIA L40（GPU 3/5/6/7，`cuda`, `float32`） | 5 折 / 2,159 行 | 5 折均记录 `cuda / NVIDIA L40 / float32`；与 CE 臂采样统计/LR 调度 100% 同构；SupCon 掩码与有限反向单测通过 |
| `A3_hier_family_b03_lr` | A3 可选软层级家族模型（B03 特征） | 远端 128 核 CPU（`tmux` 脱壳运行） | 5 折 / 2,159 行 | 特征严格每折内拟合，单成员家族条件概率恒为 `1.0`，跨机 tokenizer SHA-256 解析冷启动误差 `2.34e-15` |

---

## 3. Codex 实现与独立 Sol 只读审计闭环记录

> 严格按规则分开记录 `output_tokens` 与 `reasoning_output_tokens`，**不相加**。

| Task ID | 模型 / 档位 / 沙箱 | Thread ID | 耗时 | Input / Cached | Output Tokens | Reasoning Tokens | 结论与要点 |
|---|---|---|---:|---:|---:|---:|---|
| `ntl-r05a-luna-a1` | `gpt-6-luna` / `high` / `workspace-write` | `01a2523c-f6c8-7c90-8236-f0833a4c2269` | 281s | 860,926 / 802,688 | 12,689 | 1,816 | OK：A1 嵌套校准代码 + 单测 |
| `ntl-r05a-luna-a2` | `gpt-6-luna` / `high` / `workspace-write` | `01a2523c-f6c8-7c90-8236-f0833a4c2269` | 466s | 3,033,842 / 2,933,120 | 34,030 | 7,170 | OK：A2 配对 CE/SupCon 与采样器 + 单测 |
| `ntl-r05a-luna-a3` | `gpt-6-luna` / `high` / `workspace-write` | `01a2523c-f6c8-7c90-8236-f0833a4c2269` | 330s | 3,947,976 / 3,816,576 | 50,719 | 12,445 | OK：A3 软层级模型 + 单测 |
| `ntl-r05a-luna-a3-portable` | `gpt-6-luna` / `high` / `workspace-write` | `01a2523c-f6c8-7c90-8236-f0833a4c2269` | 262s | 6,497,592 / 6,221,952 | 62,085 | 19,280 | 修复 A3 跨机 tokenizer 路径解析并补回归测试 |
| `ntl-r05a-sol-review-v1` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a252e1-f6c1-7ea1-9a33-c6631c08b200` | 553s | 4,462,846 / 4,339,328 | 18,154 | 4,908 | **FAIL（初审）**：确认核心边界与产物一致，抓出 2 MEDIUM + 1 LOW（bootstrap log-loss 截断、A2 resume 硬件/dtype 校验、A1 偏置浮点残差） |
| `ntl-r05a-luna-sol-fixes` | `gpt-6-luna` / `max` / `workspace-write` | `01a2523c-f6c8-7c90-8236-f0833a4c2269` | 1,713s | 22,172,683 / 21,647,744 | 111,426 | 49,766 | OK：修复全部 3 项，重跑 A1 与 `analysis.py`，补齐 10 份 A2 manifest，69/69 单测通过 |
| `ntl-r05a-sol-review-v2` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a252e1-f6c1-7ea1-9a33-c6631c08b200` | 186s | 6,632,617 / 6,474,112 | 25,248 | 5,945 | **FAIL（复审）**：Fix 1 / Fix 3 与边界全过；指出 `a2_supcon.py:291` 对 `fold_report.json` 中 `checkpoint_dtype` 缺失未强制报错 |
| `ntl-r05a-luna-sol-fix2` | `gpt-6-luna` / `max` / `workspace-write` | `01a2523c-f6c8-7c90-8236-f0833a4c2269` | 218s | 23,065,136 / 22,479,488 | 118,785 | 52,398 | OK：强制校验并向 10 份 `fold_report.json` 补录 `checkpoint_dtype: float32`（30 个 A2 产物文件字节不变），**70/70 单测全过** |
| `ntl-r05a-sol-review-v3` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a252e1-f6c1-7ea1-9a33-c6631c08b200` | 66s | 7,857,999 / 7,689,216 | 27,341 | 6,007 | **`PASS`（终审）**：0 blockers，全部 3 项关闭且所有保护边界/哈希/冷启动/Lockbox 验证通过 |

---

## 4. 受保护资产与交付物 SHA-256 核验

以下受保护资产经自动化验收脚本（`research/NTL-R05A/artifacts/acceptance_check.json`）逐一核对，全程零篡改：
- 官方 `train.csv`：`40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`
- R03 `canonical_dev_lockbox_split.json`：`03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35`
- R02 报告 ZIP：`54ea70de8840cebf149b5a6a73a2b66871f6f27c487838b2da937ca2c6e6552b`
- R03 报告 ZIP：`f1250a1bca99cf207c28fcb3ed801f3c6d040cda427ddabbae41981d0f9f8301`
- R04 报告 ZIP：`583209de46044fd816679c0a0777f438197084433c18abde9dc67b12691741d4`
- R04 `protocol_config.json`：`1f0dd38238a34f75fbaed582d95e5a3ec3408665971eaecd05e29bfdf4cea63d`
- R05A `protocol_config.json`：`4215ef2fcdaffdf8c695fb71515967d1f3ede9568065c7d8b61a044dd39a4f7c`

干净非敏感报告压缩包 `research/NTL-R05A/NTL-R05A_reports_2026-12-08.zip` 仅包含 5 份 `.md` 报告、`protocol_config.json` 及非敏感指标/审计 JSON 与 CSV（严格排除原始文本、标签、`.parquet`、`.pt`、`.npz`、权重、密钥、远端 SSH/IP 配置及原始 `.anti-codex-state` 日志），并已通过全量官方 `train.csv` 2,699 条文本 60 字符子串与敏感信息正则扫描（**`0` 命中**）。
