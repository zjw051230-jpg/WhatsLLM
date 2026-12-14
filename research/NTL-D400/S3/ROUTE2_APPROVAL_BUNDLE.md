# NTL-D400-S3｜Route 2（`G / B / U / L`）最小运行审批申请包（`ROUTE2_APPROVAL_BUNDLE.md`）

- **状态标记**：`READY_PENDING_CONTROLLER_AUTH` · `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0`
- **声明**：本文档仅为审批材料，**不构成训练、计分、账号或数据准入凭据**；执行者绝不代签任何授权，训练授权与计分授权严格分离。

---

## 1. 申请范围与预锁摘要（只需批复「是否批准」）

| 项目 | 锁定值 / 实测验证状态 |
|---|---|
| **实验标识** | `NTL-D400-Route2-GBUL`（沿用 S1 `ASTRA_HARD_CLASSES.md` §4 与 `S2_ROUTE_ARBITRATION.md` H1→H2→H3） |
| **科学配置锁** | [ROUTE2_GBUL_REGISTRY.json](ROUTE2_GBUL_REGISTRY.json) · `route2_scientific_config_sha256` = `a4945f12d53d1e81a2fe66f2eb97c1e75df0ae56a93d3d0b3c3add301ee2ab30` |
| **锁定数据投影（仅冻结 R06 Dev50）** | `data/curated/NTL-R06/r06_dev50_projection.parquet`（SHA-256 `9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f`）+ `research/NTL-R06/artifacts/r06_split_assignments.csv`（SHA-256 `2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`）；零外部数据、不触碰 `train.csv` / 100-Holdout / Lockbox / 隐藏测试 |
| **模型与表示合同** | 冻结 `microsoft/deberta-v3-large`（`local_files_only=True`、`use_safetensors=True`、关闭骨干 dropout、无 LoRA），单篇独立提取 `batch_size=1`、`max_length=512`，末层非特殊有效 token FP32 `mean + sqrt(pop_var + 1e-6)` 拼接为 `2,048` 维 + 无仿射 `LayerNorm(eps=1e-5)` |
| **嵌套计算上界** | `≤ 900` 篇冻结前向提取 → 释放 GPU 并验证显存清零 → CPU 运行 **50 个排除折线性头**（25 排除集 × 2 种子 `20261207/20261208`）+ **75 组 FP64 校准** + 内折阈值 `τ ∈ {0, 0.10, 0.25}` 选择（140 项隔离标签访问，零外折泄漏） |
| **统计抽样与停机判据** | 整题配对 10,000 次整数净命中抽样（种子 `20261207`，抽样矩阵 SHA-256 `6c6e6736e16b5568c896665fbb4fcb8e690e6172462069c66ed44745339dfb15`，线性分位后除以 900，零边界严格 `STOP`）；顺序判据 `H1 → H2 → H3`（`L−G ≥ +9/900`、双种子各正、`≥ 4/5` 折非负、`ΔLL ≤ 0.02`、95% 下界严格 `> 0`、去最有利题仍正） |
| **建议最小资源上限** | **1 张当时获准且实时空闲的 NVIDIA L40**（启动前实测 `nvidia-smi` 显存 `< 2000 MiB` 且无外部计算进程，不挪用其他项目或历史占卡），**累计硬上限 `0.25` L40 GPU-h**（含必要合成上卡检查；S2 估计 `< 0.15 h` 仅为规划估计） |
| **退出与恢复办法** | 远端服务器 `tmux` 脱壳运行、严禁任何远端删除；超 `0.25` GPU-h 上限或遇他人任务竞争时自动触发 `STOPPED_BUDGET_CAP` 安全停止并封存累计台账与中间工件（零删除）；冻结提取完成并释放 GPU 后全部 50 头 + 75 校准可在 CPU 独立续跑 |
| **内网只读实测现状（2026-12-14 07:12）** | 内网直连已实测连通：8×L40 利用率均为 `0%`（`GPU 5` 仅占 `14 MiB` 且 `0` 计算进程，其余 7 卡各有 `448 MiB` 常驻占用）；远端既有 `deberta-v3-large` 目录（`tree_sha256 = 2b5b98c5620f22b191f2a8dac264cb64092647c1b55ac69cba15f34dbe6191e0`，`15` 文件，无符号链接）当前仅存 `pytorch_model.bin`（873.67 MB）与 `spm.model` / `config.json`，**尚缺 `model.safetensors`**。签发 `EXECUTION_LOCK.json` 前须先零删除新建同级 `deberta-v3-large-safetensors/` 目录（拉取官方 safetensors 或安全导出并锁定其新目录 `tree_sha256`）以满足 `use_safetensors=True` 硬契约 |

---

## 2. 两步分离授权签核项（训练许可绝不自动代表计分许可）

### 授权 1（训练与无标签预测封存：`route2_gbul_train`）
- **需要 Controller 签发**：
  1. `EXECUTION_LOCK.json`（绑定远端实存 `microsoft/deberta-v3-large` `model_tree_sha256`、`tokenizer_tree_sha256`、`dev50_projection_sha256`、`split_sha256`、允许设备模式与物理 GPU UUID、`max_gpu_hours <= 0.25`）；
  2. `ROUTE2_TRAINING_AUTHORIZATION.json`（`issuer="Controller"`、`executor_self_signed=false`、`scope.action="route2_gbul_train"`、`scope.scoring_permitted=false`）及独立信任锚点摘要；
  3. 填入运行时绑定的 `ROUTE2_GBUL_REGISTRY.json`。
- **训练阶段产出边界**：仅封存 `predictions.safetensors`、`sealed_gbul_manifest.json` 与 `.sha256`（含 50 排除血缘、140 标签访问审计、75 校准收敛、真实墙钟与设备台账）；**绝不计算外折成绩、混淆矩阵或 H1/H2/H3**。无计分授权即停在封存态。

### 授权 2（独立单次关联计分与只读复算：`route2_gbul_score`）
- **前提**：待授权 1 封存完成后，由 Controller 针对实际 `sealed_predictions_manifest_sha256` 另行签发：
  - `ROUTE2_SCORING_AUTHORIZATION.json`（`scope.action="route2_gbul_score"`，绑定确切 `sealed_predictions_manifest_sha256`、`label_projection_sha256` 与**绝对路径** `canonical_ledger_dir`）。
- **计分与复算执行方式**：
  - `s1_cli.py --mode score-gbul` 在单一规范账本内对验真快照执行**唯一一次标签关联**，封存受控关联包 `joined_eval.safetensors` + `gbul_score_report.json`；
  - 由**全新只读节点**运行 `s1_cli.py --mode replay-gbul --joined-eval-dir ... --expected-report ... --ledger-reservation ...` 在同一份受控关联结果上独立复算并核对 `PASS_REPLAY`。
