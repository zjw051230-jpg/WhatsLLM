# NTL-R03-05｜NTL-R04 交接指令与唯一建议 Goal

日期：2026-12-07（Asia/Shanghai）  
状态：**R03 已完成并硬停止；本文仅提供 R04 唯一建议 Goal 与边界约束，绝不自动启动 R04。**

---

## 1. 下一轮唯一建议 Goal（拟定 NTL-R04）

> **Goal（NTL-R04）：纯官方 Dev 自主无泄漏基线体系（M2 + M5b + M3 + 可选 M5a 轻量小试点）**
> - **唯一目标**：在本机 Apple M3 Max（36 GB）环境下，**仅使用已冻结的 120-prompt Dev（2,159 行，5 折）**，独立从零构建、验证并归档第一套完全无泄漏、可复现的自主基线家族，为未来 L40 扩展（R05）提供严格对照组与逐类误差基线：
>   1. **M2（纯官方稀疏 + 跨分词器法医基线）**：4-View TF-IDF（≤185k 维、全折内拟合）+ 长度归一化标点/功能词/跨分词器统计 + L2-LR / LinearSVC / LightGBM，产出严格对齐的 5 折 Dev OOF 概率矩阵与校准指标。
>   2. **M5b（零 GPU 独立生成式对照）**：折内拟合的平滑来源条件化字符/字节 n-gram 语言模型，作为独立生成式底线并检验与 M2 的嵌套内折融合增益。
>   3. **M3（单个自主轻量编码器基线）**：独立从零训练 1 个轻量开源双向编码器（`ModernBERT-large` 或 `DeBERTa-v3-large`，Apache-2.0/MIT，模型体积 <1 GB），严格折内微调，验证与 M2 在嵌套内折 OOF 上的净边际增益。
>   4. **M5a（可选低成本试点，严格前置）**：若 M2/M5b/M3 按期收官且内存/耗时充裕，先测纯跨分词器特征，再视需要用**单个完整未截断轻量开源参考 LM（3B–4B，非本机缺 `lm_head` 的截断 8B 缓存）**测清无原生 GLM 权重下样本内相对似然对家族与兄弟的真实上限（不依赖 prompt-centering）。
> - **统一验收产出**：每个成员必须通过 `validate_oof_contract`（含完整折级 `train_fold_only` provenance 与权威 Dev 真值绑定），汇报 5 折 Dev-CV 的 Balanced Accuracy、Macro-F1、Log Loss、18 类逐类召回（单列 GLM 两类与同族内 BA）、混淆矩阵、整题配对差值 Bootstrap 95% CI，以及在 `stress.py` 预定义偏移/小簇夹具上的压力测试结果；基于真实误差拆解起草 R05 L40 单卡先导申请单。

---

## 2. R04 实际可用数据与强硬约束

| 维度 | R04 生效边界 |
|---|---|
| **唯一可用训练/验证数据** | **纯官方 120-prompt Dev（2,159 行，5 折）**，必须通过 `whatsllm.lockbox.load_dev_only()` 加载。 |
| **外部公开池状态** | **0 源准入（全部禁止自动入训）**：7 源单元永久/当前排除（Benchmarks/重建/低推理），17 源单元处于 `unresolved` 隔离态。除非在 R04 前另行完成完整竞赛 Rules + 上游 API Terms + 行级 provenance 核清并获用户授权，否则 R04 **严禁混入任何外部池**。 |
| **Lockbox 红线** | **R04 严禁打开 30 题前瞻 Lockbox**（`load_prospective_lockbox` 在 R03–R05 程序化闭锁；仅保留 R06 唯一一次预注册打开）。 |
| **旧缓存与他人代码红线** | 严禁读取 `reproduction/data/pb115/`、`prefit/`、`ntl666` 或复用 R01/他人 Notebook 权重与代码；所有特征器、标准化器、模型与融合权重必须在对应训练折内从零拟合。 |
| **硬件、下载与费用红线** | 仅本机 Apple M3 Max（CPU/MPS）；不登录 L40、不操作/查询/提交 Kaggle kernel、不调用付费 API、不下载 GLM 权重、不下载单文件或单批 >50 GB（仅允许按需拉取 <10 GB 且许可明确的开源基础编码器/轻量 3B–4B 参考模型）。 |

---

## 3. R03 完整本机工件与代码路径索引（供 R04 直接接管）

- **原创验证与审计代码**：`/Users/zhangjiawei/Documents/项目文档/WhatsLLM/src/whatsllm/`（`schema.py`, `csv_utils.py`, `split.py`, `lockbox.py`, `metrics.py`, `stress.py`, `dev_eda.py`, `audit_public_data.py`, `run_r03_pipeline.py`）
- **单元测试套件（27 项全通过）**：`/Users/zhangjiawei/Documents/项目文档/WhatsLLM/tests/`（`test_split_and_lockbox.py`, `test_metrics_and_bootstrap.py`, `test_stress_and_audit.py`）
- **冻结非敏感契约与审计表**：`/Users/zhangjiawei/Documents/项目文档/WhatsLLM/research/NTL-R03/artifacts/`（`split_assignments.csv`, `split_manifest.json`, `dev_eda_summary.json`, `dev_eda_per_class.csv`, `stress_suite_summary.json`, `public_data_admission_manifest.json`, `public_data_sources.csv`, `cross_source_overlap_matrix.csv`, `r03_run_summary.json`）
- **本机私有运行态（不入对外报告包）**：`/Users/zhangjiawei/Documents/项目文档/WhatsLLM/.anti-codex-state/r03_local_artifacts/`（`lockbox_access_log.jsonl`, `quarantine_index.json`）与 `.anti-codex-state/tasks/ntl-r03-*.json`

**硬停止**：NTL-R03 至此完全结束。等待用户/总控审定验收后，再另发授权指令启动 NTL-R04。
