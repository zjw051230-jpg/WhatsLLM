# NTL-R03-01｜自主验证契约与前瞻封存规范（M0 Validation Contract）

日期：2026-12-07（Asia/Shanghai）  
对应代码：`src/whatsllm/{schema.py, csv_utils.py, split.py, lockbox.py, metrics.py, stress.py}`  
对应工件：`research/NTL-R03/artifacts/{split_assignments.csv, split_manifest.json, stress_suite_summary.json, r03_run_summary.json}`

---

## 1. 竞赛契约简报（Competition Brief）

| 契约维度 | 冻结口径 | 来源与核查状态 |
|---|---|---|
| **比赛与任务** | [Kaggle Name That LLM](https://www.kaggle.com/competitions/name-that-llm)：从单段散文识别 18 个精确前沿 LLM 版本 | 官方概览与本机官方数据核验通过 |
| **官方训练集** | `reproduction/data/official/train.csv`（SHA-256：`40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`），严格 4 列 `id,prompt_id,text,model`，**2,699 行 / 150 个唯一 `prompt_id` / 18 个精确标签**（149 题满 18 类，1 题缺 `claude-fable-5` 1 条） | 本机确定性严格 CSV 校验通过 |
| **隐藏测试集** | 约 4,000 条、**无 `prompt_id`、全部为未见过的 Prompt**，40–250 词；**类别比例不均，且公开榜（约 40%）与私有榜（约 60%）类别比例不同** | 官方说明；禁止假设 18 类等量或每题满 18 条 |
| **评价指标** | **Balanced Accuracy** = 18 类精确 recall 的算术均值（每类等权 $1/18$） | 自主实现于 `src/whatsllm/metrics.py` |
| **离线提交与时限** | Code Competition，关闭互联网（`internet=False`），≤ 9 小时，输出 `submission.parquet`（`id,model`） | R06/R07 硬约束（R03 零提交） |
| **截止时间** | 入赛及合队截止 `2027-01-06 23:59 UTC`（北京时间 `2027-01-07 07:59`）；最终提交截止 `2027-01-13 23:59 UTC`（北京时间 `2027-01-14 07:59`） | R02 联网核查一致；完整 Rules 逐字全文仍待后续人工核阅 |

### 18 个规范标签顺序（`CANONICAL_LABELS`，按字母序冻结）
1. `claude-fable-5` (`anthropic`) · 2. `claude-opus-4-6` (`anthropic`) · 3. `claude-opus-4-8` (`anthropic`) · 4. `claude-opus-5` (`anthropic`) · 5. `claude-sonnet-5` (`anthropic`)  
6. `gemini-3.1-pro-preview` (`google`) · 7. `gemini-3.6-flash` (`google`) · 8. `gemini-3.7-flash` (`google`) · 9. `gemini-3.8-flash` (`google`)  
10. `glm-5.3` (`zai`) · 11. `glm-5.3-flash` (`zai`)  
12. `gpt-5.5` (`openai`) · 13. `gpt-5.6-luna` (`openai`) · 14. `gpt-5.6-sol` (`openai`) · 15. `gpt-5.6-terra` (`openai`) · 16. `gpt-6-astra` (`openai`)  
17. `kimi-k3` (`moonshot`) · 18. `qwen3.8-max` (`qwen`)

---

## 2. 非转导确定性切分算法与冻结哈希

- **算法版本**：`NTL-R03-SHA256-PROMPT-LOCKBOX-V1`
- **公开固定种子**：`NTL-R03-PROSPECTIVE-LOCKBOX-V1`（首次满足结构契约即冻结，未枚举种子挑分）
- **输入严格解析**：使用 `src/whatsllm/csv_utils.py::read_strict_csv` 逐行检验表头与列宽（禁止 `pandas` 将多余第 5 列静默吸收为索引），全列字符串类型、拒绝空值/空文本/重复 ID/未知标签/缺失类别。
- **非转导分组规则（零文本/零标签/零风格接触）**：
  1. 提取全部 150 个唯一 `prompt_id`，按 `(SHA-256("NTL-R03-PROSPECTIVE-LOCKBOX-V1::" + prompt_id), prompt_id)` 升序排序；
  2. 前 **30 个** `prompt_id` 整组划入 `prospective_lockbox`（`dev_fold = -1`），共 **540 行**（30 × 18，18 类全覆盖）；
  3. 其余 **120 个** `prompt_id` 整组划入 `dev`（共 **2,159 行**），按排序下标 `idx % 5` 轮询分配至 `dev_fold ∈ {0, 1, 2, 3, 4}`（每折严格 **24 个 prompt**；fold 0–3 各 432 行，fold 4 为 431 行，缺 1 条 `claude-fable-5`，5 折均覆盖全部 18 类）；
  4. 输出表 `research/NTL-R03/artifacts/split_assignments.csv` 按 `id` 升序排列，**仅含 4 列 `id,prompt_id,partition,dev_fold`**（不含 `text`、不含 `model` 标签）。

### 冻结哈希清单（双次运行及输入行序随机打乱后完全一致）
- 官方输入 `train.csv` SHA-256：`40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`
- 规范切分记录 `canonical_split_sha256`：`03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35`
- 规范切分清单 `manifest_canonical_sha256`：`35671200f6cbd71a466343a9312a8aef30b1506cc1db43404729f79a6e98c2d8`
- 磁盘文件 `split_assignments.csv` SHA-256：`7257ae846d2b820be42028cd8ac0538860f5613e0bc1c65a705a338b4e550503`
- 磁盘文件 `split_manifest.json` SHA-256：`4ac8e52e360e0cb3cfac2588ab8647bd38f101a1035a39420d3e3b2a1a0d3eb2`

---

## 3. 前瞻封存（Prospective Lockbox）与程序化访问控制

### 3.1 历史暴露诚实声明
R01 与 R02 已观察过全部 150 个官方 prompt（含难类诊断与标点统计），因此本轮 30 题封存**不能消除历史暴露，绝不称为“无历史泄漏独立测试集”**。其明确命名为 **`prospective_lockbox`（前瞻封存）**，用于阻断自 R03 起的一切后续特征选择、调参、早停、融合与选模泄漏。

### 3.2 代码级硬隔离（`src/whatsllm/lockbox.py`）
1. **固定信任摘要锚点**：`authenticate_split` 强校验官方输入 `TRUSTED_OFFICIAL_TRAIN_SHA256`、切分记录 `TRUSTED_CANONICAL_SPLIT_SHA256`、清单 `TRUSTED_MANIFEST_CANONICAL_SHA256`，并按 `prompt_id` 哈希重算路由。任何整题互换或重签伪造清单都会触发 `LockboxAccessError`。
2. **默认工作入口 `load_dev_only`**：校验信任摘要后，按已鉴权 Dev ID 流式筛选并**仅返回 2,159 条 Dev 行**；全程不读取/不校验 Lockbox 标签，并将读取事件记入本机 `.anti-codex-state/r03_local_artifacts/lockbox_access_log.jsonl`。
3. **旧缓存路径阻断 `reject_legacy_cache_path`**：先做 `Path.resolve(strict=False)` 消除 `..`/`.` 绕过，再拒绝任何指向 `pb115`、`prefit`、`ntl666`、`dahal/lora`、`reproduction/runs/ntl-r01` 等全量预拟合缓存的路径。
4. **R06 单次原子解封门 `load_prospective_lockbox`**：
   - R03–R05 任何调用无条件抛出 `LockboxAccessError`；
   - 仅当 `phase == "R06"`、`unlock_token == "R06_PREREGISTERED_SINGLE_OPENING"`，且 `preregistration_path` 为严格 JSON（拒绝 `NaN`/`Infinity`）并包含非空 `candidate_id`、`comparator_id`、`gross_regression_rule`、`authorized_stage == "R06"` 与匹配的 `expected_split_manifest_sha256` 时，才尝试以 `os.open(..., O_CREAT | O_EXCL | O_WRONLY)` 在**唯一固定目录 `DEFAULT_STATE_DIR`**（不接受调用方覆写路径）原子创建 `lockbox_single_opening.lock`；并发或二次打开一律失败闭锁。
   - R06 唯一一次打开后禁止依据封存结果继续试错并宣称无偏评估；仅在最终提交方案锁定且获另轮授权后，方可将全量 150 题用于最终提交重训。
5. **单向官方重合隔离门 `isolated_official_overlap_gate`**：供 M1 外部池筛重使用，硬编码固定阈值 `OFFICIAL_OVERLAP_COSINE_THRESHOLD = 0.30` 与 `OFFICIAL_OVERLAP_MAX_FEATURES = 25000`（不暴露可调阈值防二分搜索逼近 Lockbox 相似度），**仅返回候选侧布尔隔离标记与汇总计数**，绝不返回分区（`dev`/`lockbox`）、匹配官方 ID/prompt_id/标签/正文或逐行相似度。

---

## 4. 指标器、配对 Bootstrap 与 OOF/压力测试契约

1. **指标器（`src/whatsllm/metrics.py`）**：
   - 严格按 `id` 对齐（严禁默认行序拼接），对重复/缺失/多余 ID、未知标签、非 2D/错列序概率矩阵、NaN/Inf、负值、**单元素 `> 1.0`** 或行和偏离 `1.0` 超过 `1e-5` 均 fail closed。
   - Balanced Accuracy 严格按全部 18 类 recall 均值计算；若任一类支持度为 0，默认抛出 `EvaluationContractError`；仅当显式传入 `allow_incomplete_classes=True` 时，将 `balanced_accuracy_18` 设为 `None`、`ba_status = "UNAVAILABLE_MISSING_CLASSES"`、显式列出 `missing_classes`，绝不静默缩小分母。
2. **整题配对 Cluster Bootstrap**：固定种子按完整 `prompt_id` 组对两方案共同有放回重抽样；显式计数并跳过缺类不可评样本（`n_unscoreable_missing_class_draws`），报告可评抽样率、均值与 95% 分位区间，并在题组数不足（<30）时输出小样本警示（CI 仅作不确定性参考，不视作保证）。
3. **未来 OOF 数据契约（`validate_oof_contract`）**：要求每个 Dev ID 恰好预测一次、零 Lockbox ID、折号为严格整数 `0..4`（拒绝浮点截断）、`y_true` 与 `load_dev_only` 权威真值逐 ID 一致，且强制要求非空折级 `provenance_meta`（每折声明 `fit_scope == "train_fold_only"`，拒绝任何 `prefit`/`full_train`/`global`/`ntl666`/`pb115` 痕迹）。未来融合权重、校准与超参选择必须采用**嵌套内折分组 OOF**。
4. **预定义压力测试夹具（`src/whatsllm/stress.py`，固定种子 `20261207`，零训练/零聚类/零分数）**：
   - `prior_shift`：Dirichlet $\alpha \in \{0.5, 1.0, 2.0\}$，同时变动家族比例与族内兄弟比例；
   - `incomplete_groups`：按 $n \in \{1, 2, 4, 8\}$、混合规模与同族密集（`sibling_heavy`）在**同一真题内无放回抽样**（先抽样再留供未来盲聚类），全局唯一 `audit_group_id`，单样本标注 `row_local_fallback_required=True`，推理帧严格剥离 `prompt_id` 与一切真值/分组列（含大小写与空白变体检验）；
   - `length_shift`（短偏/长偏）与 `composite_shift`（在同一批无放回样本上依次叠加先验权重 → 最长筛选 → 不完整题组子采样，三阶段同体无重复）；
   - `negative_failure_injection_suite`：14/14 项负例契约校验全部 fail closed 通过。
