# N09 SVC 成员的分组 OOF 评分

## 结果

- 总体 OOF accuracy：**0.4364579474**。
- 总体 balanced accuracy：**0.4363783246**。
- 五折均按 `prompt_id` 分组，使用与本地参考 LoRA24 OOF 代码相同的 `RandomState(0)` prompt fold 分配。每条官方训练记录恰好预测一次，且同一 prompt 不跨折。
- 每折行数：540、539、540、540、540；总计 2,699 行，150 个 prompt。OOF 预测 CSV 与 summary JSON 独立重算指标一致。
- 该分数接近 N09 Notebook 报告的 SVC CV 约 0.435（差约 0.00146）。
- 最低召回类别为 `kimi-k3` 0.100、`glm-5.3` 0.167、`gpt-5.6-sol` 0.200、`glm-5.3-flash` 0.220、`claude-fable-5` 0.221。
- 最大混淆流是 `gemini-3.7-flash → gemini-3.8-flash`（75/150）；`glm-5.3` 与 `glm-5.3-flash` 双向合计 58 次，`gpt-5.6-sol` 与 `gpt-5.6-terra` 双向合计 58 次。说明 n-gram 基线主要受相近模型版本区分能力限制。

## 方法

逐折运行 N09 cell 3 的原始四视图 TF-IDF + `LinearSVC(C=0.5, class_weight='balanced')`。训练集仅含该折之外的官方训练行，再加 34,940 条 Notebook 使用的 `pool_v1.parquet`；特征向量器仅在对应折训练文本上拟合。验证行按官方 `model` 标签评分。各折特征矩阵顺序按 `N09/local/evaluate_svc_oof.py` 保存。

## 解读范围

这是 **SVC 单成员按官方 `prompt_id` 分组留出的 OOF 结果**，不是两套 LoRA + SVC 的完整集成分数。LoRA checkpoint 的 Stage 2 使用过全量官方训练集，所以对这 2,699 行直接推理会泄漏；要取得完整集成的可信 OOF 评分，必须有 fold 专用 LoRA 权重/OOF 特征，或重训每个 fold 的 LoRA。另检查了 train 与 pool：没有完全相同或忽略大小写/空白后的答案文本，两个表内也没有重复答案文本。pool 的 `prompt_id` 使用 `xp...`，官方训练使用 `p###`，因此 ID 交集为零不能证明语义问题相同的 prompt 不重叠；审计脚本与明细见下方。当前结果按 prompt 留出并使用完整公开 pool，仍不宣称绝对零语义泄漏。

公开 test 只有 3 行且无标签，无法计算竞赛完整测试分数。作者声称的 0.592 public LB 也尚未独立验证。

## 近似 pool 文本过滤敏感性

对 `pool_v1` 计算每条文本到官方 train 的最大内容 TF-IDF cosine（无标签规则），全局排除 132/34,940 条相似度 ≥0.3 的 passage 后，按同样 folds/模型重跑 SVC OOF：accuracy `0.43535`（原 `0.43646`，差 `−0.00111`），macro-F1 `0.42376`（原 `0.42493`，差 `−0.00117`）。2,000 次 prompt-cluster paired bootstrap 的 accuracy 差 95% CI `[-0.00556,+0.00296]`、macro-F1 `[-0.00576,+0.00295]`，均跨 0。

这只说明过滤近似答案文本对本组 SVC OOF 的可见影响很小且方向不确定。cosine 是答案文本相似度代理，不等于 prompt 匹配或泄漏判定；bootstrap 以固定预测为条件，不含重训和 split 不确定性。结果保存在 `outputs/svc_oof_pool_filter_sensitivity.json`、`outputs/svc_oof_pool_filter_bootstrap.json`，脚本为 `evaluate_svc_pool_filter_sensitivity.py` 与 `bootstrap_pool_filter_sensitivity.py`。

过滤令 110/2,699 条预测变类，20 条错误变正确、23 条正确变错误，净减少 3 条正确；最大 Gemini 混淆只减少 1 条，GLM 主混淆增加 3 条。这些是固定 OOF 的描述，不能作为逐类效果结论。明细见 `outputs/svc_oof_pool_filter_error_analysis.json` 和 `analyze_svc_pool_filter_errors.py`。

## 产物

- 脚本：`evaluate_svc_oof.py`
- OOF 明细：`outputs/svc_oof_predictions.csv`（SHA-256 `4a8284355c5c79096de4cb063571580c9625d44cf09b286c21e96f88a235494b`）
- 汇总：`outputs/svc_oof_summary.json`（SHA-256 `6d123b8f7704b19dd55322290235776448b79df1db5091ecc74e2b13de68bf90`）
- 分类指标：`outputs/svc_oof_class_metrics.csv`（SHA-256 `85d65b093be1f01d1d19bae3d60deddcbfa73b4574ec89642e83b474d9206ef7`）
- 混淆流：`outputs/svc_oof_top_confusions.json`（SHA-256 `1bbd88470923f07c7ef24717c05617649187ed1a27cdd4066a20e95b3d053bb8`）
- Pool 重复审计脚本：`audit_pool_overlap.py`
- Pool 重复审计结果：`outputs/pool_overlap_audit.json`（SHA-256 `3fca7eb14a927de0fd91a4ff21ad70040c98050c2c472d7cd5f3405affc653c4`）
