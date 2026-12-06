# N09 复现准备与新增审计

记录时间：2026-12-06 10:07 CST。原始目标仍是 `two-stage-lora-on-the-public-pool`，latest 源码 SHA-256 `12e1e65bbc48a2839842d439fd7ae3846b9bf0d9913c4cdc308ebc698974b3fb`。

## 已补齐的作者资料

通过 Kaggle API 只读下载同一作者的后续 Notebook `nishantdahal/two-stage-lora-part-two`，源码保存在 `research-sources/two-stage-lora-part-two/`，SHA-256 `10ea965c83cf515a8ab98099f87bc6f41160fbf662e9edee6af84118405b6855`。它不是 N09 的训练代码，也不是本次目标版本：它报告旧版 0.592 public LB / 0.593 CV；后续版改用更大的语料、Qwen3-14B、Qwen2.5-14B 和 DeBERTa，并报告 0.620 public LB / 0.642 CV。上述分数是 Notebook 自述，未由本次工作独立确认。不能把后续版的结果登记为 N09 复现结果。

这份后续源码对旧方案有两条有用线索：

- 新 pool 的作者额外排除与比赛 train 文本内容 TF-IDF cosine ≥0.3 的 passages，理由是某些公开语料可能回答重建过的比赛提示词；这是语义近似风险的证据，不证明旧版 pool 存在同等泄漏。
- 后续 Qwen3-14B checkpoint 保存了训练时 EOS token ID，避免 Kaggle 模型副本的 tokenizer EOS 与训练 tokenizer 不一致。旧版 `lora14b_v1/meta.json` 没有 `eos_id`；本机 HF 14B tokenizer 明确是 `<|endoftext|>` / ID `151643`。Kaggle 14B base 的 shard 文件名和大小已匹配，但其 tokenizer 文件没有包含在此前的 shard manifest 中；本轮 Kaggle model-file listing API 返回 404，尚未核实远端实际 EOS。因此这仍是远端兼容性检查项，不是已确认的旧版错误。N09 Kaggle 日志/诊断需记录远端 `tok.eos_token_id`。

作者公开的 `two-stage-lora-on-the-public-pool` 是推理 Notebook，不含 LoRA 训练循环。当前缓存的两个最终 adapter 都经 Stage 2 看过全部 2,699 行官方训练集；直接在同一批数据上评分会泄漏。要做可信全模型验证，至少需要 pool-only Stage A 初始化，再按 prompt 分组留出官方训练行，只用其余行训练 Stage B、SVC 和分类头，最后对留出行运行原融合逻辑。旧版精确 Stage A 训练代码未找到；另一个 LoRA24 五折训练 Notebook可作实现参考，但其模型和配方不同，不能作为 N09 的直接证据。

为找训练脚本，尝试拉取作者引用的 `lightningv08/ntl-lora24-fivefold-training`，Kaggle `GetKernel` 返回 403，按“取不到就先跳过”不再重试。当前本地已下载的 `lucasboesen/name-that-llm-train-lora24-s7` 有可参考的 Qwen3-8B 五折训练实现，但它是单阶段、不同 seed/超参数，没有 14B 或 N09 的 Stage A，不能直接给 N09 可信全模型分数。

## pool_v1 近似文本审计

复现后续 Notebook 描述的内容 TF-IDF cosine 检查方法：将官方 2,699 条训练文本与 `pool_v1.parquet` 的 34,940 条文本合并拟合 `TfidfVectorizer(stop_words="english", sublinear_tf=True)`，再用 L2 归一化稀疏点积计算每条文本的最大跨集相似度。

- pool 中 132/34,940 条（0.378%）对某个官方训练回答的最大相似度 ≥0.3；19 条 ≥0.5。
- 官方训练中 176/2,699 条（6.52%）能找到相似度 ≥0.3 的 pool 文本；20 条 ≥0.5。
- 最大相似度为 0.65994。两边最高相似度分布、计数与逐行分数保存在 `local/outputs/pool_v1_similarity_audit.json` 和 `pool_v1_similarity_scores.npz`。

这是答案内容相似度代理，不是 prompt 文本匹配，也没有证明相同提示、标签泄漏或模型记忆。它提示正式 OOF 计划要比较原始 pool 与按官方训练文本 cosine ≥0.3 过滤的 pool 两组；过滤只能使用无标签文本相似度规则，不能依据留出标签调参。此过滤结果也不能追溯替换作者原始 CV。

按该文本规则全局移除 132 条 pool passage 后，重新运行与原 SVC 评估相同的五折 `prompt_id` OOF（同 seed、特征视图、分类器）。accuracy 从 `0.43646` 变为 `0.43535`（差 `−0.00111`），macro-F1 从 `0.42493` 变为 `0.42376`（差 `−0.00117`）。按 150 个 prompt 对同一组预测做 2,000 次 paired cluster bootstrap：accuracy 差 95% CI `[−0.00556, +0.00296]`，macro-F1 差 `[−0.00576, +0.00295]`，均跨 0。当前固定 OOF 预测没有显示该过滤会稳定改善 SVC；区间不包含重新拟合、折分选择或完整 LoRA 集成的不确定性。复跑命令见 `local/evaluate_svc_pool_filter_sensitivity.py` 和 `local/bootstrap_pool_filter_sensitivity.py`。

过滤后 110/2,699 条 OOF 预测类别改变（4.08%）；其中 20 条从错变对、23 条从对变错，正确数净减 3。最大既有混淆 `gemini-3.7-flash → gemini-3.8-flash` 从 75 条变 74 条，`glm-5.3 → glm-5.3-flash` 从 34 条变 37 条。逐类召回波动不宜单独解释，固定 OOF 误差变化见 `local/outputs/svc_oof_pool_filter_error_analysis.json`。

## Kaggle / 本机准备状态

- N09 原 Notebook 的部署副本与原始 Notebook SHA 完全相同，11 个 cell 源码均逐字节一致；metadata 已配置本人私有 kernel、竞赛数据、两个原作者 Qwen3 base model 和 `ntl-two-stage-lora` dataset，未创建 Kaggle 运行。
- 另准备私有 EOS 诊断副本 `deploy-eos-audit/`，只在 cell 5 加一条 `print` 输出远端 tokenizer token 和 ID；package audit 确认只有 cell 5 有变动，预测逻辑未变。候选 slug `zhangjiaweii/ntl-r01-n09-eos-audit`，Notebook SHA-256 `c469b6333c4894167be35b8caff92f1f924719cd4b1baa23ed0a2bd10e2fc38e`。它等待 batch GPU session 槽位，不会覆盖原始部署副本。
- 2026-12-06 10:06 CST 再查：N10 compatibility v1 和 N08 200 行 full-path rehearsal v1 仍 `QUEUED`。两者日志/输出尚无新证据，两个 batch GPU 提交位仍被占用；N07 旧 compatibility v1 仍 `ERROR`，N02/N03/N08 预览 v1 仍 `COMPLETE`。没有重推或取消任务。
- N09 已有 M3 Max 的 8B、14B 及完整融合路径重复运行证据；无标签公开 test 仅 3 行，不能计分。Kaggle 全路径运行仍未开始。

## 下一步

1. 等待 N08/N10 任一队列任务终结，读取日志并按原始验证脚本检查附件、设备、EOS token、逐成员预测和输出契约。
2. N07 的路径修复 rehearsal 优先等待空出的 GPU session；其后依队列清单运行其余已准备的私有 full-path 候选。
3. N09 先用原始 3 行公开 test 做 Kaggle 环境复现并与本机逐成员输出核对；这只验证平台兼容性，不给分。可信 OOF 另行实现折内 Stage A/B，不把当前全量 Stage 2 adapter 用于其官方训练集评分。
