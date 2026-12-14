# N09 完整评分路径审计

日期：2026-12-06（Asia/Shanghai）

## 已经验证的部分

- 原始 Notebook 有 11 个单元格：四视图 TF-IDF + LinearSVC、Qwen3-8B 前 24 层 LoRA、Qwen3-14B 前 27 层 LoRA、centered-twin 特征、对数概率融合和 Sinkhorn 类别平衡。
- M3 Max 上两条 LoRA 分支与完整融合路径已对公开 test 的 3 行重复运行；Parquet 输出逐字节稳定，ID、顺序和 18 类标签契约通过。可复跑脚本和结果见 FULL_LOCAL_INFERENCE.md。
- SVC 成员已按 prompt_id 做五折 OOF，2,699 条训练行各预测一次，accuracy 为 0.43646；这只验证 SVC 分支，见 SVC_OOF.md。
- 公开 test 只有 3 行、没有标签；原 Notebook 对少于 50 行跳过 Sinkhorn。因此当前融合输出只证明小样本推理路径和格式，不能给出准确率或复核 0.592 public LB。

## 训练数据与泄漏边界

- N09 主 Notebook 说明 LoRA 第 1 阶段在 34,940 条 pool 上训练，第 2 阶段在官方 2,699 条 train 上继续训练 2 个 epoch。随 Notebook 下载的 `lora8b_v1`、`lora14b_v1` 文件夹中的 adapter 与 heads 是**部署用的最终 Stage 2 权重**；`meta.json` 的 `stage_a` 字段只记录其父 checkpoint 路径，不表示当前 adapter 仍是 Stage A。它们看过全部 2,699 条官方 train，不能用于同一批数据的 OOF 初始化。N09 的 Stage 2 训练源码不可用时，需要从 pool-only Stage A 起点重建。
- 现有训练与 pool 审计找到 0 条完全相同答案文本，也找到 0 条忽略大小写及空白后的相同答案文本。pool 有 prompt_key，但官方 train 只提供 p### ID，没有可直接比较的 prompt 文本/键；pool 的 xp... ID 与官方 ID 不同不构成语义 prompt 无重叠的证明。当前只能排除答案文本的简单重合，不能排除相同或近似提示导致的语义重叠。
- Kaggle 现有两套 adapter 的 dataset 清单与本机文件名、字节数匹配，但 Notebook 未固定 Dataset version，接口也未提供内容 hash；本机执行已复现预测逻辑，不等于证明运行时附件逐字节相同。
- 另一份 lucasboesen LoRA24 训练 Notebook 保存了单独的五折训练源码，但本地只保存其日志与 COMPLETE.json，不含折级权重/预测矩阵；它是单独的 8B 训练实验，不是 N09 当前使用的两套两阶段 adapter，不能拿它代替 N09 全模型 OOF。

## 最短可信评分方案

1. 预先固定一个按 prompt_id 分组的未触碰留出集（建议 20%，约 30 个 prompt），在运行前保存折号和随机种子。
2. 两个 LoRA 都从仅用公共 pool 得到的 Stage A 初始化；各自仅在其余官方训练 prompt 上做 Stage 2。必须确保留出 prompt 的官方答案没有进入 adapter 或 head 的训练。若要与作者报告精确比较，按 Notebook 记录的架构、截层、池化层、训练轮数和超参数执行；当前下载的最终 adapter 不能用于此留出评分。
3. 用同一训练行边界训练 SVC（公共 pool 只用于训练），让三名成员在同一未触碰留出行上预测。固定原 Notebook 的 blend、centered-twin、Sinkhorn 和标签顺序，不用留出标签重调任何权重或阈值。仅当留出样本不少于 50 行才与作者的类别平衡路径一致。
4. 保存折分、每成员概率、最终输出、seed、训练配置和分数；先跑单个小 prompt 组的模型/内存 smoke，再跑完整留出预测。报告 accuracy、balanced accuracy、macro-F1、log loss、18 类召回率和混淆矩阵。

最重的计算不只是折内 Stage 2：N09 的 Stage 2 可执行训练源码未取得，需按 Notebook 已披露的训练配方及 metadata 重建。当前目标 pool 是原始 `pool_v1` 全量 34,940 行、2,252 个 prompt 组；按本机 triplet batching 计算为 2,071 次更新。旧训练尝试额外套用了 later part-two 的 cosine≥0.3 过滤，且最早一次漏掉 final norm；两次均已隔离。Stage A 与 fold runner 已改用完整原始 pool，并强制核验 Identity final norm。2026-12-07 新的 8B Stage A 完成全量 pool 一步 smoke 后被用户要求停止；最后日志更新 30，唯一持久 checkpoint 是 update 1，详见[本机状态报告](STATUS_REPORT_2026-12-07.md)。M3 Max 所需 Qwen 8B/14B trunk shard 与 public pool 已本地缓存；本轮没有下载新模型，不使用 Kaggle、Windows GPU、GLM 权重或超过 50 GB 下载。

## 已完成的 Kaggle 验证与本机评分边界

- N09 私有 EOS 审计 v1 已完成。它在公开 3 行上执行完整推理，Kaggle 输出 ID 顺序、类别范围与本机一致；回拉后的 11 个 cell source 与上传候选完全相同。详细证据见 `../kaggle-v1/KAGGLE_VALIDATION_V1.md`。
- 该运行不是可信评分：公开 test 只有 3 行且无标签。Kaggle EOS 为 `<|im_end|>`/151645，本机默认 EOS 为 `<|endoftext|>`/151643；强制本机对齐后 3 行 argmax 保持不变，但没有比较逐行概率。
- 完整 LoRA 集成的可信分数只能来自 prompt-disjoint 留出：从 pool-only Stage A 开始，两个 LoRA 只在其余 prompts 上做 Stage 2，再运行原融合逻辑。现有全量 Stage 2 adapter 不能用于给同一批官方训练行计分。用户已要求停止 Kaggle，任何后续评分只考虑本机路径。
- 本机若具备经核实的原训练代码与资源，先做一折训练并保存折专用权重、日志和概率，再评估能否扩大到五折；在训练源或资源未确认前，保留 SVC OOF 与三行推理兼容性结果，不外推为完整 N09 CV。

## 结论

N09 的 MPS 完整推理路径已在本机通过，但公开 test 只有 3 行、没有标签。SVC prompt-group 五折 OOF 是目前唯一有效的 N09 训练集分数。2026-12-07 的 8B fold 0 训练曾给出 0.77037，但它从全量 Stage 2 checkpoint 初始化，已隔离并标为 `INVALID_LEAKED_INITIALIZER`；后续 Stage A 重建也因最终 norm 不一致在 update 60 停止。见 `stage2-mps/INVALID_STAGE2_FOLD_RUN.md`、`stage2-mps/INVALID_STAGE_A_RUN.md`。要得到有效 LoRA OOF，先修正并验证 Stage A / Stage 2 的表示路径，再按 prompt 折训练。完整推理结论与训练/泄漏审计分开记录。
