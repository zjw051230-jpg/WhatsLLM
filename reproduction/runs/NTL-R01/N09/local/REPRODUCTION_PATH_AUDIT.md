# N09 完整评分路径审计

日期：2026-12-06（Asia/Shanghai）

## 已经验证的部分

- 原始 Notebook 有 11 个单元格：四视图 TF-IDF + LinearSVC、Qwen3-8B 前 24 层 LoRA、Qwen3-14B 前 27 层 LoRA、centered-twin 特征、对数概率融合和 Sinkhorn 类别平衡。
- M3 Max 上两条 LoRA 分支与完整融合路径已对公开 test 的 3 行重复运行；Parquet 输出逐字节稳定，ID、顺序和 18 类标签契约通过。可复跑脚本和结果见 FULL_LOCAL_INFERENCE.md。
- SVC 成员已按 prompt_id 做五折 OOF，2,699 条训练行各预测一次，accuracy 为 0.43646；这只验证 SVC 分支，见 SVC_OOF.md。
- 公开 test 只有 3 行、没有标签；原 Notebook 对少于 50 行跳过 Sinkhorn。因此当前融合输出只证明小样本推理路径和格式，不能给出准确率或复核 0.592 public LB。

## 训练数据与泄漏边界

- N09 主 Notebook 说明 LoRA 第 1 阶段在 34,940 条 pool 上训练，第 2 阶段在官方 2,699 条 train 上继续训练 2 个 epoch。随 Notebook 使用的 lora8b_v1、lora14b_v1 元信息分别指向 pool-only 的 Stage A；部署用的最终 adapter 是经过 Stage 2 的完整训练集权重。因此将它们直接用于官方 2,699 行并报告 OOF/验证分数会泄漏。
- 现有训练与 pool 审计找到 0 条完全相同答案文本，也找到 0 条忽略大小写及空白后的相同答案文本。pool 有 prompt_key，但官方 train 只提供 p### ID，没有可直接比较的 prompt 文本/键；pool 的 xp... ID 与官方 ID 不同不构成语义 prompt 无重叠的证明。当前只能排除答案文本的简单重合，不能排除相同或近似提示导致的语义重叠。
- Kaggle 现有两套 adapter 的 dataset 清单与本机文件名、字节数匹配，但 Notebook 未固定 Dataset version，接口也未提供内容 hash；本机执行已复现预测逻辑，不等于证明运行时附件逐字节相同。
- 另一份 lucasboesen LoRA24 训练 Notebook 保存了单独的五折训练源码，但本地只保存其日志与 COMPLETE.json，不含折级权重/预测矩阵；它是单独的 8B 训练实验，不是 N09 当前使用的两套两阶段 adapter，不能拿它代替 N09 全模型 OOF。

## 最短可信评分方案

1. 预先固定一个按 prompt_id 分组的未触碰留出集（建议 20%，约 30 个 prompt），在运行前保存折号和随机种子。
2. 两个 LoRA 都从仅用公共 pool 得到的 Stage A 初始化；各自仅在其余官方训练 prompt 上做 Stage 2。必须确保留出 prompt 的官方答案没有进入 adapter 或 head 的训练。若要与作者报告精确比较，按 Notebook 记录的架构、截层、池化层、训练轮数和超参数执行；当前下载的最终 adapter 不能用于此留出评分。
3. 用同一训练行边界训练 SVC（公共 pool 只用于训练），让三名成员在同一未触碰留出行上预测。固定原 Notebook 的 blend、centered-twin、Sinkhorn 和标签顺序，不用留出标签重调任何权重或阈值。仅当留出样本不少于 50 行才与作者的类别平衡路径一致。
4. 保存折分、每成员概率、最终输出、seed、训练配置和分数；先跑单个小 prompt 组的模型/内存 smoke，再跑完整留出预测。报告 accuracy、balanced accuracy、macro-F1、log loss、18 类召回率和混淆矩阵。

该方案的计算风险在于两套大模型的折内 Stage 2 训练，而不是 3 行推理。原始训练记录显示单次 8B 三 epoch、2,699 行训练约 50 分钟/单卡；14B 的对应折内耗时需先实测。可先跑一折并保存完整日志，估计剩余折时间，再安排 Kaggle GPU。M3 Max 已能跑推理，但当前 MPS 脚本不是训练实现；Windows 2080 Ti 尚未连接或验证，不能把它当作已可用的训练资源。

## Kaggle 验证路径

- 先只读确认 N09 deploy kernel 的当前运行状态、GPU 配额和附件版本；当前记录中尚无 N09 Kaggle 运行结果。
- 对单纯端到端复现：私有 kernel 挂载固定版本的 train/test、pool、两套 adapter 和两个 base model，在作者原始 3 行 test 上运行完整 Notebook；比较远端与本机的 ID 顺序、类别范围和逐成员/最终预测。此项可验证 Kaggle 环境兼容，但仍无评分。
- 对可信分数：使用单独的私有验证副本，让 test 输入替换为预先固定的训练 prompt 留出行，并通过 Notebook 的完整推理路径运行三成员。记录官方训练划分只来自其余 prompts。不要通过 `KAGGLE_IS_COMPETITION_RERUN` 单独绕过小样本检查后仍把 3 行输出称为完整验证；那只能改变分支条件，不能产生标签或更多样本。
- 只有本地折内训练与一次远端运行时估时都表明 5 折计划能在可用时限内完成，再启动全部折；如果预算不够，先完成一折端到端评分路径并记录其范围，不把它外推成稳定的全数据 OOF 分数。

## 结论

N09 的全模型推理路径已在本机通过，但只覆盖 3 个无标签公开样本。最快取得可信分数的方法是新建一个按 prompt 留出的独立验证集并为两个 LoRA 重新做折内 Stage 2，再在相同留出行上运行原融合逻辑。当前最终 adapter 不满足这个评分边界；要获得 Kaggle 端到端兼容证据可以先跑原 3 行，但这和可信评分是两项不同验收。
