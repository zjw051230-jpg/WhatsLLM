# NTL-R01 评分证据地图

更新时间：2026-12-06 14:51 CST。本文把“推理跑通”和“分数可信”分开验收，供 N01–N10 共用；各 Notebook 的特有边界仍以其运行报告为准。

## 竞赛官方评分路径

Kaggle 的 [数据说明](https://www.kaggle.com/competitions/name-that-llm/data) 写明：`train.csv` 有 2,699 条、150 个 prompt；交互环境里的 `test.csv` 只有 3 条样例，隐藏重跑约 4,000 条，而且测试 prompt 不出现在训练集。竞赛按 18 类平均召回率计算 balanced accuracy。故 3 行预览、200/400 行训练子集 rehearsal、Notebook 普通运行成功，都只能证明相应的代码/资源/输出路径，不能产生分数。

Kaggle [竞赛页](https://www.kaggle.com/competitions/name-that-llm/overview/abstract)说明这是 Code Competition：评分运行会在隐藏 test 上重跑 Notebook；[Leaderboard](https://www.kaggle.com/competitions/name-that-llm/leaderboard)当前说明公开榜约使用 40% test，最终私榜使用其余 60%。Kaggle 的[竞赛提交说明](https://www.kaggle.com/docs/competitions)介绍从 Notebook 输出发起 Submit；本机 Kaggle CLI 2.2.4 的只读帮助也确认支持 `kaggle competitions submit <competition> -k <kernel> -v <version>`，可绑定精确 Notebook 版本。`kaggle kernels push` 成功或私有 kernel 普通运行完成，不等于已产生竞赛分数。本批 full-path rehearsal 因此仍然是 `NO_SCORE`。2026-12-06 14:56 CST 的只读 `kaggle competitions submissions name-that-llm` 返回 `No submissions found`，目前没有任何本账号官方分数可用作比较。实际正式评分应绑定精确候选 Notebook、依赖附件和输入哈希；公开榜是有标签独立样本上的部分估计，私榜则是最终留出的独立评估，不能把任一公开分数当成作者历史版本已复现的证明。

## 本地可用的带标签证据

| 证据 | 当前结果 | 可支持的结论 | 不能支持的结论 |
|---|---|---|---|
| N09 SVC 五折 OOF | 按 `prompt_id` 分折，2,699 行各预测一次；accuracy 0.43646，balanced accuracy 0.43638 | N09 的 SVC 单成员在该折分与特征实现下的本地分数 | 两套用全量官方 train 做过 Stage 2 的 LoRA 集成分数；完整集成无泄漏 OOF 需折内重训或折专属权重 |
| N09 3 行 `test.csv` | MPS 完整三成员融合路径重复运行稳定，输出契约通过 | 极小公开样例上的完整推理、融合和文件格式 | accuracy、balanced accuracy 或作者声称的 0.592 public LB |
| N01–N10 的 200/400 行训练集 rehearsal | 可检查 stage 1/2/3、运行时资源与输出结构；训练行和相关预拟合资产有重叠风险 | 运行链路、资源挂载、覆盖数及故障定位 | 竞赛分数；统一标为 `NO_SCORE` |
| Kaggle 隐藏 test Code Competition 运行 | 隐藏约 4,000 行、测试 prompt 与官方 train 分离；本批私有 full-path rehearsal 不是该评分 | 候选版本在真实隐藏分布上的公开/私有排行榜估计 | 未经精确版本绑定的作者历史分数复现；只在公开榜表现不能代表最终 60% 私榜 |

N09 的已有 OOF 证据见 [SVC_OOF.md](N09/local/SVC_OOF.md) 与 [完整评分路径审计](N09/local/REPRODUCTION_PATH_AUDIT.md)。其公开外部 pool 可用于训练；pool 不是独立标签验证集。现有 pool 审计只排除了精确/大小写空白归一化答案重复，并做了答案文本近似度敏感性检查，不能证明语义 prompt 完全不重叠。

## 外部数据的使用边界

本地已下载的 OpenRouter/OpenAI 生成集说明了其 v2 版本和许可，并撤下了由 Kaggle Benchmarks quota 生成的 1,120 行；按其 [外部数据实验记录](../../../downloads/name-that-llm-recommended-resources/github/dcw06-namethatllm/docs/external-data.md)，余下样本曾用于受控训练增强实验。它是额外训练材料，不是独立比赛验证集：其生成提示与分布来自人工构造/公开 prompt bank，且部分回答主题与比赛文本相似。旧 v1 的 Stage A 结果只作为历史记录；不得把撤下行纳入新训练或评估。

同一份实验记录显示，该外部增强 CPU 系统在 prompt-grouped CV 上从 0.4701 降至 0.4593（变化 −1.07 点，95% paired interval [−2.19, +0.08]），因此不能把“数据更多”预设为有效。另一个 matched GLM 配对实验也应按其结果表解释，不把召回变化误说成总体分数改善。相关实验只支持各自固定折分、组件和数据边界内的结论。

## 统一验收标签

- `PASS / SCORE`: 原 Notebook 预测链完整运行，输出契约通过，并且在不被训练/校准/选参接触的有标签行上可重算指标。报告训练行边界、prompt 分组、数据和模型哈希、标签映射及逐类指标。
- `PASS / NO_SCORE`: 原预测链或明确标注的全路径 rehearsal 完整跑通，输入/输出和运行阶段有证据，但样本无标签或与训练/预拟合资产重叠。用于工程复现，不称为评分通过。
- `PASS_WITH_KNOWN_RISK`: 已得到可复算分数，但仍有未消除的数据重叠、折分选择或外推风险；明确限定结论范围。
- `INCONCLUSIVE`: 部件被跳过、关键模型未加载、覆盖不足、运行未终结，或得分输入不满足预定边界。
- `FAIL`: 原逻辑阶段、输出契约或可复算指标发生明确失败；保留原日志和最小复现步骤。

要把某个 Notebook 记为“可评分复现”，必须同时有原预测链完整性证据和可信 `SCORE`；单纯 `RUNNING`、输出存在、短时完成或 leaderboard 数字都不能代替另一项。每个新结论应记录候选 SHA、Notebook/附件版本、输入与输出哈希、运行 ID、设备/时长、每类召回、失败与已知偏差。

## 当前待办

1. 完成 N07、N10 全路径 rehearsal 的终态收集；它们当前输入是官方训练样本子集，仍是 `NO_SCORE`。
2. GPU 槽释放后提交已静态验收的 N08 compfix rehearsal，验证配置目录与实际 checkpoint 路径；仍是 `NO_SCORE`。
3. 对 N01–N10 建一份逐方案数据接触矩阵，标出全量 train 预拟合成员、可做折内重训的成员、必须外部/隐藏数据评分的成员。
4. 在做任何 OOF 前冻结按 prompt 分组的验证边界，锁定对照、标签和指标；每个 notebook 不得用留出标签调融合权重。
5. 有完整候选后再安排 Code Competition 隐藏评分；公开榜只作为次级评估，私榜是最终评估范围。
