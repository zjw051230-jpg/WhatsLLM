# N01–N10 数据接触与 OOF 可用性矩阵

整理时间：2026-12-06 15:05 CST。只汇总本地已保存的来源、组件报告和运行记录。这里的 OOF 均是组件级证据，不能自动提升为完整 Notebook 分数。

外部候选带标签集的拆分、许可证与 public-pool 文本重合审计见[外部验证集审计](EXTERNAL_EVALUATION_AUDIT.md)。现阶段没有发现可供 N01–N10 共用且未接触的全量 18 类公开标签集。

| 方案 | 官方 train / 预拟合资产接触证据 | 本机已有带标签结果 | 完整方案评分缺口 |
|---|---|---|---|
| N01 | FAST_COMMIT 简化 SVC 在 2,699 条官方 train 上拟合；主路径还含大规模预拟合读者，目标 V22 为 403，当前源码是 latest fallback | 简化 char-SVC 的 prompt-group OOF：BA 0.2938；这不是 V22 主路径 | 精确历史版本不可得；主路径依赖 CUDA/Triton、分片 GLM 和多组附件；需要复现可核实 fallback 后走隐藏评分，或逐一重建各成员 OOF |
| N02 | NTL666 预拟合 core provenance 明确含全部 2,699 条官方训练样本；作者提及的 OOF/增益暂未独立复算 | 组件 smoke、合成 likelihood/Stage3；没有完整系统 OOF | 预拟合 core 与完整 Stage1/GLM 路径不能直接在同一 train 上打分；需 fold-specific core/成员或隐藏评分 |
| N03 | 共享 NTL666 core 使用过官方 train；PB115 特征头本身按 fold 拟合 | prompt-group OOF：简化 SVC accuracy 0.2988；PB115 头 accuracy 0.2447、GLM-vs-other AUC 0.9122（均组件级） | 缺真实 Stage1 logits、test 行 GLM likelihood 和完整融合；core 会使现有 OOF 不能代表完整 N03 |
| N04 | 54-feature `member_logp` 组件在全体 2,699 条真实训练特征上直接计算，为 in-sample；最新源码不是 403 的目标 V52 | 仅得到有限、归一化的 2,699×18 in-sample log-probability，无分数 | 没有 test 行 GLM token likelihood；需要 CUDA/`ntl-segrun`/分片，且要在 fold 内拟合 54/115 维头才可本地评分 |
| N05 | NTL666 cache provenance 含官方 train；PB115 特征覆盖全部官方 train ID，原始 head 的训练/验证边界由 OOF 脚本重建 | LR54/LR115 prompt-group OOF BA 0.1997/0.2319；五种分组种子下 LR115 均较高，但上游特征谱系未完全核验；目标 V12 为 403，当前仅 latest fallback | 结果仅是 PB115 校准头；缺主模型 logits、完整 GLM likelihood/融合与预拟合成员的 fold 专用版本 |
| N06 | NTL666 cache provenance 含官方 train；其它多模型资产也可能预拟合，尚不能对完整系统做 OOF | 原 core/readout 与 Residual 的合成 smoke；没有本地有标签 OOF | 400 行 rehearsal 只为越过 V1 50 行门槛；要评分须有 fold-specific 预拟合成员或隐藏评分 |
| N07 | Notebook 作者说明基础栈自身没有 OOF 预测；它依赖 Qwen/稀疏/冻结读出、GSQ、ATLAS 等预拟合成员 | 只有输入路径核对；当前 200 行训练样本 full-path rehearsal 正在运行 | 需要完整 Stage1 logits 与 50+ 行 GLM Stage2 覆盖证据；当前 rehearsal 与预拟合成员重叠，`NO_SCORE` |
| N08 | rehearsal 直接从官方 train 抽查询；预拟合 NTL666 等资产可能也见过这些行，只有完整数据谱系审计/逐折训练才能排除 | v1 已完整跑完 Stage1/V1/Stage3；60/200 行似然，output 契约通过；comp_stack 权重加载失败/跳过 | 当前为 `PASS_WITH_KNOWN_RISK / NO_SCORE`；compfix 需等 GPU 槽位。原训练子集和 prefit member 均不能拿来报 OOF 分 |
| N09 | 最终两个 LoRA adapter 的 Stage2 使用全体 2,699 条官方 train；公开 pool 只排除精确/规范化答案重复，语义 prompt 重叠未完全排除 | SVC 组件五折 prompt-group OOF accuracy 0.43646、BA 0.43638；pool 近似文本过滤敏感性差为 −0.00111、区间跨 0 | SVC 结果不覆盖两条 LoRA；完整集成须每折只用训练 prompts 重做 Stage2，或用平台隐藏评分 |
| N10 | PB115 全量特征与官方 train ID 一一对齐；Stage1 主 logits、预拟合成员谱系尚未获得 | PB115 115 维头三组 prompt-group OOF：N10 accuracy 0.2452 对 N03 0.2447，GLM family AUC 0.9135 对 0.9122；只代表该头 | 没有真实 Stage1 logits / test GLM likelihood / 完整 Stage3 评分；当前 200 行 rehearsal 为 `NO_SCORE`，且执行参数 `comp_w=0.0` |

## 实验解释规则

1. “fold 按 prompt 分组”本身不够：该折的标签监督头、标准化器、校准器、阈值/融合权重，以及任何预拟合缓存都必须未接触验证 prompt；无法证实时把结果降级为组件诊断或 `PASS_WITH_KNOWN_RISK`。
2. N03/N05/N10 的 PB115 OOF 可用于比较各自的小型读出头；不应用于证明 N01–N10 的完整融合优劣。尤其 N10 的 N03 同折比较只说明两个 115 维头近乎持平，不能说 N10 全系统持平。
3. N01/N02/N03/N05/N06/N08 的共享 NTL666 缓存 provenance 已指出它用过官方训练样本。若要对这些系统在官方 train 上做完整 OOF，需按 prompt fold 重建或取得每折缓存；直接读取它再预测同一批训练行会泄漏。
4. N07/N10 当前全路径 jobs 的查询文本是训练样本子集；运行日志用于覆盖、耗时、资源和代码分支验收，不将预测与真实标签比较来生成“分数”。
5. Kaggle 隐藏 test 提供 prompt-disjoint 的独立分布评分，但需要从已保存、已运行的 Code Competition Notebook 输出正式发起 Submit。正式评分前必须确认候选源码与附件版本、预期走 full rerun 分支、提交文件全 ID 覆盖；私有普通 kernel 的 `COMPLETE` 仍不是 score。

## 已有组件实验结论

- **N10 对 N03 的同折 PB115 头：** 两者使用完全相同的三组 prompt-group 五折划分和 115 维输入。加入 20% SVC 后，18 类 accuracy 差为 `+0.00049`，按 150 个 prompt 做的 paired cluster-bootstrap 95% CI 为 `[-0.00222, +0.00321]`，跨 0；macro-F1 也无明确变化。log loss 改善 `−0.01324`（95% CI `[-0.01550, -0.01122]`），GLM-vs-non-GLM AUC 改善 `+0.00134`（95% CI `[+0.00058,+0.00212]`）。当前最稳妥解读是 SVC 对该小头的概率排序有微小帮助，不能说 18 类预测或完整 N10 更好。SVC 内部概率校准不是 prompt-grouped，且 PB115 上游 GLM 似然未在此实验重算。
- **N05 LR115 对 LR54：** 五个 shuffled prompt-group seeds 上，LR115 的 18 类 BA 平均提高 `+0.0264`，五次均同向；但源码同时把 `C` 从 `0.05` 改为 `0.025`，所以不能把差异单独归因于新增 61 个特征。上游预计算特征谱系也未完全核验，结果不代表主集成。
- **公开外部生成集增强：** 已有受控实验中，增加外部 passages 后 CPU 系统 grouped BA 从 `0.4701` 降至 `0.4593`，每折均下降；这证明外部样本不能默认提高泛化，需固定独立/分组边界逐来源测试。
- **N09 LoRA 集成：** MPS 对三条无标签公开 test 的重复推理 hash 稳定；SVC 分支有 prompt-group OOF，但 LoRA Stage2 接触过全量官方 train。完整两阶段 LoRA 集成不能从现有 SVC OOF 或同 train 上的 LoRA 输出推断成绩。

## 来源记录

- 本地逐方案依据：`N01/PIPELINE-AUDIT.md`、`N01/local-assessment/CHAR_SVC_GROUP_CV.md`、`N02/REPORT.md`、`N03/local-assessment/REPORT.md`、`N04/PIPELINE-AUDIT.md`、`N05/local-assessment/REPORT.md`、`N06/REPORT.md`、`N07/README.md`、`N08/FULLPATH_AUDIT.md` 与 `N08/kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md`、`N09/local/SVC_OOF.md`、`N10/local-assessment/REPORT.md`。
- 竞赛评分机制与 Code Competition 提交步骤：[Kaggle 竞赛说明](https://www.kaggle.com/docs/competitions)、[Name That LLM 数据页](https://www.kaggle.com/competitions/name-that-llm/data)、[Name That LLM Leaderboard](https://www.kaggle.com/competitions/name-that-llm/leaderboard)。
