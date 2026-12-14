# 文献与既有方案对照

2026-12-13 · DESIGN_AND_SYNTHETIC_ONLY · LOCAL_RESEARCH_ONLY · NOT_SUBMISSION_CLEARED

[判断报告](R11A_ASTRA_DECISION.md) · [数学附录](MATHEMATICAL_NOTE.md) · [文件指纹](FREEZE.json)

## 一手文献能支持什么

**为什么要区分题材与作者。** Altakrori、Cheung 和 Fung 在 [The Topic Confusion Task，§3、§7.1](https://aclanthology.org/2021.findings-emnlp.359/) 中改变训练与评估时作者和主题的对应关系，观察哪些错误与主题一致。这里的完整题块每种模型各有一个回答，类别和题号的出现频数已平衡。可疑的是同一模型在不同题材下的变化能否跨题复现。人类作者实验无法证明模型回答的题均值只携带内容。

**为什么尝试交换统计量。** Zhou 等在 [Domain Generalization with MixStyle，式 5–6](https://arxiv.org/pdf/2104.02008) 对图像网络特征的实例均值和标准差做随机插值。R11A 的统计单位是一题中所有类别的回答，只重组均值，采用同源供体的全部组合，保持尺度固定。前者给出研究动机，不能把图像实验的效果外推到文本作者识别。任务书的 OpenReview 入口未返回可读全文，核查使用作者的 arXiv 版本。

**为什么不用因果语言。** Rothenhäusler 等的 [Anchor regression，§2](https://arxiv.org/pdf/1801.06229) 通过残差在锚变量张成空间上的投影改变损失，在特定结构模型与分布偏移集合下讨论稳健性。同题均值包含目标回答自身，其外生性没有保障。R11A 断开的是已观察到的残差和供体之间的配对，无法据此认定对题材进行了因果干预。

**为什么可以不生成所有组合。** van der Maaten 等在 [Learning with Marginalized Corrupted Features，式 3](https://proceedings.mlr.press/v28/vandermaaten13.pdf) 中从期望损失出发说明平方损失可以解析处理特征扰动。此处随机性来自经验供体索引，同一供体的各坐标共享该索引。二次映射会引入交叉项和四阶矩。附录第 3 节直接使用向量二阶矩矩阵，未假设各维独立。

**为什么不能把增强视为增加独立样本。** Chen、Dobriban 和 Lee 的 [A Group-Theoretic Framework for Data Augmentation](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f4573fc71c731d5c362f0d7860945b88-Abstract.html) 将变换平均与分布不变性、方差降低联系起来。R11A 的同源重组未证明保留类条件分布。两类和 18 类反例都能改变这一分布。即使全部遍历供体，仍须以原始题为配对重抽样单位。

[赛事摘要入口](https://www.kaggle.com/competitions/name-that-llm/overview/abstract) 未返回可引用正文。任务定义、18 类 BA、数据范围与阈值取自研究任务书和已封存的项目材料，没有独立确认线上规则、榜单或提交资格。没有登录或操作竞赛账户。本文未采用外部竞赛实现。

## 既有方案逐一核对

本地定位均相对项目根目录。只列核对过的函数与研究材料，历史文件不随本包分发。R11 仅依据任务书中的机制描述，未访问其文件、进程或结果。

| 既有方案和定位 | 操作对象 | 与本轮的关系 |
|---|---|---|
| R07 PC-CFE，`r07/track_a1b_sparse_pccfe.py` 第 92 行起 | 将同题线性分数按列居中，在出现的类别上计算条件交叉熵，与原始交叉熵组合 | 居中后没有加回独立的供体均值。交叉熵含非线性归一项，LS 的平方损失恒等式不能套用 |
| R08 Soft-NAP，`r08/bounded.py` 第 402 行起，分支 10 | 从题目散度矩阵 P 取方向，用 P 与 W+B 的相对能量控制衰减 | 该算子改变单篇表示。Qswap 固定单篇映射，改变的是训练矩阵中残差与供体的配对。R08 Row10+B8 仅作为历史 p0 |
| R09 C02，`r09/track_c_generative.py` 第 605 行起 | 用完整题的类内残差估计类协方差，扣除公共噪声项，除以 1−2/K，再作 P2 对角修正与家族收缩 | 自含中心的 8/9 因子在旧实现已有体现。此处追踪其在供体重组、保留质量和有限样本中的作用，另检查三四阶矩与判别式右端。没有把旧校正作为新算法 |
| R10 P02，`r10/track_p_coupling.py` 第 453、611 行附近 | 联合估计共享端点和类别对残差，再用带锚的图方程耦合边分数 | P02 在类别之间组合相对证据。Qswap 在同来源题目间重组输入，对所有类共享一个特征 Gram 矩阵，无类别边求解 |
| R11，任务书概述 | 对同题的标签分配计算损失 | R11A 的目标是加权单行平方损失的期望，不枚举标签分配。此处只比较问题定义，不判断 R11 的具体实现或效果 |

代码定位前缀为 `src/whatsllm/experiments/`。本研究另核读 `research/NTL-R10/R10_DESIGN_MEMO.md` 第 1、2 节及 `R10_RESEARCH_DECISION.md` 第 3 节。报告中的历史命中、LL 和改判分解只用作设计依据。

## 继承契约与新增内容

`r10/contracts.py` 中的 `compute_d2_class_weights`（第 561 行）、`transform_carrier`（第 871 行）、`fit_fold_safe_carrier`（第 1103 行）和 `carrier_cache_key`（第 1192 行）分别限定权重、单行变换、按折排除和缓存身份。P2 保留加权原行，不能进入完整题中心、尺度或上游变换拟合。本轮只核对接口和设计，没有把旧特征缓存视为已通过双排除审计。

本包实现覆盖给定合成向量后的权重、固定映射、闭式矩阵、逐项对照、反例和数值界。Qkeep 是唯一新增探索臂，用来区分高阶特征矩变化与二次标签关联变化。它没有经过真实评分。上述比较只说明这些项目内目标和计算的差异，未对全领域首创性作出判断。
