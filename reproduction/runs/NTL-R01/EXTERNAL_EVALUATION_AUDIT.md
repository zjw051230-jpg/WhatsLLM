# 外部有标签验证数据审计

检查时间：2026-12-06 15:04 CST。目标是判断已下载公开生成数据能否作为 N01–N10 的独立评分集。只读本地资料并计算文本/提示重合摘要；没有把标签送入任一 Notebook、训练或调参。

## 汇总判断

当前找到的公开生成集**不能作为 N01–N10 共用的可信验证集**：N01–N08、N10 的某些 metadata 明确挂载 `crtproduction/name-that-llm-open-pool`、`seyitkaangunes/ntl-extra-api-passages` 和 `prvsiyan/prvsiyans-extended-name-that-llm-dataset`；N09 的可审计 public pool 本身与完整 18 类外部数据有大量相同回答。筛掉 N09 pool 中出现过的整组 prompt 后，18 类干净样本只剩 5 组、90 条，无法给完整 BA 提供稳定估计。metadata 只证明资源可用，不能单独证明代码实际读取；所以该判断对 N01–N08、N10 是保守的数据谱系风险，需逐份代码审阅才能缩小。

这不否定各 split 按自身来源说明使用的许可；它否定的是把已被目标方案接触过的行当作该方案的独立验证标签。`new/new2` 的 prompt 记录为 CC BY 4.0，`train_regen` 为 CC BY-SA 4.0，`proxy_v1` 来自 Kaggle Benchmarks，使用前应按其自己的规则和来源限制处理。当前完整 18 类独立分数仍应来自 Kaggle 隐藏 test，或各 Notebook 对应的真正 fold-specific 重训 OOF。

## 18 类外部集逐 split 审计

数据在下载源码副本 `downloads/name-that-llm-recommended-resources/github/rohanexploit-kaggle-name-that-llm-top20/data/ref_dataset/`：

- `passages_clean.csv`：5,070 行，SHA-256 `502653b8cc053bc1ef08920d0ddda892e8b656f14229e38e0755d8a2f079eaf9`。
- 18 类每类均有记录；原始 `split` 混合了独立生成、新提示重生成、Benchmarks proxy 和 train-prompt reconstruction，不能直接整表评分。
- `new`：4,158 行、231 个完整 18 模型 prompt 组。提示在 `prompts.csv` 标记为本数据集新写、CC BY 4.0；作者说明按比赛主题/长度协议筛选。与官方 train 答案的空白/大小写归一化重合为 0。与本机 150 条重建 train 提示的 word TF-IDF 代理检查，最高相似度 0.1441，无一达到 0.25；重建提示不是主办方原始 prompt，所以这只是有界诊断。
- `new2`：144 行、8 个完整 18 模型 prompt 组，归一化答案与 N09 pool 无重合；但提示是 Claude Opus 5.5 按“训练提示重建文本”的风格生成，来源说明其风格判别 AUC 为 0.76。仅作为高风险敏感性样本，不作为主验证集。
- `proxy_v1`：516 行、43 个完整 12 模型组，来自 Kaggle Benchmarks Model Proxy；本审计不把它纳入 held-out 候选。
- `train_regen`：252 行、14 个完整组，来源明确为对比赛训练 prompt 的重建；整组排除。

**与 N09 的重合。** `new` 有 3,759/4,158 条规范化回答文本出现在 `reproduction/data/dahal/pool_v1.parquet`，226/231 个 prompt 组至少有一个这样的重合；按整组排除后只剩 5 组、90 条，虽与 N09 pool 及官方 train 的答案文本均无精确重合，但每类只有 5 个评估样本，方差很高。N09 自己不能用完整 `new` 数据计算可信外部成绩。`new2` 不重合但样本只有 8 组且提示风格风险更强，不适合作主结论。

## Claude 外部集交叉检查

`data/extra_passages/ntl_extra_passages_claude.csv` 有 4,998 条、1,000 个 prompt、5 个 Claude 标签，文件 SHA-256 `06f535bb7917c7b3ad201aa4faed96fe38ac70a681825d9cd4c5c85aacb51e48`。来源说明为官方 Claude API 生成；提示是新写并筛过比赛训练主题，数据许可为 CC BY 4.0。与官方 train 的规范化回答文本重合为 0。

但它有 4,826/4,998 条回答出现在 N09 的 public pool；全部 1,000 个 prompt 组至少含一个重复答案，故不能用于 N09 五类评分。它与 N01–N08、N10 共用的 `seyitkaangunes/ntl-extra-api-passages` prompt bank 有直接来源关系；这些 Notebook 的 metadata 也挂载该 prompt bank 和/或 extended 数据集。在逐份代码/资产谱系未能证明某方案完全未接触前，也不作为那些方案的验证标签。

## 可复核脚本与口径

本次摘要用 N09 MPS Python 环境只读加载 CSV/Parquet；规范化仅做 `casefold`、首尾去空格与连续空白折叠。prompt 代理把公开新 prompt 与已重建训练 prompt 一起拟合 word `(1,2)` TF-IDF，再取每个新提示的最大 cosine。文件路径、行数、每 split 的 prompt 完整度、重合行数和摘要数值已写在此处；没有对官方源数据作任何修改。

接下来不把这些公开外部数据包装成“官方独立验证分数”。可继续做的有限用途是：N09 对 5 组 clean `new` 做明确标为 `exploratory / n=5 prompts / per-class n=5` 的小样本方向检查；所有方案完成完整候选后走官方隐藏测试评分；若要用全量外部集，需要先证明该方案训练、校准、缓存和参数选择未接触相应样本，并逐 prompt 过滤任何源池重合。

## N09 本机完整推理：clean `new` 子集

2026-12-06 在 M3 Max / MPS 上，使用上述 5 个 clean prompt（90 行，每类 5 行）跑完 N09 的本地完整推理链。首轮 balanced accuracy 为 0.5333、macro-F1 为 0.5247；5 个 prompt 的准确率为 0.444–0.611。第二轮 180 秒复跑与首轮 90 个预测完全一致。平衡前/后消融显示 accuracy 从 0.5444 变为 0.5333，macro-F1 从 0.5229 变为 0.5247，log loss 从 1.3949 降为 1.3040，并改写 21/90 个 argmax；只有 5 个 prompt，不能作为稳定外部成绩或官方分数。输入、标签、预测的 SHA-256 与逐类结果见 [N09 外部推理报告](N09/local/external-eval-clean-new/REPORT.md)。

同日在高风格风险的 `new2` split 上跑完第二个完整 N09 MPS 敏感性集：144 行、8 个 prompt，与官方 train / N09 pool 的规范化答案精确重合均为 0，accuracy / balanced accuracy 0.4722、macro-F1 0.4676，提示组准确率 0.278–0.611。该分数与 clean-new 不能直接比较或合并；数据来源提示由重建训练提示风格生成，存在明显 style shift 风险。详见 [new2 敏感性报告](N09/local/external-eval-new2-style-risk/REPORT.md)。
