# N05 LR54 / LR115 固定 C 特征消融

运行时间：2026-12-06。本机 Python 3.12、scikit-learn 1.8.0；原始 Notebook 与官方数据未修改。

## 问题与方法

原 Notebook 的 LR54 与 LR115 对比同时改变了特征数和正则参数（`C=0.05` 对 `C=0.025`），所以原始差值无法单独归因于新增的 61 个 paired-token 特征。本实验在相同的 5 组 `GroupKFold(prompt_id)` 折分上，分别用 `C=0.025` 和 `C=0.05` 对 LR54 与 LR115 成对比较。

- 数据：官方 train 的 2,699 行、150 个 prompt；PB115 的 54 维 Flash/GLM 特征与新增 61 维 paired-token 特征。
- 验证：每个 C 使用 5 个 split seed，每个 seed 5 折；训练/验证 prompt 不重叠。`StandardScaler` 在每个训练折内分别拟合。
- 模型：原 `LogisticRegression(max_iter=500)`，18 类概率按类索引对齐；LR115 只在 LR54 上追加原有的 61 个特征。
- 覆盖：共 10 组配对 OOF。每一组完整覆盖 2,699 行；概率有限且每行归一化。上游 PB115 特征没有按折重新生成，因此这是条件于现有特征的读出头 OOF，不是完整无泄漏 N05 OOF。

## 结果

下表是 LR115 相对同一 C 下 LR54 的 5 个切分差值均值；括号给出 5 个 split 中差值范围。

| 固定 C | 18 类 balanced accuracy | macro-F1 | 18 类 log loss | GLM 二分类 balanced accuracy | GLM recall |
|---:|---:|---:|---:|---:|---:|
| 0.025 | **+0.02784** (+0.02221 至 +0.03408)；5/5 正向 | **+0.03604** (+0.03001 至 +0.04136)；5/5 正向 | **−0.12947** (−0.13646 至 −0.12325)；5/5 改善 | **+0.11000** (+0.10604 至 +0.11708)；5/5 正向 | +0.22533；5/5 正向 |
| 0.05 | **+0.02747** (+0.01811 至 +0.03594)；5/5 正向 | **+0.03525** (+0.02642 至 +0.04376)；5/5 正向 | **−0.11565** (−0.12545 至 −0.10773)；5/5 改善 | **+0.09571** (+0.08354 至 +0.10750)；5/5 正向 | +0.19600；5/5 正向 |

在这两种原始配置使用过的正则强度下，增加 61 个特征后，五组 prompt 切分的 18 类 balanced accuracy、macro-F1、log loss 和 GLM 二分类 balanced accuracy 均同向改善。结果支持“在当前预计算特征与 fold-local 标准化的 LR 设置下，115 维读出有稳定预测增益”，而不只是原对比中的 C 值差异。

## 解释边界

- 固定 C 消除了原比较直接改变 C 的混杂，但扩维也会改变 L2 正则化的有效几何。因此本实验测的是该读出设置下的预测增量，不是 61 个特征的独立因果效应。
- 五个 seed 是对同一批 prompt 的不同切分，不是五份独立样本；差值范围不是置信区间或显著性检验。
- PB115 上游特征为预计算附件。本实验只在每个训练折内重新拟合 scaler 和 LR，没有按折重算 GLM/Flash token 特征，也未重训 N05 的 reader、adapter 或 Residual。因此不能排除特征生成流程中存在上游样本依赖。
- 指标只评 LR 头，不能推断完整 N05 多模型、GLM 似然队列、融合与 Stage 3 的整体评分，也不能与作者历史 0.727/0.729/0.730 分数比较。
- 本实验没有读取任何 test 标签；正式 Kaggle 分数仍未产生。

## 可复跑产物

- 脚本：[run_fixed_c_feature_ablation.py](run_fixed_c_feature_ablation.py)
- 结构化指标：[metrics.json](fixed-c-feature-ablation/metrics.json)
- 逐行 OOF 概率与每个 seed 的 fold 编号：[oof-probabilities.npz](fixed-c-feature-ablation/oof-probabilities.npz)
