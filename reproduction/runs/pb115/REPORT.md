# PB115 本地验证记录

2026-12-06。复现 Lightningv08 Notebook 的第 9 个单元中的诊断逻辑，使用 Kaggle 官方训练数据和 LumiBee 的 PB115 特征，按 prompt 五折。特征按 ID 对齐，标准化器与分类器逐折拟合，所有 2,699 行的特征均有限。

| 特征 | 18 类平衡准确率 | GLM-5.3 召回 | GLM-5.3 Flash 召回 |
|---|---:|---:|---:|
| 54 维 | 0.1997 | 72.7% | 68.7% |
| 115 维 | 0.2319 | 72.7% | 75.3% |

使用原单元的参数，54 维 C=0.05，115 维 C=0.025。两项同时改变，因此分数差不能单独归因于增加的 61 维。首轮文本基线的 GLM 两类召回分别为 21.3% 和 16.0%，表明概率特征值得进一步研究。两者尚未融合。

公开特征的生成过程和模型训练数据尚未独立核实，以上是条件性本地结果。特征文件只覆盖现有训练样本，本次未复现对新文本生成 PB115 特征的原生 GLM 推理，也未取得 Kaggle 公开榜成绩。

来源 [Notebook](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) 与 [PB115 数据集](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115)。详细分数和哈希见 [metrics.json](metrics.json)，留出预测见 [predictions.csv](predictions.csv)。在项目根目录运行 `reproduction/.venv/bin/python reproduction/run_pb115.py` 可重跑。
