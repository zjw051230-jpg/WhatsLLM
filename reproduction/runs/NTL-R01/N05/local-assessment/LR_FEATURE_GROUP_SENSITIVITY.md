# N05 LR54/LR115 分组切分敏感性

检查时间：2026-12-06。只运行 N05 cell 15 中 PB115 特征头的 LR54/LR115 诊断逻辑；没有执行完整 Notebook、其他模型集成、GLM 在线推理或 Kaggle 评分。

## 方法

- 训练数据为官方 2,699 条文本，150 个 `prompt_id` 组。每折按 prompt 分组，训练/验证 prompt overlap 为 0。
- 特征构造、fold-local `StandardScaler`、LogisticRegression 和 cell 15 参数沿用原码：LR54 为 `C=0.05`，LR115 为 `C=0.025`；五组 `GroupKFold(shuffle=True)` seeds 为 `42, 123, 2026, 31415, 27182`。
- 两个头使用相同文本、标签和折号；LR115 将 54 维特征扩展为 115 维。PB115 特征是已有预计算附件，本实验没有重新生成上游 GLM/Flash 特征。
- 原 Notebook 的固定 `GroupKFold` 单次结果为 LR54/LR115 balanced accuracy `0.1997/0.2319`。这里改变了分组折分方式，只用于检查结果对随机分组的敏感性。

## 结果

下表是五个 split seed 的均值；`Δ` 为 LR115−LR54。

| 指标 | LR54 | LR115 | Δ 均值 | seed 范围 | Δ 同向数 |
|---|---:|---:|---:|---:|---:|
| 18 类 accuracy | 0.2048 | 0.2313 | +0.0265 | +0.0200 至 +0.0341 | 5/5 上升 |
| 18 类 balanced accuracy | 0.2048 | 0.2313 | +0.0264 | +0.0200 至 +0.0341 | 5/5 上升 |
| 18 类 macro-F1 | 0.1813 | 0.2120 | +0.0306 | +0.0253 至 +0.0379 | 5/5 上升 |
| 18 类 log loss | 2.4713 | 2.3458 | −0.1255 | −0.1327 至 −0.1199 | 5/5 下降 |
| GLM/non-GLM balanced accuracy | 0.6653 | 0.7530 | +0.0877 | +0.0787 至 +0.0954 | 5/5 上升 |
| GLM 正类 recall | 0.3400 | 0.5173 | +0.1773 | +0.1600 至 +0.1933 | 5/5 上升 |

这支持“cell 15 的 LR115 配置在多个 prompt 分组切分中优于 LR54”的局部结论。它不能归因于新增的 61 个 paired 特征本身，因为原码同时把正则强度从 `C=0.05` 改为 `C=0.025`。

## 边界与复跑

五次切分使用相同样本、组和标签，彼此不是五个独立数据集；这里报告 seed 间范围，不把它当置信区间或显著性检验。预计算特征的上游模型谱系也没有在本实验中重新核验。LR54/LR115 仍只是 N05 一个校准头，不代表 q14v5、Qwen、Native Q8、GSQ、GLM、Residual 和后处理组成的 N05 完整系统，也不是 leaderboard 分数。

脚本：`run_cell15_group_sensitivity.py`。OOF 概率、fold labels 和输入 hash：`lr_feature_group_sensitivity_oof.npz`、`lr_feature_group_sensitivity.json`。

## 类别召回拆解

在相同五组 OOF 预测上补充逐类别召回率汇总。18 类中有 7 类在五个 split seed 全部上升：Claude Opus 4.6、Claude Opus 5、Gemini 3.1 Pro Preview、Gemini 3.6 Flash、GLM-5.3、GLM-5.3 Flash、GPT-5.6 Terra。GPT-5.6 Sol 是唯一五组全部下降的类别；Claude Fable 5 平均下降约 2.15 个百分点，只有一个 seed 上升。最大平均增益依次为 Gemini 3.1 Pro Preview（+18.0 个百分点）、Claude Opus 5（+10.7）、GLM-5.3 Flash（+8.3）。

这说明总体改善并非每个标签都受益，尤其要留意 GPT-5.6 Sol 与 Claude Fable 5 的召回损失。类别支持数差异较大，稀有类别的绝对波动可能更大；这仍是同一批样本的五种分组切分，不是独立重复或置信区间。可复跑脚本为 `analyze_lr_feature_class_deltas.py`，逐类数值见 `lr_feature_class_recall_sensitivity.json`。

复跑命令：

```sh
reproduction/.venv/bin/python reproduction/runs/NTL-R01/N05/local-assessment/run_cell15_group_sensitivity.py
```
