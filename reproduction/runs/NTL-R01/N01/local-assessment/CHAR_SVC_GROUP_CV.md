# N01 字符级 SVC 的 prompt-group OOF

日期：2026-12-06。该实验只评估 N01 `FAST_COMMIT` cell 34 中的字符级 TF-IDF + LinearSVC 组件；不是 N01 的 S10 多读者集成、GLM 似然阶段、历史目标 V22 或 Kaggle 隐藏集分数。

## 方法

- 使用官方训练集 2,699 行、150 个 `prompt_id` 组和 18 个标签。
- 模型设置与 cell 34 一致：字符 n-gram `(3,5)`、`min_df=2`、`max_features=24000`、`sublinear_tf=True`，`LinearSVC(C=1, random_state=113)`。
- 为避免跨验证折泄漏词表，每个折只在该折训练文本上拟合 TF-IDF；按 `prompt_id` 做 5 折 shuffled `GroupKFold`，组重叠为 0。重复 seeds `42, 123, 2026, 31415, 27182`。
- Kaggle 原预览代码在全量训练文本上拟合并预测 3 行公开无标签 test；本实验只改变验证方式，不改向量器和分类器参数。

## 结果

| 指标 | 五组 seed 均值 | seed 范围 |
|---|---:|---:|
| 18 类 accuracy | 0.2939 | 0.2908–0.2957 |
| 18 类 balanced accuracy | 0.2938 | 0.2908–0.2956 |
| 18 类 macro-F1 | 0.2839 | 0.2820–0.2855 |

这说明该低成本组件在严格按 prompt 留组时能提供约 0.294 的本地参考线。五次切分复用同一批行和标签，seed 范围不是置信区间；它也不能代替六读者、GSQ、V1 和后处理组成的 N01 系统。

## 来源与复跑

- 最新下载 Notebook SHA-256：`79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999`，cell 34 SHA-256：`b16c7e451386d1f7a2f67e2db080b59bb55d771eea03d6f5a6733e23e1114707`。该 latest 文件不是因 403 无法获得的 V22。
- 官方 `train.csv` SHA-256：`40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`。
- Python 3.12.13、scikit-learn 1.8.0；运行 72.34 秒。
- OOF 预测保存在本机 `char_svc_group_cv_oof.npz`，SHA-256 `9396f703687479102c0cff79f857ee643f405b851c6306844cb1db18cb1432a7`；紧凑指标与完整折分写入 `char_svc_group_cv.json`。原 Notebook 和官方数据未修改。

复跑命令：

```sh
reproduction/.venv/bin/python reproduction/runs/NTL-R01/N01/local-assessment/run_char_svc_group_cv.py
```
