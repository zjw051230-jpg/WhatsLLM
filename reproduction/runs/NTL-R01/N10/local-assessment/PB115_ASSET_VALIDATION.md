# N10 PB115 数据与特征资产验收

检查时间：2026-12-06。Kaggle 数据集 lumibee/ntl-prefixb-full-115 的文件列表和 metadata 可访问，license 标为 CC0-1.0。原始 ZIP 保留在 N10/assets/ntl-prefixb-full-115/ntl-prefixb-full-115.zip，解压副本放在同目录 extracted/。

## 资产清单

| 文件 | 下载/解压后字节数 | SHA-256 |
|---|---:|---|
| spec.json | 2,555 | 8b9513abdd1c07497a7a11daa3fbaa0c551bf22f120b51a974e8129124521488 |
| flash_features.csv | 650,736 | 35c2b383fb45d4797091d401f7e9d951051d68dbed8cb8eb6fd2c66ee5394f36 |
| glm53_features.csv | 649,722 | 882b695788b06fdd5717bcab1cce663ea26628cecc6dcca237c3255f92a9817b |
| paired_token_features.parquet | 1,434,524 | 55860b37a488c5a94533524973666b25b2474df1649a86ba11f1c62f1d61210a |

压缩 ZIP 为 1,746,402 bytes，SHA-256 c11487b4dc39691272dad81635b688c9f0a929278deb671c9c60ae5c8a161adf。Kaggle 文件清单报告 4 项文件，当前清单创建时间为 2026-11-24；内容 hash 由本地下载后计算。

## 结构与本机对齐

- spec.json 格式为 ntl-prefixb-115-v1，列出 54 个基础特征、6 个两模型差值特征，以及 61 个 paired token 特征。
- 两份 CSV 各有 2,699 行、25 列（含 id），ID 唯一且顺序与官方 train 一致；无空值，数值列均有限。
- Parquet 有 2,699 行、61 个数值特征；id 是 Parquet 索引，不是普通列。索引唯一，顺序与官方 train 一致；列名/顺序与 spec.json.features_61 完全匹配，无空值且全部有限。
- 因此 N10 原 cell31 可通过 ID 索引将 54+61 特征组合为 2,699×115 训练矩阵。完整训练/验证须按 prompt_id 分组；直接在这份训练特征上训练再报告训练分数会是 in-sample 结果。

本次只验证数据契约和对齐，没有运行 GLM test 推理或计算测试分数。接下来的 N10 PB115 分组 OOF 记录于同目录的 pb115_n10_group_cv_metrics.json。
