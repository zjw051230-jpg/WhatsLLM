# N10 本机复现与 PB115 OOF 结论

检查时间：2026-12-06。实验在 Mac 的 Python 3.12.13 CPU 环境运行；LightGBM 4.6.0、scikit-learn 1.8.0。原 Notebook 和官方数据未改动。

## 已完成

- N10 原件 cell 31 的 PB115 115 维特征分类头已在本机按原模型和混合权重跑 5 折 prompt-group OOF，重复 3 个 split seed（42/123/2026）。
- 训练矩阵为 2,699×115：54 个 Flash/GLM 基础特征加 61 个 token-paired 特征。StandardScaler 在每个训练折单独拟合。
- 每折拟合 LR(C=0.025)、三个 LightGBM seed（42/1042/2042）和 RBF-SVC(C=1, probability=True)，按原权重 0.44 LR + 0.36 mean(LGB) + 0.20 SVC 混合。源码计算的 y3 没有用于直接三类训练；family 指标由 18 类概率汇总。
- 所有 split 均按 prompt_id 分组、训练/验证 prompt overlap 为 0。三个 split seed 的 id、标签、prompt 与 fold 分配和 N03 的 PB115 OOF 完全一致；两次实验的官方训练数据及三份 PB115 特征 hash 相同。
- 预测有限且有 2,699×3 个 OOF 结果。本机运行约 232.5 秒。LightGBM 的 predict_proba 产生 scikit-learn feature-name UserWarning，不影响运行与输出。

## 对照结果

| OOF 指标 | N03：55% LR + 45% 3-seed LGB | N10：44% LR + 36% 3-seed LGB + 20% SVC | N10−N03 |
|---|---:|---:|---:|
| 18 类 accuracy | 0.2447 ± 0.0052 | 0.2452 ± 0.0062 | +0.0005 |
| balanced accuracy | 0.2447 ± 0.0052 | 0.2452 ± 0.0062 | +0.0005 |
| macro-F1 | 0.2316 ± 0.0043 | 0.2304 ± 0.0051 | −0.0012 |
| log loss | 2.2933 ± 0.0041 | 2.2800 ± 0.0032 | −0.0132 |
| GLM vs non-GLM ROC-AUC | 0.9122 ± 0.0025 | 0.9135 ± 0.0026 | +0.0013 |
| GLM vs non-GLM average precision | 0.7565 ± 0.0004 | 0.7578 ± 0.0007 | +0.0012 |

均值 ± 三个 split seed 间标准差。N10 两个 GLM 类的 OOF recall 均值为 glm-5.3: 0.7489、glm-5.3-flash: 0.7422，分别比 N03 高约 0.22 和 0.67 个百分点。family 3 类 balanced accuracy 约 0.6952，基本与 N03 持平；family accuracy 约 0.9391 受 other 多数类主导，不应当作关键指标。

### SVC 的同折增量检查

N10 原权重 `.44 LR + .36 LGB + .20 SVC` 去掉 SVC 后，剩余两项归一化为 `.55 LR + .45 LGB`，与 N03 的 PB115 头完全相同。两份运行的训练数据、115 维特征 hash、Python/NumPy/pandas/scikit-learn/LightGBM 版本、LR/LGB 设置与随机种子、prompt 分组折分均匹配。因此 N03 可作为 N10 加入 20% SVC 概率后的同折基线（浮点截断仅有极小影响）。

| split seed | accuracy 变化 | macro-F1 变化 | log loss 变化 | GLM AUC 变化 |
|---:|---:|---:|---:|---:|
| 42 | −0.00074 | −0.00222 | −0.01475 | +0.00132 |
| 123 | +0.00111 | −0.00100 | −0.01268 | +0.00146 |
| 2026 | +0.00111 | −0.00043 | −0.01230 | +0.00122 |

三次折分里，加入 SVC 后 log loss 和 GLM 排序 AUC 都改善，accuracy 两次升、一次降，而 macro-F1 三次均降。这更像是 PB115 似然分类头的概率/排序信号有小幅改善，并没有带来稳定的 18 类硬分类提升。该结论仍受重复分组折分数量有限、SVC 内部 `probability=True` 校准未按 `prompt_id` 分组影响。

## 按 prompt_id 的配对 bootstrap（2026-12-06 08:54 CST）

对三组已保存的同折 OOF 概率做 2,000 次配对 cluster bootstrap，每次从 150 个 `prompt_id` 有放回抽取；同一批 prompt 同时用于 N03、N10 和三个 split seed。结果是条件于这三次既有 OOF 拟合的区间，不含重新训练与 split 选择的不确定性。

| N10−N03 | OOF 平均差值 | prompt-group bootstrap 95% CI | 解读 |
|---|---:|---:|---|
| 18 类 accuracy | +0.00049 | [−0.00222, +0.00321] | 区间跨 0，不能确认准确率提高 |
| 18 类 macro-F1 | −0.00122 | [−0.00390, +0.00143] | 区间跨 0，不能确认宏 F1 下降 |
| log loss | −0.01324 | [−0.01550, −0.01122] | 区间支持概率损失小幅改善 |
| GLM vs non-GLM ROC-AUC | +0.00134 | [+0.00058, +0.00212] | 区间支持 GLM 排序小幅改善 |
| GLM vs non-GLM AP | +0.00125 | [−0.00064, +0.00308] | 区间跨 0，AP 改善不确定 |

因此更稳妥的结论是：SVC 对该 PB115 头的概率/GLM 排序有小幅增益迹象，但没有证据表明 18 类准确率或 macro-F1 稳定变好。它仍不说明完整 N10 集成会提升。完整区间数值和随机种子记录在 `pb115_n10_svc_prompt_bootstrap.json`。

## 解释与限制

- 加入 SVC 后，18 类 accuracy/balanced accuracy 只增加约 0.05 个百分点，远小于 seed 间波动；macro-F1 略降。仅凭这组结果，不能说 N10 的 18 类识别更强。
- log loss、GLM-vs-non-GLM AUC/AP 有小幅改善，且两个 GLM 类 recall 略升，说明新增 SVC 可能给似然成员提供少量 GLM 排序信号。这种信号能否改善最终 N10 取决于它与 Stage 1 logits 的互补性、温度匹配和 hybrid update；本实验没有这些组件输入。
- SVC 的 probability=True 会在训练折内部再做概率校准；这是原代码行为。外层 held-out fold 仍完整按 prompt 留出，但内部校准不是 prompt 分组。
- PB115 附件是预计算的训练文本特征；已按 ID 与官方 train 对齐，但未独立重算其上游 GLM token likelihood。没有读取 test 标签或生成 test GLM 特征。
- 这不是完整 N10 评分：没有 Stage 1 多模型 logits、test 行 GLM likelihood、priority queue、最终 hybrid delta 或 Stage 3 后处理。组件 OOF 不能替代 Kaggle 比赛分数。

## 可复跑文件

- 主运行：run_pb115_group_cv.py
- 同折对照：compare_pb115_oof.py
- prompt-group 配对 bootstrap：bootstrap_pb115_svc.py
- 输出：pb115_n10_group_cv_metrics.json、pb115_n10_group_cv_oof.csv、pb115_n10_group_cv_class_metrics.csv、pb115_n10_vs_n03_comparison.json、pb115_n10_svc_prompt_bootstrap.json
- PB115 文件来源、license、结构、ID 对齐和 SHA：PB115_ASSET_VALIDATION.md

复跑命令：

    reproduction/.venvs/ntl-r01-n02-pb115/bin/python reproduction/runs/NTL-R01/N10/local-assessment/run_pb115_group_cv.py
    reproduction/.venvs/ntl-r01-n02-pb115/bin/python reproduction/runs/NTL-R01/N10/local-assessment/compare_pb115_oof.py

## 两个额外 prompt-group split 的敏感性检查（2026-12-06 09:40 CST）

为确认 SVC 增量是否依赖原来的三组切分，另用 split seeds `31415` 和 `27182`，对 N03、N10 按同一 prompt_id 分组做成对五折 OOF。两边 ID、标签、prompt 与 fold 完全一致，每折 prompt overlap 为 0。新增 N03/N10 运行脚本分别为 `N03/local-assessment/run_pb115_group_cv_sensitivity.py` 和 `run_pb115_group_cv_sensitivity.py`；配对核对由 `compare_pb115_sensitivity.py` 完成。

| OOF 指标 | N03 两折均值 | N10 两折均值 | 成对 N10−N03 | 两折的逐 seed 变化 |
|---|---:|---:|---:|---|
| 18 类 accuracy | 0.23731 | 0.23916 | +0.00185 | +0.00445、−0.00074 |
| macro-F1 | 0.22368 | 0.22382 | +0.00013 | +0.00230、−0.00203 |
| log loss | 2.29619 | 2.28232 | −0.01388 | −0.01365、−0.01410 |
| GLM ROC-AUC | 0.91387 | 0.91568 | +0.00181 | +0.00115、+0.00248 |
| GLM average precision | 0.75660 | 0.75941 | +0.00281 | +0.00150、+0.00413 |

两个新切分继续支持 SVC 对概率损失与 GLM 排序有小幅帮助；accuracy 和 macro-F1 增量方向却在 split 间翻转。合看原三折与新增两折，不能说加入 SVC 稳定提高 18 类硬分类指标。两个额外 split 也不足以建立新的统计置信区间，且结果仍只覆盖 PB115 分类头，不覆盖 N10 完整集成。原始 OOF 和成对汇总在 `pb115_*_sensitivity.*` 与 `pb115_n10_svc_sensitivity_comparison.json`。
