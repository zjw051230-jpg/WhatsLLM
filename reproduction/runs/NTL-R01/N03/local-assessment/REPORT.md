# N03 本机 FAST_COMMIT 预览与远端前置检查

检查日期：2026-12-06。原始 Notebook 未执行或修改；仅隔离运行其 cell 31–32。

## 本机预览

- 源 Notebook：`source/N03/latest/0-730-the-model-lineup.ipynb`，SHA-256 `4b247371be3b59a575689118b319c61d0243a917967ad264f78d306bd19e6a2c`。
- 测试集 3 行使本地预览条件 `FAST_COMMIT=True`。cell 31 原样训练 char TF-IDF + `LinearSVC(C=1, random_state=113)`（2,699 条官方 train），cell 32 只把 Kaggle proof 文件路径改到此目录。
- 输出 `preview_submission.parquet` 共 3 行，列为 `id,model`；ID 顺序、唯一性、标签范围通过 cell 32 的原校验。SHA-256：`e060bab6fd9a6d18f29b1c3a9ae2ed49434f2efce8297a5e11d28901e7dfed98`。
- N03 cell 31 与 N05 cell 40 的 SHA-256 相同（`b16c7e451386d1f7a2f67e2db080b59bb55d771eea03d6f5a6733e23e1114707`），同一数据输入下输出 parquet 也与 N05 预览字节相同。
- 没有 test 标签，因此无分数。该结果只验证可见样例的简化 SVC 预览，不是 N03 的读者、GLM 似然或后处理复现。

## 与 N01/N05 的快速回退交叉核对

N01 cell 34、N03 cell 31、N05 cell 40 的源单元 SHA-256 完全相同：`b16c7e451386d1f7a2f67e2db080b59bb55d771eea03d6f5a6733e23e1114707`。三份预测文件逐行的 `id/model` 结果也完全相同（gemini-3.6-flash、gpt-5.6-sol、gemini-3.7-flash 各 1 条）。因此这三个 notebook 的可见 FAST_COMMIT 成功只证明同一个通用 char-SVC 预览分支可运行，不能当成三套模型都复现成功。N01 的 Parquet 字节 hash 与 N03/N05 不同，但预测行相同；跨环境应比较数据值与 schema，不只比较 Parquet 容器 hash。

## 原始 NTL666 `core_votes` 组件

从 N03 原始 Notebook cell 12 抽取 `ntl660_readout.py`，去掉 `%%writefile` 行后，仅模块文档字符串与 N02 cell 10 不同，其余 AST 完全一致。N03 的 cell 6 也从 `lightningv08` 资产包还原同一份 NTL666 v13 numeric cache；它包含 `core/svc4`、`core/tfidf`、`core/distort` 三个真实读者。

用 scikit-learn 1.6.1 隔离环境、官方 3 条无标签 test 文本执行 N03 原 `core_votes`。三路都返回有限 `(3,18)` 分数，全部数组逐元素与 N02 相同，NPZ SHA-256 同为 `1ccb5f863f1bf1430c65b27733c923a0cbd7a0f70f81d8aa25daa5247967ae11`。这验证了两个 Notebook 在该共享组件上使用相同代码和 cache，但没有标签，所以不是准确率或完整 N03 推理。

Cache 的 provenance 说明官方 2,699 行 train 参与过拟合，不能拿 cache 对官方 train 计算无偏分数。

- 脚本：`run_ntl666_core_votes.py`
- 原 cell 抽取：`ntl660_readout.py`
- 预测：`ntl666_core_votes_predictions.csv`
- logits：`ntl666_core_votes.npz`
- 清单：`ntl666_core_votes_manifest.json`

## FAST_COMMIT SVC 的按 prompt 交叉验证

为给 N03 的简化预览分支一个有标签诊断，严格沿用 cell 31 的字符 TF-IDF（char 3–5 gram、`min_df=2`、最多 24,000 特征、sublinear TF）和 `LinearSVC(C=1, random_state=113)`，只在官方 2,699 行 train 上做 5 折验证；不读取无标签 test 标签。比较三个随机种子的两种划分：

| 协议 | 平均 OOF accuracy | 种子间标准差 | 平均 OOF macro-F1 | train/valid prompt 重叠 |
|---|---:|---:|---:|---:|
| 分层按行随机 | 0.1665 | 0.0022 | 0.1630 | 每折 144–150 个 prompt ID |
| 分层按 prompt 分组 | 0.2988 | 0.0034 | 0.2885 | 0 |

18 类训练标签近似均衡，因此 accuracy 与 balanced accuracy 基本相同。整组 prompt 留出在这组数据上反而高约 13.2 个百分点；不同协议的难度不能简单排序，也不能把按行切分总当成乐观估计。分组得分跨三个种子稳定，但只代表 FAST_COMMIT 的简化 SVC，不是 N03 的多读者/GLM 完整模型，也不是官方隐藏测试分数。作者声称的 0.730 与本地 SVC 分支不具可比性。

按 prompt 分组的 OOF 中，recall 较高的类包括 `gemini-3.1-pro-preview` 0.716、`claude-opus-5` 0.556 和 `gpt-6-astra` 0.456；较低的有 `claude-fable-5` 0.096、`glm-5.3-flash` 0.116 和 `glm-5.3` 0.164。最常见错分是 `gemini-3.8-flash → gemini-3.7-flash`（三种子累计 132 条）及反向 100 条，其次集中在 Gemini Flash 和 GPT-5.6 变体之间。这给后续兄弟模型/家族校正提供一个待验证方向；它仍只是 SVC 的错误结构。

产物包含六轮完整 OOF 预测、逐类别 precision/recall/F1、每折指标与输入/源单元哈希；脚本重新运行会覆盖本节三个输出：

- 脚本：`run_svc_prompt_cv.py`
- 汇总：`svc_prompt_cv_metrics.json`
- OOF 预测：`svc_prompt_cv_oof.csv`
- 逐类指标：`svc_prompt_cv_class_metrics.csv`
- 错分对计数：`svc_prompt_cv_confusions.csv`
- 六轮共 16,194 条 OOF 预测；每个协议/随机种子覆盖全部 2,699 行。

## 没有覆盖的源检查

本机隔离运行没有执行 cell 3 的 `KaggleInputs.check()`。该函数在源码中无 `FAST_COMMIT` 条件，会先检查 47 个 Kaggle source 挂载（1 个 competition、27 个 dataset、10 个 kernel、9 个 model）、PB115 的 4 个文件/特征规格，以及 6+19 个 GGUF 分片名是否齐全。本机没有这些完整挂载和分片，故不能声称本地完整走过该预检。

这意味着真实 Kaggle 私有运行即便走快速预测分支，也必须先通过该完整挂载预检。预检通过只证明附件按路径和数量可见，cell 31 仍只做训练集 char-SVC 预览，不会运行完整多读者或 GLM 似然。

## Kaggle 状态

`zhangjiaweii/ntl-r01-n03-repro` v1 于 2026-12-06 07:55 CST 查询为 `COMPLETE`。远端日志显示 47 个来源挂载、6+19 个 GLM 分片和 PB115 文件均可见；输出 proof 标记 `visible_preview=true`、3 行。已下载并验证 Kaggle 输出：schema、ID 顺序、唯一性、标签范围及 proof 哈希全部通过，且 `id/model` 与本机 FAST_COMMIT 预览完全一致。两份 Parquet 容器哈希不同但行值相同。该 Kaggle 预览 gate 为 PASS；完整 N03 仍 INCONCLUSIVE，未执行 GLM decode/Stage2/Stage3，未获得有标签评分。详见 [`Kaggle v1 验收`](../kaggle-v1/VALIDATION.md) 与 `kaggle-v1/output-validation.json`。

## 可复跑命令与产物

```bash
reproduction/.venv/bin/python \
  reproduction/runs/NTL-R01/N03/local-assessment/run_fast_commit_preview.py
```

- 脚本：`run_fast_commit_preview.py`
- 日志：`preview_run.log`
- 输出：`preview_submission.parquet`
- 校验证明：`preview_variant-proof.json`
- 清单：`preview_run_manifest.json`（记录源单元、输入、输出 hash 和未执行的 cell 3 前置检查）

## NTL666 `core_votes` 组件

从 N03 原 cell 12 抽取读者逻辑，对官方 3 行无标签 test 调用真实 NTL666 v13 cache。`svc4`、`tfidf`、`distort` 都输出有限 `(3,18)` logits，且全部数组逐元素与 N02 相同，说明两个 Notebook 复用相同读者和 cache。provenance 显示 cache 使用过官方 train，因此不对官方 train 计算无偏分数。

- 抽取脚本/源码：`run_ntl666_core_votes.py`、`ntl660_readout.py`
- 预测与 logits：`ntl666_core_votes_predictions.csv`、`ntl666_core_votes.npz`
- 清单：`ntl666_core_votes_manifest.json`

## GLM Stage2 源码和预算

cell 27 的 gzip tar payload 经哈希核验：压缩载荷 `26,304` 字节、SHA-256 `8e955eb2ef8056a6994ea6ed9ae184f33646f8f50dee037117122c62f0d52b27`；包含 `run_pipeline.py`、`segio.py`、`features.py`、基础 `v1_stage.py` 和 `ll_model.json` 五个文件。只做了安全路径检查、哈希校验和 AST/JSON 解析，没有导入或执行载荷。随后确认 cell 27 会用 cell 26 写出的 `prefix_variant_stage.py` 覆盖 tar 内基础 `v1_stage.py`，所以实际评分使用的是该 Notebook 的 GLM Queue Ramp 变体。

active Stage2 代码 SHA-256 为 `a8dc5658bb45c360747b79eb80a3031fd06f72165869d61784decb7abe7063e5`；`ll_model.json` 和 `v1_token_features.py` 与 N02 逐字节相同。Stage2 在 115 维 PB115 特征上拟合 18 类 LR(`C=0.025`)+3 个 LightGBM seed；由 18 类概率导出 GLM 边缘 odds。源码虽构造 `y3` 三类标签，后续没有使用它；不实际训练独立三类头。它将边缘混合权重从 `0.50` 在队列 30%–40% 尾部加到 `0.60`，覆盖最多 40% 的测试行。

cell 27/28 均在 `if not FAST_COMMIT` 外层中；cell 28 里 `if V1_ENABLED and FAST_COMMIT` 的合成 PB115 smoke 因此不可达。真实短预览不会运行这个 smoke，也不会做 GLM GPU decode；cell 3 只检查 25 个分段文件名/数量。完整路径才设置 8.8 小时截止，并通过每段时长估算与 `--priority-order --shrink` 控制队列。

- 安全解包/静态审阅脚本：`inspect_embedded_stage.py`
- 解包源码：`embedded-stage/`
- 哈希和 AST 清单：`embedded-stage/inspection_manifest.json`

## PB115 头组件 smoke

另行调用原 cell 26 active Stage2 函数，读取真实 PB115 115 维特征和官方 2,699 行 train，按 cell 28 的 seed `7` 生成 5 条**合成**似然，运行 LR(`C=0.025`)+3-seed LightGBM 与 `alpha=0.50` 混合。`ll18`、边缘 odds、hybrid delta 均为有限 `(5,18)`；校准参数 `tp18=5.3309`、`w18=0.2814`、`tp3=3.2862`、`w3=0.3652`。出现 3 条 LightGBM feature-name `UserWarning`，退出码 0。似然合成且 ID 可能在训练集中，所以没有 held-out 分数。

- 脚本：`run_pb115_component_smoke.py`
- 输出：`pb115_component_outputs.npz`
- 清单：`pb115_component_smoke_manifest.json`

## PB115 115 维分类头的有标签分组 OOF

从 Stage2 active cell 26 精确沿用 115 维特征列顺序、`StandardScaler`、LR(C=0.025) 和 3 个 LightGBM seed（42/1042/2042），按 `prompt_id` 做 5 折分组交叉验证，重复 3 个 split seed（42/123/2026）。每折只用训练折拟合 scaler 与分类器，2,699 行都有 OOF 预测，训练/验证 prompt 重叠为 0。真实监督标签只来自官方 train；没有读取 test 标签。

| 18 类头 | OOF accuracy | macro-F1 | log loss |
|---|---:|---:|---:|
| LR18 | 0.2340 ± 0.0033 | 0.2151 ± 0.0031 | 2.3443 ± 0.0024 |
| 3-seed LGB18 | 0.2345 ± 0.0043 | 0.2258 ± 0.0044 | 2.3723 ± 0.0091 |
| 原 55/45 blend | 0.2447 ± 0.0052 | 0.2316 ± 0.0043 | 2.2933 ± 0.0041 |

分数是 3 次五折 pooled OOF 均值 ± 种子间标准差。Stage2 的 18 类头单独辨认模型仍较弱；其两个 GLM 类别 recall 分别为 `glm-5.3` 0.747、`glm-5.3-flash` 0.736。用 18 类概率合并成“GLM 对非 GLM”时，ROC-AUC 为 0.912、AP 为 0.757；固定 0.5 阈值下 precision 0.828、recall 0.551、specificity 0.986。三分类 argmax accuracy 看似 0.937，但 balanced accuracy 只有 0.695：`other` recall 0.986，两个 GLM 家族 recall 0.562/0.538。这个差异体现了 16 类非 GLM 对 2 类 GLM 的类别数量/概率质量效应，也支持进一步校准 family odds；不能只引用高 accuracy。

源码虽然构造 `y3` 三类标签，但实际不拟合直接三类头；这些 family 指标是从 18 类概率聚合得出。另一个实现细节：代码给 LightGBM 设置 `subsample=0.8`，没有设置 `subsample_freq`；当前隔离环境 LightGBM 4.6.0 的默认 `subsample_freq=0`，因此按该默认行为 row subsample 不启用。训练过程中出现 sklearn feature-name `UserWarning`，结果全部有限，退出码 0。

此 OOF 只评估 PB115 特征分类头，未运行 test 行 GLM token likelihood、S10 logits、温度匹配、队列选择、hybrid delta 或最终 Stage3，不能算完整 N03 分数。

在同样三个 split seed 和 prompt-group 协议下，简单 char-SVC 的 OOF accuracy `0.2988` 高于 PB115 18 类头 `0.2447`；但 PB115 的目标是输出 GLM 证据供 S10 prior 混合，单独 18 类 argmax 不是其最终用途。它的 GLM/non-GLM 区分 AUC `0.9122` 更能反映这组特征可能提供的专项信号。只有获得实际 S10 logits 和测试 GLM likelihood 后，才能验证这种信号是否改善最终预测。

可复跑命令：

```bash
reproduction/.venvs/ntl-r01-n02-pb115/bin/python \
  reproduction/runs/NTL-R01/N03/local-assessment/run_pb115_group_cv.py
```

结果：`pb115_group_cv_metrics.json`、`pb115_group_cv_oof.csv`、`pb115_group_cv_class_metrics.csv`、`pb115_group_cv_confusions.csv`。

## Stage 3 静态审计结论

`POSTPROCESSING-AUDIT.md` 单独记录了 N03/N02 完整后处理代码对比。关键结论：N03 FAST_COMMIT 不执行 Stage3；完整路径家族 residual 最多 10% 且保持家族质量，但 sibling hard-label rerank 不更新 logits，后续 typo mask 可能改变受保护行和跨家族概率；“All-GLM-Out”保护只挡住 residual/sibling 的硬标签替换。复合 em-dash 与弯引号同时触发时约束交集为空，fallback 只用第一条 mask，可能仍违反另一规则。`FINAL_LOGITS` 缺失时还会静默以均匀分布继续 residual。源码审计没有运行或测出这些规则对分数的影响。

随后用 3 个合成输入验证了上述部分边界条件，全部复现：复合 ` — ` + 弯引号触发联合 mask 时允许集合为空，fallback 可回到 `glm-5.3` 并违反弯引号规则；当前标签是 GPT 时，residual 可以把它改成 GLM；sibling hard-label 可变为 `gpt-5.6-luna`，但保留的概率仍以 `gpt-5.5` 为 argmax。脚本只复制选定 Stage 3 表达式做合成逻辑检查，不运行完整 cell、不读取 test 标签，也不度量这些情形在真实预测中的发生率或分数影响。详情见 [`run_stage3_synthetic_smoke.py`](run_stage3_synthetic_smoke.py) 和 [`stage3_synthetic_smoke.json`](stage3_synthetic_smoke.json)。

## 原始家族 Residual 对 FAST_COMMIT SVC 的配对消融

为分清先前环境差异，先保留 sklearn 1.8.0 结果，再在 sklearn 1.6.1 中重跑。三个 seed 的 prompt-group 五折边界、真实标签和基线预测与上面的 `svc_prompt_cv_oof.csv` 逐行完全一致；因此本实验的 SVC 对照与已有基线是配对的。

| 指标 | SVC 基线 | SVC + 原始 Residual | 差值 |
|---|---:|---:|---:|
| OOF accuracy | 0.2988 ± 0.0034 | 0.3173 ± 0.0046 | +1.85 个百分点 |
| OOF macro-F1 | 0.2885 ± 0.0036 | 0.3045 ± 0.0051 | +1.60 个百分点 |

每次训练只用该折内数据拟合原 52 特征 `Residual`（`C=0.03`、balanced、strength `0.10`）；每个验证行约 17.5% 的最终标签改变。18 类中 13 类 F1 上升、5 类下降。两类 GLM recall 都下降：`glm-5.3` 约 −2.67 个百分点，`glm-5.3-flash` 约 −2.89 个百分点；因此总体提升不代表 GLM 子任务也提升。逐行检查显示 Residual 前后各模型家族的 log-mass 最大误差仅 `4.44e-16`，符合“家族内部重排但保持家族概率质量”的设计。

这是对 N03 原始后处理组件的配对实验，但底座仍是弱 FAST_COMMIT SVC logits，不能外推成完整 N03 评分或真实 GLM logits 上的增益。sklearn 1.8.0 独立结果也予以保留；由于其折分与 1.6.1 不同，只用于版本敏感性记录，不与此前 SVC 基线作数值差分。

可复跑命令与产物：

```bash
reproduction/.venvs/ntl-r01-n02-ntl666-sk16/bin/python \
  reproduction/runs/NTL-R01/N03/local-assessment/run_svc_residual_group_cv.py
```

输出按 sklearn 版本分别保存为 `svc_residual_group_cv_*_sklearn161.*` 与 `*_sklearn180.*`；版本化重跑的 JSON 记录数据、Notebook、Residual 源文件和分析脚本 SHA-256、依赖版本、耗时及输出哈希。较早完成的 sklearn 1.8.0 运行保留原始 metrics 与 OOF 哈希，但发生在脚本加入自哈希记录前，因此没有分析脚本 SHA-256。


## 全路径私有 rehearsal 包（2026-12-06 09:50 CST）

已准备 `deploy-rehearsal/`：cell 2 强制进入原 full-path guard，cell 6 将原有 rehearsal N 从 0 改为 200；V1 最多 80/200 行，满足 50 行门槛。只有这两个单元的门控/查询数变化，模型与输出逻辑不变。当前未推送/运行；train-text 输出 NO_SCORE。见 `local-assessment/fullpath-rehearsal-package-audit.json`。
