# N03 源码浅析与运行记录

检查日期：2026-12-06（Asia/Shanghai）

## 运行状态与本地证据

- Kaggle 私有副本 `zhangjiaweii/ntl-r01-n03-repro`，版本 1。早期记录的 `QUEUED` 状态已被后续运行结果取代；v1 随后完成，近期只读状态查询仍为 `KernelWorkerStatus.COMPLETE`。没有重新推送、重启或改动远端任务。
- Kaggle 日志和 3 行预览已下载至 `kaggle-v1/output/`；格式、ID 顺序/唯一性、标签范围和 proof 哈希均通过，预测行与本机 FAST_COMMIT char-SVC 预览一致。验收见 [`kaggle-v1/VALIDATION.md`](kaggle-v1/VALIDATION.md)。
- 原始 Notebook 位于 `../source/N03/latest/0-730-the-model-lineup.ipynb`。来源是 Kaggle 的 `latest`，不是固定的历史版本。文件 SHA-256：`4b247371be3b59a575689118b319c61d0243a917967ad264f78d306bd19e6a2c`。
- 本地源文件、`deploy/` 和 `remote-v1/` 的 Notebook 字节完全一致：35 个单元格、32 个代码单元格、4,352 行代码；所有代码单元格均未执行，Notebook 输出数为 0。
- 未做正式竞赛提交。已分别跑通简化可见样例 SVC、原 NTL666 `core_votes` 组件及 PB115 头的合成 likelihood smoke；尚无完整 N03 推理或可核对的官方分数。

## 源码结构

这份 Notebook 将一个多读者分类器与 GLM-5.3/Flash 的文本似然结合，并在最后处理模型家族间的相近预测。开头将目标称为 GLM Queue Ramp，并说明以 jinghengwu 的原始 GLM 分段数据替换已撤下的镜像数据。

1. **输入检查**：cell 3 的 `KaggleInputs.check()` 无条件检查全部 47 个挂载（competition/dataset/kernel/model）、PB-115 的 4 个文件和规格，以及全部 GLM 分段名（6 个 Flash、19 个 GLM-5.3）。后续其他挂载检查大多在非 `FAST_COMMIT` 分支；因此，即使短预览也必须先通过 cell 3 的完整挂载预检。
2. **Stage 1 多模型读者**：配置 5 组 L24 LoRA 读者及 DeBERTa，并复用 GSQ-27B、Native Q8 等辅助模型；同目录代码还写出 TF-IDF、stylometry 和多架构专家融合模块。
3. **Stage 2 GLM 似然队列**：描述为最多覆盖 40% 的 GLM-5.3/Flash 队列；前 30% 使用 0.50 的 3 路 log-odds share，30%–40% 逐步升至 0.60，截止时间约 8.8 小时。代码还从 PB-115 的 115 维训练特征和测试似然中拟合/应用混合头。
4. **Stage 3 决策**：应用 GLM/fable-return 部分保护、centered sibling odds 硬标签重排和 typo/标点 mask。虽然 Notebook 定义了 `sibling_agreement` helper，但实际 Stage3 没有调用；具体保护范围、质量守恒边界和复合 mask 风险见 [`POSTPROCESSING-AUDIT.md`](POSTPROCESSING-AUDIT.md)。Notebook 开头称本版本“没有 quote masks”，实际代码仍包含 `' — '`、弯引号、`—` 规则；应将其理解为没有单独 train-audited quote-mask 组件的版本，不能称作完全无标点规则的基线。

## 运行路径与解释边界

`FAST_COMMIT` 在代码中由“不是 Kaggle 竞赛重跑”且 `test.csv` 少于 50 行触发。cell 2 先写 `gpt-5.5` 中间占位文件；cell 3 随后无条件要求 47 个源、PB-115 和 25 个 GLM 分段可见；cell 31 再用字符 n-gram TF-IDF + LinearSVC 覆盖中间文件，cell 32 校验 ID 和标签。完整读者、GLM 队列和后处理则只在非快速路径运行。成功的私有预览可以证明挂载预检和这个简化 SVC 分支通过，但不能证明完整模型推理。

Notebook 引用了 mathleteutd 的 V8 公共版本并标注 0.730；但本地获取的是 Areebbb Kernel 的 `latest`，未固定历史版本，不能据此确认当前代码等同于计分版本。运行所需数据版本、实际挂载和许可尚未核实。Notebook 声明双 T4，而副本元数据记录 `NvidiaTeslaT4`；实际硬件和运行耗时需要日志确认。

此外，Stage 2 初始化单元包含经 SHA-256 校验的内嵌 base64 压缩载荷，再解压并替换阶段脚本。载荷已安全解包并静态审阅：5 个成员均为扁平路径、无链接；Python 只解析为 AST，JSON 只解析结构，没有导入或执行。实际运行时，cell 27 会用 cell 26 写出的 `prefix_variant_stage.py` 覆盖压缩包内基础 `v1_stage.py`，因此应按覆盖后的脚本理解 GLM 阶段。详见本机报告中的哈希和实现差异。

## 待取得的证据

下一步若继续本地研究，应优先定位可获得的逐行 Stage 1 logits 与真实 test-row GLM likelihood，再验证完整融合与 Stage 3；现有 Kaggle v1 只证明 47 项挂载预检及 3 行 FAST_COMMIT SVC 预览通过，未跑 GLM decode、Stage 2/3 或有标签评分。公开版的 0.730 仍是作者结果，正式竞赛提交未进行。

## 本机预览（2026-12-06）

独立执行原始 cell 31–32，未跑 Notebook 其他单元。3 行 SVC 预览通过 ID 顺序/唯一性/标签校验，输出 SHA-256 `e060bab6fd9a6d18f29b1c3a9ae2ed49434f2efce8297a5e11d28901e7dfed98`；与 N05 的同一简化 SVC cell 产生完全相同的 parquet。cell 3 的 47 源与 25 个 GLM 分片预检未在本机运行。详情见 `local-assessment/REPORT.md`。

## NTL666 共享读者的本机组件结果

从原 cell 12 抽取的 `ntl660_readout.py` 与 N02 cell 10 的读者逻辑除文档字符串外 AST 完全一致。使用同一 NTL666 v13 cache 和 scikit-learn 1.6.1，在官方 3 条无标签 test 文本上得到有限的 `(3,18)` `svc4/tfidf/distort` logits；三路数组与 N02 逐元素相同。这个结果只确认共享组件与 cache 一致，不包含 N03 完整读者、GLM 队列或分数。Provenance 还表明 cache 使用过官方 train，不能据此报训练集分数。详细哈希与脚本见 `local-assessment/REPORT.md`。

## Stage 2 活跃脚本与 PB115 smoke

cell 27 内嵌 tar 的 SHA-256 为 `8e955eb2ef8056a6994ea6ed9ae184f33646f8f50dee037117122c62f0d52b27`；实际覆盖后的 Stage2 脚本 SHA-256 为 `a8dc5658bb45c360747b79eb80a3031fd06f72165869d61784decb7abe7063e5`。它在 115 维 PB115 特征上拟合 18 类 LR(`C=0.025`)+3 个 LightGBM seed，从 18 类概率导出三家族边缘 odds；`y3` 被计算但未用于独立三类头。队列尾部最多覆盖 40%，alpha 从 0.50 增至 0.60。cell 28 的 PB115 FAST_COMMIT smoke 被外层 `if not FAST_COMMIT` 包住，实际不可达。

另行执行了原 cell 26 的 PB115 函数：真实 PB115 特征、官方 train、5 个样本的合成 likelihood。所有 `(5,18)` 头输出有限；这是数值/形状验证，不是 held-out 分数。具体依赖、校准值、警告和哈希见 `local-assessment/REPORT.md` 与 `local-assessment/pb115_component_smoke_manifest.json`。

## SVC 预览分支的有标签诊断

按原 cell 31 参数对官方 train 做 3 个随机种子的 5 折比较：按行分层 CV 的 OOF accuracy 为 `0.1665 ± 0.0022`；按 `prompt_id` 分组为 `0.2988 ± 0.0034`。后者在本数据更高，所以这两个协议应解释为不同泛化任务，不能预设 prompt 分组一定会降低分数。分数只针对简化 SVC，不能代表完整 N03 或作者所称 0.730。逐折与逐类别结果见 `local-assessment/svc_prompt_cv_metrics.json`、`svc_prompt_cv_class_metrics.csv`。

## Stage2 PB115 分类头的有标签诊断

对原 LR18 + 3-seed LightGBM 头和官方 115 维特征做三种子、五折 `prompt_id` 分组 OOF：18 类 55/45 blend accuracy `0.2447 ± 0.0052`、macro-F1 `0.2316 ± 0.0043`。把 GLM 两类概率合并成二分类时 ROC-AUC `0.9122`、AP `0.7565`，但三分类 argmax 的 balanced accuracy 仅 `0.6952`。这些是 PB115 组件指标，不包含实际 test GLM likelihood 或 Stage2/3 融合。完整折表见 `local-assessment/pb115_group_cv_metrics.json`。

## Stage3 静态风险

详见 [`POSTPROCESSING-AUDIT.md`](POSTPROCESSING-AUDIT.md)。源码显示 residual 的 10% 家族混合守恒，但后续 sibling 重排改硬标签而不改概率，typo mask 可打破家族质量且复合约束可能无可行类；GLM 保护只覆盖部分写入路径。Stage3 不在 FAST_COMMIT 执行，当前结论是代码风险审阅，不是运行时故障或分数退化证据。

本机另对 cell30 选定逻辑做了合成 smoke，没有执行 Notebook 或模型推理。三组构造输入分别复现了空的组合标点允许集及违反弯引号约束的 fallback、非 GLM→GLM 的 residual 更新，以及 sibling 硬标签与概率 argmax 分离。详情和脚本见 `POSTPROCESSING-AUDIT.md` 与 `local-assessment/stage3_synthetic_smoke.json`；这些逻辑边界不代表真实数据上的频率或分数影响。

## N03 guarded full-path rehearsal 候选

旧候选 SHA `849f6666…de4a` 保留作审计对象但不推送：其临时 200 行 rehearsal 更新了 `DATA`，没有同步 `V1_TEST_CSV`，因此最后的 cell32 会用 3 行公开 test IDs 校验 rehearsal 输出。新的 guarded 候选 SHA `a8f11e1f…cb63` 修复该路径，并在 Stage1 前断言 200 个唯一 query IDs、rehearsal 开启、`FAST_COMMIT=False`。仅 cell2/6 有 rehearsal 门控改动，模型和预测逻辑不变；私有 T4 / offline metadata 不变。专用输出验收器见 `local-assessment/validate_guarded_fullpath_rehearsal.py`，推送前审计见 `local-assessment/PREPUSH_AUDIT.md`，推送记录见 `local-assessment/fullpath-push-record.json`。Kaggle v1 于 19:12 成功推送，初始状态 `QUEUED`；训练文本结果必须保持 `NO_SCORE`。
