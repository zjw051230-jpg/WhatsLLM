# N02 源码浅析与运行记录

检查日期：2026-12-06（Asia/Shanghai）

## 运行状态与本地证据

- Kaggle 私有副本 `zhangjiaweii/ntl-r01-n02-repro`，版本 1，2026-12-06 07:59 查询为 `COMPLETE`。已将日志、`commit_diag.json`、smoke 日志与 `submission.parquet` 下载到 `kaggle-v1/output/`；没有重新推送、重启或修改远端任务。
- 最终 3 行预测均为 `gpt-5.5`，与本机 `fast-commit-placeholder.parquet` 的 `id/model` 行值完全相同；通过 schema、ID 唯一/顺序、标签类别、非空检查。最终提交仍是 FAST_COMMIT 占位表。
- 原始 Notebook 位于 `../source/N02/latest/0-730-residual-sibling-gating-pb115-hybrid.ipynb`。来源是 Kaggle 的 `latest`，不是固定的历史版本。文件 SHA-256：`97baf80863ce62160f4e81b37df7f1ee02f13828657b78d9e6287fa7f4e573a9`。
- 本地源文件、`deploy/` 和 `remote-v1/` 的 Notebook 字节完全一致：38 个单元格、30 个代码单元格、5,173 行代码；所有代码单元格均未执行，Notebook 输出数为 0。
- 未做正式竞赛提交。已经完成若干原逻辑组件推理和数据 smoke，但尚无完整 N02 推理结果或可核对的官方分数。

## 源码结构

这份 Notebook 是一个多阶段的 18 类模型识别流水线，主要把多路分类器 logits 与 GLM 续写似然合并，再通过同系列模型间的规则处理边界预测。

1. **输入和环境初始化**：`pinned_assets.py` 通过固定别名解析 Kaggle 数据、模型与 Notebook 挂载；离线安装 bitsandbytes，并从开放语料抽样构造补充训练数据。元数据列出大量外部数据集、模型和 Kernel 引用；已列出文件不等同于本次运行中已成功挂载，也未核实版本和许可。
2. **Stage 1 多模型读者**：配置 5 组 L24 LoRA 特征读者、DeBERTa、GSQ-27B 和 Native Q8 等组件，并包含 TF-IDF、stylometry、encoder/LoRA 专家组合。公开说明声称该阶段复用 0.730 共识骨干；代码在正常路径将各路输出合并为提交预测及 logits。另有 NTL666 预拟合读者，测试时总权重为 SVC4 `12.0`、TF-IDF `0.25`、distort `0.10`。
3. **Stage 2 GLM 似然**：从 GLM-5.3 与 Flash 的分段模型取 token 级分数，再与 PB-115 特征头混合。源码标注 `55% LR(C=0.020) + 45% 5-seed LGB`、`alpha=0.45→0.60`、`marg-w=1.1`、最多覆盖 40%，并用约 8.85 小时的截止时间和 shrink/priority 顺序处理超时。
4. **Stage 3 后处理**：保护 GLM 似然造成的关键转移；再使用同家族 sibling odds、stylometric residual、针对标点触发的模型排除规则，以及 GPT 专家门控。规则只在来源代码指定的条件下修改预测。

## 运行路径与解释边界

`FAST_COMMIT` 在代码中由“不是 Kaggle 竞赛重跑”且 `test.csv` 少于 50 行触发。该路径直接写入全为 `gpt-5.5` 的占位预测，跳过完整 Stage 1、GLM 似然融合与最终后处理。Kaggle v1 日志在 13.0 秒报告 `FAST_COMMIT True`，最终提交确为三条 `gpt-5.5`；因此预览通过不等于完整模型复现或分数。

但 `FAST_COMMIT` 并非立刻结束：cell 3 解析多组资源；本次 Kaggle 日志还证实了一个真实 GPU 小型 smoke。远端确认为 2×Tesla T4、总 VRAM 29,823 MiB；`ntl-segrun` 载入 Flash 第一个分段 `flash_iq3xxs-seg00-of-06-L0-8.gguf`，仅用 3 条无标签文本（397 token rows，最大长度 173、1 条截到 160），层范围 `[0,8)`/总 45 层，跨两卡 split-mid。日志记载加载 103.7 秒、计算 3.1 秒，3/3 输出完成，状态无 NaN 且不超 fp16 范围；另确认 6+19 个分段文件和 CUDA 13 库可见。这不是 25 段完整推理。

随后 Stage 2 用 synthetic likelihood 得到有限 `(5,18)` PB115 smoke 输出；Stage 3 对 3 条合成样本跑 Residual/Guard/Typo/GPTTrio smoke。Notebook 总运行日志事件延伸到 407.97 秒。即便这些 smoke 通过，最终文件仍是占位标签，不能当作有效预测或评分。已在本机按原 `core_votes` 读取真实 NTL666 v14 cache 并对 3 条官方测试文本运行；也通过原 QwenTrio 数据选取与去重逻辑，另做了不替代 q8v5 hidden-state 专家的 TF-IDF 诊断。组件结果、分数边界和资产 provenance 见 [本机组件报告](local-assessment/REPORT.md)。Kaggle 运行验收见 [`kaggle-v1/VALIDATION.md`](kaggle-v1/VALIDATION.md)。

NTL666 cache provenance 显示这些预拟合读者包含官方 2,699 条训练样本，因此不能直接在官方 train 上测这些 reader 的分数。Kaggle 当前 `lightningv08/ntl-olmo2-native24-final-inference-assets` 清单内能找到 cell 3 需要的 `ntl666-cache-parts.json` 和 5 个 v13 分片；本机取回并验证的压缩包为 107,625,395 字节。此前下载的 `nuridudak/ntl-svc-prefit-pool-v4n` 是另一套扁平 top34 资产，不可替代该 cache。

作者在 Markdown 中声称 `0.731+`，并列出 OOF/成对比较的增益数字。这些是 Notebook 文字中的证据陈述，不是此处独立验证的结果：当前源文件无执行输出，源版本也未固定。Notebook 叙述按双 T4 预算设计，而副本元数据记录 `NvidiaTeslaT4`；实际 GPU 数量和运行耗时须看 Kaggle 运行日志。

### GLM 资源大小与显存解释

cell 33 核对 25 个 3-bit IQ3_XXS GGUF 分段：19 个 GLM-5.3 + 6 个 Flash，磁盘合计 `395,698,802,464` bytes（`368.52 GiB`）。cell 29 的 `ntl-segrun` 按层段逐个调用，前一段的状态写入磁盘、下一段从状态继续；按可用磁盘将文本切 chunk，检测到多 GPU 才追加 `--split-mid`。因此这些文件的总尺寸描述的是输入资产占用，不是一次性 VRAM 占用。分段并不会让整条推理变成几十秒：源码给 Stage 1 最多 7 小时，并为 Stage 2 设置 8.85 小时的总墙钟截止；Stage 2 还会根据每段速度投影运行时间，超时就 shrink 文本数或触发回退。实际 GPU 数量由运行时 `nvidia-smi` 检测，元数据 `machine_shape=NvidiaTeslaT4` 本身未声明卡数。

所以，公开页面或预览里的 34 秒不能证明 N02 全量 25 段 GLM 推理也在同一时间内完成。本次实际可核验的 Kaggle v1 是约 408 秒日志的 FAST_COMMIT：一个 Flash 分段 GPU smoke + 合成 PB115/Stage3 smoke，最后仍交付三条占位标签。全量推理需等待竞赛评分路径的证据，包括完整分段计时、实际 Stage1/2 logits、Stage2 report 和非占位最终输出；本次运行没有这些证据。

## Full-path rehearsal v1（2026-12-06）

已将私有 N02 full-path 候选 v1 推送至 `zhangjiaweii/ntl-r01-n02-fullpath-rehearsal-200`（Notebook SHA-256 `a02a33aa51c8aa55ee8f881f1d3764f67435650c5125e2d9604d6ce53ac0925b`）。候选只在原 FAST_COMMIT 门控前插入固定的 200 行官方训练文本，不改模型权重、参数或预测逻辑；`NO_SCORE`。Kaggle 在 17:54 首次返回 `QUEUED`、18:02 转为 `RUNNING`；运行中的空日志快照是历史状态。完整运行和本机验收结果更新如下。详细推送包与队列见 `local-assessment/fullpath-push-record.json` 和 `../FULLPATH_REHEARSAL_QUEUE.csv`。

## Full-path rehearsal 结果（2026-12-06 19:09 CST）

Kaggle kernel 状态为 `COMPLETE`。已拉回执行日志、最终 Parquet、V1 timing/report/score bundles 与 Notebook 源码；回拉 Notebook 的全部 cell source 与本机候选逐单元一致。专用验收器 36 项全 PASS：最终输出为 200 行 `id,model`，ID 顺序严格等于 `train.sample(200, random_state=0)`，无空值、ID 唯一、标签属于官方类别；Stage1 日志报告无成员失败；V1 `applied` 并选中/融合 80 行，Flash 6 段和 GLM-5.3 19 段均处理完全部 80 行且无 shrink；Stage3 完成，最终文件契约通过。候选 SHA-256 与远端回拉源码一致，为 `a02a33aa51c8aa55ee8f881f1d3764f67435650c5125e2d9604d6ce53ac0925b`。

Kaggle 日志墙钟 `3,899.7 s`（约 65 分钟），Stage1 S10 `2,399.2 s`，PB115/V1 `1,475.3 s`，其中 Flash `344.3 s`、GLM-5.3 `1,063.0 s`。这些数字可用于 200 行路径的设备/时间估算，但不能直接线性外推为隐藏集运行时或分数。输入是官方 train 文本，预拟合资产和 Stage3 也用到 train，所以本次为 `PASS / NO_SCORE`，没有计算任何训练标签分数。原三行 FAST_COMMIT 结果仍只证明预览分支，另存其验收报告。

完整输出目录为 `kaggle-v1/rehearsal-fullpath-200/`，验收器和机器可读结果为 `local-assessment/validate_fullpath_rehearsal.py`、`local-assessment/fullpath-rehearsal-validation.json`。FAST_COMMIT 预览验收仍见 `local-assessment/validate_kaggle_output.py` 与 `kaggle-v1/output-validation.json`；正式竞赛提交仍未进行。
