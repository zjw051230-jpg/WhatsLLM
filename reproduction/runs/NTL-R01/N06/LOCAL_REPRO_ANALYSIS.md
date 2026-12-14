# N06 本机复现深读与 400 行 rehearsal 审计

检查日期：2026-12-06（Asia/Shanghai）。范围为只读检查 N06 原 Notebook、兼容部署版、rehearsal 版本、现有本机结果、Kaggle 历史证据，以及只读读取本地官方训练 CSV；未运行 Notebook、未修改原 Notebook/官方数据、未推送 Kaggle。

## 结论摘要

- N06 是一个重型多模型分类集成，不是只有 GLM 的单模型方案。主阶段需要多种大模型及 LoRA/encoder/native/GSQ 附件；随后用 Flash 与 GLM-5.3 token likelihood 更新一部分高优先级样本，再做家族内 residual 与文字规则后处理。
- 原 Notebook 没有在本机或 Kaggle 完整跑过。Mac 上已有的结果只有 NTL666 三路预拟合读出和 synthetic Residual 数值 smoke；没有真实 N06 全量预测或有标签评分。
- `deploy/` 的 Notebook 与原件逐字节一致。`deploy-compat/` 的代码只调整三处 GLM 附件路径/来源映射；`deploy-rehearsal-400/` 在此基础上只多一个 cell 7 输入排演分支，模型参数、权重、融合和后处理代码保持不变。
- 400 行是按 V1 的最小 50 行和 `max_cover=0.15` 推出来的运行门槛：`ceil(50 / 0.15) = 334`；200 行最多选 30 行，会必然 `fallback_s10`；400 行最多 60 行，才有机会选足 50。60 是上限，不保证运行预算估计一定选满，需以 `v1/report.json` 的 `n_selected/status` 为准。
- 400 行副本尚未推送。N06 之前一次 push 遇到 Kaggle GPU session 数量上限，未得到可确认的 kernel 版本或 run ID。该远端阻塞使 400 行完整路径目前仍只是“可提交候选”，不是通过。

## 来源、版本和部署副本差异

原始下载件是 Kaggle Notebook `alexchilton/name-that-llm-0-702-all-public-what-failed`，metadata 内 Notebook ID 为 `139599456`。下载的文件未带可确认的数字版本标签；文中 0.702 是作者报告的 public leaderboard 成绩，不是本次复现结果。原件 36 个单元格、无执行输出，Notebook SHA-256 为 `ad841e90d38ec101b60af37eae591d917a4d3e233f94e1b3d47c5dd038c311b5`。

| 副本 | Notebook 相对变化 | 用途/状态 |
|---|---|---|
| `deploy/` | Notebook 与原件同 SHA；metadata 改为本人私有 slug | 初始私有推送候选；无已确认远端运行 |
| `deploy-compat/` | 改 cell 5、6、31 和 metadata：把 3 个原始 `jamesliebel` GLM 镜像挂载改到有文件清单的 `jinghengwu` 数据集 | 解决原附件路径不可用；内容、版本及模型权重等价仍未核验；Notebook SHA `dc5bcdacfc8b0a87c806fb86aa14250dc712d8ccbcf7a01602d351f3b8481d57` |
| `deploy-rehearsal/` | 在 compat 上改 cell 7：使用 200 行训练文本作为临时 query | 不能触发 50 行 GLM 下限，属于错误阈值的历史方案；不应推送 |
| `deploy-rehearsal-400/` | 在 compat 上改 cell 7：使用 400 行训练文本作为临时 query | 当前具备 Stage 2 最小容量的私有 rehearsal 候选；审计记录显示 `pushed=false` |

400 行版本是由 [rehearsal 生成脚本](local-assessment/prepare_fullpath_rehearsal.py) 从 `deploy-compat/` 构建。该分支在正式 Kaggle scoring rerun 环境变量不存在时，把固定随机种子抽取的 400 条官方训练文本写成临时 `test.csv`，再走原来的 `FAST_COMMIT` 判定和推理代码。它保留同一模型/预测逻辑，用于检查真实计算链和耗时。**输出必须标为 `NO_SCORE`**：Residual 在全量 `train.csv` 上拟合；此外本地 NTL666 cache provenance 明确包含官方 2,699 行训练集，query 与该缓存拟合集重叠。因此任何 400 行 rehearsal 指标都不是无偏泛化分数。candidate 和审计 JSON 的 SHA、changed cell、数据范围见 [400 行包审计](local-assessment/fullpath-rehearsal-400-package-audit.json)。

## 方法与预测流程

### Stage 1：基础读者与融合

Notebook 定义五个 L24/decoder reader 和一个 DeBERTa encoder reader，共六路：Qwen3-14B q14v5、Qwen3-8B q8v5、Llama 3.1-8B ll8v5、Qwen3-14B n14b_clean、Qwen2.5-14B q25_14、DeBERTa-v3。代码将多层隐藏状态交给对应 adapter/分类头，并做 twin/高斯式适配或 encoder 分类。源码 cell 23 配置主 reader 权重分别为 3.0、2.0、1.0、2.5、1.0、1.0。

随后 `infer.py` 融合预拟合 core、各 reader 与多个附加专家：Native Q8 权重占比参数 `0.40`；GSQ-27B 占比 `0.03`；Sinkhorn 均衡项 `0.30`、目标混合 `0.35`；adaptive centering 开启。`comp_w=0.0`，所以 complementary stack 实际关闭。FAST_COMMIT 仅写固定 `gpt-5.5` 占位并 smoke 检查 SVC4/TF-IDF/distortion 三路 cache，不代表上述模型执行。

### Stage 2：GLM likelihood

cell 31 要求 6 个 GLM-5.3-Flash 与 19 个 GLM-5.3 IQ3_XXS 分段、指定 `ntl-segrun` 二进制及 CUDA 13 运行库。Stage 2 的 likelihood 模型是训练好的逻辑回归头，特征包括 token log-prob、分位统计、熵、rank 等；将两个 GLM 读数与基础 Stage 1 log-prob 做后验融合。源码先按 GLM-5.3 / Flash 的总概率，并加上 `0.35 * min(Claude-Fable mass, GLM mass)` 排序，只处理排名靠前的一部分；官方说明上限是 15% 的文本和 90,000 个估算 token positions。

源代码的精确下限和容量计算是：`n_selected = min(token_budget_fits, int(0.15 * n_test))`，`min_texts=50`。因此：

| 临时 query 行数 | 15% 最大覆盖 | V1 结果 |
|---:|---:|---|
| 3（公开 test） | 0 | 少于 50，回退 `fallback_s10` |
| 200（旧 rehearsal） | 30 | 必然少于 50，回退 `fallback_s10` |
| 334 | 50 | 仅达到行数数学下界；时间估计少于 50 仍会回退 |
| 400（当前包） | 60 | 最多选 60；有机会满足门槛，但仍需日志确认 |

源码将单条估算限制在 160 token 加 13 个 prefix positions。400 行最多选 60 行，因此这批被选文本的理论估算上界约为 `60 * (160 + 13) = 10,380` token positions，低于 90,000 上限；这里的主要门槛是 15% 行数上限、模型耗时与 Kaggle session 剩余时间，而非 90,000 token 总量。要判定 V1 真正运行成功，不能只看到进程结束；需检查 `v1/report.json`：`status=applied`、`n_blended >= 50`、`times.flash` 与 `times.glm53` 均存在，且最终 Parquet 完整覆盖临时 query IDs。

### Stage 3：Residual 和文字规则

完整分支在 `apex_postprocess.py` 用训练集拟合 residual 特征头，并在同一家族内调整相对概率质量；完整路径中的 GLM 预测胜出时使用 post-likelihood 概率。再应用三条标点/排版惩罚：空格 em-dash 排除多数标签；弯撇号排除 Claude/GLM；em-dash 排除 Gemini。N06 配置 forbidden-label 概率乘 `0.15`，随后归一化并重新取 argmax。Stage 3 运行在训练 query rehearsal 上会把同一批 query 也包含在训练 residual 的 train 输入里，因此它可以证运行时、不能做泛化评分。

## 本机已证实结果

本机 M3 Max 有 36 GB 统一内存，但没有 NVIDIA CUDA、PyTorch、Transformers、Safetensors；直接 N06 主要依赖也不齐。用户的 Windows 2080 Ti 没有在本任务会话中连接或核实，不能把它算作已通过本地运行的机器；即便 GPU 可用，也还要补齐这份 Notebook 指定的 runner、模型和数据附件。当前官方 CSV 为 2,699 条有标签 train 和 3 条无标签 test，test 本身不能给分。可复现契约及缺失附件列表见 [input contract](local-assessment/input_contract.json)。

现有本机 smoke 不是完整 Notebook：从原始 cell 13 提取三路 `ntl660_readout.py`，用与代码断言匹配的 NTL666 v13 拟合缓存加载真实读出向量器/系数；对四条**合成**文本产生有限的 `4 x 18` 输出，归一化误差约 `2.22e-16`。从原 cell 8 执行 Residual，用 72 条**合成**文本拟合并对 4 条合成 query 输出有限 `4 x 18`；Claude/GPT/Gemini/GLM 家族质量守恒误差不超过 `2.22e-16`。该 smoke 本身没有读官方 CSV 或计算分数，完整结果及 hash 在 [sklearn 1.8 报告](local-assessment/prefit_core_smoke_manifest.json)。本次为审计 400 行容量而只读官方 train：固定随机种子的 400 行文本长度最小 254、median 674、平均约 775、最大 1,900 字符；未将这些数据输入模型，也未评分。

序列化模型对象来自 scikit-learn 1.6.1。本机默认 1.8.0 载入会给版本警告；已有 sklearn 1.6.1 虚拟环境重跑后无该警告。两环境针对同一组合成 query 的 core 与 Residual 输出 hash 完全一致，见 [sklearn 1.6.1 manifest](local-assessment/prefit_core_smoke_manifest_sklearn16.json)。这只是小组件跨版本一致性证据，不推导大模型完整精度。

## 仍未验证、运行风险与可信评分边界

- Kaggle metadata 为 NvidiaTeslaT4、`internet=false`；本机缺 N06 的 q8v5/q14v5/ll8v5 头、Nuri adapters、Native Q8、GSQ、原始 open pool/matched-clean、GLM 分段与 CUDA runner 等核心输入。系统上留存的 Qwen3 HF trunk 属于明确 revision 的裁剪缓存，但不是 Kaggle `qwen-lm/.../1` 的哈希核实替代品。不能用 N09 Dahal LoRA 代替 N06 特定 adapter。
- 3 个原始 GLM mirror 在当前可见清单中不可用；兼容版指到 `jinghengwu` 数据集，名称/字节数满足代码检查，但没有逐文件内容 hash 或模型版本证明。即使之前某个 Notebook 同样挂载并做过首段 smoke，也不等于 N06 的 25 段全解码通过。
- GLM `run_pipeline.py` 每个模型会流式加载分段、对选中的 query 生成特征，再写报告；400 rehearsal 可能实际处理 50–60 条 query，远超单段 smoke。V1 对模型流水线使用阻塞式子进程调用，没有每个 GLM pass 的独立超时参数；整次 Kaggle kernel 的运行上限因此是实际兜底。模型加载时间、显存、两卡分片、runner T4 兼容性、累计时间、NaN/边界失败均未由 N06 日志证明。当前已有的 Kaggle push 因两个 GPU sessions 达上限而未创建可确认的运行版本；不应把该尝试记成通过。
- N06 的 0.702 是 notebook 作者自述，而且同一版本行中公开分数存在波动；不能用文章分数替代本地 OOF。训练 rehearsal 样本与基础训练/预拟合 assets 重叠可能导致指标泄漏；3 条公开 test 无标签；因此现在没有可信分类分数。
- 要做可信分数，需要按未见 prompt 组生成完整 OOF，并保证各基础权重、native/GSQ 读出及预拟合 cache 没见过 holdout 数据，或逐折重建对应模型/缓存；现成 Kaggle artifacts 没有证据支持这一点。正式隐藏 Kaggle scorer 的返回分数属于另一条证据，应单独记录，不拿 rehearsal 分数混用。

## 后续复现验收建议

待 GPU session 空闲后，可由协调者决定是否推送已审过的 `deploy-rehearsal-400/` 私有版本。该包对应的是**兼容部署代码 + 400 行 runtime rehearsal**，不是原 Notebook 完整版本重跑；建议保留独立 slug/version。运行后逐阶段保存完整日志和输出，至少要求：

1. 输入/模型/GLM 附件 preflight 全通过，并记下实际附件版本/大小、二进制 SHA、设备数和显存。
2. Stage 1 真正结束，保存每个 reader 的退出码/覆盖数、`final-logits.npz` 的 shape/hash/finite 检查。
3. V1 `report.json` 为 `applied`，至少 `n_blended=50`；否则只记 Stage 1 或 V1 fallback，不称为 GLM 全路径通过。
4. Stage 3 完成；最终 Parquet 的列、标签集合、唯一 ID 和顺序与 400 行 rehearsal 输入一致，并保存 hash。
5. 输出标注 `NO_SCORE`，不对用于 rehearsal 的训练文本计算准确率/leaderboard 分数。

此前三个本机 smoke 的复现证据和完整字段仍由 [本机可行性报告](local-assessment/REPORT.md) 维护；本文件只汇总版本边界、400 行阈值和下一步全链验收要求。


## Guarded full-path rehearsal（2026-12-06）

先前 `deploy-rehearsal-400/` 有 400 行确定性 train-text 输入，容量足以跨过 V1 的 50 行下限，但没有在重型附件读取前核对真实行数、唯一 ID 和 scoring mode。现在保留它作历史审计副本，新增 `deploy-rehearsal-400-guarded/`；只增加 cell 7 早期断言，推理代码不变。新候选 SHA `b1384bb351d06549e8b7b1a10df071fcbb6decb14e31c9793763149ee6caad4b`，Private/T4/offline，未推送。400 行的 V1 上限是 60 行，且仅有 10 行容量余量；实际至少 50 行才算 Stage2 验收。详见 [推送前审计](local-assessment/PREPUSH_AUDIT.md)。


### 本机对真实 rehearsal 文本的 readout 接口验证

2026-12-06 又将原 cell 13 `ntl660_readout.py` 和本地 NTL666 v13 cache 组合，在确定性 400 行样本上运行，仅读取 train 的 `id,text`。三路输出均为有限 `(400,18)`，按各自融合权重归一化的误差低于 `4.5e-16`；脚本和 hash manifest 见 `local-assessment/run_prefit_core_train_rehearsal_smoke.py` 与 `prefit_core_train_400_manifest.json`。由于 cache provenance 包含官方 train，这只是组件/输入格式验证，不是留出预测、完整 N06 或可报告分数。
