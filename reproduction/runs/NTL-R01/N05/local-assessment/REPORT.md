# N05 本机可运行性与局部评分

检查日期：2026-12-06

## 结论

N05 的完整原始模型集成在当前本机不可运行，也没有对应的有标签完整模型评分。Notebook 的 FAST_COMMIT 最终分支则可以独立运行：cell 40 用官方 train 拟合字符级 TF-IDF + LinearSVC，并预测 3 行可见 test；cell 41 的输出校验通过。cell 8 先写入的恒定 `gpt-5.5` 是中间文件，稍后的 cell 40 会覆盖它。这个简化预览是真实的 3 行推理，但不是 N05 主集成，且 test 没有标签，不能据此计分。

此外，可复跑的部分还有 Notebook 内一段基于 PB115 特征的 LR54/LR115 诊断：使用官方 2,699 条训练样本做 `prompt_id` 五折分组验证，得到 18 类 balanced accuracy 分别为 0.1997 和 0.2319。该结果只描述这段轻量诊断，不代表 N05 主集成、隐藏测试集表现或排行榜成绩。本次没有运行完整 Notebook，也没有触碰 Kaggle 任务或提交。

## 来源与文件完整性

- 本次检查的原始文件：[`original/name-that-llm-0-730-what-moved-the-board.ipynb`](../original/name-that-llm-0-730-what-moved-the-board.ipynb)，SHA-256 `c96bc8755c8e96d3bb6d77b9e5db1dac085e22496805f3f01745ed2a1373c3b3`。
- 本报告和评估材料仅写入 `local-assessment/`。Notebook 中的 `id_no`、源码、官方数据都没有改动。
- 完整输入与环境快照见 [`input_contract.json`](input_contract.json)。

## 数据与源码输入契约

- 官方 `train.csv`：2,699 行，字段 `id,prompt_id,text,model`；行 ID 唯一、这些字段无缺失，标签为 Notebook 中列出的 18 类。
- 官方可见 `test.csv`：3 行，字段 `id,text`；ID 唯一且无缺失。没有 test 标签，因此无法用它计算分数。
- Notebook cell 8 第 5–12 行选择 `/kaggle/input/competitions/name-that-llm` 或 `/kaggle/input/name-that-llm`，以 `KAGGLE_IS_COMPETITION_RERUN` 未设置且 test 小于 50 行作为 FAST_COMMIT 条件，并写出 `/kaggle/working/submission.parquet` 的中间文件，预测固定为 `gpt-5.5`。Notebook cell 40 随后重新以 train 全量标签拟合 `TfidfVectorizer(analyzer='char', ngram_range=(3,5), min_df=2, max_features=24000, sublinear_tf=True)` 与 `LinearSVC(C=1, random_state=113)`，覆盖该中间文件；cell 41 校验列、ID 唯一性及顺序、标签范围，并写变体证明。
- 完整运行由 cell 14 与 cell 29–32 串联。输入不止比赛 CSV：cell 14 读取 `ntl_open_pool.parquet`（所需列 `text,model,flag_train_prompt_regen,match_weight`）和 `nlm_matched_clean.parquet`（至少读取 `model`），随后拼出 18 类预测。cell 32 配置 q14v5、q8v5、ll8v5、N14B、Q25_14、DeBERTa 等成员，并调用 `infer.py`；完整路径还接入 NTL666 预拟合分类器、Native Q8、GSQ 和 GLM 似然相关资源。`infer.py` cell 29 读取 `train.csv` 与 `test.csv`，最终预测仍按 test 的 ID 对齐并输出 `id,model` Parquet。

## 完整推理链与附件版本

- **主集成**：hidden rerun 时 FAST_COMMIT 为 false。cell 14 从外部 pool/matched-clean 构建额外样本，定位基础模型和 adapter/native/GSQ/NTL666 资源；cell 32 配置 5 个 L24/encoder 成员及融合参数，启动 cell 29 写出的 `infer.py`。该入口会读 train/test，构造 18 类分数，加载 PyTorch/safetensors adapter，调用预拟合 `core_votes`，并按时间预算调用 Native Q8、GSQ 等辅助成员。N05 的 T4 总限时为约 9 小时，其中 GLM 阶段预留约 1.8 小时。
- **似然阶段**：cell 34–37 生成/安装 `ntl-segrun` 运行物和 `v1_stage.py`，最多覆盖 40% 测试文本，对 GLM-5.3-Flash 与 GLM-5.3 分段权重做 token likelihood；PB115 的 54 维及 115 维 token 对齐特征进入内嵌 LR+LightGBM 校准器，再与主集成 logits 融合。完整执行要求 6 个 Flash 和 19 个 GLM GGUF segments、通过 SHA-256 检查的 `ntl-segrun` 与 CUDA 13 库。上述 GGUF 和 runner 当前本机均无缓存。
- **后处理**：cell 39 用训练文本/标签拟合 `pngy_residual.Residual`，对同模型家族概率做质量守恒修正，并应用排版规则；随后 cell 41 验证实际 Parquet。cell 40–41 则是可见样例的简化 SVC 预览路径，不能替代前述主集成和似然 stage。
- **版本证据**：原 `kernel-metadata.json` 列出 dataset/kernel/model source slug，但未给 dataset 数字版本；因此多数附件版本及 Kaggle 上 `/1` 模型内容 hash 无法从本地元数据确认。本机唯一对得上源码硬断言的分片附件是 NTL666 cache：位于 `reproduction/data/n02-fast-smoke/asset-audits/`，来源 `crtproduction/name-that-llm-open-pool` v13，格式 `ntl666-cache-parts-v1`，complete，190,588 pool rows、22 个 zip member，archive SHA-256 `aff636be64c9c9201c341d71227bddded09fead1547471ef5dc3c9a111561413`。它的 v13、pool row 数和 COMPLETE 标记与 cell 14 第 128–143 行要求吻合；内部 18 类标签与 N05 readout 对齐。
- 本地 Qwen3-8B/14B trunk 分别注明 HF revision `49e3418f...` / `0b0bd373...`，只保留 24/27 层。Kaggle metadata 指向 `qwen-lm/.../1` 附件，没有可比内容 hash；本机 trunk 不能证明与这些附件相同，且 N05 所需 adapter、Native/GSQ、其他基模型等仍缺失，不将 N09 权重或未校验 trunk 代入 N05。

## 当前本机阻塞

- 本机为 Apple M3 Max / macOS arm64，虚拟环境 Python 3.12.13。可用 NumPy 2.3.5、pandas 2.3.3、SciPy 1.16.3、scikit-learn 1.8.0、PyArrow 22.0.0；缺少 PyTorch、Transformers、safetensors。无 NVIDIA CUDA/T4，原始推理代码包含 CUDA 专用 PyTorch 路径。
- 本机缺少 `ntl_open_pool.parquet`、`nlm_matched_clean.parquet`、`ntl-native-q8-multidepth-fivefold-0679`、GSQ3/Qwen3.5-27B 权重和相关 wheels、GLM GGUF 分段及 `ntl-segrun`、NLM L24 的 q8v5/q14v5/ll8v5 folds、Nuri Q14 checkpoints、Qwen2.5-14B 与 Llama 3.1 8B 等。逐项清单记录在 [`input_contract.json`](input_contract.json)。NTL666 v13 分片 cache 实际存在并可供局部 core smoke 使用，但不是这些缺失附件的替代品。本地 Qwen3 8B/14B 缓存只有裁剪过的 trunk；`data/dahal/` 的 pool/LoRA 是 N09 资产，不能代替上述 N05 文件。
- Notebook metadata 指向 NvidiaTeslaT4 且关闭 Internet，包含 27 个数据源（3 项空）、10 个 kernel、9 个 model。上游挂载文件名或大小清单不能证明本机有可用内容；本次没有下载或替换这些权重。

因此，完整 N05 集成推理和对应评分目前均不可开始；可见 3 行 test 足以验证原始简化 FAST_COMMIT 校准路径的推理和输出格式，但不能形成可信分数。

## 已完成的独立诊断

原 Notebook cell 15 第 1–3 行嵌套条件为 `if not FAST_COMMIT:` 后再 `if FAST_COMMIT:`，对任一布尔值都不可达。为核验其本可独立执行的统计部分，[`run_cell15_diagnostic.py`](run_cell15_diagnostic.py) 从 cell 15 取出原正文第 6–56 行运行，绕过这两层不可达保护，并略过仅绘图的代码；没有执行或修改原 Notebook。特征构造、缩放、LR 参数、`GroupKFold(prompt_id)` 切分和评分逻辑沿用该正文。

FAST_COMMIT 的 cell 40–41 也单独抽取运行，脚本为 [`run_fast_commit_preview.py`](run_fast_commit_preview.py)。执行时保留 cell40 分类器与 cell41 所有检查；只将 `OUT` 和 cell41 的变体证明文件路径指向本目录。运行产物为 [`preview_submission.parquet`](preview_submission.parquet)，SHA-256 `e060bab6fd9a6d18f29b1c3a9ae2ed49434f2efce8297a5e11d28901e7dfed98`；3 行、列 `id,model`、ID 顺序/唯一性和标签范围均通过。完整来源单元哈希、输入哈希与预测计数见 [`preview_run_manifest.json`](preview_run_manifest.json) 和 [`preview_run.log`](preview_run.log)。

另独立抽取 N05 cell 21 的 `ntl660_readout.py`、cell 16 的 `pngy_residual.py`，以合成文本和合成标签做 CPU smoke。它读取本地 NTL666 v13 的三套已拟合 `svc4/tfidf/distort` 权重，输出各 4×18 有限 log-probability；与 cell 29 的 18 类顺序一致。再以 72 条合成样本拟合原 Residual，并检查 4 条合成查询的输出 shape/finite 与 Claude/GPT/Gemini/GLM 家族 log-mass 守恒（最大误差不超过 `2.22e-16`）。脚本、日志、分片哈希和运行清单见 [`run_prefit_core_smoke.py`](run_prefit_core_smoke.py)、[`prefit_core_smoke.log`](prefit_core_smoke.log)、[`prefit_core_smoke_manifest.json`](prefit_core_smoke_manifest.json)。没有读取官方 CSV，也没有计算准确率。

为匹配 pickle 的生成环境，另用本地 `reproduction/.venvs/ntl-r01-n02-ntl666-sk16`（Python 3.12.13、scikit-learn 1.6.1、joblib 1.5.2）重跑同一 smoke，无版本警告。对照默认 scikit-learn 1.8.0 运行，三路 `core_votes` 与 Residual 输出的 SHA-256 在这 4 条合成查询上逐项完全一致；证据见 [`run_prefit_core_smoke_sk16.py`](run_prefit_core_smoke_sk16.py)、[`prefit_core_smoke_sklearn16.log`](prefit_core_smoke_sklearn16.log)、[`prefit_core_smoke_manifest_sklearn16.json`](prefit_core_smoke_manifest_sklearn16.json)。这验证了该组件在本机两种 sklearn 环境下的合成输入稳定性，不构成完整集成或 test 评分。

默认 `.venv` 的 1.8.0 仍会在加载 pickle 时警告其生成版本为 1.6.1；用精确版本环境复跑已消除该警告。两种运行的输入与输出哈希一致，但这个小 smoke 不能取代真实 hidden rerun 的版本锁定和全链路验证。

PB115 的 54 个 legacy 特征、61 个 paired 特征和 6 个差分特征缓存均覆盖 2,699 个 train ID，ID 唯一且特征值有限。运行结果见 [`metrics.json`](metrics.json) 与 [`stdout.log`](stdout.log)：

| 诊断成员 | 五折 18 类 balanced accuracy | 五折 GLM 二分类 balanced accuracy |
| --- | ---: | ---: |
| LR54 | 0.1997216 | 0.6672898 |
| LR115 | 0.2319339 | 0.7566646 |

五折验证行数为 540、540、540、540、539；训练与验证折之间最大 prompt 重叠为 0。另记录的排版统计为：带空格 em dash 86 行、违规 0；curly quotes 607 行、Claude/GLM 中 0；em dash 总计 1,052 行、Gemini 中 1 行，与 curly quote 重叠 132 行。这些是训练集诊断统计，不作为完整 Notebook 成绩。

## 复现边界

LR54/LR115 是原始训练标签上的局部交叉验证；字符级 SVC 是按原源码执行的 FAST_COMMIT 简化预览；core readout + residual 是使用 source-matched v13 预拟合权重及合成文本的组件 smoke。三者都没有运行 N05 的全套主模型/GLM 权重或完整预测融合。N05 的精确历史版本 V12 仍因 403 不可得，当前下载件是 latest fallback，不能代称 V12。未发起新的 Kaggle push、未取消已有排队任务、未作正式竞赛提交。

## 与 N01/N03 的预览交叉核对

N05 cell 40 与 N01 cell 34、N03 cell 31 的 SHA-256 相同，预测的三行 `id/model` 也逐行一致。这个 FAST_COMMIT SVC 属于共用的格式/预览回退，不能作为 N05 独有集成结果。N01 的 Parquet 文件 hash 不同，但预测行相同；见 [N03 交叉审计](../../N03/local-assessment/REPORT.md)。


## 全路径 rehearsal 候选（2026-12-06）

早期 `deploy-rehearsal/` 草案只在 cell 8 建立 rehearsal 输入；静态追踪发现 cell 14 随后重置 `DATA`，最终阶段会拿 3 行公开 test IDs 对比 200 行输出，因此该草案从未推送，不能作为全路径候选。已另建 `deploy-rehearsal-guarded/`：以 `deploy-compat/` 为底，仅改 cell 8 和 14，启用源码内置的确定性 200 行 V1 hook，在 Stage1 前确认 `V1_REHEARSAL=True`、`FAST_COMMIT=False`、200 个唯一 ID；模型权重、参数与预测逻辑保留。`max-cover=0.40` 对 200 行的容量上限为 80，要求实际至少选中 50 行且两种 GLM 全部处理完成。生成器、验收器和静态风险见 [guarded pre-push audit](PREPUSH_AUDIT.md) 与 `fullpath-rehearsal-guarded-package-audit.json`。候选尚未推送；完整跑通也只算 `PASS / NO_SCORE`。

## LR54/LR115 分组切分敏感性

cell 15 的轻量头另外用 5 个 shuffled `GroupKFold(prompt_id)` seeds 重复计算。LR115 配方相较 LR54 在 18 类 balanced accuracy、macro-F1 和 GLM 二分类 balanced accuracy 上均 5/5 同向改善；完整数值、seed 范围和限制见 [LR 特征分组敏感性报告](LR_FEATURE_GROUP_SENSITIVITY.md)。这仍是局部 PB115 读出头诊断，不代表 N05 全模型集成，也不能单独归因于增加的 61 个 paired 特征，因为源码同时改变了 LR 正则参数。

逐类拆解显示，Gemini 3.1 Pro Preview、Claude Opus 5、GLM-5.3 Flash 是平均召回提升最大的三类（+18.0、+10.7、+8.3 个百分点）；GPT-5.6 Sol 在五组 split 中都下降，Claude Fable 5 平均下降约 2.15 个百分点。逐类种子范围和限制见同一敏感性报告及 `lr_feature_class_recall_sensitivity.json`。
