# N06 本机可运行性与评分边界

检查日期：2026-12-06

## 结论

当前本机不能运行 N06 的完整推理，也没有 N06 模型的有标签评分。官方训练集和可见测试集的 CSV 契约满足 Notebook 预期，但 test 只有 3 行、没有标签。N06 的 FAST_COMMIT 分支会写出恒定 `gpt-5.5` 并对预拟合 core votes 做数值 smoke；这不是完整预测，也不计算有标签分数。本次只做了源码与文件可用性核对，没有运行原 Notebook。

## 来源与文件完整性

- 本次检查的原始文件：[`original/name-that-llm-0-702-all-public-what-failed.ipynb`](../original/name-that-llm-0-702-all-public-what-failed.ipynb)，SHA-256 `ad841e90d38ec101b60af37eae591d917a4d3e233f94e1b3d47c5dd038c311b5`。
- 报告和输入快照只写在 `local-assessment/`；没有改动原始 Notebook 或官方数据。
- 完整数据契约与环境记录见 [`input_contract.json`](input_contract.json)。

## 输入、模型和输出契约

- Notebook cell 7 第 37 行从 Kaggle rerun 环境变量和 `test.csv` 行数决定 FAST_COMMIT；cell 5–7 寻找比赛 CSV 和附加资源。训练输入为 2,699 行 `id,prompt_id,text,model`，test 为 3 行 `id,text`；train 有 18 个目标类别，所有必需字段无缺失，ID 唯一。
- cell 7 第 40–56 行从 `ntl_open_pool.parquet` 读取 `text,model,flag_train_prompt_regen,match_weight`，过滤重生成提示，再按 `nlm_matched_clean.parquet` 的 `model` 计数构造匹配外部样本。
- cell 7 第 59–84 行和第 88–120 行要求 Qwen3 8B/14B、Qwen2.5 14B、Llama 3.1 8B、q8v5/q14v5/ll8v5 folds、Nuri adapters、Native Q8、NTL666 预拟合分片、GSQ3/Qwen3.5-27B 等文件。cell 23 第 1–19 行组合 q14v5、q8v5、ll8v5、n14b_clean、q25_14 和 DeBERTa；第 13–19 行把预测交给 `infer.py`，输入为 train/test、预拟合 core、Native Q8、Qwen group embedding、GSQ 与补充成员。cell 21 的 `infer.py` 读取 CSV 并生成 18 类融合输出。
- 正式输出为 `/kaggle/working/submission.parquet`，列 `id,model`。cell 24 检查输出行数、test ID 集合、列顺序、ID 唯一性及 model 非空；这只是格式校验，不是评分。
- cell 23 第 20–27 行的 FAST_COMMIT 仅按 test 的 ID 写固定 `gpt-5.5`，再对 `PREFIT` 里的 `svc4/tfidf/distort` `core_votes` 检查 shape 与有限值。core votes smoke 没有对照标签，也不会验证其余模型或最终融合的分类质量。

## 完整推理链与附件版本

- **输入与主集成**：cell 5 做附件挂载检查；cell 7 即使在 FAST_COMMIT 下也会读 `ntl_open_pool.parquet` 与 `nlm_matched_clean.parquet`，构造匹配外部样本并定位 Qwen/Llama 基座、L24 adapters、Native Q8、GSQ 和 NTL666 cache。也就是说，短分支只避免启动完整模型推理，并非“无附件即可运行”。hidden rerun 中 cell 23 配置 q14v5、q8v5、ll8v5、n14b_clean、q25_14、DeBERTa，调用 cell 21 写出的 `infer.py`；输出依赖 prefit core、Native Q8、Qwen group embedding 与 GSQ 等成员。
- **GLM likelihood stage**：cell 26–32 写入和运行 `segio.py`、`features.py`、流式 `run_pipeline.py`、`v1_stage.py`。cell 31 固定检查 6 个 GLM-5.3-Flash 与 19 个 GLM-5.3 GGUF segment 的精确文件名/字节数，并要求 `ntl-segrun` 和 CUDA 13 库；tokenizer smoke 会处理可见 test 的前三行，但仅证明模型段能 tokenize，不是预测/评分。完整 likelihood stage 只在非 FAST_COMMIT 下运行，处理 GLM 候选并把分数与主 logits 融合。
- **后处理**：cell 33 定义后处理，cell 35 在完整路径用 train 标签拟合 Residual、对齐 logits、应用 GLM 证据路由和排版规则；FAST_COMMIT 则直接读取前面输出并核对 ID/schema。N06 因此不会像 N05 cell 40 那样再覆盖 SVC 预览；其最终短分支仍是 cell 23 写入的恒定 `gpt-5.5`。
- **版本证据**：原 `kernel-metadata.json` 列 dataset/kernel/model source slug，但没有数据集数字版本；9 个模型引用以 `/1` 路径表示，缺少本地可核对的内容 hash。N06 cell 31 对 GLM GGUF 做了名称/字节数检查，但本机没有这些 GGUF。与源码硬断言吻合的 NTL666 cache 在 `reproduction/data/n02-fast-smoke/asset-audits/`：`crtproduction/name-that-llm-open-pool` v13，`ntl666-cache-parts-v1`、COMPLETE、190,588 pool rows、22 个 zip member，archive SHA-256 `aff636be64c9c9201c341d71227bddded09fead1547471ef5dc3c9a111561413`。其版本、池规模、完成标记和 18 类顺序匹配 N06 cell 7/`ntl660_readout.py` 的要求。
- 本机 Qwen3-8B/14B trunk 有明确 HF revision `49e3418f...` / `0b0bd373...`，分别保留 24/27 层；这不能证明其等于 Kaggle `qwen-lm/.../1` 内容。本机没有 N06 对应 NLM L24 adapter、Native/GSQ/DeBERTa/GLM 完整资产，因此不把其余 N09 权重或未校验 base trunk 当作替代物。

## 本机阻塞

- 本机为 Apple M3 Max / macOS arm64；Python 3.12.13 环境有 NumPy 2.3.5、pandas 2.3.3、SciPy 1.16.3、scikit-learn 1.8.0、PyArrow 22.0.0，但缺 PyTorch、Transformers、safetensors，且无 NVIDIA CUDA/T4。N06 `infer.py` 导入 torch 并设定 CUDA backend；Kaggle metadata 指向 NvidiaTeslaT4、Internet=False。
- `reproduction/data/` 缺少原始 pool、matched-clean、Native Q8、GSQ/Qwen3.5、GLM 分段与 `ntl-segrun`、NLM L24 folds、Nuri Q14、Qwen2.5 14B、Llama 3.1 8B 等直接输入。NTL666 v13 prefit cache 实际可在本机找到，可支持 core readout 局部验证；但它不提供上述缺少的模型/输入。现存 Qwen3 trunk 是裁剪层缓存；`data/dahal/` 里的 pool 和 LoRA 属于 N09，不能替代 N06 模型文件。
- Notebook metadata 引用 26 个 dataset（3 项空）、9 个 kernel 和 9 个 model。来源清单或远端文件大小不能证明完整内容已在本机缓存。逐项检查见 `input_contract.json`。

因此，本机不能开始忠实的 N06 完整推理；只有 3 行无标签样例，不存在用其计算正式分数的可能。N06 没有像 N05 cell 15 那样的可独立训练诊断模块，本次没有另造代理评分。

## 已完成的最小原逻辑验证

从 N06 cell 13 和 cell 8 分别抽取原始 `ntl660_readout.py` 与 `pngy_residual.py` 源码，以本地 NTL666 v13 的实际拟合向量器/系数及合成文本验证三路 `svc4/tfidf/distort` 读出；结果各为 4×18、有限且归一化误差最大 `2.22e-16`。再以 72 条合成文本/标签拟合源码 Residual，对 4 条合成文本做家族质量守恒检查，输出有限，Claude/GPT/Gemini/GLM log-mass 最大误差均不超过 `2.22e-16`。全程没有读官方 CSV、没有执行 Notebook，也没有计算准确率。

脚本、日志和证据清单位于 [`run_prefit_core_smoke.py`](run_prefit_core_smoke.py)、[`prefit_core_smoke.log`](prefit_core_smoke.log)、[`prefit_core_smoke_manifest.json`](prefit_core_smoke_manifest.json)。NTL666 cache 可完整解包且 provenance 显示 v13、190,588 pool rows。默认 scikit-learn 1.8.0 加载向量器时会警告 pickle 来自 1.6.1；随后使用本地 `reproduction/.venvs/ntl-r01-n02-ntl666-sk16`（Python 3.12.13、scikit-learn 1.6.1、joblib 1.5.2）重跑相同 smoke，无版本警告。4 条合成查询上的三路 core vote 与 Residual 输出哈希在 1.8.0/1.6.1 两个环境中逐项一致，见 [`run_prefit_core_smoke_sk16.py`](run_prefit_core_smoke_sk16.py)、[`prefit_core_smoke_sklearn16.log`](prefit_core_smoke_sklearn16.log)、[`prefit_core_smoke_manifest_sklearn16.json`](prefit_core_smoke_manifest_sklearn16.json)。此结果验证该组件的本机合成输入稳定性，不是完整 N06 预测或 test 评分。

## Kaggle 状态与复现边界

历史私有 push 记录见 [`evidence/private_push_attempt.md`](../evidence/private_push_attempt.md)：一次 push 因 batch GPU session 上限返回错误，没有可确认的 kernel 版本或 run ID。协调信息称当前已有两个 GPU 会话排队；本次没有再次推送、轮询、取消或提交，也不把该队列记作 N06 已运行。

源码中作者报告的 0.702 是自述成绩，并非本次可验证的分数。取得 N06 所需完整资源并在兼容 T4 环境运行、通过输出校验后，才有完整推理结果；仍需独立有标签留出集或有效 OOF 预测才能评价分类质量。


## 全路径 rehearsal 阈值修正（2026-12-06）

首个 200 行草案已保存在 `deploy-rehearsal/`，但静态核对发现 N06 V1 的 `max-cover=0.15`：200 行容量只有 30，低于 `min-texts=50`，会完整跳过 GLM 阶段。为让 Stage2 真正有机会运行，另构建 `deploy-rehearsal-400/`，查询 400 条训练文本，理论容量 60，cell 7 只增加输入排演分支，其他模型/融合代码不变。正式待推送候选和哈希见 `fullpath-rehearsal-400-package-audit.json`；200 行版本仅能验 Stage1/fallback，不是完整链路。两份都不是可信评分。


## 固定 400 行训练文本上的 NTL666 readout smoke（2026-12-06）

在 synthetic smoke 之外，另抽取原 Notebook cell 13 的 `ntl660_readout.py`，用兼容的 scikit-learn 1.6.1 环境和本地 source-matched NTL666 v13 cache，对确定性 `random_state=0` 的 400 条 train text 运行三路原 readout。脚本只读取 `id,text`，没有加载标签，也没有执行原 Notebook。`svc4`、`tfidf`、`distort` 均生成有限的 `(400,18)` 输出，按源码权重归一化后的最大 logsumexp 误差分别为 `4.44e-16`、`3.75e-16`、`3.33e-16`；完整输出 hash 和环境见 [`prefit_core_train_400_manifest.json`](prefit_core_train_400_manifest.json)，矩阵保存在 `prefit_core_train_400_logits.npz`。

这证明 N06 的本地缓存 readout 在实际比赛文本长度/格式上的组件接口可运行，不等于 N06 Stage1。该 NTL666 cache provenance 包含官方 train 2,699 行，400 条 query 也来自其中；没有计算 accuracy 或其他分数，仍是 `NO_SCORE`。运行入口为 [`run_prefit_core_train_rehearsal_smoke.py`](run_prefit_core_train_rehearsal_smoke.py)。
