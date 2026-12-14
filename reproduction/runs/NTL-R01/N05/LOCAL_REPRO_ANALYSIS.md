# N05 本机深读与复现实验分析

检查日期：2026-12-06。目标是说明当前证据能支持到哪一步，以及后续如何把 N05 推到完整推理验收。此报告只读原始 Notebook、部署副本、元数据、实验产物和既有报告；未改原 Notebook、未读写官方数据、未推送 Kaggle。

## 一句话状态

**目前没有完成 N05 完整复现，也没有可信的 N05 整体评分。** 本机已验证一个三行字符 SVC 预览、PB115 LR 校准头的按 prompt 分组 OOF、NTL666 readout 和 Residual 的合成 smoke。它们分别验证轻量回退、一个局部特征头和两个部件，不覆盖 qwen/adapter 主栈、实际 GLM 似然、融合及端到端结果。另有一份未推送的私有全路径 rehearsal 包；静态审计表明它将以 200 行训练文本触发完整路径，但只适合 NO_SCORE 的运行验收。

## 来源身份与历史成绩

| 项目 | 当前证据 | 解释 |
|---|---|---|
| Requested target | Kaggle 旧 URL 的 V12 pull 返回 403；canonical latest pull 成功 | latest fallback 不能当作 V12 |
| 下载版本 | Notebook `scriptVersionId=374858717`（重定向 query）；CLI metadata 没有数值版本标签 | 版本边界有限，不等同于锁定的 `V12` |
| 来源 Notebook | `alexchilton/name-that-llm-0-730-what-moved-the-board`，Kernel ID `146151518`；原文件 SHA-256 `c96bc8755c8e96d3bb6d77b9e5db1dac085e22496805f3f01745ed2a1373c3b3` | 文件完整性在本地固定，可复查 |
| 作者记录的当前成绩 | 最新稿自述 0.730，私有复制运行号 `58979099`；Notebook 同时记录了 0.730 的作者成绩 | 源码中的历史自述，没有在本任务独立从比赛评分 API 验证 |
| V12 历史 | Notebook 正文称 V12 是基于 mathleteutd 的 PB115 + stronger GLM marginal odds，作者私有副本 0.727；首轮目标资料记为 0.729 | 目标分数有 0.727/0.729 冲突，V12 无法访问，不能选一个数字当已证实成绩 |
| Notebook 内历史表 | 作者声称整理了 149 次提交，其中 137 次有分数；48 次抬高 best 的步骤中，44 次是原样运行公开 Notebook（合计 +0.196），4 次自有改动（合计 +0.010） | 这些是 Notebook 内嵌的作者历史，不是我们从 Kaggle submission history 独立导出的原始记录。作者将单次 public 分数噪声估为约 0.005；应视为作者报告的背景，不当作本机误差界 |
| License / exact pins | 下载的 metadata 没有 Notebook license 字段；27 个 Dataset 中有 3 个原始 GLM 镜像项为空，附件也未普遍固定数字版本 | 许可、精确数据版本和权重内容 hash 不齐，复现材料需要单独记版本/哈希 |

历史表的两个关键尾部条目是作者记录的 #148：mathleteutd PB115 stronger odds，0.727（来源页声称 0.728）；#149：mathleteutd GLM queue alpha 0.50，0.730。正文还说“V12 built, not published”，这加强了版本号与 scored submissions 的边界问题。证据在原 Notebook cell 0、3、4；来源获取记录在 [source_retrieval.md](evidence/source_retrieval.md) 和 [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv)。

## N05 方法结构（按当前下载的 latest fallback）

1. **输入与数据拼接。** 完整模式读取官方 train/test、`ntl_open_pool.parquet` 与 `nlm_matched_clean.parquet`，按模型类别抽取外部样本用于补充读出；解析模型、adapter、native/GSQ、预拟合缓存及 PB115 特征位置。
2. **Stage 1 主栈。** 当前可见命令配置 q14v5、q8v5、ll8v5、N14B clean、Qwen2.5-14B、DeBERTa 等成员；再用预拟合 core votes、Sinkhorn/native Q8、GSQ 等共同生成 18 类 base logits。`COMP_SEC=0`，配置 `--comp_w 0.0`，因此不能把描述文字里的 complementary 融合权重当成当前有效模型贡献。作者给基础栈约 7 小时预算。
3. **Stage 2 GLM/Flash likelihood。** `v1_stage.py` 用分段 Flash 与 GLM-5.3 计算 token likelihood / entropy / rank 等特征，以 PB115 校准头和 base logits 混合。配置 `hybrid-alpha=0.50`、`max-cover=0.40`，队列按 GLM 质量排序并在尾段 ramp share。Stage2 最迟约 8.8 小时结束；若覆盖不足，代码会回退/减少覆盖。基础部分和 V1 合起来依赖两张 T4 的速度假设。
4. **Stage 3 后处理。** 用 `pngy_residual.Residual` 拟合训练文本，对同家族 logits 做质量守恒修正；应用 GLM 保护、sibling odds 和排版规则，然后检查输出列、ID 顺序和标签。
5. **FAST_COMMIT。** 当前 Kaggle 可见 test 只有 3 行。短路径先写固定 `gpt-5.5` 中间输出，随后 cell 40 用训练集拟合字符 3–5 gram TF-IDF + LinearSVC 覆盖输出；cell 41 检查 `id,model` 与 ID 顺序。这条分支不加载主栈，不算 N05 完整预测；这个 SVC cell 与 N01/N03 的预览逻辑相同。

## 本机已有实验与可支持结论

| 实验 | 已证实 | 不能推出 |
|---|---|---|
| FAST_COMMIT 预览 | 从原 cell 40/41 抽取分类逻辑，对官方 2,699 train 行拟合并预测 3 个可见 test；Parquet 列、ID 顺序/唯一性、标签集通过。产物 SHA-256 `e060bab6fd9a6d18f29b1c3a9ae2ed49434f2efce8297a5e11d28901e7dfed98` | 3 行没有标签；不是完整主栈、GLM 推理或排行榜分数；该回退与 N01/N03 相同 |
| LR54 vs LR115 原诊断 | 2,699 行、150 个 prompt，五折 GroupKFold，训练/验证 prompt overlap=0。18 类 balanced accuracy `0.19972→0.23193`；GLM vs non-GLM balanced accuracy `0.66729→0.75666` | 仅是 PB115 的 LR 校准头；上游特征模型谱系未完全重验；不是完整系统增益 |
| 五组 prompt 分组敏感性 | 五个不同 GroupKFold seed 下，LR115 的 balanced accuracy、macro-F1、GLM binary BA 都比 LR54 高（5/5 同向）；类别并非齐涨，GPT-5.6 Sol 五组均下降 | 这是同一份训练集的不同折分，不是独立样本或置信区间；LR 配方也同步把 C 从 0.05 改成 0.025，不能单独归因于新增 61 维特征 |
| NTL666 core readout | 本机 v13 预拟合缓存满足来源记录中的格式、190,588 pool rows、22 members 与 COMPLETE 断言；在合成 4 行输入上 svc4/tfidf/distort 得到有限 4×18 log probabilities | 不是官方文本预测或主集成得分；缓存来源公开 Dataset v13，CC BY-SA 4.0，应保留来源和许可 |
| Residual | 从原 cell 抽取，在 72 条合成训练样本和 4 条合成查询上输出有限 4×18 结果；Claude/GPT/Gemini/GLM 家族 log-mass 最大误差 `2.22e-16` | 只验证质量守恒组件的合成数值行为，不证明真实预测有提升 |
| sklearn 版本对照 | 默认 sklearn 1.8.0 与精确 1.6.1 环境运行相同合成 smoke；readout 和 Residual 输出 hash 相同；1.6.1 环境没有旧 pickle 警告 | 4 行合成输入不足以证明整条真实推理数值兼容 |

完整输入与实验细节见 [本机结果](local-assessment/REPORT.md)、[LR 分组敏感性](local-assessment/LR_FEATURE_GROUP_SENSITIVITY.md)、[数据契约](local-assessment/input_contract.json) 和对应 OOF/manifest/log 文件。

另一个已发现的代码坑：cell 15 外层 `if not FAST_COMMIT` 内部又写 `if FAST_COMMIT`，所以这块诊断在整本 Notebook 中对任意布尔值都不会执行。已有本机 LR 诊断是从原 cell 主体抽取运行，并保留特征、缩放、LR、GroupKFold 和评分正文；报告必须继续标注它不是整本 Notebook 原样执行。

## 部署副本与 rehearsal 包审计

### `deploy/` 与 `deploy-compat/`

- `deploy/` Notebook 与原始 Notebook SHA 完全相同；该目录仅准备私有 metadata，不是已执行复现。
- `deploy-compat/` Notebook SHA 为 `09578d59400400ba866f8f6b9b9b07118705b460b3082f748b4502daf5dac5b2`，相对原 Notebook 改了源码 cell `[9, 12, 13, 14, 30, 36]`：将 3 个不可访问的 `jamesliebel` GLM 分片镜像映射到 `jinghengwu` 分片 Dataset，并令递归文件查找优先使用这些根路径。分段名字和大小符合源码断言，但内容 hash/版本等价没有验证。
- Metadata 当前声明 27 个 Dataset、10 个上游 Kernel、9 个 Model、NvidiaTeslaT4、离线运行。来源名存在不等于 Kaggle 本次运行的附件实际挂载与内部所需文件都正确。

### `deploy-rehearsal/`

- 它从 compat 副本构建，只修改 cell 8；程序确定性抽取 200 条官方 train 文本，把 `id,text` 写成临时 `test.csv`，保留 full train 供模型拟合。
- 200 行大于 FAST_COMMIT 的 50 行门槛，因此 `FAST_COMMIT=False`，会越过格式预览并执行 Stage1；V1 的 `max-cover=0.40` 最多允许 80 条进入 likelihood 路径。源码对 50 行以下会保留 base stack，所以 3 行可见 test 无法触发完整 V1。
- 包审计声称仅 cell 8 改动，模型权重/参数/预测逻辑未改；metadata 标成私有 slug `zhangjiaweii/ntl-r01-n05-fullpath-rehearsal-200`。此包**未推送**，也没有运行日志或输出，当前只能说“完整路径的候选输入已备好”，不能说已验收。
- Rehearsal 的 query 文本来自官方训练集，且主栈、校准器或预拟合附件可能见过这些行。即使完整跑出 200 条预测，也只能作 NO_SCORE 的路径/资源/工件验收；不能用其分数评估泛化，不能与作者 LB 比较。将其放进临时 `test.csv` 也不等同于正式比赛隐藏 rerun。

## 已确认 / 尚未验证 / 当前限制

### 已确认

- 原件、私有 metadata 副本与 compat/rehearsal 包的文件边界和 hash 已记录；原件未修改。
- 可见 3 行 FAST SVC 输出符合 schema；本机 PB115 局部头和合成 readout/Residual 部件能运行。
- N05 的完整预测链要求 GPU、多个缺失 adapter/native/GSQ/GLM 资产以及约 9 小时运行窗口；当前 macOS M3 Max 环境没有 PyTorch/CUDA。Windows 2080 Ti 本机情况在此项目中未连接验证。
- V12 请求有 403 证据；当前拿到的是 latest fallback，历史准确版本和 0.727/0.729 目标分数仍不确定。

### 尚未验证

- Kaggle compat/rehearsal 包尚无完整路径运行日志；任何来源清单都还没有证明实际会话的挂载快照。
- 25 个 GGUF 分片、`ntl-segrun` CUDA 13 binary/runtime 与三组替代镜像之间的内容等价、校准可复现性和实际 token likelihood 均未验证。
- Stage1 各模型的 adapter / checkpoint 版本、磁盘峰值、内存峰值、阶段耗时以及 T4 上能否在 7+1.8 小时内跑完都未实测。
- 没有端到端生成有标签 heldout OOF；因此没有 N05 综合 balanced accuracy、与 base stack 的配对差值或可信不确定性区间。
- 正式 Kaggle submission/Public LB 未提交；作者历史记录仍是 Notebook 内嵌声明。

### 本机硬性限制

本机为 Apple M3 Max / 36 GB，当前 N05 虚拟环境无 PyTorch、Transformers、safetensors，也没有 NVIDIA CUDA；本机缺少 open pool、matched-clean、native Q8、GSQ base/assets、各 L24 folds 和 GLM 25 个分片。官方 train/test schema 与 hash 已在 input contract 中记录，test 只有 3 行且无标签。不要把 N09 的 LoRA/pool 或 hash 未对齐的本地 Qwen trunk替代 N05 附件。

## 后续复现顺序与验收门

1. **来源固定：** 为公开 GLM 替代 Dataset、binary/runtime、PB115、模型和 adapter 记录 Kaggle version、许可证、关键文件大小/hash；优先确认三个替代 GGUF 的分段 manifest 与 `ntl-segrun` SHA。发现来源不可用、文件不符或 private/403 时，按项目规则记录并跳过，不拿 latest 冒充 V12。
2. **先小后全，先路径后算分：** 对 compat 包做本机静态路径对齐；在 Kaggle私有 kernel 先验证来源与模型清单、PB115/cache 解包、`ntl-segrun` SHA、Flash 单段 GPU smoke。这里只是启动门，不能记为完整复现。
3. **完整 NO_SCORE rehearse：** 使用现有 200 行 rehearsal 副本，保存每阶段日志、设备、磁盘/内存高水位、Stage1 logits、V1 `report.json`、stack/V1/final Parquet、ID/标签校验及源 hash。必须确认 V1 实际处理至少一行且 `status=applied`；否则记录 fallback/覆盖数，不能称 GLM 阶段已复现。若预计 9 小时超限或分片内容/设备失败，先停止并定位，避免盲目重跑。
4. **可信评分：** 另建不与 train/附件训练数据重叠的按 `prompt_id` heldout 方案，或具备 fold-specific 的所有 learned components 后，才计算 OOF。当前 NTL666 cache provenance 含官方训练数据，因此不能把其对同一批 train row 的输出直接当 OOF。对每个折需要确认训练文本、预拟合缓存、encoder/adapter、PB115/GLM 特征均不含验证文本/标签；按同一折进行 N05 对 base stack 的 paired metrics，再报告类召回、balanced accuracy、log loss/校准和资源成本。
5. **发布门：** 只在完整运行产物可复跑、ID/行序/schema 全通过、原逻辑/hash 边界清楚、OOF 泄漏审计通过后，再决定是否需要 Kaggle competition scoring。作者 0.730 是背景对照，不是本机验收门槛。

### 固定正则强度的特征消融

原 LR54/LR115 对比同时改变特征数与 `C` 值。新增的成对 OOF 固定 `C=0.025` 或 `C=0.05`，在相同的五组 prompt 分折下比较 54 与 115 维特征：两种 C 下，LR115 的 balanced accuracy、macro-F1、log loss 和 GLM 二分类 balanced accuracy 都在 5/5 seeds 同向改善。固定 C 消除了原比较直接改变 C 的混杂，但扩维也改变 L2 正则化的有效几何；准确结论是现有预计算特征上的 LR115 读出有稳定预测增益，不是 61 个特征的独立因果效应，也不是完整 N05 无泄漏 OOF。方法、指标和复跑产物见 [固定 C 特征消融](local-assessment/FIXED_C_FEATURE_ABLATION.md)。

复跑入口与结果文件索引见 [N05 README](README.md)、[本机评估脚本目录](local-assessment/)；本报告结论仅针对当前 latest fallback 与当前已有资产。
