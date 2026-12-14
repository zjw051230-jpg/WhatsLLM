# Name That LLM 本地复现计划

## 当前任务 NTL-R01

按用户提供的 NTL-R01 目标，准备并逐项复现 10 份 Kaggle Notebook（N01–N09 为 NTL-R01 原定目标，N10 为 Dual-SVC），保留原 Notebook、模型和预测逻辑。优先并行推进能启动的任务；明确遇到 403 私有附件或历史版本不可取时记录证据并转向下一个可做项目。用户要求本地与 Kaggle 并行验证，因此每个候选通过全路径、依赖和输出预检后，绑定固定 kernel 版本发起 Code Competition 评分；本地验证、预览/rehearsal、作者声称分数和 Kaggle 官方分数分开记录。隐藏测试评分不能替代本地复现证据，训练集 rehearsal 不提交评分。

运行记录、依赖清单和当前障碍见 [NTL-R01 记录](runs/NTL-R01/06_BLOCKERS.md)。先前 10 份本地复现计划保留作历史参考。

统一的独立评分来源、已有 OOF 证据和各类结果的判定边界见 [评分证据地图](runs/NTL-R01/VALIDATION_EVIDENCE_MAP.md)。全路径 rehearsal 的状态只能证明工程链路，不计作分数。

N01–N10 哪些已触碰官方训练标签、哪些已有组件级分组 OOF，以及完整评分还缺什么，见[数据接触与 OOF 矩阵](runs/NTL-R01/DATA_TOUCH_AND_OOF_MATRIX.md)。

已下载的外部 18 类/Claude 生成集也按 split、许可证、train/pool 文本重合及目标 Notebook 附件谱系做了审计：[外部验证集审计](runs/NTL-R01/EXTERNAL_EVALUATION_AUDIT.md)。目前没有可安全充当全方案独立测试的本地外部集。

## 下载限制（2026-12-06）

- 不下载任何单个大于 50 GB 的文件，也不启动合计超过 50 GB 的下载批次。
- 不下载 GLM 模型权重，包括 GLM-5.3/Flash GGUF 分片；即使拆成小于 50 GB 的文件也不下载。
- 本机只读核查：项目 `downloads/` 共 0.09 GiB，`reproduction/data/` 共 35.05 GiB，项目、用户 Downloads 与 Hugging Face cache 均未发现 `.gguf` 或单文件超过 50 GiB。没有下载 GLM 权重；现存的 `glm53_features.csv`（0.620 MiB）和 `glm.npz`（3,881 bytes）是小型特征/缓存文件，不是模型权重。

### 当前执行状态（最新：2026-12-07 CST）

- **设备与下载约束：只用 Apple M3 Max / MPS；不再使用 Kaggle 或 Windows GPU，不下载 GLM 权重，也不启动超过 50 GB 的下载。** 以下 2026-12-06 Kaggle 记录仅作历史。
- N09 的公开 test 完整推理已在 MPS 上通过；它只有 3 条无标签样本，不能给分。N09 的 SVC prompt-group 五折 OOF 仍有效：accuracy `0.43646`。
- 8B fold 0 的 240 次更新曾从最终 Stage 2 adapter/head 初始化，已隔离为无效，`0.77037` 绝不作为 OOF 分数。后续又发现 Stage A 重建漏掉 Qwen 最终 norm，原推理明确将 `model.norm` 设为 `Identity`。现已修正 Stage A / Stage 2 fold 路径，并加入 MPS 表示契约核验；更正后的随机初始化 smoke 与断点续训通过，前 2 个选取层 max delta 为 0、Identity 与原推理输出完全对齐。详见 [实现偏差记录](runs/NTL-R01/N09/local/stage2-mps/INVALID_STAGE_A_RUN.md) 和 [Stage A 实验卡](runs/NTL-R01/N09/local/stage2-mps/EXPERIMENT_CARD_STAGE_A.md)。
- 2026-12-07 02:59 CST：按用户要求停止所有训练。没有训练进程遗留。N09 全量 8B Stage A 最后写出的进度为 update 30/2,071（loss 5.3568、grad norm 44.6012、MPS 分配 10.28 GiB、GradScaler 未跳步）；当前唯一可恢复的持久 checkpoint 是 full-pool smoke 的 update 1，30 步状态没有持久化，不能当作 Stage A 完成或有效权重。完整 pool 为 34,940 行、2,252 prompt 组，Identity final norm smoke 通过。无 Kaggle、Windows GPU、GLM 权重或超过 50 GB 下载。运行、停止原因和报告已记入 `N09/local/stage2-mps/stage-a-full-pool-8b-mps-r01-20261207/` 与 [N09 本机状态报告](runs/NTL-R01/N09/local/STATUS_REPORT_2026-12-07.md)。原始 Notebook 与官方数据保持只读。

#### 历史记录（2026-12-06；不覆盖上方的新约束）

- N02/N03 Kaggle T4 v1（07:59 CST 状态）：均为 `COMPLETE`，当时累计 GPU 用量 `0.12/30h`。两份输出已下载；N03 三行 char-SVC 预览、N02 三行 `gpt-5.5` 占位均通过格式与本机值核验。N02 另有一个 Flash `[0,8)` 分段的双 T4 GPU smoke（加载 103.7 秒、计算 3.1 秒）和 PB115/Stage3 合成 smoke，但没有跑完整 25 段推理。完整方案仍未获得 Kaggle 分数。
- 关于看到的“2×T4、34 秒”：本次公开 3 行 Notebook 运行的证据说明短时长对应预览/Smoke，而非完整评分。N03 Kaggle 日志事件到 37.54 秒，走可见 FAST_COMMIT SVC；N02 日志到 407.97 秒，走 FAST_COMMIT，运行一个 Flash 层段 GPU smoke 和合成阶段 smoke，最终仍输出占位标签。Kaggle 官方说明 Code Competition 会另行私下以隐藏数据端到端重跑 notebook，再校验/评分；普通 Notebook 文档列出可用 2 张 T4、Save & Run All 最长 12 小时。两次普通 kernel 完成状态都不等于隐藏评分路径完成。参见 [Kaggle Code Competition 调试说明](https://www.kaggle.com/code-competition-debugging)、[Notebook 硬件与运行说明](https://www.kaggle.com/docs/notebooks)、[N02 Kaggle 验收](runs/NTL-R01/N02/kaggle-v1/VALIDATION.md) 与 [N03 Kaggle 验收](runs/NTL-R01/N03/kaggle-v1/VALIDATION.md)。
- N02 已在本机跑通 PB115 synthetic-likelihood 校准头、Residual、原 NTL666 `core_votes`（官方 3 行 test，非评分）、QwenTrio 数据选择/去重，以及替代特征 TF-IDF 诊断；TF-IDF 的分组五折 balanced accuracy 为普通 `0.4844`、prompt-centering `0.4500`，锁定 panel 上 `0.3519`。这个专家原本使用 Qwen3-8B q8v5 hidden states，TF-IDF 结果不能算 N02 分数。预拟合 cache provenance 显示读者用过官方 train，故不能在官方 train 上评估。Kaggle v1 已完成：最终 3 条占位标签与本机逐行一致；单 Flash 段双 T4 smoke 与 synthetic PB115/Stage3 通过，但完整推理仍 INCONCLUSIVE。详见 `runs/NTL-R01/N02/kaggle-v1/VALIDATION.md` 与本机组件报告。
- N09 已在 M3 Max MPS 跑通两支 LoRA + SVC 完整融合路径，对 3 条公开无标签样例重复运行一致；SVC 成员 prompt 五折 OOF accuracy 为 0.43646。base 模型所需 10 个 shard、checkpoint/pool 11 个文件的名称和大小与 Kaggle 当前清单匹配，但远端清单不提供内容 hash，且 checkpoint dataset 版本未锁定。完整集成可信 OOF 仍需 fold 专用 LoRA 权重或无泄漏 fold 重训；见 [N09 目录](runs/NTL-R01/N09/local/)。
- N05 的原 FAST_COMMIT 最终 cell40–41 简化 char-SVC 预览在本机 CPU 跑通，3 行输出通过原 ID/顺序/标签检查；cell15 LR54/LR115 原始五折诊断 balanced accuracy 为 `0.1997/0.2319`。新增 5 组 shuffled prompt-group split 中，LR115 相较 LR54 的 balanced accuracy、macro-F1、GLM 二分类 balanced accuracy 均 5/5 同向改善；这仍只是局部读出头结果，不是 N05 完整集成评分。见 [N05 本机报告](runs/NTL-R01/N05/local-assessment/REPORT.md) 与 [分组切分敏感性](runs/NTL-R01/N05/local-assessment/LR_FEATURE_GROUP_SENSITIVITY.md)。N06 仅完成输入契约与资产核验，无完整模型预测；见各自 `local-assessment/REPORT.md`。
- N03 的 cell31–32 简化 char-SVC 预览、原 NTL666 `core_votes` 和 cell26 PB115 头的合成 likelihood smoke 均在本机跑通；共享 NTL666 输出与 N02 逐元素一致。Stage2 内嵌载荷已安全解包并静态审阅，发现实际使用 cell26 覆盖后的脚本；PB115 头为 LR(C=.025)+3-seed LightGBM，三家族边缘从 18 类概率导出，FAST_COMMIT 的 Stage2 smoke 分支不可达。Kaggle v1 已完成并通过 3 行可见预览验收，远端预览值与本机逐行一致；完整 GLM 推理和可信评分仍未完成。详见 `N03/kaggle-v1/VALIDATION.md` 与 `N03/local-assessment/REPORT.md`。
- N01 cell34、N03 cell31、N05 cell40 的 FAST_COMMIT SVC 源码 SHA 完全相同；三者公开 3 行预测的 `id/model` 也逐行相同。多个 notebook 的同样预览产物应视为一个共享回退基线，而非独立方案复现；N01 的 Parquet 文件字节 hash 不同，但行值相同。
- N01/N04 的 latest 源码流水线审计和最小组件运行已完成：N01 原 cell34 CPU char-SVC 在官方 2,699 行训练集上拟合并对 3 行公开样例预测，格式检查通过；N04 原 54 特征 `member_logp` 在训练特征上生成有限 2699×18 in-sample 输出。二者完整路径均仍 INCONCLUSIVE；快速路径不能验证 reader/GLM，且受限的历史 V22/V52 分别不可得。没有推送到 Kaggle；报告在各自 `PIPELINE-AUDIT.md` 与 `LOCAL-REMOTE-READINESS.md`。
- 早期远端状态 sweep（已由后续查询更新）：N01/N04 当时未推送；N02/N03 后续已完成 v1 预览；此前对 N07/N08/N10 用错 owner 的查询无法判定状态。N06 有过 push 无 run ID 记录。当前 N07/N08/N10 状态见本节最新时间戳及矩阵。
- N03 FAST_COMMIT char-SVC 三随机种子五折诊断：按行 OOF accuracy `0.1665±0.0022`，按 `prompt_id` 分组 `0.2988±0.0034`。本数据 grouped 更高，说明两种划分是不同泛化任务。Stage2 PB115 原 115 维 LR+3-seed LGB 头另做三随机种子 prompt-group OOF：18类 blend accuracy `0.2447±0.0052`；合并 GLM binary AUC `0.9122`，0.5 threshold recall `0.551`；三分类 balanced accuracy `0.695`，高 accuracy `0.937` 被多数类主导。源码未训练其计算出的 `y3` 三类头。另发现 Stage3 typo/sibling 硬标签与概率可能不一致、GLM guard 覆盖不完整等风险；审阅见 `N03/POSTPROCESSING-AUDIT.md`。两组指标都只是组件结果，不是完整 N03 分数。
- N03 原始 52 特征 Residual 已在 sklearn 1.6.1 下对 FAST_COMMIT SVC 做配对 prompt-group OOF 消融：三个 split 与已有基线逐行一致；accuracy `0.2988→0.3173`、macro-F1 `0.2885→0.3045`，18 类中 13 类 F1 上升，但两类 GLM recall 各下降约 2.7–2.9 个百分点；家族 log-mass 误差仅 `4.44e-16`。只说明该组件能改善弱 SVC 的一部分类内区分，不能替代完整 N03 / GLM logits 的验证。另保留 sklearn 1.8.0 独立运行，因折分不同不做跨版本增益比较。详见 `N03/local-assessment/REPORT.md` 和版本化 metrics/OOF 文件。
- N03 Stage 3 的 3 个合成逻辑检查复现了静态风险：复合标点无可行交集时 fallback 仍可能违反弯引号规则；“All-GLM-Out” guard 未阻止非 GLM→GLM；sibling 硬标签可能与后续概率 argmax 不一致。脚本和结果保存在 `N03/local-assessment/stage3_synthetic_smoke.*`；它们证明源代码控制流边界，不代表真实 test 发生率或分数影响。
- 在相同 prompt-group split 下，简化 char-SVC standalone accuracy `0.2988` 高于 PB115 的 18 类头 `0.2447`；但 PB115 主要作为 GLM 似然证据与 S10 prior 混合，且 GLM-vs-other AUC `0.9122`，不能用 standalone argmax 判断它对完整集成的价值。
- N01/N04 历史版本/附件存在 403；N07/N08/N10 所需 GLM 分段权重在本机未缓存，且依赖 CUDA 13 `ntl-segrun`。N08/N10 的 sibling residual 组件已用合成数据通过 CPU 数值 smoke，N07 只有静态核验；这些都不替代完整推理。报告分别在各自 `LOCAL_FEASIBILITY.md`，FAST_COMMIT 预览不能算完整预测。
- 2026-12-06 07:47 CST：N02/N03 仍为 `QUEUED`；日志正文与输出列表为空，GPU/TPU 用量分别为 0.00/30h、0.00/20h。按 `lastRunTime` 估算已排队约 3.5–4 小时（平台没有返回独立 queued_at，故只是近似值）。未取消或重推远端任务。
- 2026-12-06 07:53 CST：N02 已转 `RUNNING`、N03 仍 `QUEUED`；GPU 用量 `0.04/30h`，两份日志/输出查询当时仍为空。没有改动远端任务。
- 2026-12-06 07:54 CST：N02 与 N03 均已转 `RUNNING`；GPU 用量 `0.07/30h`，日志和输出列表仍为空。没有改动远端任务。
- 2026-12-06 07:55 CST：N03 转 `COMPLETE`，日志显示挂载预检通过并输出 3 行 FAST_COMMIT proof；Kaggle 预览 artifact 已下载，ID/schema/标签/proof 与本机值核验通过。N02 仍运行中。
- 2026-12-06 07:59 CST：N02 转 `COMPLETE`，下载的日志/commit_diag 证明 FAST_COMMIT 与单段双 T4 GPU smoke；提交为 3 条 `gpt-5.5` 占位，和本机占位表逐行相同。N03 保持 `COMPLETE`。GPU 总用量 `0.12/30h`，远端未修改。
- 2026-12-06 08:14 CST：开始 N07/N08/N10 Kaggle v1。本人账号 slug 查询确认 N07 `ERROR`、N08 `RUNNING`、N10 `QUEUED`；早先用错 owner 的权限错误已由正确 slug 查询纠正。N07 在首个输入预检单元因 33 个输入根/101 个路径有 82 项找不到而失败，约 9 秒时尚未加载模型或使用 GPU。N08 的兼容检查支持平铺和 namespaced 挂载，运行日志暂时为空；N10 日志暂时为空且仍排队。N07 不自动重推，先做路径映射审计；N08/N10 独立监控继续。状态与证据见各自 `kaggle-v1/` 和 [当前阻塞记录](runs/NTL-R01/06_BLOCKERS.md)。
- 2026-12-06 08:20 CST：N08 已 `COMPLETE` 并下载输出。其 35 个来源、9 个模型均通过预检；跑了三条公开文本的预拟合读出 smoke 和一个 Flash `[0,8)` 双 CUDA 分片 smoke，后者加载 177 秒、计算 3.3 秒。FAST_COMMIT 仍生成 3 行固定 `gpt-5.5` 占位，逐行和本机从原分支生成的占位一致；无完整 N08 推理、PB115/Stage3 运行或有标签评分。N10 继续排队；N07 不重试，先做本机路径映射审计。详见 `runs/NTL-R01/N08/kaggle-v1/VALIDATION.md`。
- 2026-12-06 08:26 CST：N07 本机路径映射审计完成：82 个缺失路径全部归入 11 个 metadata Dataset slug；N07 的 23 个 Dataset、9 个 Kernel、6 个 Model 来源都包含在 N08 metadata 内，N08 实际运行预检为 35 个来源缺失 0、9 个模型缺失 0。路径层级错配的判断进一步增强，但 82 个确切文件尚未逐项核验；N07 仍保持 ERROR，不重推。N10 仍为 QUEUED，N08 为 COMPLETE。当前矩阵与证据在 [阻塞记录](runs/NTL-R01/06_BLOCKERS.md) 及各 notebook 的 `kaggle-v1/`。

- 2026-12-06 08:42 CST：N07 `ERROR`、N08 `COMPLETE`、N10 `QUEUED`（只读刷新）。N10 无新日志/输出，也未重推。其 PB115 原头已完成 3×5 prompt-group OOF，并与 N03 用完全相同折分比较：18 类 accuracy 0.2452 对 0.2447（+0.0005），macro-F1 略低，GLM-vs-other AUC 略高；这只验证局部分类头，不能代表完整 N10。无 Stage 1 logits、测试似然、Stage 3 或完整评分。见 runs/NTL-R01/N10/local-assessment/REPORT.md。

以已下载的公开 Notebook 为起点，跑通数据、预测和校验，用有标签的留出样本解释结果。计划和成果均存放在本地项目目录。

此前的 [10 份 Kaggle Notebook 本地复现计划](FULL_REPRODUCTION_PLAN.md) 及以下首轮基线与重跑记录保留作为历史资料。

## 首轮复现

1. 使用 Jerry Thomas 仓库的 `04_v1_control.ipynb`（提交 `bb91a8da7feb42792020bfcc4e6dcc204ad0a762`）。它已包含三路 n-gram、题目中心化、组内分配和预测文件输出。
2. 使用 Kaggle 正式下载的公开数据。首轮使用 2,699 条官方训练文本，不挂载外部语料。按 `prompt_id` 做五折，每折只用训练部分拟合，验证分组只从当前留出折的文本推断。
3. 保存全部留出预测、分折分数、18 类召回率、混淆矩阵和运行日志。另用官方无标签样例验证 Parquet 的 ID、标签和格式。
4. 根据主要误判和资源开销决定是否迁移更重的 Notebook。若使用见过整份官方训练集的权重，需要独立有标签文本或与折表匹配的留出预测才能评估分数。

## 运行方式

首轮由 Mac M3 Max（36 GB）单机跑完。用户报告另有 Windows RTX 2080 Ti（22 GB）可协同运行；22 GB 改装版确实存在，但标准版参考规格为 11 GB。当前会话没有连接该主机，因此实际显存、驱动、CUDA/WSL 和 `ntl-segrun` 尚未验证；后续以这台机器的 `nvidia-smi` 为准。[22 GB 改装资料](https://www.tomshardware.com/news/nvidia-geforce-rtx-2080-ti-22gb-mod)。若加入 CUDA 阶段，可在 Windows 单机完成，或让 Mac 准备输入与评分、Windows 生成特征，通过数据版本、ID、折号和类别顺序交接。

标称 0.730 的 Areebbb 下载件含写死的双卡步骤，完整 GLM 路径涉及约 396 GB 权重分片。若后续选这一目标，先确认兼容性、实际可用显存、磁盘和预算。首轮结果对应 v1 control。

## 重跑

在项目根目录运行。官方数据已保存到本地 `reproduction/data/official`。

```sh
uv venv --python 3.12 reproduction/.venv
uv pip install --python reproduction/.venv/bin/python -r reproduction/requirements.txt
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  reproduction/.venv/bin/python reproduction/run_notebook.py \
  --notebook downloads/name-that-llm-recommended-resources/github/jerrythomas-name-that-llm/notebooks/04_v1_control.ipynb \
  --data reproduction/data/official \
  --run reproduction/runs/v1-rerun
```

Windows 使用虚拟环境下的 `Scripts/python.exe`。运行器沿用原 Notebook 的模型逻辑，并在内存中调整验证设置、补充结果导出。

首轮已经通过本地验证。[首轮报告](runs/v1-local/REPORT.md)

后续已复现 PB115 特征的五折诊断，结果和未核实项记录在 [PB115 报告](runs/pb115/REPORT.md)。完整 GLM 特征生成路径仍待复现。
- 2026-12-06 08:46 CST：补做 N10 PB115 同折 SVC 增量分析。N10 去掉 SVC 并归一化后的 LR/LGB 权重与 N03 完全相同（.55/.45）；数据与特征 hash、软件版本、训练参数和三组 prompt 折分一致。三组中 log loss/AUC 均改善，accuracy 两升一降、macro-F1 三次均下降；更像小幅概率排序增益，不能说明完整 N10 精度提升。Kaggle 状态最后一次只读查询仍为 N07 `ERROR`、N08 `COMPLETE`、N10 `QUEUED`（09:30 CST）。详见 runs/NTL-R01/N10/local-assessment/REPORT.md。
- 2026-12-06 08:54 CST：对已保存的 N03/N10 OOF 概率按 150 个 `prompt_id` 做 2,000 次配对 cluster bootstrap。accuracy CI [−0.00222,+0.00321] 与 macro-F1 CI [−0.00390,+0.00143] 跨 0；log-loss CI [−0.01550,−0.01122]、GLM AUC CI [+0.00058,+0.00212] 不跨 0。只适用于已保存的三组 OOF 预测，不含重新训练和 split 不确定性。详见 N10/local-assessment/REPORT.md 与 `pb115_n10_svc_prompt_bootstrap.json`。

- 2026-12-06 09:37 CST：N07 路径根因审计补齐：失败日志 82 个缺失路径均在 11 个已声明 Dataset 的当前清单中（32 个精确文件、50 个目录前缀）；将 flat 根改为 namespaced 挂载后，cell 8/13/53/54/59 反向还原与原码逐字节一致。证明修复范围仅是挂载路径，尚未证明历史挂载快照或完整推理。N08 完整路径审计确认 `V1_REHEARSAL_N=200` 可绕过 50 行门槛和 30% 覆盖上限，运行 Stage1/2/3；样本来自官方训练集，只能做运行验证，不能计分。N09 审计确认 MPS 已执行完整三行融合预测，SVC OOF 0.43646；LoRA Stage2 用过全量训练集，可信分数需按 prompt 组折内重训。N10 Kaggle v1 09:35 仍 `QUEUED`，日志/输出为空。详见 N07 `kaggle-v1/INPUT_PATH_AUDIT.md`、N08 `FULLPATH_AUDIT.md`、N09 `local/REPRODUCTION_PATH_AUDIT.md`。

- 2026-12-06 09:40 CST：N10 在同一数据与 prompt 组下新增 split seeds 31415/27182 的 N03/N10 成对 OOF：N10−N03 accuracy 均值 +0.00185（逐 seed +0.00445、−0.00074），macro-F1 +0.00013（逐 seed +0.00230、−0.00203）；log-loss −0.01388、GLM AUC +0.00181，两个 split 均同方向改善。与原三 split 合看，SVC 对概率损失/GLM 排序较稳定，对 18 类 hard accuracy/macro-F1 不稳定。N08 `V1_REHEARSAL_N=200` 私有完整路径包已推 v1，远端 `QUEUED`；pull 回来的 cell 源码仅 cell 10 与本地有差异且设置为 200。N10 v1 仍 `QUEUED`。N07 pathfix 包已在本机审计通过，但 Kaggle 第三次推送因 `Maximum batch GPU session count of 2 reached` 被拒，未创建运行；等一个会话位释放后重推。详见 N10 sensitivity comparison、N08 rehearsal audit、N07 pathfix audit。

- 2026-12-06 09:46 CST：已为 N07、N10 构建不计分的完整路径候选：N07 200 行训练 rehearsal 同时包含路径兼容修复，stage2 最多可选 60 行；N10 200 行训练 rehearsal 最多可选 80 行。N08 200 行完整路径 rehearsal 已在 Kaggle v1 队列。N10 原兼容 v1 仍 `QUEUED`；当前两个 GPU batch session 位被 N10 与 N08 任务占满，Kaggle 拒绝第三个 N07 push（未创建运行）。当前策略是保留三份本地候选并轮询状态，不重复发起第三个任务；任一任务释放 session 后，先排 N07 combined rehearsal，再按 N10 v1 结果决定是否排 N10 rehearsal。训练 rehearsal 只验完整推理链与资源日志，不计可信分数。

- 2026-12-06 09:50 CST：等待 GPU session 释放期间又为 N02/N03 准备了私有 200 行全路径候选。N02 只在 cell3 插入 query rehearsal；N03 改 cell2 快速路径门控并将 cell6 既有 rehearsal N 设 200。两份都经源码 diff 核验，不改模型/融合参数，stage2 最多覆盖 80/200 行，足以超过 50 行门槛；两份都未推送。至此 N02/N03/N07/N08/N10 的独立 full-path rehearsal 包都已本地准备，其中 N08 已推且排队，其余四份等 Kaggle 两批 GPU session 释放后安排。完整输入的回归与速度仍待远端日志验证。

- 2026-12-06 09:50 CST：N05/N06 也准备了私有全路径候选。N05 V1 `max-cover=0.40`、`min-texts=50`，200 行足够（最多 80 行）；N06 实际 `max-cover=0.15`，200 行最多 30、会 fallback，因此原 200 行仅保留作 Stage1 draft，完整候选已调至 400 行（最多 60 行）。N05/N06 都未推送；N06 400 行包和 N05 200 行包的生成脚本/hash 均在各自 local-assessment。当前 N10/N08 仍排队，第三 GPU batch session push 被平台拒绝。


当前可运行全路径候选、Stage2 覆盖门槛和等待状态集中在 [FULLPATH_REHEARSAL_QUEUE.csv](runs/NTL-R01/FULLPATH_REHEARSAL_QUEUE.csv)。

- 2026-12-06 09:56 CST：N10 compat v1 与 N08 full-path rehearsal v1 两次只读查询仍均为 `QUEUED`，两份日志和输出均为空。Kaggle 拒绝第三个 GPU batch push（`Maximum batch GPU session count of 2 reached`）；候选包仍留在本地，未发起重复推送。当前完整路径候选清单见 `runs/NTL-R01/FULLPATH_REHEARSAL_QUEUE.csv`。

- 2026-12-06 10:06 CST：只读刷新 N10 compat v1、N08 full-path rehearsal v1 仍为 `QUEUED`；N07 compat v1 `ERROR`；N02/N03/N08 preview v1 `COMPLETE`。两份排队任务日志/输出没有新证据，batch GPU 名额仍满；没有重推、取消或修改远端任务。
- 2026-12-06 10:07 CST：为 N09 下载同一作者的 `two-stage-lora-part-two` 作为独立后续版本资料（SHA 在 `N09/REPRODUCTION_PREPARATION.md`），确认它不是 N09 的训练脚本或目标版本，不将其 0.620/0.642 作者自报分数混入 N09。按其后续版本描述的 TF-IDF cosine 方法审计 N09 `pool_v1`：132/34,940 pool 文本与某条官方 train 答案最高相似度 ≥0.3，19 条 ≥0.5；这只提示内容相似候选，不能证明 prompt 重叠或标签泄漏。脚本/数值见 `N09/local/audit_pool_similarity.py` 和 outputs。N09 原始 Kaggle 部署副本与原始 Notebook 完全一致，但尚未推送；N10/N08 仍排队，故优先本机准备并继续只读监控。
- 2026-12-06 10:12 CST：N09 本机 Qwen3-14B tokenizer 为 `<|endoftext|>` / ID `151643`，旧版 checkpoint meta 没保存 EOS ID；Kaggle 14B tokenizer 暂未能从 model-file listing API 核验（该只读接口返回 404）。已准备私有 EOS 诊断副本，只增加 cell 5 一行日志，源码 diff 审计证明预测逻辑未变；SHA 与运行顺序写入 `N09/REPRODUCTION_PREPARATION.md`。N08/N10 两个任务在 10:12 的状态刷新仍是 `QUEUED`，诊断副本未推送。
- 2026-12-06 10:27 CST：N09 对 pool-v1 近似文本过滤做配对五折 SVC OOF。按官方 train 文本相似度 ≥0.3 过滤 132 条 pool 后，accuracy 差 −0.00111，macro-F1 差 −0.00117；按 150 个 prompt 的 2,000 次 bootstrap 区间都跨 0，未见稳定影响。该结果只针对 SVC 固定 OOF 预测，不判定 prompt 重叠，也不代表完整 N09 集成。报告和产物见 `N09/local/SVC_OOF.md` 与输出 JSON。N08/N10 10:27 仍 `QUEUED`。
- 2026-12-06 10:28 CST：补充 N09 过滤前后误差流：110/2,699 行预测类别改变，20 条错转对、23 条对转错、正确数净 −3；最大 Gemini 混淆仅减 1，GLM 主混淆加 3。仅描述固定 OOF 的变动，不作逐类效果推断。见 `N09/local/outputs/svc_oof_pool_filter_error_analysis.json`。
- 2026-12-06 10:30 CST：尝试获取 N09 引用的 LightningV08 LoRA24 五折训练 Notebook，Kaggle 拉取返回 403，按无法获取先跳过；本地已有 Lucas Boesen 的 8B 单阶段五折脚本可参考，但不等同 N09 的 pool-only Stage A + 8B/14B Stage B。记录见 `N09/REPRODUCTION_PREPARATION.md`。N08/N10 队列仍无状态变化。

- 2026-12-06 10:43 CST：N10 `zhangjiaweii/ntl-r01-n10-compat` v1 已 `COMPLETE`。公开 Parquet 为 3 行固定 `gpt-5.5`，与 N02/N08 快速占位 Parquet 的行值和 SHA 完全相同；不能算 N10 预测。一个 Flash `[0,8)` 段 GPU smoke 和 PB115 合成端到端 smoke 通过。日志中的 Stage 3 marker 只对应基础 Residual/fable_return helper 检查，后续源码审计还发现 guard、复合标点与概率/硬标签边界；完整 GLM 25 段和 ensemble 未运行。完整复现 `INCONCLUSIVE`，见 [N10 Kaggle v1 验收](runs/NTL-R01/N10/kaggle-v1/VALIDATION.md) 和 [Stage 3 审计](runs/NTL-R01/N10/POSTPROCESSING-AUDIT.md)。随后使用释放的 batch slot 推送 N07 full-path 200 行私有候选 v1，SHA `7742796e8e9cddef6de5f05727fac15d2157f00deeea6ac65f93958d885aba62`，当前 `QUEUED`；与 N08 rehearsal 一起占用两个已提交 GPU batch 任务位。N07 结果 NO_SCORE，先等待日志/终态，再启动下一个 rehearsal。
- 2026-12-06 10:47 CST：N07 `/1` 私有源码回拉请求返回 `GetKernel` 403；按边界停止重试，push 已成功且本机候选 hash 留存。只读状态刷新时 N07、N08 两个 rehearsal 均仍 `QUEUED`，对应日志查询为空。
- 2026-12-06 11:07 CST：N07 与 N08 rehearsal 再次只读刷新仍 `QUEUED`，两份 logs 均为空；N08 自 09:40 入队约 87 分钟，N07 自 10:43 入队约 24 分钟。暂无阶段运行或失败证据，未取消或重推。
- 2026-12-06 11:10 CST：对 N02/N03/N05/N06/N07/N08/N10 七个 rehearsal 候选复核 Notebook SHA、Private/GPU metadata 与 V1 最低 50 行门槛，全部通过。N06 只能用 400 行候选（200 行版只有 30 行容量）；N05 只能称为 latest fallback（历史 V12 403）。清单和后续顺序见 [rehearsal 就绪核对](runs/NTL-R01/FULLPATH_REHEARSAL_READINESS.md)。
- 2026-12-06 11:15 CST：尝试对 N07/N08 使用 `kaggle kernels logs -f` 跟随实时日志，两次请求均返回 `500 Internal Server Error`；普通 `status` 仍可用且两者继续 `QUEUED`。停止调用日志流接口，改为定时状态与普通日志快照查询。
- 2026-12-06 11:22 CST：只读刷新 N07/N08 仍 `QUEUED`、普通 logs 仍为空。N08 入队约 102 分钟，N07 约 39 分钟；没有模型阶段或 GPU 执行证据，也没有对现有任务做变更。
- 2026-12-06 11:40 CST：N08 rehearsal 已排队约 120 分钟，N07 约 57 分钟；两者仍 `QUEUED`、普通 logs 为空。保持原 kernel；候选包就绪核对和 N05 本地分组敏感性结果已推送，继续监控。
- 2026-12-06 11:54 CST：N08 full-path rehearsal 首次确认 `RUNNING`，N07 仍 `QUEUED`。普通 N08 logs 目前为空，尚无挂载预检、Stage 1/GLM/V1 行数或输出事件；保持轮询，不预判阶段结果。
- 2026-12-06 11:58 CST：补充 N05 LR54/LR115 五组 OOF 的 18 类逐类召回敏感性：Gemini 3.1 Pro Preview、Claude Opus 5、GLM-5.3 Flash 平均增益最大（+18.0/+10.7/+8.3 个百分点）；GPT-5.6 Sol 五组均下降，Claude Fable 5 均值下降 2.15 个百分点。此结果复用同一批样本的五种分组折分，不是置信区间或完整 N05 评分。脚本、JSON 和报告均在 `N05/local-assessment/`。同时刷新 Kaggle：N08 仍 `RUNNING` 且普通日志为空；N07 仍 `QUEUED`，没有新运行阶段证据。
- 2026-12-06 12:05 CST：N01 latest fallback 的 cell 34 字符级 TF-IDF + LinearSVC 组件完成五组 `prompt_id` 分组 OOF：accuracy/balanced accuracy 均值 0.2939、macro-F1 0.2839，组间无重叠且词表只在训练折拟合。不是 N01 六读者/GLM 主系统分数，历史 V22 仍 unavailable。报告与复跑脚本/JSON 在 `N01/local-assessment/`。Kaggle 同时刷新为 N08 `RUNNING`（普通日志仍空）、N07 `QUEUED`。
- 2026-12-06 12:08 CST：N08 仍 `RUNNING`（约 14 分钟），普通日志仍无输出；目前不能确认挂载预检、模型阶段、V1 实际入选数、预测工件或 GPU 遥测。N07 仍 `QUEUED`。状态已同步到 rehearsal 队列、N08 审计和 blockers；继续等，不预判成功/失败。
- 2026-12-06 12:11 CST：N01 轻量 SVC 的 OOF 错分拆解显示前六个混淆中四个是 Gemini Flash 近邻型号互相误判，且在五次分组切分都复现；GLM 两类召回也偏低。这仅为后续 sibling-odds/似然校正提出可检验假设，并非 N08 效果证据。报告和逐类 JSON 已保存在 N01。Kaggle 刷新：N08 约 17 分钟仍 `RUNNING`，无普通日志；N07 仍 `QUEUED`。
- 2026-12-06 12:15 CST：用原始 N08 cell 52 做两组合成 Stage 3 边界审计，复现复合标点规则相互覆盖，以及后续规则将概率清零但保留被禁硬标签两种路径。真实出现频率和分数影响未知，不改原 Notebook；脚本、JSON 和边界报告在 `N08/`。Kaggle 仍是 N08 `RUNNING`（约 21 分钟、普通日志空）、N07 `QUEUED`。
- 2026-12-06 12:20 CST：Kaggle 复查仍为 N08 `RUNNING`（约 26 分钟，无普通日志）和 N07 `QUEUED`（从 10:43 起约 97 分钟）；无实际 GPU 遥测或推理阶段产物。同步更新 full-path 队列、N08 audit 与 blockers；不把 RUNNING 当成成功，不重推/取消。
- 2026-12-06 12:23 CST：源码核对发现 N08 cell 13 的 `Residual` 与 N03 cell 7 完全一致（仅末尾换行不同）。N03 已有的 1.6.1 分组 OOF 显示此组件在 char-SVC logits 上 accuracy +1.85pp、macro-F1 +1.60pp；仅作组件旁证，不外推到 N08 S10/GLM 全链。证据与复核脚本在 `N08/RESIDUAL_COMPONENT_EVIDENCE.md`。
- 2026-12-06 12:30 CST：N08 自首次观察 `RUNNING` 起约 36 分钟，普通日志仍空；N07 仍 `QUEUED`。无阶段/输出/实际 GPU 遥测，不能判断初始化或推理进度。同步状态到队列、N08 audit 与 blockers，继续保留原运行。
- 2026-12-06 12:40 CST：N08 已 `RUNNING` 约 46 分钟、普通日志为空；N07 已排队约 117 分钟。将当前标记为“进度不可观测”，不作失败推断、不重启；终态后先验收 N08，再推 N10 full-path rehearsal。
- 2026-12-06 12:50 CST：N08 已 `RUNNING` 约 56 分钟、普通日志仍空；N07 排队约 127 分钟。无终态失败信号，继续保留。终态后优先核验 N08 的 `v1/report.json`、Parquet 和阶段日志，之后释放槽位再安排 N10。
- 2026-12-06 13:00 CST：N08 仍 `RUNNING`（约 66 分钟），日志无新记录；N07 仍 `QUEUED`（约 137 分钟）。无失败/阶段/输出变化，保持任务不动；N10 candidate 等空位。
- 2026-12-06 13:10 CST：N08 仍 `RUNNING`（约 76 分钟、普通日志为空），N07 仍 `QUEUED`（约 147 分钟）。Kaggle 未提供 GPU 利用率或阶段信息；保持现有运行，待终态取得日志、报告及 Parquet。
- 2026-12-06 13:20 CST：N08 `RUNNING` 约 86 分钟且日志空；N07 `QUEUED` 约 157 分钟。没有错误或运行产物可定位，只能确认 worker 状态；保留任务继续监测。
- 2026-12-06 13:34 CST：N08 rehearsal v1 已 `COMPLETE`，用时约 5,693 秒。35 个数据/Notebook 来源、9 个模型均挂载；主推理 200 行成功，V1 对 60 行实际应用 Flash 与 GLM-5.3 likelihood（无段缩短，分别 336.67/1,000.42 秒），Stage 3 和最终 200 行输出契约通过。训练样本不计分。`comp_stack` 目标权重 0.15 的子进程因误选无权重的 Qwen3 `base_config` 目录失败，主推理将其跳过；所以记录为主流程 `PASS`、所有成员/完整模型 `INCONCLUSIVE`、总体 `PASS_WITH_KNOWN_RISK`、`NO_SCORE`。报告见 `N08/kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md`。N08 释放的 GPU 槽位转用于推送已审核的 N10 full-path rehearsal；N07 继续监控。
- 2026-12-06 13:36 CST：N10 full-path rehearsal 私有 v1 推送成功，Kaggle 已接受并首次显示 `RUNNING`；N07 仍 `QUEUED`。推送前核对候选基于已经过兼容性审计的 `deploy-compat`，仅 rehearsal cell 3 与其不同；38 个单元、private/GPU 设置和 SHA 均通过。候选只引入 200 行官方训练文本输入，不计分；不再提交第三个 GPU 任务，待 N07/N10 有终态后再排下一项。
- 2026-12-06 13:41 CST：N07 full-path rehearsal 从长期 `QUEUED` 转为 `RUNNING`；N10 full-path rehearsal 也仍 `RUNNING`。两者当前占满 Kaggle GPU batch 会话；普通 logs 查询均未返回正文，暂无阶段/输出证据。
- 2026-12-06 13:50 CST：状态刷新 N07/N10 均仍 `RUNNING`，普通 logs 仍空。对待提交的 N02/N03/N05/N06 rehearsal 再核对了包 SHA、metadata 与 Private/GPU 设置，均与审计记录相符；N02/N03/N05 使用 200 行、max-cover 0.40，N06 需要 400 行版才能达到 V1 最低 50 行。N05 仍只是 latest fallback。N08 compfix 候选通过 config-only decoy 与有权重目录选择验证；两会话位未释放前不再推送。
- 2026-12-06 14:05 CST：在推送 N08 compfix 前复核 shared checkpoint resolver，发现原函数带有显式 glob 排序规则；为了只修 config-only 误选、避免其他模型候选顺序变化，修复包现保留原排序代码，并仍只改 checkpoint resolver 与传入 B8 的环境变量。语法、decoy skip、带权重候选、B8 pin、融合参数与推理调用检查通过；新 SHA `42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`。N07/N10 仍 `RUNNING`，无新 logs，修复包仍未推送。
- 2026-12-06 14:15 CST：Kaggle 只读刷新仍为 N07、N10 `RUNNING`，普通 logs 为空。M3 Max 本机环境的 MPS/PyTorch `2.15.0` 可用、CUDA 不可用；N08 完成产物的本地验收脚本再次通过，N08 compfix 路径模拟/AST 检查再次通过，SHA 仍为 `42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`。这两项是工件与控制流核验，不是重新执行完整 N08 模型。N09 已有独立 MPS 完整融合重复运行记录，说明本机可以承担部分实际模型验证；Windows 2080 Ti 未接入当前 shell。源码阅读另确认 N10 说明写 complementary stack 权重 0.15，但实际 Stage1 命令传 `--comp_w 0.0`，主程序只在权重大于零时融合该成员，当前候选未执行 comp_stack；N10 Stage3 合成审计四类边界复跑一致。相关事实写入 N10 README/审计。两个 Kaggle 槽位仍占用，N08 compfix 与其余候选继续排队。
- 2026-12-06 14:20 CST：N07、N10 仍 `RUNNING`；logs 和 `kernels output` 均未给出阶段信息/文件。复核 N02、N03、N05、N06 400 行候选的 Notebook SHA 均与 package audit 相符，metadata 均为 Private + NvidiaTeslaT4 且未推送；N06 只排 400 行版（V1 上限 60，满足至少 50 行门槛），200 行版上限 30。N08 compfix 仍是释放槽位后的首个候选。
- 2026-12-06 14:23 CST：只读 Kaggle 配额显示 GPU `3.48/30.00h` 已用、`26.52h` 剩余；N07/N10 均 `RUNNING`。较早排队阶段曾为 `0.00h`，因此当前两个活跃任务已开始消耗账户 GPU 时长。该接口只给账户总量，不提供单 kernel 归因；普通 logs 和运行中 output 仍无正文/文件。
- 2026-12-06 14:29 CST：N07/N10 状态仍为 `RUNNING`，普通 logs 无正文；GPU 配额刷新为 `3.67/30.00h` 已用、`26.33h` 剩余。配额继续增长但没有阶段/产物遥测，暂不把运行时间解释为某一模型阶段。
- 2026-12-06 14:40 CST：N07 首次观察 `RUNNING` 后约 59 分钟，N10 约 64 分钟；两者仍在运行，普通 logs 与运行中 output 均无文件。配额 `4.04/30.00h` 已用、`25.96h` 剩余。等待期间重跑 N07 路径 dry-run（82 项清单全命中：50 个目录前缀、32 个精确文件，逆变换后源码一致）和 N10 部署路径归一化差异审计（38 个 cell，差异仅为 3 处 GLM owner/slug 路径，归一化后零差异）；N08 产物契约验收与 compfix 行为检查仍通过。
- 2026-12-06 14:51 CST：N07/N10 仍 `RUNNING`（首次观察后约 70/75 分钟），两份普通 logs 仍为空，运行中 output 最近一次查询无文件。账户 GPU 配额 `4.43/30.00h` 已用、`25.57h` 剩余；这是账户总量，不能精确分配到单 kernel。核实 Code Competition 需要从已运行 Notebook 输出发起竞赛 Submit，普通私有 kernel 完成不产生榜分。新增[评分证据地图](runs/NTL-R01/VALIDATION_EVIDENCE_MAP.md)与[数据接触/OOF 矩阵](runs/NTL-R01/DATA_TOUCH_AND_OOF_MATRIX.md)，明确 N01–N10 的组件分数和完整分数边界。
- 2026-12-06 14:55 CST：N07/N10 仍 `RUNNING`（首次观察后约 74/79 分钟），状态与 14:51 的日志证据无变化；GPU 配额 `4.53/30.00h` 已用、`25.47h` 剩余。N10 PB115 头与 N03 同折比较的结论已补入 OOF 矩阵：准确率 CI 跨 0，log loss 与 GLM 排序有小幅改善，不能外推到完整 N10。
- 2026-12-06 15:05 CST：N07/N10 仍 `RUNNING`（首次观察后约 84/89 分钟）；15:03 的普通 logs 和 output 查询仍为空，GPU 配额 `4.88/30.00h` 已用、`25.12h` 剩余。外部数据审计发现多份候选挂载公开外部集，且 N09 pool 有大面积答案重合；目前没有可安全充当 N01–N10 共用独立测试的本地外部集。详见[外部验证集审计](runs/NTL-R01/EXTERNAL_EVALUATION_AUDIT.md)。
- 2026-12-06 15:16 CST：N09 clean 外部集首轮 full inference 的 parquet/标签/输入均通过结构和 ID 对齐核验，分数已保存在 `N09/local/external-eval-clean-new/`。平衡前后概率审计副本已启动，SVC 阶段用时 78 秒，8B 权重载入完成，整条推理仍运行中。Kaggle N07/N10 仍 `RUNNING`；最近 logs 查询仍空，首次观测后的运行时长约 95/100 分钟。详见 [N09 外部推理报告](runs/NTL-R01/N09/local/external-eval-clean-new/REPORT.md)。
- 2026-12-06 15:17 CST：N09 第二轮完整 MPS 推理的 8B 分支完成、14B 模型权重载入完成，仍在运行中；将保留融合前/类别平衡后的概率，以比较该步骤是否改变准确率和各类预测计数。Kaggle N07/N10 仍 `RUNNING`（约 96/101 分钟）；15:15 logs 查询仍无正文。
- 2026-12-06 15:20 CST：N09 第二轮概率审计运行完成（180 秒），与首轮平衡后 90/90 个预测一致。未平衡 Accuracy / log loss 为 0.5444 / 1.3949；平衡后为 0.5333 / 1.3040，21 个标签翻转，概率列总质量收敛到每类 5.000 附近。五组上“log loss 改善、accuracy 略降”只作为消融观察，不能据此更改官方设置。逐行翻转表和概率文件已保存。N07/N10 最近仍 `RUNNING` 且 logs 无正文；继续等终态，不占用或取消远端任务。
- 2026-12-06 15:24 CST：进一步拆解 N09 平衡翻转：21 个变化中 7 条正确转错、6 条错转对、8 条仍错，净减少 1 条正确；首轮/复跑预测仍 90/90 一致。N07/N10 15:22 状态、logs、output 复查分别为 `RUNNING`、空、空，运行约 101/106 分钟；两个 GPU 槽仍占用。详见本地 N09 报告与 rehearsal 队列。
- 2026-12-06 15:34 CST：N09 `new2` 高风格风险敏感性完整 MPS 推理完成（196 秒）：144 行、8 组，accuracy / balanced accuracy 0.4722、macro-F1 0.4676，提示组准确率 0.2778–0.6111；该源与 train/N09 pool 的规范化精确答案重合为 0，但不得当作竞赛分数或与 clean 结果合并。N07 full-path rehearsal 已 `COMPLETE`，输出 200/200 ID 与顺序、标签契约通过，V1 实际 60/200、Flash/GLM 各 60/60，Q8V5/LL8V5 双/单卡差异为 0；仍为 `NO_SCORE`。释放的 Kaggle 槽位已用于私有推送 N08 compfix v1 `zhangjiaweii/ntl-r01-n08-compfix-rehearsal-200`，15:34 初查 `RUNNING`；N10 仍 `RUNNING`。
- 2026-12-06 15:40 CST：15:39 复查 N08 compfix 与 N10 均 `RUNNING`，普通 logs/output 均空；N10 已约 124 分钟，N08 compfix 约 6 分钟。当前没有新的远端阶段证据，等待终态后再验收；N07 的 full-path 证据与 N09 两个本机外部集结果均已推送到 GitHub。
- 2026-12-06 15:50 CST：N08 compfix 与 N10 于 15:49 查询仍 `RUNNING`，logs 为空，N10 的 output 最近 15:45 仍无文件；运行时约 15/133 分钟。N07 V1 计数变化方向及 23/60 的 member/S10 硬标签一致率已补入报告；此 rehearsal 无有效标签，仍只解释似然行为，不计 accuracy。
- 2026-12-06 16:00 CST：N08 compfix / N10 于 15:59 复查仍 `RUNNING`，logs 空；15:57 output 查询无文件，运行时约 26/144 分钟。N08 compfix 的 checkpoint 修复尚无远端权重加载日志可验证，N10 也没有阶段遥测；保持任务运行等待证据。
- 2026-12-06 16:07 CST：N08 compfix、N10 状态仍为 `RUNNING`；16:05 logs 查询无正文，output 快照目录为空，暂无阶段或产物证据。等待期间为 N09 clean 外部小样本新增 20,000 次按完整提示组重抽样与留一组敏感性分析：accuracy 的描述性 95% percentile 区间 46.7%–60.0%，留一组 accuracy 范围 51.4%–55.6%。仅五个提示组，区间不稳定，不作为官方分数置信区间；脚本和汇总在 `N09/local/external-eval-clean-new/`。详见对应报告。
- 2026-12-06 16:11 CST：N08 compfix 与 N10 于 16:11 查询仍 `RUNNING`；16:08 logs 空、16:05 output 快照为空，距首次观测约 37/155 分钟，暂无可读阶段证据。N09 高风格风险 `new2` 样本（8 组）另完成 20,000 次提示组重抽样：accuracy 区间 38.2%–54.9%，留一组范围 45.2%–50.0%；只作为该样本内敏感性，不与 clean-new 合并或解释为竞赛分数。详见 `N09/local/external-eval-new2-style-risk/REPORT.md`。本机敏感性脚本可复用到两个 run 目录，结果已保存。
- 2026-12-06 16:18 CST：通用提示组敏感性脚本分别在 N09 clean-new（5 组）与高风格风险 new2（8 组）两份结果目录复跑通过，保持 20,000 次固定 seed 输出；两份真值和输入仍只留本机。16:17 Kaggle 状态刷新 N08 compfix、N10 仍 `RUNNING`；最近 16:16 logs 为空、output 无文件。
- 2026-12-06 16:20 CST：N08 compfix 与 N10 状态仍 `RUNNING`（约 46/164 分钟）；16:16 logs、output 均为空。新增并编译检查 N08 compfix 专用验收脚本：要求 comp_stack 真正完成、产生有限 200×18 `comp_logit.npy`、不被主推理跳过，并通过 V1 与输出契约；不会给训练文本计算分数。待终态和产物返回后立即运行该门。
- 2026-12-06 16:22 CST：N08 compfix 验收脚本已在现有 MPS Python 环境通过 `--help` 检查，并修正为只对布尔门槛判 PASS；定量行数/耗时放在单独摘要。预期执行命令已写入 N08 README。16:21 两个远端 kernel 仍 `RUNNING`。
- 2026-12-06 16:25 CST：N08 compfix 与 N10 于 16:25 查询仍 `RUNNING`；16:22 logs/output 为空，暂无远端日志或产物。N08 专用验收器读取本地候选并确认 SHA 与审核记录一致，且实际命令带 `--comp_w 0.15`；远端是否成功生成并融合 comp logits 仍待工件证明。
- 2026-12-06 16:30 CST：16:30 状态查询 N08 compfix 与 N10 均仍 `RUNNING`；16:28 logs 和 output 无内容，距首次观测约 56/174 分钟。暂无阶段证据或失败信号，继续等待远端结束；两个 GPU 槽仍占用。
- 2026-12-06 16:36 CST：N08 compfix/N10 在 16:36 状态查询仍 `RUNNING`，16:33 logs/output 空，已运行约 62/180 分钟。再次梳理 N10 具体链路与执行参数：5 个 LoRA backbone、DeBERTa、Native Q8、GSQ、GLM V1；实际 `--comp_w=0.0`，不能把 complementary stack 记为已运行。细节记录在 N10 README，等待远端证据。
- 2026-12-06 16:40 CST：N08 compfix、N10 于 16:40 仍 `RUNNING`，logs 无正文、16:38 output 无文件，运行约 66/184 分钟。两个会话仍占用；N07/N08 已完成运行时只能作参考，不将 N10 的更长等待判为失败，继续等终态。
- 2026-12-06 16:50 CST：N08 compfix、N10 于 16:50 查询仍 `RUNNING`；16:50 logs 无正文、output 无文件，运行约 76/194 分钟。没有阶段证据或明确失败信号，维持运行并持续等终态。
- 2026-12-06 17:00 CST：N08 compfix 与 N10 于 17:00 仍 `RUNNING`；16:59 logs/output 无内容，运行约 86/204 分钟。两个 GPU 槽仍被占用，暂无阶段证据或终态；继续等并维持 NO_SCORE rehearsal 边界。
- 2026-12-06 17:10 CST：N08 compfix、N10 于 17:10 查询仍 `RUNNING`；17:09 logs/output 无内容，运行约 96/214 分钟。没有终态或可读阶段遥测，继续保留两个会话并等待。
- 2026-12-06 17:20 CST：N08 compfix 和 N10 于 17:20 状态查询仍 `RUNNING`；logs/output 仍空，运行约 106/224 分钟。无可读阶段遥测或失败状态，继续保留远端会话。
- 2026-12-06 17:30 CST：N08 compfix、N10 于 17:30 仍 `RUNNING`；logs/output 仍空，运行约 116/234 分钟。暂无阶段日志、产物或失败信号，继续等待远端终态。
- 2026-12-06 17:40 CST：N08 compfix、N10 于 17:40 仍 `RUNNING`；logs/output 无新内容，运行约 126/244 分钟。没有可判定的阶段或失败证据，继续保持两个 kernel 运行。
- 2026-12-06 17:45 CST：复核 N07 已完成的原始日志，确认其中约 33 秒仅为 3 条文本、单个 45 层模型的 `[0,8)` 分段 smoke（载入 29.5 秒、计算 3.4 秒）；同候选 200 行、11 成员 S10 + 60 行 V1 + parity 的完整 Notebook 实测 6,778 秒。阶段拆分和双卡显存观察整理至 [运行时间与资源观察](runs/NTL-R01/RUNTIME_PROFILE.md)。这为“约 34 秒”提供一个高度相似的短路径解释，但尚未确认与外部展示为同一运行。N08 compfix、N10 最近一次状态查询仍为 17:43 `RUNNING`；17:40 logs/output 为空，继续等待终态。
- 2026-12-06 17:47 CST：交叉读取 N02 资源审计，25 个 3-bit GGUF 分段总磁盘占用为 368.52 GiB；源码按层段处理并把状态写盘，给 Stage 1/2 分别设置约 7 小时/8.85 小时预算。大附件体积解释的是挂载磁盘规模，不是同时显存占用；N02 实际峰值和完整运行时间仍要等它的 Kaggle rehearsal。细节已补入运行时间与资源观察。
- 2026-12-06 17:55 CST：N08 compfix v1 已 `COMPLETE`，专用验收器全通过：远端源码逐 cell 匹配 SHA `42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`，`comp_stack` exit 0、200×18 有限 logits、主成员无失败、V1 60/60、Stage3 与最终输出契约 PASS。修复前后同 200 个 ID 的 Stage1/V1/final Parquet hash 各自完全一致，硬标签变化均为 0；未读标签、不报分。报告与复跑脚本见 `N08/kaggle-v1/FULLPATH_REHEARSAL_COMPFIX_V1_VALIDATION.md` 和 `N08/local-assessment/compare_compfix_rehearsal_outputs.py`。N08 释放的会话位用于推送 N02 200 行 full-path v1；17:54 首次状态为 `QUEUED`。N10 于 17:53 仍 `RUNNING`，日志/输出最近 17:49 为空。
- 2026-12-06 18:02 CST：N02 full-path v1 从 `QUEUED` 转为 `RUNNING`；N10 仍 `RUNNING`。两项 18:02 普通日志与 output 快照均为空，暂无阶段遥测；两个 GPU 批次槽已满，不再推送候选，等一个终态释放后继续。
- 2026-12-06 18:12 CST：N02 与 N10 full-path v1 均仍 `RUNNING`；18:12 普通日志无正文，18:08 output 快照无文件，未见终态或阶段日志。核对 N02 公共 Notebook 后确认：v79 历史最佳页标注 0.730，普通保存日志为 285.8 秒/T4×2；保存的 Notebook 输出只跑 `FAST_COMMIT=True` 的 3 行 smoke，其中 GLM 单层段约 29.6 秒。代码说明完整 Dual-T4 路径只在 competition rerun 启动；当前 v111/112 的 9 秒日志为无加速器、0 B 输出。完整时间细节见 [N02 公共运行时长核对](runs/NTL-R01/N02/kaggle-v1/PUBLIC_RUN_TIMING_AUDIT.md) 与 [运行时间观察](runs/NTL-R01/RUNTIME_PROFILE.md)。两个 Kaggle GPU 槽仍占用，等任一终态再启动下一项；当前训练样本 rehearsal 继续标记 `NO_SCORE`。
- 2026-12-06 18:37 CST：N02/N10 最近只读查询仍为 `RUNNING`，普通 logs 和 output 均为空；N02 自 18:02 首次观测运行，N10 自 13:36 首次观测运行。没有终态或失败证据，不取消、不重复推送。N03 200 行候选 SHA/Private/T4/offline 配置已复核，等 slot 释放后作为下一项；N06 深读确认 V1 `.15` 覆盖至少需 334 行，400 行候选满足门槛。并行深读新增 N01/N04/N05/N06 本地分析；N05 V12 来源资料存在 0.727/0.729 冲突，且 403 仅记录为请求受限，不单独断言 private，见各 notebook 的 `LOCAL_REPRO_ANALYSIS.md`。[访问失败分诊](runs/NTL-R01/HTTP_403_TRIAGE.md)已区分历史版本拒绝、请求元数据错误、缺失附件与 GPU session cap。所有官方 train rehearsal 保持 `NO_SCORE`。
- 2026-12-06 18:41 CST：本机重跑 N08 compfix 验收器，29 项检查全 PASS，含 Kaggle 回拉 Notebook 与本地候选逐单元相同、`comp_stack` 有限 `(200,18)` 输出、V1 60/60 双模型完成、Stage 3 与最终输出契约通过；完整运行墙钟 7,989 秒。结果仍为训练文本的 `PASS / NO_SCORE`，摘要在 `N08/kaggle-v1/live-snapshots/2026-12-06-1749/compfix-validation.json`。18:41 只读查询 N02/N10 full-path v1 仍 `RUNNING`，logs 与 output 无文件；不取消、不重试，N03 继续排在下一个空闲 GPU slot。
- 2026-12-06 18:44 CST：为 N05 补做固定正则强度消融，消除原 LR54/115 对比中“特征数与 C 同时变化”的混杂。`C=0.025`、`0.05` 两种设定下，115 维头相对 54 维头的 balanced accuracy、macro-F1、log loss 与 GLM 二分类 balanced accuracy 均在 5/5 prompt-group splits 同方向改善。产物为 `N05/local-assessment/FIXED_C_FEATURE_ABLATION.md`、`run_fixed_c_feature_ablation.py`、`fixed-c-feature-ablation/metrics.json` 和 OOF NPZ。该结论只条件于预计算 PB115 特征，不能外推为完整 N05 分数。18:41 时 N02/N10 仍 `RUNNING` 且日志/输出为空；NO_SCORE rehearsal 继续等终态。
- 2026-12-06 19:00 CST：N03 推送前静态审计发现旧候选 cell 6 把 `DATA` 切到 200 行临时目录，却保留原 3 行 `V1_TEST_CSV`；cell 32 最终必然 ID 不匹配。该旧 SHA `849f6666…de4a` 未推送、未覆盖。已准备 guarded 候选 SHA `a8f11e1f…cb63`：同步 `V1_TEST_CSV`，在 Stage1 前断言 rehearsal 未被 competition 环境短路、200 个唯一 query IDs 存在且 `FAST_COMMIT=False`；模型/预测逻辑不变。200 行专用验收器通过 `--help`/语法加载，等真实工件再运行。详见 `N03/local-assessment/PREPUSH_AUDIT.md`。19:00 N02/N10 仍 `RUNNING`，logs/output 为空，两个 GPU 槽未释放；本轮只读状态未变化，不取消或重启已有 run。
- 2026-12-06 19:09 CST：N02 full-path v1 已 `COMPLETE`，拉取并本机验证通过。200 个确定性 train-text IDs 顺序、最终 Parquet schema/标签、Stage1 无失败成员、PB115/V1 `applied`、80/80 入选样本均处理完、Flash 6 段与 GLM-5.3 19 段全完成且无 shrink、Stage3 和远端回拉 Notebook cell-source identity 全 PASS；墙钟日志 3,899.7 秒（Stage1 2,399.2 秒，V1 1,475.3 秒），依然严格标记 `NO_SCORE`。报告和专用可重跑验收器见 `runs/NTL-R01/N02/local-assessment/fullpath-rehearsal-validation.json` 与 `validate_fullpath_rehearsal.py`；原三行 FAST_COMMIT 报告仍只是预览，不覆盖这次完整路径。当前 N10 仍 `RUNNING`，N02 释放一个 GPU 槽，N03 guarded 候选 hash `a8f11e1f…cb63` 已本机预检通过，下一步启动。
- 2026-12-06 19:12 CST：N03 guarded full-path 候选 v1 已按原计划推送至 Kaggle：`zhangjiaweii/ntl-r01-n03-fullpath-rehearsal-200-guarded`，初始 `QUEUED`。推送前本机生成器复核 SHA `a8f11e1f…cb63`、Private/T4/offline metadata 和专用 validator CLI；旧错配候选未推送。N10 仍 `RUNNING`、N03 在 `QUEUED` 队列；为避免超过会话并发限制，暂不再提交第三个 batch GPU job。Kaggle 员工说明 session 真正启动前的 queued 等待时间不计入 GPU quota（界面可能提前显示计时），见 [Kaggle staff 对 quota 计时的说明](https://www.kaggle.com/product-feedback/533478)。推送收据见 `N03/local-assessment/fullpath-push-record.json`。

- 2026-12-06 19:27 CST：只读状态确认 N10 仍 `RUNNING`、N03 仍 `QUEUED`，本轮没有重推或创建第三个 GPU 任务。N05 推送前静态审计发现旧 200 行候选 cell 14 重置 `DATA`，最终 ID 契约会失败；保留旧包并改用 guarded 候选 `61f8f3f8…7828df`，在 Stage1 前核对 200 个唯一 ID/V1/FAST_COMMIT。N06 新增 guarded 400 行候选 `b1384bb3…caad4b`，在大附件加载前核对私有模式、400 行唯一 ID 和 FAST_COMMIT=False；V1 `.15` 覆盖上限 60，至少 50 才验收。两项候选及生成器、静态风险已写入各自 `local-assessment/`，均未推送；本机缺完整权重，不做虚假的完整本地分数。

- 2026-12-06 19:31 CST：只读轮询 N10=`RUNNING`、N03=`QUEUED`；N10 输出查询返回 0 个文件，未见阶段日志/工件或终态。状态快照为 `runs/NTL-R01/N10/kaggle-v1/live-snapshots/2026-12-06-1928/monitor-check.json`。不取消、不重启、不重复推送；N05/N06 guarded 候选继续本地预检，第三个 GPU run 等现有槽释放。

- 2026-12-06 19:35 CST：启用 Kaggle `kernels logs --follow` 只读流并保存至 `runs/NTL-R01/N10/kaggle-v1/live-snapshots/2026-12-06-1928/n10-live.log`。日志证明 N10 已进入真实 Stage1：200 行输入和附件挂载完成，setup 273 秒，NTL666 core votes 已加载，q14v5 299/299 checkpoint entries 加载完成。可选 Qwen semantic grouping 子进程 `assert gpus >= 1` 失败后，父进程按源码异常分支保留 TF-IDF groups 并继续主栈；这不是整个 run 的失败，但需列为方法偏差。配置保留 Qwen3-14B 27 层，checkpoint 多余层显示为 UNEXPECTED 与裁剪配置一致。19:35 状态仍 N10=`RUNNING`、N03=`QUEUED`；Stage1 完成标志及最终工件尚未出现。日志和逐次快照留在 N10 live-snapshots。

- 2026-12-06 19:37 CST：补做 N06 本机真实文本组件验证：抽取原 cell 13 readout，用 scikit-learn 1.6.1 与 NTL666 v13 cache 处理与远端同一 random_state=0 的 400 行 query；只读 `id,text`，没有读标签。SVC4、TF-IDF、distort 三组输出均有限且为 400×18，按源码权重归一化误差最大 `4.44e-16`；运行仅 3.3 秒。因为 cache provenance 包含官方全量 train，该结果仅为 local component smoke / `NO_SCORE`。脚本、NPZ 输出与完整 manifest 在 `runs/NTL-R01/N06/local-assessment/`。N10 live 日志仍停在 q14v5 checkpoint load，主 Stage1 还未见完成标志。
- 2026-12-06 19:46 CST：只读刷新 N10=`RUNNING`、N03=`QUEUED`；N10 follow-log 自 19:35 的 q14v5 checkpoint 装载后没有新内容，未见 Stage1 完成标志或输出文件，不据此判定失败，不取消、不重启。准备 N01/N04 latest-fallback 的 Private/T4/offline 200 行 full-path 候选；历史 V22/V52 仍单独标为不可访问且未被 latest 冒充。静态门 `PASS_WITH_KNOWN_RISK`；本机用官方 train 的 `id,text` 重放随机样本生成，200 ID 唯一、文本非空、标签未读、原始 CSV hash 不变，NO_SCORE。为避免把标签列读入 rehearsal 进程，两个未推送候选均更新为 `usecols=['id','text']`：最终 N01 SHA `767802a3…63f1e677`，V1 容量 80（门槛 50，余量 30）；最终 N04 SHA `f0a0fc22…46a486c5`，容量 60（余量 10），其三处公开替代分片路径适配只核对了文件名/大小，内容等价性仍未验证。两项先前草稿均未推送并已被最终版替代。因 N10 正在运行且 N03 排队，N01/N04 未推送。审计见各自 `local-assessment/PREPUSH_AUDIT.md` 与 `guarded-latest-fullpath-validation.json`。
- 2026-12-06 19:55 CST：N10 仍 RUNNING、N03 仍 QUEUED。19:52 输出查询返回 0 个文件；kernels logs --follow 客户端在五次无新数据重连后结束，随后只回放到 19:35 q14v5 load，无新 marker。这是遥测断档，远端仍 RUNNING；不取消、不重启。运行约 6 小时 20 分。后续源码复核更正：cell 3 的 420 分钟 RUN_LIMIT_S 只传给 Native/GSQ deadline；cell 22 核心 Stage1 runner 调用 proc.wait()、没有硬 timeout，因此 7 小时不是 Stage1 硬截止。快照 N10/kaggle-v1/live-snapshots/2026-12-06-1928/progress-1955.json。
- 2026-12-06 20:02 CST：刷新 N10=RUNNING、N03=QUEUED。日志仍在重连，最近推理内容为 19:35 q14v5 checkpoint load；19:52 输出查询无文件。约 387 分钟运行。当时曾将 420 分钟 RUN_LIMIT_S 当作 Stage1 名义时限；源码复核后已更正：它仅作为 Native/GSQ deadline 参数，cell 22 的核心 Stage1 外层 proc.wait() 无硬 timeout。快照 N10/kaggle-v1/live-snapshots/2026-12-06-1928/progress-2002.json。N04 PB115 OOF 当时仍在运行，20:12 已完成并独立验收。Windows biohub-win SSH 探针被远端关闭，命令未执行；继续 Mac 本机和 Kaggle 路径。
- 2026-12-06 20:12 CST：源码复核纠正 N10 时限解释：cell 3 的 RUN_LIMIT_S=420 min 只传给 Native/GSQ deadline；cell 22 核心 Stage1 runner 用 subprocess.Popen 流式读取并直接 proc.wait()，无外层硬 timeout。N10 仍 RUNNING，N03 仍 QUEUED；20:11 普通 logs 无正文，最后推理 marker 仍是 19:35 的 q14v5 299/299，20:08 output 查询无文件。运行约 397 分钟，记为遥测中断/长时运行风险，不称为接近 7 小时硬截止。另确认 --comp_w 0.0，互补栈未进入有效 Stage1。N04 115 维 PB115 读出头完成五组、每组五折 prompt-group OOF，独立验收 PASS_WITH_KNOWN_RISK：18 类 BA 0.2441±0.0037、GLM-vs-other AUC 0.9159±0.0026；特征缓存未按折重算且没有 Stage1/完整 hybrid，严格为组件结果 / NO_SCORE。详见 N04/local-assessment/PB115_HEAD_PROMPT_GROUP_OOF.md。最新快照 N10/kaggle-v1/live-snapshots/2026-12-06-1928/progress-2012.json。
- 2026-12-06 20:25 CST：N04 54 维 baseline 与 115 维 PB115 头完成相同五组 prompt-group OOF。115−54：accuracy/BA +2.95pp、macro-F1 +3.04pp、log loss −0.1295、GLM 二分类 BA +4.37pp、AUC +0.0245；五组切分方向一致，150-prompt paired bootstrap 95% CI 均不跨零。两套 OOF 独立门均 PASS_WITH_KNOWN_RISK，配对差值及 bootstrap 由第二个独立验收器重算通过。仍是固定预计算缓存条件下的头部消融、NO_SCORE，特征未按折重算且相同 C 在不同维数下正则几何不同。报告见 N04/local-assessment/pb115-head-prompt-group-oof-54-vs-115/REPORT.md。Kaggle 20:25 只读刷新 N10=RUNNING、N03=QUEUED，普通 logs/output 均空，最后推理 marker 仍 19:35；运行约 410 分钟。源码已确认 420 分钟 RUN_LIMIT_S 不是 Stage1 硬 timeout，遥测断档且仍有 Kaggle 总时限风险；不取消、不重推。快照 N10/kaggle-v1/live-snapshots/2026-12-06-1928/progress-2025.json。
- 2026-12-06 20:27 CST：进一步读 N10 infer.py 的日志位置：L24 模型只在成员开始时记一次，adapter 完成日志在每个完整 featurize pass（本次 200 行）后才输出，没有逐 batch marker；q14v5 配置含 6 个 adapter。因此 19:35 checkpoint load 后的静默与长单个 adapter pass 相容，但不能证明仍健康推进，也不能证明卡死。20:27 Kaggle 状态 N10=RUNNING、N03=QUEUED，普通 logs 仍空；继续只读守候。源码日志粒度分析写入 N10 README 与 progress-2027.json。
- 2026-12-06 20:30 CST：N04 增补 PB115 按类别 recall 配对分析：新增 61 维对 Gemini 3.1 Pro Preview 提高约 16.1pp（5/5 split 同向），Claude Opus 5、Kimi K3、Claude Opus 4.6、两类 GLM 也均 5/5 提高；GPT-6 Astra、Claude Fable 5、Qwen 3.8 Max 分别约 −4pp 且无正向 split。独立复核从两份 OOF 概率重算逐类 recall，数值误差 0。属探索性、未做多重比较调整，且只适用于 PB115 头。N10 20:30 仍 RUNNING、N03 QUEUED；普通 logs/output 均空，末条 marker 仍 19:35。查看 infer.py 确认 adapter 完成日志是整段 200 行 featurize 结束后才发出，q14v5 有六个 adapter；静默可能是长 pass，但状态仍不明，不当作完成或失败。源码分析和最新快照见 N10 README/progress-2030.json。
- 2026-12-06 20:31 CST：源码级估算 N10 首个 q14v5 成员的工作量：它在 MODELS 列表首位，有 6 个 adapter 并启用 Gaussian head；每个 adapter 完整处理 200 条 rehearsal query，最后一个还要对官方 2,699 条 train 文本提取 Gaussian 特征。代码只有完整 adapter pass 后的日志，没有逐 batch 进度。该路径可解释长静默，但不是远端正在推进的证据。20:31 状态仍 N10=RUNNING、N03=QUEUED，logs 为空；运行约 416 分钟。详见 N10/progress-2031.json。
- 2026-12-06 20:35 CST：N10 已跨过自推送 420 分钟，但 Kaggle API 仍报 RUNNING；本次 logs 为空，20:34 output 查询无文件，最后推理 marker 仍为 19:35。420 分钟只是 Native/GSQ deadline 参考，不是核心 Stage1 外层 timeout；不能据此认定失败或继续阶段。总体 Kaggle session runtime 风险仍在，保持只读、不重启、不重复提交。N03 仍 QUEUED。快照 N10/kaggle-v1/live-snapshots/2026-12-06-1928/progress-2035.json。
- 2026-12-06 20:37 CST：N10 Stage2 预算/回退边界已核实：Notebook cell 26 把 V1 deadline 设为 NB_T0+8.8h；cell 34 子进程按预计剩余预算选择优先行，少于 50 行时 v1_stage.py 记录 fallback_s10 并返回，不应用 GLM likelihood；外层只检查退出码，不强制 report=applied。因此即使 Kaggle 最终 COMPLETE，也必须验 V1 report、选中/完成行数和 final logits。7h RUN_LIMIT_S 不会强停 Stage1；按 push 计时约还剩 106 分钟到 V1 deadline 参考（NB_T0 在 Notebook 内启动，估计有几分钟误差）。快照 N10/progress-2037.json。
- 2026-12-06 20:39 CST：官方规则复核：Name That LLM GPU Code Competition 的 Notebook 上限是 9h；Kaggle 通用 GPU Notebook session 虽为 12h，但不替代竞赛评分约束。N10 的 V1 deadline 8.8h 是按竞赛边界留余量；Stage1 无外层硬超时，故当前 full-path rehearsal 约 424 分钟仍 RUNNING。20:39 状态 N10=RUNNING、N03=QUEUED，普通 logs 为空；push-clock 粗略距 8.8h V1 deadline 104 分钟、距竞赛 9h 约 116 分钟（实际计时从 NB_T0 开始，略有偏差）。即使普通私有任务最终 COMPLETE，也只有 9h 内完整执行且 V1 report applied 才能证明符合竞赛路径。来源见 N10 README 和 progress-2039.json。

- 2026-12-06 本机验证补充轮次：完成剩余可本机执行的候选包及工件复核。N01/N04 最新 fallback 包各 10 项通过；N02 下载的 full-path 工件验收 `PASS`；N03/N05/N06/N10 候选包各 10 项通过；N05 固定 C OOF 指标 29 项独立重算通过（最大绝对误差 1.17e-9）；N06 400 行 readout smoke 7 项通过；N07 下载的 full-path 工件 21 项通过，V1 60/60；N08 compfix 快照 29 项通过。N09 原有 MPS 完整本机路径记录保持有效。新增验收汇总见 [LOCAL_VALIDATION_ROUND2.md](runs/NTL-R01/local-validation/LOCAL_VALIDATION_ROUND2.md)。以上仅为组件、候选包或官方训练文本运行链验证，全部不构成竞赛分数。Mac 缺 CUDA/Triton/CUDA 13 runner 及约 395.7 GB GLM/Flash 分片，N01/N04/N05/N06/N07/N08/N10 原模型全路径仍不能在本机完成；N03 缺少可供本地复核的全路径输出工件。
- 2026-12-06 Kaggle 停止状态复核：只读 `kernels status` 显示 N10 full-path rehearsal 与 N03 guarded rehearsal 均为 `CANCEL_ACKNOWLEDGED`。本次没有再次发送取消请求，也没有下载任何工件。
- 2026-12-06 21:48 CST：N09 EOS 审计候选已私有推送至 `zhangjiaweii/ntl-r01-n09-eos-audit`，版本 1，首次只读状态 `RUNNING`。候选 SHA-256 `c469b6333c4894167be35b8caff92f1f924719cd4b1baa23ed0a2bd10e2fc38e`；仅新增 tokenizer EOS token/id 打印，预测逻辑不变。仅挂载 Qwen3 8B/14B 模型来源；本次无本机权重下载、无 GLM 权重、无比赛计分提交。所需本地分片清单合计 36,746,020,816 bytes（约 36.75 GB），小于 50 GB。配额只读核查：已查任务无运行中 kernel；CLI 未提供个人剩余配额，账户页未加载。推送数据包 `N09/deploy-eos-audit/push-packet.json`，状态记录 `N09/kaggle-v1/push-result.json`。
- 2026-12-06 21:50 CST：N09 本地实验结论汇总新增至 `runs/NTL-R01/N09/local/EVIDENCE_SYNTHESIS.md`，合并记录 MPS 完整三行流程、SVC prompt-group OOF、近似 pool 过滤敏感性、外部小样本来源敏感性及 Sinkhorn 消融；明确完整两 LoRA 集成暂无无泄漏 OOF。Kaggle 私有 EOS 审计随即进入运行，follow-log 首条显示 train 2,699 / test 3，仍未出现模型完成或提交结果。
- 2026-12-06 22:01 CST：N09 Kaggle 私有 EOS 审计 v1 `COMPLETE`。follow-log 总流程约 285 秒，EOS 两支均为 `<|im_end|>`/151645；回拉 Notebook 11 个 cell source 与候选完全相同。仅生成 3 行公开 test 输出，列/ID 顺序/唯一性/18 类标签契约通过，Kaggle 与本机默认 EOS、强制 Kaggle EOS 的三行硬预测均逐行一致；本机两种 EOS Parquet SHA 也相同。验收器 10 项通过，结论 `PASS_WITH_KNOWN_RISK / NO_SCORE`；仍受三行无标签、EOS 逐概率差异未比较、远端权重 shard 无内容 hash、LoRA dataset 版本未锁定等边界限制。模型仅 Qwen3，所需本机分片清单 36.75 GB，本次未下载到本机；无 GLM 权重与评分提交。报告 `runs/NTL-R01/N09/kaggle-v1/KAGGLE_VALIDATION_V1.md`，验收 JSON `validation.json`。
- 2026-12-06 22:11 CST：N09 本机 EOS 概率敏感性审计完成：同一 3 行公开样本上，本机默认 EOS 151643 与 Kaggle EOS 151645 的 argmax 全部一致；融合 logits 最大绝对差 0.4781、概率最大单元差 0.01729、最大行 L1 概率差 0.03459。此结果仅为本机 MPS 3 行敏感性，不外推隐藏集。为直接比较 Kaggle 概率，N09 私有 kernel v2 已按原计划推送，当前 `QUEUED`；只增加预平衡 logits/概率及 IDs/classes 的小型输出，预测/评分逻辑不变。v2 候选 SHA `9f7b3ddaeb114fe9f295c61520be1f5de9c73ee657af1c6b93a10ba69eddc3d9`，无 GLM 权重、无本机模型下载、无计分提交。详见 `N09/local/EOS_PROBABILITY_AUDIT.md`、`N09/kaggle-v2/push-result.json`。
- 2026-12-06 22:12 CST：N09 v2 仍为 Kaggle `QUEUED`，logs 尚无新正文；不重推。项目报告压缩包已同步刷新，包含 99 份 Markdown/TXT 报告与索引，Zip integrity PASS，路径 `runs/WhatsLLM_reports_2026-12-06.zip`（303,735 bytes）。
- 2026-12-06 22:15 CST：补正 N09 的历史阻塞记录：上游训练 Notebook 403 仍未解决，但自有 kernel 已创建并完成 v1；早期模型文件 listing 404 是 CLI 调用路径问题，Python SDK 只读版本文件列表可用。当前 EOS 远端概率对照 v2 仍 `QUEUED`。同步将 N09 新报告和最新 blocker 说明并入总报告 ZIP；99 份 Markdown/TXT，完整性 PASS，现为 304,504 bytes。
- 2026-12-06 22:31 CST：N09 v2 私有 EOS 概率导出从 22:11 起约 20 分钟仍 `QUEUED`；普通 logs 为空，output 列表只有 v1 的 `submission.parquet`，未出现 v2 概率工件。只做只读检查，未重推、取消或下载新增内容。状态记录已更新至 `N09/kaggle-v2/push-result.json`。
- 2026-12-06 22:38 CST：N09 v2 只读状态复核仍为 `QUEUED`（约 27 分钟）；普通 logs 为空、输出清单仍只有 v1 Parquet。v2 记录已补最新时间，未重推/取消。
- 2026-12-06 22:50 CST：N09 v2 私有 EOS 概率导出仍为 `QUEUED`（约 39 分钟）；22:46 普通 logs 为空，最近一次 output 清单查询（22:38）仍只有 v1 `submission.parquet`。验收脚本语法检查通过，候选保持不动；只读守候，未重推、取消或下载。
- 2026-12-06 22:55 CST：N09 v2 私有 EOS 概率导出仍为 `QUEUED`（约 44 分钟）；22:53 普通 logs 为空，最近一次 output 清单（22:38）仅有 v1 `submission.parquet`。没有可见阶段或失败信息；继续只读守候，不重推、取消或下载。
- 2026-12-06 23:00 CST：N09 v2 概率导出 kernel 仍 `QUEUED`（约 49 分钟）；22:57 普通 logs 为空，最近 output 清单（22:38）仍只有 v1 `submission.parquet`。Kaggle 状态查询成功，没有运行进度或错误；继续只读监控。
- 2026-12-06 23:10 CST：N09 v2 私有 EOS 概率导出仍 `QUEUED`（约 59 分钟）；23:10 普通 logs 为空，最近 output 清单（22:38）仅有 v1 `submission.parquet`。没有阶段或错误信息；验收脚本已准备，继续只读监控，不重推/取消/下载。
- 2026-12-06 23:15 CST：N09 v2 EOS 概率导出仍 `QUEUED`（约 64 分钟）；23:15 普通 logs 为空，最近 output 清单（22:38）仍只有 v1 `submission.parquet`。无运行阶段、失败信息或新产物；继续只读监控。
- 2026-12-06 23:20 CST：N09 v2 远端概率导出仍 `QUEUED`（约 69 分钟）；23:20 普通 logs 为空，最近 output 清单（22:38）仍只有 v1 `submission.parquet`。无运行阶段或失败证据；继续只读等待。
- 2026-12-06 23:30 CST：N09 v2 远端概率导出仍 `QUEUED`（约 79 分钟）；23:29 普通 logs 为空，最近 output 清单（22:38）仍只有 v1 `submission.parquet`。没有运行阶段或错误证据；继续只读监控。
- 2026-12-06 23:40 CST：N09 v2 EOS 概率导出 kernel 仍 `QUEUED`（约 89 分钟）；23:40 logs 为空，最近 output 清单（22:38）仍只有 v1 `submission.parquet`。Kaggle 未给出排队原因或 ETA；保持只读监控，不重推/取消/下载。
- 2026-12-06 23:50 CST：N09 v2 私有概率导出仍 `QUEUED`（约 99 分钟）；23:50 普通 logs 为空，最近 output 清单（22:38）仍只有 v1 `submission.parquet`。未见运行阶段/失败信息；继续只读监控，不重推、取消或下载。
- 2026-12-06 23:55 CST：按用户要求停止使用 Kaggle，不再查询或验证。N09 v2 最后一次已知状态（23:54）为 `QUEUED`、日志为空，远端任务未取消；后续只推进本机工作。
- 2026-12-06 23:59 CST：停止 Kaggle 后的本机盘点：未发现 N09 本机训练/推理进程；`reproduction/data/model-cache` 已有 Qwen 8B/14B trunk 约 34 GB，`reproduction/data/dahal` 的 checkpoint/pool 约 303 MB，本轮无下载。N09 当前可复用 MPS 推理与 SVC OOF；完整无泄漏 LoRA OOF 仍缺可核实的 Stage 2 训练源码/折级权重，Lucas Boesen LoRA24 不是同一方案。只考虑本机后续路径，不使用 GLM。
