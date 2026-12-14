# NTL-R01 当前阻塞

记录时间 2026-12-06，Asia/Shanghai。

## N01 历史源码和依赖

- 目标为 lightningv08 0.730 V22，作者在当前版本中将 scriptVersionId 375920774 与 V22 对应。该叙述属于作者线索，尚未拿到平台对成绩的独立验证。
- Kaggle CLI 2.2.4 通过 `/22` 与 `/375920774` 拉取均返回 `403 Forbidden`。CLI 将编号拼入 kernel slug。另通过 SDK 将 `version_label` 单独设为 `22` 和 `375920774`，均返回 `404 Not Found`。不能由此判断平台是否已永久删除该版本。
- 不带版本号的 pull 成功，源码和元数据保存在 `source/N01/lookup_latest/`。源码 SHA-256 为 `79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999`，与先前本地下载件相同。当前源码自述在 V22 之后增加 GPT sibling correction，不能认作 V22。
- 三个 `jamesliebel` 同名 GLM 数据集的文件列表请求均返回 403，当前版本使用的三个 `jinghengwu` 数据集可以列出 6 + 19 个 GGUF 文件。旧版附件身份及两组文件哈希是否相同均未证实。
- 恢复条件为取得可核验的 V22 源码与对应元数据、确认必要附件及其可访问性。另一条路线是依据任务文件，将可获取的当前版本单独登记为 fallback，仍需逐项确认依赖及许可证。

## 运行资格和配额

- CLI 返回账户已进入比赛，提交历史为空。每日剩余提交次数、GPU 剩余配额、活跃会话及规则细节尚未核实。对已有个人 Notebook 的 status 请求返回 404，不能推断它是否正在运行。
- 本批次未创建 Kaggle Notebook，未发起 GPU 运行或正式提交。

## N04 V52

- 2026-12-06 CLI pull `/52` 返回 403，按照用户要求跳过此历史版本。latest 源码及元数据已保存于 `source/N04/latest/`，不视为 V52。

## N02 准备

- latest 源码自述 v110，历史 0.730 计分版本未确认。29 个数据集、10 个上游 Notebook、9 个模型的文件列表接口均成功，不能据此确认具体版本、许可证或实际挂载。
- 私有部署目录 `N02/deploy/` 中代码与原下载文件逐字节一致，元数据只调整 owner/slug、标题和私有状态。

## N02 部署失败

- 2026-12-06 执行 `kaggle kernels push -p reproduction/runs/NTL-R01/N02/deploy --accelerator NvidiaTeslaT4`，返回 `403 Client Error: Forbidden`，接口为 `kernels.KernelsApiService/SaveKernel`。命令还提示标题与 slug 不一致。无法依据 403 认定具体原因。
- 按 slug 搜索本人 Notebook 返回 Not found，按 slug pull 返回 403；目前没有运行 ID 或创建成功证据。未自动重试，也未提交计分。
- 数据集、模型、上游输出的文件列表均可访问；许可证、精确附件版本、GPU 会话和配额仍未确认。

## N02 第 2 次部署

- 去除原作者 `id_no`，调整副本标题后，2026-12-06 成功推送版本 1，状态 QUEUED。CLI 提示 `text` 标签无效，其余提交成功。此前 403 很可能因保留作者 id_no 引起。
- 下载远端 v1 文件比较，所有 cell 的类型与源码文本一致。CLI 对 Notebook JSON 和执行输出会做序列化处理。

## N03 准备

- latest 源码描述为 mathleteutd V8 的 GLM Queue Ramp 输入镜像替换控制版；作者分数与该版本对应关系未独立验证。
- 全部附件引用均为 N02 已成功列出文件的附件的子集。实际挂载、具体版本与许可证尚未验证。私有部署配置已准备并移除原作者 id_no，待运行。

## 当前 Kaggle 只读状态刷新（2026-12-06 07:59）

- N02 `zhangjiaweii/ntl-r01-n02-repro` 与 N03 `zhangjiaweii/ntl-r01-n03-repro` 均为 `COMPLETE`。GPU 总用量 `0.12h`、余 `29.88h`，TPU 未使用。
- N02 输出通过 3 行 FAST_COMMIT 合约与本机占位值检查；另有一个 Flash 层段的双 T4 GPU smoke 和合成 PB115/Stage3 smoke。没有完整 25 段推理/有标签评分，验收见 `N02/kaggle-v1/VALIDATION.md`。
- N03 输出通过 3 行 FAST_COMMIT schema、ID、标签、proof 与本机预览值检查；没有 GLM likelihood 或有标签评分，验收见 `N03/kaggle-v1/VALIDATION.md`。
- N01/N04 的部署审计记录为没有推送，因此没有远端运行可核对。
- 对 N05/N06/N07/N08/N10 的已记录 slug 查询 status 均收到 `Permission 'kernels.get' was denied`。`kernels list --mine` 中当前可见的 NTL-R01 新任务只有 N02/N03。权限错误无法区分 slug 不存在、Notebook 私有不可读或账号权限问题；除 N06 此前 push 无 run ID、N07/N08/N10 仅 READY_TO_PUSH 等本地记录外，不把这些目标标为排队、运行或失败。
- Kaggle CLI 2.2.4 查询能返回 N02/N03 状态和配额，并提示 2.2.5 可用；没有证据表明版本提示是排队原因。
- 07:47 历史检查时 N02/N03 均 `QUEUED`；07:53/07:54 依次转 `RUNNING`，07:55 N03 完成，07:59 N02 完成。远端任务未做任何修改。


## N07/N08/N10 v1 运行监控（2026-12-06 08:14 CST）

- `kernels list --mine` 证明三份任务的 owner 是 `zhangjiaweii`。此前用 `estopadilla` 查询得到权限错误属于 slug 用错，不作为任务失败或访问限制证据。
- N07 `zhangjiaweii/ntl-r01-n07-compat`：`ERROR`。已下载日志记下 33 个输入根、101 个字面路径、82 项缺失，约 9.13 秒在输入预检处失败；没有模型或 GPU 阶段，也没有输出文件。最可能原因是原 Notebook 仍用 `/kaggle/input/<slug>` 平铺路径，而这批附件在 namespaced 路径下挂载；具体缺失源须逐个匹配。按用户要求不自动重推，先做本机路径映射审计。详见 `N07/kaggle-v1/FAILURE.md`。
- N08 `zhangjiaweii/ntl-r01-n08-compat`：08:14 查询为 `RUNNING`；08:20 已转 `COMPLETE`。运行日志和输出已下载并验收，详见下节及 `N08/kaggle-v1/VALIDATION.md`。
- N10 `zhangjiaweii/ntl-r01-n10-compat`：`QUEUED`。日志接口暂时为空，等待 GPU 会话槽位；不另开重复任务。
- 状态查询使用本人账号真实 slug。CLI 2.2.4 显示有 2.2.5 更新提示；本次未升级，避免监控过程中改动工具环境。

## N08 终态与输出验收（2026-12-06 08:20 CST）

- N08 `zhangjiaweii/ntl-r01-n08-compat` 为 `COMPLETE`；日志最后事件在 467.31 秒。35 个来源缺失 0 项、9 个模型缺失 0 项；预拟合 `core_votes` 对 3 条公开文本 smoke 通过。
- GLM runner 与 CUDA 13 库校验通过，列出 6 Flash + 19 GLM 分段；只运行 Flash `[0,8)` 段双 CUDA smoke，3 文本/397 token 行，加载 177.0 秒、计算 3.3 秒，未跑完整 25 段 likelihood。
- 公开输出 3 行 `gpt-5.5` 固定占位，schema/顺序/唯一 ID/标签/proof SHA/最终 SHA/本机原分支占位值均通过。没有跑完整 N08 ensemble、PB115/Stage3 或有标签评分；完整复现仍 `INCONCLUSIVE`。报告见 `N08/kaggle-v1/VALIDATION.md`。
- N10 在 08:20 查询仍为 `QUEUED`，日志为空。没有重推或取消任务。

## 08:26 CST 状态与 N07 映射证据

- Kaggle 只读状态刷新：N07 `ERROR`、N08 `COMPLETE`、N10 `QUEUED`。N08 已验收；N10 在 N08 完成后仍保持排队，未重推、取消或改动远端任务。
- N07 的 82 个缺失项已归并到 11 个平铺 dataset slug，均唯一匹配 metadata 来源。N07 的 23 个 dataset、9 个 kernel、6 个 model 来源均被 N08 metadata 覆盖；N08 实际挂载预检通过。路径层级错配置信度更高，但 N07 需要的 82 个具体文件尚未逐项确认。
- N07 的本机审计文件：`N07/kaggle-v1/INPUT_PATH_AUDIT.md`、`N07/kaggle-v1/input-path-audit.json`。依用户要求保持停止，不自动修改或重推 N07。
- N10 排队日志为空；下次检查只读状态与日志，若启动则下载并核验 outputs。


## N10 本机 PB115 OOF 与 SVC 增量分析（2026-12-06 08:46 CST）

- Kaggle v1 状态查询仍为 QUEUED，运行日志为空。N08 已 COMPLETE，N07 保持 ERROR；没有对 N10 重推、取消或修改。
- N10 唯一相较 N08 多出的数据集 lumibee/ntl-prefixb-full-115 可列出并已下载，metadata 标为 CC0-1.0。其 4 个文件（spec、两份 CSV、paired-token Parquet）均与官方 train 的 ID 对齐，本机 2,699×115 特征矩阵有限且无空值。
- N10 PB115 原头（44% LR + 36% 三种子 LightGBM + 20% RBF-SVC）完成 3×5 prompt-group OOF。去掉 SVC 后，LR/LGB 归一化为 N03 的 55/45；两边的数据 hash、模型设置、软件版本与折分相同，构成同折 SVC 增量对照。三组折分 log loss 与 GLM-vs-other AUC 均改善；accuracy 两升一降，macro-F1 三次均降。均值 accuracy 0.2452 vs 0.2447，macro-F1 0.2304 vs 0.2316，AUC 0.9135 vs 0.9122。指向 PB115 似然头的概率排序变化，不代表完整方案分数。报告：N10/local-assessment/REPORT.md。


## N10 prompt-group bootstrap（2026-12-06 08:54 CST）

- 对三组已保存的 N03/N10 OOF 概率进行 2,000 次 paired cluster bootstrap，每次从 150 个 `prompt_id` 有放回抽样。accuracy 95% CI [−0.00222,+0.00321]、macro-F1 [−0.00390,+0.00143] 均跨 0；log-loss [−0.01550,−0.01122]、GLM AUC [+0.00058,+0.00212] 支持小幅改善。
- 区间条件于现有三组 OOF 预测，不含重新拟合及 split 选择的不确定性；不能据此宣称完整 N10 准确率提升。完整结果及可复跑脚本见 `N10/local-assessment/REPORT.md` 和 `bootstrap_pb115_svc.py`。

## Kaggle queue refresh (last checked 2026-12-06 09:30 CST)

- 只读状态刷新：N07 `ERROR`、N08 `COMPLETE`、N10 `QUEUED`。N10 从 08:14 提交后已等待约 76 分钟，`kaggle kernels logs` 返回空输出，无可下载日志或预测；队列等待本身不是失败证据。没有重推、取消或修改任务。
- Kaggle 文档说明 GPU 资源繁忙时会排队；Kaggle staff 在产品反馈中说明 session 真正启动前不会计入 GPU quota（UI 计时器可能提前显示）。N10 仍为 `QUEUED` 且没有 worker 日志，因此当前没有远端 GPU 推理已启动的证据。[Kaggle Notebooks 文档](https://www.kaggle.com/docs/notebooks)、[Kaggle staff 关于排队与配额的回复](https://www.kaggle.com/discussions/product-feedback/533478)。
- N10 本机 PB115 头的 3×5 prompt-group OOF 与 N03 同折对比已完成。它是有标签的局部组件验证，不是整套 N10 预测或竞赛评分。


## Kaggle full-path run queue and N07 path fix (2026-12-06 09:40 CST)

- N10 `zhangjiaweii/ntl-r01-n10-compat` remained `QUEUED` at 09:39. N08 private full-path rehearsal `zhangjiaweii/ntl-r01-n08-fullpath-rehearsal-200` v1 was pushed at 09:40 and also returned `QUEUED`; its code was pulled back and checked: only cell 10 source differs, with `V1_REHEARSAL_N=200`. No remote logs or output yet.
- N07 pathfix candidate `zhangjiaweii/ntl-r01-n07-path-fix` was prepared locally. Notebook SHA `7d84beb42fce02a820ac6d5404049b22b7ec6cdcec03b5f6452f8a35aeb0b0df`; five changed cells recover original code after path-root normalization. The third GPU kernel push was rejected with exact message `Maximum batch GPU session count of 2 reached`; no N07 kernel/version was created. Retry only after a session slot frees.
- N10 PB115 classifier head now has five repeated prompt-group split seeds total. On the two new paired splits, N10−N03 accuracy was +0.00185 on average but changed sign by seed; macro-F1 was +0.00013 and also changed sign. Log loss improved by 0.01388 and GLM ROC-AUC by 0.00181 in both splits. This supports probability/GLM-ranking gain, not robust 18-class accuracy gain. Results: `N10/local-assessment/pb115_n10_svc_sensitivity_comparison.json`.
- N08 rehearsal predictions use 200 official training texts and must be marked NO_SCORE even if Stage 1/2/3 complete. N10 v1 is still FAST_COMMIT and does not yet have this rehearsal switch; after its current queue run completes, build a separate force-full-path private candidate only if the run does not already enter the scoring branch.


## N07/N10 full-path package readiness (2026-12-06 09:46 CST)

- N07 has a combined full rehearsal candidate in `N07/deploy-rehearsal/`: 200 training-text queries, namespaced Dataset roots, S10 + GLM V1 path. Candidate SHA `7742796e8e9cddef6de5f05727fac15d2157f00deeea6ac65f93958d885aba62`; six changed cells normalize to the original. Up to 60 of 200 rows can pass V1's 50-row minimum. Not pushed because Kaggle rejected a third GPU batch session; it will be first retry once one slot releases.
- N10 has a separate 200-query full-path candidate in `N10/deploy-rehearsal/` (SHA `a4024427e90df944f62450c9f940f1973fc302d5a066829165ac9c569d82d51d`); only cell 3 changes and the 40% max cover allows 80 rows. It remains local pending the current v1 result and GPU slot.
- N08 rehearsal v1 and N10 compat v1 remain `QUEUED` at 09:46; both logs are empty. The platform's `Maximum batch GPU session count of 2 reached` response confirms that two submitted GPU batch jobs block a third push, even while their worker status is queued. No GPU compute is shown in either log so far.


## N05/N06 full-path rehearsal sizing (2026-12-06 09:50 CST)

- N05 私有 full-path 候选已准备：cell 8 插入 200 条训练文本查询；V1 命令 `max-cover=0.40`、最低 50 行，理论上可处理至多 80 行。未推送，待 GPU session slot。
- N06 200 行候选最多只能选 `floor(200×0.15)=30` 行，低于 `min-texts=50`，不会运行 GLM likelihood。原草案留作 Stage1/fallback 演练；完整链候选已另建 `deploy-rehearsal-400/`，最多 60 行。未推送，待 GPU session slot。
- 这两个候选与 N02/N03/N07/N08/N10 的 rehearsal 一样，仅用于完整执行链与时长验证；均用官方训练文本，所以输出 NO_SCORE。

## Kaggle queue refresh (2026-12-06 09:56 CST)

- 只读刷新：`zhangjiaweii/ntl-r01-n10-compat` 与 `zhangjiaweii/ntl-r01-n08-fullpath-rehearsal-200` 仍为 `QUEUED`。两份 `kaggle kernels logs` 查询为空，无可下载输出。N10 自 08:14 入队已约 1 小时 42 分；N08 rehearsal 自 09:40 入队约 16 分。
- Kaggle 拒绝第三个 GPU batch kernel push，原文 `Maximum batch GPU session count of 2 reached`。没有对队列任务取消、重推或改版。此前该拒绝没有创建 N07 远端任务；N07 rehearsal、N02/N03/N05/N06/N10 rehearsal 候选仍在本地。
- 排队状态没有 worker 日志或 GPU 计算证据；但两项在队列时仍占用了平台的两个 batch GPU session 提交位。完整候选、门槛和 SHA 见 `FULLPATH_REHEARSAL_QUEUE.csv`。

## Kaggle queue refresh and N09 preparation (2026-12-06 10:07 CST)

- 10:06 CST 只读查询：N10 compatibility v1、N08 full-path rehearsal v1 仍 `QUEUED`；N07 compatibility v1 `ERROR`；N02/N03/N08 preview v1 `COMPLETE`。N08/N10 没有新日志或输出，两个 batch GPU 提交位仍满。未重推、取消或修改远端任务。
- 下载同一作者的 N09 后续 Notebook `nishantdahal/two-stage-lora-part-two` 到 `N09/research-sources/`。它是另一套模型/语料/权重的后续版本，不是目标 N09 的训练 Notebook；新版本自述分数没有当作独立验证。源码 hash、差异和使用边界见 `N09/REPRODUCTION_PREPARATION.md`。
- 对 N09 `pool_v1` 运行答案文本 TF-IDF 最大余弦相似度审计：pool 132/34,940（0.378%）最高相似度 ≥0.3、19 条 ≥0.5；官方 train 176/2,699（6.52%）能匹配 ≥0.3、20 条 ≥0.5。该结果不识别 prompt、不证明泄漏；仅作为 OOF 敏感性分析线索。可复跑脚本 `N09/local/audit_pool_similarity.py`。
- N09 的 Kaggle deploy notebook 与原始文件 SHA 完全一致，挂载 train/test、两套 Qwen3 base model 和原作者 adapter dataset 的 metadata 已在本地，尚未提交运行。M3 Max 已跑通两套 LoRA 与融合；公开测试只有 3 条无标签样本，不能计分。可信 OOF 需要按 prompt 折重训 pool-only Stage A 与 train-fold Stage B；旧版 Stage A 源码目前尚未找到，现有最终 adapter 不能用于该评分。
- 10:12 CST 追加 N09 EOS 检查：本机 Qwen3-14B tokenizer 为 `<|endoftext|>` / 151643；旧版 checkpoint meta 不含 EOS ID。Kaggle 14B tokenizer 尚未直接核验，model-file listing API 本轮返回 404。私有 EOS 诊断副本在 `N09/deploy-eos-audit/`，只添加一条 EOS 日志，SHA `c469b6333c4894167be35b8caff92f1f924719cd4b1baa23ed0a2bd10e2fc38e`，等待 GPU 名额。
- 10:27 CST 状态复查：N08 full-path rehearsal 与 N10 compatibility v1 仍 `QUEUED`，没有新日志/输出。N09 pool-filter SVC OOF 及 prompt-cluster bootstrap 已完成；差值和限制见 `N09/local/SVC_OOF.md`。没有远端任务变更。
- 10:28 CST 再查 N08/N10，仍 `QUEUED`。候选清单现将 N09 EOS 诊断副本和 SHA 列入，待有 batch GPU 槽位再执行；未对远端任务做修改。
- 10:30 CST 尝试下载 N09 引用的 `lightningv08/ntl-lora24-fivefold-training` 训练源，Kaggle API `GetKernel` 返回 403，停止重试。N09 本机只保留已下载的 Lucas Boesen 8B 单阶段 LoRA24 五折源码作结构参考；与目标 N09 配方不同。详见 `N09/REPRODUCTION_PREPARATION.md`。

## Kaggle queue refresh (2026-12-06 10:43 CST)

- N10 compatibility v1 已转 `COMPLETE`；日志最长事件 358.55 秒，三行公开预览、单 Flash 段 smoke、PB115 合成 smoke 已本地验收。Stage 3 日志 marker 只覆盖基础 Residual/fable_return helper 检查；后续合成边界审计发现 guard 不覆盖晚期 typo 写回、复合标点 fallback 以及 hard-label/probability 不一致。完整 N10 仍 `INCONCLUSIVE`，没有真实 ensemble 预测或竞赛分数。脚本、哈希及边界见 `N10/kaggle-v1/VALIDATION.md`、`N10/kaggle-v1/output-validation.json`、`N10/POSTPROCESSING-AUDIT.md`。
- N10 输出 SHA 与 N02、N08 FAST_COMMIT 输出完全相同：三个公开 ID 都写 `gpt-5.5`。这是共享占位逻辑的证据，不是模型质量证据。
- N07 路径修复＋200 条官方训练文本 rehearsal v1 已私有推送并为 `QUEUED`；N08 full-path rehearsal v1 仍 `QUEUED`。两者目前占用两个批处理提交位，N10 full-path、N09 EOS audit、N05/N06 rehearsal 仍未推送。队列详情见 `FULLPATH_REHEARSAL_QUEUE.csv`。
- N10 日志还出现 GGML loader 的 CUDA driver/runtime mismatch，但独立 `ntl-segrun` + CUDA 13 的单段 smoke 随后通过；完整 GLM 分段执行仍未验证。该错误保留为兼容性风险。
- N07 rehearsal v1 的 Kaggle `GetKernel` 远端回拉返回 403，停止重试；这只让 push 后的源码回读比对不可用，本地候选 SHA 已记录，远端 kernel 已成功接受并保持排队。
- 11:07 CST 状态复查：N08 rehearsal 入队约 87 分钟、N07 rehearsal 约 24 分钟，两个仍为 `QUEUED`，logs 为空。没有可证明 GPU 推理已经开始的证据；保持两个任务原样等待。
- 11:15 CST 日志流接口限制：N07、N08 的 `kaggle kernels logs -f` 均返回 HTTP 500；普通 `kaggle kernels status` 仍成功且两者仍排队，普通 logs 无正文。未取消任务，也不重试 stream endpoint；以周期状态查询监控。
- 11:22 CST 状态刷新：N08 已排队约 102 分钟，N07 约 39 分钟，均无 logs；未看到运行阶段证据。等待已有任务释放 batch slot。
- 11:40 CST 状态刷新：N08 已排队约 120 分钟，N07 约 57 分钟，仍均无 logs/运行阶段证据。未取消或重推；等待已有任务释放 batch slot。
- 11:54 CST 状态刷新：N08 已转 `RUNNING`，N07 仍 `QUEUED`。N08 普通 logs 暂为空，因此还不知道挂载检查、Stage 1、V1 实际选中数或 Stage 3 是否执行。
- 12:08 CST 状态刷新：N08 持续 `RUNNING` 约 14 分钟，普通 logs 仍空；没有阶段/输出或实际 GPU telemetry 证据。N07 仍 `QUEUED`。维持现有任务，等待 N08 终态释放槽位后再推 N10 full-path rehearsal。
- 12:20 CST 状态刷新：N08 持续 `RUNNING` 约 26 分钟，普通日志仍空；N07 自 10:43 起排队约 97 分钟。没有阶段/输出或实际 GPU telemetry 证据；未修改已有任务，继续等待。
- 12:30 CST 状态刷新：N08 持续 `RUNNING` 约 36 分钟，普通日志仍空；N07 仍 `QUEUED`。没有实际 GPU 遥测，不能据此判断 N08 初始化或模型执行进度；保留任务继续等待。
- 12:40 CST 状态刷新：N08 持续 `RUNNING` 约 46 分钟，普通日志仍空；N07 自 10:43 起排队约 117 分钟。进度不可观测，但没有终态失败信号；不重启、不取消，等终态与输出证据。
- 12:50 CST 状态刷新：N08 持续 `RUNNING` 约 56 分钟，普通日志仍空；N07 自 10:43 起排队约 127 分钟。没有终态失败信号或进度遥测，等待日志、报告和输出工件。
- 13:00 CST 状态刷新：N08 持续 `RUNNING` 约 66 分钟，普通日志仍空；N07 自 10:43 起排队约 137 分钟。没有新失败、阶段或产物信号；N10 full-path 候选待槽位。
- 13:10 CST 状态刷新：N08 持续 `RUNNING` 约 76 分钟，普通日志仍空；N07 自 10:43 起排队约 147 分钟。无 GPU 利用率/阶段遥测；继续保留两份任务，等待终态。
- 13:20 CST 状态刷新：N08 持续 `RUNNING` 约 86 分钟，普通日志仍空；N07 自 10:43 起排队约 157 分钟。只有 worker 状态，没有错误/阶段/工件证据用于定位；保持任务不动。

## Kaggle queue refresh (2026-12-06 13:36 CST)

- N08 full-path rehearsal v1 已 `COMPLETE`，耗时 5,693 秒。资源预检 35/35 sources、9/9 models 通过；Stage 1、V1（60/60 Flash 与 GLM-5.3）、Stage 3 和输出结构均通过。关键未解决项是 `comp_stack` 以 0.15 权重启动后选到仅有配置的 Qwen3 `base_config`，模型权重加载失败；主 infer 跳过该成员。不能判定全成员复现通过；剩余主阶段和输出完整。详情见 N08 rehearsal 验收报告，后续需在私有副本修复路径选择并复跑。
- 13:35 CST 推送 N10 full-path rehearsal v1（private/GPU，200 条官方 train 文本）；13:36 首次状态 `RUNNING`。N07 同时仍 `QUEUED`。N10 尚无阶段日志或输出；继续只读轮询，不提交第三个 GPU kernel。

- 13:41 CST 状态刷新：N07 已从 `QUEUED` 转 `RUNNING`，N10 rehearsal 仍 `RUNNING`；两份普通 logs 查询均为空，暂无远端阶段证据。两个 batch GPU 槽位已占满。
- 13:50 CST 复核：N07/N10 仍运行，logs 空；N02/N03/N05/N06 候选包 SHA 和私有 GPU metadata 均复核通过。N06 仅 400 行草案能满足 50 行似然门槛。N08 compfix 已本机通过路径行为核验，仍等待 Kaggle 空位。
- 14:05 CST：N08 compfix 候选再次收敛：保留原 `find_checkpoint` glob 排序，只增加权重文件存在检查和精确 B8 handoff，避免改变其他模型查找顺序。新 SHA `42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709`，本机模拟路径和 AST 核验通过；因 N07/N10 均运行中，暂未推送。
- 14:15 CST 状态与本机复核：N07、N10 仍 `RUNNING`，普通 logs 为空。用 N09 MPS 环境重跑 N08 产物验收，stage1/V1/Stage3 控制流与 Parquet 契约为 `PASS`；完整成员仍因 `comp_stack` 失败记 `INCONCLUSIVE`/`NO_SCORE`。重新生成 N08 compfix 后 SHA 未变，路径/AST 检查通过，未推送。M3 Max MPS 可用但本机无 CUDA；N09 已有完整本机 MPS 复现记录，Windows 2080 Ti 当前未接入。另在 N10 活跃 rehearsal 源码中发现 markdown 的 `comp_w=0.15` 与真实执行参数 `comp_w=0.0` 不一致；合成 Stage3 四类边界复核结果与本地报告一致。
- 14:20 CST：N07/N10 的状态接口仍为 `RUNNING`，logs 空；`kernels output` 成功返回但没有任何文件。N02/N03/N05/N06-400 rehearsal 包的本地 SHA、Private/T4 metadata 均匹配审计，均尚未推送。N06-200 容量不足，不列入全路径队列。
- 14:23 CST 配额复核：账户 GPU 使用量为 `3.48/30h`，剩余 `26.52h`；N07/N10 仍运行中。额度为账户汇总，不能拆分至各 kernel；目前无日志/输出工件，不能定位各自阶段。
- 14:29 CST：N07/N10 仍 `RUNNING`，logs 空；账户配额增至 `3.67/30h`，剩余 `26.33h`。无单 kernel 用量和阶段信息。
- 14:40 CST：N07/N10 分别运行约 59/64 分钟，仍无 logs/output；账户配额 `4.04/30h`，剩余 `25.96h`。N07 82/82 路径 dry-run 与 N10 38-cell 路径归一化审计复跑通过，均未改 Notebook。
## N09 后续进展（2026-12-06 22:12 CST）

- N09 v1 EOS audit 已在 Kaggle 私有运行完成：本机与远端输出 3 行硬标签逐项一致；本机默认与 Kaggle EOS 差异的概率敏感性已量化，见 `N09/local/EOS_PROBABILITY_AUDIT.md`。远端概率比较由 v2 诊断导出完成，v2 目前 `QUEUED`。
- 因此上文 10:07/10:12 的“N09 尚未推送、远端 EOS 未核实”仅是当时状态，不是当前状态。N09 仍缺目标 Stage A/精确训练源码，完整无泄漏集成 OOF 继续受阻；不重试 403 训练源。
- 遵守后续下载限制：N09 只挂 Qwen3 8B/14B 输入清单，本地所需分片约 36.75 GB，本轮未下载权重到本机；未挂载/下载 GLM 权重。
