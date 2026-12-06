# NTL-R01 运行时间与资源观察

整理时间：2026-12-06 18:12 CST。依据已完成的 N07、N08 Kaggle rehearsal、N02 公共 Notebook 的 v79/v111 页面与输出，以及当前活跃的 N02/N10 rehearsal。用于区分单段 smoke、Notebook 保存运行和 competition rerun 全流程；本地 200 行 rehearsal 仍标为 `NO_SCORE`。

## N07 的“约 34 秒”实际覆盖范围

N07 full-path rehearsal 的主日志包含一段约 33 秒的启动 smoke：输入 3 条文本，只跑一个模型的 `[0, 8)` 层分段（该模型共 45 层），记录的模型载入时间为 29.5 秒、计算时间为 3.4 秒。它验证分段推理二进制、CUDA 库与基础 GPU 路径能启动；它不是 200 行 full-path，也没有运行全部模型或两阶段融合。

N07 的 32.9 秒与用户提到的“2 张 T4、约 34 秒”很接近，但目前仍没有那条展示的确切链接或运行编号，所以不能把它们认作同一运行。对照 N02 的公开历史版本后，可以确认这种几十秒的数字适合描述单段启动 smoke，不能据此推断完整推理完成。

## N02 公共 Notebook 的短时运行范围

公开 Notebook [0.730+ | Residual Sibling Gating + PB115 Hybrid](https://www.kaggle.com/code/ozertuu/0-730-residual-sibling-gating-pb115-hybrid) 的页面显示：历史最佳版本 v79 标注 Public Score `0.730`，该版本日志为 `285.8s`、`GPU T4 x2`，输出 21 个文件、共约 425 KB。它不是页面上显示的 34 秒。

v79 保存的 Notebook 输出显示 `FAST_COMMIT=True`，跑的是 3 条文本的交互 smoke：Stage 2 的 `ntl-segrun` 只处理一个 `[0,8)` 层段（日志给出的总层数为 45），报告 load `26.3s`、compute `3.3s`；PB115 用合成分数做 `(5,18)` 形状检查，Stage 3 与最终 schema 也只检查 3 行占位输出。该约 30 秒属于单个小范围 smoke，不是整份预测；全 Notebook 保存运行的日志总时长是 285.8 秒。

v79 的说明写明：交互/公开保存走 `FAST_COMMIT=True` 快速检查，`FAST_COMMIT=False` 的 competition rerun 才走完整 Dual-T4 路径。当前公开页 v111/112 的 Logs 则显示 9.0 秒、`Accelerator None`、输出 0 B，同样只是普通提交运行，不能作为 GPU 全流程计时。页面历史最佳分数、普通保存运行日志和隐藏 competition rerun 是不同证据，需要分开记录。

因此，目前没有证据证明完整 0.730 Notebook 能在 34 秒内完成。接近 30–34 秒的输出对应 3 条文本和一个层段 smoke；更可靠的完整工程时间证据仍是 N07 的 200 行全路径 `6,778s`，N02 自己的 200 行 rehearsal 还在运行。

## 完整路径的实测时间

N07 同一候选随后用固定的 200 条官方训练文本完成了全路径 rehearsal，Kaggle 记录的总墙钟为 6,778 秒（约 113 分钟）。输入只用于工程链路验收，结果为 `NO_SCORE`。

| 阶段 | 行数/覆盖 | 实测时间 | 说明 |
|---|---:|---:|---|
| S10 基础集成 | 200 行、11 个成员 | 4,007.7 秒 | 包括多个核心读者、CPU readouts、complementary、ATLAS、GSQ 双 T4、Native Q8 五折 |
| V1 似然阶段 | 60/200 行 | 1,811.5 秒 | Flash 715.4 秒，GLM-5.3 1,094.5 秒；30% 覆盖是 Notebook 的配置上限 |
| Core 双卡/单卡 parity | Q8V5、LL8V5 各六个 adapter | 932.7 秒 | 四次测量合计；六个 adapter 的双卡/单卡 `max_abs_diff` 均为 0 |
| 启动与其它收尾 | — | 约 26 秒 | 由总墙钟减去上面有明细的阶段得到 |
| **全 Notebook** | **200 行** | **6,778 秒** | **完整运行路径，不含任何准确率结论** |

上述阶段求和约 6,752 秒，与总墙钟相差约 26 秒。Notebook 先后跑多个成员和诊断阶段；两张 T4 表示特定阶段并行使用两块 GPU，不表示同一时刻把所有挂载模型同时放进显存。

## 显存与磁盘体积不是同一个量

- N02 的静态资产审计数到 25 个 3-bit IQ3_XXS GGUF 分段文件，总计 `395,698,802,464` bytes（`368.52 GiB`）。源码通过 `ntl-segrun` 逐层段调用，把中间状态写到磁盘后再继续下一段；它根据 GPU 数量决定是否加 `--split-mid`。源码给 Stage 1 最长约 7 小时，Stage 2 总截止约 8.85 小时，并按实测速度缩小似然行数。该时间是代码设置，不是本次实测；N02 的 full-path 候选仍待 Kaggle GPU 槽。
- 这解释了为什么 300+ GiB 的模型资产可以作为磁盘挂载而由两张 T4 分段处理：磁盘文件总量不需要同时常驻显存。N02 全路径尚未实跑，因此它的实际耗时、显存峰值和是否按计划覆盖仍待 Kaggle 日志验证。
- V1 将 Flash 和 GLM 权重切成 6 与 19 个 GGUF 分段文件，按层区间运行；200 行 rehearsal 实际只对 V1 选中的 60 行执行两种似然模型。
- N07 的 GLM-5.3 双卡日志报告模型缓冲约 7,261 MiB + 8,318 MiB，80/80 层已卸载到两张 CUDA 卡。这个数是该模型分段推理时的 GPU buffer，不包含其他阶段，也不代表整个 Kaggle `/kaggle/input` 挂载目录大小。
- Kaggle 输入目录可以挂载多个数据集和模型文件；磁盘中所有版本、分片和旁路资产的总大小，不能直接当作显存需求。必须逐成员核对实际打开的权重、量化格式、分片策略和运行日志。

## N07 与 N08 目前能比较什么

- N07 以 200 行、11 个 Stage 1 成员、V1 与额外 parity 完整跑通，约 113 分钟；
- N08 以 200 行完成 Stage 1、60 行 V1、Stage 3 和最终输出，约 95 分钟。但 N08 的 `comp_stack` 因 checkpoint resolver 错选 config-only 目录而失败并被跳过，因此它是 `PASS_WITH_KNOWN_RISK / NO_SCORE`，不能说全部原始成员已复现；
- 因成员集合、修复与额外诊断阶段不同，二者时间只说明这种全路径工作量是小时量级，不能据此推算同一方案的速度排名。

## 结论边界与后续记录规则

1. 约 34 秒的 smoke 不能替代完整推理验收；逐次记录行数、执行成员/层范围、模型和依赖是否已缓存、阶段耗时、输出覆盖及最终状态。
2. 完整 rehearsal 的训练样本与预拟合资产可能重叠，因此即使推理、parity 和输出契约全通过也仍标 `NO_SCORE`。
3. 2026-12-06 18:12 CST，N02 与 N10 fullpath rehearsal 均为 `RUNNING`；普通日志仍无正文，18:08 output 快照无文件。等终态后用返回工件按各自验收门处理，不把静默日志或运行时长当作失败。

## 可复核来源

- N07 主日志：`N07/kaggle-v1/rehearsal-fullpath-200/output/ntl-r01-n07-fullpath-rehearsal-200.log`（smoke 的 `time≈226.9s` 事件；3 条文本、8 层分段、载入/计算时间）。
- N07 V1 结构化计时：`N07/kaggle-v1/rehearsal-fullpath-200/output/v1/report.json`、`flash_timing.json`、`glm53_timing.json`。
- N07 分片与 GPU 使用：`N07/kaggle-v1/rehearsal-fullpath-200/output/v1/flash_run.log`、`glm53_run.log` 及 `inference-logs/execution-contract.json`。
- N07 完整验收：`N07/kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md`。
- N08 完整验收：`N08/kaggle-v1/FULLPATH_REHEARSAL_V1_VALIDATION.md`。
- N02 磁盘资产规模与分段执行设计：`N02/REPORT.md`。
- N02 公共版本 smoke 与双卡 UI 证据：`N02/kaggle-v1/PUBLIC_RUN_TIMING_AUDIT.md`。
