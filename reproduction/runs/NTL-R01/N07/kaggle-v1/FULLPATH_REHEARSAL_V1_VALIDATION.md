# N07 Full-Path Rehearsal v1 验收

日期：2026-12-06。Kernel：`zhangjiaweii/ntl-r01-n07-fullpath-rehearsal-200` v1。状态：`COMPLETE`。本次只把 200 条固定随机种子的官方训练文本作为伪测试输入，所有结果均为 `NO_SCORE`。

## 验收结论

N07 的 namespaced 输入路径修复候选通过完整运行路径：基础 S10 集成、GLM-5.3 与 GLM-5.3-Flash 似然阶段、输出写入和额外 core parity 均完成。200 行最终 Parquet 的列为 `id, model`，200 个 ID 唯一、顺序与本机以 `train.sample(n=200, random_state=0)` 重建的伪测试行完全一致，18 个标签均合法。预测文件 SHA-256：`80e699324e959a1145cd1b2262921909b53519b5865851bab9073b40e447d94e`。

Kaggle 最终状态在 2026-12-06 15:32 查询为 `COMPLETE`。日志记录总墙钟约 6,778 秒（约 113 分钟）；最终单元在 parity 后完成，未发现 traceback、OOM、断言失败或 fatal/error 关键词。nbconvert 收尾阶段有两条 `SyntaxWarning`，未阻断运行。

## 阶段证据

| 阶段 | 结果 |
|---|---|
| S10 基础集成 | 11 个配置成员均有阶段结束日志；`s10_ensemble_s=4,007.7` 秒。包括 Q14V5、N14B、Q25-14、LL8V5、Q8V5、DeBERTa、CPU readouts、complementary、ATLAS、GSQ 双 T4、Native Q8 五折。 |
| GLM V1 | `status=applied`；200 条中选 60 条（覆盖 30%，达到至少 50 条门槛）。Flash 与 GLM-5.3 各处理 60/60；用时约 715.4 秒与 1,091.9 秒，V1 总用时 1,811.5 秒。 |
| V1 对预测的改动 | 相对 S10 基线，最终 200 行有 3%（6 行）变化；被选中的 60 行有 10%（6 行）变化。似然 member 与 S10 argmax 在入选行上相同的比例为 38.3%。这些是运行行为统计，不是真实标签准确率。 |
| GPU 并行 parity | Q8V5 和 LL8V5 各 6 个 adapter 的双 GPU 与单 GPU `max_abs_diff` 全为 0.0；两条 parity 均通过。 |
| 输出 | 200/200 行、ID 唯一且顺序相符，18 类标签合法；Parquet 写出完成。 |

V1 报告记录结束时仍有约 25,319 秒预算；这反映 60 行实测用时，不代表可将 200 行全部送入似然阶段，因为候选配置将覆盖上限固定为 30%。

从输出计数只能看到行为变化：GLM-5.3 标签由 8 条升至 13 条；Claude Fable、Claude Sonnet、Claude Opus 4.8、Kimi 分别净减 2、2、1、1 条，Claude Opus 5 净增 1 条，其余类别计数不变。尽管似然 member 在 60 条入选行上与 S10 的硬标签只一致 23/60（38.3%），最终只改写 6/200 条。训练输入本身不能提供可信标签评分，所以这些数字只用于理解 Stage2 的作用范围。

## 可复核工件

- `rehearsal-fullpath-200/output/v1/report.json`：实际覆盖数与两个模型的计时。
- `rehearsal-fullpath-200/output/v1/flash_timing.json`、`glm53_timing.json`：逐段计时与 `n_done=60`。
- `rehearsal-fullpath-200/output/v1/core_parity.json`：逐 adapter 最大差异。
- `rehearsal-fullpath-200/output/inference-logs/execution-contract.json`：实际模式、成员和资产版本。
- `rehearsal-fullpath-200/output/submission.parquet` 与 `output/ntl-r01-n07-fullpath-rehearsal-200.log`：最终输出和主日志。

这次证明 N07 full-path rehearsal 可在当前 Kaggle T4 环境运行完，不证明其分数、泛化能力或官方历史版本的成绩。输入来自训练集，不能拿它算准确率；正式评分仍需通过竞赛隐藏测试提交。
