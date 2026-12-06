# N02 公共 Notebook 运行时长核对

核对时间：2026-12-06。来源是 Kaggle 页面、版本 79 的已保存 Notebook 输出，以及当前版本 111 的 Logs 页面。该记录解释公开页面的不同时间，不把公开分数当成本地复现成绩。

来源：[0.730+ | Residual Sibling Gating + PB115 Hybrid](https://www.kaggle.com/code/ozertuu/0-730-residual-sibling-gating-pb115-hybrid)

## 观察到的运行

| 版本/运行 | Kaggle 页面证据 | 含义 |
|---|---|---|
| v79 历史最佳版本 | Public Score 0.730；日志 `285.8s`、`GPU T4 x2`；21 个输出文件、约 425 KB | 不是 34 秒。页面保存的 Notebook 输出仍是快速 smoke，不能把这条 285.8 秒日志直接等同于隐藏竞赛 rerun 的完整推理时间。 |
| v79 Notebook 保存输出 | `FAST_COMMIT=True`；3 条查询；Stage 2 的 `ntl-segrun` 只跑 `[0,8)` 一个层段，记录 load 26.3s、compute 3.3s；PB115 用合成分数检查 `(5,18)`；Stage 3/schema 检查 3 行 | 约 30 秒覆盖单段 smoke，不代表全部模型、全部 45 层或最终全量推理。 |
| 当前页面 v111/112 | Logs 显示 9.0s、`Accelerator None`、输出 0 B | 普通保存运行，没有 GPU 证明，也不是 full-path 时间。 |

v79 页面说明明确区分两种模式：交互/公开保存时 `FAST_COMMIT=True`，只运行组件 smoke；competition rerun 时 `FAST_COMMIT=False`，才进入完整 Dual-T4 inference。页面标注的历史最佳分数与普通保存日志不是同一类证据。

## 对“2 张 T4、34 秒”的判断

当前没有找到完整 Notebook 34 秒完成的证据。最接近的本地观测是 N07 全路径运行日志中的约 32.9 秒 smoke（3 条文本、单个层段）；N02 v79 的公开输出也有约 29.6 秒单层段 smoke。用户提到的 34 秒很可能是相同类型的短测试，但缺少确切链接或运行编号，不能确认来源。

这解释了“大附件”和“GPU 显存”的差异：挂载磁盘中可有数百 GB 分片；一个 smoke 只处理一个模型层段，不能说明完整系统已把所有文件载入显存或已跑完全部模型。N02 的完整 200 行 Kaggle rehearsal 仍在运行，只有完整日志、阶段产物和输出验收回来后，才能报告其实际全路径耗时。

## 复现边界

- v79 页面公开分数为 Kaggle 页面标注，本文没有重算或独立验证该分数。
- N02 的本地/私有 Kaggle rehearsal 用固定官方训练文本，只做工程链路验证，保留 `NO_SCORE`。
- “单段 smoke 通过”不能替代数据覆盖、所有成员执行、输出契约和可信标签评估。
