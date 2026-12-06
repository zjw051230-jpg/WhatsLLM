# N09 `new2` 高风格风险敏感性测试

日期：2026-12-06。此结果独立列示，不并入 `clean-new` 主检查，也不是竞赛分数。

## 数据与隔离

- 来源为 RohanExploit `passages_clean.csv` 的 `new2` split：144 条、8 个完整提示组、18 类。
- 对规范化回答执行与主检查相同的整组过滤：若有任一回答与官方 train 或 N09 `pool_v1` 精确重合则排除整组。本次与两处数据均为 0 条重合，8 组全部保留。
- 推理仅读取 `id,text`，真值留在独立的 `truth/labels.csv`。
- 输入 SHA-256：`3731609281b96599fe503bc542ad2c6572b6e9bff9e9f8521ea48a916b403aee`；真值 SHA-256：`e1d179ee9a2b939a1e2642367e7bb8343488ae50c20f4f607d5a0eb81f461ec3`。
- 数据审计显示这批提示按重建训练提示的风格生成，并存在明显风格风险。因此该样本只能回答“模型在这种来源下会怎样”，不能代表竞赛测试分布。

## 本机完整推理

M3 Max / MPS 上运行 N09 完整融合链：SVC 阶段 75 秒，8B 分支结束时累计 114 秒，14B 分支/全流程结束时累计 196 秒。相似文本聚类日志显示 144/144 条被纳入 twin-centered 分支；完整输出 144 行，ID 唯一、顺序与输入一致，标签均在 18 类中。

| 指标 | 结果 |
|---|---:|
| Accuracy | 0.4722 |
| Balanced accuracy | 0.4722 |
| Macro-F1 | 0.4676 |
| 提示组准确率范围 | 0.2778–0.6111 |

所有类别每组各一条，因此准确率和 balanced accuracy 相同。逐提示、逐类指标、输出哈希见 `metrics.json`。

对 8 个完整提示组另做 20,000 次整组重抽样：accuracy 的描述性 95% percentile 区间为 38.2%–54.9%，macro-F1 为 37.2%–54.3%；逐个留出一组后，剩余七组 accuracy 为 45.2%–50.0%。该区间只反映这批高风格风险样本中提示组组成的敏感性，不表示竞赛分布的不确定性。汇总和可复跑脚本见 `prompt_group_sensitivity.json` 以及 `../external-eval-clean-new/summarize_prompt_group_sensitivity.py`。

## 解释边界

此前 `clean-new` 的 5 组结果为 0.5333；本 `new2` 样本为 8 组、0.4722。二者提示来源、内容和风格不同，不能把 6.1 个百分点的差异归因于某个单一因素，也不应合并成一个分数。该差异提示 N09 对外部来源/提示风格可能敏感；要验证泛化，需要更多来源独立、prompt-disjoint 的完整组或竞赛隐藏分数。

准备脚本：`../prepare_external_eval_new2.py`。推理副本：`../run_n09_mps_external_eval_new2.py`。原始 Kaggle Notebook 和官方数据未修改。
