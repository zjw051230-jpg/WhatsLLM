# N08 Stage 3 排版规则边界审计

日期：2026-12-06。只检查原始 Notebook cell 52 中从 `_typo_fixed = 0` 到写回预测前的排版过滤代码；未修改原 Notebook，也未用官方训练/测试文本计算失败频率或分数。

## 发现

Stage 3 按顺序修改 `P_final` 与 `current_preds`，但每道规则只修正当前违反的规则，没有在后续改写后重新检查此前约束。对原始代码块做两组合成概率试验，得到可复现反例：

1. 文本同时含带空格的 em dash 和弯撇号，初始预测为 `claude-opus-5`，概率质量主要在 Claude，少量在 `gpt-5.5`。第一道 spaced-dash 规则因 Claude 属于允许集合而不动；随后 curly-apostrophe 规则排除 Claude/GLM 并将预测改为 `gpt-5.5`，最终重新违反 spaced-dash 约束。
2. 同一复合文本，初始预测为 `gpt-5.5`，合成概率全部落在 `claude-opus-5`。spaced-dash 规则把预测改为 Claude；curly-apostrophe 规则随后把所有剩余概率置零。由于归一化代码只在概率和大于零时更新硬标签，最终概率总和为 0，硬标签仍为被禁止的 Claude。

这证明源码的顺序规则存在相互冲突和零质量边界；不能据此推断真实 Notebook 样本中出现频率、是否影响分数或最终输出是否合法。另有几处相同字符被重复写在 `or` 两侧（`' — ' or ' — '`、`'’' or '’'`、`'—' or '—'`），功能上只是重复检测；当前实现没有覆盖评论中未明确要求的其他弯引号字符，不据此自行扩大规则定义。

## 证据与复跑

- 原件：`original/name-that-llm-sibling-odds.ipynb`，cell 52 SHA-256：`d9ad64ffc76fcda1fbdfce650c9364386f8ba272aa84b99c996c7e8883fb32b7`。
- 审计脚本运行时从该 cell 按原文提取过滤循环；脚本校验 cell hash 后执行，仅传入合成概率。逐例结果在 `local-assessment/stage3_typography_synthetic_audit.json`。
- 复跑：

```sh
reproduction/.venv/bin/python reproduction/runs/NTL-R01/N08/local-assessment/audit_stage3_typography.py
```

该发现不改变当前 N08 Kaggle full-path rehearsal 源码；运行验收仍需查看 Stage 1/2/3 日志、`v1/report.json` 和 Parquet 工件。本次 rehearsal 使用官方训练文本，只能验证控制流，依旧 `NO_SCORE`。
