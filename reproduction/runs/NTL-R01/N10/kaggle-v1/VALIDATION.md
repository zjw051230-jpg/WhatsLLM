# N10 Kaggle v1 运行与输出验收

检查时间：2026-12-06 10:43 CST。私有 kernel `zhangjiaweii/ntl-r01-n10-compat` v1 状态为 `COMPLETE`。Kaggle 输出日志最长事件时间为 358.55 秒；日志、Parquet 和辅助源码已下载到 `output/after-queue-run-2026-12-06/`。

## 本次运行实际覆盖

- 日志在约 12.75 秒处报告 `FAST_COMMIT True`。因此此运行走公开三行快速提交分支，未运行完整 N10 集成预测。
- `ntl-segrun` 对 GLM runner 与 CUDA 13 库的检查通过，清单识别 6 个 Flash 与 19 个 GLM 分段。只执行 Flash 第 0 段 `[0,8)`（45 层中的前 8 层）：3 条文本、397 token 行、3/3 文本处理；加载 25.5 秒、计算 39.9 秒。没有完整运行 25 个似然分段。
- 日志里几次 `ggml_cuda_init` 报告 CUDA driver/runtime 版本不兼容；后续独立的 `ntl-segrun` CUDA 13 单段 smoke 却成功。故此 smoke 只证明指定 runner/分段路径能执行，不能推断所有 GGML loader 路径都兼容。
- PB115 合成端到端 smoke 输出形状 `(5, 18)`：`tp18=10.0140681479`、`w18=0.1497892742`、`tp3=5.2384205701`、`w3=0.2290766814`、`hybrid_alpha=0.5`。这些为合成输入结果，不是模型精度。
- 日志出现 `Residual, All-GLM-Out Guard & Typographic Invariants commit smoke ok: 3`。源码显示 FAST_COMMIT 的 `else` 分支只检查 Residual 对 3 行零 logits 输入产生有限值，并检查 `fable_return` 返回长度；没有运行 sibling odds、实际 GLM guard 转换、排版修正、收缩词处理或冲突去重。详细边界见 [N10 Stage 3 审计](../POSTPROCESSING-AUDIT.md)。

## 输出验收

`submission.parquet` 有 3 行、`id/model` 两列；ID 唯一、无空值、顺序与官方公开 `test.csv` 相同，标签属于官方训练集类别。三行标签全部是 `gpt-5.5`。该值来自源码 `FAST_COMMIT` 占位逻辑，而不是 N10 的预测。

| id | model |
|---|---|
| `00353fb1c541` | `gpt-5.5` |
| `005f5a9a6139` | `gpt-5.5` |
| `0062a53d5487` | `gpt-5.5` |

下载产物 SHA-256：

- `submission.parquet`: `ef94c7669e36a465bbd3e2dd8cf4905b5e1c2e51e18053a588cb56623086170a`（1,682 bytes）
- `kernel.log`: `cfe352d250d4809e68868de32cc87233a09608df182a7934a3c45b3434f4338d`
- `ntl-r01-n10-compat.log`: `f17f47bd882a57cdeb451c15db2203b1107e41f1e53ec5a66b4ecee704e5d885`

Parquet 的 SHA 和逐行值均与 N02、N08 的快速预览产物相同。这证明三份远端文件是共享的固定占位输出，不是三份方案预测相同的证据。可复跑验收脚本 `validate_output.py` 通过全部 11 项检查，机器可读结果在 `output-validation.json`。

## 结论

- 可见预览文件：`PASS`。
- 指定组件 smoke：`PASS_WITH_KNOWN_RISK`；GLM runner 单段 GPU 与 PB115 合成头 smoke 通过，但 GGML loader 有 CUDA driver/runtime 警告。Stage 3 只有基础 Residual/helper 检查，不能视为 Stage 3 不变量通过。
- **完整 N10 复现：`INCONCLUSIVE`。** 没有运行完整 ensemble、完整 GLM 似然、真实 test 的 PB115/Stage 3 融合或有标签评分；没有比赛分数。此 v1 的 `COMPLETE` 只表示 Kaggle Notebook 进程结束。
