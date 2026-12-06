# N08 Kaggle v1 运行与输出验收

检查时间：2026-12-06 08:20 CST。Kernel `zhangjiaweii/ntl-r01-n08-compat` 状态 `COMPLETE`。下载了完整日志、`submission.parquet`、proof、最终校验文件和运行时生成的辅助文件。

## 输入挂载与运行证据

- 输入预检报告 `sources checked: 35 absent: []`、`models checked: 9 missing: []`，共列出 `/kaggle/input` 下 1,783 个文件。一个可选的 `ntl_generated*.csv` 模式没有匹配项，Notebook 将其标成 optional，并未阻断运行。
- `FAST_COMMIT True`，共运行约 467.3 秒。日志显示载入 SVC pool 245,586 行，外部与 matched-clean 样本各 24,443 行。
- `core_votes` 对 3 条公开文本运行 `svc4/tfidf/distort` 读出 smoke；它们没有替换最终预测。**没有 N08 PB115/Stage3 smoke 证据**，这两个评分后处理阶段没有运行。
- `ntl-segrun` 校验 runner SHA 与 CUDA 13 库，检测到 6 个 Flash 和 19 个 GLM-5.3 分段。随后只对一段 Flash `[0,8)`、45 层中的前 8 层执行 GPU smoke：3 条文本、397 token 行，1 条截断到 160 token；两个 CUDA 设备都参与分片。加载 177.0 秒，计算 3.3 秒；日志未报 NaN 或 fp16 溢出。其余分段没有完整解码。

## 输出检查

`submission.parquet` 有 3 行、`id/model` 两列。ID 唯一，顺序与官方公开 `test.csv` 一致，无空值，标签都在官方训练类别中。Kaggle `variant-proof.json` 和 `final_verification.json` 的 SHA 都与下载的 Parquet 一致。逐行预测也与从 N08 cell 39 的真实 FAST_COMMIT 分支在本机生成的占位表一致：

| id | model |
|---|---|
| `00353fb1c541` | `gpt-5.5` |
| `005f5a9a6139` | `gpt-5.5` |
| `0062a53d5487` | `gpt-5.5` |

- Kaggle Parquet SHA-256：`ef94c7669e36a465bbd3e2dd8cf4905b5e1c2e51e18053a588cb56623086170a`，本机下载后为 1,682 bytes。
- 该 SHA 与 N02 的 Kaggle FAST_COMMIT 输出相同，进一步说明这两个输出是共享占位预测，不是彼此独立的方案评分。
- 自动验收脚本 `../local-assessment/validate_kaggle_output.py` 的所有 11 项检查通过，结果保存在 `output-validation.json`。输出值相同但 Parquet 字节不必与本机 pandas 写出的占位文件相同。

## 结论

- 可见预览工件：`PASS`。
- 来源挂载与单段 GLM Flash GPU smoke：`PASS_WITH_KNOWN_RISK`。
- **完整 N08 推理：`INCONCLUSIVE`。** FAST_COMMIT 写入三个固定 `gpt-5.5` 标签；没有运行完整 ensemble、完整 25 段似然推理或有标签评分。该 Kaggle v1 不是比赛分数。
