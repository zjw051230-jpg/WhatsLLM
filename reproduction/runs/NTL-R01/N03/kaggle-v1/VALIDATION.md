# N03 Kaggle v1 输出核验

核验时间：2026-12-06 07:58 CST。Kernel `zhangjiaweii/ntl-r01-n03-repro` 状态为 `COMPLETE`。通过 Kaggle CLI 下载了 v1 输出到本目录 `output/`，未修改、重启或重新推送远端 Notebook。

## 运行证据

- 日志显示 Kaggle 上 `KaggleInputs.check()` 找到了 47 个来源挂载、6+19 个 GLM 分片以及 PB115 文件。
- `variant-proof.json` 标记 `variant=v49-baseline-inputs-swapped`、`visible_preview=true`、`rows=3`。测试样例只有 3 行，因此这是 FAST_COMMIT 可见预览，不是完整 GLM 似然推理；日志也没有 GLM 分段解码、Stage2 或 Stage3 的执行记录。
- Kaggle 输出包含 `submission.parquet` 与 `variant-proof.json`。proof 中的 SHA-256 `8ec476c35b6824a1dbb7745ec4bc2308cd40d2d4d758e82ef4e69042159dbed3` 与 parquet 文件字节哈希相符。

## 输出验收

| 检查 | 结果 |
|---|---|
| schema 为 `id, model`，3 行，无空值 | PASS |
| ID 唯一，且顺序与官方可见 test 完全一致 | PASS |
| 预测标签来自官方 train 类别集合 | PASS |
| 远端 proof SHA 与提交 parquet 字节一致 | PASS |
| `id/model` 值与本机 FAST_COMMIT 预览逐行一致 | PASS |

预测为 `00353fb1c541 → gemini-3.6-flash`、`005f5a9a6139 → gpt-5.6-sol`、`0062a53d5487 → gemini-3.7-flash`。本机与远端 Parquet 容器字节哈希不同，但行值完全相同。

**Kaggle 预览产物 gate：PASS。完整 N03 复现：INCONCLUSIVE。** 没有有标签的 Kaggle 评分，也没有执行完整 GLM likelihood、PB115/S10 融合或 Stage3；附件挂载成功只说明文件可见。

可复跑校验脚本：[`../local-assessment/validate_kaggle_output.py`](../local-assessment/validate_kaggle_output.py)。机器可读检查与哈希在 [`output-validation.json`](output-validation.json)。
