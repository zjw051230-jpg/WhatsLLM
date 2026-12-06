# N02 Kaggle v1 输出与 smoke 核验

核验时间：2026-12-06 08:01 CST。Kernel `zhangjiaweii/ntl-r01-n02-repro` v1 状态为 `COMPLETE`。日志、诊断文件、smoke 日志、Notebook 生成的脚本和 `submission.parquet` 已下载到本目录 `output/`；远端没有被重推、重启或修改。

## 实际执行内容

- Notebook 在 13.0 秒记录 `FAST_COMMIT True`。`commit_diag.json` 报告 Python 3.13.15、PyTorch 2.11.0、CUDA 12.8、2×Tesla T4、sklearn 1.6.1、LightGBM 4.6.0。
- 两张 T4 合计约 29,823 MiB VRAM。GPU smoke 实际打开 `/kaggle/temp/v1-segs-flash/flash_iq3xxs-seg00-of-06-L0-8.gguf`，只运行 GLM-5.3 Flash 的第一个 `[0,8)` 层段（45 层中的 8 层），对 3 条无标签 test 文本共 397 token rows（1 条按上限截到 160）。`split-mid` 把这个分段切在两卡之间。日志记录加载 103.7 秒、计算 3.1 秒，3/3 文本完成，`state max |x|=17.2` 且无 NaN/超 fp16 范围值。
- 同一运行确认 6+19 个 GLM 分段与 CUDA 13 依赖可见，但 smoke 只执行了上面的单个 Flash 层段，不是全部 25 段的似然计算。
- Stage 2 用 synthetic likelihood 运行 PB115 头，得到有限 `(5,18)` smoke 输出；Stage 3 的 Residual/Guard/Typo/GPTTrio 也只跑了 3 条合成输入。Notebook 日志事件延伸到 407.97 秒。

这解释了短预览与完整推理的差别：大型 GGUF 文件是分段磁盘资产；两卡只在当前层段 smoke 中使用。总资产大小不等于同一时刻的显存驻留量，但本次也没有证据证明完整 25 段路径在 34 秒或 408 秒内运行完毕。

## 最终提交验收

远端 `submission.parquet` 有 3 行、`id/model` 两列，无空值，ID 唯一且顺序与官方 test 一致；标签均是已知类别。三个预测全为 `gpt-5.5`，与本机 `fast-commit-placeholder.parquet` 的 `id/model` 值完全一致。Parquet 容器 hash 不同，但表格值相同。

| gate | 结果 |
|---|---|
| 可见预览 parquet 合约与本机占位值 | PASS |
| 单段 GPU / 合成组件 smoke | PASS_WITH_KNOWN_RISK |
| 完整 N02 25 段 GLM + Stage1/Stage2/Stage3 预测复现 | INCONCLUSIVE |
| 有标签分数或竞赛评分重跑 | 本次未产生 |

提交文件 SHA-256：`ef94c7669e36a465bbd3e2dd8cf4905b5e1c2e51e18053a588cb56623086170a`。机器可读的检查、版本、输入哈希与关键日志事件见 [`output-validation.json`](output-validation.json)；复跑验收命令在 [`../local-assessment/validate_kaggle_output.py`](../local-assessment/validate_kaggle_output.py)。
