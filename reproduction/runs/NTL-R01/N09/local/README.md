# N09 本机 MPS 复现记录

目标是在 M3 Max 的 Apple Metal GPU 上执行 N09 完整推理，保留 Kaggle Notebook 的 SVC、Qwen3 截断主干、LoRA 合并、分层特征头、centered twin、对数概率融合和类别平衡逻辑。原始下载版与 Kaggle deployment 副本不修改。

最新训练边界、可信分数、无效尝试和运行状态见 [2026-12-07 本机复现状态报告](STATUS_REPORT_2026-12-07.md)。训练已按用户要求停止；完整目标 pool 的 8B Stage A 最后记录到 update 30，只有 update 1 checkpoint 可恢复，尚无正式 Stage A 权重。历史无效尝试仍隔离，本机完整推理与 SVC OOF 的证据保留在下文链接中。

## 输入与环境

- 本地数据：`reproduction/data/official/`、`reproduction/data/dahal/`。
- 独立环境：`reproduction/.venvs/ntl-r01-n09-mps/`；PyTorch 2.15.0 已确认 `torch.backends.mps.is_available() == True`，Metal 矩阵运算通过。
- 执行副本：`run_n09_mps.py`。相对 Kaggle 原码只改输入路径与 CUDA 设备调用，继续使用 fp16 与相同推理批大小。
- 基础模型从 Qwen 官方 Hugging Face 仓库按 commit 下载；本机副本仅保留 Notebook 实际实例化的层及 embedding/norm。Kaggle `/1` 清单中本机实际使用的全部 10 个 shard 名称和字节数均匹配；Kaggle API 未提供 shard hash，故字节级一致仍未证明。比对文件见 `outputs/kaggle_base_manifest_comparison.json`。
- pool、两套 adapter、heads 和 metadata 共 11 个文件的名称及字节数均匹配 Kaggle 当前 `nishantdahal/ntl-two-stage-lora` 清单；明细 `outputs/kaggle_lora_dataset_manifest_comparison.json` 的 SHA-256 为 `1ef20e68b0a130d74eaa333d406e6305fe17c5ae03be44b063c767c6c3a71845`。Notebook 未固定 dataset version，Kaggle 文件清单也未提供内容 hash，因此不能证明字节级相同或对应运行时历史快照。

## 进度

- `prepare_base_models.py` 根据两个 LoRA checkpoint 的 `keep` 值，为 Qwen3-8B-Base 保留前 24 层，为 Qwen3-14B-Base 保留前 27 层，并仅下载这些层所需 shard。
- 2026-12-06 05:16 起下载 8B 模型。首次 Hugging Face Xet 下载无数据进度后停止，改为禁用 Xet 的 HTTP 下载；随后观察到 shard 下载正常推进。
- 8B 与 14B 分支均在 MPS 上对公开 3 行测试样本 smoke 通过；两分支完整融合路径也已运行两次，输出相同。结果详见 `SMOKE_8B.md` 与 `FULL_LOCAL_INFERENCE.md`。
- 按 prompt 五折评估 SVC 成员，2,699 行均有一次 OOF 预测，overall accuracy `0.4364579474`，接近 Notebook 中约 `0.435` 的报告。详见 `SVC_OOF.md`。
- 核对官方 train 与 pool：精确或忽略大小写/空白的答案文本交集为 0，两侧也没有重复答案文本；但 prompt ID 格式不同，不能据此排除语义 prompt 重叠。详见 `SVC_OOF.md` 和 `outputs/pool_overlap_audit.json`。
- `outputs/submission.parquet` 保存全模型本地预测。公开 `test.csv` 只有 3 行且没有标签，不能从它得出竞赛分数；有标签验证需另用训练数据切分并重训 fold 专用 LoRA，避免把训练数据误报为可信验证分数。
- 两个隔离的外部小样本推理结果：`clean-new` 主检查与类别平衡消融见 [报告](external-eval-clean-new/REPORT.md)；高风格风险 `new2` 敏感性检查见 [报告](external-eval-new2-style-risk/REPORT.md)。两者均保持文本和真值文件分离，结果不得与官方分数或彼此合并。
- 完整路径与可信评分的缺口、LoRA Stage 2 泄漏边界、最短留出集方案及 Kaggle 运行路径见 [N09 完整评分路径审计](REPRODUCTION_PATH_AUDIT.md)。

## 可复现命令

```bash
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 \
  reproduction/.venvs/ntl-r01-n09-mps/bin/python \
  reproduction/runs/NTL-R01/N09/local/prepare_base_models.py

reproduction/.venvs/ntl-r01-n09-mps/bin/python \
  reproduction/runs/NTL-R01/N09/local/run_n09_mps.py
```
