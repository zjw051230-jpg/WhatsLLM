# N02 本机 FAST_COMMIT 组件验证

检查日期：2026-12-06。原始 Notebook 未运行或修改；只抽取原始 smoke 单元并将临时/输出路径指向本目录。

## N02 FAST_COMMIT 实际做什么

短测试集触发后，cell 23 先写全为 `gpt-5.5` 的中间文件，但 Notebook 不会立即结束：

- cell 3 仍读取开放池和 matched-clean 数据、解析多组 base/adapters/native/GSQ 资源，并核对 Llama shards。
- cell 23 还会运行预拟合 `core_votes` 和 QwenTrio panel/corpus smoke。
- cell 34 用 PB115 的训练特征、合成 token score 运行 55% LR + 45% 五种子 LightGBM 的校准头 smoke。
- cell 36 用零 logits 做 Residual、fable-return 和 GPTTrio mix 的 CPU smoke；随后还要求 CUDA/Torch、Transformers、bitsandbytes、LightGBM 和 GSQ 离线 wheels 来写环境诊断。

这些步骤能暴露挂载和组件错误，但不运行 N02 主模型推理。当前最终 Parquet 仍是三条 `gpt-5.5`，不能把它算成预测成绩。

## 已在本机跑通的原始组件

### PB115 校准头 smoke

用官方 train 的 2,699 行及本地 PB115 的 54/61 维特征，按原 cell 30–32 和 cell 34 生成/调用 `v1_token_features.py`、`v1_stage.py` 与 `ll_model.json`。5 个待评分 ID 使用 Notebook 固定 seed `7` 生成的合成 score 数组；`fit_and_predict_pb115` 训练 LR 与 5 个 LightGBM 种子后，产生 `(5,18)` 的有限 log probabilities、marginal odds 和 `(5,18)` 的有限 hybrid delta。

校准参数 smoke 输出 `tp18=10.0141`、`w18=0.1498`、`tp3=5.2384`、`w3=0.2100`、`hybrid_alpha=0.45`。运行有 scikit-learn “feature names” UserWarning，但完成码为 0，shape 与有限值断言通过。所选 ID 可能属于模型训练数据、likelihood 是合成数据，因此**没有 held-out score**。

- 脚本：`run_fast_commit_pb115_smoke.py`
- 日志：`pb115_smoke.log`
- 清单：`pb115_smoke_manifest.json`（SHA-256 `5833f80ac49282d9b683ce1d38541b64d9e532037bd64a2dece55bbd6ca911ee`）
- 初始 FAST_COMMIT placeholder：`fast-commit-placeholder.parquet`，3 行，仍全为 `gpt-5.5`；SHA-256 `3aa69c1f90f17f3199dd5bb4e1637ee6ae89fbfc895c723af13905d863cc5d74`

### Residual / GPTTrio CPU smoke

按 cell 5 的 Residual 和 cell 22 的 GPTTrio 定义，执行 cell 36 的 FAST_COMMIT 分支（止于后面的 Kaggle CUDA/wheel 环境诊断）。对官方 train 拟合、对 3 行 test 以零 logits 做后处理，输出 `(3,18)` 且全有限；Claude/GPT/Gemini/GLM 家族 log-mass 最大误差分别为 `2.22e-16`、`2.22e-16`、`0`、`1.11e-16`。fable-return 长度为 3；GPTTrio 对 4 行均匀分数 smoke 返回 4 行。

- 脚本：`run_cpu_residual_smoke.py`
- 日志：`residual_smoke.log`
- 清单：`residual_smoke_manifest.json`（SHA-256 `f2259c0ef063d66a2a88e0207579df9a3e3e13b09a947bbae90a6fbeb64eae69`）

### NTL666 原始预拟合 `core_votes`

先核对来源，避免把同名但不同结构的 `nuridudak/ntl-svc-prefit-pool-v4n` 接错：N02 的 pinned asset 实际指向 `lightningv08/ntl-olmo2-native24-final-inference-assets/ntl666-cache-parts.json`。manifest 列出 5 个分片，总压缩包大小 `107,625,395` 字节；分片、归档大小、22 个 ZIP 项目、`COMPLETE` 标记和 provenance 均按 Notebook cell 3 的条件验证通过。Provenance 指向 open-pool v13 / `ntl-we-back-0-666` V14，池有 190,588 行，匹配样本 24,443 行。

从原 Notebook cell 10 原样抽取 `ntl660_readout.py`，仅移除 `%%writefile` 魔法行；用真实官方 test 的 3 条文本调用原始 `core_votes`，`svc4`、`tfidf`、`distort` 都输出有限的 `(3,18)` 分数。三条组件 top label 分别为 `claude-opus-4-8`、`gpt-5.5`、`gemini-3.1-pro-preview`。官方 test 没有真值，所以不产生准确率或 N02 最终提交。

缓存由 scikit-learn 1.6.1 保存。本机 1.8.0 首跑产生反序列化版本警告；换成隔离的 Python 3.12 / scikit-learn 1.6.1 环境后，输出 NPZ 与预测 CSV 的 SHA-256 和首跑完全一致，且警告消失。Provenance 还明确显示官方 2,699 行 train 被用于预拟合，因此不能用这个 cache 在官方 train 上报无偏分数。

- 下载的原始 manifest 和 5 个分片：`reproduction/data/n02-fast-smoke/asset-audits/`
- 还原缓存：`reproduction/data/n02-fast-smoke/asset-audits/ntl666-prefit/`
- 脚本：`run_ntl666_core_votes.py`
- 输出：`ntl666_test_component_predictions.csv`、`ntl666_test_component_votes.npz`
- 清单：`ntl666_core_votes_manifest.json`

### QwenTrio 配对数据与轻量文本诊断

用原 cell 22 的 `GPTTrio/QwenTrio` 数据读取和去重逻辑，在本机挂接两个公开数据集：pilot 有 348 行，锁定 panel 为 54 条唯一文本（6 个 prompt ID，每个模型各 3 个回答）；18-model corpus 中 GPT trio 有 300 个完整 prompt block。对官方 train 与锁定 panel 做原代码的大小写/空白规范化精确去重后仍保留 300 个 prompt，得到 900 条训练文本。

为检查数据和分类流程，另做了 character TF-IDF 3–5 gram 诊断，严格按 prompt ID 做 5 折分组验证：普通 TF-IDF balanced accuracy 为 `0.4844`，套用原 QwenTrio prompt-centering 公式为 `0.4500`。在 54 条锁定 panel 上，后者 balanced accuracy `0.3519`，且对 terra 有明显偏置。该结果只说明便宜的字符特征不够稳；原 Notebook 使用 q8v5 Qwen3-8B reader hidden states，因此这些 TF-IDF 数字**不是 N02 的模型成绩，也不验证 QwenTrio 专家是否能提升完整模型**。

- 原始数据和去重路径 smoke：见 `gpt_trio_text_diagnostic.json`
- 脚本：`run_gpt_trio_text_diagnostic.py`
- 评估数据集 README SHA-256、CSV/Parquet SHA-256 均写入 JSON 清单

- 脚本：`run_cpu_residual_smoke.py`
- 日志：`residual_smoke.log`
- 清单：`residual_smoke_manifest.json`（SHA-256 `f2259c0ef063d66a2a88e0207579df9a3e3e13b09a947bbae90a6fbeb64eae69`）

## Kaggle 与完整复现状态

`zhangjiaweii/ntl-r01-n02-repro` v1 仍为 `QUEUED`；最近 GPU 配额为已用 `0.00h`、剩余 `30.00h`，没有可取日志/输出。核对后确认 Kaggle 资源包确实含 `ntl666-cache-parts.json` 及 5 个版本 13 分片；没有发现此前担心的预拟合资源挂载缺失。远端任务启动后仍要核对实际挂载和日志。N02 的多读者、GSQ、Native Q8 和 GLM likelihood 仍没有本机/远端完整运行证据；作者声称分数没有独立验证。

PB115 环境为 Python 3.12.13、NumPy 2.3.5、pandas 2.3.3、scikit-learn 1.8.0、LightGBM 4.6.0；NTL666 另有 Python 3.12 / scikit-learn 1.6.1 隔离环境。可复跑命令见各脚本注释/报告。


## 全路径私有 rehearsal 包（2026-12-06 09:50 CST）

已准备 `deploy-rehearsal/`：cell 3 注入 200 条固定随机 train-text 查询，让原 FAST_COMMIT 门槛关闭；Stage1/PB115/Stage3 原预测代码不变。V1 上限 40%，最多处理 80 行，超过 50 行最低门槛。当前未推送/运行；只用于 NO_SCORE 全流程时长验证。见 `local-assessment/fullpath-rehearsal-package-audit.json`。

## 200 行 Kaggle full-path 运行（2026-12-06）

该候选现已在 Kaggle 完成，专用验证器检查 36 项全部通过。200 行官方训练文本进入原预测链路，Stage1 无模型成员失败；PB115/V1 选择并完成 80 行，Flash 的 6 段和 GLM-5.3 的 19 段都完成且无 shrink；Stage3 和最终 Parquet 契约通过。完整日志约 3,899.7 秒，Stage1 约 2,399.2 秒，V1 约 1,475.3 秒。最终 200 个 ID 与固定 train sample 对齐，远端回拉 Notebook cell source 与本地候选一致。

产物位于 `../kaggle-v1/rehearsal-fullpath-200/`，验收脚本和 JSON 分别为 `validate_fullpath_rehearsal.py`、`fullpath-rehearsal-validation.json`。这只是工程路径与耗时验证，训练文本不用于自评分，结论保持 `PASS / NO_SCORE`。
