# N01 全流水线、运行门槛与轻量验证

审计日期：2026-12-06（Asia/Shanghai）  
审计对象：`source/latest/` 中未指定版本号拉取的 Notebook；SHA-256 `79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999`。它不是受限的 V22（scriptVersionId `375920774`）。历史版 CLI pull 返回 403，SDK 版本查询返回 404；不把 latest 说成 V22。

## 推理路径

| 阶段 | 原 Notebook 的工作 | 实际门槛和回退 |
| --- | --- | --- |
| 运行模式 | cell 1 用 `FAST_COMMIT = (KAGGLE_IS_COMPETITION_RERUN 未设置) 且 (test 行数 < 50)` 选择路径；完整初始化和模型推理单元都受 `not FAST_COMMIT` 保护。 | 本地 3 行样例、普通私有 Kernel push 都进入快速预览；竞赛评分重跑的环境变量让它进入完整路径。`V1_REHEARSAL_N=0`，没有启用自带训练集抽样排练。快速路径还会检查声明的输入 slug 是否已挂载，但不会载入 reader 权重。 |
| 依赖和磁盘准备 | 完整路径定位官方数据、35 组数据集和 9 组模型资源；在 `/kaggle/temp` 重建 190,588 行 prefit SVC/TF-IDF/distortion 资源；把 Llama 3.1 8B 复制至 `/tmp`；校验 PB115、DeBERTa、Qwen adapter、native/GSQ 目录和离线 wheel。 | 这些资源必须在 Kaggle 输入挂载齐全。仅本机已有的截断 Qwen3 底座不能替代整套模型和训练附件。 |
| S10 主预测 | `infer.py` 汇总 Qwen3 14B/8B reader、Llama 3.1 8B、Qwen2.5 14B、DeBERTa 和 adapter heads；主 reader 最大序列长度 384，配置 batch 为 8 或 16。并行计算 prefit、cluster/embedding 等辅助证据。Notebook 生成 `comp_stack.py`，但主调用传 `--comp_w 0.0`，不会使用该 comp stack 权重。 | 运行必须用 CUDA；reader 代码检查每张 GPU 在前向后至少留 1 GiB。batch/OOM 路径会降级或重试。MPS 探针通过不代表这些 reader 可在本机运行。 |
| Native 和 GSQ 补充 | Qwen embedding 产生文本邻组；native Q8 Qwen reader 合并 5 个 fold，share `0.40`、`native_min_agree=0.35`。另启动隔离 GSQ worker 对 Qwen3.8-27B GSQ3 做相似度/分类补充，share `0.0325`、最低一致度 `0.30`。 | GSQ worker 断言单张可见 CUDA GPU、设备能力至少 SM 7.5。总主阶段截止为开始后 7h；GSQ 最迟在 4.5h 处停止启动且单独 timeout 为 5,400 秒。没有达到一致度则拒绝应用 GSQ。 |
| V1 GLM 似然 | 完成 S10 logits 后，`ntl-segrun` 分别对 GLM-5.3-Flash 和 GLM-5.3 做因果似然评分；结合 54 个行级 GLM 特征和 61 个 token 对齐 PB115 特征，使用似然模型调整 GLM 家族预测。`alpha=0.50`，最多覆盖 40% 行，按预测不确定度/似然优先级选行，并启用 shrink；`seq_batch=8`、不 pack、不 prefetch。 | 需要 25 个 GGUF 分片、Triton/CUDA 13 runner 和 PB115 训练资产。最少要成功评分 50 行；总截止为 Notebook 启动后 8.8h、预留 180 秒。更改超过全部预测的 25% 会以 sanity error 失败；时间或覆盖不足则回退到 S10。 |
| 家族与格式后处理 | latest 增加 Qwen GSQ3 确认的 GPT sibling 更新：GLM 家族概率质量保持不变，只有邻近的 GPT sibling 赔率变化；随后应用文本邻居 family residual 和排版不变量过滤，输出 `/kaggle/working/submission.parquet`。 | 小于 4 行时 GPT family update 早退。`sibling_agreement` helper 有定义但没有被调用；实际 GSQ/Qwen 确认通过 `family_channels` 传入 family update。 |

## 资产、内存与时间关键点

- **大模型附件**：官方 metadata 声明 27 个 dataset、10 个上游 Kernel、9 个模型来源。三项 GLM 数据源有 6、10、9 个分片，共 25 个 GGUF；依赖清单记录的总大小约 395.7 GB。本机没有这些分片，也没有完整 reader/adapter/GSQ 资产或 `ntl-segrun` 和 CUDA 13 `.so`。
- **本机可用缓存**：官方训练集 2,699 行、公开测试集 3 行，数据目录约 35 GB；模型缓存仅有 N09 用的 Qwen3 8B 24/36 层、14B 27/40 层，不能替代 N01 的目标 reader 组。PyTorch 2.15.0 的 MPS 可用，CUDA/Triton 不可用。
- **显存**：Notebook 的实际约束是 CUDA/T4 路径、reader batch 8/16 和前向后保留至少 1 GiB 显存；GSQ 另需一张 SM 7.5+ 可见 GPU。当前没有真实 GPU 峰值测量，不能仅凭代码估算或声称模型在本机可容纳。
- **似然时间估算**：Notebook 的成本模型按 160,097 行估算 Flash `638.4 + 0.01172×行数` 秒（约 42 分钟）和 GLM-5.3 `1325.7 + 0.019489×行数` 秒（约 74 分钟）。这是 runner 的选择预算模型，不是本次实测。平台 kernel 上限 9h；源码以 `RUN_LIMIT_S=7h` 作为 reader 辅助阶段的 deadline 基准，并为 V1 设置从 Notebook 启动计时的 8.8h 截止，不能把预算值等同于已实测的硬运行时长。
- **3 行路径**：即便人为跳过 FAST_COMMIT，V1 的 `int(0.40×3)=1` 行上限仍小于 50 行门槛，V1 会回退 S10；这既不能复现 V1，也不是竞赛隐藏测试。

## FAST_COMMIT 的实际结果与验收含义

快速路径初始写入 `gpt-5.5` 占位表；Notebook 末尾 cell 34 随即用 2,699 行官方训练文本训练字符 n-gram TF-IDF + `LinearSVC(C=1, random_state=113)`，覆盖预览预测。该分支不加载 N01 模型，不运行 S10、GSQ、GLM likelihood 或完整后处理。cell 25 中意图运行 prefit `core_votes` 的 FAST smoke 被放在外层 `if not FAST_COMMIT` 里面，FAST 时不可达。最终 `variant-proof.json` 的 `variant='gpt-confirmed'` 不代表完整模型已经执行。

快速和完整路径最终都检查 `id/model` 两列、行数与 ID 顺序、唯一 ID、非空标签和标签范围，并写 hash proof。这是格式/执行路径证明，不是精度验收。当前原 Notebook outputs 为空；没有本机完整模型 logits、隐藏测试结果或分数。受限版本不是 latest 的事实由 source 哈希和 `manifest.json` 固定。

## 已运行的最小原逻辑组件

运行命令（仓库根目录）：

```bash
reproduction/.venvs/ntl-r01-n09-mps/bin/python reproduction/runs/NTL-R01/N01/minimal_cpu_component.py
```

该脚本校验 Notebook SHA 与 cell SHA 后执行原始 cell 34。2,699 行训练、3 行公开样例预测耗时 3.881 秒；生成 [local-fast-path.parquet](local-fast-path.parquet)，3 行均符合 ID 顺序、唯一性和训练标签集合。输出计数为 `gemini-3.6-flash:1`、`gpt-5.6-sol:1`、`gemini-3.7-flash:1`，文件 SHA-256 `6600b87e19f866918ffb3bbe33aabec919b68e9d18d2c319272b4db100f5c99d`。详细输入哈希、环境和边界见 [minimal-cpu-check.json](minimal-cpu-check.json)。

**组件状态：PASS_WITH_KNOWN_RISK。完整 N01/V22 或 latest 复现状态：INCONCLUSIVE。** 本次无模型评分、无隐藏测试推理、无正式竞赛提交。

随后对 cell 34 的同一字符级 TF-IDF + LinearSVC 参数做了 5 组 `prompt_id` 分组 OOF，词表每折仅在训练组上拟合。18 类 accuracy/balanced accuracy 均值为 0.2939/0.2938、macro-F1 为 0.2839；这是可解释的低成本本地参考线，不代表 N01 主系统或 V22。完整方法、输入 hash 与限制见 [`local-assessment/CHAR_SVC_GROUP_CV.md`](local-assessment/CHAR_SVC_GROUP_CV.md)。

该基线的主要错分集中在相近模型名：前六个混淆中四个为 Gemini Flash 近邻型号互相误判，均在五个切分重复出现；`glm-5.3` 和 `glm-5.3-flash` 的平均召回较低。可以据此提出“家族内赔率/似然校正可能针对这类错误”的待验证假设，不能把它当作 N08 sibling-odds 有效的证据。逐类明细在 `local-assessment/char_svc_group_cv_error_analysis.json`。

## 远端下一步门槛

私有部署目录已备好但未推送。最近一次只读平台记录（06:24 CST）显示 N02/N03 任务处于 `QUEUED`；父任务确认两个 Kaggle GPU 槽位仍满。本轮没有再查询或改动队列。恢复完整远端执行前，至少要有可用 GPU 槽位、全部模型/数据附件挂载成功，以及能使私有重放显式避开 FAST_COMMIT 的可审计 rehearsal harness。单独 `kaggle kernels push` 配合当前 3 行 test 会得到 CPU 预览结果；不能将其作为原模型运行。不得把格式 proof 或预览行结果记为分数复现。

**状态刷新（2026-12-06 07:14 CST）**：N02/N03 仍为 `QUEUED`，输出读取无日志或预测文件；GPU 已用 0.00/30h。N01 没有推送或排队。本机最新验证只覆盖本报告中的原 cell34 CPU SVC 预览。

## 与 N03/N05 的预览交叉核对

N01 cell 34、N03 cell 31、N05 cell 40 的源代码 SHA-256 完全相同，三份公开样例 `id/model` 预测逐行相同。因此该快速预览是三本 Notebook 共用的 SVC 回退基线，不能据此认定三套模型都已复现。N01 Parquet 文件 hash 与 N03/N05 不同，但其行值一致；见 [N03 交叉审计](../N03/local-assessment/REPORT.md)。
