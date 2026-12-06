# N04 本机与远端复现可行性

检查时间：2026-12-06 06:24（Asia/Shanghai）。本记录只检查运行条件和只读平台状态；未改 Notebook、未下载或替换附件、未启动/取消/重推 Kaggle 任务，也未提交竞赛。

## 当前可执行的本机步骤

本机为 Apple M3 Max。专用环境 `reproduction/.venvs/ntl-r01-n09-mps` 使用 Python 3.13.12、PyTorch 2.15.0；MPS 可用，CUDA 不可用。只做了不涉及 N04 模型的后端探针：

```bash
reproduction/.venvs/ntl-r01-n09-mps/bin/python - <<'PY'
import torch
print('torch', torch.__version__)
print('mps_built', torch.backends.mps.is_built())
print('mps_available', torch.backends.mps.is_available())
print('cuda_available', torch.cuda.is_available())
x = torch.ones(2, device='mps')
print('mps_tensor', x.tolist())
assert x.tolist() == [1.0, 1.0]
PY
```

实测输出：`torch 2.15.0`、`mps_built True`、`mps_available True`、`cuda_available False`、`mps_tensor [1.0, 1.0]`。这只证明 MPS 张量运算正常，不代表 N04 推理已验证。

原版 N04 主推理依赖 CUDA/T4：包含 `torch.cuda`、Triton 自定义 3-bit 解包核、隔离 GPU worker / SM 7.5 断言，以及随附件提供、依赖 CUDA 13 运行库的 `ntl-segrun`。本机没有 CUDA、Triton、`ntl-segrun` 或该 runner 的 CUDA 动态库；直接在 MPS 上执行主推理会在依赖或设备检查处失败。

已执行一个原逻辑 CPU 组件：`minimal_cpu_component.py` 从哈希固定的 latest Notebook 提取原始嵌入 `ll_model.json` 和 54 特征 `member_logp`，用本地已缓存的 2,699 行训练特征计算 18 类 log-probability。运行耗时 0.054 秒，输出有限且逐行归一化，结果见 `minimal-cpu-check.json`。这是训练集上的 in-sample 回退头计算，不是测试预测；没有 per-token GLM/Flash 分数，无法在本机运行 N04 的主 115 特征 LR/LGB 测试路径。

## 模型与数据缓存

- 本机官方训练集有 2,699 行，`reproduction/data/official/test.csv` 只有 3 行。这个公开小测试集不是隐藏竞赛测试集。
- `reproduction/data/model-cache/` 只有 Qwen3 8B Base 的 24/36 层和 Qwen3 14B Base 的 27/40 层权重索引；它们是 N09 使用的截断训练底座，不是 N04 所需的 Qwen3.8-27B GSQ3 reader、adapter 或其他原始推理资产。`reproduction/data/dahal` 约 303 MB，未验证为 N04 所需附件。
- `reproduction/data` 总计约 35 GB；当前没有 `.gguf` 分片、`ntl-segrun`、CUDA 13 `.so` 或目标 Notebook 所需模型组的完整缓存。原始 metadata 中有 3 个空数据集槽位，其余依赖也未在本机完整缓存。
- N04 部署副本把三项受限 GLM 镜像引用指向可访问的 `jinghengwu` 数据集，逐项文件名和大小见 `dependency-probes/`；这些替代分片未下载、未哈希，也未证明与原镜像内容或模型版本等价。清单约 395.7 GB，无法由当前本机缓存补齐。

因此当前 Mac 上可以复核 MPS 环境和小型文件级逻辑，但不能在保留原模型与预测逻辑的情况下完成 N04 推理。

## Kaggle 远端条件与运行模式

- 只读查询于 06:24 CST 确认既有 `zhangjiaweii/ntl-r01-n02-repro` 和 `.../ntl-r01-n03-repro` 均为 `KernelWorkerStatus.QUEUED`。项目当前 GPU 会话容量已满；CLI 配额仍显示 GPU `used=0.00h`、`remaining=30.00h`（2026-12-12 刷新）。剩余小时额度不等于有空闲调度槽位，状态接口未返回队列原因或 ETA。
- 当前没有 N04 私有运行。可访问的 `jinghengwu` 分片列表只证明名称和字节数与代码断言吻合，无法证明镜像等价、权重内容或运行时挂载有效。
- N04 Notebook 的 `FAST_COMMIT` 条件是没有 `KAGGLE_IS_COMPETITION_RERUN` 且测试行数少于 50；当前本地测试集 3 行。普通私有 Kernel push 会写入全为 `gpt-5.5` 的占位表并跳过模型权重、似然模型和 sibling odds。快速分支的最终证明文件只验列、ID 和标签集合，因此该占位可通过格式证明。另一个预期的 V1 smoke 分支被包在外层 `if not FAST_COMMIT` 里面，内层又要求 `FAST_COMMIT`，当前结构下不可达。竞赛评分重跑若设置 `KAGGLE_IS_COMPETITION_RERUN` 会走完整路径；本任务没有正式提交，也没有该平台环境变量的实跑证据。即使强制完整路径，3 行可见测试的 30% 覆盖上限向下取整为 0，低于 `min_texts=50`，V1 会回退到基础预测。
- `source/latest` 是可拉取的 latest，不是返回 403 的 V52；按 `REPORT.md` 和 `manifest.json` 中的哈希识别，不将其标成 V52。`deploy/` 只做已记录的附件路径适配，没有改变似然、校准、分类或 sibling-odds 逻辑。

远端只读排队检查命令：

```bash
kaggle kernels status zhangjiaweii/ntl-r01-n02-repro
kaggle kernels status zhangjiaweii/ntl-r01-n03-repro
kaggle quota --format json
```

等已有 GPU 会话结束、附件完整性与 run mode 都解决后，部署目录对应的推送命令为：

```bash
kaggle kernels push -p reproduction/runs/NTL-R01/N04/deploy --accelerator NvidiaTeslaT4
```

此命令会创建/更新私有 Kernel 并立即请求 GPU 运行；当前不可执行，也没有执行。运行前还必须明确如何避开 3 行测试集触发的 `FAST_COMMIT`，并确认三项替代 GLM 附件的内容等价性及所有其他输入均能挂载。否则它只会产生占位结果。

## 结论

当前可复现的本机项包括 MPS 后端探针和训练数据上的 54 特征回退头；二者都不是 N04 测试推理。完整路径仍受 CUDA/`ntl-segrun`、缺失的逐 token 似然输入、未缓存模型和附件、替代 GLM 镜像等价性未核实，以及 Kaggle GPU 会话槽位占满影响。完整流水线、门槛与本机验证边界见 `PIPELINE-AUDIT.md`。原 Notebook 和官方数据均保持原样。
