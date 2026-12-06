# N01 本机与远端复现可行性

检查时间：2026-12-06 06:24（Asia/Shanghai）。本记录只检查运行条件和只读平台状态；未改 Notebook、未下载或替换附件、未启动/取消/重推 Kaggle 任务，也未提交竞赛。

## 当前可执行的本机步骤

本机为 Apple M3 Max。专用环境 `reproduction/.venvs/ntl-r01-n09-mps` 使用 Python 3.13.12、PyTorch 2.15.0；MPS 可用，CUDA 不可用。只做了不涉及 N01 模型的后端探针：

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

实测输出：`torch 2.15.0`、`mps_built True`、`mps_available True`、`cuda_available False`、`mps_tensor [1.0, 1.0]`。这只证明 MPS 张量运算正常，不代表 N01 推理已验证。

原版 N01 主推理需要 CUDA/T4 路径：包含 `torch.cuda`、Triton 自定义解包核、隔离 GPU worker / SM 7.5 断言，以及依赖 CUDA 13 运行库的 `ntl-segrun`。本机没有 CUDA、Triton、`ntl-segrun` 或该 runner 的 CUDA 动态库；直接在 MPS 上执行主推理会在依赖或设备检查处失败。

已另行执行原 Notebook 的轻量 CPU 分支：`minimal_cpu_component.py` 从哈希固定的 latest Notebook 读取 cell 34，在 2,699 条官方训练行上训练字符 n-gram TF-IDF + LinearSVC，并对可见 3 行样例预测。3.881 秒生成 3 行合法 `id/model` parquet，结果和预测文件哈希见 `minimal-cpu-check.json`。这是 Notebook 自带的 FAST_COMMIT 预览回退组件，不包含 S10 读模型集成、GSQ 或 GLM 两遍似然推理。

## 模型与数据缓存

- 本机官方训练集有 2,699 行，`reproduction/data/official/test.csv` 只有 3 行。这个公开小测试集不是隐藏竞赛测试集。
- `reproduction/data/model-cache/` 只有 Qwen3 8B Base 的 24/36 层和 Qwen3 14B Base 的 27/40 层权重索引；它们是 N09 使用的截断训练底座，不是 N01 的完整原始推理模型或 GSQ3 资产。`reproduction/data/dahal` 约 303 MB，未验证为 N01 所需附件。
- `reproduction/data` 总计约 35 GB；当前没有 `.gguf` 分片、`ntl-segrun`、CUDA 13 `.so` 或目标 Notebook 所需模型组的完整缓存。N01 metadata 引用的 9 个模型、10 个上游 Kernel 和多数数据附件不能由这些本机缓存替代。
- 三组 GLM 分片目录的远端文件名与大小探针在 `dependency-probes/`。按清单约 395.7 GB 的 GGUF 内容没有下载，未做内容哈希核验；其余 Notebook 附件也没有在本机完整缓存。

因此当前 Mac 上可以复核 MPS 环境和小型 CPU/文件级逻辑，但不能保持原模型与预测逻辑完成 N01 推理。

## Kaggle 远端条件与运行模式

- 只读查询于 06:24 CST 确认既有 `zhangjiaweii/ntl-r01-n02-repro` 和 `.../ntl-r01-n03-repro` 均为 `KernelWorkerStatus.QUEUED`。项目当前 GPU 会话容量已满；CLI 配额仍显示 GPU `used=0.00h`、`remaining=30.00h`（2026-12-12 刷新）。剩余小时额度不等于有空闲调度槽位，状态接口未返回队列原因或 ETA。
- 当前没有 N01 私有运行。不能据原作者 Notebook `COMPLETE` 推断本地附件挂载、私有 clone 或预测输出已验证。
- N01 Notebook 的 `FAST_COMMIT` 条件是没有 `KAGGLE_IS_COMPETITION_RERUN` 且测试行数少于 50；当前本地测试集 3 行，`V1_REHEARSAL_N=0`。普通私有 Kernel push 会跳过模型权重和主推理：先写入快速占位表，末尾 cell 34 再用官方训练集拟合字符 n-gram TF-IDF + LinearSVC 覆盖它。最终预览不是空占位，但也不是 S10 集成、GLM 似然或完整 N01 复现。Kaggle 竞赛评分重跑若设置 `KAGGLE_IS_COMPETITION_RERUN` 会走完整路径；本任务没有正式提交，也没有观测该平台环境变量的实跑证据。即使强制完整路径并使用本地 3 行测试集，V1 的 40% 上限最多选 1 行，低于 `min_texts=50`，会回退到 S10。
- `source/latest` 是可拉取的 latest，不是受限且无法拉取的 V22；按 `REPORT.md` 和 `manifest.json` 中的哈希识别，不将其标成 V22。

远端只读排队检查命令：

```bash
kaggle kernels status zhangjiaweii/ntl-r01-n02-repro
kaggle kernels status zhangjiaweii/ntl-r01-n03-repro
kaggle quota --format json
```

等已有 GPU 会话结束、附件完整性和 run mode 都解决后，部署目录对应的推送命令为：

```bash
kaggle kernels push -p reproduction/runs/NTL-R01/N01/deploy --accelerator NvidiaTeslaT4
```

此命令会创建/更新私有 Kernel 并立即请求 GPU 运行；当前不可执行，也没有执行。运行前还必须明确如何避开 3 行测试集触发的 `FAST_COMMIT`，并确认完整附件均能挂载。否则它只会产生占位结果。

## 结论

当前可复现的本机项包括 MPS 后端探针和 FAST_COMMIT CPU 预览分支；它们均不是 N01 完整读模型推理。完整路径仍受 CUDA/`ntl-segrun`、多组未缓存模型与附件、以及 Kaggle GPU 会话槽位占满影响。完整流水线、门槛与本机验证边界见 `PIPELINE-AUDIT.md`。原 Notebook 和官方数据均保持原样。
