# Name That LLM 本地复现计划

以已下载的公开 Notebook 为起点，跑通数据、预测和校验，用有标签的留出样本解释结果。计划和成果均存放在本地项目目录。

当前工作范围是 [10 份 Kaggle Notebook 的全量复现](FULL_REPRODUCTION_PLAN.md)。该计划记录逐份执行顺序、允许的本地适配和评分标准。以下保留首轮基线与重跑记录。

## 首轮复现

1. 使用 Jerry Thomas 仓库的 `04_v1_control.ipynb`（提交 `bb91a8da7feb42792020bfcc4e6dcc204ad0a762`）。它已包含三路 n-gram、题目中心化、组内分配和预测文件输出。
2. 使用 Kaggle 正式下载的公开数据。首轮使用 2,699 条官方训练文本，不挂载外部语料。按 `prompt_id` 做五折，每折只用训练部分拟合，验证分组只从当前留出折的文本推断。
3. 保存全部留出预测、分折分数、18 类召回率、混淆矩阵和运行日志。另用官方无标签样例验证 Parquet 的 ID、标签和格式。
4. 根据主要误判和资源开销决定是否迁移更重的 Notebook。若使用见过整份官方训练集的权重，需要独立有标签文本或与折表匹配的留出预测才能评估分数。

## 运行方式

首轮由 Mac M3 Max（36 GB）单机跑完。Windows RTX 2080 Ti（22 GB）也可以独立运行可移植的 CPU 流程。若后续加入需要 CUDA 的阶段，可在 Windows 单机完成，或让 Mac 准备输入与评分、Windows 生成特征，通过数据版本、ID、折号和类别顺序交接。

标称 0.730 的 Areebbb 下载件含写死的双卡步骤，完整 GLM 路径涉及约 396 GB 权重分片。若后续选这一目标，先确认兼容性、实际可用显存、磁盘和预算。首轮结果对应 v1 control。

## 重跑

在项目根目录运行。官方数据已保存到本地 `reproduction/data/official`。

```sh
uv venv --python 3.12 reproduction/.venv
uv pip install --python reproduction/.venv/bin/python -r reproduction/requirements.txt
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  reproduction/.venv/bin/python reproduction/run_notebook.py \
  --notebook downloads/name-that-llm-recommended-resources/github/jerrythomas-name-that-llm/notebooks/04_v1_control.ipynb \
  --data reproduction/data/official \
  --run reproduction/runs/v1-rerun
```

Windows 使用虚拟环境下的 `Scripts/python.exe`。运行器沿用原 Notebook 的模型逻辑，并在内存中调整验证设置、补充结果导出。

首轮已经通过本地验证。[首轮报告](runs/v1-local/REPORT.md)

后续已复现 PB115 特征的五折诊断，结果和未核实项记录在 [PB115 报告](runs/pb115/REPORT.md)。完整 GLM 特征生成路径仍待复现。
