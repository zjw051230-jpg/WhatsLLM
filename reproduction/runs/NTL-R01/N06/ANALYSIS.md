# N06 — Alex Chilton Notebook 浅析

## 来源与版本

- 原始链接：[https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed](https://www.kaggle.com/code/alexchilton/name-that-llm-0-702-all-public-what-failed)
- 获取路径：`original/` 保存 Kaggle CLI 拉取件；原始 `.ipynb` 与 metadata 不改。
- 版本状态：latest (numeric label unavailable in pulled metadata)。数字版本标签未在下载的 metadata 中提供。
- Kaggle notebook ID (`id_no`)：`139599456`。
- 页面/作者成绩线索：0.702 author claim。Source markdown says one submission of this code scored 0.702 on the author account; not independently verified.
- 许可证：metadata 没有许可证字段，记为 UNKNOWN。

## 分类

这是**完整计分型分类/集成 Notebook**，附带比赛进度或实验记录内容。其公开附件引用较多，正文包括模型推理、似然特征、后处理与提交文件生成，不只是 EDA。

## 方法概要

Notebook 把失败尝试和单次公共分数波动分析，与一个完整推理方案放在一起；作者说明当前方案基于 lightningv08 的 GLM Fable Routing + Qwen3.8-27B LoRA，并改动 GLM 文本路由权重、GLM 标签的后验使用方式和排版惩罚。正文报告 0.702 自有提交成绩，并指出相同代码的其他运行约有 0.012 分数跨度；这些均为作者叙述。

## 依赖与可运行性

- 原 metadata 资源：26 个 dataset 条目（含 3 个空项）、9 个上游 kernel、9 个模型；比赛 `name-that-llm`。
- 环境配置：GPU=True, Internet=False, machine_shape=`NvidiaTeslaT4`。
- 所有非空依赖引用均与 N02 的本地清单重合；此前只核对过文件列表可见性，不能证明实际挂载、附件版本、许可证或整段推理已通过。
- 不在本地运行，不下载大模型；正式计分未提交。部署副本位于 `deploy/`，原始 `id_no` 仅从副本 metadata 移除，Notebook 源码字节不变。

## 阻塞与结论

源码可取得；目标版本数字号未识别。资源完整性与许可证仍未知。私有部署副本已按原始配置准备。推送时 Kaggle 报告 batch GPU session 数量达到 2；后续 status 404、pull 403，未取得可确认的远程版本或运行 ID，因此按阻塞记录且未重试。无正式提交。

