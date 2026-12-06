# N05 — Alex Chilton Notebook 浅析

## 来源与版本

- 原始链接：[https://www.kaggle.com/code/alexchilton/name-that-llm-0-711-what-moved-the-board](https://www.kaggle.com/code/alexchilton/name-that-llm-0-711-what-moved-the-board)
- 获取路径：`original/` 保存 Kaggle CLI 拉取件；原始 `.ipynb` 与 metadata 不改。
- 版本状态：latest fallback; requested V12 inaccessible (403)。数字版本标签未在下载的 metadata 中提供。
- Kaggle notebook ID (`id_no`)：`146151518`。
- 页面/作者成绩线索：0.730 (latest author claim); V12 target score disputed。Source markdown self-report; task brief listed V12 0.729 while source markdown describes V12 private run 0.727; not independently verified.
- 许可证：metadata 没有许可证字段，记为 UNKNOWN。

## 分类

这是**完整计分型分类/集成 Notebook**，附带比赛进度或实验记录内容。其公开附件引用较多，正文包括模型推理、似然特征、后处理与提交文件生成，不只是 EDA。

## 方法概要

作者将 149 次提交历史、每次公共分数和改动放入 Notebook，展示“what moved the board”的过程；实际推理主体沿用多路分类器/适配器集成，按队列挑选部分文本计算 GLM 似然，再加兄弟模型概率修正和排版规则。Notebook 声称当前代码在作者账户取得 0.730；目标 V12 历史成绩和当前版本的对应关系有冲突。可见样例下 `FAST_COMMIT` 分支可能只生成快速预览，不代表隐藏集的完整推理运行。

## 依赖与可运行性

- 原 metadata 资源：27 个 dataset 条目（含 3 个空项）、10 个上游 kernel、9 个模型；比赛 `name-that-llm`。
- 环境配置：GPU=True, Internet=False, machine_shape=`NvidiaTeslaT4`。
- 所有非空依赖引用均与 N02 的本地清单重合；此前只核对过文件列表可见性，不能证明实际挂载、附件版本、许可证或整段推理已通过。
- 不在本地运行，不下载大模型；正式计分未提交。部署副本位于 `deploy/`，原始 `id_no` 仅从副本 metadata 移除，Notebook 源码字节不变。

## 阻塞与结论

目标 V12 请求在 Kaggle 返回 403，按要求跳过该历史版本。旧 slug 的 latest 请求返回 404；从当前页面重定向到的新 canonical slug 可取得 latest，但不能冒充 V12。latest 的公开副本可供后续确认是否做 fallback；本任务不将其推送为 V12。

