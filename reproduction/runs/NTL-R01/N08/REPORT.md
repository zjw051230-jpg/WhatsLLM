# N08 源码复核：预测完整性与缺失附件影响

复核日期：2026-12-06。仅静态阅读本地原始 Notebook 与 metadata；未改动原始文件，未启动 Kaggle 任务。

## 结论

N08 的完整评分路径意图为每个测试 ID 生成一个模型标签，并在末尾验证行数、ID、列和标签。GLM 似然模块只覆盖优先级最高的一部分文本，不等于最终预测只覆盖部分测试行。Notebook 的轻量 commit 分支则会给所有 ID 写入同一个 `gpt-5.5` 占位标签，它只是格式/附件冒烟路径，不是有效预测。

当前保存的 metadata 有 3 个空 dataset 引用；代码把三者对应的 GLM-5.3 / GLM-5.3-Flash 分片列为必需输入，并在主推理前断言它们已挂载。按这个 metadata 新建副本时，若没有额外保留旧附件，会在输入预检单元失败，不会产出完整预测文件。原 Notebook 没有任何已执行单元或保存输出，故不能据此确认作者这份最新代码实际跑完或生成过结果。

## 源码与附件清单

- 原始文件：`original/name-that-llm-sibling-odds.ipynb`，SHA-256 `cbc0e9895c52069b2fb94789dd886182239cf0d53d4b4907245766e45392a310`；56 个单元，所有代码单元 `execution_count` 均为空且无输出。
- metadata 声明 1 个比赛、26 个 dataset 槽位（其中 3 个为空，23 个非空）、10 个上游 Notebook、9 个模型；使用 Nvidia T4、关闭互联网。
- cell 7 与 cell 8 各自检查必需附件并用 `assert` 阻止缺项后继续。两处检查都要求三个 GLM 分片 dataset：`glm53-flash-iq3xxs-segs-mirror`、`glm53-iq3xxs-segs-a-mirror` 和 `glm53-iq3xxs-segs-b-mirror`。这三个引用没有出现在本地 metadata 的有效 `dataset_sources` 中。
- cell 46 还要求上游 `ntl-glm-prefix-ab` 输出含指定 SHA-256 的 `ntl-segrun` 和 CUDA 13 运行库，并要求找到 6 个 Flash 分片和 19 个 GLM-5.3 分片。缺少任一组 GLM 分片会使该断言失败；仅有训练数据或模型权重不足以运行该 stage。
- N01/N04 的只读依赖清单中，可访问 `jinghengwu` 数据源的文件名和字节数与相同的 6+10+9 分片布局吻合。这只能证明列表层面的名称/大小匹配，不能证明其内容与 `jamesliebel` 镜像等价。N08 源码的挂载路径仍写死旧 owner/slug；若改用替代附件，还需单独核对并适配这些路径，不能直接视为原版依赖已满足。

## 完整预测如何生成

- cell 10 将 `FAST_COMMIT` 设为：没有 `KAGGLE_IS_COMPETITION_RERUN` 环境变量且测试集少于 50 行时才启用。Notebook 说明隐藏评分重跑不会走这条路径。
- cell 39 在 `FAST_COMMIT` 下为 `test.csv` 的每个 ID 写一行 `model='gpt-5.5'`，并只 smoke-test 预拟合 core votes。该文件行数完整，但标签不是推理结果。
- 非 fast 路径运行完整主 ensemble，`OUT=/kaggle/working/submission.parquet`。cell 41 检查其行数和测试 ID 集合、`id/model` 两列、ID 唯一且标签非空。
- GLM V1 stage 根据优先级排序，只对预算允许的部分文本做似然评分，最多覆盖 30%。stage 会把改动合并回整张 submission；若时间不足到最低文本数，会写入 `fallback_s10` 状态并保留完整的主 ensemble 预测。非预期 stage 错误则返回非零状态并使 Notebook 失败。
- cell 52 的 sibling residual/软标点规则在整份 submission 上后处理；cell 53 和 cell 55 再次检查输出列、全部测试 ID 顺序、ID 唯一、标签属于训练标签集，并写出 verification 文件。

因此，“似然只跑部分样本”是模型阶段的预算限制；在完整评分路径成功时，输出仍应覆盖全部测试 ID。若早期必需附件缺失或主 ensemble 失败，完整输出不会产生；若只走 `FAST_COMMIT`，格式可完整但所有标签都是占位值。

## 未核实事项

报告主体记录的是本轮静态分析阶段；当时尚未读取 N08 的运行日志。空 dataset 引用与代码所需三个 GLM 数据源高度吻合，但原发布 kernel 是否保留了 metadata 未表示的历史附件，单凭本地 pull 无法证明。替代分片的内容等价性、所有依赖版本、许可证和作者所报分数均未验证。

## Kaggle v1 后续状态

2026-12-06 08:14 CST，本人账号下的 `zhangjiaweii/ntl-r01-n08-compat` 查询为 `RUNNING`，当时尚无日志。08:20 CST 已 `COMPLETE`；输出工件、输入预检、单段 Flash GPU smoke 和 FAST_COMMIT 范围已完成验收，见 [`kaggle-v1/VALIDATION.md`](kaggle-v1/VALIDATION.md)。可见预览验收通过不代表完整 N08 推理或评分。

## 2026-12-06 compfix full-path 结果

独立 compfix rehearsal v1 已完成 `comp_stack` checkpoint 兼容修复和全路径验收，所有声明成员正常结束、最终输出契约通过，状态 `PASS / NO_SCORE`。详细阶段日志、候选源码 identity、时间、hash 与修复前后硬标签比较见 [`kaggle-v1/FULLPATH_REHEARSAL_COMPFIX_V1_VALIDATION.md`](kaggle-v1/FULLPATH_REHEARSAL_COMPFIX_V1_VALIDATION.md)。该工程验收仍不提供隐藏测试或可信准确率。
