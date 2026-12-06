# N08 Residual 组件的本地 OOF 旁证

静态比对确认，N08 原始 Notebook cell 13 与 N03 部署 Notebook cell 7 中的 `Residual` 类在去掉末尾空白后逐字节相同；差别只有 N03 源码多一个末尾换行。源码 SHA 和指标快照在 [`local-assessment/residual_source_identity.json`](local-assessment/residual_source_identity.json)，可复跑核验脚本为 [`local-assessment/audit_residual_source_identity.py`](local-assessment/audit_residual_source_identity.py)。

因此，N03 对 FAST_COMMIT 字符级 SVC logits 做的 prompt-group OOF，为 **相同 Residual 代码组件** 提供一项本地旁证（Python 3.12.13、scikit-learn 1.6.1）：accuracy 从 0.2988 到 0.3173（+1.85 个百分点），macro-F1 从 0.2885 到 0.3045（+1.60 个百分点）；约 17.48% 的预测标签发生变化，家族概率质量误差约 `4.44e-16`。详情见 [N03 原始 Residual 配对消融](../N03/local-assessment/REPORT.md)。

适用范围有限：实验的 base 是较弱的字符 SVC OOF logits，N08 实际使用的是 S10 多读者融合 logits，并可能叠加 V1 GLM prefix/fable-return 决策。因此这组数字支持“相同 Residual 组件在该 SVC 设置下有用”，不能外推为完整 N08 的增益或分数，也不能替代本次 Kaggle full-path rehearsal。
