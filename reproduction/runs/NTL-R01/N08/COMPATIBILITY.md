# N08 兼容部署包

此包已提交 Kaggle v1（私有），当前状态 `COMPLETE`。原作者原件位于 `original/`，部署文件位于 `deploy-compat/`。

- 原 Notebook SHA-256：`cbc0e9895c52069b2fb94789dd886182239cf0d53d4b4907245766e45392a310`
- 部署 Notebook SHA-256：`6747d8b91a01d17a28bfb33cf42982aa6fe9e087447e785e6a2bd96d6bbc00d8`
- 变更源码单元格：[7, 8, 10, 36, 46]
- 私有 slug：`zhangjiaweii/ntl-r01-n08-compat`
- 调整内容：metadata 中补入三个可访问 GLM 数据源并移除空项；改动的输入检查/路径查找单元同时识别平铺与 `/kaggle/input/datasets/<owner>/<slug>` 挂载，不改预测模型与融合逻辑。
- 19 个 GLM-5.3 分片及 6 个 Flash 分片当前 API 文件名与源码预期匹配。旧镜像已无文件，内容和模型版本等价尚未证明。实际运行时源码会再检查文件精确字节数。
- 2026-12-06 08:14 CST：status 查询为 `RUNNING`，当时日志尚无输出。08:20 CST 已转 `COMPLETE`，输入预检通过，单段 Flash GPU smoke 通过；完整预测仍未执行。验收见 [`kaggle-v1/VALIDATION.md`](kaggle-v1/VALIDATION.md)。
