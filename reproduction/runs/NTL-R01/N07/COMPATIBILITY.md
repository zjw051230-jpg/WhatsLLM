# N07 兼容部署包

此包已提交 Kaggle v1（私有）。原作者原件位于 `original/`，部署文件位于 `deploy-compat/`。

- 原 Notebook SHA-256：`78811af1627e045960c60d0c091b5d518aa379aa9f4385448d87cd63b98b1b16`
- 部署 Notebook SHA-256：`c25a842d5f8c1808c314dde3b2967e8d5ea3a9f2bd62d30b1a0d2968dac5b5be`
- 变更源码单元格：无
- 私有 slug：`zhangjiaweii/ntl-r01-n07-compat`
- 调整内容：只在 metadata 中补入三个可访问 GLM 数据源并移除空项；Notebook 代码未改，旧镜像路径仍按 `/kaggle/input/<slug>` 查找。原作者的输入预检注释已指出此挂载写法容易与 namespaced 目录不一致。
- 19 个 GLM-5.3 分片及 6 个 Flash 分片当前 API 文件名与源码预期匹配。旧镜像已无文件，内容和模型版本等价尚未证明。实际运行时源码会再检查文件精确字节数。
- Kaggle v1 在首个输入预检单元失败：33 个输入根、101 个字面路径中 82 项缺失，约 9 秒退出；尚未进入模型加载或 GPU smoke。详情见 [`kaggle-v1/FAILURE.md`](kaggle-v1/FAILURE.md) 与 [路径映射审计](kaggle-v1/INPUT_PATH_AUDIT.md)。82 项可映射到 11 个已声明 Dataset 根，但确切文件是否逐个存在仍未完全验证；不自动重推。
