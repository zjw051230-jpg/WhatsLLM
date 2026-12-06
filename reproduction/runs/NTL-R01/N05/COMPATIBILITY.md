# N05 兼容部署包

原作者文件保存在 `original/`，部署副本保存在 `deploy-compat/`。

- 源 Notebook SHA-256：`c96bc8755c8e96d3bb6d77b9e5db1dac085e22496805f3f01745ed2a1373c3b3`
- 部署 Notebook SHA-256：`09578d59400400ba866f8f6b9b9b07118705b460b3082f748b4502daf5dac5b2`
- 变更的源码单元格：[9, 12, 13, 14, 30, 36]
- 将三个不可用的 GLM 镜像映射到当前可列出文件的 `jinghengwu` 数据集，并在私有 metadata 补齐三项来源。
- GLM 分片文件名与大小符合源码断言；原镜像已不可访问，内容等价尚未核验。
- 等待 Kaggle GPU 会话名额后启动。
