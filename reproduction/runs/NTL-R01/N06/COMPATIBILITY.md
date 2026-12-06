# N06 兼容部署包

原作者文件保存在 `original/`，部署副本保存在 `deploy-compat/`。

- 源 Notebook SHA-256：`ad841e90d38ec101b60af37eae591d917a4d3e233f94e1b3d47c5dd038c311b5`
- 部署 Notebook SHA-256：`dc5bcdacfc8b0a87c806fb86aa14250dc712d8ccbcf7a01602d351f3b8481d57`
- 变更的源码单元格：[5, 6, 31]
- 将三个不可用的 GLM 镜像映射到当前可列出文件的 `jinghengwu` 数据集，并在私有 metadata 补齐三项来源。
- GLM 分片文件名与大小符合源码断言；原镜像已不可访问，内容等价尚未核验。
- 等待 Kaggle GPU 会话名额后启动。
