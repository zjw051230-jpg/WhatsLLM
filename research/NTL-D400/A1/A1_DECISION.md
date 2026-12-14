# NTL-D400-Route2-A1 执行与现场绑定准备报告

## 首屏四问结论

1. **是否已真正封存预测（及完整摘要）**：**否 — 当前停机状态为 `WAITING_RUNTIME_BINDING`**（`sealed_predictions_manifest_sha256 = null`）。现场未检索到由独立 Controller 签发的运行时绑定原件与独立信任锚，严格遵守授权边界未启动合成实卡检查或真实训练，亦未触碰或代执行 `controller_only/issue_a1.py`。
2. **本次已完成工作与实际资源消耗**：
   - 已在隔离副本完成官方最小释放补丁 `a1_release.patch` 复现与前后验证、实机 PyTorch `2.11.0+cu130` CUDA UUID 类型差异排查与无损适配、`GPT-6.2 Sol (high)` 独立复审与 `GPT-6 Luna (max)` 定点修复全部 4 项审查意见（0 HIGH/CRITICAL）、远端 L40 节点目标环境全量 43/43 项 Route 2 CPU 回归验证、远端 3 项资产 SHA-256 全量对齐、空闲 GPU 5 核查，并已在远端生成规范本地绑定请求 `A1_LOCAL_REQUEST.json`（`REQUEST_ONLY_NOT_A_GRANT`）。
   - **实际消耗**：新增费用 **`$0.00`**，GPU 时长 **`0.0` GPU-h**，真实训练 **`0`** 次，真实计分 **`0`** 次。
3. **隔离检查与释放检查是否通过**：**全部通过**。
   - `probe_release.py` 修复前复现 `live_parameters_at_check = 1`（触发拒绝），合入 `a1_release.patch` 后降为 `live_parameters_at_check = 0`（通过）；
   - `route2_scientific_config_sha256` 严格锁定为 `a4945f12d53d1e81a2fe66f2eb97c1e75df0ae56a93d3d0b3c3add301ee2ab30`；
   - 静态 AST 安全扫描禁止调用数为 **`0`**；历史 `S1` / `S2` / `S3` / `S3_Long` 交付包与共享仓主线字节级未改动；`A400`、`P137`、Holdout、Lockbox 全程零触碰；
   - 远端目标 Python 3.12（PyTorch `2.11.0+cu130` / Transformers `5.4.0` / Safetensors `0.7.0` / SciPy `1.17.1`）在纯 CPU（`CUDA_VISIBLE_DEVICES=""`）下通过 **`43 / 43`** 项 Route 2 单元测试，正式入口 `s1_cli --help` 校验通过。
4. **下一步唯一需要您（独立 Controller）做的事**：
   - 无需再讨论路线选择。请独立 Controller 在您自己的可信终端核对远端已生成的 `A1_LOCAL_REQUEST.json`（摘要见下文），使用 `controller_only/issue_a1.py` 签发一次性运行绑定原件目录（`$GRANT`）与独立信任锚（`$ANCHOR`），并将 `$GRANT`、`$ANCHOR` 位置及独立核算交付的可信摘要 `$PIN`（`anchor_sha256`）交回执行侧；收到后即可在同一 A1 执行单下无损续接 `route2_a1.py check` → 合成实卡释放检查 → 单张空闲 L40 真实特征提取与 CPU 封存 → `route2_a1.py seal`（`SEALED_PENDING_A2`）。

---

## 一、最小代码变更与审查闭环

仅在隔离工作副本 `runs/NTL-D400/A1_backend_copy/` 内修改 2 个文件（详见随包补丁 `a1_minimal_changes.patch`，相对 `S3_backend_copy` 执行 `patch -p1 --dry-run` 干净通过）：

| 校验项 | SHA-256 / 结果 |
|---|---|
| S3 基线 `s2_gbul_runner.py` | `751cc3abc57a31dd54371dc579789100afc2df4084c01625b23970faf67cc185` |
| 仅合入 `a1_release.patch` 后 `s2_gbul_runner.py` | `e8d96194b257a9be0ffe3d91d6561b963c625720a2e616b4619c08f56277a814`（`probe_release.py --variant after`: 0 live params） |
| 最终 A1 `s2_gbul_runner.py`（含实机 PyTorch UUID 无损适配与 Sol 修复） | `84a21982c911fd62b117894c0fe2511fdbe75e4f844c807e85df72f048859ba3` |
| 最终 A1 `test_s3_route2_gbul.py` | `f2acaba3e820012ef730b32474c3b885d12dbaad0a7b049314e290cdcb02acc8` |
| 最小补丁 `a1_minimal_changes.patch` | `a107cffae2d36830313de73ed9e36a4d870d1d206345896ab302d25aa2c273c2` |
| 科学配置摘要 `route2_scientific_config_sha256` | `a4945f12d53d1e81a2fe66f2eb97c1e75df0ae56a93d3d0b3c3add301ee2ab30` |

### 实机兼容性发现与 Sol 复审修复

- **实机 PyTorch UUID 格式差异（提前拦截真实上卡阻断）**：实测远端目标环境 PyTorch `2.11.0+cu130` 的 `torch.cuda.get_device_properties(0).uuid` 返回 `torch._C._CUuuid`（36 字符裸 UUID，无 `GPU-` 前缀），而 `nvidia-smi` 与 `EXECUTION_LOCK.json` 使用 40 字符 `GPU-` 前缀 UUID。已在 `s2_gbul_runner.py` 中增加严格 128-bit 无损规范化，不放宽物理卡全值强校验。
- **`GPT-6.2 Sol (high)` 独立只读审查与 `Luna max` 定点修复**：`Sol` 判定 `0` 项 HIGH/CRITICAL、`re_review_required = false`，提出 4 项边界加固（`F1` 枚举分支原始字节直传、`F2` 断点恢复大写 UUID 规范化比对、`F3` 可训练编码器真实弱引用释放单测、`F4` AST 扫描动态指向 A1 目录）。`Luna max` 已全部修复并经远端目标环境 `43 / 43` 项全量通过。
- **远端 `s1_cli` 目录结构预检（提前拦截导入报错）**：实测远端副本缺少只读参考目录 `research/NTL-D400/{S1,S2}` 会导致 `s1_cli.py` 模块导入时触发 `_resolve_s2_report_root` 异常。已在远端隔离工作区补齐 3 个只读参考注册表 JSON（总计 13.5 KB，不含任何授权或语料），复验 `s1_cli --help` 通过。

---

## 二、远端现场核验与本地绑定请求摘要

远端 8×L40 执行节点只读核验全部就绪（零文件删除、零语料上传、零真实上卡）：

- **三项冻结资产 SHA-256 全量一致**：
  - 冻结投影 `r06_dev50_projection.parquet`：`9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f`
  - 完整分折表 `r06_split_assignments.csv`：`2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`
  - 安全权重与分词目录 `deberta-v3-large-safetensors/`：`f2ad441ecb51a4781a9fe2a32f4d6cf09f48b4bba63abbd8c993ff964a69fb5b`
- **空闲单卡核验**：仅选用当前唯一完全空闲的 **GPU 5**（NVIDIA L40 46 GB，显存占用 `14 MiB`，利用率 `0%`，计算进程 `0` 个），其余 7 张已有常驻进程的卡全程零干扰。
- **规范预算账本目录**：远端已创建空账本目录（权限 `0700`，条目数 `0`，累计消耗 `0.0` GPU-h）。
- **已生成的本地绑定请求（仅请求，非授权）**：
  - 状态：`REQUEST_ONLY_NOT_A_GRANT`
  - 拟议锁摘要 `lock_sha256`：`d48f1b283623b9d5f4eec6ece4259dd6bf4e1994bd39259f56d39e11e079d7d1`
  - 请求文件摘要 `request_sha256`：`c17ccebc410b61e68db08a432246791b167ce3b3e59493863081426359a5c198`
  - 请求范围：`action = route2_gbul_train`，`scoring_permitted = false`，`allowed_device_mode = cuda`，`max_gpu_hours = 0.25`

---

## 三、独立 Controller 签发与续跑指引

- **远端相对暂存位置**（位于项目远端隔离根目录的 `runs/NTL-D400/` 下，已设受控权限）：
  - 工具包：`runs/NTL-D400/A1_kit/`
  - 已验证 A1 后端副本：`runs/NTL-D400/A1_backend_copy/`
  - 规范空账本目录：`runs/NTL-D400/A1_budget_ledger/`
  - 本地绑定请求文件：`runs/NTL-D400/A1_requests/A1_LOCAL_REQUEST.json`
- **独立 Controller 签发入口（仅由独立 Controller 在可信终端执行）**：
  ```bash
  python3 -I -B "$KIT/controller_only/issue_a1.py" \
    --request "$REQUEST" --signer "$CONTROLLER_ID" \
    --out "$NEW_GRANT_DIR" --anchor "$NEW_SEPARATE_ANCHOR"
  ```
  签发前请核对终端显示的 `lock_sha256` 是否与 `d48f1b283623b9d5f4eec6ece4259dd6bf4e1994bd39259f56d39e11e079d7d1` 一致。签发完成后将 `$GRANT` 目录、独立 `$ANCHOR` 文件及可信交付的 `$PIN`（`anchor_sha256`）反馈给执行侧，即可直接续接运行直至 `SEALED_PENDING_A2`。
