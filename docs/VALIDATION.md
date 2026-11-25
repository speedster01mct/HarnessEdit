# 验证记录

日期：2026-11-25。

清理说明：下文保留历史代码验证记录。用户此前要求清除实验结果，`archive/` 与 `outputs/smoke/` 已删除；清理当时的代码、配置、测试及两处案例输入均通过内容哈希核对，未发生改动。

## 八卡框架 VLM 与 Judge 隔离

- 默认布局统一为四份 Qwen3.5-9B（GPU 0–3）、两份 Qwen3.8-27B Judge（4–5）和两份所选生成器（6–7），覆盖 case、warm-up、benchmark、消融、扩展与定性入口。专用 baseline 权重额外与前两张框架卡共卡，请求按物理 GPU 互斥。
- 最终全量离线回归：**648 passed**，216.59 秒，25 项现有兼容 / 依赖警告。新增 12 项验证覆盖角色身份、独立端点、重复绑定、两 Judge 并发上限、共卡互斥、本地路径及不下载的模型加载契约、启动器解释器继承。
- 活动源码及新增测试通过 `pyflakes`；18 个 Shell 入口通过 `bash -n`。六份主要使用 / 架构 / 定性指南的本地链接有效。
- 无模型进程的服务清单发布 / 清理检查通过：八个独立端点、三类模型身份与 owner 校验正常。
- 使用 `--no-index --no-deps --no-build-isolation` 在本地构建 wheel，安装到 `/tmp` 验证环境。223 份源码与资源逐文件匹配；四份服务预设均为 4/2/2；源码目录外的 Qwen / Flux 服务 dry-run 通过，不导入 Torch。
- 原 `EditRouter/` 的 `git status --porcelain` 仍为空，原 cases 未修改。

本次没有下载或加载真实模型，没有运行 GPU 服务、正式 warm-up、MLP 训练或 benchmark。真实权重兼容性、共卡显存及吞吐不在此次离线验证范围内；没有新增速度或质量实验结论。后续应以新框架模型重新构建 M0 / MLP 和时延记录，不能把旧 27B 框架的结果改名复用。

## Bash 入口与使用文档整理

- 完整回归：**637 passed**，224.20 秒；25 项警告。最后的脚本帮助调整与 Router 专项 **34 passed**，包含后补的帮助接口用例。
- 新增入口覆盖：四库 × 七设置默认矩阵、多 benchmark / mode / generator、baseline 自动加入 Direct、专用模型切换、单 case 固定 workflow、固定 Warm 对照的 Memory 读取、冻结数据只读工作区、实际离线蒸馏发布、MLP checkpoint 指针及生成器恢复校验。
- `pyflakes` 与 Shell 语法检查通过。脚本从项目目录外也可读取默认配置；case、warm-up 与 baseline 的 dry-run 已核对，不启动模型。
- 默认全量预检正确展开 28 组；当前未发现已发布 M0 和 MLP checkpoint，明确返回 `missing_prerequisites`、`model_calls: 0`，没有静默减少设置或启动训练。
- wheel 包含新入口及服务 / 实验配置；在源码目录外验证了旧 Qwen 名称映射、打包配置与 case 预览。
- 四份主使用文档为根 README、`docs/BASELINES.md`、`docs/EXPERIMENTS.md`、`docs/WARMUP.md`；原 `EditRouter/` 与 cases 未修改。没有执行真实模型服务、正式 warm-up、正式 MLP 训练或 benchmark。

## 0.2：论文审计优化

- 完整回归：**617 passed**，215.77 秒；保留 24 项既有依赖警告。随后增加两项专项测试，当前 `test_method_optimization.py` **24 passed**（其中 22 项已包含在全量回归中），当前共 619 项用例均已验证。
- 结构资格与依赖、受限 LayoutSpec、稀疏渲染、图像角色、颜色保持、只读快照及祖先资产失效、延后记忆上下文、Hybrid 边界、D 控制组和配对窗口均有离线回归。
- `pyflakes` 检查活动源码、脚本、工具、测试钩子和新增专项文件通过；15 个 Shell 脚本通过 `bash -n`。
- 正式 runtime factory 的 Fake 离线演示通过。未使用真实生成器的演示分数作为效果证据。
- 重新构建并在 `/tmp` 独立环境安装 **0.2.0 wheel**；在源码目录之外读取打包配置与 11 个技能，运行默认稀疏 StructurePE，通过 `pillow_layout` 渲染并只调用一次编辑器。
- wheel 的 216 个 Python / 技能 / Prompt / 服务资源文件与最终源码逐字节一致；安装后 CLI 包含 `--evaluate`，论文 D 配方包含六档 λ 和 Direct / Frozen 对照。
- 原 `EditRouter/` 的 `git status --porcelain` 仍为空。论文 PDF、历史结果和旧 M0 没有被覆盖。

实现说明见 [IMPLEMENTATION_20261125.md](IMPLEMENTATION_20261125.md)，固定模板从代码导出到 [METHOD_CONTRACT_V2.json](METHOD_CONTRACT_V2.json)。未执行真实 GPU 生成、正式 benchmark 或重新训练，尚无融合质量或实测提速结论。

## 0.1：初次目录重整的历史验证

- 完整回归：`PYTHONPATH=src python -m pytest -q --disable-warnings --tb=short`，**593 passed**，211.97 秒。保留 24 项依赖库警告，没有跳过失败用例。
- 全新目录验证：仅复制 `src/`、`configs/`、`tests/` 和 `pyproject.toml` 到 `/tmp`，不复制旧项目及运行状态，结构与基础运行检查 **27 passed**。测试钩子会创建必要的临时目录。
- 静态检查：`pyflakes` 检查活动源码、启动脚本、工具与测试启动钩子通过；所有 Shell 入口逐个通过 `bash -n`。
- 离线演示：正式 runtime factory 注入 Fake 后端后完成输入 → 分析 → 路由 → 工作流 → 图像 → 产物链路。
- wheel 验证：构建并安装到 `/tmp` 独立虚拟环境，在源码目录之外读取默认运行 / benchmark 配置、加载 11 个技能、计算方法身份并完成离线编辑。未导入旧 `editrouter` 包或 Torch。
- 安装后的 CLI：使用外部 benchmark 路径完成 RISE / Direct 的 main dry-run，状态 `dry_run`、1 个计划 job、`model_calls=0`。
- wheel 内的 Python、Prompt、技能及服务启动器内容与最终源码逐文件一致。
- 初次迁移时清单覆盖 273 项需要核对的源文件，没有未映射源文件或失效目标路径。之后按用户要求删除了历史归档副本，清单中对应的 50 项已标记为主动移除。
- 原 `EditRouter/` 的 `git status --porcelain` 为空，与修改前一致。

本次没有启动真实 GPU 模型，没有执行正式主实验、消融、D/E，也没有下载权重或重新训练 M0。以上结果证明代码与离线执行协议的回归和安装可用性，不表示已经获得新的模型实验结果。
