# HarnessEdit

图像编辑运行时与实验框架。基础编辑、训练准备、主实验、消融、扩展实验分别维护入口和配置，共用一套工作流、生成器、评分和在线反馈实现。

项目从 `../EditRouter/` 独立迁移，旧目录保持原样。新代码不导入旧包；模型权重、数据集和已发布 M0 通过配置引用。

## 安装与最小运行

可以复用原有 Python 环境。原依赖版本保存在 `environments/`；BAGEL 仍使用独立环境。

```bash
cd /home1/mct/ThinkwIMG/harnessedit
python -m pip install -e '.[evaluation,dev]'
harnessedit --help
```

未安装时，在本目录使用 `PYTHONPATH=src python -m harnessedit ...`。Shell 兼容入口自行设置源码路径。离线演示不加载权重、不调用在线模型：

```bash
PYTHONPATH=src python tools/demo_test.py --mode offline
```

基础编辑与实验相互独立：

```bash
harnessedit serve --preset configs/serving/supplement.yaml
harnessedit edit --image /path/input.png --instruction '把蓝色方块改成红色'
harnessedit edit --image /path/input.png --instruction '...' --workflow ReasonedPE
```

`EvidencePE` 需要通过 `SERPER_API_KEY` 配置搜索服务。新默认配置不包含内嵌凭据。

0.2 版按论文审计方案精简控制提示和双记忆读取，StructurePE 默认采用稀疏 `LayoutSpec`，Hybrid 支持经过验证的 2–3 原语组合。普通编辑仅在传入 `--evaluate` 时额外评分；新 benchmark 的有效 λ 为 `0.03`。实现与兼容说明见 [优化记录](docs/IMPLEMENTATION_20261125.md)。

## 实验入口

| 用途 | 命令 | 配置 |
|---|---|---|
| 主表 | `harnessedit experiment main` | `configs/experiments/main.yaml` |
| 路由消融 | `harnessedit experiment ablation router` | `configs/experiments/ablations/router.yaml` |
| 双记忆消融 | `harnessedit experiment ablation memory` | `configs/experiments/ablations/memory.yaml` |
| Quality / Full | `harnessedit experiment ablation objective` | `configs/experiments/ablations/objective.yaml` |
| Frozen / Online 与多次运行 | `harnessedit experiment ablation online` | `configs/experiments/ablations/online.yaml` |
| 冻结跨生成器迁移 | `harnessedit experiment extension transfer` | `configs/experiments/extensions/transfer.yaml` |
| D：λ 敏感性 | `harnessedit experiment extension tradeoff` | `configs/experiments/extensions/tradeoff.yaml` |
| E：跨库持续进化 | `harnessedit experiment extension continual` | `configs/experiments/extensions/continual.yaml` |
| 自定义定性案例 | `harnessedit qualitative` | `examples/cases/` 或 `--cases-dir` |

主表默认比较 Direct、当前已实现的外部方法和 Warm-Online-Full，不默认要求 MLP checkpoint。ATR / EditRefiner 的历史表格行保留在归档中，当前没有为其生成执行入口。

训练准备独立执行：

```bash
harnessedit train warmup --help
harnessedit train router --help
```

普通实验使用已启动的模型服务。外部专用改写模型需要相应权重和服务；`configs/serving/external.yaml` 提供官方 Qwen PE 的部署示例，其他方法使用对应服务设置。D/E 保留自动启动与切换服务的原有行为。

## 计划、运行与恢复

先检查计划：

```bash
harnessedit experiment main --dry-run
harnessedit experiment main --generator qwen_image_edit_local \
  --benchmarks risebench --methods direct --dry-run
harnessedit experiment ablation memory --memory-variants cases dual --dry-run
harnessedit experiment extension tradeoff --dry-run
harnessedit experiment extension continual --dry-run
```

所有 dry-run 不调用模型。它们仍会验证配置、数据和所需 M0；D/E 还会检查本地权重及报告依赖。缺少前提时返回非零状态，不自动下载权重、训练 M0 或执行额外对照。

正式运行与重建报告：

```bash
harnessedit experiment main --generator qwen_image_edit_local \
  --results-root outputs/main/my-run
harnessedit experiment main --results-root outputs/main/my-run --report-only
harnessedit experiment extension tradeoff --report-only
```

重复同一命令会校验并恢复已有进度。改变方法、种子、memory 变体或有效运行配置时，应使用新的结果目录。`--report-only` 读取已保存的计划和结果，不启动服务；源结果缺失或未完成时不返回“完成”。

主实验和普通消融默认使用配置内容对应的运行目录。变体与 seed 各自拥有独立计划和可写 Memory。D/E 保留研究级计划和阶段快照结构。

```text
outputs/
├── runtime/
├── main/<run-id>/
├── ablations/<kind>/<run-id>/
├── extensions/<kind>/
├── qualitative/
├── services/
└── cache/
```

普通实验的运行目录包含 `manifest.json`、`resolved_config.json`、`state.json`，以及 `<variant>/seed-N/` 下的任务、原始结果和报告。在线分析另导出 `report/online_windows.csv`、`online_curves.csv` 及 Online−Frozen 的 `online_paired_*.csv`。

## 配置边界

- `configs/runtime/`：算法与工作流默认设置、模型标识和生成参数。
- `configs/benchmarks/`：原生数据、抽样比例与 Judge 协议。D/E 继续使用这里的抽样设置。
- `configs/training/`：Warm-up、Dev 与 MLP 训练。
- `configs/experiments/`：各实验的比较方法、变量、种子和输出位置。
- `configs/serving/`：服务副本和 GPU 布局。
- `configs/local.yaml`：可选的本机路径和服务端点；从 `local.example.yaml` 复制，排除版本管理。

本机配置只允许部署字段，不能覆盖路由目标、λ、评分或在线更新协议。环境变量指定的端点及 CLI 显式参数优先。兼容现有 `EDITROUTER_*` 服务变量；新项目自身的位置可由 `HARNESS_EDIT_ROOT` 指定，本机配置可由 `HARNESS_EDIT_LOCAL_CONFIG` 指定。

## 保留的实验语义

记忆消融明确采用 **检索与注入消融**：Empty / Cases / Principles / Dual 分别设置两类经验的读取开关。各臂保留原始反馈、证据存储与原生更新过程，M0 不被裁剪或改写。该配方不声称是“禁用某类记忆写入”的实验。

D 为 Qwen / FLUX、RISE / GEdit、五档有效 λ，共 20 个独立 Warm-Online 条件；每个条件从本模型 M0 开始。E 为每个生成器一条 ImgEdit → RISE → KRIS → GEdit 连续流，共 8 个阶段，阶段间继承 deployment 快照。D/E 不新增 Reset、重复 seed 或审计分支。

在线曲线默认使用 RISE、三个 seed、48 请求窗口、12 请求步长，跨运行标准差采用 `ddof=1`。只有一条有效曲线时标准差留空；没有配对 Direct 时相对延迟留空。所有曲线从保存的主输出重建，不使用 Probe 替换主输出。

四个 benchmark 的评分与类别平均方式、Train / deployment 快照校验、反馈批次屏障及计时边界继续沿用原实现。

## 开发与历史资料

```bash
python -m pytest -q
```

[架构与依赖](docs/ARCHITECTURE.md)、[迁移说明](docs/MIGRATION.md)、[逐文件迁移清单](docs/migration.json)、[验证记录](docs/VALIDATION.md)。

`tools/` 保存数据准备、旧 Judge 记录修复和测速工具。`docs/legacy/` 保存迁移前文档；其路径与接口仅用于追溯。历史结果归档和已有离线运行产物已按用户要求删除。原 `../EditRouter/cases/` 与 `examples/cases/` 中的案例输入均保留；后续新运行仍按各入口配置输出结果。
