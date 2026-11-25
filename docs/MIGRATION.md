# 从 EditRouter 迁移

源代码基线与逐文件去向记录在 `migration.json`。原 `EditRouter/` 未修改。代码、配置、测试、Prompt、技能文件、许可和来源说明保留迁移记录；权重、原始 benchmark 和旧项目运行状态保留原位置。后续已按用户要求删除新目录中的实验结果归档和离线运行产物，对应清单项标记为已移除。

## 路径对应

| 原路径 | 新路径 |
|---|---|
| `src/editrouter/` | `src/harnessedit/`，编辑算法模块保留原职责 |
| `evaluation/paths.py` | `common/paths.py`；实验输出默认值移到 `experiments/paths.py` |
| `evaluation/contracts.py` | `common/{identity,costs,samples}.py`、`experiments/specs.py`、`judging/contracts.py` |
| `evaluation/{runner,execution,online,distilled,analysis_cache}.py` | `experiments/engine/`；通用队列移到 `common/concurrency.py` |
| `evaluation/{outcome,learning,rubric,judge,prompts}.py` | `judging/` |
| `evaluation/{risebench,krisbench,imgedit,geditbench}` | `benchmarks/` |
| `evaluation/{report,visualize}.py` | `reporting/{aggregate,plots}.py` |
| `evaluation/studies/` | `experiments/extensions/`；服务管理到 `serving/`，报告到 `reporting/` |
| `evaluation/planning.py` | `training/planning.py` |
| `training/paths.py` | `memory/layout.py` |
| `memory/snapshot.py` 的 Train 发布校验 | `training/publication.py` |
| `scripts/services/` 与 `serve_prompt_enhancer.py` | `src/harnessedit/serving/` |
| `services.py` | `serving/pool.py` |
| `qualitative*.py` | `experiments/qualitative*.py` 与 `serving/qualitative.py` |
| `run.py` 的编辑逻辑 | `src/harnessedit/edit.py`；根入口只作兼容转发 |
| 数据准备、修复、测速、演示脚本 | `tools/` |
| `configs/default.yaml` 等 | `configs/runtime/` |
| `configs/evaluation/` | `configs/benchmarks/` |
| `configs/{warmup,router_baselines}.yaml` | `configs/training/` |
| 原 `experiments.yaml` | `configs/experiments/legacy.yaml`，仅供旧 suite 兼容 |
| `cases/` | `examples/cases/` |
| 原根目录文档 | `docs/legacy/`，不作为新命令参考 |
| 旧 `reports/`、`harness_results/`、`harnessedit_results/` | 新目录中的归档副本已按用户要求删除；旧项目内容未改动 |

## 行为边界

当前九个工作流、三类生成器、四个 native benchmark、外部 PE / EditThinker、训练 / Dev、MLP、迁移、D/E 和定性入口均保留。没有新增 ATR / EditRefiner 执行实现。

新增独立主表和消融配方；旧 framework 七项仍可经兼容 suite 重现。新记忆配方定义为检索与注入消融，不声称关闭对应数据的存储。在线曲线按实际保存的主输出重新计算。

原环境版本保留。统一包支持 editable 安装；wheel 包含默认配置、技能、Prompt 和服务启动器。模型依赖仍由原环境管理，不在安装核心包时自动下载大模型或安装全部 GPU 依赖。

## 旧资产

代码身份包含源码内容及相对路径。新包身份与旧包不同，新实验使用新结果目录。不得将旧 manifest 改名或绕过哈希校验后继续写入。已有 Train / deployment 资产仍按各自契约检查；适用性不足时由明确的兼容性检查处理。

新目录不再保留旧 CSV、实验图表、forecast 和历史报告归档，也已删除 `outputs/smoke/` 的离线演示产物。原 `../EditRouter/cases/` 和新 `examples/cases/` 的六张案例输入及说明文件均保留。迁移清单中的 `previous_destination` 仅记录已删除副本的原位置，不表示结果仍然存在。

旧服务环境变量保留，GPU 启动租约与旧程序协调。运行数据和权重不会被自动移动、覆盖、下载或清理。
