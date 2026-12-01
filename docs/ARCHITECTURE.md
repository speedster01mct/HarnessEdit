# HarnessEdit 架构

主服务固定为八张 A800：四份单卡 Qwen3.5-9B 框架 VLM（GPU 0–3）、两份单卡 Qwen3.8-27B Judge（4–5）、两份所选生成器（6–7）。`serving.pool` 分别租用三类模型；Judge 请求只在 Judge 副本间调度。`config.with_service_group` 分别绑定框架与评分端点，`evaluator` 不再被 `mllm` 强制覆盖。pool manifest 和续跑拓扑记录 Judge 身份与 GPU 分配。专用 baseline 可与 9B 共卡，其请求按物理 GPU 互斥。

当前日常入口采用 Bash：`run_case.sh` 进入 `case.py`，`run_benchmarks.sh` / `run_baselines.sh` 共用 `experiments/benchmark.py` 的显式任务矩阵，`run_warmup.sh` 和 `train_mlp.sh` 分别进入两个独立生命周期入口。这些入口直接调用下方已有 runtime / engine，不依赖 console-script 安装或统一 CLI 转发。旧 main / ablation / extension 入口继续兼容。

`common/generators.py` 在读取边界统一 Qwen 名称和 Flux 别名，旧发布文件及哈希保持不变。`common/run_paths.py` 提供默认路径和已发布资产指针；warm-up 工作区引用原始冻结数据并验证 manifest，数据与新运行产物分别存放。

编辑请求只有一个执行链：TaskRequest → Profile → Router → Workflow / Primitives → Input assembly → Generator → Artifacts。CLI、benchmark、训练和定性实验复用 `runtime.factory.build_runtime`；测试与离线演示通过显式 backend 注入复用同一构建路径。

服务实现沿用原 EditRouter 的 Bash 进程管理和本地模型加载主干，当前职责为：

| 服务文件 | 职责 |
|---|---|
| `scripts/serve.sh`、`serving/launch.py` | Bash 入口、部署预设和显式路径展开 |
| `serving/launch.sh` | GPU/端口分配、进程启动、日志和退出清理 |
| `serving/qwen3_vl.py` | 与旧版相同的 `AutoModelForImageTextToText` / `AutoProcessor` 本地加载、普通 VLM HTTP 推理 |
| `serving/image_edit.py`、`generator_adapters` | 沿用旧版的生成器加载和编辑路径 |
| `serving/pool.py` | 端点与资源租约、就绪后发布服务清单、清理当前启动器拥有的进程 |

VLM 服务、图像服务与生成器适配器直接从原 `EditRouter/scripts/services/` 迁入，适配本项目的配置、路径和模块名；保留原生模型加载和生成逻辑，以及 9B/27B 独立服务和 4/2/2 分配。VLM 请求保留 schema 提示和输入 token 预算检查。新增的依赖预检层和第三方 token 掩码已删除；提炼采用 schema 提示加项目内严格字段校验，不需要 `lm-format-enforcer` 或 `jsonschema`。模型加载就绪后才发布活动池，避免任务连接仍在加载的进程。回归测试覆盖两包均不可导入时的 Bash 启动入口和提炼、合并链路。

## 模块职责

| 模块 | 所有权 |
|---|---|
| `common` | 路径、原子读写、不可变资产、内容身份、样本契约、通用并发与 usage |
| `runtime/profile/router/workflows/primitives` | 编辑方法与实际执行 |
| `memory/knowledge` | 经验存储、检索、原则蒸馏、deployment 导出和技能资源 |
| `backends` | 客户端协议、图像传输和外部搜索 |
| `serving` | HTTP 模型服务、适配器、进程生命周期、健康检查、资源租约和拓扑 |
| `judging` | 通用 Outcome、训练 Harness Judge、评分契约和缓存 |
| `benchmarks` | 四库各自的数据、原生 Prompt、Judge、scoring 及薄报告适配 |
| `training` | Train / Dev 生命周期、训练包发布校验和 MLP 训练 |
| `experiments/engine` | 共用样本执行、生成 / Judge 恢复、批次反馈和 Online 提交 |
| `experiments/main.py`、`ablations.py`、`extensions` | 各实验入口和专属编排 |
| `experiments/profiles.py` | 配方展开、运行身份、变体 / seed 隔离、状态和预检输出 |
| `experiments/recipes.py` | 普通比较实验共用的模型 / benchmark / 方法调度，兼容旧 suite 接口 |
| `reporting` | 统一统计、原始结果读取、native 汇总、在线曲线和研究图表 |

基础运行和服务代码不得导入实验编排或训练任务；这条规则有静态回归检查。训练发布包校验位于 `training/publication.py`，通用 memory 加载不再反向依赖训练数据集。原 `evaluation/contracts.py` 按执行身份、调用成本、样本、实验规格和评分契约拆分，基础 Runtime 不再导入实验层。

## 配置与执行

普通实验配方显式列出方法，不隐式展开其他研究。所有方法仍进入相同的 native runner。调度器将解析后的 `ProjectConfig` 直接交给执行器，执行器深拷贝后绑定工作池与在线快照，避免覆盖丢失和不同任务之间的配置污染。

配置文件按运行配置、原生 benchmark、训练、实验配方和部署拓扑组织。本机配置只允许路径、端点和认证环境变量。服务预设只作有限的部署字段展开，不提供任意 YAML 继承或代码执行机制。

普通比较实验按 variant / seed 划分可写状态；每个流独立绑定初始 M0。D 的条件互不继承，E 的阶段显式接续，二者复用 engine 的反馈过程。终态快照导出成功后才完成 E 阶段。

## 身份与恢复

运行 manifest 记录有效配方、方法、生成器、benchmark、seed、变体和语义配置身份。原生 job 另记录样本、Judge、Memory、反馈策略与方法身份。算法、有效参数或冻结资产改变时拒绝复用同一运行目录。

机器部署字段不进入方法的科学身份；部署拓扑仍单独记录，保留原研究的延迟可比性校验。服务日志和进程状态按机器 / 会话隔离。GPU 启动租约继续与旧 EditRouter 使用同一节点锁命名，避免新旧项目在同一机器重复分配 GPU。

报告从已保存的主输出构建。report-only 不重新选择工作流、调用 Judge、跟随新的 active M0 或启动服务。缺失结果、重复样本、缺失资产和未完成运行不能被报告为完成。

## 数据与时间

benchmark 私有评分上下文不进入 TaskRequest。四库保留各自的类别、量纲和聚合协议；共享的是传输、缓存、统计与输出能力。

主要编辑时间继续扣除已记录的模型排队，并排除独立 Judge 与任务后的学习；工作流内部 Verify 仍属于编辑过程。Online 的整批任务完成后才提交反馈，Probe 是学习观察，不替换主输出。记忆消融只改变检索 / 注入，不改变反馈记录和更新规则。
