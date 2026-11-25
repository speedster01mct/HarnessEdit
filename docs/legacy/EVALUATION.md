# 实验与经验迁移

从 ThinkwIMG 执行命令时先 `cd ./EditRouter`；已在项目目录时省略。先在独立终端启动与目标 Generator 一致的 `serve.sh`，详见 [README.md](README.md)。

## 1. 研究与设置

| 研究 | 比较 | 经验来源 | 用途 |
|---|---|---|---|
| `framework` | Direct、Cold、LLM Router、MLP Router、Warm-Frozen、Online-Quality、Online-Full | 当前模型的 Train | 验证框架适用于三个 Generator，以及冻结/在线经验的作用 |
| `transfer` | Direct、Cold、Warm-Frozen-Transfer、Warm-Frozen-Local | Qwen Train / 当前模型 Train | 固定 FLUX 或 BAGEL，验证经验跨生成模型迁移 |
| `external` | 默认 Direct、官方 Qwen-Image-2.1-PE-I2I 9B | 不使用经验 | 独立 PE 改写后一次编辑，Qwen3.8 评分 |
| `main` | `framework` 七项 + YAML 中选择的外部 Baseline | 按各设置定义 | 使用共同样本和 Direct 延迟基准输出主表数据 |

基础执行模式只有四个：Direct、Cold-Frozen、Warm-Frozen、Warm-Online。LLM/MLP 是额外的冻结选择器对照，Online 的 Full/Quality 是目标参数；默认一共七项。Full 权衡质量与成本，Quality 只优化质量但仍记录 Cost。

单次改写外部 Baseline 独立于框架模式，默认 `qwen-edit-pe`，八卡采用 2 PE + 1 Generator + 5 Qwen3.8 Judge，见 [BASELINES.md](BASELINES.md)。`editthinker` 使用专用 8B 反馈改写模型，最多五轮生成；`bash scripts/run_editthinker.sh --generator qwen_image_edit_local` 仅比较 Direct 与 EditThinker，默认保存到 `data/editthinker`，下载与启动见 [EDITTHINKER.md](EDITTHINKER.md)。外部参数统一位于 `configs/external_baselines.yaml`，通用入口默认方法列表位于 `experiments.yaml > external`；`external` 下用 `--methods` 选择外部方法时，始终自动包含 Direct 并先运行。同一结果目录下已完成的结果会复用。

Transfer 与 Local 均冻结，不引入任何 Benchmark Online 经验。预期 Transfer 优于 Cold，Local 通常优于 Transfer；是否成立由结果判断。跨模型迁移不代表跨 Agent 框架迁移。

## 2. 配置

[configs/experiments.yaml](configs/experiments.yaml) 管理：四个 Benchmark、三个 Generator、单 seed、输出根目录、框架设置列表、Online 目标列表、Warm-up 包和各模型快照。

```yaml
framework:
  modes: [direct, cold-frozen, llm-router, mlp-router, warm-frozen, warm-online]
  online_objectives: [quality, full]  # 只跑 Full 改为 [full]
router_checkpoints:
  qwen_image_edit_local: ../edit_benchmarks/warm_up/routers/qwen_image_edit_local/mlp/实际ID
  flux2_klein_9b: null
  bagel_7b_mot: null
memory:
  warmup_root: ../edit_benchmarks/warm_up
  snapshots:
    qwen_image_edit_local: null
    flux2_klein_9b: null
    bagel_7b_mot: null
```

快照为空时，新实验读取对应模型 `knowledge_active.json`；也可填写 `distilled/<id>/snapshot.json` 的实际路径。实验开始后固定快照和文件哈希，续跑不跟随活动指针变化。

各 Benchmark 的数据路径、比例、评分与 Online n 在自己的 YAML：

| 配置 | 数据默认位置 | 分层与主评分 |
|---|---|---|
| [risebench.yaml](configs/evaluation/risebench.yaml) | `../edit_benchmarks/RISEBench` | 四类推理；Accuracy 0–100% |
| [krisbench.yaml](configs/evaluation/krisbench.yaml) | `../edit_benchmarks/Kris_Bench/KRIS_Bench` | 七个推理维度，采样兼顾内部任务；Overall 0–100 |
| [imgedit.yaml](configs/evaluation/imgedit.yaml) | `../edit_benchmarks/ImgEdit/Benchmark/singleturn` | Basic 九类；Overall 1–5，类别均值等权 |
| [geditbench.yaml](configs/evaluation/geditbench.yaml) | `../edit_benchmarks/GEdit-Bench` | 英文十一类；Overall 0–10，类别均值等权 |

用 `test_subset.fraction` 设比例（1.0 为全量），或改用 `test_subset.count` 设数量。类别内打乱后交错推进，保存实际测试清单和顺序，所有模型/设置共用同一清单。KRIS 的报告不再细分到具体任务。

Online 的 `experiment.feedback_batch_size` 是一次经验提交包含的任务数。`auto` 等于实际 VLM 入口数；6 个入口则一批 6 项。设 12 则批内完成 12 项后才更新，不是每 6 项更新。`online_probe_trials_per_batch` 为每批额外学习比较预算（0 或 1）。

## 3. 独立 Warm-up

默认训练包 `../edit_benchmarks/warm_up`，冻结的 320 Train / 80 Dev 与图片保持现有布局，类别说明与来源见数据包 README。

训练对各模型分别生成与评分：类别 Dense 子集探索所有合法流程，其他任务包含 Direct 与补充候选。共同的输入侧计划可跨模型复用；图片和分数必须由相应模型真实产生。样本类别内打乱并交错推进。

```bash
cd ./EditRouter
bash scripts/run_warmup.sh --generator qwen_image_edit_local --collect
bash scripts/run_warmup.sh --generator qwen_image_edit_local --distill-only
bash scripts/run_warmup.sh --generator qwen_image_edit_local --dev-only
```

三步分别是采集 Train、从既有轨迹蒸馏、真实单路径 Dev。Train/Dev 使用严格原子评分；Dev 对 Cold/Warm 各选一条流程，不写入 Memory。案例/原则消融通过 `configs/warmup.yaml > dev.memory_variants` 控制。`report/dev.json` 同时记录共同有效样本的质量/成本差、改判数、改善/同分/负迁移数，以及无经验、低相似度、预算遗漏和可比较支持的检索诊断；三张 Dev 图保存在 `report/figures/dev/`。

已有轨迹可以直接指定来源，不重新生成或评分：

```bash
cd ./EditRouter
bash scripts/run_warmup.sh --generator qwen_image_edit_local --distill-only \
  --source-history ../edit_benchmarks/warm_up/history/qwen_image_edit_local/实际训练ID
```

未指定历史时优先采用本模型最近发布的采集指针；旧包的已发布来源和唯一历史也可读取，存在多份无明确来源的历史时需显式指定。Extract/Merge 都使用可用 VLM 的共享队列，按七个 Task Family 分组；每类最多规则数在 `default.yaml > routing.experience.distillation.max_rules_per_family`，默认 18。Manifest 的 `categories` 列出 Family 的任务、规则及 Workflow 覆盖。

旧训练轨迹无需重新生成或评分。复用已完成 Extract，重新按 Family 合并：

```bash
cd ./EditRouter
bash scripts/run_warmup.sh --generator qwen_image_edit_local --distill-only \
  --reuse-extract ../edit_benchmarks/warm_up/memory/qwen_image_edit_local/distilled/旧蒸馏ID
```

来源须与所选 Train 历史一致。旧文件不覆盖，新分类与 Prompt 使用新内容标识；不复用语义已改变的旧 Merge 缓存。`--reuse-knowledge` 只规范化并复用已有原则，不重新归纳；与 `--reuse-extract` 互斥。要利用粗分类重新总结方法，使用重新蒸馏或复用 Extract。

失败轨迹保留执行事实；无有效分数不制造质量收益，有效低分保留。就绪容差在 `warmup.yaml > readiness`。结构调整不要求重生成所有历史；旧 Workflow 的 recipe 与执行实现身份按实际保留。

### 两机 Part 采集

两台机器使用同一份数据、代码、seed 和 `collection_plans/`：

```bash
cd ./EditRouter
# 第一台；第二台改为 part2。
bash scripts/run_warmup.sh --generator qwen_image_edit_local --collect --part part1
```

合并两台 `history/<generator>/<id>/parts/part1` 与 `part2` 到同一父历史后，单机 `--distill-only --source-history 父历史路径`。Part 不能直接作为蒸馏来源。跨模型则分别采集，不能把 Qwen Part 改名成 FLUX Local。

最终快照位于：

```text
warm_up/memory/<generator>/
├── collection_active.json          # 真实采集历史指针
├── knowledge_active.json           # 已成功发布的经验快照指针
└── distilled/<id>/
    ├── snapshot.json
    ├── trajectories.jsonl
    ├── knowledge.json
    └── manifest.json
```

两类指针作用不同。蒸馏仅在成功后更新 `knowledge_active.json`，旧目录不覆盖；运行实验读取发布指针，而非按文件夹修改时间选取。

## 4. 一键框架实验

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench krisbench imgedit geditbench \
  --generator qwen_image_edit_local \
  --router-checkpoint ../edit_benchmarks/warm_up/routers/qwen_image_edit_local/mlp/实际ID
```

每个 Benchmark 顺序执行 **Direct → Cold-Frozen → LLM Router → MLP Router → Warm-Frozen → Online-Quality → Online-Full**，再统一汇总、绘图。七项使用相同测试清单、Judge 和 Direct 延迟基准；LLM/MLP 不加载 Harness Memory。改为 FLUX/BAGEL 时先切换服务及 `--generator`。一次调用只测试一个已加载模型，不自动重启模型服务。

MLP 必须使用已训练的 checkpoint；可通过 `--router-checkpoint` 指定，也可写入 `configs/experiments.yaml` 的 `router_checkpoints.<generator>`，前者优先。不会在 Benchmark 运行中自动训练。缺少配置时在第一项运行前报错；仅运行不含 MLP 的子集无需 checkpoint。

只跑选定设置：

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh imgedit geditbench \
  --generator bagel_7b_mot --methods direct,cold-frozen
```

Direct/Cold 无需 Memory。缺少 Local 会把相应 Warm 项记为 `missing_memory`，其他设置继续；无关模型的快照缺失不会阻塞当前实验。快照损坏、配置或服务模型不匹配仍报错。

`--dry-run` 只读数据并显示计划，不调用模型、不写输出。`--results-root data/experiments_new` 指定新的实验根目录；修改科学设置后不要混入旧结果。

## 5. 经验跨模型迁移

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench krisbench imgedit geditbench \
  --generator flux2_klein_9b --study transfer \
  --source-generator qwen_image_edit_local
```

目标模型固定，Qwen 经验与 FLUX 自身经验分别对照。同一框架实验已经完成的 Direct、Cold、Local 对应相同实验规格和目录，续跑读取已有图像，不重复生成。

没有目标 Local 时可明确只测 Cold/Transfer，并固定来源快照：

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh geditbench \
  --generator bagel_7b_mot --study transfer \
  --methods cold-frozen,warm-frozen-transfer \
  --source-snapshot ../edit_benchmarks/warm_up/memory/qwen_image_edit_local/distilled/实际ID/snapshot.json
```

`--local-snapshot` 覆盖本模型快照，`--source-snapshot` 覆盖迁移来源；二者不会互相替代。类别检索不因源模型不同而全部拒绝，但保留来源模型与评分协议，不把 Qwen 的成本当成目标模型的实测成本。

## 6. 调度与 Online

普通阶段每个 VLM 完成后立即领取下一任务；不按卡平均分配固定样本份额。Online 每批任务读取同一快照，全部完成后提交一次经验；批内也使用共享队列。可用卡减少时并行入口减少，续跑保留原批边界。

Transfer 的 Warm-Frozen 使用同一共享队列。`service_groups: auto` 优先读取 `data/service_pool.json`；清单缺失时按配置的主机、起始端口和步长探测 `/health`，发现 VLM 和 Generator 副本，不再默认为单 Worker。发现结果仅在当前进程内使用，不改写服务清单。启动日志显示 `workers=N` 和各 Worker 的 VLM 地址；逐样本的 `worker=1` 是入口编号。自定义清单通过 `EDITROUTER_SERVICE_MANIFEST` 指定。

Online 使用 Benchmark 的原生评分。本批更新其涉及的 Family，并检索同 Family 的旧方法原则；操作、输入模式和需求标签不再形成硬隔离。其余 Family 保留。无有效 Judge 分数不补零或制造经验；保留图片、状态与错误。额外 Probe 只产生学习信号，不替换主要输出。每个 Benchmark、Full/Quality 各自保存更新链，后续 Benchmark 从 Train 快照重新开始。

主要 Cost 计入路由、原语、Generator，包括 VerifyPE 第二次编辑。Judge、Online Probe 和蒸馏不计入主要 Cost，其实际调用单独记录。主 Cost 使用实际编辑延迟相对 Direct 的比值，调用数仅作诊断。

## 7. 结果与图表

```text
EditRouter/data/experiments/
├── selections/<benchmark>.json              # 共同测试列表
├── studies/<framework|transfer>/plan.json    # Memory 绑定、各设置结果位置与状态
├── studies/<study>/<generator>/<benchmark>/report/
└── runs/<benchmark>/<generator>/<setting>/<id>/
    ├── manifest.json
    ├── sample_results.jsonl
    ├── runs/seed-0/<sample>/
    └── memory/seed-0/                       # 仅 Online 创建
```

Frozen 直接读取固定 Train 快照，不创建空数值 Memory；Online 只在初始时建立本地副本，随后保存增量与父引用。Study 只引用真实实验目录，不复制一套样本。

`result.json` 展示真实 Generator Prompt、图片顺序、最终图和选择/实际执行流程；`trace.jsonl` 是简短阶段记录；完整细节与 Search/SVG/Skill 产物通过引用保留。终端显示阶段、完成数、顺序、Worker、实际 Workflow、执行/Judge 状态；Online 另有 round 和 Memory 提交记录。

主要四类图：

- Overall：每种设置的原生 Overall 和有效/计划样本数。
- Score–Cost：有效样本的原生质量与相对 Direct 的平均编辑延迟；横轴 `Relative editing latency (× Direct)`。
- Routing：决策时 Workflow；保留失败/退化前的选择，不按 Judge 有效性过滤。
- Warm Comparison：Frozen 与 Online-Full 的全体与配对子集比较；Transfer 研究则生成 Transfer Comparison。

Cost 定义为 `mean(method_seconds) / mean(Direct.method_seconds)`，Direct 为 1；分母来自本报告同 Generator、同测试清单的 Direct 运行。`method_seconds` 使用 `editing_active` 时钟，包含 VLM 分析、路由、辅助及 Generator 的真实执行，扣除客户端模型池与服务端排队等待；独立 Judge、Online Probe、凝练和批次等待也排除。`queue_seconds` 单独保留，不进入 Cost。Judge 等待图片时不会重复累计生成时间。

`overall.csv` 保留 `LatencySeconds` 与 `LatencyN`。旧 `editing_wall` 记录同时有 `queue_seconds` 时，重新汇总即可扣除排队，不改写历史图片或评分；缺少队列记录、没有完整时钟或没有 Direct 时，Cost 留空，不用调用成本或假设等待时间代替。各阶段原始请求耗时及其队列信息仍可用于诊断。

延迟比较默认 `routing.latency.reuse_analysis: false`。仅做质量复用时可开启分析缓存，但须单独报告该缓存模式。新计时/路由配置需要新实验目录，已有图片和 Judge 保留。

RISEBench 主指标为 **Accuracy (%)**：所有适用维度满分的有效样本比例。普通任务要求 AC/R/VP 全部 5 分；consistency-free 跳过 AC；逻辑任务使用映射后的 AC/R，不设 VP。报表可从旧 Judge 的 `completion` 重算；原连续加权分仍是现阶段 Online 的密集学习信号，不能把旧 Online 解释成按 Accuracy 学习。Judge 无效仍剔除并显示 n_valid/N。

ImgEdit/GEdit 按原生类别等权聚合；配对图仅使用共同有效样本，数量与 Overall 不同时会标明。无效评分剔除，不补零，不强制方法排名。

仅重建图表，不启动模型：

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench geditbench \
  --generator flux2_klein_9b --study transfer --report-only
```

补评已有图像，使用保存的实验 Manifest：

```bash
cd ./EditRouter
python scripts/evaluate_benchmark.py judge --experiment data/experiments/runs/实际实验路径
```

补评不会倒改历史 Online 学习状态。旧结果可用单实验 `report/visualize --results-root` 只读汇总，不会自动迁移或把过往实现标成当前实现。

## 8. 维护与验证

编辑、经验采集和 Benchmark 入口为 `run_editrouter.sh`、`run_warmup.sh`、`run_benchmarks.sh`；学习式基线使用 `train_router.py`。数据准备仍显式执行，不在实验中自动下载。

```bash
cd ./EditRouter
PYTHONPATH=src python -m unittest discover -s tests
```

离线回归使用 Fake backend；真实模型的显存、耗时和迁移收益须在相应服务上另行验证。

## 9. Router 基线训练与评测

| 设置 | 输入与决策 | Train |
|---|---|---|
| llm-router | 原始 instruction、全部有序 images、固定 Workflow 简介，当前 VLM 直接选一条 | 无 |
| mlp-router | 冻结图文表示＋Signature 等级/置信度，MLP 输出九条路径的预期质量 | 与 Harness 相同的 Warm-up 轨迹 |

普通 LLM 选择前不运行 Analyzer，不读取 Signature、先验分数或 Memory；非 Direct 路径选定后才按执行需要分析。MLP 使用同一 Signature 协议，不接收 Benchmark 类别或 Knowledge。原 Workflow 和原生 Judge 不变。

### 训练

设置在 `configs/router_baselines.yaml`。冻结 SigLIP 2 图文编码器，拼接八维需求的等级与置信度；小头比较 `100 → 100`、`128 → 64` 两种结构，使用 ReLU、Dropout 0.1，输出九个 Sigmoid 质量分。有效评分采用按任务归一的 Huber 损失，缺失项 mask，有效零分保留。Train 内按源图组验证容量/正则/轮数，再使用全部 Train 重训；80 Dev 不进入权重或 Memory。

采用质量回归而非“最佳 Workflow”硬标签，参考 [RouterBench §5.1 / Appendix B](https://arxiv.org/html/2403.12031v2)：其 MLP 预测各候选表现，搜索一至两层、每层 100 单元、ReLU 和 `0.001` 学习率。本实现补充图文与 Signature 输入、稀疏评分 mask，并复用当前计划成本计算 Full 目标；属于编辑任务适配。

```bash
cd ./EditRouter
# 显式下载特征编码器，不涉及 Generator 权重。
hf download google/siglip2-base-patch16-224 \
  --local-dir ../models/encoders/siglip2-base-patch16-224 \
  --include '*.json' '*.safetensors' '*.model'
# 可先单独查看数据覆盖，export 不调用模型。
python scripts/train_router.py export --generator qwen_image_edit_local
# 默认自动 export，无需先执行上一行。
python scripts/train_router.py train --generator qwen_image_edit_local
```

历史默认按源 Generator 活动采集指针解析。可指定 `--source-history 历史目录` 或 `--source-snapshot 快照文件`，二者互斥；两机 Part 先合并到父历史。旧流程按真实 recipe 核对，不将同名复合流程的评分混入当前动作。缺少某条正式路径的有效观察会列出缺口，补采 Train 后再训练。

默认 `mlp.signature_source: current`：先用当前服务入口共享队列分析 Train 输入并缓存 Signature，**不重新生成图片、Judge 或蒸馏**。已确认旧 Signature 可用时加 `--signature-source history`，会标记为历史 Schema 兼容特征；旧记录无法证明与当前 Prompt 完全相同。`--without-signature` 训练输入消融，不做 Signature 分析。

要复用已导出的表，使用 `train --observations export输出目录`。编码器/MLP 默认 CPU，设备、线程、内部验证比例和训练参数可在 YAML 调整。任务特征缓存可复用，运行代码不自动下载模型。

SigLIP 2 文本使用小写、固定长度 padding 和 tokenizer 的溢出分段接口，长指令的全部片段取平均，不调用新版 GemmaTokenizer 已移除的 `prepare_for_model`。此提取协议与旧缓存按内容身份隔离；若已有旧协议 MLP，需要复用 Train 轨迹重新训练小头，无需重跑图像生成或评分。

发布在 `../edit_benchmarks/warm_up/routers/<source_generator>/mlp/<router_id>/`：`checkpoint.pt` 为小头权重；`manifest.json` 绑定数据、编码器、Signature 协议、源 Generator 和权重内容；另有 `feature_schema.json`、`observations.jsonl`、`training_report.json`。编码器与任务缓存独立保存，不复制进每个 checkpoint。不按目录时间猜最新模型。

### Dev

```bash
cd ./EditRouter
python scripts/train_router.py dev --generator qwen_image_edit_local \
  --checkpoint ../edit_benchmarks/warm_up/routers/qwen_image_edit_local/mlp/实际ID
```

Cold、LLM、MLP、Warm 在每个 Dev 任务各选并执行一条 Workflow，使用独立 Harness Judge；需已有该模型的冻结 Train Memory 才能比较 Warm。结果和三张图位于 checkpoint 的 `dev/<target_generator>/<id>/report/`，不写经验。

### 四个 Benchmark

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench krisbench imgedit geditbench \
  --generator qwen_image_edit_local --study router \
  --router-checkpoint ../edit_benchmarks/warm_up/routers/qwen_image_edit_local/mlp/实际ID \
  --results-root data/router_experiments
```

`--study router` 仅执行 Direct → Cold-Frozen → LLM Router → MLP Router → Warm-Frozen → 汇总 → Overall、Score–Cost、Routing；默认 `framework` 已包含两个 Router 基线及 Online，共七项。六入口动态领取任务，共享两个 Generator。冻结 Study 不生成空的 Online 图。Harness 在本 Study 使用 `prior_profile=auto`，原 framework / transfer 的领域配置不变。

- `--methods llm-router,mlp-router`：只跑这两项，无需 Harness Memory。
- `--objective quality`：统一切换目标，默认采用基线 YAML 的 full。MLP Quality 取最高质量，Full 减共同计划的增量成本；LLM Full 根据候选步骤/生成次数权衡。
- `--selection-only`：关闭 Harness 额外的经验执行指导，保留 Workflow 原生能力，用于单独比较选择器。
- `--report-only`：只汇总与绘图，不调用模型。

不同目标、权重和执行控制有不同结果 ID；Study 报告按当前 plan 绑定结果。需要同时保留两套对照报告时使用不同 `--results-root`。

跨模型 MLP 保持同一个源 checkpoint，改 `--generator flux2_klein_9b` 或 `bagel_7b_mot`。若 Harness Warm-Frozen 也采用 Qwen Memory，加 `--source-generator qwen_image_edit_local`。Local 则使用目标模型 Train 轨迹训练另一 checkpoint；测试会核对 checkpoint 的 Train/Dev 输入与 Benchmark 是否重叠。

单例使用 `python run.py edit --image input.png --instruction '...' --router-strategy llm`；MLP 改为 `--router-strategy mlp --router-checkpoint 实际目录`。与固定 `--workflow` 互斥。

任务结果位于 `data/router_experiments/runs/<benchmark>/<generator>/<setting>/<id>/`；报告在 `studies/router/<generator>/<benchmark>/report/`。真实策略、权重/Prompt 身份和所选路径保留在 result；MLP 候选预测保存在 details，不伪造先验推荐或 Memory 命中。

Cost 包含真实选择、所需分析、原语和 Generator，排除最终 Judge。本地编码与小头推断计入编辑耗时，训练用时及参数量另记。

设计参考 [RouteLLM](https://arxiv.org/abs/2406.18665) 的任务表示与学习式选择、[RouterBench](https://arxiv.org/abs/2403.12031) 的质量—成本评测；此处是编辑 Workflow 的适配，不是官方复现。编码 API 依据 [SigLIP 官方说明](https://huggingface.co/google/siglip2-base-patch16-224)。

## 10. 经验校准与时间表

Warm 使用同任务可比结果相对于共同先验候选的胜/平/负支持，按独立任务数收缩，不把单个赢家当成其他方法的反例。参数集中在 `routing.experience.calibration`：`offline_weight`、`online_weight`、`support_shrinkage` 和 `tie_margin`。Full 的时间权重为 `routing.utility.latency_weight`。每轮实验将本地实测时间表固定在 `manifest.json` 的 `latency_reference` 中，恢复运行沿用它；新增观测只供后续实验使用。

普通阶段保持共享任务队列；两个 Online 设置保持 n 个任务轮末提交。每批可配置 0–2 个 Probe，优先比较 Online 改判与固定 M0 策略，Probe 不替换本任务输出，也不计入主 Cost。

复用已采集 Train 历史做覆盖审计、按源图分折的可观察回放，并导入模型与执行契约一致的 trace 阶段计时：

```bash
cd ./EditRouter
python scripts/calibrate_routing.py --generator qwen_image_edit_local --replay --collect-timing
```

默认按 Warm-up 发布指针选择历史，也可传 `--source-history ../edit_benchmarks/warm_up/history/...`。脚本不调用 VLM/Generator，不修改数据或原快照，不自动覆盖阈值；结果写入 `data/calibration/routing.json`。执行契约不符或只有快照、没有原始 trace 的时间不会导入；目标机器缺少实测参考时不会从旧调用数推算秒数。回放只使用所有候选都有真实可比观测的 Train 任务，不能视为整个测试集性能。

蒸馏生成成功仅表示技术可用；`manifest.json` 的 `dev_status` 与独立 `validation_status.json` 区分是否做过真实 Dev 验证，不为运行增加审批流程。
