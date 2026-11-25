# 普通 LLM Router 与 Signature 辅助 MLP Router 构建方案

> 部署更新（2026-11-25）：下文四卡 / 六 VLM 的分配与共用 Judge 描述为历史记录。当前统一使用 4×Qwen3.5-9B、2×Qwen3.8-27B Judge、2×Generator，见[当前 README](../../README.md#启动服务)；定性服务传入八个 GPU，见[更新后的定性指南](QUALITATIVE_CASES.md)。

更新：2026-11-12。核心实现已落地，包括直接 LLM 选路、九输出 MLP、轨迹导出/训练、Dev 和四 Benchmark 的 router Study。操作见 [EVALUATION.md](EVALUATION.md#9-router-基线训练与评测)。真实训练和 Benchmark 须由用户在模型服务就绪后执行。

## 1. 定义与客观判断

| 方法 | 选择时看到什么 | 决策方式 | Warm-up 轨迹 |
|---|---|---|---|
| **LLM Router** | 原始 instruction、有序 images、各 Workflow 简介 | 当前多模态 LLM 直接选择一个 Workflow | 不使用 |
| **MLP Router + Signature** | instruction/images 的冻结特征＋LLM 提取的八维 Signature | 从轨迹学得的质量预测 | 与 Harness 相同的 Train 观察 |
| HarnessEdit | 当前任务分析、Signature、可执行方案 | 任务先验结合案例与凝练经验 | 使用 |

**这两项基线合理，但回答不同问题。** 普通 LLM Router 检验“通用模型凭任务和方法说明能否直接选好流程”；MLP Router 检验“将同样的轨迹压缩进小模型，并提供同样的需求表示，是否已足以替代经验机制”。

给 MLP 加 Signature 有助于构造有竞争力的基线：不必从几百个任务中重新学会识别推理、外部知识、精确结构等需求。但 Signature 是**输入侧的语义先验**，不是 Workflow 的实测质量经验，也不是手设 Workflow 分数；MLP 仍须从轨迹学习需求与实际效果的关系。

不加 Signature 的 MLP 也是合法对照，并非天然不公平。本方案将它作为输入消融；主基线明确称为 **Signature-assisted MLP Router**，不称为整个系统无需 LLM 的 Router。

## 2. 信息边界与执行顺序

上一版把普通 LLM 放在共用 Analyzer 后，并提供 Profile、Analysis 和 Signature。这不符合本次“直接 LLM Router”的定义，需要纠正。

```text
LLM Router
  instruction + images + 固定 Workflow 简介
    → LLM 选择 → 所选路径需要的执行准备 → Workflow → Generator → Judge

MLP Router + Signature
  instruction + images → 冻结图文特征
  instruction + images → 当前 Task Analyzer → 八维 Signature
    → MLP 预测并选择 → 共用执行器 → Generator → Judge

HarnessEdit
  Task Analyzer → Signature / 任务分析
    → 原有先验、案例与原则决策 → 共用执行器 → Generator → Judge
```

| 信息 | 普通 LLM Router | 主 MLP |
|---|---|---|
| 原始指令与图片 | 直接多模态输入 | 冻结图文编码 |
| 八维需求等级和置信度 | 选择前不提供 | 提供 |
| Profile / Task Analysis 的其他字段 | 选择前不提供 | 不作为主 MLP 输入特征 |
| prior 分数、推荐路径、Benchmark 领域加分 | 不提供 | 不提供 |
| Cases、Knowledge、检索结果 | 不提供 | 不提供 |
| Train 实测质量 | 不提供 | 训练监督 |
| 测试类别、参考答案、测试 Judge 反馈 | 冻结选择时不提供 | 冻结选择时不提供 |

两者是不同的信息条件。MLP 与 Harness 共用 Signature，减少任务理解能力差异；普通 LLM 保留原始任务直接决策的定义。不声称所有方法逐字段相同。

### 2.1 共同 Workflow 空间

保持九个正式 Workflow，不新增原语或复制执行流程：

| ID | Workflow | 简要事实说明 |
|---|---|---|
| W0 | DirectPE | 原始指令和图片直接交给 Generator |
| W1 | GroundedPE | 定位、绑定编辑对象后组织输入 |
| W2 | ReasonedPE | 推导需要呈现的状态或关系后执行编辑 |
| W3 | ConstrainedPE | 明确修改、保持和约束条件后执行编辑 |
| W4 | EvidencePE | 检索所需外部文本或图像证据后组织输入 |
| W5 | SkillGuidedPE | 查阅适用 Skill，并据此组织编辑输入 |
| W7 | StructurePE | 生成并渲染结构草图，作为辅助条件编辑 |
| W8 | HybridPE | 组合两个互补核心准备步骤后执行编辑 |
| W9 | VerifyPE | 初次编辑后检查、生成简短修订，再编辑一次 |

W6 已删除，不恢复 RegionPE。普通 LLM 的候选按固定 ID 排列，简介长度相近，不暗示哪条通常最佳。

选择前可排除配置禁用、服务缺失、Generator 输入能力或调用预算确定不允许的路径。普通 LLM/MLP 不先经过 `SignaturePrior` Top-k，也不借用 `automatic_reason()` 等相关性过滤替它们选候选。共同执行能力与 Harness 自己的任务偏好筛选必须分开。

### 2.2 选路后绑定执行细节

普通 LLM 选择前不运行 Analyzer。选择非 Direct 路径后，当前执行器若需要 Task Analysis 来绑定 Skill、确定 Search 目标或编译 Hybrid，可以在这时运行共用 Analyzer。它只准备已选路径，不再运行先验排序或经验重排。

选择 Direct 时复用现有直接编辑旁路，避免分析未使用的 Profile/Signature。Skill/Hybrid 沿用共同绑定算法；实际执行契约不满足时使用共同失败/回退规则，分别保留决策与执行路径。

需区分“选择器有没有看到 Signature”和“Workflow 执行是否需要分析”；后者的实际调用仍计入成本。

## 3. 普通 LLM Router

沿用当前 Worker 的 Qwen3.8-27B 多模态接口，不新增模型服务。选择输入仅为统一目标、固定 Workflow 简介、原始 instruction 和全部有序 images。

不先生成 Signature，不提供先验建议或历史，也不提前展示已分析出的适用 Skill/Hybrid 组合。图片以真实多模态消息传入，不用文件名代替。

输出只需名称与一句理由：

```json
{
  "selected_workflow": "ReasonedPE",
  "decision_reason": "The requested change depends on inferring the next visible state."
}
```

不同时改写 Generator Prompt 或追加原语，所选 Workflow 自己完成执行。

Quality 的核心 Prompt：

> Given the editing instruction, the input images, and the workflow descriptions, choose the workflow expected to produce the best edit. Consider what difficulty the workflow addresses in this task. DirectPE is appropriate when the original request already supplies sufficient editing conditions. Return one workflow name and one short reason.

Full 在同一 Prompt 增加“权衡预期改善与额外执行开销”，并在简介保留客观步骤和生成次数；不提供 Harness 的质量预测或 utility。普通 LLM 依据步骤说明判断成本，不能宣称它与数值优化器进行了完全相同的成本求解。

默认温度 0，复用现有 JSON 接口与统一格式重试预算。候选无效时请求格式修正，不用 Harness 推荐替代答案。Prompt 在 Dev 冻结。

现有空经验 Cold-Rerank 可能读取 Signature、先验建议和候选分数，是 Harness 重排消融，**不等于本基线**。

## 4. MLP Router + Signature

### 4.1 输入表示

对任务 \(x=(u,I_1,\ldots,I_m)\)，主输入为：

\[
z(x)=[E_T(u),E_I(I_1),\operatorname{Mean}_{j>1}E_I(I_j),m,b_{ref},s(x)].
\]

- `E_T/E_I` 是冻结文本/图像编码器，不用 Warm-up 评分微调。
- 首图与其余图分别表示，避免把编辑底图与参考图混在一起；无参考图时使用零向量及 presence 标记。
- `m` 为图片数，`b_ref` 表示是否有额外图片。
- `s(x)` 为八个需求的等级与置信度，共 16 维；等级按 `none/low/medium/high → 0/1/2/3` 后归一。

八维沿用当前 Schema：目标定位、推理、约束、外部证据、领域指导、区域控制、结构控制、验证。区域需求仍可服务 Grounded 等路径，不因 RegionPE 已删除而私自修改 Signature。

主 MLP 不输入手设质量、先验推荐、Benchmark 身份、Memory 命中或测试反馈，也不额外输入整段 Task Analysis。任务 ID 和图片哈希只用于缓存/隔离，不进入网络。

建议采用冻结的 `google/siglip2-base-patch16-224` 编码图文，避免主基线只有 TF-IDF 或八维数字。多语言编码及特征用途见 [官方模型卡](https://huggingface.co/google/siglip2-base-patch16-224) 和 [论文](https://arxiv.org/abs/2502.14786)。编码接口已接入；本地权重需要用户显式下载，代码不自动下载。

读取编码器自身长度限制，长指令按 token 窗口编码后汇聚，不能静默只保留开头。模型版本、图像预处理、文本分段与池化冻结。参考图均值是紧凑表示，不声称保留全部顺序和空间细节；Signature 补充任务语义，不替代图像输入。

### 4.2 Signature 的来源与消融

训练和测试使用与 Harness 相同的 Profiler、Prompt、等级及最终校准结果。复用分析缓存时核对协议；协议变化可以重新分析输入，不必重新生成训练图片。

它提供一致的需求表示，但不把 Harness 的阈值选路结果当答案。论文应称为“frozen multimodal task features and LLM-derived task signatures”，分别报告冻结编码器与可训练头规模。

只增加一个必要消融：**MLP without Signature**。使用同一编码器、轨迹和训练协议，去掉 16 维 Signature，保持相同隐藏层；输入变化带来的参数差异如实记录。不用更弱的文本特征替代主 MLP。

### 4.3 输出与监督含义

当前目录固定，第一版使用一个共享 MLP、九个质量输出：

\[
\hat{\mathbf q}_\theta(x)=\sigma(\mathrm{MLP}_\theta(z(x)))\in[0,1]^9.
\]

隐藏层比较 `100 → 100`、`128 → 64`，ReLU、Dropout 0.1。前者参考 [RouterBench Appendix B](https://arxiv.org/html/2403.12031v2) 的 MLP 设置；本实现使用 SigLIP 2 图文表示与稀疏质量监督，不是官方复现。只训练 MLP，不训练编码器，不再调用 LLM 给候选打分。输出顺序按正式 Workflow ID 固定。

预测含义为“为此任务选择该 Workflow 后，共同执行器交付结果的质量”。Skill/Hybrid 的具体绑定使用固定共同编译器；编译器变化会改变动作含义，需要检查历史兼容性。

采用质量回归，不把已观察赢家当作全候选最优。它保留非赢家路径的反馈，也使 Quality/Full 共用同一套权重。

### 4.4 Warm-up 数据

使用独立训练包的 **320 Train**，保留 **80 Dev** 评估冻结路由。MLP 与 Harness 读取同来源 Generator、同一批 Train 观察，不依赖 Knowledge 是否已蒸馏。

导出表保留输入、Signature、每条 Workflow 的有效归一化质量、观察次数和原始 trajectory ID。Generator/Judge、配方、回退与实际用量沿原 ID 在既有历史中追溯，manifest 绑定来源与内容，不再复制完整轨迹。

- 有效零分正常使用；未执行或无效 Judge 不补零。
- 同一输入的全部路径、seed 与重复轨迹共同归组；重复导入去重。
- 同动作且执行/评分上下文一致的多次有效试验先取均值并保留次数，不让重复次数改变任务权重。
- 当前标准回退得到有效评分时，可监督“选择该动作的交付效果”，但保留回退标记，不能写成原计划成功的证据。
- 旧版复合 SkillGuided 不能按名称当作当前单核心。核对步骤、生成次数和绑定契约，不兼容观察不进入当前监督；仅 Memory 分类变化不重生成图片。
- 审计每条路径的有效任务数与 Dense 可比任务数。正式动作完全没有有效训练数据时先补采 Train，不让未训练输出参加正式比较。

两机 Part 读取合并后的父历史。显式来源优先，否则沿用源 Generator 活动采集指针，不按目录时间猜最新历史。

### 4.5 稀疏训练与目标选择

令 \(O_i\) 为任务 i 实际观察且有效评分的路径集合：

\[
\mathcal L(\theta)=\frac1N\sum_i\frac1{|O_i|}
\sum_{w\in O_i}\operatorname{Huber}(\hat q_{\theta,w}(x_i),q_{iw}).
\]

仅对有有效观察的任务求和，`N` 为这些任务数。缺失项 mask，按任务归一，避免 Dense 任务因路径多而主导训练。第一版只有这个监督损失，不加入先验伪标签、RL 或规则蒸馏。

稀疏观察存在采集偏差，不能当作完整质量表。Dense 提供跨路径比较，稀疏数据补充覆盖；覆盖不足只在 Train 补采，不根据 Benchmark 表现补标签。

\[
w_Q^*=\arg\max_{w\in\mathcal A(x)}\hat q_{\theta,w}(x),\qquad
w_F^*=\arg\max_{w\in\mathcal A(x)}[\hat q_{\theta,w}(x)-\lambda\widehat{\Delta C}(x,w)].
\]

`A(x)` 按运行能力与实际执行契约确定，不按 Harness 相关性/质量先验截断。Full 增量成本复用共同计划与调用估计，使用目标 Generator 成本，不混入先验质量。权重已含缩放时不重复惩罚。

Quality/Full 共用质量模型，只改变目标。真实 Cost 来自执行记录，不以预测成本代替。成本已有执行契约，第一版不额外学习成本头。

### 4.6 训练与 Dev

1. Train 内按原始图组固定划分 80/20，全部路径共同归组，用已有轨迹选择容量、正则与轮数。
2. 默认 AdamW、学习率 `1e-3`，最多 200 epochs、patience 20；只比较 `100 → 100` / `128 → 64` 及少量正则。
3. 编码器固定；任何拟合式归一化仅用内部训练部分估计。
4. 选择完成后，以全部 320 Train、固定轮数训练正式模型。
5. 80 Dev 每个任务仅选择并执行一条路径，与同目标 Cold-Frozen、Warm-Frozen 比较，生成 Overall、Score–Cost、Routing。

不每个 epoch 生成 Dev 图片，不遍历 Dev 全部路径；Dev 不写入最终权重或 Memory。方法配置在 Benchmark 前冻结。checkpoint 保留训练来源，测试即使不加载 Memory，也检查 Train/Dev/Test 源图组重叠。

## 5. 实验与公平解释

### 5.1 冻结基线

| 设置 | 主要问题 |
|---|---|
| Direct | Generator 基础编辑能力 |
| Cold-Frozen | Harness 输入侧先验是否有效 |
| LLM Router | 原始任务＋方法简介能否直接完成选择 |
| MLP Router + Signature | 同轨迹训练的小模型是否已足够 |
| Warm-Frozen | 案例与原则机制的完整作用 |

统一任务、顺序、seed、Generator 参数、Workflow 实现和原生 Judge。Suite 统一指定 `quality` 或 `full`；不能将质量导向基线与成本导向 Harness 的分数差全部解释为路由能力。

独立 router Study 中 Harness 的 `prior_profile` 使用 `auto`，不额外获得 Benchmark 名称对应的领域加分。已完成的 domain-informed framework 结果保留并注明信息条件，不改写原实验结果。

完整 Warm-Frozen 还可能通过经验改善执行 Prompt。单独比较选路时再做一项 **selection-only** 控制：关闭 Harness 额外 `execution_guidance`，保留 Workflow 自己的全部能力，与 LLM/MLP 比较。完整系统收益与选路收益不能混为一谈。

MLP without Signature 是输入消融，Cold-Rerank 是重排消融，不与主基线混名。不预设 Harness 一定胜出。

### 5.2 跨 Generator

- **MLP-Transfer**：Qwen 轨迹训练的预处理与权重冻结，用于 FLUX/BAGEL；Full 重算目标 Generator 成本。
- **MLP-Local**：目标 Generator 在同一 Train 任务上收集轨迹，按相同协议训练。
- 对齐 Harness Transfer/Local 的训练任务和有效反馈来源，不用目标 Benchmark 分数训练冻结 Router。
- 普通 LLM 没有待迁移训练经验，在每个 Generator 上为零历史方法，不增加 Transfer Memory。

学习式 Router 同样可能迁移良好，[RouteLLM](https://arxiv.org/abs/2406.18665) 已提供相关实例。本方案是编辑 Workflow 的基线设计，不是其官方复现，不能提前假设小模型一定泛化差。

### 5.3 Online 后续再做

第一版 LLM/MLP 冻结；未给它们更新能力时，不声称已证明 Harness 的 Online 更新优于学习式更新。

以后增加 MLP-Online 时，提供相同轮末反馈、Probe 预算与历史回放，轮末更新一次，下一轮统一权重。训练/凝练开销单列，沿用当前学习信号不计入主执行 Cost 的口径。普通 LLM 重复执行不会自动学习。

## 6. 代码修改点

已核实：`orchestrator.run()` 在选择前运行 Analyzer，`evaluate_sample()` 还可能提前准备分析缓存；`manual_decision()` 内部仍调用 `select()`。当前 Chat Backend 只有聊天接口，不等于已有 Embedding 服务。

| 文件 | 计划修改 |
|---|---|
| `runtime/orchestrator.py`、`evaluation/execution.py` | 按策略决定分析时机；LLM 先选、MLP/Harness 先分析；将现有 Direct 旁路收敛为共同 Runtime 入口 |
| `router/editrouter.py`、`workflow_plan.py`、`plans.py` | 分开运行能力筛选、选中路径编译与 Harness 先验选择；不经过 Harness 决策即可执行指定选择 |
| 新 `router/llm.py` | 原始任务 Prompt、固定简介、一次选择 |
| 新 `router/mlp.py` | 冻结图文/Signature 特征、九输出网络、模型缓存与目标选择 |
| 新 `training/router_baselines.py` | 历史导出、兼容审计、分组训练与 Dev |
| 新 `scripts/train_router.py` | export/train/dev 薄入口 |
| 新 `configs/router_baselines.yaml` | 历史来源、编码器、训练与目标配置 |
| `runtime/factory.py`、`config.py` | 显式构建策略；LLM/MLP 不加载或检索 Knowledge |
| `evaluation/suite.py`、`runner.py` | router Study、checkpoint 绑定、共享队列与汇总 |
| `evaluation/contracts.py`、`method_identity.py` | 输入协议、策略、Prompt/编码器/权重与训练来源纳入身份 |
| Artifact / 通用绘图 | 真实策略、所选路径和用量；省略无意义的先验/Memory 字段 |
| README、EVALUATION、论文 EXPERIMENT_PLAN | 同步定义和命令，删去普通 LLM＝Cold-Rerank、主 MLP 只有 TF-IDF 的旧描述 |

复用 `memory/trajectory_store.py` 和数据身份，不新增第二套轨迹格式、原语或 Judge。不为每个 Benchmark/Generator 复制 Router，也不先运行 Harness 再覆盖选择。

## 7. 配置、路径与并行

核心配置位于 `configs/router_baselines.yaml`，以下为简化示意（隐藏层/正则在实际 YAML 中为候选列表）：

```yaml
root: ../edit_benchmarks/warm_up
seed: 0
objective: full
llm:
  max_retries: 1
mlp:
  encoder_path: ../models/encoders/siglip2-base-patch16-224
  encoder_device: cpu
  use_signature: true
  hidden_dims: [[100, 100], [128, 64]]
  dropout: 0.1
  learning_rate: 0.001
  max_epochs: 200
  patience: 20
```

```text
ThinkwIMG/
├── models/encoders/siglip2-base-patch16-224/
├── edit_benchmarks/warm_up/
│   ├── history/<source_generator>/<training_id>/
│   ├── routers/<source_generator>/mlp/<router_id>/
│   │   ├── checkpoint.pt
│   │   ├── feature_schema.json
│   │   ├── observations.jsonl
│   │   ├── manifest.json
│   │   └── training_report.json
│   └── feature_cache/<encoder_and_input_id>.npy
└── EditRouter/data/experiments/
    ├── selections/<benchmark>.json
    └── runs/<benchmark>/<generator>/<router_setting>/<id>/
```

路径相对项目根动态解析；模型身份按内容绑定，不硬编码部署路径。checkpoint 显式指定发布 ID，不按时间找最新；不改写已有历史与 Knowledge。特征缓存按指令、图片内容、编码器及预处理身份绑定。

沿用 **6 VLM＋2 Generator**：冻结阶段共享队列，空闲 Worker 领取下一任务；LLM 选择与必要后置分析用当前 Worker 的 VLM，Generator 共享排队。

冻结编码器和 MLP 默认 CPU，特征批量提取并缓存，不额外占常驻 GPU。按进程缓存模型、限制 CPU 线程；全部动作一次前向，不逐候选调用服务。训练独立于服务，可用 CPU 或显式指定空闲设备，不自动挤占服务 GPU。

### 拟新增命令

**以下接口已实现。** 从 ThinkwIMG 开始；已在 EditRouter 内可省略 `cd`。

```bash
cd ./EditRouter
python scripts/train_router.py export --generator qwen_image_edit_local
python scripts/train_router.py train --generator qwen_image_edit_local
python scripts/train_router.py dev --generator qwen_image_edit_local \
  --checkpoint ../edit_benchmarks/warm_up/routers/qwen_image_edit_local/mlp/实际ID
```

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench krisbench imgedit geditbench \
  --generator qwen_image_edit_local --study router \
  --router-checkpoint ../edit_benchmarks/warm_up/routers/qwen_image_edit_local/mlp/实际ID
```

Transfer 改当前 Generator，绑定同一个 Qwen checkpoint；Local 绑定目标 Train 轨迹训练出的模型，不复制源权重冒充 Local。

## 8. 成本与最小记录

主执行 Cost 计入 LLM 选择、实际所需分析、Workflow 和 Generator；Benchmark Judge 不计入。

- 普通 LLM 选 Direct：选择调用＋生成，不虚构 Signature 分析。
- 普通 LLM 选其他路径：计入选择、实际后置分析与执行。
- MLP：计入 Signature 的 VLM 调用；图文编码与小头的耗时、设备、参数量单列，不伪装成 VLM 调用。
- 分析缓存按独立运行该方法所需调用计逻辑成本，物理缓存节省另记，避免执行先后造成不公平。
- 特征提取和训练单列，不摊入测试主执行 Cost，也不声称没有准备开销。

现有 Cost 是加权调用代理，不能完整衡量编码器计算。沿用 Score–Cost 图，方法表补充决策耗时、冻结/可训练参数量，不新造主评分。

任务只新增策略、Prompt/checkpoint 身份、路径、短理由和用量；MLP 保存紧凑九个预测及 Full 成本，不重复记录特征向量或训练表。主报告保留 Overall、Score–Cost、Routing；冻结 Study 不生成空的 Online 图。

## 9. 实施与验收

顺序：原始 LLM 先选路入口 → 轨迹导出/覆盖审计 → MLP 训练 → 单路径 Dev → 四 Benchmark 冻结对照 → Transfer/Local。

必要检查：

- LLM 选择前不调用 Analyzer，不接收 Signature、相关性掩码或 Memory；选 Direct 不额外分析。
- 主 MLP 实际消费指令、图片和 Signature，不使用手设 Workflow 质量或测试标签。
- 缺失反馈 mask，有效零分保留；Dense/重复试验不无限放大任务权重。
- 同源图组隔离，特征和 Signature 协议一致；旧流程不按名称错标。
- Skill/Hybrid/Verify 使用共同执行契约；Quality/Full 共用模型，Transfer 使用目标成本。
- 六入口共享队列、缓存、结果身份和续跑正确；默认 Harness 行为不被基线配置改写。

若 MLP 达到相同质量且更便宜，应承认固定分布下学习式选择已有效。Harness 的额外价值需由可复用经验、迁移、执行指导或公平的反馈更新对照支撑，不由预设结果支撑。

**实现状态：已完成核心基线及离线回归。未下载真实编码器、未训练正式 Warm-up 权重、未运行真实模型服务或 Benchmark 推理。训练默认重新分析输入侧 Signature；显式使用历史 Signature 的方式及协议限制见 EVALUATION。**
