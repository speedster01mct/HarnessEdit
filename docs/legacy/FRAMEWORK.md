# 框架说明

HarnessEdit 将“用户请求如何转换成有效编辑执行”作为适配对象。Generator 固定，Router 根据任务选择 Workflow；案例记忆保留执行事实，原则记忆凝练可复用方法。更换 Generator 不需要另一套实验或调度代码。

## 输入分析与流程选择

输入统一为 `instruction + images[]`。Profile 使用低基数的 Task Family、Operation Group、Input Mode；Analysis 单独记录目标、保持项、约束、歧义、参考角色与知识缺口。Task Signature 用八维需求描述定位、推理、约束、证据、技能、区域、结构和验证需求。

同一 Router 先检查候选可执行性，再计算任务先验。没有兼容经验时采用先验；有经验时用同类别、同任务且方案可比的质量差对候选做有界修正。Full/Quality 共用质量估计，只有 Full 扣实测时间惩罚；VLM 根据 Cases 与 Principles 给出选定方案的简短执行指导，不自由改写路由。软领域偏好表达任务分布，不规定某 Benchmark 必须使用某流程。

领域权重集中在 [routing_priors.yaml](configs/routing_priors.yaml)：RISE、KRIS 更偏向 ReasonedPE；GEdit、ImgEdit 更偏向 DirectPE、GroundedPE、VerifyPE。权重乘以当前任务适配度，默认调整幅度限制为 0.02，参与增量质量—成本评分。

Profile 的分组标识用于描述任务，不再维护另一套数值 Bucket Memory 或历史分数加权路由。

## 八个原语与九个 Workflow

| 原语 | 作用 |
|---|---|
| GroundTarget | 明确目标实例、位置与输入图角色 |
| Reason | 将隐含推理转化为可见编辑要求 |
| Constrain | 明确修改、保持和避免项 |
| SearchEvidence | 规划待查条件，从互联网取得相关文本/图片并保存证据 |
| ConsultSkill | 读取适用的编辑方法指引 |
| ConstructStructure | 生成并渲染结构草图，作为空间/文字/数量条件 |
| AssembleInput | 将有效产物组织成自然语言 Prompt 与有序图像输入 |
| Verify | 检查实际生成图，给出简短、可执行的修正要求 |

| Workflow | 核心流程 |
|---|---|
| W0 DirectPE | 原始输入直通 Generator |
| W1 GroundedPE | GroundTarget → AssembleInput → Generator |
| W2 ReasonedPE | Reason → AssembleInput → Generator |
| W3 ConstrainedPE | Constrain → AssembleInput → Generator |
| W4 EvidencePE | SearchEvidence → AssembleInput → Generator |
| W5 SkillGuidedPE | ConsultSkill → AssembleInput → Generator |
| W7 StructurePE | ConstructStructure → AssembleInput → Generator |
| W8 HybridPE | 两个有互补任务需求的核心干预 → AssembleInput → Generator |
| W9 VerifyPE | Direct → Generator → Verify → 对初次结果再编辑一次 |

Workflow ID 保留历史编号，缺少 W6 不代表遗漏实现。RegionPE 已删除；区域定位由 GroundTarget 覆盖。固定 Workflow 保持独立单核心，Hybrid 才组合两个核心；阶段、依赖和调用预算由共同执行基类约束。VerifyPE 明确包含两次生成，不保证第二次总是更好。

## 类别内的案例—原则记忆

记忆只按七个常规 `task_family` 分区：对象、人像、文字图形、布局结构、场景环境、外观风格、修复增强。Operation、Input Mode 与需求标签是软匹配特征，不再共同组成细分类别。`open_set` 保留原始轨迹，可读取适用的通用执行原则，不生成类别原则。

先将同一指令与有序图片哈希的全部轨迹组成 Case，再检索。同 Family 内统一按 `0.6 × Signature + 0.3 × Analysis + 0.1 × 文本` 排序；同操作仅在相关性相同时优先。跨 Family 最多补充一条与当前候选方法相关的原则，只指导执行，不提供选路优势。用户参考图的使用仍须符合当前图片角色和规则条件。

- Case：原始请求、输入图身份、实际 Workflow/recipe、产物、质量、调用量、生成模型与 Judge 协议。
- Principle：类别内归纳的适用条件、建议、执行要点、反例和真实轨迹引用。
- 同任务的有效比较支持路由偏好；单路径观察只支持执行事实，不能证明未执行的方案更差。

Warm-up 轨迹按 Family Extract / Merge，每类默认最多 18 条原则；规则的 `applicability` 仅含 Family，来源特征与实际路径分别放入 `task_features`、`workflows`。先按相关性、再按候选方法覆盖选择去重卡片，默认最多 3 个 Cases、4 条 Principles、12,000 UTF-8 字节；同一案例或原则只发送一次。

运行记录保留 `retrieval_summary`（范围命中、方法覆盖、字节数与预算遗漏）及原有引用，不复制整个库。旧快照经只读规范化后使用，原文件与哈希不变；重组旧 Extract 的命令见 [EVALUATION.md](EVALUATION.md)。

## Local 与 Transfer

Local 使用当前 Generator 自己在固定 Train 集采集的经验。Transfer 显式使用另一 Generator 的 Train 快照，仍按相同类别筛选，并保留来源模型身份。

源模型上的相对质量比较可作为迁移证据；不同模型或 Judge 的绝对分数不混合平均。源模型的历史成本不直接充当目标模型效用，当前执行成本根据目标模型和候选 recipe 估计。代码不强制 Local、Transfer 或 Online 达成预设排序。

## Online 与并行

6 个 VLM 任务入口共享 2 个 Generator。普通阶段使用共享队列，谁完成谁领取下一项。Online 的每批 n 个任务读取同一快照，批内也动态领取；全部结束后合并轨迹、更新受影响类别的原则并发布一次子快照。

Online 采用当前 Benchmark 的原生评分，独立保存实验内的更新链。不同 Benchmark、Quality/Full 目标都从各自固定 Train 初始快照开始，不互相继承测试反馈。Warm-up 的发布指针不被 Online 改写。

Full 权衡质量与时间；Quality 不扣时间。主 Cost = 当前方法平均有效编辑耗时 / 同一报告 Direct 的平均有效编辑耗时，Direct 为 1。包含分析、路由、辅助原语和 VerifyPE 的第二次生成；扣除模型池与服务端排队，独立 Judge、额外 Probe、经验总结及轮末同步不计入。有效耗时写入 `latency.method_seconds`（`editing_active`），等待单独保留为 `queue_seconds`。

时间保留为 `method_seconds`，在有 Direct 对照的报表中归一化；缺少完整计时不填零，不从调用次数换算。阶段时间表保存在 `data/latency/`，按机器、模型、执行配置与服务池规模隔离，用于估计候选增量时间。旧质量经验继续可用，源模型秒数不迁移为目标模型秒数。

## Router 基线

普通多模态 LLM 仅依据原始指令、图片及 Workflow 简介，在任务分析前选路。MLP 使用冻结图文表示和同协议八维 Signature，从既有 Train 轨迹学习九条路径的质量。两者均使用同一执行库，不检索案例或原则。操作与公平对照见 [EVALUATION.md](EVALUATION.md#9-router-基线训练与评测)。

## 代码职责

- `profile/`：输入侧分析、归一化与 Signature 校准。
- `router/`：候选 recipe、需求先验、相对经验校准与时间估计。
- `primitives/`、`workflows/`：辅助能力与执行预算。
- `memory/`：轨迹读取、类别检索、原则蒸馏、快照读取与发布。
- `training/`：Train/Dev、分片、采集就绪检查和蒸馏入口。
- `evaluation/`：一个 Suite、一个 Runner、共享调度和四个原生评测适配器。
- `services.py`、`scripts/services/`：服务发现、请求队列和三种模型适配器。

具体命令和实验解释见 [EVALUATION.md](EVALUATION.md)。
