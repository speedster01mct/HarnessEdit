# 真实耗时、Workflow 提速与 RISEBench Accuracy 修改方案

日期：2026-11-12。基于当前代码静态审阅及 RISEBench 论文、官方评测源码核对。本文是实施方案，尚未修改运行代码，也未进行计时实验、测试或模型调用。

本文补充 [路由稳定性方案](ROUTING_STABILITY_OPTIMIZATION_PLAN.md)：保留任务先验、案例与原则双记忆、经验校准的主线，将其中的调用加权成本替换为实测时间，并明确 RISEBench 主指标。

## 1. 建议先确定的三件事

1. **主成本采用一次编辑任务的实际耗时，单位秒。**包含分析、经验路由、Workflow 辅助、Generator 和 Workflow 内 Verify；只统计 Generator 会漏掉当前关注的 VLM 瓶颈。
2. **提速先减少重复信息与无效生成，再考虑模型服务替换。**保留九条 Workflow 的功能边界，不通过删掉必要推理、检查或第二次编辑制造速度收益。
3. **RISEBench 主图使用官方 Accuracy。**它是所有适用维度满分的样本比例，和当前加权 Score 不是同一指标，不能仅换纵轴文字。

## 2. 代码审阅发现

| 部分 | 当前实际实现 | 需要修改的原因 |
|---|---|---|
| 报表成本 | `evaluation/execution.py` 调用 `method_cost()`；`evaluation/report.py` 汇总 `method_cost` | 当前仍是调用加权代理，不是秒 |
| 路由成本 | `router/workflow_plan.py::incremental_cost()` 按计划调用数计价；`prior.py`、`proposal.py` 使用该值 | 仅改图表不会让 Full 开始优化真实速度；配置中 `latency_weight` 也不能直接完成此替换 |
| 自动路由计时 | `evaluation/execution.py` 先调用 `prepare_analysis()`，再进入 `runtime.run()` | `runtime.run()` 的起点漏掉外部已执行的分析 |
| 分析缓存 | `evaluation/analysis_cache.py` 返回原分析的历史 `latency` | 历史工作量与本次等待时间混在一起；不能把缓存耗时与当前端到端耗时直接相加 |
| 已准备分析后的路由 | `orchestrator.py` 在 `prepared` 非空时将 `router_seconds` 设为零，即使随后实际调用 `router.select()` | 经验决策发生了，但阶段耗时可能显示为零；总计时仍可能包含这一段 |
| Direct 计时 | `runtime/direct.py` 使用 `method_seconds`，普通 Workflow 使用 `end_to_end_seconds` | 字段、起止点需要统一；原始 LLM Router 的选择发生在 Direct 执行计时之前 |
| Generator 时间 | `runtime/generator_node.py` 包围整个客户端调用计时 | 包括上传准备、请求前排队、HTTP、结果转换，不能标为纯模型推理时间 |
| 阶段时间 | `workflows/base.py` 汇总 Primitive 和 Generator trace 耗时 | 串行阶段可作诊断；嵌套调用或未来并行后不能把所有 trace 简单相加当总耗时 |
| 排队 | `services.py` 已通过 `model_lease()` 和 `model_queue_seconds()` 记录客户端资源等待 | 可以复用，但还需要每任务、每次请求的差值，以及服务端锁内外计时 |
| 模型服务 | `image_edit.py`、`qwen3_vl.py` 用锁串行处理同副本请求，未返回完整计时分解 | 当前日志难以区分排队、模型执行和传输 |
| 输出预算 | Signature 默认 3072 tokens，普通 MLLM 默认 4096；`primitives/_base.py` 不接收每阶段参数 | 简单绑定、完整任务分析、SVG 与原子检查共用过宽预算 |
| Thinking | 本地框架配置已经 `enable_thinking: false` | 不能把再次关闭 Thinking 当作新的提速措施 |
| 输入重复 | Reason、Constrain 等传完整 Analysis；AssembleInput 再传相关上下文及有序图片 | 同一事实多次序列化、多次读图；需要按消费字段整理输入 |
| 已有省调用机制 | ConsultSkill 是本地读取；Constrain 的显式边界可确定性整理；Direct/Verify 首轮可透传 | 应保留并利用，不能将这些能力列为尚未实现 |
| 输出截断可见性 | `qwen3_vl.py` 当前响应统一写 `finish_reason="stop"` | 下调预算后无法可靠区分正常完成和达到长度上限 |
| 记忆时间 | `memory/trajectory_store.py` 保存调用 costs，但没有统一保留任务及阶段 latency | 旧经验不能直接支持秒级成本估计 |

上述是源码行为，不是这轮服务器运行的时间占比。缺少实际阶段时长、输出 token 数及排队记录时，不能断言缩短某个 Prompt 会加速多少倍。

## 3. 时间指标与记录契约

### 3.1 主指标：Editing latency，秒/任务

定义：**Worker 领取一个任务、开始准备本次输入，到最终可用图片就绪。**

包含：输入读取与必要预处理、Task Analysis、检索与路由、各辅助原语、搜索与渲染、实际生成、内部 Verify 与后续编辑、实际重试。任务内部遇到的模型资源排队也包含在用户实际等待中。

排除：领取任务之前的待分配时间、模型启动与权重加载、独立 Benchmark Judge、Online Probe、经验凝练、批次同步等待，以及最终报表和可视化。单图模式下的外部 Outcome Judge 同样不进入编辑耗时。

\[
T_{edit}=t_{final\ image\ ready}-t_{worker\ starts\ task}.
\]

实施时按用户最终要求，主图横轴为 **Relative editing latency (× Direct)**，定义为同一报告内方法平均编辑耗时除以 Direct 平均编辑耗时，Direct 为 1，越低越好；原始秒数单独保留。不再把秒称为金额，也不将 `1/T` 和秒混用。保留调用数、token 等作为诊断，不再用于主成本图。

### 3.2 排队与纯生成时间用于解释，不增加主结果指标

- `queue_seconds`：本次任务请求前的模型租约等待，加服务端获取推理锁的等待；两处等待区间不同，不重复扣算。
- `generator_service_seconds`：Generator 获取推理锁后，从输入处理到输出图片就绪的实际时间；VerifyPE 包括两次，失败尝试同样记录。
- `profiling_seconds`、`router_seconds`、`workflow_pe_seconds`：保留阶段分解；计时范围、排队是否包含写清楚。
- `judge_seconds`、`learning_seconds`：单独记在评测/学习记录中，不并入 `method_seconds`。

`method_seconds` 是独立外层时钟，不能用上述字段求和代替。服务时间是客户端请求区间的子区间，也不能再次叠加。并行操作的总时间取实际关键路径。

建议最终 `result.json` 仅保留一份摘要：

```json
{
  "latency": {
    "method_seconds": 86.42,
    "queue_seconds": 7.18,
    "profiling_seconds": 10.21,
    "router_seconds": 4.73,
    "workflow_pe_seconds": 18.14,
    "generator_seconds": 50.62
  }
}
```

以上数值仅展示字段形式，各阶段不承诺相加等于总时间。服务端细分时间放回对应 trace，不在 result、sample、Memory 中反复复制整段日志。

### 3.3 缓存、失败和比较口径

1. 主延迟实验默认关闭跨设置的 Task Analysis 结果复用，模型保持已加载；Cold/Warm 都真实支付本次分析开销。输出不变的检索索引、技能文件等正常本地缓存可保留。
2. 日常运行允许复用分析，但记录 `analysis_reused`。本次只记实际查缓存时间，历史分析耗时不伪装成本次等待。缓存模式不同的记录不混为同一延迟对比。
3. 恢复运行读取已生成结果，不重新计一次“生成耗时”；沿用第一次执行的完整时间。旧记录缺少时间时留空，不能填零或按调用成本换算。
4. Quality 仍按各 Benchmark 约定统计有效评分；时间均值覆盖有完整时钟的实际方法尝试，包括失败尝试。保持原有质量有效样本数说明，不把快速失败当成同等质量的提速。
5. 固定同一机器、模型版本、分辨率、steps、服务副本数和调度设置。主实验仍支持六个 VLM 入口与两个 Generator，但应对代表性任务做无竞争复测，确认差异来自流程而非资源负载。
6. 排除 Judge 的直接耗时不代表排除了其共享 GPU 竞争。六入口实验必须采用一致的 Judge 调度；记录排队用于定位该影响。无需新增一套复杂调度系统。

服务端模型阶段可用已同步完成的输出作为结束边界；若测 GPU 专属区间，应使用 CUDA events 或恰当的设备同步，不能只计异步 kernel 提交时间。仅在推理边界计时，不在每个扩散 step 插入同步。[PyTorch 官方说明](https://docs.pytorch.org/docs/stable/notes/cuda.html#asynchronous-execution)

## 4. 让 Full 真正使用时间进行权衡

沿用路由稳定性方案的共享质量估计 `S_Q`，仅替换成本项：

\[
w_Q=\arg\max_w S_Q(x,w),\qquad
w_F=\arg\max_w\left[S_Q(x,w)-\lambda_T
\frac{\widehat T(x,w)-\widehat T(x,DirectPE)}{T_{ref}}\right].
\]

- `T_ref` 是同 Generator、同硬件与固定设置下 Direct 的参考耗时，实验开始前固定；不能每个 Online 批次任意漂移。
- `T̂` 来自实测阶段时长与执行方案，包括预计输出长度、参考图数、生成次数及必要工具调用。先用少量本地校准记录建立阶段均值/中位数查表，不增加另一个学习模型。
- 本地参考表按 Generator、VLM、硬件/副本配置、输出预算版本区分。当前在线排队情况不作为永久任务经验：先估计可归因执行时间，标准负载下的等待可单独估计；不要把机器拥堵学成“某 Workflow 质量差”。
- 公共 Task Analysis 时间在同一输入的候选比较中可抵消，在最终真实耗时报告中必须计入。Probe 复用分析而节省的时间不能让其产生虚假的方法速度优势。
- `Quality` 不扣时间，不额外鼓励更贵的 Hybrid 或 Verify；`Full` 在同一质量估计上扣时间。时间权重在独立 Dev 上选定，不按待测 Benchmark 结果反复调节。
- 跨 Generator 迁移复用任务经验与质量偏好，目标模型的耗时表采用目标硬件/模型实测；不把 Qwen 秒数直接当 FLUX/BAGEL 秒数。

这使 Full 面向真实速度，但不会保证它在每次运行中都比所有 Frozen 设置更快。主图包含的排队仍须通过一致负载控制，不能由路由公式消除。

## 5. Workflow 提速方案

### 5.1 先按阶段约束输入与输出

`max_tokens` 是上限，不是每次一定生成的长度。若目前只输出 300 tokens，将上限从 4096 改到 1024 未必产生收益；需要同时缩短实际回答和重复输入。[Transformers 参数定义](https://huggingface.co/docs/transformers/main_classes/text_generation)

以下是待在独立 Dev 验证的起始预算，不是已证明的最优值：

| 阶段 | 建议输出上限起点 | Prompt/流程重点 |
|---|---:|---|
| TaskProfiler | 常规约 2048，复杂多目标最多 3072 | Profile/八维判断紧凑输出；每目标仅留可执行分析，不输出长篇理由 |
| 经验路由 | 512–768 | 一个 Workflow、所依据的经验 ID、一句改判依据、必要执行指导；不复述全部案例 |
| GroundTarget | 512–768 | 目标实例、位置和绑定结果；不再次分析全部任务 |
| Reason | 1024–1536，复杂任务可到 3072 | 每个必要推理目标给结论和具体变化；不生成完整长推导 |
| Constrain | 512–768 | 只解决未闭合的边界/冲突；显式约束继续本地整理 |
| Search planning / selection | 约 512 / 1024 | 明确缺口与模态，一次返回各缺口的选择；不重新写 Task Analysis |
| AssembleInput | 512–1024 | 自然语言最终指令，保留事实、角色、字面文本与数量；不再解释选路原因 |
| ConstructStructure | 2048–3072，复杂图另按交付需求配置 | 输出简洁代码与必要绑定，减少说明文字；不能套用短文本预算 |
| Verify | 随原子检查数增长，复杂时保留 4096 | 每项一句视觉依据；最终再编辑指令 1–3 句；不能通过漏检查提速 |

实现为调用级参数传递，复用现有 Chat Backend，**不要修改共享 Backend 的全局 `default_params` 来切换预算**。服务端返回真实的长度终止信息，trace 保存输出 token 和截断状态；先确认 JSON 完整率，再缩小预算。

对所有阶段整理“真正消费的字段”：保留精确文字、数量作用域、目标/参考图身份、推理结论和具体保持边界；不重复传整份历史、旧 Prompt、无关技能正文。图片按需发送，定位、文字和结构任务不统一降为低分辨率。若进一步限制视觉 token，必须核对实际加载的模型 processor 支持的参数，并在相应任务上验证。

### 5.2 各 Workflow 的具体调整边界

| Workflow | 保留的核心能力 | 优化动作 |
|---|---|---|
| DirectPE | 原始 instruction 与用户图片直接编辑 | 不插入额外改写；自动路由版仍记录真实分析与选路时间 |
| GroundedPE | 明确实例/属性/参考绑定 | 仅输入相关目标；Assemble 消费绑定结果，避免重新定位；简单且已闭合的绑定可在 Dev 对比自然语言直接合并方式 |
| ReasonedPE | 求出所需目标状态 | 一次处理全部必要推理目标；Assemble 只组织已求得结论，不重复求解 |
| ConstrainedPE | 处理边界冲突和保持风险 | 复用已有确定性分支；仅在真实冲突时调用 VLM，不将已有 require/preserve 反复扩写 |
| EvidencePE | 获取并绑定外部信息 | 基于已有 gaps 生成查询；同轮候选合并选择；每个缺口保留一组最有效证据。独立网页/图片下载可有限并发，不能取消实体核验 |
| SkillGuidedPE | 读取适配技能并转为任务措辞 | ConsultSkill 已本地化；缩短输入至选中技能的适用步骤，不再增加一次选技能模型调用 |
| StructurePE | 可渲染、可使用的结构交付 | 保留代码草图路线；用简洁形状和固定画布，省去长说明。失败修订只提供报错和必要局部代码；不因超长代码反复重写整个任务 |
| HybridPE | 两项互补辅助 | 保持最多两个核心与一次最终组装；有依赖时串行。多个调用落在同一 VLM 上仍受锁串行，暂不为形式上的并行新增线程/调度层 |
| VerifyPE | 初次生成→检查→简短后续编辑→第二次生成 | 检查与后续指令在同一次 VLM 调用完成，直接消费已生成指令；维持显式的两次生成成本，不将第二次生成藏到“学习开销”中 |

共同原则：优先避免重复分析和不必要的文字。现有业务必要校验保留；不新增多层 Reviewer、重复总结或“为了稳健”再执行同一流程。

### 5.3 并行机制

普通阶段继续由空闲 Worker 从共享队列领取下一任务；Online 的两个设置继续按 YAML 中的 n 汇总本轮，再一次提交 Memory。所有主任务的计时在 Judge/Probe/凝练之前结束，轮末等待也不并入单任务延迟。

首轮提速不改变这两个调度语义，不改每个服务副本的安全串行推理。六个 VLM 已能跨任务并行；向同一张卡堆更多线程不会自动增加模型吞吐。

## 6. RISEBench：按官方定义使用 Accuracy

### 6.1 定义与当前差异

RISEBench 论文将样本的所有适用维度达到满分视为 solved，Accuracy 是 solved 样本占测试样本的比例。官方脚本也分别输出 `Score-Origin`、`Score-Percentage`、`Accuracy`，三者不能混用。[论文 §2 评测定义](https://arxiv.org/html/2504.02826v4)、[官方评测源码](https://github.com/VisionXLab/RISEBench/blob/main/RISEBench/gpt_eval.py)

令 R、AC、VP 分别为推理、外观一致性和视觉合理性：

\[
a_i=\begin{cases}
\mathbf1[R_i=5\land AC_i=5\land VP_i=5],&\text{普通时序/因果/空间任务},\\
\mathbf1[R_i=5\land VP_i=5],&\text{无需一致性检查的任务},\\
\mathbf1[R_i=5\land AC_i=5],&\text{逻辑任务}.
\end{cases}
\qquad Accuracy=100\frac{\sum_i a_i}{N}.
\]

逻辑任务的官方二元原始判断仍先按约定映射到 1/5；不新增 VP。标志字段继续使用项目已有的布尔规范化，不复制上游对“字段存在但为 false”处理不一致的细节。

当前 `risebench/scoring.py` 已计算 `completion=all(value==5)`，因此主要缺口在于后续消费：

- `evaluation/judge.py` 把 `score_percentage` 写为通用 `score`，当前 learning_reward 也是加权分数除以 100。
- `risebench/report.py` 没有将 completion 选择为主统计量。
- `evaluation/visualize.py` 将 RISE 的主指标约束为 `score_percentage`。
- `configs/evaluation/risebench.yaml` 同样设置 `main_metric: score_percentage`。

例如 R=5、AC=4、VP=5 的普通样本，当前加权百分制为 92.5，但官方 solved=0。现有 Score 均值不能推算 Accuracy。

### 6.2 修改范围与有效性口径

1. `scoring.py` 增加明确的 `accuracy=0/1`，可直接由现有 completion 得到；保留原始维度及加权分数供追溯，不再画多套 RISE 效果主图。
2. 报表通过显式主指标选择读取 `metrics.accuracy`；显示百分比 0–100。RISE Overall 是样本级均值，不套用 GEdit/ImgEdit 的类别宏平均。
3. 总分柱图改 `Overall Accuracy (%)`；时间图纵轴改 `Accuracy (%)`；Warm 对比与累计差值改为 accuracy 的百分点差。Routing 图不变。
4. 普通任务、consistency-free、逻辑任务、合法低分及无效 Judge 都要有明确分支；无效解析不能成为“已评分但没通过”。不通过降低满分标准来提高 Accuracy。
5. 保留当前用户要求的无效评分剔除口径，图中仍标 `n_valid/N`。这表示**有效评分样本上的 Accuracy**；只有全部评分有效时才与官方全测试分母完全一致。正式全量结果应补齐 Judge；不能把缺评分当成成功或从分母悄悄隐藏。若要严格采用全 N 分母，需要显式切换协议，不能与旧有效样本口径混用。
6. Judge 继续使用当前同组 Qwen3.8-27B，并注明；采用官方判分事件不等于复现官方 GPT-4.1 Judge 数值。保持原始 rubric、参考输入和解析规则，首轮不同时修改 Judge 宽严与图表指标。

### 6.3 对经验学习的影响：分两步做

**第一步只纠正报告。**默认不因为纵轴换名就暗中改掉历史 reward。现有连续加权分可作为密集的学习代理信号，但文档必须明确它与最终 Accuracy 不同；历史 Online 轨迹不能描述为“已经使用 Accuracy 学习”。

**第二步在独立 Dev 检查目标一致性。**如果实际观察到“加权分提高、满分样本比例下降”，应将 RISE 的质量估计校准到 solved 概率；连续维度分保留为辅助解释/同等 solved 情况下的次级信号。不要直接把所有低于满分的反馈丢弃，也不要预先假定改成稀疏 0/1 reward 就一定更好。Full/Quality 必须共享同一质量估计。

这一步涉及新的评分目标身份及 Online 重跑，应与单纯重算旧图分开实施。其余三个 Benchmark 保持各自原生主指标。

## 7. 文件级实施清单

| 文件/目录 | 拟修改内容 |
|---|---|
| `evaluation/execution.py`、`runtime/{orchestrator,direct}.py` | 统一最外层任务计时和结束点；修正 prepared 路径路由时间；独立 Judge 后移至计时外 |
| `schemas.py`、`artifacts.py` | 复用 LatencyRecord，统一 method/queue 字段；精简摘要，详细时间留在 trace |
| `services.py`、`backends/{chat,generator}.py` | 复用请求租约等待计数；每次请求保存实际耗时、usage 与服务时间，避免共享状态串扰 |
| `scripts/services/{qwen3_vl,image_edit}.py` | 返回服务等待/执行时间及真实结束原因；计时写在已有推理边界 |
| `primitives/_base.py`、`profile/task_profiler.py`、`router/proposal.py` | 支持每调用的输出预算，压缩重复输入与解释 |
| `primitives/{ground_target,reason,constrain,search,consult_skill,construct_structure,assemble_input,verify}.py` | 按 §5 分别整理交付输入和输出，不扩张各 Workflow 的职责 |
| `workflows/base.py` | 保持现有计划和依赖；正确记录内部 Verify 与两次生成 |
| 新增 `router/latency.py` | 一个小型本地时间估计器；替换调用加权预计成本，不另建计时框架 |
| `router/{prior,proposal,workflow_plan}.py`、`memory/{quality,trajectory_store}.py` | Full 使用预计时间，Quality 不扣时间；比较事实保留可归因时长和上下文 |
| `evaluation/{contracts,report,visualize}.py` | 统计实测延迟；主质量字段按 Benchmark 明确选择，去掉当前硬编码指标约束 |
| `evaluation/risebench/{scoring,report,visualize}.py` | completion→Accuracy，样本级汇总与所有效果图同步切换 |
| `configs/default.yaml`、四份 `configs/evaluation/*.yaml` | 输出预算、时间权重与计时模式；RISE 主指标改为 accuracy，其他主指标不变 |
| `training/{cache,distilled,router_baselines}.py`、`evaluation/suite.py` | 时间与 Prompt/recipe 身份进入缓存；MLP Full 的成本目标同步为时间，不能继续学习旧调用成本 |
| `README.md`、`FRAMEWORK.md`、`EVALUATION.md`、论文实验方案 | 用秒定义执行效率；说明 RISE Accuracy、Judge、缓存和学习信号口径 |

路径使用项目根动态解析或相对路径；不修改 `../edit_benchmarks/RISEBench` 的官方数据/源码，不移动模型或删除既有轨迹。仅在清晰替换后移除已无消费者的旧加权成本决策分支，不再并行维护两套默认成本逻辑。

## 8. 旧结果、Warm-up 与 Memory 如何复用

- **RISE 旧图：**保存了有效 AC/R/VP 或 completion 的 Judge，可离线重算 Accuracy，不必重新生成图片；只有 overall.csv 的均分则不能恢复。
- **旧时间：**完整且边界可确认的原始 trace 可用于阶段估计；不能由历史调用成本推算秒，也不能把不完整旧 end_to_end 直接放进新主图。
- **旧 Warm-up：**任务、图片、原始评分、相对质量信息继续保留；时间缺失标为缺失。新增少量代表性计时采集即可建立初始时间表，无需为引入时钟重跑所有训练任务。
- **Prompt/交付变化：**对应 recipe/context 必须更新。旧轨迹仍可支持可迁移原则，但不能冒充新 Prompt 的实测质量/时间；明显改变执行内容的 Workflow 要补采必要对照。
- **蒸馏：**已有质量原则继续可用；时间身份和指标解释改变时从旧历史重新构建视图。不要在原则正文硬塞每台机器的固定秒数。
- **Online：**单纯重算报告可复用旧 Judge；改变路由时间目标或质量 reward 后必须使用新实验身份。旧反馈序列不可事后改写成新算法结果。

## 9. 实施顺序与验收

**P0：计时与指标。**先统一真实时钟、缓存标记、排队信息与 RISE Accuracy；复用既有 Judge 检查新旧统计差异。暂不更换模型或修改 Judge rubric。

**P1：低风险提速。**调用级输出预算、短理由、去重复上下文；保留完整目标与检查。用独立 Dev 比较原版和精简版，逐阶段定位是否降低耗时且未损伤交付。

**P2：时间路由与经验校准。**建立目标机器上的时间参考表，将 Full 的成本项换为预计秒数；接入上一份方案中的相对经验修正。单独核查 RISE 连续学习信号与 Accuracy 是否错位。

后续实施时应验证：

- Direct、Cold、Warm、缓存命中、格式重试、失败、Verify 两次编辑的时钟边界一致。
- 六 VLM＋两 Generator 的请求等待被计入本任务，Judge/Probe/凝练及轮末等待不直接并入。
- 按阶段缩短输出后，完整 JSON、必要推理目标、原子检查与结构渲染交付保持可用；真实结束原因能识别长度截断。
- RISE 普通/免一致性/逻辑样本均按适用维度决定 solved，Accuracy 聚合不误用加权 Score 或类别宏平均。
- 报告中的 Warm-Frozen 柱值与 overall 使用同一有效样本集合；配对增益单独说明交集。
- Full/Quality 使用相同质量证据，仅 Full 扣预计时间；不预设质量排序或承诺 Verify 必然提高分数。

方案编写阶段未运行实验；后续已实施代码并进行离线回归，未进行真实模型速度或质量实验。

实施说明：本轮代码已接入相对延迟、Accuracy、调用级预算及相对经验校准。尚未进行真实模型速度或质量实验，预算与经验尺度需用独立 Dev 验证。
