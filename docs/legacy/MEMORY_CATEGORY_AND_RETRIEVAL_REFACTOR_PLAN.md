# Memory 宏观分类与 Workflow 经验检索修改方案

本文记录 Memory 宏观分类与检索的设计及实现。代码已按下述主线调整；实际模型蒸馏与 Dev/Benchmark 收益仍需运行验证。

## 1. 核心决定

**将 Memory 从“细粒度任务组合的独立小库”，改为“固定宏观任务类别中的案例与方法经验”。**

- 复用现有 **7 个常规 Task Family** 作为记忆大类，不再创建另一套自由类别。
- `operation_group`、`input_mode` 和 `demands` 保留为任务特征，不再共同组成类别主键。
- 在大类内按任务需求匹配经验，同时按 Workflow 组织和展示证据。
- 同操作经验、同大类经验和跨大类通用方法分层使用；历史 Workflow 的绝对分数不跨范围直接平均。
- 保留 Task Signature、任务先验和经验解释改判的整体框架，不在本轮改变 Workflow、Generator 或 Judge。
- 复用已有 Warm-up 轨迹；本次调整不需要重新生成训练图片。

最终路径：

```text
instruction + images[]
        ↓
Profile：宏观类别 / Analysis：具体条件 / Signature：八维需求
        ↓
任务先验产生建议与可执行候选
        ↓
同操作、同大类经验检索 + 少量通用方法补充
        ↓
按候选 Workflow 展示案例、比较、原则及适用边界
        ↓
决策 VLM 结合先验与经验选择流程、形成简短执行指导
        ↓
Workflow 执行；Online 在批次结束后更新受影响大类
```

## 2. 修改前的问题与源码依据

修改前 `memory/applicability.py` 的类别主键为：

```python
(task_family, operation_group, input_mode, tuple(demands))
```

`scope_match()` 要求 Family、Input Mode 和完整 `demands` 相同；Operation 只有少量计数/排列兼容规则。该分类还被 Extract、Merge、Online 更新和规则校验共同使用。

| 位置 | 当前行为 | 影响 |
|---|---|---|
| `applicability.py` | 需求标签组合成为类别主键 | 一个标签变化即可产生新类别 |
| `distillation.py` | 按上述类别分块，规则只能引用同一细类 | 相似方法缺少跨样本归纳机会 |
| `retrieval.py` | 先筛类别，再计算相似度 | 相关经验可能在排序前被排除 |
| `retrieval.py` | 对轨迹逐条筛选后再组成 Case | 同任务不同路径的分析标签波动，可能使对照不完整 |
| `knowledge.py` | 生成统一的少量 Cases / Principles | 上下文不一定覆盖当前有价值的候选 Workflow |
| `proposal.py` | 仅经验支持的动作能参与改判 | 检索遗漏进一步变成候选比较遗漏 |

例如，历史任务只有 `reasoning:state_prediction`，新任务多出 `multi_goal` 和 `target_binding`，两者仍可能共享背景补全经验，却会被当前分类隔开。

本地 `knowledge.txt` 摘录的 **11 条规则对应 10 个细类，但只涉及 4 个 Task Family**。这只是摘录统计；完整库的碎片化程度需在实施时对实际快照审计。

## 3. 重新定义分类与任务特征

### 3.1 固定七个宏观大类

| 类别 | 定义与边界 | 可能相关的辅助能力 |
|---|---|---|
| `object_edit` | 对象增删、替换、属性改变；包括复杂背景补全 | 定位、推理、约束、验证 |
| `portrait_edit` | 人物外观、身份、姿态与人物属性编辑 | 定位、领域方法、保持与验证 |
| `text_graphics` | 文字、标识、图形内容及其排版编辑 | 精确表达、定位、结构、验证 |
| `layout_structure` | 多对象位置、排列、几何和空间结构编辑 | 定位、推理、结构 |
| `scene_environment` | 场景、环境、背景及整体状态变化 | 推理、领域方法、约束 |
| `appearance_style` | 全局风格、光照、色调和整体视觉表现 | 领域方法、约束、验证 |
| `restoration_enhancement` | 修复、增强、去噪、扩图及内容恢复 | 直接编辑、推理、约束、验证 |

这些类别不绑定固定 Workflow。Reason、Evidence 等能力可以服务多个大类；外部知识需求由 Analysis 和 Signature 判断。Benchmark 的官方分类仅用于评测统计，不作为路由输入。

`open_set` 是无法确定类别的状态，不扩展成新的自由类别，也不默认归入 `object_edit`。这类轨迹保留原始信息；当前任务仍可使用任务先验和适用的通用执行原则。

### 3.2 三种信息各司其职

| 信息 | 内容 | 新用途 |
|---|---|---|
| Memory 类别 | `task_family` | 稳定的蒸馏、更新和主要检索范围 |
| 任务特征 | Operation、Input Mode、具体动作、需求标签、参考角色 | 相似度排序与适用条件判断 |
| 方法索引 | 实际 Workflow、recipe、执行原语和实现身份 | 比较候选方法、组织上下文 |

`multi_goal`、`target_binding`、推理类型和证据模态继续保留，但不会各自产生新的记忆分区。大类由当前输入产生，具体需求仍由现有一次 Task Analyzer 调用分析，不增加分类模型或额外 VLM 调用。

### 3.3 分类稳定性

Task Analyzer Prompt 补充七类的边界与例子：局部对象重着色属于对象编辑，全图风格变化属于外观风格；文字是主要编辑目标时使用文字图形；空间排列是主要目标时使用布局结构。

多目标任务按主要编辑目标给出宏观 Family，其余要求记录在 Analysis。保持项数量、风险标签或候选 Workflow 不改变 Family。不同 Workflow 不应为同一输入各自创建一个经验类别。

## 4. 案例与 Knowledge 的存储形式

### 4.1 Case 先按任务组织，再检索

继续以 **完整 instruction + 有序输入图像哈希** 定义 Case，保留该任务的全部实际路径、评分和失败记录。

调整检索顺序：先 `group_cases(all_records)`，再判断 Case 类别与相关性。选中一个 Case 后，不因某条路径多出需求标签而删除它的对照轨迹。

Case 使用一个稳定的输入侧描述：优先使用采集阶段已经保存的共同任务分析；历史数据没有共同分析时，按固定轨迹 ID 顺序选取描述。选择不读取分数；各条轨迹自身的分析和来源仍完整保留。

### 4.2 原则保留原字段，简化适用范围

继续保留 `conditions`、`recommendation`、`execution_guidance`、`exceptions`、引用 ID 和证据统计。新增内容由程序从来源计算：

```json
{
  "applicability": {
    "task_family": "object_edit"
  },
  "task_features": {
    "operation_groups": ["add_remove"],
    "input_modes": ["single_image"],
    "demands": ["reasoning:state_prediction", "target_binding"]
  },
  "workflows": ["DirectPE", "HybridPE"],
  "conditions": "Removing a large object exposes a structured background that must be reconstructed.",
  "recommendation": "Describe the continuation of the occluded background explicitly.",
  "execution_guidance": "Specify the visible structures, texture continuity and preservation boundaries.",
  "exceptions": "Uniform backgrounds may not benefit from additional reasoning."
}
```

这是字段示意，省略了真实快照所需的引用和统计。`task_features.demands` 是来源特征的归纳，并不意味着当前任务必须满足整个标签集合。

`workflows` 从实际引用轨迹计算，不由 VLM 任意填写；它表示规则涉及哪些已观察方法，不表示列表中的方法都得到正向支持。正向、负向、同分比较仍由真实路径差值决定。

### 4.3 Workflow 对应关系

物理存储仍是一份 `knowledge.json` 和一份轨迹集合。按 Workflow 建立的是内存中的索引与上下文视图，不新增九套独立 Memory，也不复制同一条规则。

每条原则聚焦一个具体方法或选择条件。比较多个方法可以保留在同一原则中，但不把不同需求下的建议合成“所有任务都用 Skill / Hybrid”的宽泛规则。

历史复合流程的收益只归属于实际执行方案；同名旧 Workflow 的测量不会直接变成新单核心 Workflow 的质量证据。

## 5. 检索与路由修改

### 5.1 三层适用范围

| 检索层级 | 范围 | 使用方式 |
|---|---|---|
| `family_operation` | 同 Family、同 Operation | 最直接的案例与原则来源 |
| `family` | 同 Family、其他 Operation | 按具体需求相似度补充可用经验 |
| `general` | 其他 Family 的相关方法原则 | 本地经验不足时补充少量执行指导 |

三者是检索范围，不是新的三套记忆库。完整任务类别仍只有七个常规大类。

同 Family 的候选统一参与相似度排序，不能因为同操作列表非空，就挡住更相关的同大类经验。同操作用于同等相关性下的优先选择。`input_mode` 不再普遍要求相等；跨单图/多图的方法复用依据具体图片角色和建议是否适用。

真正依赖用户参考图的建议，只能在当前具有相应参考条件时应用；这需要结合原有图片角色、规则条件和候选执行契约判断，而不是把所有输入模态差异一律拒绝。外部搜索返回的参考与用户提供的参考要区分。

### 5.2 保持相似度实现简洁

先保留当前基础评分，便于独立检验类别修改的收益：

```text
S = 0.6 × Signature 相似度
  + 0.3 × Analysis 结构相似度
  + 0.1 × 文本相似度
```

- 需求标签作为 Analysis 特征参与相似度，不设置完整集合相等门槛。
- 原子动作、文字、计数、关系、参考角色和推理类型参与结构匹配；区分删除与新增等实际操作。
- 不以历史质量、某个 Workflow 的出现频率或 Benchmark 名称排序相似任务。
- `general` 补充只面向当前候选的具体方法需求，默认最多一条，计入现有原则预算。
- 跨大类补充在本轮用于执行指导，不凭另一大类的均分创建新的选路优势；相关性不足则不提供。

不新增 Embedding 服务、不加入另一套分类器，也不为每个经验候选额外调用 VLM。

### 5.3 按候选 Workflow 保留证据覆盖

1. Router 将当前可执行候选及 recipe 传给经验检索。
2. 在相关任务中，为各候选建立案例/原则短列表，使用相同的输入相关性标准。
3. 优先选取能提供多个实际方法对照的 Case，再补充有不同条件或方法价值的原则。
4. 去重并执行统一预算；不为每个 Workflow 强制提供一张卡，也不填补没有观察到的结果。
5. 上下文按候选展示所引用的证据，未出现的方法标为缺少历史观察；原始 Cases / Principles 仍只发送一次。

默认保持 **最多 3 个 Cases、4 条 Principles、12,000 UTF-8 字节**。按候选组织不意味着将上下文放大九倍；预算内保留的完整引用才可用于改判。

### 5.4 与现有先验结合

保留 Signature 先验、现有软领域偏好及 Quality / Full 的目标定义。本轮不同时调大经验权重或修改 Benchmark prior，以免无法判断收益来自哪里。

经验支持检查从“同一个细类”改成“当前范围内适用、具有实际比较支持”：同 Family 下不因标签差异拒绝比较；通用执行原则不自动提供选路偏好。相同任务、生成条件和评分上下文的比较关系保持有效。

另外需修正 `ProposalPolicy.choose()` 的响应状态：选择结果必须在全部引用与支持检查通过后才赋给有效结果。当前 `validate()` 返回后若支持检查报错，局部 `value` 已非空，可能被后续逻辑误当成成功。这是检索扩大后必须同时处理的一处实际逻辑问题。

## 6. 蒸馏与 Online 更新

### 6.1 Warm-up

```text
既有轨迹 → Case 聚合与固定宏观归类
         → 按 Family 分块 Extract
         → 按方法/Workflow 整理候选规则
         → Family 内 Merge / 必要时 Consolidate
         → 校验引用、重算统计 → 发布新快照
```

每个请求仍保留原任务特征、具体路径与对照。将同一 Family 放在一起，不意味着对其中所有任务直接平均评分。

Extract / Merge Prompt 要求输出具体的“条件—方法—观察—边界”，明确 Direct、Grounded、Reasoned、Evidence、Skill、Structure、Verify 等方法何时有用或无收益。保留有区分度的同分和负收益经验，不把成功路径统一包装成复杂流程建议。

粗分类后，每类原有最多 8 条规则可能不足以容纳不同方法。建议改为 **每 Family 最多 18 条**：先压缩同义规则，再保留不同方法、适用条件和边界；不强制为九个 Workflow 各生成两条。七类理论上限为 126 条，实际数量由证据决定。

### 6.2 Online

- 保留现有 YAML 中的批大小与批末同步：本批任务读取同一快照，完成后统一提交更新。
- 更新范围改为本批出现的 Family，允许新轨迹修正该 Family 中具有不同需求标签的相关原则。
- 更新时从旧原则中按任务条件与 Workflow 方法检索，避免只按文本或旧细类选择。
- 保留其他 Family 的规则；新旧轨迹去重，同一任务的重复引用不重复计算支持数量。
- 各 Benchmark、Quality / Full 仍有独立更新链；Online 不改写 Warm-up 活动指针。
- Benchmark 原生评分、学习调用与主要执行 Cost 的现有区分保持不变。

宏观分类让更新能被后续相关任务利用；是否选择新方法仍由实际证据与当前目标决定，不设置“运行越久就必须更多选某个 Workflow”的规则。

## 7. 已有轨迹与蒸馏结果的复用

| 已有资产 | 处理方式 |
|---|---|
| 原图、生成图、Judge 分数、原始轨迹 | 保留并复用，不重新生成或评分 |
| 旧 Profile / Analysis / Signature | 保留，计算新的宏观索引；不要求批量重新分析图片 |
| 已完成 Extract | 显式 `--reuse-extract`，校验相同来源轨迹后重新投影字段，再按 Family Merge |
| 旧 Knowledge | 可只读查看；用于新发布时须规范化类别、引用与统计，不能原样复制后声称已重新归纳 |
| 旧 Merge 调用缓存 | 输入、Prompt 和处理含义改变后不作为新 Merge 的缓存命中 |
| 旧活动快照、旧实验结果 | 保持原内容和哈希，新结果使用新内容标识与实验目录 |

两种正式路径：

1. **完整重新蒸馏**：已有轨迹重新 Extract + Merge，只有 VLM 总结调用，没有 Generator / Judge 调用。
2. **快速重组**：复用已完成 Extract 的有效规则，重新按 Family 合并；若旧 Extract 缺少关键跨样本经验，再对这些 Family 做完整重新蒸馏。

两种路径的来源在新 `manifest.json` 中区分。复用 Extract 能节省开销，但其内容仍受旧提取结果覆盖范围限制。

使用原有活动指针定位历史；多个历史无法唯一确定时仍通过 `--source-history` 选择。新分类实现和 Prompt 纳入内容哈希，新发布完成后才更新活动指针，不原地改写旧快照。

为避免隐式兼容逻辑散落，旧字段规范化集中在 `applicability.py` 与 Knowledge 读取/导入入口。新代码写出统一字段；读取旧完整分类时将额外字段投影为特征，不修改源文件。版本号不进入模块名或正式类别名。

## 8. 代码修改清单

| 文件 | 具体修改 |
|---|---|
| `src/editrouter/memory/applicability.py` | 类别主键简化为 Family；拆分 `task_scope()` 和 `task_features()`；定义检索层级；按引用重算规则来源特征与 Workflow 索引 |
| `src/editrouter/memory/trajectory_store.py` | 提供稳定的 Case 描述；保留同任务全部对照；比较协议与原始轨迹保持独立 |
| `src/editrouter/memory/distillation.py` | Extract / Merge / Online 改为 Family 分组；更新 Prompt；改用 Family 容量；调整旧 Extract 导入与缓存身份 |
| `src/editrouter/memory/knowledge.py` | 新旧规则的单入口规范化；重算 `applicability`、`task_features`、`workflows`；构建紧凑候选证据视图 |
| `src/editrouter/memory/retrieval.py` | Case 聚合后检索；同 Family 软匹配；通用原则补充；按候选短列表选择、去重与预算 |
| `src/editrouter/memory/similarity.py` | 将需求标签纳入现有结构特征，保留现有基础权重；不建立新的分类阈值矩阵 |
| `src/editrouter/router/editrouter.py` | 将可执行候选和 recipe 传给经验上下文入口 |
| `src/editrouter/router/proposal.py` | 更新类别与证据说明；处理候选视图；检查通过后才提交决策结果；保留简短指导 |
| `src/editrouter/profile/task_profiler.py` | 仅补充宏观 Family 的定义与边界，不增加模型调用或改变八维 Signature Schema |
| `src/editrouter/training/distilled.py` | 既有历史/Extract 复用、新分类发布元数据及活动指针处理 |
| `src/editrouter/evaluation/distilled.py` | Online 提交使用新分组，保持批末发布与独立快照链 |
| `src/editrouter/memory/snapshot.py` | 旧快照读取与新规范化协同，不绕过原始文件哈希和 Train/Test 重叠检查 |
| `src/editrouter/training/dev.py`、`training/report.py` | 增加同批 Dev 的检索诊断与 Cold/Warm 配对比较摘要 |
| `src/editrouter/artifacts.py` | 记录精简检索摘要，沿用原始 Trace / Result 路径 |
| `configs/default.yaml` | 更新 Memory 分组和容量配置；移除旧细类容量键 |
| 相关测试文件、Fake backend | 更新类别契约、规则样例和路由引用检查 |
| `README.md`、`FRAMEWORK.md`、`EVALUATION.md` | 统一描述宏观分类、复用命令与实验解释 |
| 项目外 `../KNOWLEDGE_AND_TASK_SIGNATURE.md` | 实施后更新分类、字段和实例说明；需要 PDF 时再重新导出 |

`schemas.py` 中已有七类与 `open_set`、Operation、Input Mode 和八维需求继续使用，不重复新增 Memory 类别枚举。若类型注解需要更新，沿用现有定义。

当前默认配置如下：

```yaml
routing:
  experience:
    max_cases: 3
    max_context_rules: 4
    max_general_rules: 1
    max_prefix_bytes: 12000
    min_similarity: 0.45
    distillation:
      max_rules_per_family: 18
```

Family 分组作为统一行为，不保留长期的多模式分类开关。旧 `max_rules_per_category` 只在一个配置规范化入口读取并给出替换提示；新配置和写出结果统一使用新键。

## 9. 精简记录与验证方法

### 9.1 每个任务只增加一个检索摘要

```json
{
  "memory_family": "object_edit",
  "retrieval_counts": {
    "family_operation": 2,
    "family": 1,
    "general": 1
  },
  "covered_workflows": ["DirectPE", "GroundedPE", "ReasonedPE"],
  "context_bytes": 4600
}
```

以上为格式示意。`retrieval_counts` 统计实际进入上下文的去重卡片数，`covered_workflows` 只统计这些卡片中的实际观察。已有 snapshot ID、引用 ID、先验建议与最终选择继续使用，不再复制整个 Knowledge 或逐条保存全部未选候选。

蒸馏 Manifest 提供 Family → Workflow 覆盖、规则数、不同支持任务数，避免将同任务的多个比较对误当成多个独立样本。

### 9.2 先静态回放，再 Dev

1. **静态审计**：用实际旧轨迹统计旧组合类别数、七大类覆盖、每类任务数与 Workflow 观察数。
2. **检索回放**：相同 Dev 输入比较旧细类检索、新同 Family 检索、再加通用原则补充；不生成图片、不读取 Dev 评分来排序。
3. **Dev 实测**：每项设置每个任务只选择一条 Workflow；保持 Generator、种子、Judge 和候选先验一致。
4. **解释差异**：报告有效样本量、同样本配对质量、主要执行 Cost；同时检查命中、改判和负迁移。
5. **冻结实现后跑四个 Benchmark**：再做 Local / Transfer 和 Online；不根据每个测试集结果分别定义类别。

检索诊断应区分：库内确实没有相关经验、宏观候选存在但低于相似度阈值、预算未保留、候选缺少可比观察。该汇总进入 Dev 报告，不在每个任务终端打印长列表。

默认 Dev 仍为真实单路径决策，不为了报告强制遍历所有 Workflow。既有 Train 中的多路径记录可用于分析方法覆盖与比较空间。

## 10. 实施顺序与验收

1. 先完成宏观分类和 Case 聚合，更新相关测试。
2. 完成新旧 Knowledge 规范化与 Family 蒸馏，验证旧轨迹/Extract 可复用。
3. 完成软匹配、候选证据覆盖和 Proposal 引用检查。
4. 接入 Online 更新、紧凑记录和 Dev 报告。
5. 删除旧完整需求组合的分组/精确匹配分支，统一文档与配置。

必要回归检查：

- 增加 `multi_goal` 或 `target_binding` 不再使同大类经验直接消失。
- 同任务路径的标签不同，仍保留完整的原始比较。
- 同 Family 的不同 Operation 可按具体需求检索；无关任务不能仅凭共同单词进入上下文。
- 跨 Family 的通用原则可提供方法指导，不冒充同类质量对照。
- 不把旧复合流程的收益归因给新单核心流程。
- 引用无效、方法不兼容或支持检查失败的响应不会成为有效决策。
- 同分、失败、负收益经验保持原始含义，缺失评分不被补成零或正收益。
- 每条引用和每个候选视图满足统一上下文预算，不重复发送同一条规则。
- Online 仅更新受影响 Family；批内同快照、批末提交，Quality / Full 与各 Benchmark 独立。
- Qwen、FLUX、BAGEL 的 Local / Transfer 路径均可读取新分类；保留来源身份，不直接迁移源模型成本。
- 复用已有轨迹与 Extract 不触发 Generator / Judge；六个可用 VLM 仍通过现有共享队列并行蒸馏。
- 旧快照和已有实验文件不变；新发布可定位源历史、规则与分类实现。

实施后的验收重点是：相关经验更容易被找到、候选方法证据更完整、Dev 负迁移减少，并取得可复核的质量—成本收益。七类数量、Workflow 覆盖和检索诊断都应可直接查看；不通过强行改变 Workflow 占比制造改进。

## 11. 实施状态

- 已实现 Family 分区、软特征、Case 先聚合、候选方法覆盖与通用执行原则补充。
- 已实现 Family 蒸馏/Online 更新、每类 18 条容量、新旧字段只读规范化及旧 Extract 复用；改变语义的旧 Merge 不复用。
- 已修复路由支持检查失败后仍提交响应的问题，以及 Online 使用压缩 Signature 丢失 `confidence` 导致更新失败的问题。
- 已增加紧凑检索记录与 Dev 的配对质量/成本、负迁移和检索诊断。
- 已通过 432 项全量离线回归，补充用例后又通过 70 项相关回归；`git diff --check` 通过。
- 本轮没有启动真实模型服务，未执行真实蒸馏、模型图像生成或 Benchmark 实验。实际收益以重新蒸馏后独立 Dev 与正式实验为准。
