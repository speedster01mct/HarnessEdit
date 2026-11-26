# Warm-up 蒸馏修改方案：大类组织、Case 子类与类内 Principle 浓缩

日期：2026-11-26。状态：已实施，使用方式见 [WARMUP.md](WARMUP.md)。保留原始数据与历史，不启动模型或实验；通过离线 Fake 后端验证代码行为。

## 1. 本版固定的设计

1. **取消 27B 规则审查。** distill 全部使用框架 Qwen3.5-9B，Python 负责结构、引用、类别与执行权限校验。27B 继续用于 collect / Dev 原有的图像质量评分，不参与经验提取、修复或归并。
2. **默认回到共享 warm-up 根目录。** history 位于 `../edit_benchmarks/warm_up/history/`，memory 位于 `../edit_benchmarks/warm_up/memory/`。不再默认按时间在项目 `outputs/warmup/` 下新建工作区。
3. **大类固定，Case 子类可细化。** 初始化七个已知 task family 和一个 open_set；Case 进入所属大类，在类内按任务特征组织自适应子类。
4. **Principle 在大类内总结。** 从相关子类的真实执行中提炼较高层的方法与边界，不为每个 Case 写一条原则，也不把所有大类混在一起总结。
5. **简化模型输出，取消独立 LLM merge。** Python 管理证据、引用和归并；9B 只输出简短方法文字。移除让模型生成原始引用数组、删除指令和复杂归并控制字段的要求。
6. **局部异常可恢复。** 单个生成结果不规范时局部修复或暂缓该组，Case 和其他有效 Principle 保留；不能再让一个 counterexample_ids 类型错误中断整轮。

记忆仍为 `M0 = (C0, P0)`。子类索引、证据摘要、缓存和进度都是派生构建信息，不增加第三种运行时 memory。

八卡分配保持不变：GPU 0–3 四份 9B，4–5 两份 27B Judge，6–7 两份所选生成器。distill 期间只调用四份 9B；另外两类服务可保持驻留，`generator_calls=0`、`judge_calls=0`。

## 2. 与论文对齐的部分

依据：[正文](../../CVPR2027_paper/paper_5417/harnessedit.pdf) §3.3–3.4（PDF 第 5 页），[补充材料](../../CVPR2027_paper/paper_5417/harnessedit_supp.pdf) A.3（第 3 页）、B.5–B.6（第 6–7 页）、H.1 / H.3（第 22、26 页）。

论文明确的是：

- 七个已知 task family 加 open_set；先按大类匹配，再用操作、输入模式、需求和相似度细化。
- Case 保存具体执行、兼容比较、效果、代价和来源；有效低质量结果也是证据。
- Principle 在 task family 内浓缩适用条件、执行方法、例外和证据，不把窄条件的观察提升为普遍规则。
- Case 比较支持数值校准；Principle 指导已选工作流中允许的执行。

**自动建立和维护 Case 子类树并非论文中已经明确规定的机制。** 本方案将其作为与上述结构兼容的索引细化，保持大类和算法职责不变；实现后应同步说明索引方式和提炼提示，不能称为原有代码已具备的行为。

warm-up 的 C1–C8 是需求分层，benchmark 也有原生类别；两者都不直接充当这里的 task family。子类也不能以最佳 workflow、得分高低或答案内容定义。

## 3. 默认存储与复用

默认结构统一为：

```text
../edit_benchmarks/warm_up/
  data/manifest.json                     # 冻结数据及 Train/Dev 划分
  data/...                              # 原有图片、指令、原子检查
  history/
    qwen_image2.1/<collection_id>/       # 原始执行、评分、trace、产物
    flux2_klein_9b/<collection_id>/
  memory/
    qwen_image2.1/
      collection_active.json            # 当前可用于提炼的 history
      knowledge_active.json             # 当前发布的快照
      requests/<request_id>/            # 可恢复缓存，不作为发布快照
        progress.json
        groups/...                      # 已完成/暂缓的独立请求及结果
        distillation.jsonl
        ...
      distilled/<distill_id>/            # 内容标识的不可变发布版本
        snapshot.json
        trajectories.jsonl              # Case 的原始观测
        case_index.json                 # 大类 → 子类 → Case / 轨迹引用
        knowledge.json                  # 按大类归属的 Principle
        manifest.json
        request.json
        distillation.jsonl
    flux2_klein_9b/...
  routers/<generator>/...                # MLP 资产，沿用同一根目录
  validation/<generator>/...             # 独立 Dev 结果
```

这是同一根目录下的 history / memory 两个分支。原图、指令和划分不改写，产物也不写入 `data/`。Qwen 与 Flux 分开保存 Case 和 Principle，不相互覆盖。

路径规则统一如下：

- `configs/local.yaml` 的 `paths.warmup_root` 可覆盖默认共享根目录；warm-up、MLP 和 benchmark 资产发现读取同一配置。
- 省略路径时使用该共享根。不能一处仍读 `outputs/warmup`，另一处写共享 memory。
- `--dataset-root` 显式覆盖数据来源，`--output-dir` 显式覆盖整个产物根，在其中仍创建 history / memory；两者不应隐式触发数据复制。
- 数据来源与产物根不同，写入只包含来源路径和数据哈希的 `dataset_source.json`；不把共享根绑定为只能容纳一个生成器，也不创建指向自身的循环引用。
- `collection_active.json` 与 `knowledge_active.json` 沿用现有用途，减少重复的 active / latest 入口。
- 资产发现优先使用所选共享根的发布指针。旧 `outputs/warmup` 仅作明确标记的兼容来源，不能遮蔽共享目录里的新快照。
- 显式选择自定义产物根后，后续步骤也应绑定该根或传入明确的 memory 路径，不按文件修改时间猜测“最新”。

保留内容标识的 collection_id / distill_id 和快照哈希。共享位置方便复用，不等于在一个可变 knowledge 文件中混合所有版本。

## 4. 大类与 Case 子类

### 4.1 初始化大类

复用当前 `configs/runtime/taxonomy.yaml`：

| 大类 | 内容 |
|---|---|
| object_edit | 非人物对象的添加、替换、修改等 |
| portrait_edit | 人物身份、服饰、姿态、面部等 |
| text_graphics | 文字、字体、标识、图形等 |
| layout_structure | 数量、位置、几何、对齐、结构等 |
| scene_environment | 背景、场景、天气、光照等 |
| appearance_style | 材质、纹理、色彩、风格等 |
| restoration_enhancement | 修复、扩展、去噪、增强等 |
| open_set | 当前已知大类不能充分表达的任务 |

一个 Case 以原指令和有序输入图像身份为基础，保留一个主类；次要需求保留为特征。同一任务的多个 workflow 结果仍属于同一 Case，不按执行方法拆成不同类别。

### 4.2 子类自适应组织

子类表示“这个大类里有哪些反复出现、具有指导意义的任务条件”。例如 object_edit 内可以形成：

- 单图颜色或属性修改；
- 多图参考主体替换；
- 多实例中的目标消歧；
- 带明确非目标保护要求的局部修改。

这些是示意，不预先强制创建所有组合。以现有输入分析中的操作、输入模式、角色、目标歧义、保留边界和需求为特征，复用当前相似度索引；不为子类管理新增一次 LLM 分类调用或下载新模型。

基本过程：

1. Case 先进入主类；已有子类匹配时记录归属。
2. 不匹配时先保留在父类，不强行归入不相干子类。
3. 相近特征形成稳定模式后建立子类；零散 Case 仍可在父类中被检索。
4. 子类过宽或重复时可拆分/合并索引，但原 Case ID、轨迹、评分和输入不变。
5. 子类 ID 由规范特征和父类生成，名称是展示信息；保留版本与成员来源，不让模型自由创建新的运行时大类。

当前实现以规范化的 operation_groups / input_modes / demands 完全匹配建立稳定子类，不引入另一套聚类模型。相近但不完全相同的任务仍通过父类和原相似度检索关联。`subclass_min_sources` 默认 2，最小 2，并写入索引。独立来源优先按 source group / 输入来源计算；旧轨迹缺少来源组时保守使用首张输入图像身份，不能把重复 seed 当成多个独立支持。没有可靠来源组的同源图像变体仍需保守解释。

索引只在 warm-up 构建或 Online 已完成批次提交时更新。Frozen benchmark 内只读；不能用当前任务的输出反向修改当次分类、检索或原则。

检索优先考虑相近子类，同时保留父类回退和软特征排序。子类不是硬路由：不能因为属于“参考替换”就强制选择某个工作流。

### 4.3 open_set 必须保留

原实现的 `evidence_packet()` 会跳过 open_set，`rule_scope()` 也拒绝它；新版已移除这两个限制，并保持 open_set 的方法只在相同大类和相关特征内使用。

- open_set 的 Case、有效评分、比较和执行事实照常保存。
- 视觉证据不足或某个目标歧义，不应自动把本来属于已知大类的任务改成未知家族。
- open_set 内可按可观察特征形成局部子类；不能把互不相关的未知任务混成一个通用方法。
- 若 open_set 某一局部模式已有明确、重复的合法执行事实，可在 open_set 下保存带严格条件的 Principle。
- 暂无可浓缩内容时保留 Case、允许 Principle 为空。不能为凑齐类别而生成“未知任务都这样做”的原则。
- 将某个模式提升为新的顶层 task family 是另一次显式 taxonomy 版本变更，不在本轮自动完成。

## 5. Principle 在大类内浓缩

总体流程保持简单：

```text
原始 history
  → 确定性整理 Case
  → 大类归属与类内子类索引
  → 父类内组织实际方法证据
  → 9B 浓缩方法文字
  → Python 校验、去重和证据归并
  → 按大类保存 Principle，发布快照
```

不为每个 Case 自动配一条 Principle。父类提炼时从相关子类取有代表性的事实，避免最大子类淹没少量但重要的需求和反例。

**高层总结仍要有条件。** object_edit 的原则可以跨相近子类描述图像角色、主体参考和场景保护方法，但不能总结成“所有对象编辑都用 SkillGuidedPE”。一条原则也不要求适用该大类的所有 Case。

### 5.1 先形成临时方法证据组

Python 按父类、实际方法/产物和兼容来源组织证据。一个组可以覆盖同一父类的多个相近子类；它只是一次请求的输入，不是新 memory，也不是额外的持久类别层。

组内包括：

- 输入条件和角色、真实发生的动作及产物；
- 支持该方法描述的观测、相关失败边界；
- 现有比较契约认可的同任务路径比较；
- generator、生成参数、框架实现和 Judge 协议来源。

支持与反例的选择必须能说明依据：实际执行事实支持“如何执行”；兼容配对支持相对效果；与目标相关的有效失败可限定边界。整体低分不自动归因于一个 primitive，网络失败和无效 Judge 不充当视觉反例。

只有计划、没有实际动作/产物的内容不能当成已完成方法。旧 history 信息不足时仍贡献 Case，不补造执行机制。

### 5.2 模型只写三个文字字段

推荐每个临时方法证据组调用一次 9B，输出：

```json
{
  "conditions": "该方法适用的可观察条件",
  "guidance": "在合法接口内如何使用已有产物或组织编辑输入",
  "exceptions": "观察到的不适用条件或尚未验证的边界"
}
```

无需模型生成 rule_id、类别、support_ids、counterexample_ids、source_rule_ids 或 remove_rule_ids。没有足够方法信息时，可返回空 guidance，表示保留 Case、暂不生成 Principle。

每次只要求浓缩一个已经组织好的方法组，可以明显降低输出长度和多规则 JSON 的复杂度。仍遵守原有每调用最多八条的上限，实际新请求只生成零或一条；这一提示和执行粒度变化需进入新协议版本，并同步补充材料的实现说明。

完整 Principle 由 Python 组装：

```text
family_id、rule_id、target_primitives / 允许的执行接口
conditions、guidance、exceptions
support_ids、counterexample_ids
来源 scope、比较统计、独立来源数、证据类型、完整 lineage
```

引用只来自该组实际使用的证据，保留已分配的证据角色。不能将全类 Case 或任意第一个 ID 附给一句不受支持的规则。模型新增了组内未发生的方法、结果或相对优势时应修复或暂缓，不通过“引用存在”来证明其语义正确。

减少存储接口变动：模型的 guidance 映射为现有 execution_guidance，recommendation 使用简短的方法标签，scope 由程序填写；不重复保存两份完整指导文字。新增子类索引与提炼协议须有版本号，旧快照先验证原始哈希，再在只读视图中适配；不能靠修改旧文件来升级格式。

这一改动从源头移除了当前 `counterexample_ids must be an array` 的模型输出风险。存储中的引用数组仍由 Python 严格生成和校验。

## 6. 用 Python 完成归并，取消单独 LLM merge

不再让模型返回“删除哪些规则”“继承哪些候选 ID”，也不做必须不断缩小候选数量的循环 merge。

确定性处理如下：

1. 在同一父类、方法和兼容 scope 内，对规范化后相同的条件、指导和边界去重。
2. 确认方法与条件一致后合并证据，完整保留支持、反例和来源。
3. 相似但不等价的规则保留为独立候选；相似度可用于排序，不能单凭相似度拼接所有引用。
4. 有互补条件或不同失败边界时保留差异；不能通过删除反例制造一致性。
5. 按方法、需求和子类覆盖、独立来源、冗余与冲突情况选择父类内的有限规则。

基础库最多 64 条，每个大类 12 条作为软容量目标，不强制凑数；全局选择优先保障类别和方法覆盖，再按实际匹配使用、独立来源和支持观测排序。Warm-Online 每条独立流最多新增 32 条，已有原则的证据补充不计新条目；最多 96 条。达到上限后 Case 仍继续记录。

对无法可靠合并的相近规则，保留较少的代表性规则和完整 Case 证据，后续有新观察再更新。这里用确定性筛选代替第二轮自由语义改写，降低成本和新的错误来源。

因此新版不再需要出现 `Merge did not reduce candidates` 之类的数量收敛错误，也不再要求 LLM 正确生成复杂的 merge 引用字段。Online 只更新受影响的大类，保留未受影响的旧原则；不能把取消 merge 控制字段变成任意删除持久规则的权限。

## 7. 轻量校验与异常处理

### 7.1 只保留必要的校验

- JSON 可解析；文字字段允许做明确的字符串/文字列表归一化。
- 非空 guidance 必须配有可理解的 conditions；exceptions 可为空。
- 类别、接口、引用和统计由 Python 产生并验证。
- 提炼输入提供简短能力边界：ConsultSkill 读技能而不产生 bbox；GroundTarget 才负责绑定；AssembleInput 组织输入而不修改固定参数。
- 已知的非法工具名、工作流切换和生成参数修改建议要被指出；Principle 注入始终不能扩大已选工作流权限。
- 去掉任务答案、具体样例型号，以及仅重复原指令或静态 Skill 的候选。

不增加 27B 审查，也不另建一套长的 critic 流水线。静态检查和短提示不能证明任意自然语言都正确，最终方法价值通过实际使用和独立 Dev 判断。

### 7.2 格式异常局部解决

对一个证据组：

1. 能无损解析/归一化时直接继续，记录操作。
2. 不可解析或违反明确约定时，携带实际错误和原回答，让同一个 9B 最多修复一次。
3. 仍失败则保存该组为 deferred，继续其他组，不向外抛出普通字段 ValueError 终止全任务。

正常返回空 guidance 是 empty，不是 deferred；没有合格原则也不是构造假原则的理由。

empty 必须来自显式、可解析的空 guidance。缺少必要字段、截断文本或无法解析的回答不能被自动当作“没有经验”，否则会掩盖本次未完成的提炼。

已有旧响应中的空反例、重复/单个 ID 等可以做等价兼容读取；含数字、未知引用或异常对象时不能简单清成 `[]`。无法可靠验证的旧候选重新浓缩其原始事实，Case 不受影响。

模型服务断连、磁盘失败、数据/哈希损坏仍按系统故障明确报告。目标是消除常规生成格式和 merge 控制错误造成的整轮中断，不把系统故障吞掉。

### 7.3 有限状态与发布

每组只需记录 pending / completed / empty / deferred，附原因和结果文件。失败组保留原始回答、错误分类、模型、实际输出预算、finish_reason 和 usage。

Case 完整且已有有效 Principle 时，可以形成带明确覆盖和 deferred 清单的可用快照，状态为 ready_with_warnings；不能称为所有提炼组都已成功完成。恢复时补 deferred 组，成功组不重跑。

同一来源的恢复构建保留先前已验证的规则，不因本次局部失败删除它们。不同数据/执行 scope 的旧规则不能借此混入。

若所有 Principle 都未形成，保存 case-only 结果并明确 `principles_ready=false`。不覆盖上一份有效双记忆 M0；Case-only 可供对应诊断/消融使用，标准双记忆实验不能静默降级为 Case-only。

候选文件与发布指针分开：每次有合格的新快照才原子更新 knowledge_active；崩溃和损坏不能让读者指向半写文件。

## 8. 缓存、来源和旧运行迁移

按证据组输入、父类、模型、参数、提示/协议和能力合约生成稳定请求键。worker 编号、线程完成顺序不参与请求、方法组和规则身份。发布目录另包含实际日志及统计的内容身份，因此不同实际调用历史可以形成不同发布版本。每组结果立即保存；日志只追加，避免每次重写全部历史。终端逐组显示处理量、完成 / 空 / 暂缓、重试、耗时及 ETA，进度文件保存相同计数；合并阶段单独报告最终原则数和类别覆盖。

执行、评分和蒸馏身份继续分离：

- 修改文字提炼和类内归并，不应使兼容的已有图像、评分和 Case 全部失效。
- 改框架模型、PE 行为、生成参数或 Judge 协议时，仍要让相应缓存失效。
- 不能简单删除所有 policy 指纹；要保留真正影响输入分析、recipe 和编辑器输入的部分。
- MLP 仍从实际执行评分形成标签，缺失路径保持 mask；原则和子类不能补造标签或“最佳方法”。

这次协议改变了分组及响应结构，旧 extract-52 不再保证是新运行中固定的第 53 组。**collect 可复用，不代表旧 extract/merge 响应一定能全部原样命中。** 能与当前事实组和契约对应的旧内容可作为候选重新校验；其余仅重新做 9B 文字浓缩，不生成图片、不重评 Train。

迁移原则：

1. 原 `outputs/warmup/...` 的 history、distill 日志和快照保留原字节与哈希。
2. 用 `--source-history` 明确读取旧 collection，用 `--resume-distill` 提供可利用的旧提炼目录。
3. 默认将新 memory 写入共享 warm_up 根；manifest 记录旧来源路径与哈希。
4. 不凭文件夹名字猜 scope，不把旧模型响应重标成当前模型新生成。
5. 新版 reader 兼容旧平铺规则；新版 writer 只写统一格式，避免维护两套独立 memory。

如果显式 `--resume` 旧工作区，则这是用户选择的自定义根；若目标是将新 memory 写回共享目录，应使用旧 source-history / resume-distill 作为输入，而不将旧工作区选为产物根。

## 9. 运行方式保持 Bash

以下命令已对应新的默认路径：

```bash
# 完整 collect → 类内提炼 → 发布
bash scripts/run_warmup.sh --generator flux

# 单独提炼，自动找共享根下该生成器的 collection_active
bash scripts/run_warmup.sh --generator flux --stage distill

# 单独采集
bash scripts/run_warmup.sh --generator qwen_image2.1 --stage collect

# 独立 Dev，仍由用户显式启动
bash scripts/run_warmup.sh --generator flux --stage dev
```

旧运行迁移示例：

```bash
bash scripts/run_warmup.sh \
  --generator qwen_image2.1 \
  --stage distill \
  --source-history "/旧工作区/history/qwen_image2.1/<collection_id>" \
  --resume-distill "/旧工作区/memory/qwen_image2.1/distilled/7188308a6bd2bb61c5461f8d"
```

`collection_id` 应从原 collection 指针/manifest 读取，不能凭示例拼造。省略 output-dir 时，新结果进入 `../edit_benchmarks/warm_up/memory/qwen_image2.1/distilled/<新ID>/`。

新 benchmark、MLP 训练和 warm-frozen 从共享根找到生成器对应的快照；跨生成器 transfer 仍走显式的来源协议。子类相同不代表两种生成器的绝对评分、时延或参数可以互换。

## 10. 如何检查 warm-up 真的提供了价值

只保存少量必要诊断，不另建审查系统：

| 检查项 | 要回答的问题 |
|---|---|
| Case 覆盖 | 各父类/子类有多少独立 Case、有效结果、低质量结果、执行失败和缺失？ |
| 比较覆盖 | 有哪些同任务兼容比较？与实际 anchor 的支持是否足够？未执行路径仍未知吗？ |
| 方法覆盖 | 每类保留了哪些具体方法和边界？哪些只是泛泛建议而被舍弃？ |
| 可追溯性 | Principle 来自哪些方法组、子类和轨迹？相关反例是否保留？ |
| 实际使用 | 检索是否找到相近子类/父类？原则是否进入合法接口，是否被预算省略？ |
| 稳定性与成本 | 哪些组完成、为空、暂缓、复用？耗费多少 9B 调用和时间？ |

总体有效任务比例不能掩盖某类完全缺失；但也不要求每个类都执行所有工作流。缺口输出为补采建议，复用已有 `--stage collect --workflow ... --sample-id ...`，不自动扩大预算。

独立 Dev 继续比较 Cold、Case-only、Principle-only 和双记忆。冻结输入、seed、M0、生成设置和评分协议，无 Probe、无记忆写入；报告配对质量、编辑时延、失败和各类表现。Dev 不参与子类生成、原则浓缩或逐条筛选。

子类只是组织和检索增强；高层原则必须在实际执行中增加方法信息。已有 Train 的回放可诊断覆盖与选路，但不能代替新任务上生成图像的验证。本轮不运行这些实验，也不预先宣称收益。

## 11. 实施边界与验收

实现尽量复用现有模块，不增加规则审查模块、另一套 CLI 或新的服务框架：

| 位置 | 主要修改 |
|---|---|
| `training/entry.py`、`common/paths.py` | 默认共享根、显式路径覆盖、数据来源与产物根解析 |
| `common/run_paths.py`、`training/publication.py` | benchmark / MLP / warm-up 统一发现共享发布指针，旧 outputs 不抢优先级 |
| `memory/trajectory_store.py`、`applicability.py`、`retrieval.py` | 已知类与 open_set 保留、类内子类索引、父类回退、兼容比较 |
| `memory/distillation.py` | 父类证据组织、三文字字段请求、局部修复、取消自由 LLM merge、确定性去重归并 |
| `memory/knowledge.py`、`context.py` | 新旧格式读取、Python 引用/类别元信息、按类 Principle 与合法接口注入 |
| `training/distilled.py`、`cache.py`、身份相关代码 | 来源兼容、组级恢复、只读迁移、有效快照发布、身份解耦 |
| 配置、使用文档与测试 | 根路径和类别策略一致，distill 不产生 27B/Generator 调用 |

最小验收：

- 七个大类和 open_set 都可接收 Case；open_set 不再被静默丢弃，也不被强行总结为普遍原则。
- 子类由输入特征细化，不由结果/最佳 workflow 定义；Case 身份和原始记录不变；冻结 M0 运行时不改索引。
- 模型不再生成引用数组、来源候选 ID 或删除列表；最终引用由对应事实组产生，不伪造、不丢反例。
- 三字段格式异常可局部修复；仍异常时该组暂缓，其他组完成，进度可恢复。
- 不存在 LLM merge 数量收敛循环；相近但不等价的方法不被强行拼成一条。
- 错误的 ConsultSkill 定位、未知工作流和参数越权建议不能获得执行权限。
- 同一大类的高层原则可以利用多个相近子类的观察，保留必要条件；规则少和某类为空是合法结果。
- 默认 history / memory 都写共享 warm_up 根，Qwen / Flux 独立；benchmark 和 MLP 读取同一发布来源。
- 旧 history 和快照哈希不变；仅修复 distill 不重采集或重评；新旧提炼不兼容时明确报告重做文字浓缩的范围。
- 真实 distill 路径只使用 9B；`judge_calls=0`、`generator_calls=0`；已有 Online 批次隔离和未受影响规则保留行为不退化。

实施顺序：先统一根路径与读取入口，再补齐大类/open_set/子类索引，随后替换三字段提炼和确定性归并，最后核对恢复、快照与下游调用。用 Fake 后端完成端到端回归后，再由真实运行观察价值和成本。

离线验收记录：完整测试集 666 项通过；随后对最终蒸馏、恢复、发布、类别检索及 Bash 入口执行的针对性回归 115 项通过，包含补充的日志中断/损坏检查。源码及修改的测试通过 pyflakes，17 个 Bash 脚本通过语法检查，`git diff --check` 通过。未下载或加载模型，未运行真实生成、评分或 Dev 实验；不据此宣称图像编辑收益。
