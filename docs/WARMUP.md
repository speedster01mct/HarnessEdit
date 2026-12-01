# 独立跑 Warm-up

入口：`bash scripts/run_warmup.sh`。默认执行 Train 采集 → 保存 Case → 类内提炼 Principle → 发布 M0。不会自动训练 MLP、跑 Dev 或 benchmark。

## 服务与默认路径

默认共用 `../edit_benchmarks/warm_up/`，其中应已有冻结输入 `data/manifest.json`、Train/Dev 划分、图片和任务。配置位于 `configs/training/warmup.yaml`；本机根目录可通过 `configs/local.yaml` 的 `paths.warmup_root` 统一覆盖。

GPU 0–3 加载四份 Qwen3.5-9B，4–5 加载两份 Qwen3.8-27B Judge，6–7 加载两份所选生成器。先启动服务并保持终端运行：

```bash
bash scripts/serve.sh --generator flux
```

随后在另一终端执行：

```bash
# Flux 完整 collect → distill
bash scripts/run_warmup.sh --generator flux

# 默认生成器为 Qwen-Image-2.1；需对应的生成器服务
bash scripts/run_warmup.sh

# 预览数据与预算，不调用模型、不创建产物
bash scripts/run_warmup.sh --generator flux --dry-run
```

服务与提炼使用原来可用的 EditRouter 环境即可，不要求安装 `lm-format-enforcer` 或 `jsonschema`。使用 `PYTHON_BIN` 时选择原环境的解释器；等待终端出现 `All model services are ready.` 后再执行 warm-up。

**distill 只调用框架 9B**，不生成图片、不评分，也不增加 27B 规则审查。27B 只负责 collect / Dev 的既有质量评分；另外两类服务可在 distill 时保持驻留。模型路径覆盖见 [README](../README.md#启动服务)。

## 分阶段执行

| `--stage` | 行为 |
|---|---|
| `build`，默认 | 采集 Train，再提炼并发布 |
| `collect` | 只采集并保存观测 |
| `distill` | 读取已有 Train history，提炼和发布 |
| `dev` | 独立验证已发布 M0，不写入训练记忆 |

```bash
bash scripts/run_warmup.sh --generator flux --stage collect
bash scripts/run_warmup.sh --generator flux --stage distill
bash scripts/run_warmup.sh --generator flux --stage dev
```

省略路径时，collect 写共享根的 `history/<generator>/`，distill 从同一根的 `collection_active.json` 找已有 history，memory 写同一根的 `memory/<generator>/`。共享根可同时保存两个生成器，使用 Flux 时每次带上 `--generator flux`。内部 Flux 目录名为 `flux2_klein_9b`。

需要自定义数据或产物位置时：

```bash
bash scripts/run_warmup.sh --generator flux \
  --dataset-root /path/to/frozen-warmup-package \
  --output-dir /path/to/custom-warmup

bash scripts/run_warmup.sh --generator flux --stage distill \
  --resume /path/to/custom-warmup
```

`--dataset-root` 选择冻结输入；`--output-dir` 选择整个产物根，内部仍分 history / memory。两者不同会记录数据来源及哈希，不复制图片或划分。自定义产物根需在后续步骤继续通过 `--resume`、MLP 的 `--root` 或 benchmark 的 `--memory` 指定，也可将它配置为 `paths.warmup_root`。

旧版单生成器工作区的 `--resume` 可以恢复其生成器；新版共享根不绑定唯一生成器。真实模型、数据和执行协议校验仍然保留，更换框架 VLM 后不能将旧框架结果当成新配置的实验结果。

## Case 与 Principle 如何构建

collect 对密集任务执行全部可行 workflow；其余任务冻结 Direct、任务主要增强和互补 challenger 的选择，不根据生成结果改选。

Case 按原指令与有序输入图像归并，同任务的多 workflow 结果保留在一起。初始化七个 task family 和 `open_set`；类内以操作、输入模式和需求组织子类，不使用得分或最佳 workflow 划分类别。同一特征至少有两个独立来源才建立子类；稀疏 Case 仍留在父类参与检索。阈值为 `routing.experience.distillation.subclass_min_sources`，最小值为 2。旧 history 缺少 source group 时，保守使用首张输入图像身份区分来源。

Principle 在父类内联合阅读多个完整 Case。9B 必须为每条原则选择具体证据，不能因为多个 Case 都执行了 Reason 就把它们全部附给一条窄原则。单路径只支持执行事实；相对效果必须选择真实兼容比较。不同来源的 workflow 仍在同一 Case 中展示，来源兼容性单独决定能否比较。

当前协议为 `family_joint_v4`。响应包含 `method`、`required_methods`、`conditions`、`guidance`、`exceptions`、`evidence_keys`、`counterexample_keys` 和 `comparison_keys`。方法名和短证据编号都来自本次请求的枚举；Python 将编号映射为真实轨迹、比较和反例。`support_ids` 记录方法事实依据，`comparison_ids` 单独保留比较双方；比较基线不会自动变成原则的执行适用 workflow。`required_methods` 可以表达共同观察到的能力组合，只有当前 recipe 能提供全部所需能力时才使用该原则。

`chunk_bytes` 是批次目标，完整 Case 不拆开。提取、局部修复和合并在生成前都调用当前 VLM 服务的 `/v1/tokenize`，用同一 processor 和聊天模板精确计算完整请求，计入 system、schema、证据及修复上下文。输入同时受 `max_input_tokens`（默认 16384）和模型上下文减去输出预算的限制；输出默认 4096 tokens。token 检查不执行模型生成，也不计为 VLM 生成调用或格式重试。更新本版本后需重新启动 `serve.sh`，让已驻留服务加载该端点。

发送视图省去由 Python 管理的重复运行哈希、生成参数和合并来源 scope；原始轨迹与比较资格保留。仍超限时逐级摘要文本，保留全部 Case、workflow、方法和证据编号、比较关系，并标记文本省略；过长的修复响应仅带有标记的首尾片段。合并不会截断候选的条件、指导和例外。若最小视图仍超限，尚无有效原则的提取组记为 `deferred`，已有有效原则的组保留这些原则并记为 `partial`，错误类型均为 `input_budget`；合并保留全部候选并记为 fallback，其他组继续运行。此类组需调整输入预算或减少单 Case 的异常规模后再处理。

本地服务沿用原 EditRouter 的原生 `model.generate()`。`response_format` 中的 schema 合并到首条 system 消息，限定 JSON 对象、字段、方法和证据编号；提炼端用项目内的标准库代码严格检查当前协议的对象、数组、字符串、必需字段、额外字段、枚举、长度及唯一性，再检查证据和能力组合。整个链路不导入 `lmformatenforcer` 或 `jsonschema`。

这里采用提示词约束和生成后的校验，不提供 token 级 grammar 强制；温度为 0、Thinking 关闭。原则逐条检查，一条不合格不会丢弃同组已通过的其他原则。完整 Markdown JSON 围栏可去除后解析；`exceptions`、`counterexample_keys`、`comparison_keys` 缺失、null 或空字符串可规范化为空值。核心方法、条件、指导和支持引用仍必须合法，不补造内容或 ID。

默认首次提炼后最多局部修复一次。修复只携带被拒绝的原则及错误，仍保留完整 Case 的各 workflow 上下文，返回数量不超过待修复项数和组剩余容量。`principles: []` 可以撤回无依据的待修复项，已通过的原则继续保留。修复后仍有未解决项时，有有效原则的组记 `partial`，没有有效原则的组记 `deferred`；正常空结果记 `empty`。未知引用、越界能力、无法解析或被截断的响应不会直接进入原则库。
同父类、同能力组合和兼容来源范围内的候选，先精确去重，再按条件相似度组织有界 9B 合并；必要时增加一次跨批次合并，最多两轮，不无限循环。合并输入带关键证据和反例摘要。候选必须完整归组；合法的“各自保留”也是成功结果。修订保留已有原则 ID，合并保存来源链。模型契约错误保留候选并标记 fallback，内部程序错误明确上报。

基础 Principle 库最多 64 条；每类 12 条为容量分配的软上限，不强制凑数。容量优先保留已存在的在线原则，再考虑类别/方法覆盖、实际采用、独立来源和支持观测。主流程只使用 `max_rules_total`、`family_soft_limit`、`max_online_additions`；旧 `max_rules` 映射到全局上限，旧 per-family 配置映射到类软上限。

Warm-Online 每个 batch 先定位受影响的 family，补齐这些类别的历史 Case 和新增观测，再提炼并修订。每条流以 M0 为基准最多净增 32 条，库容量不超过实际 M0 条数加 32（默认最多 96）。改写 ID 或补充证据不计为新增；满额后继续修订、加入例外和去重。最后一批也提交 Principle 更新，可供后续复用；更新只影响后续请求，已完成输出不变。

## 格式异常、恢复与旧运行迁移

蒸馏终端、`progress.json` 和 manifest 使用以下统计：

| 字段 | 含义 |
|---|---|
| `completed` | 有有效原则，且没有未解决的响应或原则错误 |
| `partial` | 有有效原则已保留，但仍有待修复项 |
| `empty` | 合法空结果，且没有已接受的原则 |
| `deferred` | 本组未得到有效原则，仍有响应、原则或输入预算问题 |
| `rejected` | 当前仍未解决、能定位到具体原则的项数；无法解析的整条响应不估算原则数量，错误另行记录 |
| `retries` | 本次命令每组首次请求之后追加的实际生成次数；token 检查不计入 |

`completed + partial + empty + deferred` 等于本次已处理组数。例如一组有 7 条有效原则、1 条修复后仍不合格，显示 `partial=1 rejected=1`，7 条原则继续参与家族合并与容量选择；不会把整组记为 deferred。`input=12345/16384 view=summary_240` 表示最终请求输入长度、有效预算和摘要级别；`view=full` 表示无需进一步摘要。

`distillation.jsonl` 保存每次实际 response、错误、usage、finish_reason、输入预算信息，并保存累计的 `accepted_response` 和带索引的 `rejected_principles`。恢复时重校验已接受的原则，仅补 partial/deferred 的未完成项和 fallback 合并组；成功组不重新调用。旧 v4 日志也会检查各次响应，找回原来被同组错误连带丢弃的合法候选。日志和已发布快照保持原字节。重复原则合并证据；非有限 JSON 数值按格式错误处理。合并不符合分组契约时保留原候选并记录 fallback，不循环重试。服务断连、文件损坏和内部程序错误仍明确报错。

`ConsultSkill` 只读取编辑方法，不检测图像或计算框；指导可使用 GroundTarget 已提供的框，也可说明不能产生框。文本校验拦截明确将图像检测、定位或框生成归给 ConsultSkill 的正向表述，不因出现 `bounding box` 一词直接拒绝；“不要切换 workflow”“不要调整生成参数”这类否定约束也不作为正向操作拒绝。方法是否实际执行、证据是否支持该能力组合仍由独立契约校验。

| `technical_status` | 含义 |
|---|---|
| `ready` | 提炼完成，有有效 Principle |
| `ready_with_warnings` | 有有效 Principle，存在 partial/deferred 提炼组或合并 fallback；可发布，清单记录未完成范围 |
| `case_only` | Case 已保存，尚无有效 Principle；不替换已有有效 M0 |

标准双记忆实验不会将新版 Case-only 快照静默当成完整 M0。状态只表示构建情况，方法价值仍需独立 Dev 检查。

```bash
# 相同输入与配置下再次执行，复用成功组并补 partial/deferred
bash scripts/run_warmup.sh --generator flux --stage distill

# 读取旧 history，新 memory 默认写共享根；不重生成或重评 Train
bash scripts/run_warmup.sh --generator qwen_image2.1 --stage distill \
  --source-history /path/to/old/history/qwen_image2.1/collection-id \
  --resume-distill /path/to/old/memory/qwen_image2.1/requests/request-id
```

新版协议 `family_joint_v4` 与旧 v3 响应不兼容。`--resume-distill` 核对轨迹、模型、协议和组身份，只复用兼容响应；旧 history 可直接重新进行 9B 提炼，不重生成、不重新评分。旧日志和已发布快照保留原字节。`--reuse-extract` 仅用于显式导入完整、可验证的旧候选；旧候选仍保留原来的证据精度，不能获得 v4 的精确证据选择保证。
崩溃后未发布快照时，`--resume-distill` 指向旧的 `requests/<request-id>`，其中应有 `request.json`、`trajectories.jsonl` 和 `distillation.jsonl`；也支持已经发布的 `distilled/<distillation-id>`。本次修复保留 v4 组身份，可显式复用仍通过校验的成功组。
若显式 `--resume /旧工作区`，新产物也写该工作区。要写回默认共享目录，使用上面的 `--source-history` / `--resume-distill`，省略 `--resume`。

## 补采与两机分片

```bash
# 定向补采；sample-id 可重复
bash scripts/run_warmup.sh --generator flux --stage collect \
  --workflow EvidencePE --sample-id train-example-001

# 两端使用相同的共享产物根
bash scripts/run_warmup.sh --generator flux --stage collect --part part1
bash scripts/run_warmup.sh --generator flux --stage collect --part part2
```

EvidencePE 需要有效搜索配置。两机需相同代码、冻结数据、配置和目录布局；独立机器采集后需合并 part 历史，再对共同父 history 执行 distill。分片不会自动发布完整 M0。先完成一端的工作区初始化，再启动另一端。

## 检查经验是否有价值

构建状态表示技术完成度，不表示质量收益。独立 Dev 可以比较 Case-only、Principle-only 和 Dual；Dev 的输出不写入记忆。查看 route 中实际采用的 `matched_rule_ids`，区分检索到与真正使用；同时核对原则来源数、比较依据、反例、容量和 deferred/fallback。已有 27B 继续负责 Dev 编辑评分，不增加 27B 原则审查。

## 发布目录与后续使用

```text
../edit_benchmarks/warm_up/
  data/...                                  # 原有冻结输入
  history/<generator>/<collection_id>/       # 编辑、评分和 trace
  memory/<generator>/
    collection_active.json                  # 当前采集来源
    knowledge_active.json                   # 当前有效 M0
    requests/<request_id>/                  # 可恢复缓存
      groups/<group_id>.json
      progress.json
      merge_progress.json
      distillation.jsonl
      ...
    distilled/<publication_id>/             # 内容标识的不可变快照
      snapshot.json
      trajectories.jsonl
      case_index.json
      knowledge.json
      manifest.json
      request.json
      distillation.jsonl
  routers/<generator>/active.json           # 独立训练后的 MLP 指针
  validation/<generator>/...                # 独立 Dev 结果
```

每组立即保存结果；manifest 记录类别覆盖、完成/空/暂缓组数、模型、来源和实际调用成本。可变请求缓存与发布快照分离，补齐 deferred 后发布新快照，不改旧快照。只有含有效 Principle 的快照才原子更新 `knowledge_active.json`。

之后可以省略 `--memory`，benchmark 优先发现共享根内所选生成器的 M0，旧 `outputs/warmup` 发布指针仅作兼容回退：

```bash
bash scripts/run_benchmarks.sh --generator flux --benchmark risebench --mode warm-frozen
bash scripts/train_mlp.sh train --generator flux
```

MLP 从实际执行与评分形成标签；子类和 Principle 不补造缺失标签。Warm-Online 在实验内维护独立副本，保留已发布 M0。更多设置见 [实验指南](EXPERIMENTS.md)。
