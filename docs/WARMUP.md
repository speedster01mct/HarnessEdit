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

Case 按原指令与有序输入图像归并，同任务的多 workflow 结果保留在一起。初始化七个 task family 和 `open_set`；类内以操作、输入模式和需求组织子类，不使用得分或最佳 workflow 划分类别。同一特征至少有两个独立来源才建立子类；稀疏 Case 仍留在父类参与检索。阈值为 `routing.experience.distillation.subclass_min_sources`，最小值为 2。旧 history 缺少 source group 时，保守使用首张输入图像身份区分来源。

Principle 在父类内，从实际执行的方法和兼容来源组织证据，可跨相关子类总结。同一任务的完整多 workflow 轨迹会放在同一个 Case 包中；9B 在类别级批次里共同比较这些 Case，再一次输出零到多条原则。`chunk_bytes` 是批次目标大小；单个完整 Case 超过目标时会单独成批，不拆开 workflow 轨迹或中止蒸馏。提炼请求使用 `json_schema` 返回模式：限定顶层 `principles` 数组、已观察方法枚举、必需文字字段和额外字段禁用；没有足够经验时用空数组。本地 Transformers 服务会把 schema 加入 system 输入，Python 再校验方法引用和字段契约。

同父类、同方法和兼容来源范围内的候选会进入一次有上限的 9B 合并。合并请求也使用 JSON Schema，限制文字字段和临时候选键；模型只能把候选完整分组并改写为精简原则。Python 再检查每个候选是否恰好归入一条结果，并继承完整引用。如果合并契约不合格，直接保留原候选继续容量选择，不循环重试或导致整轮失败。

基础 Principle 库最多 64 条；每类 12 条是分配容量时的软上限，不强制凑数，也不禁止某类在证据充分时超过 12 条。容量选择优先让各类和各方法有代表，再参考实际被检索采用次数、独立来源数和支持观测数。不同生成 seed 不拆成互不相关的方法原则，同方法、同来源条件的候选会共同浓缩。已知的工作流越权、ConsultSkill 产生 bbox、修改 seed / steps 等建议会被拒绝；Principle 仍只能指导已选工作流允许的执行。

Warm-Online 在原始 M0 上最多新增 32 条原则，按每条 Online 流累计；因此在线库最多为基础 64 条加 32 条新增。已有原则补充证据或与新观察合并不占新增名额。条数由 `max_rules_total`、`family_soft_limit` 和 `max_online_additions` 控制。达到新增上限后继续提交 Case，停止新增原则.

## 格式异常、恢复与旧运行迁移

蒸馏时终端逐批显示提炼进度，包括已处理 / 总组数、完成 / 空 / 暂缓数、本次命令新增的重试、耗时和预计剩余时间；暂缓组会附最近错误。请求目录 `progress.json` 同步记录提炼状态；候选合并阶段另显示 merged / fallback，并写入 `merge_progress.json`。`distillation.jsonl` 保存两阶段每次尝试的 response、error、attempt、usage 和 finish_reason。JSON Schema 约束用于降低格式错误；提炼的契约错误仍最多局部修复一次，之后记为 `deferred` 并继续其他组。恢复时只补 deferred 组，已成功组不重新调用。正常空结果记为 `empty`；缺字段、截断或解析失败不会被当作空经验。合并响应不符合候选分组契约时保留全部原候选并标记 fallback，不循环重试。服务断连、文件损坏等系统故障仍明确报错.

| `technical_status` | 含义 |
|---|---|
| `ready` | 提炼完成，有有效 Principle |
| `ready_with_warnings` | 有有效 Principle，存在 deferred 提炼组或合并 fallback；可发布，清单记录未完成范围 |
| `case_only` | Case 已保存，尚无有效 Principle；不替换已有有效 M0 |

标准双记忆实验不会将新版 Case-only 快照静默当成完整 M0。状态只表示构建情况，方法价值仍需独立 Dev 检查。

```bash
# 相同输入与配置下再次执行，复用成功组并重试 deferred
bash scripts/run_warmup.sh --generator flux --stage distill

# 读取旧 history，新 memory 默认写共享根；不重生成或重评 Train
bash scripts/run_warmup.sh --generator qwen_image2.1 --stage distill \
  --source-history /path/to/old/history/qwen_image2.1/collection-id \
  --resume-distill /path/to/old/memory/qwen_image2.1/distilled/distillation-id
```

新版联合分组和响应协议为 `family_joint_v3`。同一类别、兼容执行来源范围内的完整 Case 包含其多 workflow 轨迹；类别内分批提炼后，对同方法候选做一次有界合并。终端分别显示提炼组和合并组进度，`progress.json` 与 `merge_progress.json` 分开记录。旧 `extract-52` 不再对应固定的新组；`--resume-distill` 会核对轨迹、模型和组身份，只复用兼容响应，其余重新做 9B 文字浓缩。旧 history、日志和已发布快照保持原字节。`--reuse-extract` 可显式导入完整、可验证的旧提取候选，再进入新版合并阶段；不完整旧日志应使用 `--resume-distill`。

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
