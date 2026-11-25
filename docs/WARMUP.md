# 独立跑 Warm-up

入口：`bash scripts/run_warmup.sh`。默认完整构建 M0：采集 Train 观测 → 保存 Case → 提炼 Principle → 发布有效双记忆快照。完成后不自动跑 benchmark，也不自动训练 MLP。

## 数据、服务与默认路径

默认冻结输入包为 `../edit_benchmarks/warm_up/`，其中应有 `data/manifest.json`、Train/Dev 划分、图片及原始任务。配置见 `configs/training/warmup.yaml`。

先启动所选生成器的普通服务并保持终端运行：

统一八卡分配为 GPU 0–3：四份 Qwen3.5-9B；GPU 4–5：两份 Qwen3.8-27B Judge；GPU 6–7：两份生成器。`build`、`collect`、`distill`、`dev` 均沿用此服务配置，不为阶段切换更换主模型或 GPU 划分。`distill` 只调用 9B，不会执行生成或评分；另外两类服务可以保持驻留。

```bash
bash scripts/serve.sh --generator qwen_image2.1
```

随后在另一终端运行：

```bash
# 默认 Qwen，完整构建 M0
bash scripts/run_warmup.sh

# 为 Flux 独立构建 M0；先确保当前服务是 Flux
bash scripts/run_warmup.sh --generator flux

# 预览数据与采集预算，不调用模型或写输出
bash scripts/run_warmup.sh --dry-run
```

不同生成器分别采集、评分和发布。默认输出工作区为 `outputs/warmup/<generator>/<时间标识>/`。工作区通过 `dataset_source.json` 引用原始冻结数据并校验 manifest 哈希，原始数据包不被移动、修改或写入训练产物。

```bash
# 指定输入与可读工作区名称
bash scripts/run_warmup.sh \
  --dataset-root /path/to/frozen-warmup-package \
  --output-dir outputs/warmup/qwen_image2.1/my-workspace
```

所有阶段复用同一份冻结数据和生成器身份。默认配置会对覆盖任务尝试多个 workflow，保存真实输出和有效 Judge 结果；不会把无效评分补成质量证据。

任务分析、PE、内部 Verify 和 Principle 蒸馏调用 Qwen3.5-9B；原子评分规则编译、Train / Dev 评分和质量反馈调用独立 Qwen3.8-27B。Case 与 Principle 的职责不变。模型默认目录与独立路径覆盖见 [README](../README.md#启动服务)。

本次更换了框架 VLM，旧 27B 框架的工作区不应直接恢复为新配置。请新建工作区重新采集与提炼，再训练对应的 MLP；保留已有只读历史资产及其真实身份。

显式恢复工作区时可以省略生成器，脚本从工作区恢复；若同时指定了不同的生成器，会在执行前报错。

## 分阶段执行

| `--stage` | 行为 |
|---|---|
| `build`，默认 | 采集 Train，再提炼并发布 M0 |
| `collect` | 只采集并保存观测，不提炼 Principle |
| `distill` | 从已有观测提炼并发布，不重新生成图片或评分 |
| `dev` | 用冻结 Dev 验证已有 M0，不用于替代 Train 采集 |

```bash
# 先采集
bash scripts/run_warmup.sh --stage collect \
  --output-dir outputs/warmup/qwen_image2.1/my-workspace

# 再从同一工作区提炼
bash scripts/run_warmup.sh --stage distill \
  --resume outputs/warmup/qwen_image2.1/my-workspace

# 不填工作区时，distill 使用当前生成器最近记录的工作区
bash scripts/run_warmup.sh --stage distill

# Dev 使用当前生成器已发布 M0 所在工作区
bash scripts/run_warmup.sh --stage dev
```

`--source-history /path/to/history` 可为提炼指定已有历史；`--reuse-extract` 复用完成的提炼候选，`--resume-distill` 恢复部分提炼记录。复用仍校验数据、引用与资产身份。

## 采集中断、补采和两机分片

```bash
# 恢复当前采集或完整构建
bash scripts/run_warmup.sh --resume outputs/warmup/qwen_image2.1/my-workspace

# 为 MLP 覆盖补采某个 workflow；sample-id 可重复
bash scripts/run_warmup.sh --stage collect \
  --resume outputs/warmup/qwen_image2.1/my-workspace \
  --workflow EvidencePE --sample-id train-example-001
```

EvidencePE 补采需要可用搜索配置。缺少样本时可不传 `--sample-id`，由既有补采逻辑在 `--limit` 范围内选择。

两机采集仍支持：

```bash
bash scripts/run_warmup.sh --stage collect --part part1 --output-dir outputs/warmup/qwen_image2.1/shared
bash scripts/run_warmup.sh --stage collect --part part2 --output-dir outputs/warmup/qwen_image2.1/shared
```

先在一端创建工作区并开始采集，再启动另一端。两端需要相同代码、冻结数据、配置和共同工作区布局；独立机器上采集后需合并两份 part 历史，再对共同父 history 执行 distill。分片阶段不会自动发布为完整 M0。

## 发布与后续使用

工作区主要包含：

```text
<workspace>/
  dataset_source.json
  history/<generator>/<collection-id>/
  memory/<generator>/distilled/<distillation-id>/
    snapshot.json
    trajectories.jsonl
    knowledge.json
    manifest.json
```

构建成功后更新 `outputs/warmup/<generator>/active.json`，指向通过校验的 M0；`latest.json` 记录当前工作区。提炼失败时不替换已发布的有效 M0。

之后可以省略 `--memory`：

```bash
bash scripts/run_benchmarks.sh --benchmark risebench --mode warm-frozen
bash scripts/run_benchmarks.sh --benchmark risebench --mode warm-online-quality warm-online-full
```

M0 是 Case / Principle 双记忆，与 MLP checkpoint 分开。需要 MLP Router 时，再执行 [实验指南](EXPERIMENTS.md) 中的 `bash scripts/train_mlp.sh`。Warm-Online 在本次实验内维护独立副本，保留已发布 M0。
