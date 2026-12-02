# 跑 Harness 实验设置与训练 MLP

入口：`bash scripts/run_benchmarks.sh`。一次选择多个 benchmark、mode 和 generator；单个设置也能独立运行。

## 七种设置

| `--mode` | 执行规则 |
|---|---|
| `direct` | 原始指令直接编辑，不经过 Harness 输入分析 |
| `cold-frozen` | 空 Case / Principle，依据任务与固定先验路由，不更新经验 |
| `llm-router` | 从原始请求选择工作流，使用冻结 LLM Router |
| `warm-frozen` | 读取生成器对应的 M0，整个流保持冻结 |
| `mlp-router` | 使用生成器对应的已发布冻结 MLP checkpoint |
| `warm-online-quality` | 从 M0 初始化，只按 Quality 目标选路，按批次更新双记忆 |
| `warm-online-full` | 从同一个 M0 独立初始化，按 Quality−Cost 目标选路并更新双记忆 |

默认七种全部执行，顺序为表格顺序。Quality 和 Full 的在线状态独立，不把前一条流更新后的 Memory 作为后一条流的起点。

## 默认选择与命令

- `--benchmark` 默认 `risebench krisbench imgedit geditbench`。
- `--generator` 默认 `qwen_image2.1`；支持 `flux` 和 `qwen_image2.1`，可同时传入。
- `--workflow` 默认 `auto`，seed 默认 0。
- `--services` 单生成器默认 existing；选择两种生成器时默认 auto，顺序加载和切换。
- 普通服务预设为 `configs/serving/default.yaml`：GPU 0–3 四份 Qwen3.5-9B，GPU 4–5 两份 Qwen3.8-27B Judge，GPU 6–7 两份所选生成器。所有七种设置、固定 workflow 对照、消融和扩展使用同一主布局。

```bash
# Qwen × 四库 × 七设置，共 28 组
bash scripts/run_benchmarks.sh

# 先检查；不生成图片、不调用模型
bash scripts/run_benchmarks.sh --dry-run

# 两个生成器全量，共 56 组；自动管理服务
bash scripts/run_benchmarks.sh --generator flux qwen_image2.1

# 只跑 Cold-Frozen
bash scripts/run_benchmarks.sh --benchmark risebench --mode cold-frozen

# 独立跑 Warm-Frozen 和 Warm-Online-Full
bash scripts/run_benchmarks.sh \
  --benchmark risebench krisbench \
  --mode warm-frozen warm-online-full \
  --generator flux

# 单生成器也可由脚本自动启动服务
bash scripts/run_benchmarks.sh --benchmark risebench --mode direct --services auto
```

单生成器 existing 模式先执行 `bash scripts/serve.sh --generator ...` 并保持服务终端运行。修改 GPU 布局可编辑默认预设，或通过 `--service-preset` 选择其他预设。脚本会核对服务实际模型，避免把 Flux 请求交给 Qwen。

框架分析、LLM Router、PE、内部 Verify 与在线 Principle 提炼由 9B 处理；最终评分、在线质量反馈由 27B 处理。四个入口在每次评分时借用空闲 Judge，不把整次编辑绑定到某一评分卡。服务检查分别核对三类模型身份；不会将 9B 评分当作 27B 评分。

切换到 auto 管理服务前，先停止手工启动且占用相同 GPU 的服务。

## 固定 workflow 对照

```bash
bash scripts/run_benchmarks.sh \
  --benchmark risebench \
  --mode cold-frozen warm-frozen warm-online-full \
  --workflow ReasonedPE
```

指定 workflow 时，Cold/Warm Harness 设置固定执行该工作流，同时保留所选 mode 的 Memory 读取、冻结或在线反馈规则。选路不再影响固定流程，但适用的 Principle 仍可指导执行。

Direct、LLM Router、MLP Router 按各自定义执行，不受该参数覆盖。固定对照的名称包含 workflow，例如 `warm-frozen--ReasonedPE`，不会混作 auto 的同一实验。对照默认一次编辑；VerifyPE 保留内部两次编辑。

## M0、checkpoint 和数据路径

默认配置：`configs/experiments/benchmarks.yaml`。四个 benchmark 的数据与抽样协议仍分别位于 `configs/benchmarks/`。

Warm 设置优先读取显式参数或配置中的 M0，否则读取 `../edit_benchmarks/warm_up/memory/<generator>/knowledge_active.json`。`paths.warmup_root` 统一覆盖共享根；旧 `outputs/warmup/<generator>/active.json` 仅作回退，不遮蔽共享根的新快照。新版 Case-only 产物不自动替代有效双记忆。

MLP 优先读取显式参数或配置中的 checkpoint，否则读取共享根的 `routers/<generator>/active.json`，最后兼容旧 `outputs/routers/<generator>/active.json`。单生成器可直接覆盖路径：

```bash
bash scripts/run_benchmarks.sh \
  --benchmark risebench --mode warm-frozen \
  --memory /path/to/published/snapshot.json

bash scripts/run_benchmarks.sh \
  --benchmark risebench --mode mlp-router \
  --router-checkpoint /path/to/published/checkpoint-directory
```

两种生成器同时运行时，M0 和 checkpoint 按生成器独立配置或通过各自发布指针读取；不把同一个手工覆盖路径应用到两种模型。开始运行前检查依赖，缺少资产时明确报出，不静默省略所选设置，也不自动训练。

新 Qwen 标识为 `qwen_image2.1`。旧名称只用于兼容读取，仍检查真实模型、资产哈希、特征和分析协议；名称兼容不会绕过模型或方法不兼容的检查。

## 训练 MLP

先完成相应生成器的 warm-up，得到带有效评分的 Train 观测。训练不重新生成编辑结果，也不重新做 Judge。

更换框架 VLM 后，应先在新工作区使用 9B 重新构建 warm-up，再执行本节的 MLP 训练。默认 SigLIP 编码与 MLP 训练使用 CPU；`signature_source: current` 提取新签名时仍调用四份 9B 服务。旧 27B 框架产生的签名、M0、MLP 和时延不能直接视为这次配置的结果，协议校验不会跳过。

```bash
# 默认 train，默认 Qwen；使用共享根或已发布 M0 对应的根
bash scripts/train_mlp.sh

# 训练 Flux 对应的 MLP
bash scripts/train_mlp.sh train --generator flux

# 分步导出与训练
bash scripts/train_mlp.sh export --generator qwen_image2.1
bash scripts/train_mlp.sh train --generator qwen_image2.1

# 明确指定自定义 warm-up 根 / 观测导出目录
bash scripts/train_mlp.sh train \
  --root /path/to/custom-warmup \
  --observations /path/to/exported-observations

# 用冻结 Dev 比较各路由方法
bash scripts/train_mlp.sh dev --generator qwen_image2.1
```

参数与编码器路径见 `configs/training/router.yaml`。编码器默认 `../models/encoders/siglip2-base-patch16-224`，要求本地权重已存在。训练使用冻结视觉/文本特征和历史有效质量作为监督，保留 Train/Dev 与测试集的隔离检查。

导出会核对实际动作绑定，并兼容原 EditRouter 的 `single_core` recipe ID：只有有序原语、技能绑定和验证/再次生成配置与当前 recipe 一致时才复用旧评分，不改写旧 history 或补造标签。`recipe_contracts` 显示接收的配方版本。真正不同的旧动作仍排除；终端按原因显示数量，导出目录的 `manifest.json` 保存历史与当前配方详情。

出现 `tasks=0 coverage={} excluded=...` 时，应先查看终端给出的 audit 路径和排除原因，不能直接认定缺少 collect 数据。更新兼容逻辑后，重新运行 `train_mlp.sh` 会重新导出；若曾指定 `--observations`，请先重新 export，并将该参数改为新导出目录。确实缺少某些 workflow 的有效标签时再定向补采，未观察到的质量不填零。内部验证集按来源组和共享图像隔离，同时保留训练侧各动作覆盖；无法满足时，在调用 VLM 或加载编码器前明确报出覆盖问题。

默认 `signature_source: current` 会重新分析原始输入以计算 Signature，可能调用控制 VLM；`--signature-source history` 使用历史 Signature。它们都不重新生成编辑图片。各工作流缺少有效训练覆盖时会明确报错，可先按 warm-up 指南补采。

成功训练后打印 checkpoint 路径，并更新 `<warmup根>/routers/<generator>/active.json`；默认即 `../edit_benchmarks/warm_up/routers/<generator>/active.json`。之后 `run_benchmarks.sh --mode mlp-router` 可省略 checkpoint。自定义根需配置 `paths.warmup_root` 或显式传 checkpoint。Warm-up 发布 M0 与训练 MLP 是独立操作，子类和 Principle 不补造未执行 workflow 的监督标签。

MLP 推理的特征缓存默认位于 `outputs/cache/router_features/<generator>/`，与冻结输入数据分开。

## 输出、恢复、报告

```bash
bash scripts/run_benchmarks.sh \
  --benchmark risebench --mode direct cold-frozen --run-name rise_cold

bash scripts/run_benchmarks.sh --resume outputs/benchmarks/rise_cold
bash scripts/run_benchmarks.sh --resume outputs/benchmarks/rise_cold --report-only
```

默认根目录为 `outputs/benchmarks/<时间标识>/`，完整路径可用 `--output-dir` 指定。内部布局：

```text
<run>/
  manifest.json
  state.json
  qwen_image2.1/risebench/direct/
  qwen_image2.1/risebench/cold-frozen/
  flux2_klein_9b/risebench/warm-frozen--ReasonedPE/
  studies/framework/                 # 汇总与每个任务的计划状态
```

Flux 内部发布标识仍为 `flux2_klein_9b`，命令行使用 `flux` 即可。恢复时读取已保存的选择、seed、Memory 和路径；不要再次传入不同的 benchmark / mode / generator。实现改变时使用新目录，报告模式读取已有结果。

各设置共享同一份样本集合、顺序和生成 seed。主要编辑时间排除明确记录的排队、最终 Judge 和任务后学习；内部 Verify 保留。Probe 不替换主输出。Quality 与 Full 都使用同一原生评分协议。


Warm-Online 的每条实验流从相同 M0 独立开始，最多净增 32 条原则，达到上限仍可修订和合并旧原则；实际新原则数和使用预算会写入每批 `batch.json`。Quality 与 Full 分开计数，基础库最多 64 条，所以单条在线流最多 96 条。类别分配以 12 条为软上限，具体规则见 [Warm-up 指南](WARMUP.md)。
