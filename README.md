# HarnessEdit

以 Bash 脚本运行图像编辑 case、独立 warm-up、七种实验设置和外部 baseline。各入口共用工作流、生成器和原生 benchmark Judge。

- [Baseline：Direct、EditThinker、Qwen PE-I2I、Hunyuan PE](docs/BASELINES.md)
- [实验设置、固定 workflow 对照与 MLP 训练](docs/EXPERIMENTS.md)
- [Warm-up：采集、双记忆提炼、发布与 Dev](docs/WARMUP.md)

## 环境与路径

在已配置依赖的 Python 环境中运行，无需先安装 `harnessedit` 命令。脚本自动设置源码路径，支持 `PYTHON_BIN=/path/to/python`。

```bash
cd /home1/mct/ThinkwIMG/harnessedit
```

| 用途 | 默认位置 |
|---|---|
| 运行配置 | `configs/runtime/` |
| Case 输入 | 优先 `../EditRouter/cases/`，其次 `examples/cases/` |
| Benchmark 数据 | `../edit_benchmarks/`，各库位置见 `configs/benchmarks/` |
| Warm-up 冻结数据 | `../edit_benchmarks/warm_up/data/` |
| Warm-up history / memory | `../edit_benchmarks/warm_up/history/`、`memory/`，按生成器隔离 |
| 模型权重 | `../models/` |
| Benchmark / baseline 产物 | `outputs/` |

默认路径相对于项目根目录解析；命令行显式相对路径按调用时的工作目录解析。可以从其他目录通过脚本绝对路径运行。`configs/local.yaml` 可配置本机权重、数据根目录和服务端点，模板见 `configs/local.example.yaml`。Benchmark 根目录也可通过 `EDITROUTER_BENCHMARKS_ROOT` 覆盖。

Warm-up 默认在共享根内保存并复用 history、双记忆和 MLP，`paths.warmup_root` 可统一覆盖。distill 只使用 9B 在任务大类内浓缩 Principle，不调用 27B 审查；原则逐条校验并保留，只修复不合格项，部分成功记为 `partial`，避免单条错误丢弃整组经验。命令、进度含义和旧 history 迁移见 [Warm-up 指南](docs/WARMUP.md)。

两个常用生成器参数为 `qwen_image2.1` 和 `flux`。默认 Qwen-Image-2.1；Flux 对应 FLUX.2-klein-9B。旧 `qwen_image_edit_local` 在读取配置与旧发布资产时兼容；新运行使用新名称。

## 启动服务

所有运行统一采用 8 张 A800 的 4/2/2 布局。每张卡加载一份独立模型副本，以并发处理任务；四个任务入口共享两个生成器和两个 Judge。

| GPU | 角色 | 模型 | 默认端口 |
|---|---|---|---|
| 0–3 | 框架 VLM，4 份 | Qwen3.5-9B | 8011、8021、8031、8041 |
| 4–5 | Judge，2 份 | Qwen3.8-27B | 8051、8061 |
| 6–7 | Generator，2 份 | Qwen-Image-2.1 或 FLUX.2-klein-9B | 8008、8018 |

任务分析、LLM Router、PE、工作流内部 Verify 和 Principle 提炼使用 9B；warm-up 的评分规则编译、质量反馈、Dev 评分、四库最终评分及 case 的 `--evaluate` 使用独立的 27B Judge。评分不会借用 9B 服务。

```bash
bash scripts/serve.sh
# 或选择 Flux
bash scripts/serve.sh --generator flux
```

服务终端保持运行，在另一个终端启动 case 或实验。GPU 布局可修改 `configs/serving/default.yaml`，或传入其他预设：

```bash
bash scripts/serve.sh --preset configs/serving/supplement.yaml

# 仅检查八卡分配和本地路径，不加载模型
bash scripts/serve.sh --visible-devices 0,1,2,3,4,5,6,7 --include-busy --dry-run
```

服务代码直接迁自原 `EditRouter/scripts/services/`，使用原来已可用的 EditRouter 环境即可。`lm-format-enforcer`、`jsonschema` 已从启动和 distill 运行依赖中移除，无需为这次迁移安装这两个包。`PYTHON_BIN` 选择主服务解释器；`--generator-env` 延续原版的独立生成器环境和 nvJitLink 配置。
模型加载期间会显示 `Models loading`；全部端点通过 `/health` 和模型身份检查后才发布 `pool.json`，并显示 `All model services are ready.`，此后再开启 warm-up 或实验。默认最多等待 1800 秒，可用 `--startup-timeout 2400` 调整。`--dry-run` 只检查分配和配置，不加载模型。

`default`、`supplement`、`baselines`、`external` 预设的主服务布局一致。自动探测时要求八张可用卡，不会因卡忙而静默缩减模型副本。手动覆盖需同时指定 `--vlm-gpus`、`--judge-gpus`、`--generator-gpus`；三类主模型不可重叠。

默认从 `../models/vlms/Qwen3.5-9B/` 与 `../models/vlms/Qwen3.8-27B/` 读取已下载权重，也接受 `../models/vlm/` 同名目录。目录不同可设置：

```bash
export QWEN3_VL_MODEL_PATH=/absolute/path/to/Qwen3.5-9B
export QWEN3_JUDGE_MODEL_PATH=/absolute/path/to/Qwen3.8-27B
```

两类模型分别按本地 `config.json` 解析架构；Judge 保留配置中的 `Qwen3.8-27B` 身份。服务始终使用本地权重，不下载模型。Python 环境需要支持本地模型架构的 Transformers 与 Accelerate；Qwen3.5 的用法见[官方模型说明](https://huggingface.co/Qwen/Qwen3.5-9B)。旧环境的 Transformers 4.45.x 不支持 Qwen3.5。EvidencePE 需要配置 `SERPER_API_KEY`。

框架模型从 27B 换为 9B 后，请使用新的 warm-up / benchmark 工作区，并重新采集时延、构建 M0、训练 MLP。旧结果与旧 checkpoint 的身份校验继续保留，不自动改名复用。MLP 编码器及训练默认在 CPU 上运行，不额外占用上述八张卡。

## 独立运行 case

```bash
# 只运行第 01 个 case，指定 workflow
bash scripts/run_case.sh --case 01 --workflow ReasonedPE

# 选择多个 case，统一使用自动路由
bash scripts/run_case.sh --case 01 04 --workflow auto

# 六个 case 各跑一次，使用 README 中对应的 workflow
bash scripts/run_case.sh --all

# 自定义输入；--image 可重复以传入有序参考图
bash scripts/run_case.sh \
  --image /path/input.jpg \
  --instruction '把蓝色汽车改成红色，保持背景不变' \
  --workflow ConstrainedPE
```

支持 DirectPE、GroundedPE、ReasonedPE、ConstrainedPE、EvidencePE、SkillGuidedPE、StructurePE、HybridPE、VerifyPE，以及 `auto`。

已有 case 未指定 workflow 时使用 README 中指定的工作流；自定义输入默认为 auto。只提取 case 的原始请求，答案、用途和预期结果不会发送给模型。原 `EditRouter/cases/` 的图片和 README 保留。

Case 默认不加载 Memory，不额外调用最终 Outcome Judge；通过 `--evaluate` 开启评分。DirectPE 保留框架分析，与 benchmark 的原始 Direct 基线分别定义。

```bash
bash scripts/run_case.sh --case 01 --workflow ReasonedPE --dry-run
bash scripts/run_case.sh --case 04 --workflow HybridPE --generator flux --seed 0
```

结果默认写入 `outputs/cases/<case>/<workflow>/<时间标识>/`，包含最终图、trace 和输入清单。`--output-dir` 修改 case 输出根，`--run-name` 指定末级名称。

## 日常入口

```bash
# 独立构建 Qwen 的 M0
bash scripts/run_warmup.sh

# 默认 Qwen × 四个 benchmark × 七种设置
bash scripts/run_benchmarks.sh --dry-run
bash scripts/run_benchmarks.sh

# Direct + 四种外部 baseline，自动分阶段启动服务
bash scripts/run_baselines.sh --dry-run
bash scripts/run_baselines.sh

# Boogu 官方编辑提示词：Qwen3.5-9B 改写，Flux 生成，自动加入 Direct 对照
bash scripts/run_baselines.sh --benchmark risebench --method boogu --generator flux
```

完整实验需要对应生成器的 M0 和 MLP checkpoint。预检不调用模型；缺少输入或已发布资产时明确报错。运行参数与恢复方式见上述三份文档。

`auto` 服务模式会自行加载模型，请先结束占用所选 GPU 的手工服务；`existing` 模式复用已启动的对应服务。

历史结果归档已清除。新实验仅在运行时产生结果；旧项目及其 cases 不被迁移或覆盖。当前实现记录见 `docs/IMPLEMENTATION_20261125.md`；历史实验说明位于 `docs/legacy/`，日常命令以本 README 和上述三份指南为准。
