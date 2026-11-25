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
| Warm-up 冻结数据 | `../edit_benchmarks/warm_up/` |
| 模型权重 | `../models/` |
| 新运行产物 | `outputs/` |

默认路径相对于项目根目录解析；命令行显式相对路径按调用时的工作目录解析。可以从其他目录通过脚本绝对路径运行。`configs/local.yaml` 可配置本机权重、数据根目录和服务端点，模板见 `configs/local.example.yaml`。Benchmark 根目录也可通过 `EDITROUTER_BENCHMARKS_ROOT` 覆盖。

两个常用生成器参数为 `qwen_image2.1` 和 `flux`。默认 Qwen-Image-2.1；Flux 对应 FLUX.2-klein-9B。旧 `qwen_image_edit_local` 在读取配置与旧发布资产时兼容；新运行使用新名称。

## 启动服务

普通运行默认一份控制 VLM 和一份编辑生成器，分别使用 GPU 0、1：

```bash
bash scripts/serve.sh
# 或选择 Flux
bash scripts/serve.sh --generator flux
```

服务终端保持运行，在另一个终端启动 case 或实验。GPU 布局可修改 `configs/serving/default.yaml`，或传入其他预设：

```bash
bash scripts/serve.sh --preset configs/serving/supplement.yaml
```

服务不会自动下载权重。EvidencePE 需要配置 `SERPER_API_KEY`。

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

# Direct + 三种外部 baseline，自动分阶段启动服务
bash scripts/run_baselines.sh --dry-run
bash scripts/run_baselines.sh
```

完整实验需要对应生成器的 M0 和 MLP checkpoint。预检不调用模型；缺少输入或已发布资产时明确报错。运行参数与恢复方式见上述三份文档。

`auto` 服务模式会自行加载模型，请先结束占用所选 GPU 的手工服务；`existing` 模式复用已启动的对应服务。

历史结果归档已清除。新实验仅在运行时产生结果；旧项目及其 cases 不被迁移或覆盖。方法审计与实现细节保留在 `docs/IMPLEMENTATION_20261125.md`，历史文档位于 `docs/legacy/`，日常命令以本 README 和上述三份指南为准。
