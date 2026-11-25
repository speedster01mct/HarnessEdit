# HarnessEdit / EditRouter

> 部署更新（2026-11-25）：下文四卡 / 六 VLM 的分配与共用 Judge 描述为历史记录。当前统一使用 4×Qwen3.5-9B、2×Qwen3.8-27B Judge、2×Generator，见[当前 README](../../README.md#启动服务)；定性服务传入八个 GPU，见[更新后的定性指南](QUALITATIVE_CASES.md)。

面向图像编辑的任务自适应执行框架。以可复用原语构成 Workflow，结合 Task Signature 与类别内的案例—原则记忆选择编辑流程，并支持按批积累经验。

正式支持四个 Benchmark（RISEBench、KRISBench、ImgEdit Basic、GEdit-Bench EN）和三个 Generator（Qwen-Image-2.1、FLUX.2-klein-9B、BAGEL-7B-MoT）。框架说明见 [FRAMEWORK.md](FRAMEWORK.md)，完整实验设置、Memory 迁移与结果解释见 [EVALUATION.md](EVALUATION.md)。

外部对照默认运行 Direct 与官方完整 **Qwen-Image-2.1-PE-I2I 9B**：独立改写权重、官方 Prompt、Thinking 推理，Judge 使用 Qwen3.8。八卡启动 `bash scripts/serve.sh --groups auto --prompt-enhancer qwen-edit-pe`，分配 2 PE + 1 Generator + 5 Judge；再运行 `bash scripts/run_benchmarks.sh --study external --generator qwen_image_edit_local`。下载、配置和完整命令见 [BASELINES.md](BASELINES.md)。Qwen/Boogu Prompt 对照与 Hunyuan 专用改写仍可显式选择。

**Direct + EditThinker** 已接入：使用官方 EditThinker-8B、反馈改写和最多五轮生成。启动 `serve.sh --prompt-enhancer editthinker`，再运行 `bash scripts/run_editthinker.sh --generator qwen_image_edit_local`。八卡布局同上，最终评分仍用 Qwen3.8。权重下载、FLUX / BAGEL 与输出说明见 [EDITTHINKER.md](EDITTHINKER.md)。ATR 尚未接入。

**定性 Case**：`bash scripts/run_qualitative_service.sh --gpus 0,1,2,3` 将 Qwen Image、PE-I2I、EditThinker、Qwen3.8 各加载到一张卡并常驻；另一个终端运行 `bash scripts/run_qualitative.sh`，自动读取 `cases/README.txt` 的 6 个 case，各跑 Direct、Qwen PE-I2I、EditThinker 和指定 workflow 的 HarnessEdit，将 24 张最终图汇总到一个 `images/` 文件夹。支持 `--resume <batch目录>` 续跑；仍可用 `--image /path/input.png --prompt '编辑指令' --method reasonpe` 单独运行。固定流程不加载 memory，不运行最终 Judge。完整命令和输出见 [QUALITATIVE_CASES.md](QUALITATIVE_CASES.md)。代码仅静态审阅，尚未运行模型或测试。

主 Cost 为**相对 Direct 的有效编辑延迟**：同一报告中 `mean(T_method) / mean(T_direct)`，Direct = 1。VLM、辅助处理与内部再编辑计时；模型排队等待、独立 Judge、Online 学习排除。`method_seconds` 使用 `editing_active` 时钟，排队另记为 `queue_seconds`。RISEBench 主图采用官方 **Accuracy (%)**，其余 Benchmark 保持各自原生 Overall。旧质量记录可复用；旧耗时仅在同时记录了排队时间时用于计算，不补造时间成本。

## 安装与路径

以下命令从 ThinkwIMG 开始；当前 Shell 已在 EditRouter 时省略 `cd ./EditRouter`。

```bash
cd ./EditRouter
conda env create --file environment.yml
conda activate editrouter
```

已有环境更新使用 `conda env update --file environment.yml`。代码不自动下载模型；默认布局：

```text
ThinkwIMG/
├── EditRouter/
│   ├── configs/
│   └── data/experiments/
├── models/
│   ├── vlms/
│   │   ├── Qwen3.8-27B/
│   │   ├── Qwen-Image-2.1-PE-I2I/     # 官方 9B 改写 Baseline
│   │   ├── EditThinker-8B/            # 官方反馈改写 Baseline
│   │   └── PromptEnhancer-Img2img-Edit/  # Hunyuan 外部对照
│   └── generators/
│       ├── Qwen-Image-2.1/
│       ├── FLUX.2-klein-9B/
│       └── BAGEL-7B-MoT/
├── third_party/Bagel/               # BAGEL 官方代码
└── edit_benchmarks/
    ├── warm_up/
    ├── RISEBench/
    ├── Kris_Bench/
    ├── ImgEdit/
    └── GEdit-Bench/
```

Generator 权重路径与原生推理参数在 [configs/generators.yaml](configs/generators.yaml)。BAGEL 可使用 `environment_bagel.yml` 单独建环境，配合 `--generator-env bagel` 启动。VLM、框架分析和 Judge 共用各 Worker 的 Qwen3.8-27B，无独立 Judge 模型。

BAGEL 主模型默认使用 bfloat16；VAE 编码、解码固定使用 float32，并在入口对齐张量设备和精度。更新适配器后需重启 Generator，使这项修复生效。

BAGEL 基础环境创建后，还需单独安装 FlashAttention；[官方安装说明](https://github.com/ByteDance-Seed/Bagel#-quick-start)指定 `2.5.8`。它依赖已安装的 PyTorch，因此不与基础环境的 pip 依赖一起安装。以下命令仅调整 BAGEL 命令的动态库路径，并保留已有的 PyTorch 版本：

```bash
cd ./EditRouter
conda run -n bagel python -m pip install ninja packaging wheel psutil
bagel_nvjitlink_dir="$(conda run -n bagel python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/nvjitlink/lib")')"
MAX_JOBS=4 LD_LIBRARY_PATH="$bagel_nvjitlink_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  conda run --no-capture-output -n bagel python -m pip install \
  "flash-attn==2.5.8" --no-build-isolation --no-deps
LD_LIBRARY_PATH="$bagel_nvjitlink_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  conda run --no-capture-output -n bagel python -c \
  'import torch, flash_attn; from flash_attn import flash_attn_varlen_func; print("torch:", torch.__version__, "flash_attn:", flash_attn.__version__)'
```

若安装过程需要源码编译，需有 CUDA Toolkit（`nvcc`）和 C++ 编译器；`MAX_JOBS=4` 限制编译并发。安装包名为 `flash-attn`，Python 导入名为 `flash_attn`。

## 模型服务

```bash
cd ./EditRouter
bash scripts/serve.sh --groups auto --generator qwen_image_edit_local
```

八张空闲 GPU 默认分为 **6 VLM + 2 Generator**；自动跳过被占用的卡。每个 VLM 是一个任务入口，所有入口共享两个 Generator 的请求队列。

切换执行模型前停止当前服务，再启动：

```bash
cd ./EditRouter
bash scripts/serve.sh --groups auto --generator flux2_klein_9b
# 或
bash scripts/serve.sh --groups auto --generator bagel_7b_mot --generator-env bagel
```

`--generator-env` 优先使用 `$CONDA_EXE`，其次查找 PATH 中的 Conda 可执行文件；启动模型前先检查目标环境的 Python 和 PyTorch 导入。若终端中的 `conda` 只是 Shell 函数，先在当前终端执行 `export CONDA_EXE="$(conda info --base)/bin/conda"`。Generator 优先使用自身 Python 环境中 `nvidia/nvjitlink/lib` 的动态库，避免系统旧版 CUDA 路径引起 `__nvJitLinkComplete_12_4` 错误；该路径调整仅作用于 Generator 子进程。若仍失败，需修复 BAGEL 环境中的 CUDA 依赖。服务退出时终端会显示具体服务与日志末尾。

显式指定独立池可使用 `--vlm-gpus 0,1,2,3,4,5 --generator-gpus 6,7`；可用范围通过 `--visible-devices` 限定。需要让一个模型跨卡时，使用 `--vlm-device` / `--generator-device`。完整参数见 `bash scripts/serve.sh --help`。

服务终端保留运行，另一终端启动编辑或实验。Ctrl+C 会清理该启动器的子进程。不要用全局 `pkill python` 停止别人的任务。

## 三个 Generator 的速度对比

无需启动 `serve.sh`。以下脚本从 ImgEdit Basic 按类别均衡抽取并打乱同一批 30 个任务，在**同一张空闲 GPU** 上依次加载 FLUX、Qwen-Image、BAGEL，逐任务直接编辑。模型路径和推理参数沿用 `configs/generators.yaml`，BAGEL 默认使用已有的 `bagel` Conda 环境：

```bash
cd ./EditRouter
conda activate editrouter
bash scripts/test_generator_speed.sh
```

可加 `--gpu 6` 指定一张空闲卡，或用 `--benchmark risebench --count 30` 更换任务来源。BAGEL 安装在当前环境时传 `--bagel-env ''`。默认各模型先做一次预热，再测 30 次；终端显示当前步骤、任务和耗时，结束输出 **BAGEL : FLUX : Qwen** 的耗时比例，FLUX 归一为 1。

计时使用服务端 `service_seconds`，包括输入处理、模型推理与输出图片编码，排除加载、预热、排队、网络、VLM 和 Judge。采用各模型当前配置的步数与原生推理方式，因此反映当前部署的实际编辑速度，不代表相同步数下的运算速度。推理参数在开始时打印并写入清单，不预设速度比例。

结果保存在 `data/generator_speed/`：`manifest.json` 固定任务、输入与配置；各模型目录保存生成图片、逐任务 `timing.json` 和服务日志；`summary.csv` / `summary.json` 保存平均耗时与比例。只使用**三个模型均成功的相同任务**计算比例，并显示有效样本数。相同命令续跑复用成功任务；修改参数时换 `--output-dir`。`--dry-run` 仅生成任务清单，`--report-only` 仅重新输出汇总。脚本不改写现有模型池，退出只关闭自己启动的服务。

## 单图与多图编辑

```bash
cd ./EditRouter
bash scripts/run_editrouter.sh \
  --image input.png \
  --instruction "把汽车改成红色，保持人物、背景和构图不变"
```

指定流程加 `--workflow GroundedPE`、`EvidencePE`、`VerifyPE` 等；更换模型加 `--generator flux2_klein_9b`，并与当前服务一致。多图按顺序重复 `--image`：

```bash
cd ./EditRouter
bash scripts/run_editrouter.sh \
  --image input.png --image reference.png \
  --instruction "按照第二张图的材质修改第一张图中的汽车，保留背景" \
  --generator bagel_7b_mot
```

`--task-id` 是可选输出标签，省略会自动生成。单次编辑保存 `data/runs/<task-id>/`，不自动改写训练 Memory；需要的经验快照可通过 `default.yaml > routing.experience.snapshot` 指定。

## Warm-up 与正式实验

训练和 Benchmark 分开执行。已有轨迹无需重新生成：

```bash
cd ./EditRouter
# 采集当前模型的 Train 轨迹；已有轨迹时省略。
bash scripts/run_warmup.sh --generator qwen_image_edit_local --collect
# 对当前模型的既有 Train 历史蒸馏；使用全部可用 VLM。
bash scripts/run_warmup.sh --generator qwen_image_edit_local --distill-only
# 独立 Dev：Cold 与 Warm 各真实选择一条 Workflow，不写 Memory。
bash scripts/run_warmup.sh --generator qwen_image_edit_local --dev-only
```

Memory 只按七个 Task Family 分区；操作、输入模式和需求标签作为软匹配特征。同类任务的多路径比较完整保留，按候选方法选择案例与原则；每类默认最多 18 条规则。已有训练图片与评分可继续使用：本次分类调整只需重新蒸馏，也可用 `--reuse-extract 旧蒸馏目录` 节省 Extract 调用，详见 [EVALUATION.md](EVALUATION.md#3-独立-warm-up)。

四个 Benchmark 一键执行：

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench krisbench imgedit geditbench \
  --generator qwen_image_edit_local \
  --router-checkpoint ../edit_benchmarks/warm_up/routers/qwen_image_edit_local/mlp/实际ID
```

顺序为 **Direct → Cold-Frozen → LLM Router → MLP Router → Warm-Frozen → Warm-Online-Quality → Warm-Online-Full → 汇总与绘图**。只跑其中几个 Benchmark，删去相应名称即可。缺少 Local Memory 会记录相关 Warm 设置为 `missing_memory`，不阻塞 Direct、Cold 等独立设置。

MLP 需预先训练；将 checkpoint 路径填入 `configs/experiments.yaml` 的 `router_checkpoints.<generator>` 后，可省略 `--router-checkpoint`。命令行参数优先。缺少 checkpoint 时会在实验开始前明确报错；暂不跑 MLP 可通过 `--methods` 选择其余设置。七项共用测试清单、Judge 与 Direct 延迟基准，合并到同一报告。

框架实验设置在 [configs/experiments.yaml](configs/experiments.yaml)；数据路径、测试比例、原生评分与 Online 批大小分别在四份 [configs/evaluation](configs/evaluation) YAML 中。

使用 Qwen 的经验测试 FLUX：

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench geditbench \
  --generator flux2_klein_9b --study transfer \
  --source-generator qwen_image_edit_local
```

Transfer 比较 Direct、Cold、Qwen Memory 和 Local Memory；没有 FLUX 的 Local 时前三项仍可运行。相同设置复用同一结果目录；不暗中重新 Warm-up。详细指定来源快照、两机分片与报告命令见 [EVALUATION.md](EVALUATION.md)。

## Router 对照基线

新增普通 **LLM Router**（原始指令、图片和 Workflow 简介直接选路）与 **MLP + Signature**（冻结图文特征＋八维需求，从相同 Train 轨迹学习质量）。固定九个质量输出，未运行或无效评分不补零。先按上文启动模型服务；默认训练会调用当前 VLM 分析 Train 输入，复用既有生成与评分。

```bash
cd ./EditRouter
# 显式下载冻结特征编码器；不会修改 Generator 权重。
hf download google/siglip2-base-patch16-224 \
  --local-dir ../models/encoders/siglip2-base-patch16-224 \
  --include '*.json' '*.safetensors' '*.model'
# 默认复用当前 Generator 的既有 Train 历史，不重新生成图片或评分。
python scripts/train_router.py train --generator qwen_image_edit_local
```

训练会打印 checkpoint 路径。完整七项实验使用上面的默认命令；仅比较冻结 Router 时执行：

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench krisbench imgedit geditbench \
  --generator qwen_image_edit_local --study router \
  --router-checkpoint ../edit_benchmarks/warm_up/routers/qwen_image_edit_local/mlp/实际ID \
  --results-root data/router_experiments
```

配置见 [configs/router_baselines.yaml](configs/router_baselines.yaml)；训练、Dev、迁移、成本和结果位置见 [EVALUATION.md](EVALUATION.md#9-router-基线训练与评测)。保留原来的 framework / transfer 实验链。

## 记录与工具

任务目录中 `result.json` 给出选择、执行状态、评分/成本及真正发给 Generator 的 Prompt 和有序图片；`retrieval_summary` 概括经验命中与覆盖，`trace.jsonl` 保存简短阶段记录。Search 文本/图片、SVG/渲染图、Skill 指引及 VerifyPE 的中间图按实际发生保存，详情通过引用展开。

Search 使用 `default.yaml > search.api_key` 或 `SERPER_API_KEY`；Structure 使用同组 VLM 与本地 SVG Renderer。环境变量和项目根相对路径均可使用，不需要修改服务器绝对路径。

```bash
cd ./EditRouter
# 离线回归，不加载真实模型。
PYTHONPATH=src python -m unittest discover -s tests
```

## Supplementary quality–latency and adaptation studies

The two one-command experiment entrypoints, prerequisites, isolation rules and output tables are documented in [SUPPLEMENT_STUDIES.md](SUPPLEMENT_STUDIES.md).

The shared runtime, memory contracts and boundaries of the supplementary orchestration layer are described in [ARCHITECTURE.md](ARCHITECTURE.md).
