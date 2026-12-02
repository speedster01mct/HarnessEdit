# 跑外部 Baseline

入口：`bash scripts/run_baselines.sh`。它独立于 Harness 的七种设置，自动加入原始 Direct 基线。

## 方法与默认值

| 参数名 | 执行实现 |
|---|---|
| `editthinker` | EditThinker-8B，保留原有多轮编辑与停止规则 |
| `qwenpei2i` | 专用 Qwen-Image-2.1-PE-I2I 权重与官方提示 |
| `hunyuanpe` | 专用 Hunyuan PromptEnhancer-Img2img-Edit |
| `boogu` | Boogu 官方英文编辑提示词，由框架 Qwen3.5-9B 看图改写，再调用所选生成器编辑一次 |

`qwenpei2i` 对应内部 `qwen-edit-pe`；`hunyuanpe` 对应内部 `hunyuan-promptenhancer-edit`；`boogu` 对应内部 `boogu-edit-prompt`，报告中显示为 `Boogu-Edit-Prompt (EN)`。

| 参数 | 省略时 |
|---|---|
| `--benchmark` | `risebench krisbench imgedit geditbench` |
| `--method` | `editthinker qwenpei2i hunyuanpe boogu` |
| `--generator` | `qwen_image2.1` |
| `--seed` | `0` |
| `--services` | `auto` |
| `--service-preset` | `configs/serving/baselines.yaml` |

多个值用空格分隔。所选方法自动去重，Direct 在每个 benchmark / generator 下只执行一份。

## 常用命令

```bash
# 默认四库：Direct + 四个方法
bash scripts/run_baselines.sh

# 只比较 Direct 与 EditThinker
bash scripts/run_baselines.sh \
  --benchmark risebench \
  --method editthinker \
  --generator qwen_image2.1

# RiseBench：Direct 与 Boogu Prompt，使用 Qwen3.5-9B + Flux
bash scripts/run_baselines.sh \
  --benchmark risebench --method boogu --generator flux

# 同时测试两个生成器；省略 --benchmark 时默认跑四库
bash scripts/run_baselines.sh \
  --method boogu --generator flux qwen_image2.1

# 两种生成器、两个 benchmark、两种 baseline
bash scripts/run_baselines.sh \
  --benchmark risebench geditbench \
  --method qwenpei2i hunyuanpe \
  --generator flux qwen_image2.1

# 查看任务矩阵和数据前提，不启动模型
bash scripts/run_baselines.sh --dry-run
```

默认全量为 Qwen × 四库 × 五种方法（含 Direct），共 20 组；选择两个生成器时为 40 组。仅选 `boogu` 时，每个生成器为四库 × 两种方法，共 8 组。

## 服务与权重

默认 `auto` 按方法分阶段启动服务。每个阶段处理所有所选 benchmark，再切换下一方法。三个专用 baseline 分别加载自己的权重；Boogu 阶段只启动标准主服务，复用框架 Qwen3.5-9B。Direct 的同一份输出在后续阶段恢复使用，不为每个 baseline 重新生成。

使用 auto 前，请先在此前手工启动的服务终端按 Ctrl+C 释放所需 GPU；复用手工服务时使用下面的 existing 方式。

主服务统一为八卡：GPU 0–3 各一份 Qwen3.5-9B，GPU 4–5 各一份 Qwen3.8-27B Judge，GPU 6–7 各一份当前生成器。配置位于 `configs/serving/baselines.yaml`。只有当前阶段的专用模型被加载；脚本只关闭本次自行启动的进程。

八张卡已分配给主服务，专用 PE 默认额外驻留在 GPU 0、1，与对应的 9B 模型共用显存；按物理 GPU 的请求锁串行执行，不能与同卡的框架调用并发。两份生成器与两份 27B Judge 保持独立。此布局需要显存容纳同卡两个模型，尚未在本次修改中实测；可通过预设的 `pe_gpus` 指向额外可用 GPU，或用 `existing` 接入已部署的专用服务。不会以 9B 模型冒充专用 baseline 权重。

权重与端点见 `configs/runtime/external_baselines.yaml`；默认权重位于 `../models/vlms/` 下。保留各方法原有提示、推理参数和生成轮数，不用通用 VLM 代替专用 PE 权重。

Boogu 使用仓库中已保存的官方英文编辑提示词，将输入图像与原始指令一起交给 Qwen3.5-9B，直接使用返回的改写文本进行一次生成。默认关闭 thinking，`temperature=0`、`max_tokens=2048`；参数位于上述配置的 `boogu-edit-prompt` 段。它复用四个框架 VLM 副本，不加载额外 Boogu 权重，也不需要 warm-up memory 或 MLP checkpoint。提示词来源与许可见 `src/harnessedit/baselines/prompts/NOTICE.md`。

若使用已经启动的服务，明确指定 `--services existing`。例如先在服务终端运行：

```bash
bash scripts/serve.sh --generator qwen_image2.1 --prompt-enhancer qwen-edit-pe
```

再在实验终端执行：

```bash
bash scripts/run_baselines.sh \
  --benchmark risebench --method qwenpei2i --services existing
```

三个专用模型默认共用服务端口，existing 模式应选择当前已加载的方法；若要同时使用多个现成服务，需要在外部基线配置中分别配置正确端点。

Boogu 复用普通服务时，两条命令分别在服务终端、实验终端执行：

```bash
bash scripts/serve.sh --generator flux
```

```bash
bash scripts/run_baselines.sh \
  --benchmark risebench --method boogu --generator flux --services existing
```

## 输出、恢复与报告

默认根目录为 `outputs/baselines/<时间标识>/`。可以指定可读名称：

```bash
bash scripts/run_baselines.sh --benchmark risebench --run-name rise_baselines
# 也可用 --output-dir /absolute/path/to/new-run 指定完整运行目录
```

目录内按 `<generator>/<benchmark>/<method>/` 保存完整原始记录；根 `manifest.json` 固定本次选择与实现身份，`studies/external/` 保存计划和汇总。

```bash
# 使用同一份已保存的定义恢复；无需重填 benchmark / method
bash scripts/run_baselines.sh --resume outputs/baselines/rise_baselines

# 只重建已有结果报告，不启动模型或 Judge
bash scripts/run_baselines.sh \
  --resume outputs/baselines/rise_baselines --report-only
```

相同样本使用一致输入、生成器配置和 seed。质量由独立 Qwen3.8-27B 执行对应 benchmark 的原生评分协议；缺失或失败记录不会当作完整实验。EditThinker 的内部编辑轮次计入方法成本，最终 Judge 独立记录。
