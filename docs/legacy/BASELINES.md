# 外部图像编辑 Baseline

本文说明单次改写 PE 对照。**Direct + EditThinker** 的官方 8B 下载、反馈循环和专用运行脚本见 [EDITTHINKER.md](EDITTHINKER.md)。

当前默认运行 **Direct + 官方完整 Qwen-Image-2.1-PE-I2I**。后者使用专用 9B 权重、对应的官方 System Prompt 和 Thinking 推理；Judge 使用 Qwen3.8，不用 Qwen3.8 代替 PE。两项共用 Generator、测试清单和 Benchmark Judge，无须 Warm-up 或 Memory。

每个样本：**原图与原始指令 → PE 改写 → 原图与改写指令 → 一次 Generator 编辑 → Qwen3.8 原生 Benchmark Judge**。不经过框架路由、Verify 或额外再编辑。

## 权重与参数

```text
ThinkwIMG/
├── EditRouter/
├── models/
│   ├── vlms/
│   │   ├── Qwen3.8-27B/
│   │   └── Qwen-Image-2.1-PE-I2I/
│   │       ├── config.json
│   │       ├── system_prompt.txt
│   │       └── ...                 # 完整官方权重、Tokenizer、Processor
│   └── generators/
│       ├── Qwen-Image-2.1/
│       ├── FLUX.2-klein-9B/
│       └── BAGEL-7B-MoT/
└── edit_benchmarks/
```

下载官方 PE；脚本本身不会自动下载模型：

```bash
cd ./EditRouter
hf download Qwen/Qwen-Image-2.1-PE-I2I \
  --revision 72927bc08afc99b7888ceb7d7d51a12db3700bbd \
  --local-dir ../models/vlms/Qwen-Image-2.1-PE-I2I
```

[external_baselines.yaml](configs/external_baselines.yaml) 固定官方编辑默认值：Thinking 开启，输出上限 24,000 Token，temperature=1.0、top_p=0.95、top_k=20、PE seed=42。每张输入图按比例缩至最多 1,048,576 像素，仅影响 PE 分析；Generator 接收原图。保留图片原始顺序，使用官方输入包装，从最终 JSON 提取 `rewritten_prompt`，不把思考内容送入 Generator。启动时核对权重目录的 `system_prompt.txt` 与固定的官方 Prompt。

`wh_ratio`、`ratio_follow` 保存在记录中。为保持 Generator 对照一致，画布、生成 seed 和其他推理参数仍使用共同的 [generators.yaml](configs/generators.yaml)，不根据这些建议改变尺寸。原文、来源、哈希及许可证见 [prompts/NOTICE.md](src/editrouter/baselines/prompts/NOTICE.md)。

## 八卡启动

八张空闲 A800 默认分配 **2 PE + 1 Generator + 5 Qwen3.8 Judge**：PE=0,1、Generator=2、Judge=3–7。自动跳过占用卡；少于八张空闲卡时保留一个 Generator，并缩减 PE/Judge，至少需要三张空闲卡。

终端 1：

```bash
cd ./EditRouter
export QWEN3_VL_MODEL_PATH="$PWD/../models/vlms/Qwen3.8-27B"
export QWEN_EDIT_PE_MODEL_PATH="$PWD/../models/vlms/Qwen-Image-2.1-PE-I2I"
export QWEN_IMAGE_EDIT_MODEL_PATH="$PWD/../models/generators/Qwen-Image-2.1"
bash scripts/serve.sh --groups auto --prompt-enhancer qwen-edit-pe \
  --generator qwen_image_edit_local
```

已在 EditRouter 时可省略 `cd ./EditRouter`。PE 与 Qwen3.8 使用 `editrouter` 环境；无需另建 PE 环境。BAGEL 的 Generator 可单独使用 `--generator-env bagel`。

手动安排 GPU 时同时提供三个列表：

```bash
cd ./EditRouter
bash scripts/serve.sh --prompt-enhancer qwen-edit-pe \
  --pe-gpus 0,1 --generator-gpus 2 --vlm-gpus 3,4,5,6,7 \
  --generator qwen_image_edit_local
```

五个任务入口各自完成后立即领取下一样本。PE 从两个空闲副本中分配，随后共享一个 Generator 队列，生成后由该入口的 Qwen3.8 评分。PE 不与 Judge 混用。三个池统一记录在 `data/service_pool.json`，日志为 `data/service_logs/{pe,generator,vlm}_<N>.log`，Ctrl+C 清理本次启动的全部服务。多机共享目录时，分别设置自己的 `EDITROUTER_SERVICE_MANIFEST` 和 `--log-dir`。

官方 Thinking 可能输出较长内容，增加 Judge 副本不会缩短单次 PE 推理；该布局可通过三个 GPU 列表调整。不带 `--prompt-enhancer` 时，原框架启动仍默认 6 VLM + 2 Generator。

## 运行四个 Benchmark

终端 2：

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench krisbench imgedit geditbench \
  --study external --generator qwen_image_edit_local
```

每个 Benchmark 执行 **Direct → Qwen-Image-2.1-PE-I2I → 聚合 → 可视化**。比例由各 Benchmark YAML 的 `test_subset` 决定。`--study external` 始终先运行 Direct；`--methods` 选择需要比较的外部方法，不会移除 Direct。

例如，比较 Direct 与 Boogu：

```bash
cd ./EditRouter
bash scripts/run_benchmarks.sh risebench krisbench imgedit geditbench \
  --study external \
  --generator qwen_image_edit_local \
  --methods boogu-edit-prompt \
  --results-root data/exp_boogu
```

顺序为每个 Benchmark 的 **Direct → Boogu → 聚合 → 可视化**。相同结果目录、配置和测试清单下，续跑会复用已经完成的结果；此前仅跑了 Boogu 时，直接重复该命令即可补充 Direct 并更新对比报告。

改用 FLUX 或 BAGEL 时，先停止服务，将启动及评测命令中的 Generator 分别改成 `flux2_klein_9b` 或 `bagel_7b_mot`；BAGEL 启动追加 `--generator-env bagel`。无需同时加载三个 Generator，PE 权重不变。

`--study main` 将框架七项与当前外部方法合并；框架项仍需 MLP checkpoint 和 Warm-up Memory，本阶段只运行 `external` 即可。方法列表位于 [experiments.yaml](configs/experiments.yaml) 的 `external.methods`。

## 输出

```text
data/experiments/
├── runs/<benchmark>/<generator>/<method>/<identity>/
│   ├── manifest.json
│   ├── sample_results.jsonl
│   └── runs/seed-0/<sample>/
│       ├── rewrite.json             # 原指令、PE 原答/最终 Prompt、参数、Token、耗时、实际端口
│       ├── result.json              # 实际 Generator Prompt、图片顺序、最终输出
│       ├── trace.jsonl
│       ├── generator_inputs/
│       ├── final_image.png
│       ├── sample.json
│       └── judge.json
└── studies/external/
    ├── main_table.csv               # Generator × 方法，四 Benchmark 的质量与相对延迟
    └── <generator>/<benchmark>/
        ├── report/overall.csv
        └── figures/                 # Overall 与质量—延迟图
```

**RelativeLatency = 方法平均有效编辑耗时 / 相同 Generator、测试清单的 Direct 平均有效耗时**。包括 PE 和真实生成，扣除模型池与服务端排队等待，排除 Judge。`latency.method_seconds` 为有效耗时，`queue_seconds` 为单独保留的等待时间。RISEBench 主指标为 Accuracy，其余使用原生 Overall；无效评分按现有规则剔除并显示有效样本量。失败改写保留错误和原始输出，不用 Direct 替代。已有结果可用原评测脚本的 `judge --experiment` 补评，无须重新生成。

## 其他已实现对照

以下方法保留，可用 `--methods` 显式选择，当前不默认运行：

| ID | 方法 | 改写模型 |
|---|---|---|
| `qwen-edit-prompt` | 官方 Qwen 编辑 System Prompt 迁移对照 | 当前 Worker 的 Qwen3.8 |
| `boogu-edit-prompt` | Boogu 官方英文编辑 Prompt | 当前 Worker 的 Qwen3.8 |
| `hunyuan-promptenhancer-edit` | 官方 Hunyuan 编辑 Prompt 与专用权重 | PromptEnhancer-Img2img-Edit 32B |

Hunyuan 权重默认 `../models/vlms/PromptEnhancer-Img2img-Edit`，须另留 GPU，并单独运行 `bash scripts/serve_prompt_enhancer.sh --method hunyuan-promptenhancer-edit --visible-devices GPU编号`。不能与当前 Qwen PE 共用默认端口；改端口须同步修改 YAML 的 `base_urls`。ATR 尚未接入。

官方参考：[PE-I2I 模型卡](https://huggingface.co/Qwen/Qwen-Image-2.1-PE-I2I)、[公共 PE 输入与解析](https://github.com/QwenLM/Qwen-Image-2.1/blob/main/prompt_rewrite/pe_core.py)、[Transformers 推理](https://github.com/QwenLM/Qwen-Image-2.1/blob/main/prompt_rewrite/run_transformers.py)。
