# Direct 与 EditThinker 评测

> 部署更新（2026-11-25）：下文四卡 / 六 VLM 的分配与共用 Judge 描述为历史记录。当前统一使用 4×Qwen3.5-9B、2×Qwen3.8-27B Judge、2×Generator，见[当前 README](../../README.md#启动服务)；定性服务传入八个 GPU，见[更新后的定性指南](QUALITATIVE_CASES.md)。

使用官方通用 [EditThinker-8B](https://huggingface.co/appletea2333/EditThinker-8B) 权重和 [官方推理流程](https://github.com/appletea233/EditThinker/tree/master/inference)。支持 RISEBench、KRISBench、ImgEdit Basic、GEdit-Bench EN，以及现有三个 Generator。**只跑 Direct 和 EditThinker，无须 Warm-up、Router checkpoint 或 Memory。**

## 1. 下载

在已有 `editrouter` 环境中执行；已处于 EditRouter 目录时可省略首行：

```bash
cd ./EditRouter
conda activate editrouter
hf download appletea2333/EditThinker-8B \
  --revision 1e873a56f3cba227d22d92584acfd07095c66959 \
  --local-dir ../models/vlms/EditThinker-8B
```

下载完整权重、Tokenizer、Processor 和聊天模板，约 17.5 GB。官方反馈提示词已随项目保存为 [editthinker.txt](src/editrouter/baselines/prompts/editthinker.txt)，启动实验时校验固定版本的哈希，无需 `curl` 或运行时联网。无需下载官方项目的数据、安装其 vLLM 环境或训练模型。当前环境中的 Transformers 与 SDPA 服务可加载此 Qwen3-VL 架构模型，不要求 FlashAttention。

目录：

```text
ThinkwIMG/
├── EditRouter/
├── models/
│   ├── vlms/
│   │   ├── EditThinker-8B/          # 完整官方权重
│   │   └── Qwen3.8-27B/            # Benchmark Judge，沿用现有权重
│   └── generators/
│       ├── Qwen-Image-2.1/
│       ├── FLUX.2-klein-9B/
│       └── BAGEL-7B-MoT/
└── edit_benchmarks/                # 沿用已准备好的四个 Benchmark
```

采用通用 `EditThinker-8B`，不使用另一个为 FLUX.1 专门训练的 checkpoint。Generator 的原有下载与环境说明见 [README.md](README.md)。

## 2. 启动八卡服务

终端一：

```bash
cd ./EditRouter
conda activate editrouter
export QWEN3_VL_MODEL_PATH="$PWD/../models/vlms/Qwen3.8-27B"
export EDITTHINKER_MODEL_PATH="$PWD/../models/vlms/EditThinker-8B"
export QWEN_IMAGE_EDIT_MODEL_PATH="$PWD/../models/generators/Qwen-Image-2.1"
bash scripts/serve.sh --groups auto --prompt-enhancer editthinker \
  --generator qwen_image_edit_local
```

八张空闲卡分配 **2 EditThinker-8B + 1 Generator + 5 Qwen3.8 Judge**，默认 GPU 0,1 / 2 / 3–7。EditThinker 占用现有 `prompt_enhancer` 服务池，端口 8079、8089；它是编辑过程中的反馈模型，最终 Benchmark Judge 仍为 Qwen3.8。自动跳过占用卡，缩减副本时至少需三张空闲卡。不带 `--prompt-enhancer` 的框架服务布局保持原设置。

需要指定卡号时，使用 `--pe-gpus 0,1 --generator-gpus 2 --vlm-gpus 3,4,5,6,7`。`--pe-gpus` 在这里指定 EditThinker，而不是 Qwen PE。所有进程由同一次 `serve.sh` 启停，日志为 `data/service_logs/{pe,generator,vlm}_<N>.log`。

多机共享项目目录时，两台机器必须分别设置 `EDITROUTER_SERVICE_MANIFEST`，并在同一机器的服务终端与实验终端使用相同的值；例如一台 `data/service_pool_qwen.json`，另一台 `data/service_pool_flux.json`。启动服务还可用 `--log-dir` 分开日志，避免覆盖。

## 3. 运行

终端二：

```bash
cd ./EditRouter
conda activate editrouter
bash scripts/run_editthinker.sh risebench krisbench imgedit geditbench \
  --generator qwen_image_edit_local
```

每个 Benchmark：**Direct → EditThinker → 聚合 → 可视化**。省略四个名称则默认全部运行；仅需 ImgEdit 时只传 `imgedit`。各自 YAML 的 `test_subset.fraction` / `count` 控制样本比例，沿用分层、打乱、固定清单及断点续跑。五个入口使用共享队列，完成一个样本立即领取下一个。

FLUX 在另一轮启动服务并评测：

```bash
cd ./EditRouter
bash scripts/serve.sh --groups auto --prompt-enhancer editthinker \
  --generator flux2_klein_9b
```

```bash
cd ./EditRouter
bash scripts/run_editthinker.sh risebench krisbench imgedit geditbench \
  --generator flux2_klein_9b
```

不要在同一台机器同时保留前一套服务。FLUX 权重路径读取 [generators.yaml](configs/generators.yaml) 的 `flux2_klein_9b.model_path`。BAGEL 可将 Generator 改为 `bagel_7b_mot`，启动时追加 `--generator-env bagel`；EditThinker 与 Judge 仍用 `editrouter` 环境。三个 Generator 沿用共同配置的画布、步数与 seed，不使用官方脚本中针对旧 Generator 的特定参数。

聚焦脚本固定两个方法，默认输出根目录 `data/editthinker`；可用 `--results-root data/editthinker_run2` 开新实验。通用入口的等价方法参数为 `--study external --methods editthinker`，会自动包含 Direct。使用相同结果根目录续跑时，已完成结果会复用，缺失项继续补跑。

## 4. 流程与参数

1. 用原始指令与原图生成首轮图片，与 Direct 的输入、生成参数一致。
2. 将**原图、上一轮结果图、原始指令、上一轮生成指令**交给 EditThinker-8B。
3. 按官方 `<think>`、`<score>`、`<answer>` 格式读取反馈。`semantic` 与 `quality` 均至少 8 分，或新指令与上一轮相同／为空时，保留当前图片并停止。
4. 需要改进时，用新指令和**原始图片**重新生成。默认最多 5 次生成，包含首轮，最多 4 次正常反馈；最后一轮不额外评分或择优挑图。
5. 最终图片仅交给 Qwen3.8 原生 Benchmark Judge，采用对应 Benchmark 指标；反馈分数不作为实验分数。

[external_baselines.yaml](configs/external_baselines.yaml) 的 `editthinker` 控制权重路径、提示词路径、轮数与反馈参数。采样采用 checkpoint 的 temperature=0.7、top_p=0.8、top_k=20，输出上限 4,096 Token。启用推理 KV cache，避免训练 checkpoint 中 `use_cache=false` 导致生成缓慢。

沿用官方首轮不改写、停止与重新生成语义；适配使用当前 Generator API、统一预处理、参数与 seed。格式／服务错误默认最多重试 3 次反馈（官方脚本为 10 次），不会自动重复 Generator 调用。错误保留记录，失败结果不会伪装为 Direct 成功。当前支持官方的单底图任务，不扩展为多图编辑。代码未调用测试集答案、外部 Judge 或 Harness Memory 来指导 EditThinker。

## 5. 结果

```text
data/editthinker/
├── runs/<benchmark>/<generator>/<method>/<identity>/
│   ├── manifest.json
│   ├── sample_results.jsonl
│   └── runs/seed-0/<sample>/
│       ├── editthinker.json        # 每轮生成输入、图片、反馈原文、分数、改写、耗时及端口
│       ├── turns/turn_1.png ...    # 实际生成的各轮图片
│       ├── generator_inputs/      # 真实 Generator 上传图片，重复输入复用快照
│       ├── final_image.png
│       ├── result.json            # 最终生成指令、输入图片、总调用数与耗时
│       ├── trace.jsonl            # 简要生成／反馈事件
│       ├── sample.json
│       └── judge.json             # 独立 Qwen3.8 Benchmark 评分
└── studies/external/
    ├── main_table.csv             # 各模型 × 四 Benchmark：质量、相对延迟
    └── <generator>/<benchmark>/
        ├── report/overall.csv
        └── figures/               # Overall 与质量—相对延迟，PNG / PDF
```

Direct 样本不含 `editthinker.json` 和 `turns/`。**相对延迟 = 方法平均有效编辑耗时 / 同一 Generator 与样本清单的 Direct 平均有效编辑耗时**；有效耗时包含所有 EditThinker 反馈与真实生成，扣除模型池和服务端的排队等待，排除最终 Benchmark Judge，Direct 为 1。Judge 等待生成结果不额外计时，Generator 正在生成的时间仍计入。`result.json` 的 `latency.method_seconds` 是扣除排队后的耗时，`queue_seconds` 单独保留，`clock` 为 `editing_active`。RISEBench 展示 Accuracy，其他三个展示原生 Overall，不按 EditThinker 自评分汇报。

已有 `editing_wall` 记录在保存了 `queue_seconds` 时可直接重新汇总，自动扣除等待，无需重新生成或评分；缺少队列记录时只复用质量，延迟留空。原始历史文件不会被改写。

断点续跑复用已有生成，已有有效 Judge 结果由 Judge 缓存复用。仅重做汇总与图：

```bash
cd ./EditRouter
bash scripts/run_editthinker.sh --generator qwen_image_edit_local --report-only
```

本次实现使用离线协议及 Fake Generator 测试校验；尚未下载权重或运行 GPU 模型评测。
