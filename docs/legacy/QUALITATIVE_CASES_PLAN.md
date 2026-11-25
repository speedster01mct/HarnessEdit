# 定性 Case：四卡服务、六例批量比较与单方法命令行方案

> 部署更新（2026-11-25）：下文四卡 / 六 VLM 的分配与共用 Judge 描述为历史记录。当前统一使用 4×Qwen3.5-9B、2×Qwen3.8-27B Judge、2×Generator，见[当前 README](../../README.md#启动服务)；定性服务传入八个 GPU，见[更新后的定性指南](QUALITATIVE_CASES.md)。

状态：两个入口与核心代码已编写，仅静态审阅，未运行脚本、测试或模型。本文保留设计背景；当前可用接口与准确输出见 [QUALITATIVE_CASES.md](QUALITATIVE_CASES.md)。Python 实现通过模块入口调用，无需额外的薄 Python 脚本。

2026-11-23 更新：不带 case 参数执行 `bash scripts/run_qualitative.sh` 时，默认读取 `cases/README.txt`，运行六例 × 四方法，将 24 张最终图片汇总到 `data/qualitative/batches/<unique-batch>/images/`。使用 `--resume <batch目录>` 可补跑失败或未完成项。原有图片、prompt、method 的单方法接口保留。本文的单方法参数表只描述单例模式。

## 1. 最终接口

分为两个独立脚本：`run_qualitative_service.sh` 一次性加载四个模型并保持常驻；`run_qualitative.sh` 连接这些服务执行自定义 case。**服务启动与 case 执行分开**，运行 case 不重新加载模型，不在结束时关闭服务。

单例模式只执行 `--method` 指定的一种方法，只需输入图片路径、prompt 和方法名；固定流程直接作为方法名，不再额外传 `--workflow`。批量模式从 README 读取六组输入和指定 workflow，各跑 Direct、Qwen PE-I2I、EditThinker 和 HarnessEdit。

```bash
# 第一步：服务终端，四张卡各加载一个模型，保持进程运行。
bash scripts/run_qualitative_service.sh --gpus 0,1,2,3

# 第二步：另一个终端，指定图片、prompt 和一种方法。
bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png \
  --prompt '只把戴墨镜的人的白色上衣改成蓝色，其他人物、背景和构图保持不变。' \
  --method groundedpe
```

以上两个脚本已编写。后续只改图片、prompt 或 method 即可继续运行，不必重启四个模型；实际执行仍由用户在服务器上完成。

服务脚本在终端 A 前台保持运行，四个模型加载完成后显示 Ready；实验命令在终端 B 执行，可以反复调用。实验结束或失败都不会卸载模型。需要释放显存时，由用户在终端 A 按 Ctrl+C，服务脚本清理本次启动的四个服务。无需为每个实验增加自动启停分支。

## 2. 四卡模型加载

`--gpus` 按下表顺序解释，必须提供四张不同的 GPU。也可以指定其他四张卡，例如 `--gpus 4,5,6,7`。

| 默认 GPU | 模型 | 用途 | 建议本机端口 |
| --- | --- | --- | ---: |
| 0 | Qwen-Image-2.1 | 所有方法共享的图像编辑生成器 | 8008 |
| 1 | Qwen-Image-2.1-PE-I2I | `qwenpei2i` 的专用改写模型 | 8079 |
| 2 | EditThinker-8B | `editthinker` 的专用反馈模型 | 8099 |
| 3 | Qwen3.8-27B | HarnessEdit 的任务分析、推理、定位等辅助操作 | 8011 |

四个模型各一份、各占一张卡；不建立六 VLM 池，不加载两个图像生成器副本，不将模型拆到多卡。四个模型保持驻留。某方法只请求它需要的服务，例如 Direct 只请求 GPU 0 上的生成器。

权重继续沿用项目现有配置，不复制整套推理参数：

| 模型 | 当前默认权重位置 | 可用环境变量 |
| --- | --- | --- |
| Qwen-Image-2.1 | `../models/generators/Qwen-Image-2.1` | `QWEN_IMAGE_EDIT_MODEL_PATH` |
| Qwen PE-I2I | `../models/vlms/Qwen-Image-2.1-PE-I2I` | `QWEN_EDIT_PE_MODEL_PATH` |
| EditThinker-8B | `../models/vlms/EditThinker-8B` | `EDITTHINKER_MODEL_PATH` |
| Qwen3.8-27B | `../models/vlms/Qwen3.8-27B` | `QWEN3_VL_MODEL_PATH` |

位置相对 EditRouter；不自动下载权重。PE-I2I 和 EditThinker 使用各自的专用模型，不用通用 Qwen3.8 替代。

启动脚本复用现有图像服务和 `serve_prompt_enhancer.py`，将两种专用模型分别绑定到一个实际存在的 URL。目前外部基线配置中两者默认 URL 重叠，需要在定性会话的运行配置内分别覆盖，不能继续请求未启动的第二个副本。

模型健康检查通过后保存定性服务清单。默认读取本机定性服务的活动指针，不借用 D/E 的服务清单；日志按机器和启动会话隔离。启动脚本退出时只清理自己启动的四个进程，不关闭其他运行。端口被占用则明确报错，不接管现成 D/E 服务。

## 3. 方法名直接对应执行方式

| `--method` | 实际实现 | 必需模型 |
| --- | --- | --- |
| `direct` | 原图和原始 prompt 直接编辑，一次生成 | Qwen Image |
| `qwenpei2i` | 专用 PE-I2I 改写，再用原图生成 | Qwen PE-I2I + Qwen Image |
| `editthinker` | 初次 Direct，随后专用反馈和有限多轮编辑 | EditThinker + Qwen Image |
| `reasonpe` | HarnessEdit 固定 `ReasonedPE` | Qwen3.8 + Qwen Image |
| `groundedpe` | HarnessEdit 固定 `GroundedPE` | Qwen3.8 + Qwen Image |
| `constrainedpe` | HarnessEdit 固定 `ConstrainedPE` | Qwen3.8 + Qwen Image |
| `evidencepe` | HarnessEdit 固定 `EvidencePE` | Qwen3.8 + Qwen Image + 检索接口 |
| `structurepe` | HarnessEdit 固定 `StructurePE` | Qwen3.8 + Qwen Image + 当前结构引导/渲染后端 |
| `skillguidedpe` | HarnessEdit 固定 `SkillGuidedPE` | Qwen3.8 + Qwen Image + 匹配技能 |
| `verifype` | HarnessEdit 固定 `VerifyPE`，保留内部验证和两次生成 | Qwen3.8 + Qwen Image |
| `hybridpe` | HarnessEdit 固定 `HybridPE`，沿用已有互补原语规则 | Qwen3.8 + Qwen Image，视计划使用其他后端 |
| `harnessdirectpe` | HarnessEdit 固定 `DirectPE`，保留框架分析 | Qwen3.8 + Qwen Image |

`reasonpe` 是用户接口名称，内部明确映射到现有 `ReasonedPE`；不新建一个近似实现。`qwenpei2i` 映射到现有 `qwen-edit-pe`，不能映射到通用 Prompt 对照 `qwen-edit-prompt`。可兼容官方流程名称及少量直接别名，但规范化后只保留一套分发逻辑。

`direct` 始终是真正直连生成器的基线，不先经过完整 HarnessEdit 的分析和路由。

## 4. 使用示例

同一张图片可通过四次命令得到四种方法输出：

```bash
bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png \
  --prompt '根据图中给出的规则，修改指定对象，其他内容保持不变。' \
  --method direct

bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png \
  --prompt '根据图中给出的规则，修改指定对象，其他内容保持不变。' \
  --method qwenpei2i

bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png \
  --prompt '根据图中给出的规则，修改指定对象，其他内容保持不变。' \
  --method editthinker

bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png \
  --prompt '根据图中给出的规则，修改指定对象，其他内容保持不变。' \
  --method reasonpe
```

以上单例命令不会补跑其他方法。需要其他固定流程时直接替换 method，例如 `--method evidencepe`。不带单例参数则进入六例四方法批量模式；也可显式加 `--batch`，无需增加 `--methods` 或 `--workflow` 两套接口。

长 prompt 可从文件读取：

```bash
bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png \
  --prompt-file /absolute/path/prompt.txt \
  --method structurepe
```

## 5. 运行参数

| 参数 | 行为 |
| --- | --- |
| `--image` | 必填，单张输入图片路径；可兼容 `--input-image` 别名 |
| `--prompt` | 原始编辑指令；可兼容现有 `--instruction` 别名 |
| `--prompt-file` | UTF-8 prompt 文件，与直接输入二选一 |
| `--method` | 必填，选择一种方法；未知方法明确报错并列出可选项 |
| `--seed` | 可选，图像生成 seed，默认 0 |
| `--case-name` | 可选输出标签，省略则自动生成 |
| `--output-root` | 可选，默认 `data/qualitative` |
| `--service-manifest` | 可选，覆盖默认发现的本机定性服务清单 |

常规使用只需 image、prompt、method 三个参数。不再提供 `--services auto/existing`，因为服务由独立加载脚本管理。执行入口不修改全局 YAML，不停止服务。

图片和输出相对路径按用户调用命令时的工作目录解析；prompt 通过结构化参数传递，不使用 `eval`。

## 6. 固定流程无需 memory

HarnessEdit 的各个 PE 方法采用 `fixed workflow / no memory`：

1. 使用 Qwen3.8 分析图片和指令。
2. 根据 method 映射确定指定 workflow，不自动改选。
3. 编译该流程当前的原语计划。
4. 执行辅助原语、组装输入并调用 Qwen-Image-2.1。
5. 保存输出与执行记录，不写入经验。

显式将 memory snapshot 置空，关闭案例和原则读取、在线更新及计时观察写入。不要求 M0、warm-up 数据、Train trials、rubric 编译或完整路由计时表。现有手动指定流程分支已经跳过经验 context，无需新增 memory 指导逻辑。

EvidencePE 仍需真实检索，StructurePE 仍需真实引导；如果执行中辅助不可用，保留原始失败和回退状态，不能把回退生成称作成功取得证据或结构。HybridPE 使用当前编译规则，记录实际原语。

## 7. 基线行为与评估

Qwen PE-I2I 沿用官方 Thinking/JSON 输入包装和原有推理参数，解析最终 `rewritten_prompt` 后生成一次；保留 `rewrite.json`。其专用改写 seed=42 与图像生成 seed 分开记录。

EditThinker 沿用当前实现，最多五次生成，包括首次 Direct；保留每轮图像、反馈和停止原因。反馈满意、没有新 prompt、prompt 不变或达到上限时按现有规则停止，不人工挑选最佳轮次。

默认没有外部最终 Judge，也不产生 benchmark 分数。EditThinker 的内部反馈和 VerifyPE 的内部验证属于方法必要步骤，保留执行。

不同方法共享输入规范化规则及图像生成配置。方法耗时保留 PE 改写、内部辅助和生成，排除排队、服务加载及文件整理；不把服务启动时间计入 Cost。

## 8. 输出和英文进度

每次调用只创建本方法的新运行目录，不覆盖已有结果：

```text
data/qualitative/<case-name>/<method>/<unique-run>/
  input.png
  input.json
  final_image.png
  result.json
  trace.jsonl
  run.log
  summary.md
  ...rewrite.json、editthinker.json 或原语中间产物
```

终端直接打印最终图像和记录的位置。单例输出保持上述结构；批量模式另有 `images/`、冻结输入、24 个任务状态、CSV 和六例索引，详细结构见使用说明。不会为凑齐图片生成占位结果。

```text
[Case] method=reasonpe | generator=Qwen-Image-2.1 | seed=0
[Services] Checking Qwen3.8 and Qwen Image
[HarnessEdit / ReasonedPE] Analyzing input
[HarnessEdit / ReasonedPE] Running Reason
[HarnessEdit / ReasonedPE] Assembling generator input
[Generate] Running Qwen-Image-2.1
[Done] Final image: .../final_image.png
```

Direct、PE-I2I、EditThinker 各显示自己的步骤，EditThinker 显示当前生成轮次与反馈阶段。长请求使用节流心跳，详细内容保存在本次日志。失败时返回非零状态并保留产物。

## 9. 最小代码修改清单

| 文件 | 修改内容 |
| --- | --- |
| 新增 `scripts/run_qualitative_service.sh` | 加载四个独立单卡服务并保持常驻，检查端口与健康状态，保存会话清单和日志；退出时清理自己的服务 |
| 新增 `scripts/run_qualitative.sh` | 薄包装，传递 image、prompt、method 等参数 |
| 新增 `src/editrouter/qualitative_services.py` | 四卡服务计划、启动、健康检查、会话清单与进程清理；通过模块入口调用 |
| 新增 `src/editrouter/qualitative.py` | 命令行模块入口、方法映射、只检查当前方法所需服务、执行和汇总 |
| 新增 `src/editrouter/inputs.py`、`execution_progress.py` | 统一图片请求构建与可选阶段回调 |
| 必要的服务辅助 | 复用进程和 GPU 锁；在定性清单内登记两个不同专用模型 |
| 现有 Direct、PE-I2I、EditThinker、runtime | 复用核心实现，仅按需增加进度回调、请求构建和端点注入接口 |
| 使用说明 | 四卡加载命令、方法表与输出位置 |

不改 D/E、benchmark 抽样/评分、训练或路由效用公式，不扩展通用多任务调度器。实施时仍遵循既有要求：只编写代码和必要用例，不主动运行模型、实验或测试。
