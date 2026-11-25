# 定性 Case：八卡常驻服务、六例批量比较与单方法运行

部署布局更新于 2026-11-25；本次只执行离线代码检查，不加载模型。日常单 case 推荐使用[当前 README](../../README.md)中的 `run_case.sh`，此页保留专用定性比较入口。生成器固定为 Qwen-Image-2.1；不带 case 参数时批量执行六例四方法比较，传入图片、prompt 和 method 时只执行一个方法。

## 1. 在服务终端加载八卡服务

在 harnessedit 目录、现有模型服务环境中执行：

```bash
conda activate editrouter
bash scripts/run_qualitative_service.sh --gpus 0,1,2,3,4,5,6,7
```

`--gpus` 接受八张不同的 GPU，按四份框架 VLM、两份 Judge、两份生成器的顺序分配：

| GPU | 模型 | 默认端口 |
| --- | --- | --- |
| 0–3 | Qwen3.5-9B，每卡一份 | 8011、8021、8031、8041 |
| 4–5 | Qwen3.8-27B Judge，每卡一份 | 8051、8061 |
| 6–7 | Qwen-Image-2.1，每卡一份 | 8008、8018 |
| 与 GPU 0 共卡 | Qwen PE-I2I 专用模型 | 8079 |
| 与 GPU 1 共卡 | EditThinker-8B 专用模型 | 8099 |

同卡请求串行执行，并须有足够显存驻留两个模型；没有在本次修改中实测显存。服务 Ready 后保留终端，另开终端执行 case；Ctrl+C 只关闭本次启动的服务。case 不额外调用最终 Judge，27B 服务仍按统一分配驻留。

启动前检查八张卡、权重目录和端口；显存已超过 1024 MiB 的卡会被拒绝。不会接管其他服务或下载模型。定性加载器与扩展实验共用本机 GPU 服务锁，避免重复分配；不同机器的锁和日志隔离。

### 权重位置

默认位置相对 harnessedit：

| 模型 | 默认目录 | 可选环境变量覆盖 |
| --- | --- | --- |
| Qwen Image | `../models/generators/Qwen-Image-2.1` | `QWEN_IMAGE_EDIT_MODEL_PATH` |
| Qwen PE-I2I | `../models/vlms/Qwen-Image-2.1-PE-I2I` | `QWEN_EDIT_PE_MODEL_PATH` |
| EditThinker | `../models/vlms/EditThinker-8B` | `EDITTHINKER_MODEL_PATH` |
| 框架 Qwen3.5-9B | `../models/vlms/Qwen3.5-9B` | `QWEN3_VL_MODEL_PATH` |
| Judge Qwen3.8-27B | `../models/vlms/Qwen3.8-27B` | `QWEN3_JUDGE_MODEL_PATH` |

需要覆盖时，先在服务终端设置实际目录，再执行加载脚本：

```bash
export QWEN_IMAGE_EDIT_MODEL_PATH=/absolute/path/Qwen-Image-2.1
export QWEN_EDIT_PE_MODEL_PATH=/absolute/path/Qwen-Image-2.1-PE-I2I
export EDITTHINKER_MODEL_PATH=/absolute/path/EditThinker-8B
export QWEN3_VL_MODEL_PATH=/absolute/path/Qwen3.5-9B
export QWEN3_JUDGE_MODEL_PATH=/absolute/path/Qwen3.8-27B
bash scripts/run_qualitative_service.sh --gpus 0,1,2,3,4,5,6,7
```

其余生成、改写与反馈参数沿用 `configs/runtime/generators.yaml`、`configs/runtime/default.yaml` 和 `configs/runtime/external_baselines.yaml`。修改模型身份或权重后应重新启动服务。

端口冲突时可单独指定：

```bash
bash scripts/run_qualitative_service.sh --gpus 0,1,2,3,4,5,6,7 \
  --generator-port 18008 --qwenpe-port 18079 \
  --editthinker-port 18099 --vlm-port 18011 --judge-port 18051
```

客户端自动读取当前机器定性服务清单，无需手动同步端口。所有模型在当前 Python 环境中运行，解释器可通过 `PYTHON_BIN` 指定。

## 2. 一键运行 cases 中的六个案例

服务终端显示 Ready 后，在另一个终端进入 harnessedit，执行：

```bash
conda activate editrouter
bash scripts/run_qualitative.sh
```

该命令等价于 `bash scripts/run_qualitative.sh --batch`。默认读取项目 `cases/README.txt`，不是让模型解析 README：代码按 `01` 至 `06` 六个标题提取图片、原始 prompt 和指定 workflow。README 中的 `photos/xxx.jpg` 在当前目录不存在时，自动查找 `cases/xxx.jpg`，无需调整现有图片位置。

只将“原始请求（所有方法一致）”与“用途”之间的文字作为 prompt，保留引号、价格符号、破折号和段落。用途、检查要点、预期效果、答案、保存证据等文字不会发送给模型。四种方法共享同一份原始 prompt，各方法内部的改写和辅助正常执行。输入图片统一规范化为 PNG 后冻结，四种方法读取完全相同的图像字节；不自动裁图，也不预先指定模型应输出的编辑结果。

### 六例的固定比较设置

| Case | 图片 | HarnessEdit 指定 workflow |
| --- | --- | --- |
| 01 | `01_reasoned_clock.jpg` | ReasonedPE |
| 02 | `02_constrained_occluded_sofa.jpg` | ConstrainedPE |
| 03 | `03_skill_interleaved_chair_shadows.jpg` | SkillGuidedPE |
| 04 | `04_hybrid_restaurant_menu.jpg` | HybridPE |
| 05 | `05_verify_parking_sign.jpg` | VerifyPE |
| 06 | `06_direct_red_pepper.jpg` | DirectPE |

每个 case 依次执行 **Direct → Qwen PE-I2I → EditThinker → HarnessEdit**，共 24 个方法任务。当前四卡配置只有一个图像生成器副本，批量入口采用顺序执行，模型全程常驻。所有任务的图像生成 seed 默认为 0；可统一通过 `--seed` 修改。

第 06 例的 HarnessEdit 使用完整框架中的固定 DirectPE，保留输入分析、固定流程编译和记录，与不经过框架分析的 Direct 基线分别运行、分别存图。单方法接口对应名称是 `harnessdirectpe`。

SkillGuidedPE 的实际技能、HybridPE 的实际互补原语由当前实现决定并留痕，README 中的候选建议不会额外注入模型指令。VerifyPE 和 EditThinker 的内部生成轮次保留，因此 **24 张最终图不等于总共只调用生成器 24 次**。固定 workflow 均不加载 warm-up 经验；没有最终 Judge、benchmark 评分或在线学习。

### 24 张最终图片的汇总目录

终端会打印本次批量目录与汇总图片目录，默认结构为：

```text
data/qualitative/batches/<unique-batch>/
  images/                            # 成功结束时恰好 24 张最终 PNG
    01_reasoned_clock__direct.png
    01_reasoned_clock__qwenpei2i.png
    01_reasoned_clock__editthinker.png
    01_reasoned_clock__harnessedit_ReasonedPE.png
    ...
    06_direct_red_pepper__harnessedit_DirectPE.png
  inputs/                            # 6 张统一输入图，不计入 24 张
  runs/<case>/<method>/<attempt>/     # 各方法完整记录和中间图
  manifest.json                      # 冻结的 prompt、workflow、seed、图像与实现身份
  state.json                         # 24 个任务的状态与历次尝试
  cases_README.txt                    # 本次采用的原始 README 副本
  summary.csv                        # 方法、执行流程、图片、耗时、调用数和错误
  README.md                          # 六例索引、prompt、图片和执行记录链接
```

`images/` 只复制各成功任务的 `final_image.png`。EditThinker 使用既有停止规则决定最终输出，VerifyPE 使用自身最终结果；不人工挑选中间图，不把输入图或失败占位图混入结果。每种方法的真实执行信息在 `runs/` 中保留。辅助原语有回退时，仍需根据 trace 判断其是否真正成功。

### 失败、恢复与可选参数

个别任务失败会打印英文错误并继续其余任务；批量结束返回非零退出码，README 和 CSV 记录缺失项。成功才返回 0，并检查汇总文件夹恰好包含指定的 24 张图片。Ctrl+C 会停止当前批次，保留记录，服务继续常驻。

按终端打印的批量目录恢复：

```bash
bash scripts/run_qualitative.sh \
  --resume /absolute/path/EditRouter/data/qualitative/batches/<unique-batch>
```

恢复时复用已有成功结果，只重跑失败或尚未完成的任务。每次重试写入新的 attempt 目录，之前的失败记录保留。程序也会恢复“方法结果已保存、但批量状态未及时写入”的成功任务，避免重复生成。

恢复要求原始 README、图片、seed 和相关实现及配置与冻结记录一致；修改了实验设置应新建批次。若首次用 `--seed 7`，恢复也需传 `--seed 7`。重启同样配置的常驻服务后仍可续跑，端点及设备位置不计入语义配置身份。

指定其他案例目录或输出根：

```bash
bash scripts/run_qualitative.sh --batch \
  --cases-dir /absolute/path/cases \
  --output-root /absolute/path/qualitative_outputs \
  --seed 0
```

新案例目录应保持当前 README 的六个编号段落和字段格式，图片名以对应的 `01_` 至 `06_` 开头。`--output-root` 下仍创建 `batches/<unique-batch>/`。批量参数不能与单例的 `--image`、`--prompt`、`--method`、`--case-name` 混用。

## 3. 单独输入图片、prompt 和方法

```bash
conda activate editrouter
bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png \
  --prompt '根据图中给出的规则修改目标，其他内容保持不变。' \
  --method reasonpe
```

只需替换 `--method` 就可比较其他方法：

```bash
bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png --prompt '把汽车改成红色，保持其他内容不变。' \
  --method direct

bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png --prompt '把汽车改成红色，保持其他内容不变。' \
  --method qwenpei2i

bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png --prompt '把汽车改成红色，保持其他内容不变。' \
  --method editthinker

bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png --prompt '只把指定人物的上衣改成蓝色，保持其他人物不变。' \
  --method groundedpe
```

每条命令只运行指定方法，不自动补跑其他对照，不依赖 benchmark YAML、数据集目录或 warm-up 数据。

### 可用方法

| `--method` | 行为 |
| --- | --- |
| `direct` | 原图和原始指令直接生成一次，不调用框架分析或改写模型 |
| `qwenpei2i` | 专用 PE-I2I 改写指令，再生成一次 |
| `editthinker` | 原有反馈与编辑循环，最多五次生成，含首次 Direct |
| `reasonpe` | 固定 ReasonedPE |
| `groundedpe` | 固定 GroundedPE |
| `constrainedpe` | 固定 ConstrainedPE |
| `evidencepe` | 固定 EvidencePE，需要真实检索接口 |
| `structurepe` | 固定 StructurePE，需要配置可用的结构后端及渲染依赖 |
| `skillguidedpe` | 固定 SkillGuidedPE，使用技能文档 |
| `verifype` | 固定 VerifyPE，保留内部验证和两次生成 |
| `hybridpe` | 固定 HybridPE，按当前规则编译互补辅助计划 |
| `harnessdirectpe` | 框架内固定 DirectPE，保留输入分析，与 Direct 基线区分 |

兼容 `ReasonedPE`、`qwen-edit-pe` 等直接别名；`--input-image` 是 `--image` 的别名，`--instruction` 是 `--prompt` 的别名。为兼容旧命令，`directpe` 仍是 Direct 基线的别名；框架内的 DirectPE 请明确使用 `harnessdirectpe`。输入为单张图片；原始图像只做统一 PNG 规范化，哈希保存在输入记录中。

固定 PE 条件为 **fixed workflow / no memory**：保留输入分析和辅助原语，不加载 M0，不读写案例/原则，不训练、不蒸馏、不执行在线更新，也不采集路由计时。不会因为指定一个 PE 方法而改成自动选路。

固定 EvidencePE 不会修复失效的搜索接口。辅助未执行成功但回退生成有图像时，必须结合 `trace.jsonl` 和原语产物判断；生成成功不意味着证据或结构成功。

### 长 prompt 与输出标签

```bash
bash scripts/run_qualitative.sh \
  --image /absolute/path/input.png \
  --prompt-file /absolute/path/prompt.txt \
  --method structurepe \
  --case-name layout_example \
  --seed 0
```

直接 prompt 与 prompt 文件二选一。`--case-name` 仅使用字母、数字、点、下划线和连字符，并以字母或数字开头。

图片、prompt 文件和显式输出根的相对路径按调用命令时的工作目录解析。脚本不会把相对路径错误地改为相对项目根。

## 4. 单方法输出与执行记录

默认输出为：

```text
data/qualitative/<case-name>/<method>/<unique-run>/
  input.png
  input.json
  manifest.json
  final_image.png
  result.json
  trace.jsonl
  run.log
  summary.json
  summary.md
  ...改写、逐轮反馈或辅助原语产物
```

`summary.md` 显示原始指令、请求/执行方法、生成次数、有效编辑耗时及最终图。Qwen PE-I2I 的实际改写见 `rewrite.json`；EditThinker 的反馈、停止原因与中间结果见 `editthinker.json` 和 `turns/`；固定 PE 的详细分析和生成输入见 `details.json`、`trace.jsonl`、`generator_inputs/` 及原语目录。

每次执行生成新目录，不覆盖旧图、不从 EditThinker 多轮输出中人工挑选最佳图。失败返回非零退出码，保留已有输入、日志和失败记录；服务保持运行。

模型生成 seed 默认为 0，通过 `--seed` 修改。PE-I2I 自身的官方改写 seed 仍为 42；EditThinker 沿用其既有采样参数。不同方法没有共享“改写后的 prompt”，只共享原始任务及图像生成配置。

默认不调用外部最终 Judge，不产生 benchmark 分数；EditThinker 内部反馈与 VerifyPE 内部验证照常执行。`summary.json` 的 editing_seconds 排除模型队列与服务加载，保留方法自身的改写、辅助、内部验证和生成。

## 5. 英文进度与服务日志

批量模式在单方法阶段信息外增加总进度，例如：

```text
[Batch] 6 cases × 4 methods = 24 jobs | output: .../batches/<unique-batch>
[Batch 4/24] Case 01/06 | HarnessEdit / ReasonedPE
[Stage] HarnessEdit / ReasonedPE: analyzing input
[Stage] ReasonedPE: running Reason
[Overall] 4/24 jobs processed | 4/24 final images collected
...
[Batch] completed: 24/24 final images
[Images] .../batches/<unique-batch>/images
[Summary] .../batches/<unique-batch>/README.md
```

`jobs processed` 表示已处理的方法任务数，包括失败项；`final images collected` 才是成功汇总的图片数。恢复时以 `[Resume]` 提示复用成功结果。

单方法模式和批量中的各子任务继续显示具体阶段：

```text
[Case] layout_example | method=reasonpe | generator=Qwen-Image-2.1 | seed=0
[Services] Checking the models required by this method
[Stage] HarnessEdit / ReasonedPE: analyzing input
[Stage] HarnessEdit / ReasonedPE: compiling fixed workflow (no memory)
[Stage] ReasonedPE: running Reason
[Stage] ReasonedPE: running AssembleInput
[Stage] ReasonedPE: generating image 1/1
[Done] Final image: .../final_image.png
[Output] Summary: .../summary.md
```

长阶段每 30 秒输出一次等待提示，该提示耗时不是模型 Cost。完整诊断进入本次 `run.log`。EditThinker 会显示当前生成轮次及反馈阶段。

服务启动时打印日志目录，每个模型独立保存日志与 PID：

```text
outputs/services/qualitative/<machine>/<session>/
  vlm_0.log ... vlm_3.log
  judge_4.log ... judge_5.log
  generator_6.log ... generator_7.log
  prompt_enhancer_8.log
  prompt_enhancer_9.log
  pool.json
```

本机活动指针为 `outputs/services/qualitative/<machine>/active.json`。服务未 Ready 时不发布可用指针。需要显式绑定会话时，给运行脚本添加 `--service-manifest /absolute/path/pool.json`。定性入口不会受终端残留的 D/E 服务组和端点环境变量影响。
