# D / E：Warm-Online 补充实验运行说明

> 部署更新（2026-11-25）：下文四卡 / 六 VLM 的分配与共用 Judge 描述为历史记录。当前统一使用 4×Qwen3.5-9B、2×Qwen3.8-27B Judge、2×Generator，见[当前 README](../../README.md#启动服务)；定性服务传入八个 GPU，见[更新后的定性指南](QUALITATIVE_CASES.md)。

当前实现使用 **schema_version: 2**。本版已编写代码与回归用例，仅静态审阅，未执行脚本、测试或模型实验。

| 脚本 | 新增执行内容 | 默认规模 |
|---|---|---:|
| `scripts/run_tradeoff.sh` | Qwen、FLUX × RISE、GEdit × 五个 λ，全部 Warm-Online | 20 组 |
| `scripts/run_knowledge_adaptation.sh` | Qwen、FLUX 各跑一次 ImgEdit → RISE → KRIS → GEdit，持续 Warm-Online | 8 个阶段 |

D 不再执行 Dev、Direct 或 Warm-Frozen。E 不再执行 Reset、重复 seed 或冻结审计。已有 Cold-Frozen、单库 Warm-Online 仅用于只读对照，不重跑。

## 1. 两台服务器的启动命令

机器 A：

```bash
conda activate editrouter
cd /home1/mct/ThinkwIMG/EditRouter
export QWEN3_VL_MODEL_PATH="/home1/mct/ThinkwIMG/models/vlms/Qwen3.8-27B"
bash scripts/run_tradeoff.sh --run-name D --service-root data/service_runs
```

机器 B：

```bash
conda activate editrouter
cd /home1/mct/ThinkwIMG/EditRouter
export QWEN3_VL_MODEL_PATH="/home1/mct/ThinkwIMG/models/vlms/Qwen3.8-27B"
bash scripts/run_knowledge_adaptation.sh --run-name E --service-root data/service_runs
```

新默认结果根：

```text
data/supplement/tradeoff_online/
data/supplement/continual_online/
```

本版模式与旧 Frozen/Reset/多 seed 结果不同，应使用新目录，不要用 `--results-root` 指回旧协议目录。脚本不会覆盖旧 manifest 来伪造兼容。

自动模式依次启动 Qwen 和 FLUX 的服务、校验健康状态、完成实验及关闭本次启动的服务。需要现成权重、benchmark 数据包，以及 Qwen/FLUX 各自发布的有效 M0；缺失时预检报错，不下载权重、不自动重做整个 warm-up。

## 2. 模型加载与 GPU 布局

| GPU | Qwen 阶段 | FLUX 阶段 |
|---|---|---|
| 0–5 | 每卡一份 Qwen3.8-27B，共 6 份 | 每卡一份 Qwen3.8-27B，共 6 份 |
| 6–7 | 每卡一份 Qwen-Image-2.1，共 2 份 | 每卡一份 FLUX.2-klein-9B，共 2 份 |

两份生成器是独立单卡副本。VLM 负责分析、辅助、Judge 和经验蒸馏；单组实验最多 12 个在途请求，共享六份 VLM 与两份生成器。等待 Generator 的请求不占住 VLM 的整任务租约。

权重默认位置相对 EditRouter：

| 模型 | 默认位置 | 修改入口 |
|---|---|---|
| Qwen3.8-27B | `../models/vlms/Qwen3.8-27B` | `QWEN3_VL_MODEL_PATH` |
| Qwen-Image-2.1 | `../models/generators/Qwen-Image-2.1` | `configs/generators.yaml` 的 `qwen_image_edit_local.model_path` |
| FLUX.2-klein-9B | `../models/generators/FLUX.2-klein-9B` | 同文件的 `flux2_klein_9b.model_path` |

模型均使用当前环境；主解释器可用 `PYTHON_BIN` 指定。GPU 配置来自两个 study YAML 的 `services.vlm_gpus` 和 `generator_gpus`，须保持六加二且不重叠。

若只准备好了 Qwen 的 M0，可先选择单模型并使用独立结果根：

```bash
bash scripts/run_tradeoff.sh --generators qwen_image_edit_local \
  --results-root data/supplement/tradeoff_online_qwen
bash scripts/run_knowledge_adaptation.sh --generators qwen_image_edit_local \
  --results-root data/supplement/continual_online_qwen
```

## 3. 样本比例与 seed

抽样的唯一来源为各库 `configs/evaluation/<benchmark>.yaml` 的 `test_subset`：

| 数据集 | 当前 fraction |
|---|---:|
| ImgEdit | 0.05 |
| RISE | 0.10 |
| KRIS | 0.03 |
| GEdit | 0.06 |

fraction/count、抽样 seed 和原生抽样逻辑直接沿用，不额外切分、不跨库排除已选样本，也不由 study 配置放大到全量。修改比例后应使用新结果根。启动时打印每库实际选中数量，以原生抽样结果为准。

研究配置中的 `seed: 0` 只固定一次运行的请求顺序与生成状态，**不扫描 seed，不增加重复**。它与原 YAML 用于选样的 seed 职责不同。

## 4. D：只运行独立 Warm-Online λ 条件

配置：`configs/studies/tradeoff.yaml`。

五个有效 λ：`0、0.01125、0.0225、0.045、0.09`。对每个模型、每个库、每个 λ，都从该模型原始 M0 开始一个独立的在线目录。每批结束后更新案例和原则，阶段末完成最后一批更新并导出完整终态。

不同 λ 不传递经验；D 的不同 benchmark 之间也不传递经验。各条件共用相同样本、顺序、生成 seed、反馈批大小、Probe 规则、服务布局和实测计时参考。D 测量的是 λ 对整个在线系统的敏感性，后续经验可能因选路不同而分化。

```bash
# 保留原 YAML 比例，只缩小 λ 网格或模型范围。
bash scripts/run_tradeoff.sh --lambdas 0 0.0225 0.09
bash scripts/run_tradeoff.sh --generators flux2_klein_9b \
  --results-root data/supplement/tradeoff_online_flux
```

主表 `report/tradeoff.csv` 提供原生质量、有效编辑秒数，以及 `relative_latency_to_lambda_ref`。后者的默认分母是同模型同库 `λ=0.0225` 的平均秒数；自定义网格没有参考点时留空，不插值。

主图 `tradeoff.pdf/png` 使用有效编辑秒数作横轴，质量作纵轴。没有新增 Direct，不把相对 λ 的耗时叫作 Direct-relative Cost，也不对测试结果自动选参后追加实验。

## 5. E：每个模型只有一条四库连续经验链

配置：`configs/studies/knowledge_adaptation.yaml`。

```text
Qwen M0 → ImgEdit → M1 → RISE → M2 → KRIS → M3 → GEdit → M4
FLUX M0 → ImgEdit → M1 → RISE → M2 → KRIS → M3 → GEdit → M4
```

各阶段处理该库全部 YAML 选中样本，始终使用 Warm-Online。后一个库加载前一个库导出的完整经验，不重置回 M0。两模型各自使用本身的经验。

每批 12 个请求使用同一个批前快照，主输出及 Judge 反馈完成后才更新经验。非末批最多执行一次 Probe；其结果用于学习，不替换主输出。阶段末刷新原则并导出独立快照后，才将阶段计为完成、进入下一库。

默认只新增 8 个阶段、8 份终态快照。更新的是案例和经验原则，不训练生成器权重。

### 关联已有单库结果

在 E 配置的 `historical_results` 中填入已有**单个实验目录**，该目录应包含 manifest、逐样本记录与 Judge：

```yaml
historical_results:
  qwen_image_edit_local:
    risebench:
      cold-frozen: /path/to/existing/qwen/rise/cold-frozen
      warm-online: /path/to/existing/qwen/rise/standalone-warm-online
  flux2_klein_9b:
    risebench:
      cold-frozen: /path/to/existing/flux/rise/cold-frozen
      warm-online: /path/to/existing/flux/rise/standalone-warm-online
```

其他库同样配置。路径不进入执行队列，缺失也不触发模型或 Judge。报告会核对模型、数据及输入哈希、执行身份、Judge、有效 λ、顺序/生成 seed 等；单库 Warm-Online 另核对 M0、批大小和 Probe 规则。

`continual_vs_standalone.csv` 中：

- `gain_over_standalone_online` 是跨库持续在线质量减已有单库在线质量。
- `gain_over_cold_frozen` 是相对已有 Cold-Frozen 的总质量差值，不等同于纯跨库收益。
- `compatible` 才计算差值并绘制对应对照；`not-configured`、`unavailable`、`incompatible` 留空差值，并在 reason 字段说明。
- 能读取但不兼容的旧质量只作描述性记录。旧结果缺少有效 λ 或执行身份时不猜测、不补零、不修改旧 manifest。

默认映射为空，因此本次新实验可以先独立完成。之后可在配置副本中补映射，再只重建报告：

```bash
bash scripts/run_knowledge_adaptation.sh --report-only \
  --settings configs/studies/knowledge_adaptation_with_history.yaml \
  --results-root data/supplement/continual_online
```

只读重建不会启动服务或重新评分；报告的历史来源另存为 `historical_sources.json`。不同库原生分数不直接求总均值，不计算跨 seed 标准差、冻结 FWT 或遗忘。

## 6. Terminal 默认只显示一条主进度

原命令默认启用，无需额外参数。以下数字仅示意格式：

```text
[D] 总进度 2/20组 | Qwen | RISE | λ=0.0225 | 当前 24/120 (20%) | 更新经验
[E] 总进度 1/8阶段 | Qwen | RISE | 当前 24/120 (20%) | 编辑与评分
```

- **总进度**：已经完整结束的组/阶段。模型或 λ 过滤、Smoke 后按实际计划重算。
- **当前**：本库已返回请求数/本库选中数量，不累加其他模型、其他 λ 的样本。失败数仅在非零时显示。
- **当前状态**：准备请求、编辑与评分、在线探索、更新经验、导出经验。
- 图像和评分已完成但经验未提交时，会显示“更新经验”，不提前把阶段计满。

TTY 中同一行刷新，窄终端会缩短显示以避免换行堆积；重定向输出用普通文本行。运行中最多每 10 秒刷新一次，30 秒没有更新才输出状态心跳。模型切换、整组完成、错误和最终完成单独输出。底层心跳不等于模型健康检查。

默认隐藏全局 `jobs/valid_samples`、seed、worker、sample ID、attempt 与蒸馏 chunk；完整细节保存至：

```text
<结果根>/logs/<启动时间-PID-随机ID>/study.log
```

需要诊断时添加 `--verbose`，可同时查看详细终端输出。日志每次启动独立创建，恢复不覆盖之前文件。

`<结果根>/progress.json` 只作状态展示，包含单组有效数、失败数和当前活动样本等。实际断点仍依靠实验 manifest、样本结果、在线批次检查点。重读缓存按 sample ID 去重；进度文件不决定跳过执行。

## 7. 耗时口径

```text
seconds = 编辑结束前耗时 − 客户端模型池排队 − 服务端模型排队
```

最终 benchmark Judge 在编辑计时结束后执行，其推理与队列独立记录。Probe、经验蒸馏、批末等待、服务加载均不加到主编辑秒数；VerifyPE 内部验证与必要的再次生成仍属于编辑过程。

D 的归一化分母是明确标注的 λ 参考点；E 报告绝对编辑秒数。两个新入口均不额外生成 Direct。详细日志时间戳及总体墙钟不等于编辑 Cost。

## 8. 路由计时参考：不执行 Train trials

D、E 直接加载各自生成器已有的 warm-up memory，进入 Warm-Online。启动时只读取已有兼容实测耗时，缺项使用明确标注的固定预估，不再执行 Train 校准，不创建新的 `train_trials`。旧目录是历史产物，无需删除。

默认预估：GroundTarget、Reason、Constrain、Verify 各 5 秒，SearchEvidence 20 秒，ConstructStructure 10 秒，AssembleInput 2 秒；Direct 和 GenerateImage 的缺省值分别为 Qwen 20 秒、FLUX 5 秒。这些是可调整的工程预算，不是 A800 实测结果。已有成功实测始终优先。

```yaml
timing:
  references: {}
  fallback:
    enabled: true
    stage_seconds: {SearchEvidence: 20.0, ConstructStructure: 10.0}
    generator_seconds: {qwen_image_edit_local: 20.0, flux2_klein_9b: 5.0}
```

预估单独写入 `reference.json` 的 `estimated_stages`，不会混入成功实测累计表。参考仍保存在 `calibration` 目录，这是为兼容旧产物保留的目录名，不代表会运行校准。关闭 fallback 后缺项会报错。旧配置中的 `auto_calibrate: true` 应移除。

同一生成器在所有 λ 或持续阶段中使用同一份冻结参考。预估仅参与选路的延迟惩罚；正式结果 `seconds` 仍是实测编辑时间，排除最终 Judge、排队及任务后学习时间。报告记录 `timing_reference_kind`、`estimated_stages` 和 `timing_reference_sha256`。

检索 HTTP 400 不再阻断计时准备，但真实编辑期间的检索失败仍保留原始错误并遵循工作流回退逻辑。预估不代表检索服务已经恢复。

终端使用英文，显示整体完成组数或阶段数、当前模型、benchmark、λ、样本进度和当前操作。TTY 原位刷新，重定向时节流输出，详细样本信息写入 study.log。示例：

```text
[D] Overall 3/20 groups | Qwen | RISE | λ=0.0225 | Samples 48/120 (40%) | Editing and judging
[E] Overall 2/8 stages | Qwen | KRIS | Samples 12/60 (20%) | Updating memory
```

更新代码不会影响旧 Python 进程，应停止旧进程后重启。若只有旧准备或校准记录、没有正式任务，脚本归档旧启动清单后使用新策略；已有正式任务的目录不混用不同代码版本，应通过 `--results-root` 使用新目录。

## 9. 服务日志隔离及手动加载

服务日志和清单继续按机器、运行名和唯一启动会话隔离：

```text
data/service_runs/<机器身份>/D/<会话>/<generator>/
data/service_runs/<机器身份>/E/<会话>/<generator>/
```

每会话有 `launcher.log`、`logs/vlm_<i>.log`、`logs/generator_<i>.log`、`pool.json` 和 `topology.json`。本进程的 `EDITROUTER_SERVICE_MANIFEST` 指向自己的 pool；本机 GPU 锁在 `/tmp`，两台共享 NFS 的机器不争用一个项目锁。

若手动加载，在终端 1：

```bash
export EDITROUTER_SERVICE_MANIFEST="$PWD/data/manual_qwen_pool.json"
bash scripts/serve.sh --generator qwen_image_edit_local \
  --vlm-gpus 0,1,2,3,4,5 --generator-gpus 6,7 --log-dir data/manual_qwen_logs
```

终端 2 同样设置该环境变量，再运行：

```bash
bash scripts/run_tradeoff.sh --services existing --generators qwen_image_edit_local \
  --results-root data/supplement/manual_tradeoff_online_qwen
```

FLUX 对应换 Generator ID、独立 pool 和日志。Existing 模式一次只连接一个 Generator，不负责停止外部服务。自动模式无需手动执行这一步。

## 10. 结果、恢复与预检

主要报告：

| D | E |
|---|---|
| `report/tradeoff.csv` | `report/continual_scores.csv` |
| `report/tradeoff.pdf/png` | `report/continual_vs_standalone.csv` |
| `report/routing.csv`、`learning_cost.csv`、`memory_growth.csv` | `report/continual_comparison.pdf/png`，以及相同诊断表 |

每组原始图像、Judge、trace 和在线更新在 `runs/`；`exported_memory/` 中保存独立终态包。`plan.json` 记录运行和导出状态，只有导出成功才标记 completed；报告核对预期实验组、评分和导出资产后才认为完整。

同版本、相同科学配置下重跑原命令可恢复。更改 M0、λ、样本、在线规则或代码实现身份时须使用新结果根；不静默混用结果。

`--dry-run` 只读数据、显示计划及预检问题，不启动模型或写结果。`--report-only` 只读已有实验并写报告，不启动模型。`--profile smoke` 只减少 D 的 λ 点或 E 的库数，仍遵循各库 YAML 比例，使用独立 smoke 输出根。旧的 `--phase`、`--part`、Dev 和多 seed 配置已移除。

## 11. 单独 collect + distill 与失败蒸馏恢复

先按第 9 节启动 Qwen 服务并让两个终端使用同一个 pool，再执行：

```bash
bash scripts/run_warmup.sh --generator qwen_image_edit_local --collect && \
bash scripts/run_warmup.sh --generator qwen_image_edit_local --distill-only
```

collect 不自动接 Dev；distill-only 只使用历史 Train 轨迹调用 VLM，不重新生成图像或调用 Judge。默认复用兼容缓存。需要全新 collect 时，在配置副本中使用未使用过的 seed，并在两条命令都传入相同 `--settings`；没有虚构的 `--fresh` 参数。

若蒸馏报 `rules require existing supplied trajectory references`，说明某条规则缺少有效支持 ID，或引用了当前批次没有提供的轨迹。当前实现提供显式可用 ID 清单和具体字段错误，并支持从失败目录恢复：

```bash
bash scripts/run_warmup.sh --generator qwen_image_edit_local --distill-only \
  --dataset-root /home/ma-user/work/dataset/mct_dataset_bj4/edit_benchmarks/warm_up \
  --resume-distill /home/ma-user/work/dataset/mct_dataset_bj4/edit_benchmarks/warm_up/memory/qwen_image_edit_local/distilled/2018a417d8d05c92d4a2bd46
```

沿用原来的 `--settings`、`--source-history`（若之前传入）及服务环境。保留失败目录的 `request.json`、`trajectories.jsonl`、`distillation.jsonl`。匹配且重验通过的调用复用，其余继续蒸馏；旧目录只读，新目录记录来源。

`--resume-distill` 与 `--reuse-extract`、`--reuse-knowledge` 互斥；不完整提取不能用只支持完整提取的 `--reuse-extract` 替代恢复。
