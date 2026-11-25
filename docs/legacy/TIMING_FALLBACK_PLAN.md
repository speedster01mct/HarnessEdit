# D / E 计时参考失败时使用预估值：代码修改方案

状态：历史设计方案。最终实现已取消 D/E 的 Train 校准入口；以 SUPPLEMENT_STUDIES.md 第 8 节及当前代码为准。下文可选自动校准的设计不再适用。代码和测试均未运行。

## 1. 修改目标

将 D、E 的“计时参考必须全部实测成功”改为“实测优先，缺失阶段使用显式预估值”。缺少 SearchEvidence、ConstructStructure 等阶段的成功计时，不再阻断正式实验。

两个脚本默认读取已有兼容实测表后直接补齐缺项，不再启动额外 Train 校准。需要补测时仍可显式开启自动校准；补测结束或采集失败后，剩余缺项使用预估值。

实验设置继续沿用现有方案：D 为两个生成器、两个 benchmark、五个 λ 的 Warm-Online 敏感性实验；E 为两个生成器分别在四个 benchmark 上连续 Warm-Online。数据集 YAML 的抽样比例、单 seed、各模型本地 M0、8 卡服务布局和日志隔离方式不变。

## 2. 先区分两种时间

| 时间 | 用途 | 本次修改后的来源 |
|---|---|---|
| 路由计时参考 | 选路前估计各工作流的延迟惩罚，影响 λ 对选路的作用 | 优先兼容实测，缺项使用固定预估 |
| 正式实验编辑耗时 | D 的 Quality–Latency 曲线、E 的耗时统计 | 仍使用实际编辑记录 |

预估只解决第一行的问题。正式结果中的 `seconds` 不用预估值替代，仍扣除客户端/服务端模型排队时间，排除最终 benchmark Judge、Probe、蒸馏、模型加载和批末等待；工作流内部 Verify 仍计入编辑耗时。

HTTP 400 等失败若实际发生在正式编辑期间，其已经消耗的编辑时间仍按现有口径记录。不能因为路由参考使用预估，就抹去执行中的真实失败和重试耗时。

## 3. 当前代码为什么会停，以及改动入口

当前 `src/editrouter/evaluation/studies/common.py::timing_reference()` 要求以下九项都有成功实测记录：

```text
Direct, GroundTarget, Reason, Constrain, SearchEvidence,
ConstructStructure, AssembleInput, Verify, GenerateImage
```

`router/latency.py::missing_stages()` 检查每项是否有正数 `count` 和 `total`。缺项时调用 `studies/calibration.py::fill()`，仍不完整就抛出 ValueError。

这次 SearchEvidence 实际耗时约 20.60 秒，但检索请求返回 HTTP 400，阶段为 unavailable，因此没有进入成功实测表。新方案保留这个原始状态，另行补一个预估参考，不把失败轨迹修改为成功。

主要修改集中在现有的计时参考解析、路由读取和报告代码中，不新增一套实验调度框架。

## 4. 预估值如何确定

### 4.1 取值优先级

每个阶段按以下规则确定路由参考：

1. 已冻结的当前实验参考：校验哈希及有效值后原样复用。
2. 尚未冻结时，读取 `timing.references` 指定的参考；未指定则读取当前实现、生成器和服务布局匹配的本地实测表。
3. 如果开启自动校准，仅对缺项执行有限补测，合并新取得的成功实测记录。
4. 剩余缺项使用配置中的阶段预估覆盖值；未覆盖则使用下表中的默认工程预估。
5. 冻结最终参考及来源信息，正式 benchmark 期间不再更新。

显式指定的参考文件不存在、JSON 损坏或冻结哈希不一致仍报错。这些属于配置或结果完整性问题，不属于“计时采集失败”。

### 4.2 建议的初始默认值

以下均为待采用的工程预估参数，不是 A800 测量结果，也不是从论文表格反推的秒数。已有成功实测时始终使用实测，不会被下表覆盖。

| 阶段 | 初始预估秒数 | 说明 |
|---|---:|---|
| GroundTarget | 5 | 缺少该阶段实测时的辅助 VLM 调用预算 |
| Reason | 5 | 同上 |
| Constrain | 5 | 同上 |
| SearchEvidence | 20 | 固定检索预算；不是把本次失败的 20.60 秒认定为成功检索耗时 |
| ConstructStructure | 10 | 结构规划与引导生成的总预算 |
| AssembleInput | 2 | 输入组装预算 |
| Verify | 5 | 内部验证预算 |
| Direct：Qwen Image | 20 | 仅在 Direct 实测也缺失时使用的生成器专属预估 |
| GenerateImage：Qwen Image | 20 | 仅在该阶段实测缺失时使用 |
| Direct：FLUX | 5 | 仅在 Direct 实测也缺失时使用的生成器专属预估 |
| GenerateImage：FLUX | 5 | 仅在该阶段实测缺失时使用 |

Direct 与 GenerateImage 的预估必须按生成器分别设置。不能用 Qwen 的生成耗时作为 FLUX 的缺省生成耗时。若已有同一生成器兼容的 GenerateImage 成功实测、仅缺 Direct，可用该值作为 Direct 的推导预估，并标注 `derived_from_generate_image`；反向同理。它们的含义并不完全相同，因此推导记录仍属于预估。

所有预估必须为有限正数，禁止零秒、负数、NaN、无穷大或布尔值。

## 5. YAML 配置方案

两个 study 配置采用同样的策略。默认值只在代码中定义一次，YAML 只写策略与需要覆盖的值，避免维护两套默认表。

以下配置为拟新增接口，当前版本尚未实现：

```yaml
timing:
  references: {}
  auto_calibrate: false
  max_trials_per_workflow: 1
  fallback:
    enabled: true
    stage_seconds:
      SearchEvidence: 20.0
      ConstructStructure: 10.0
    generator_seconds:
      qwen_image_edit_local: 20.0
      flux2_klein_9b: 5.0
```

`generator_seconds` 是 Direct 和 GenerateImage 同时缺少可用参考时的生成器专属兜底。阶段专属的明确覆盖值优先于生成器通用预算，但不能覆盖已有成功实测。

- 默认：`auto_calibrate: false`、`fallback.enabled: true`。读取旧实测并补预估，直接进入实验，不创建新的 Train 校准任务。
- 希望顺便补测：将 `auto_calibrate` 设为 true。每个工作流默认最多一个输入，采集后仍缺失则补预估；这个选项仍会实际执行相应编辑工作流。
- 恢复严格实测：将 `fallback.enabled` 设为 false。缺失成功实测时沿用明确报错的行为。

无需新增命令行开关。现有两个 bash 入口在配置修改完成后直接获得新行为。

## 6. 参考文件与路由读取的实现

### 6.1 预估和实测分别存储

`calibration/<generator>/reference.json` 保留冻结封装和 SHA 校验，内部参考增加独立的 `estimated_stages`，例如：

```json
{
  "reference": {
    "stages": {
      "GenerateImage": {"total": 56.4, "count": 3},
      "Direct": {"total": 60.0, "count": 3}
    },
    "estimated_stages": {
      "SearchEvidence": {
        "seconds": 20.0,
        "source": "preset",
        "reason": "missing successful measured timing"
      }
    }
  },
  "reference_kind": "mixed",
  "estimated_stage_names": ["SearchEvidence"],
  "sha256": "<完整 reference 的哈希>"
}
```

上例只展示部分阶段，其余所需阶段也必须完整解析。`reference_kind` 取 measured、mixed 或 estimated，分别表示全部实测、混合参考、全部预估。值应根据阶段实际来源计算，不由用户手填。

不为预估伪造 `count: 1` 或 `total`；不向全局 `data/latency` 的成功实测表写入预估。这样后续重新收集的实测不会与预估混为一谈。

### 6.2 统一读取函数

在 `src/editrouter/router/latency.py` 增加一个阶段秒数解析函数：优先读取有效实测均值 `total/count`，其次读取有效的 `estimated_stages[stage].seconds`，同时返回来源。

保留现有 `missing_stages()` 的“缺少成功实测”含义，供校准判断是否仍值得补测；另加一个小型检查函数判断“实测或预估是否已经覆盖全部必需阶段”。不能直接把原函数改成永远通过。

`LatencyModel.incremental()` 使用统一解析函数，并保持当前增量延迟、Direct 归一化及 λ 惩罚公式。返回信息增加：

```text
latency_reference_kind
estimated_stages
latency_reference_complete
```

`latency_calibrated` 仍表示当前候选成本所用时间是否全部有实测依据；使用预估时设为 false，但参考完整时仍正常计算延迟惩罚。不能因为它是 false 就把 λ 惩罚置零。

已有 `estimated_incremental_seconds`、`estimated_latency_ratio` 和 `latency_reference_seconds` 保留，保证路由结果易于比较。

### 6.3 错误处理范围

启用 fallback 后，辅助计时采集失败、超时、返回 unavailable/no-op 或没有覆盖全部阶段，记录原因后补预估。校准异常只在采集边界处理，不能用一个包住整个脚本的 `except Exception: continue` 掩盖所有问题。

正式编辑阶段继续真实执行选中的工作流。SearchEvidence 的 HTTP 400 不会因为有了 20 秒预估而被修复；原有检索失败和回退路径照常记录，评估真实输出。预估也不替代失败的图像、不补造 Judge 分数、不将生成失败的正式样本标为有效。

## 7. D、E 的一致性与恢复执行

D 在同一生成器的所有 benchmark 和 λ 下固定使用一份参考；E 在同一生成器的四个阶段中也固定使用一份参考。正式测试期间不根据测试耗时改写路由参考，避免 λ 或阶段之间换标尺。

两台机器分别冻结本机兼容实测与相同预估策略。相同预估参数不意味着两台机器的实测秒数必然相同。报告保存参考哈希，便于核对各自使用的实际参考。

已有完整冻结参考继续原样复用，不因更新默认值而自动重写。若旧结果根只有准备/校准记录，没有正式 benchmark 任务，允许归档旧启动清单后使用新策略重新准备；需调整 `pin_study_manifest()`，允许此时改变 timing fallback 配置，同时保留抽样、M0、λ 等其他科学配置检查。

已有正式任务时，不静默替换冻结参考或混合不同版本结果。此时需要新的结果根；旧图像、日志与结果文件均保留。

现有完整实测参考中没有 `estimated_stages`，读取时视为空字典，保持兼容。

## 8. 终端输出与报告

将 D/E 当前的“准备实测计时参考”改为“准备路由计时参考”。每个生成器只输出一次来源摘要，例如：

```text
[D] Qwen Image：计时参考已固定，实测 8 项，预估 1 项（SearchEvidence=20.0s）
[D] 进入实验 1/20：Qwen Image / RISE / λ=0
```

详细错误保留在 study.log 和 calibration_report.json；不会逐样本反复输出同一预估警告。`auto_calibrate: false` 时也生成参考准备报告，说明哪些阶段来自已有实测、哪些来自预估，而不是沿用旧报告的 failed 状态冒充本次准备失败。

`tradeoff.csv`、`continual_scores.csv` 和 `REPORT.md` 增加或展示：

```text
timing_reference_kind
estimated_stages
timing_reference_sha256
```

`seconds` 继续表示实测编辑耗时，不改名为估计值。报告文字说明：“路由延迟先验含显式预估项；图中编辑耗时来自实际执行记录。”

E 的历史结果比较也检查计时参考来源与哈希。若历史运行没有相应信息，保留描述性分数，明确计时先验不可核对，不将其自动视为完全相同的路由条件。

## 9. 按文件划分的修改清单

| 文件 | 计划修改 |
|---|---|
| `src/editrouter/router/latency.py` | 增加实测/预估统一解析；保留实测缺项检查；增量延迟附带来源信息 |
| `src/editrouter/evaluation/studies/calibration.py` | 集中定义默认预估及构造逻辑；保留原始失败诊断；不写入成功实测表 |
| `src/editrouter/evaluation/studies/common.py` | 修改 timing_reference 的补齐、冻结和恢复逻辑；增加 YAML 参数校验与仅准备阶段的归档兼容 |
| `src/editrouter/evaluation/studies/tradeoff.py` | 调整准备阶段文案，保持所有 λ 共用固定参考 |
| `src/editrouter/evaluation/studies/knowledge_adaptation.py` | 调整准备阶段文案，保持四阶段共用固定参考 |
| `src/editrouter/evaluation/studies/report.py` | 输出参考来源及哈希；增强历史比较条件；实测 seconds 计算保持原口径 |
| `configs/studies/tradeoff.yaml` | 默认关闭额外校准、启用缺项预估 |
| `configs/studies/knowledge_adaptation.yaml` | 与 D 使用同一策略 |
| `SUPPLEMENT_STUDIES.md`、`ARCHITECTURE.md` | 更新计时来源、失败处理、恢复执行说明 |
| `tests/test_supplement_studies.py`、`tests/test_latency_accuracy.py` | 编写针对缺项预估和来源区分的测试，不在本阶段执行 |

不需要修改 bash 入口、服务启动框架或正式 benchmark 的耗时计算模块。

## 10. 验收条件

1. 仅缺 SearchEvidence 时，以 20 秒预估完成参考冻结；即使历史诊断含 HTTP 400，也不再因计时缺项阻断。
2. 默认配置不调用 Train 校准、rubric compiler 或最终 Judge 来准备计时参考。
3. 可用实测始终优先，已有阶段均值不变；预估不进入成功实测累计表。
4. 同一生成器的各 λ 或持续阶段参考哈希相同；正式运行期间不更新参考。
5. 使用预估时 λ 惩罚仍生效；λ=0 时惩罚为零。
6. 真实编辑耗时和排队/Judge 排除逻辑不因预估改变；正式样本失败仍如实报告。
7. 关闭 fallback 后恢复严格缺项报错；旧版完整实测参考可读取。
8. 无效预估配置、损坏文件和冻结哈希不一致仍明确报错。
9. 终端仅给出一次清晰摘要，报告能区分实测参考和含预估项的参考。

完成上述修改后，一键运行命令仍为：

```bash
bash scripts/run_tradeoff.sh --run-name D --service-root data/service_runs
bash scripts/run_knowledge_adaptation.sh --run-name E --service-root data/service_runs
```

以上命令本轮未运行。
