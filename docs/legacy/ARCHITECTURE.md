# EditRouter architecture

> 部署更新（2026-11-25）：下文四卡 / 六 VLM 的分配与共用 Judge 描述为历史记录。当前统一使用 4×Qwen3.5-9B、2×Qwen3.8-27B Judge、2×Generator，见[当前 README](../../README.md#启动服务)；定性服务传入八个 GPU，见[更新后的定性指南](QUALITATIVE_CASES.md)。

The framework has three lifecycles sharing the same editor runtime: single-request editing, independent practice collection, and benchmark evaluation. Supplementary studies orchestrate these lifecycles rather than implementing another editor.

## Request execution

`run.py` loads ordered input images and a user instruction, constructs the selected Generator and runtime, and writes inspectable artifacts.

1. **Profile** extracts task family, operation, image roles, atomic requirements and eight capability needs. Benchmark labels and private scoring facts do not enter the request.
2. **Router** builds feasible workflow recipes, computes input priors, retrieves compatible experience, applies observed relative-quality corrections and subtracts predicted incremental latency.
3. **Workflows** execute the selected recipe. **Primitives** produce target bindings, reasoning, constraints, evidence, skill guidance, structure conditions or verification.
4. **Input assembly** translates delivered artifacts and image roles into the fixed Generator's prompt and ordered images.
5. **Runtime/GeneratorNode** performs generation and records actual attempts, execution status and timing. Verification-based editing has an explicit second-generation contract.
6. **Artifacts** retain both selected and executed paths, final images, failures and native Judge feedback. Missing feedback is not fabricated as zero quality.

Backend adapters handle model/service calls; local service launchers handle GPU processes. Neither layer should choose the experimental method or update study state.

## Custom qualitative cases

`qualitative_services.py` owns four persistent single-GPU processes (Qwen Image, native PE-I2I, EditThinker, Qwen3.8), isolated service manifests and process cleanup. `qualitative.py` connects to this dedicated pool and executes exactly one selected method, reusing the native baselines or the analyzed fixed-workflow runtime. Fixed PE runs have no memory and no final Judge. Shared image loading lives in `inputs.py`; request-local progress notifications in `execution_progress.py` leave ordinary entrypoints unchanged when no callback is installed.

## Experience

The memory layer keeps concrete observed trajectories and evidence-linked principles. Retrieval uses task applicability and similarity; preference calibration uses comparable same-input executions. Distillation summarizes supplied observations with support references and counterexamples.

Train snapshots are validated against the frozen practice package. Online snapshots form immutable parent chains. Supplementary stage exports flatten those chains into standalone **deployment** packages, with asset hashes and a separate loading contract. A deployment package never masquerades as a published Train package.

## Practice and native benchmarks

The training package loads frozen Train/Dev tasks, collects legal workflow trials, scores them with the independent Harness Judge and distills initial memory. Dev evaluates frozen decisions without feedback writes.

The evaluation package owns common execution, native Judge invocation, sampling, resumable per-request results and batched feedback. Benchmark adapters define their native data and scoring protocols. The existing suite assembles framework, external, router and frozen-transfer comparisons.

Online requests share one snapshot per batch. Only after all requests in the batch have resolved can valid observations be committed for later requests. Probes are learning observations, not replacement outputs. Post-task learning is recorded separately from primary editing latency.

## Supplementary D/E studies

The new `evaluation/studies` layer owns scientific controls and study-level state:

- `options.py` expresses explicit runner overrides, avoiding temporary copies of runtime YAML files.
- `common.py` handles immutable identities, Warm-Online execution, complete stage exports, pinned timing references and serving topology.
- `progress.py` plans 20 D conditions or 8 E stages by default. It shows only overall group progress and current-benchmark progress, refreshes at most every ten seconds, and emits a status heartbeat after thirty seconds without an update. TTY status fits one line; redirected output uses ordinary lines. `progress.json` is informational and never replaces runner checkpoint validation.
- `selections.py` selects exactly the subset defined in each `configs/evaluation/<benchmark>.yaml`, preserving its fraction/count and seed. Study configs and smoke profiles do not override sampling.
- `services.py` owns only the model process groups launched by the study.
- `common.py` freezes existing measured routing timings and explicit preset estimates for missing stages. D/E execute no Train calibration trials and start Warm-Online from the published local M0.
- `tradeoff.py` runs only Warm-Online lambda sensitivity. Every Generator/benchmark/lambda condition initializes a separate stream from that Generator's M0; it never inherits another lambda or benchmark's final memory. Dev and Direct are not scheduled.
- `knowledge_adaptation.py` runs one ImgEdit → RISE → KRIS → GEdit sequence per Generator, carrying each exported stage snapshot into the next benchmark. There are no repeated seeds, Reset branches or audits.
- `report.py` reconstructs native main-output quality, editing seconds, memory growth and D's explicitly named lambda-reference latency ratio. E reads explicitly mapped historical Cold-Frozen/standalone Warm-Online results and checks compatibility before computing gains; it never schedules missing baselines or invokes a Judge.
- `diagnostics.py` provides session-specific detailed logs. Study mode writes per-sample, search, calibration and distillation diagnostics to a unique file; `--verbose` also prints them. Ordinary entrypoints keep their console behavior.

Two thin Shell entrypoints dispatch to the same Python CLI. They contain no duplicated experiment loops. D and E share job execution, snapshot validation, service management and report utilities.

`runtime_paths.py` isolates service artifacts by machine identity, readable run name and a unique startup session. Logs, service manifests and request locks never reuse another session's paths. GPU launch leases live in node-local `/tmp` instead of a shared checkout, so D and E can run concurrently on two servers with an NFS workspace. Experiment result roots and their writer locks remain separate. Log location and run labels do not change scientific experiment identity.

Supplementary services explicitly allocate six single-card VLM replicas and two single-card Generator replicas on eight A800s. Each condition permits twelve in-flight tasks, with request-scoped model leases. D conditions run sequentially for comparable latency; E stages run sequentially because of their memory dependencies. Request-level concurrency and each Online stream's batch feedback barrier remain explicit. Data pools are validated once per process and reused across conditions.

Both studies report absolute effective editing seconds. D optionally normalizes to its stated lambda reference; this is not Direct-relative Cost. Editing timing ends before final benchmark judging and subtracts client-side resource waits and reported server queues. Judge inference, Judge queue and post-task learning are recorded separately. Internal workflow verification remains an editing operation.

## Compatibility and cleanup boundaries

Legacy runs retain their seed behavior, latency scaling, strict Train validation and terminal-batch optimization. Schema 2 studies use one configured seed, fixed measured latency references and explicit terminal principle finalization. The revised defaults are `data/supplement/tradeoff_online` and `data/supplement/continual_online`. Older Frozen/Reset/multi-seed results remain separate and cannot be relabeled as the new protocol.

Cleanup is limited to the affected lifecycle: common overrides and job handling are shared, and Generator/Judge/workflow execution is reused. Baseline implementations, model adapters and unrelated historical utilities are not deleted just because the new studies do not invoke them. This avoids changing the meaning of previously collected results.

See [SUPPLEMENT_STUDIES.md](SUPPLEMENT_STUDIES.md) for commands, prerequisites, output structure and failure handling. This architecture documents implementation responsibilities; it does not imply that GPU experiments have been run.
