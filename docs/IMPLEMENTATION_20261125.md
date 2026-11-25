# 论文审计方案的代码落实：HarnessEdit 0.2

日期：2026-11-25。对应 [原审计方案](METHOD_AUDIT_AND_OPTIMIZATION_PLAN_20261125.md)。本记录说明新实现；原审计 JSON 仍描述修改前的代码。

## 运行链与职责

```text
TaskProfiler → 可行候选与依赖 → Case 数值校准 → 候选效用比较
                                             ↓
                      竞争中的 Hybrid：一次短指导/受限编排
                                             ↓
                         校验实际 recipe → 重估一次 → 最终数值选择
                                             ↓
             选定原语 → AssembleInput → 固定编辑器 → 主输出
                                             ↓
                    原有批次屏障 → 追加 Case / 增量更新 Principle
```

基础运行、主实验、消融、扩展仍使用之前隔离的入口。没有新增策略库、编辑模型或持续后台 Planner。DirectPE 的原指令契约、普通路径一次编辑、VerifyPE 两次编辑及原生 benchmark Judge 保持各自协议。

## 已实现

| 方案项 | 新实现与位置 |
|---|---|
| S1 / S3 | `router/candidate_policy.py` 区分复杂二维组织与普通位置/计数；`profile/calibration.py` 复用同一判据。`requirements.structure_blocked_goals` 检查缺失事实、未解决/冲突的推断及依赖传播。未解决目标不进入草图；全部目标被阻断时，自动路由排除 standalone StructurePE，Hybrid 仍可先解决依赖。 |
| S2 | 默认 `layout_v1`：`primitives/sketch/layout.py` 将归一坐标的受限节点编译为稀疏 SVG。只有目标范围、文字、路径、层级和可选语义颜色；拒绝未知目标、越界/非有限坐标、整幅背景板、额外文字与任意代码。真实实例计数和可检验关系继续验证。 |
| S2 / E1 | `AssembleInput` 明确源图负责外观、光照、材质、透视和遮挡；参考图只负责目标几何。最终提示检查也保护这一边界。未向后端添加不支持的控制参数，也不把草图贴到最终输出。诊断 overlay 改为保留原标记颜色，不再统一染成洋红。 |
| H1 | `WorkflowPlan` 统一承载 recipe、调用、目标和模型阶段。Hybrid 可包含 2–3 个互补核心；仅在数值初选为 Hybrid 时复用一次指导调用提出 recipe。支持、顺序、依赖、重复和数量边界由 Python 校验；失败保留确定性骨架。实际 recipe 再进入一次数值选择，不再补第二次指导调用。 |
| M1 / E2 | 仅有 Case / Principle。Case 比较仍由 `preference_table` 处理；Principle 的用途统一为 execution，包括合法 Hybrid 编排。`router/proposal.py` 先检索数值证据，再为选中方法生成紧凑上下文；不会在 principles-only 中恢复 Case 修正。 |
| E2 | 发布快照以只读 JSON 容器共享；父链、资产和合并验证结果有限缓存，逐请求复核所有依赖文件状态，变化时重新校验哈希。`MemorySnapshot.retrieval_view` 复用分组及规则元数据；逐请求匹配字段独立，不污染共享快照。更新通过 deepcopy 草稿进行。 |
| M2 | Probe 继续遵守原预算，增加 anchor 支持覆盖诊断，优先补充可用的 selected/anchor 对照；主输出不被 Probe 替代。 |
| E1 / E3 | 精简四个长模板；原语只投影需要的分析字段。明确、单图、无额外推断/证据/技能的 Constrain 可以本地组装。普通 `edit` 的额外 Outcome Judge 改为 `--evaluate`；benchmark Judge、内部 Verify 不受此开关影响。 |
| E1 / E2 | 请求内复用图像编码，结束即释放；不缩减编辑器输入像素，不跨方法缓存分析结果。静态技能文档按文件版本缓存，未共享可变 backend 实例。 |
| C1 | `router/latency.py` 按实际计划的模型阶段估价，计入条件指导，排除确定性 Constrain 的模型成本。缺少参考采用明确标记的秒数估算；`missing_policy: error` 可要求完整参考。指导的实测时间和排队另存，可进入后续阶段校准。 |
| P1 | 四个 benchmark 默认 `routing_cost_scale: 1.0`，新普通 Full 的有效 λ 为 `0.03`。新 manifest 记录基础 λ、scale 和有效 λ；研究覆盖值另存 `study_options.effective_lambda`。 |
| P2 | 新增 `configs/experiments/extensions/tradeoff_paper.yaml`：FLUX / RISE，六档 `0,.01,.02,.03,.05,.08`，另执行匹配的 Direct / Frozen 对照。该配方要求提供兼容实测计时参考。原扩展 D/E 配方保留各自参数与研究身份。 |
| P3 | Online 曲线新增逐请求 Online−Frozen 配对样本、窗口和跨 run 样本 SD。常规报告和窗口 rLat 在共同有效 request/seed 时间集合上取均值比，显式保存配对数和 Direct 分母。 |
| P4 | 主表移出额外 `qwen-edit-prompt` 变体；配置及预检结果明确列出 ATR / EditRefiner 未实现，因此不能宣告完整正文主表已复现。 |

## 提示规模

以下是固定模板的字符数，包含 TaskProfiler 的允许 focus 列表；不是 tokens，也不代表端到端速度。

| 模板 | 修改前 | 0.2 默认 | 减少 |
|---|---:|---:|---:|
| TaskProfiler | 7,184 | 4,591 | 36.1% |
| AssembleInput | 3,882 | 1,661 | 57.2% |
| ConstructStructure | 3,594 | 1,274 | 64.6% |
| Principle distillation | 4,482 | 2,098 | 53.2% |
| RouteGuidance 基础模板 | 788 | 788 | 0% |

Hybrid 的指导调用按需附带短编排契约。动态任务、检索片段、修复和图像输入不在表中。普通结构语义修复默认从最多两轮降为一轮；服务/环境错误仍不通过反复改写来修复。

模板从代码导出，方便后续修改补充材料时使用同一来源：

```bash
PYTHONPATH=src python tools/export_method_contract.py --output docs/METHOD_CONTRACT_V2.json
```

## 兼容和使用

- 普通编辑默认不额外评分；需要时使用 `harnessedit edit ... --evaluate`。隐藏的旧 `--defer-outcome-evaluation` 仍可接受。Python runtime API 的显式评分参数保持兼容。
- 老 SVG / HTML 测试或受控对照可显式设置 `structure.sketch_type: svg`、`html_css` 或 `auto`；新默认只有 LayoutSpec 编译路径。旧代码安全校验移到 `primitives/sketch/code.py`，原导入位置保留兼容转出。
- Memory 快照读写留在 `memory/knowledge.py`，提示投影移到 `memory/context.py`；`render_context` 的旧导入继续可用。公开发布的 Memory 不可原地改动，调用方需要修改时先 `copy.deepcopy`。
- 新 recipe 使用 `bounded_recipe_v2` 身份。带有不匹配 recipe ID 的旧 Case 不会作为新 recipe 的数值比较；适用的 Principle 可以保留来源范围并指导执行。旧 M0 不被就地重写。
- 新实验使用新的结果目录。方法身份变化会使旧执行/计时缓存不再自动匹配；不要覆盖旧 manifest 或把历史 `0.0225` 结果重标为 `0.03`。
- 论文 D 配方命令：`harnessedit experiment extension tradeoff --settings configs/experiments/extensions/tradeoff_paper.yaml --dry-run`。正式运行前在该配方中绑定当前方法版本的计时参考及 M0。
- 在线报告新增 `online_paired_samples.csv`、`online_paired_windows.csv`、`online_paired_curves.csv`。普通表增加 `TimingPairs`、`DirectReferenceSeconds`；`protocol.json` 记录每个方法的共同时间支持。

## 验证边界

自动回归覆盖结构资格/依赖、节点和计数校验、轻量渲染、输入角色、只读快照失效、延后上下文、Hybrid 合法性、论文 D 控制组及配对报告。完整结果见 [验证记录](VALIDATION.md)。

本轮未执行 GPU 生成、正式 benchmark、重新训练 M0 或修改已编译的论文 PDF。代码已落实稀疏条件与融合权限，但自然融合和实际延迟收益仍需原方案中的固定案例、固定 seed 配对对照。没有启用会损失细字/小目标信息的通用图像降采样，也没有改变同步发布屏障。
