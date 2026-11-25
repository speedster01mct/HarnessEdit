"""Compact Dev comparison and three figures from actual selected-policy runs."""
from __future__ import annotations

import csv
import io
import os
from statistics import mean

from harnessedit.common.paths import atomic_json, atomic_text, project_root, read_json
from harnessedit.reporting.plots import STYLE, _Figures
from harnessedit.training.dev import METHODS
from harnessedit.router.latency import measured_seconds
from harnessedit.timing import CLOCK, active_seconds


LABELS = {"C1": "Explicit edit", "C2": "Target binding", "C3": "State reasoning",
          "C4": "Reference / identity", "C5": "Text / layout", "C6": "Count / structure",
          "C7": "Knowledge", "C8": "Coordinated goals"}


def generate(history, samples, *, methods=METHODS):
    rows = []
    for index, sample in enumerate(samples):
        for method in methods:
            path = history / "runs/dev" / method / sample.sample_id / "sample.json"
            row = read_json(path) if path.is_file() else {
                "method": method, "sample_id": sample.sample_id, "category": sample.evaluation_context["category"],
                "order_index": index, "status": "pending", "judge_valid": False, "error": "missing terminal record"}
            row.update(method_seconds=active_seconds(row), latency_clock=CLOCK)
            rows.append(row)
    direct = [row["method_seconds"] for row in rows if row["method"] == "direct"
              and measured_seconds(row.get("method_seconds"))]
    reference = mean(direct) if direct else None
    for row in rows:
        seconds = measured_seconds(row.get("method_seconds"))
        row.update(method_seconds=seconds, method_cost=seconds / reference if seconds and reference else None)
    policies, main = {}, []
    for method in methods:
        own = [row for row in rows if row["method"] == method]
        valid = [row for row in own if row.get("judge_valid") and row.get("score") is not None]
        costs = [row["method_cost"] for row in own if row.get("method_cost") is not None]
        stats = {"valid_tasks": len(valid), "tasks": len(own),
                 "quality": mean(row["score"] for row in valid) if valid else None,
                 "cost": mean(costs) if costs else None,
                 "latency_seconds": mean(r["method_seconds"] for r in own if r.get("method_seconds"))
                    if any(r.get("method_seconds") for r in own) else None,
                 "failed": sum(row["status"] in {"failed", "unavailable", "budget_exhausted"} for row in own),
                 "unscored": sum(row["status"] == "completed" and not row.get("judge_valid") for row in own),
                 "missing_decisions": sum(not row.get("selected_workflow") for row in own)}
        retrieval = [row["retrieval_summary"] for row in own if row.get("retrieval_summary")]
        if retrieval:
            stats["retrieval"] = {
                "tasks": len(retrieval),
                "without_candidates": sum(not (r["candidate_cases"] + r["candidate_rules"]) for r in retrieval),
                "below_similarity": sum(bool(r["candidate_cases"] + r["candidate_rules"])
                    and not (r["matched_cases"] + r["matched_rules"]) for r in retrieval),
                "empty_context": sum(not r["context_bytes"] for r in retrieval),
                "budget_omitted_cards": sum(r["budget_omitted"] for r in retrieval),
                "with_route_support": sum(bool(r["routing_actions"]) for r in retrieval)}
        policies[method] = stats
        main.append({"method": method, "Score": stats["quality"], "Cost": stats["cost"],
                     "N": len(own), "Valid": len(valid)})
    by_task = {(row["sample_id"], row["method"]): row for row in rows}
    paired = {}
    for method in methods:
        if method not in {"warm-frozen", "warm-cases", "warm-principles"}:
            continue
        matches = [[by_task[(sample.sample_id, name)] for name in ("cold-frozen", method)] for sample in samples]
        matches = [pair for pair in matches if all(r.get("judge_valid") and r.get("score") is not None for r in pair)]
        differences = [warm["score"] - cold["score"] for cold, warm in matches]
        cost_differences = [warm["method_cost"] - cold["method_cost"] for cold, warm in matches
                            if cold.get("method_cost") is not None and warm.get("method_cost") is not None]
        paired[method] = {"valid_tasks": len(matches), "delta": mean(differences) if differences else None,
            "cost_delta": mean(cost_differences) if cost_differences else None,
            "improved": sum(value > 0 for value in differences),
            "tied": sum(value == 0 for value in differences),
            "negative_transfers": sum(value < 0 for value in differences),
            "changed_workflows": sum(cold["selected_workflow"] != warm["selected_workflow"] for cold, warm in matches)}
    primary = paired.get("warm-frozen", next(iter(paired.values())))
    report = {"collection": "selected_workflow", "policies": policies, "paired": primary, "paired_by_method": paired,
              "samples": "dev_samples.csv", "figures": ["overall_score", "score_cost", "routing"]}
    folder = history / "report"
    atomic_json(folder / "dev.json", report)
    output = io.StringIO()
    columns = ["method", "sample_id", "category", "order_index", "selected_workflow",
               "executed_workflow", "status", "judge_valid", "score", "method_cost", "method_seconds",
               "error", "judge_error", "result_path"]
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(folder / "dev_samples.csv", output.getvalue())
    os.environ.setdefault("MPLCONFIGDIR", str(project_root() / "data/.matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    figures = folder / "figures/dev"
    figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        builder = _Figures(plt, np, folder, main, rows,
            {"warm_comparison": {"available": False},
             "cost_metric": "relative_editing_latency",
             "missing_decisions": {method: policies[method]["missing_decisions"] for method in methods}}, LABELS)
        for name in report["figures"]:
            fig, _, _ = getattr(builder, name)()
            fig.suptitle("Harness Dev · " + name.replace("_", " ").title(), fontsize=15, fontweight="semibold")
            fig.tight_layout(rect=(0, .02, 1, .94))
            for extension in ("png", "pdf"):
                fig.savefig(figures / f"{name}.{extension}", dpi=180, bbox_inches="tight")
            plt.close(fig)
    table = []
    for method, stats in policies.items():
        quality = f"{stats['quality']:.2f}" if stats["quality"] is not None else "—"
        cost = f"{stats['cost']:.4f}" if stats["cost"] is not None else "—"
        latency = f"{stats['latency_seconds']:.2f}" if stats["latency_seconds"] is not None else "—"
        table.append(f"| {method} | {quality} | {stats['valid_tasks']}/{stats['tasks']} | {latency} | {cost} |")
    delta = f"{primary['delta']:+.2f}" if primary["delta"] is not None else "—"
    atomic_text(folder / "dev.md", "# Harness Dev：Cold / Warm 冻结验证\n\n"
        "每个设置每任务只执行一条实际选择的 Workflow，关闭探索与 Memory 写入。"
        "Quality 使用各自有效样本；编辑秒数排除独立 Judge。Cost 是相对 Direct 的平均延迟，"
        "默认 Dev 只比较 Cold/Warm，没有 Direct 计时则留空。\n\n"
        "| 设置 | Quality | 有效 / 总数 | 编辑秒数 | Cost (× Direct) |\n|---|---:|---:|---:|---:|\n" + "\n".join(table) +
        f"\n\n共同有效 {primary['valid_tasks']} 条，Warm − Cold：{delta}；"
        f"改善 / 同分 / 下降：{primary['improved']} / {primary['tied']} / {primary['negative_transfers']}，"
        f"改选 Workflow：{primary['changed_workflows']}。配对质量与成本、检索覆盖诊断见 `dev.json`。\n\n"
        + "\n\n".join(f"![{name}](figures/dev/{name}.png)" for name in report["figures"]) + "\n")
    return report
