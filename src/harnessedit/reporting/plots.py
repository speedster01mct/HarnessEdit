"""Shared Overall Score, Cost, decision routing and matched Online/Frozen figures."""
from __future__ import annotations

import csv
import math
import os
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

from harnessedit.config import load_mapping
from harnessedit.common.paths import atomic_text, project_root, read_json
from harnessedit.reporting.aggregate import score_curve, score_mean
from harnessedit.registries import WORKFLOW_IDS
from harnessedit.baselines import METHODS as EXTERNAL_METHODS, LABELS as EXTERNAL_LABELS

FIGURES = ("overall_score", "score_cost", "routing", "warm_comparison")
RETIRED_FIGURES = ("score_distribution", "categories", "dimensions", "subtasks", "online")
METHOD_ORDER = ("direct", *(f"Fixed-{name}" for name in WORKFLOW_IDS),
                *EXTERNAL_METHODS,
                "cold-frozen", "llm-router", "mlp-router", "warm-frozen", "warm-frozen-transfer", "warm-frozen-local", "warm-online-quality", "warm-online-full")
METHOD_COLORS = {"direct": "#626A73", "cold-frozen": "#0072B2", "warm-frozen": "#D55E00",
                 "llm-router": "#56B4E9", "mlp-router": "#009E73",
                 "qwen-edit-pe": "#6A51A3", "qwen-edit-prompt": "#9E9AC8", "hunyuan-promptenhancer-edit": "#8C564B", "boogu-edit-prompt": "#17A2A4",
                 "editthinker": "#E377C2",
                 "warm-frozen-transfer": "#009E73", "warm-frozen-local": "#D55E00", "warm-online-quality": "#E69F00", "cold-online": "#009E73", "warm-online-full": "#CC79A7"}
DESCRIPTIONS = {
    "transfer_comparison": "Fixed target Generator: Cold, transferred Train memory and Local Train memory.",
    "overall_score": "All settings: valid mean Score and valid/planned sample counts.",
    "score_cost": "Mean Score versus recorded method Cost; Judge cost is excluded.",
    "routing": "Actual decision-time Workflow choices, including decisions that later failed or fell back.",
    "warm_comparison": "Warm-Frozen versus Warm-Online-Full: all-valid and matched means, paired trajectories and category differences.",
}
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
         "axes.titleweight": "semibold", "axes.labelsize": 10, "axes.spines.top": False,
         "axes.spines.right": False, "axes.axisbelow": True, "grid.color": "#D8DEE5",
         "grid.alpha": .65, "grid.linestyle": ":", "pdf.fonttype": 42, "ps.fonttype": 42,
         "savefig.facecolor": "white"}


def _rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _number(value):
    try:
        return float(value) if value not in (None, "") else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _label(method):
    if method in EXTERNAL_LABELS:
        return EXTERNAL_LABELS[method]
    if method in {"llm-router", "mlp-router"}:
        return {"llm-router": "LLM Router", "mlp-router": "MLP Router"}[method]
    if method in {"no-cost", "warm-online"}:
        return method.replace("-", " ").title() + " (legacy)"
    if method.startswith("Fixed-"):
        return "Fixed: " + method.removeprefix("Fixed-")
    return method.replace("-", " ").title().replace(" ", "-")


def _averages(values):
    total, means = 0.0, []
    for index, value in enumerate(values, 1):
        total += value
        means.append(total / index)
    return means


def _focus(ax, values, bounds=(0, 100)):
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return
    low, high = min(values), max(values)
    span = bounds[1] - bounds[0]
    padding = max(.02 * span, (high - low) * .18)
    ax.set_ylim(max(bounds[0] - .01 * span, low - padding), min(bounds[1] + .01 * span, high + padding))


def _empty(ax, message):
    ax.set_axis_off()
    ax.text(.5, .5, textwrap.fill(message, 65), transform=ax.transAxes,
            ha="center", va="center", color="#626A73", fontsize=11)


class _Figures:
    def __init__(self, plt, np, reports, main, samples, protocol, category_labels):
        self.category_labels = category_labels
        self.categories = tuple(category_labels)
        self.plt, self.np, self.reports = plt, np, reports
        self.main, self.samples, self.protocol = main, samples, protocol
        self.score_range = tuple(protocol.get("score_range", (0, 100)))
        self.score_max = self.score_range[1]
        self.scale = self.score_max / 100
        self.decimals = 2 if self.score_max <= 10 else 1
        self.score_ticks = np.linspace(0, self.score_max, 6)
        self.score_label = ("Accuracy (%)" if protocol.get("primary_metric") == "accuracy"
                            else f"Overall Score ({self.score_range[0]}–{self.score_max})")
        self.difference_label = "Accuracy difference (percentage points)" if protocol.get("primary_metric") == "accuracy" else "Mean Score difference (points)"
        self.macro_categories = tuple(protocol.get("score_categories", ()))
        self.methods = [row["method"] for row in main]
        self.colors = {method: METHOD_COLORS.get(method, "#87919E") for method in self.methods}
        for index, workflow in enumerate(WORKFLOW_IDS):
            self.colors[f"Fixed-{workflow}"] = plt.get_cmap("tab10")(index)
        self.objective_pairs = _rows(reports / "objective_comparison_samples.csv")
        self.pairs = _rows(reports / "warm_comparison_samples.csv")
        if protocol.get("warm_comparison", {}).get("available") is False:
            self.pairs = []
        self.pairs = [row for row in self.pairs
                      if all(math.isfinite(_number(row.get(key))) for key in ("FrozenScore", "OnlineScore", "Delta"))]

    def mean(self, rows, field="Delta"):
        values = [{"category": row.get("category"), field: _number(row.get(field))} for row in rows]
        return _number(score_mean(values, field, self.macro_categories))

    def curve(self, rows):
        if not self.macro_categories:
            return _averages([_number(row.get("Delta")) for row in rows])
        values = [{"category": row.get("category"), "Delta": _number(row.get("Delta"))} for row in rows]
        return [_number(value) for value in score_curve(values, categories=self.macro_categories)]

    def overall_score(self):
        width = 9.5 if any(method in EXTERNAL_LABELS for method in self.methods) else 7.5
        fig, ax = self.plt.subplots(figsize=(max(width, len(self.methods) * 1.1), 4.8))
        for index, row in enumerate(self.main):
            value = _number(row["Score"])
            if math.isfinite(value):
                ax.bar(index, value, color=self.colors[row["method"]], width=.64, zorder=3)
                ax.text(index, value + 1.3 * self.scale, f"{value:.{self.decimals}f}", ha="center", fontsize=10, fontweight="semibold")
            else:
                ax.text(index, 4 * self.scale, "N/A", ha="center", color="#626A73")
        labels = [f"{_label(row['method'])}\nn={row['Valid']}/{row['N']}" for row in self.main]
        ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=(0, 108 * self.scale),
               ylabel=self.score_label)
        ax.tick_params(axis="x", labelrotation=25 if len(labels) > 4 else 0)
        ax.set_yticks(self.score_ticks)
        ax.grid(axis="y")
        note = "Each setting uses its own valid scores. Missing scores are excluded, never imputed as zero."
        if self.macro_categories:
            note += f" Overall equally weights all {len(self.macro_categories)} category means; a missing category gives N/A."
        return fig, note, True

    def score_cost(self):
        fig, ax = self.plt.subplots(figsize=(9.2, 5.1))
        if self.protocol.get("cost_metric") != "relative_editing_latency":
            _empty(ax, "Rebuild the report from measured editing times and a Direct reference.")
            return fig, "Historical call-weight costs are not latency ratios.", False
        scores, points = [], 0
        for row in self.main:
            x, y = _number(row.get("Cost")), _number(row.get("Score"))
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            online = row["method"] == "warm-online-full"
            ax.scatter(x, y, label=_label(row["method"]), color=self.colors[row["method"]],
                       marker="*" if online else "o", s=190 if online else 95,
                       edgecolors="white", linewidths=.7, zorder=3)
            scores.append(y)
            points += 1
        ax.set(xlabel="Relative editing latency (× Direct)", ylabel=self.score_label + " (zoomed scale)")
        ax.grid()
        ax.margins(x=.15)
        _focus(ax, scores, self.score_range)
        if points:
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
        else:
            _empty(ax, "No valid Score–Cost pairs available.")
        return fig, "Quality uses valid judgements. Cost = mean active editing time / mean active Direct time; Direct = 1. Model queues, Judge and learning are excluded. Lower latency and higher quality are preferable.", bool(points)

    def routing(self):
        counts, by_category = defaultdict(Counter), defaultdict(Counter)
        for row in self.samples:
            method, workflow = row["method"], row.get("selected_workflow")
            if not workflow or method == "direct" or method.startswith("Fixed-"):
                continue
            workflow = workflow if workflow in WORKFLOW_IDS else "Unknown"
            counts[method][workflow] += 1
            by_category[(method, row.get("category") or "Unspecified")][workflow] += 1
        if not counts:
            fig, ax = self.plt.subplots(figsize=(10, 4))
            _empty(ax, "No automatic routing decisions available. Direct and forced Fixed-* baselines do not perform adaptive routing.")
            return fig, "Routing requires recorded selected_workflow, not the executed fallback workflow.", False
        methods = [method for method in self.methods if method in counts]
        workflows = [*WORKFLOW_IDS]
        if any("Unknown" in group for group in counts.values()):
            workflows.append("Unknown")
        rows = sorted(by_category, key=lambda item: (methods.index(item[0]),
                      list(self.categories).index(item[1]) if item[1] in self.categories else 99))
        fig, axes = self.plt.subplots(2, 1, figsize=(12, 4.2 + max(2.5, .29 * len(rows))),
                                      gridspec_kw={"height_ratios": [max(2, .4 * len(methods)), max(2.5, .29 * len(rows))]})
        left = self.np.zeros(len(methods))
        for index, workflow in enumerate(workflows):
            values = [100 * counts[method][workflow] / sum(counts[method].values()) for method in methods]
            axes[0].barh(range(len(methods)), values, left=left, height=.65,
                         label=f"{WORKFLOW_IDS.get(workflow, '?')} · {workflow}",
                         color=self.plt.get_cmap("tab10")(index % 10))
            left += values
        axes[0].set(yticks=range(len(methods)),
                    yticklabels=[f"{_label(method)}  (n={sum(counts[method].values())}, missing={self.protocol.get('missing_decisions', {}).get(method, '?')})" for method in methods],
                    xlim=(0, 100), xlabel="Decision share (%)", title="(a) Overall automatic Workflow choices")
        axes[0].invert_yaxis()
        axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=8)
        values = self.np.asarray([[100 * by_category[row][workflow] / sum(by_category[row].values())
                                 for workflow in workflows] for row in rows])
        color = axes[1].imshow(values, aspect="auto", vmin=0, vmax=100, cmap="Blues")
        for y in range(len(rows)):
            for x in range(len(workflows)):
                axes[1].text(x, y, f"{values[y, x]:.0f}", ha="center", va="center", fontsize=8,
                             color="white" if values[y, x] >= 60 else "#24313E")
        axes[1].set(yticks=range(len(rows)),
                    yticklabels=[f"{_label(method)} / {self.category_labels.get(category, category)}" for method, category in rows],
                    xticks=range(len(workflows)), xticklabels=[WORKFLOW_IDS.get(w, "?") for w in workflows],
                    title="(b) Decision shares by method and task category")
        fig.colorbar(color, ax=axes[1], label="Decisions (%)", fraction=.025, pad=.02)
        return fig, "Decision-time selected_workflow is used even after failures or fallback. Direct/Fixed-* are excluded; choices are not filtered by Judge validity.", True

    def transfer_comparison(self):
        fig, axes = self.plt.subplots(1, 2, figsize=(11, 4))
        rows = _rows(self.reports / "transfer_comparison.csv")
        comparisons = list(dict.fromkeys(row["comparison"] for row in rows))
        for ax, comparison in zip(axes, comparisons):
            values = [r for r in rows if r["comparison"] == comparison]
            whole = next((r for r in values if r["category"] == "All"), None)
            if whole is None:
                self._transfer_bars(ax, values, comparison)
            else:
                self._transfer_bars(ax, [whole], comparison)
        for ax in axes[len(comparisons):]:
            _empty(ax, "Local Train memory was not included in this study.")
        return fig, "Same-task valid comparisons; positive differences favor the target memory setting.", bool(comparisons)

    def _transfer_bars(self, ax, rows, comparison):
        if not rows:
            _empty(ax, "No jointly valid scores.")
            return
        labels = [self.category_labels.get(r["category"], r["category"]) for r in rows]
        values = [_number(r["Delta"]) for r in rows]
        ax.barh(labels, values, color=["#009E73" if v >= 0 else "#D55E00" for v in values])
        ax.axvline(0, color="#87919E", linewidth=.8)
        ax.set_title(comparison.replace("warm-frozen-", ""))
        ax.set_xlabel("Matched Overall Score difference")
        ax.grid(axis="x")

    def warm_comparison(self):
        if not self.pairs:
            fig, ax = self.plt.subplots(figsize=(11, 4))
            info = self.protocol.get("warm_comparison", {})
            _empty(ax, "Warm-Online-Full / Warm-Frozen comparison unavailable: " +
                   (info.get("reason") or "No jointly valid same-seed samples; regenerate the report after both settings finish."))
            return fig, "No zero-filling, unpaired subtraction or assumed improvement is used.", False
        fig, axes = self.plt.subplots(2, 2, figsize=(13, 8))
        axes = axes.ravel()
        objective = [row for row in self.objective_pairs if math.isfinite(_number(row.get("Delta")))]
        if objective:
            for seed in sorted({row["seed"] for row in objective}):
                matched = sorted((row for row in objective if row["seed"] == seed), key=lambda row: int(row["order_index"]))
                axes[3].plot([int(row["order_index"]) + 1 for row in matched],
                             self.curve(matched),
                             color=METHOD_COLORS["warm-online-quality"], label=f"Cumulative (seed {seed})")
            mean = self.mean(objective)
            difference = f"{mean:+.2f}" if math.isfinite(mean) else "N/A"
            axes[3].axhline(0, color="#626A73", linestyle="--", linewidth=1)
            axes[3].set(title=f"(d) Quality − Full (matched n={len(objective)}, Δ={difference})",
                        xlabel="Saved Quality task order", ylabel=self.difference_label)
            axes[3].grid()
            axes[3].legend(frameon=False, fontsize=8)
        else:
            _empty(axes[3], "Quality / Full comparison requires jointly valid samples from both settings.")
        delta = [_number(row["Delta"]) for row in self.pairs]
        overall = {row["method"]: row for row in self.main}
        for index, (method, field) in enumerate((("warm-frozen", "FrozenScore"),
                                                ("warm-online-full", "OnlineScore"))):
            row = overall.get(method, {})
            matched = self.mean(self.pairs, field)
            values = [_number(row.get("Score")), matched]
            counts = [f"{row.get('Valid', '?')}/{row.get('N', '?')}", str(len(self.pairs))]
            positions = self.np.arange(2) + (index - .5) * .34
            bars = axes[0].bar(positions, values, color=self.colors.get(method, METHOD_COLORS[method]),
                               width=.30, label=_label(method))
            for bar, value, count in zip(bars, values, counts):
                if math.isfinite(value):
                    axes[0].text(bar.get_x() + bar.get_width() / 2, value + self.scale,
                                 f"{value:.{self.decimals}f}\nn={count}", ha="center", fontsize=8)
                else:
                    axes[0].text(bar.get_x() + bar.get_width() / 2, 4 * self.scale,
                                 f"N/A\nn={count}", ha="center", fontsize=8)
        axes[0].set(xticks=[0, 1], xticklabels=["All valid\n(overall_score)", "Matched\n(same samples)"],
                    ylim=(0, 116 * self.scale), ylabel=self.score_label, title="(a) Overall and matched means")
        axes[0].set_yticks(self.score_ticks)
        axes[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
        axes[0].grid(axis="y")
        grouped = defaultdict(list)
        for row in self.pairs:
            grouped[row["seed"]].append(row)
        curves = []
        for seed, rows in sorted(grouped.items()):
            rows.sort(key=lambda row: int(row["order_index"]))
            values = self.curve(rows)
            curves.extend(values)
            axes[1].plot([int(row["order_index"]) + 1 for row in rows], values, linewidth=1.9,
                         color=METHOD_COLORS["warm-online-full"], label=f"Cumulative (seed {seed})")
            rounds = defaultdict(list)
            for row in rows:
                if row.get("feedback_round") not in (None, ""):
                    rounds[int(row["feedback_round"])].append(row)
            if rounds and not self.macro_categories:
                by_round = {number: sum(_number(row["Delta"]) for row in values) / len(values)
                            for number, values in rounds.items()}
                # Missing jointly valid rounds remain gaps rather than fabricated zeros.
                width = (self.protocol.get("online_feedback", {}).get("warm-online-full") or {}).get("batch_size")
                if width:
                    total_order = max((int(item["order_index"]) + 1 for item in self.samples
                                       if item["method"] == "warm-online-full" and str(item["seed"]) == str(seed)), default=max(int(item["order_index"]) + 1 for item in rows))
                    order_x = [min(number * int(width), total_order) for number in range(1, max(rounds) + 1)]
                    round_y = [by_round.get(number, float("nan")) for number in range(1, max(rounds) + 1)]
                else:
                    order_x = [max(int(row["order_index"]) + 1 for row in rounds[number]) for number in sorted(rounds)]
                    round_y = [by_round[number] for number in sorted(rounds)]
                curves.extend(by_round.values())
                axes[1].plot(order_x, round_y, color="#87919E", linewidth=1, alpha=.7,
                             marker=".", label=f"Per feedback round (seed {seed})")
        axes[1].axhline(0, color="#626A73", linestyle="--", linewidth=1)
        axes[1].set(title="(b) Warm-Online-Full − Warm-Frozen\n" + (
                        "Cumulative category macro mean" if self.macro_categories else "Cumulative and round differences"), xlabel="Saved Warm-Online-Full task order",
                    ylabel=self.difference_label)
        axes[1].grid()
        axes[1].legend(frameon=False, fontsize=8)
        extent = max(5 * self.scale, min(110 * self.scale,
                     max((abs(value) for value in curves if math.isfinite(value)), default=0) * 1.3))
        axes[1].set_ylim(-extent, extent)
        categories = [category for category in self.categories if any(row["category"] == category for row in self.pairs)]
        differences, labels = [], []
        for category in categories:
            values = [_number(row["Delta"]) for row in self.pairs if row["category"] == category]
            differences.append(sum(values) / len(values))
            labels.append(f"{self.category_labels[category]} (n={len(values)})")
        extent = max(5 * self.scale, min(110 * self.scale, max((abs(v) for v in differences), default=0) * 1.45))
        if differences:
            axes[2].barh(range(len(labels)), differences,
                         color=["#009E73" if value >= 0 else "#D55E00" for value in differences], height=.6)
            for index, value in enumerate(differences):
                axes[2].text(value + (.025 * extent if value >= 0 else -.025 * extent), index,
                             f"{value:+.{self.decimals}f}", va="center", ha="left" if value >= 0 else "right", fontsize=9)
            axes[2].set(yticks=range(len(labels)), yticklabels=labels, xlim=(-extent, extent),
                        xlabel="Warm-Online-Full − Warm-Frozen (points)", title="(c) Matched task categories")
            axes[2].invert_yaxis()
            axes[2].axvline(0, color="#626A73", linewidth=1)
            axes[2].grid(axis="x")
        else:
            _empty(axes[2], "Category metadata unavailable.")
        gain = self.mean(self.pairs)
        gain_text = f"{gain:+.2f}" if math.isfinite(gain) else "N/A (missing paired categories)"
        note = ("All-valid bars reproduce overall_score; matched bars and panels (b–c) use jointly valid samples. "
                f"Matched Full − Warm-Frozen: {gain_text} points, n={len(delta)}. "
                "Positive favors Warm-Online-Full; this descriptive comparison does not establish statistical significance.")
        if self.protocol.get("warm_comparison", {}).get("warnings"):
            note += " Initial-condition metadata is incomplete; consult report/protocol.json."
        if self.macro_categories:
            note += f" Category macro means are undefined until all {len(self.macro_categories)} categories have paired scores."
        return fig, note, True


def plot(root: Path, *, benchmark: str, label: str, category_labels: dict, figure_dir="figures") -> dict:
    settings = load_mapping(project_root() / "configs/benchmarks" / f"{benchmark}.yaml")
    options = settings.get("visualization", {})
    expected_metric = {"imgedit": "score_origin", "geditbench": "score_origin", "risebench": "accuracy", "krisbench": "score_percentage"}[benchmark]
    if options.get("main_metric", expected_metric) != expected_metric:
        raise ValueError(f"benchmark main metric is {expected_metric}; do not redefine the scoring protocol")
    reports, output = root / "report", root / figure_dir
    main = _rows(reports / "overall.csv")
    if not main:
        raise ValueError("no benchmark methods to plot; run report first")
    main.sort(key=lambda row: METHOD_ORDER.index(row["method"]) if row["method"] in METHOD_ORDER else len(METHOD_ORDER))
    protocol = read_json(reports / "protocol.json") if (reports / "protocol.json").is_file() else {}
    os.environ.setdefault("MPLCONFIGDIR", str(project_root() / "data/.matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output.mkdir(parents=True, exist_ok=True)
    artifacts, unavailable, gallery = [], [], [f"# {label} figures", "",
        "Scores exclude invalid evaluations. Online/Frozen gains use jointly valid, same-seed samples.", ""]
    subset = protocol.get("test_subset")
    if subset:
        gallery.extend([f"Balanced test subset: {subset['count']}/{subset['pool_count']} samples; seed {subset['seed']}.", ""])
    with plt.rc_context(STYLE):
        figures = _Figures(plt, np, reports, main, _rows(reports / "samples.csv"), protocol, category_labels)
        names = (FIGURES[:2] if protocol.get("study") == "external" else
                 FIGURES[:3] if protocol.get("study") == "router" else
                 (*FIGURES[:3], "transfer_comparison") if protocol.get("study") == "transfer" else FIGURES)
        for name in names:
            fig, note, available = getattr(figures, name)()
            title = name.replace("_", " ").title()
            holdout = " Holdout" if protocol.get("protocol") == "stratified_holdout" else ""
            scope = f" · Subset {subset['count']}/{subset['pool_count']}" if subset else ""
            fig.suptitle(f"{label}{holdout}{scope} · {'Overall Accuracy' if name == 'overall_score' and protocol.get('primary_metric') == 'accuracy' else title}", fontsize=15, fontweight="semibold")
            footer = f"Judge: {protocol.get('judge_model') or 'not recorded'}. {note}"
            if protocol.get("online_feedback") and not protocol.get("learning_cost_included", True) and name in {"score_cost", "warm_comparison"}:
                footer += " Online probes and memory updates are excluded from Cost; their usage is recorded separately."
            footer = textwrap.fill(footer, width=max(70, int(fig.get_figwidth() * 13)))
            bottom = min(.24, .035 + (footer.count("\n") + 1) * 11 / (fig.get_figheight() * 72))
            fig.text(.015, .012, footer, fontsize=8, color="#626A73", va="bottom")
            fig.tight_layout(rect=(0, bottom, 1, .93))
            for extension in ("png", "pdf"):
                path = output / f"{name}.{extension}"
                fig.savefig(path, dpi=240, bbox_inches="tight")
                artifacts.append(str(path))
            plt.close(fig)
            if not available:
                unavailable.append(name)
            gallery.extend([f"## {title}", "", DESCRIPTIONS[name],
                            f"[PNG]({name}.png) · [PDF]({name}.pdf)", ""])
    # Remove only figures produced by the retired builders, preserving other files.
    for name in RETIRED_FIGURES:
        for extension in ("png", "pdf"):
            (output / f"{name}.{extension}").unlink(missing_ok=True)
    atomic_text(output / "README.md", "\n".join(gallery))
    return {"figures": artifacts, "index": str(output / "README.md"), "unavailable": unavailable}
