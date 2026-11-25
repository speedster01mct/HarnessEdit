"""Rebuild Online windows from saved primary outputs; never call a model."""
from collections import defaultdict
import importlib
import statistics

from harnessedit.common.paths import read_json
from harnessedit.experiments.modes import method_label
from harnessedit.reporting.aggregate import score_mean, warm_comparison
from harnessedit.reporting.latency import paired_latency
from harnessedit.reporting.stats import mean
from harnessedit.reporting.studies import csv_file, summarize
from harnessedit.timing import active_seconds


def generate(root, *, window=48, stride=12):
    if type(window) is not int or type(stride) is not int or min(window, stride) < 1:
        raise ValueError("curve window and stride must be positive integers")
    sources, missing, direct = [], [], {}
    for path in sorted(root.glob("*/seed-*/runs/*/*/*/*/manifest.json")):
        manifest = read_json(path)
        benchmark, generator = manifest["benchmark"], manifest["generator_id"]
        try:
            _, rows = summarize(path.parent, benchmark)
        except (OSError, ValueError, KeyError) as exc:
            missing.append({"source": str(path.parent), "reason": str(exc)})
            continue
        if len(manifest["seeds"]) != 1:
            raise ValueError("profile curve sources must have one seed per stream")
        seed = manifest["seeds"][0]
        variant = path.relative_to(root).parts[0]
        if manifest["mode"] == "direct":
            direct[(variant, generator, benchmark, seed)] = {(r["seed"], r["sample_id"]): r for r in rows}
        sources.append((manifest, variant, seed, rows, path.parent))
    per_run, grouped = [], defaultdict(list)
    for manifest, variant, seed, rows, folder in sources:
        if manifest["mode"] not in {"warm-frozen", "warm-online"}:
            continue
        benchmark, generator = manifest["benchmark"], manifest["generator_id"]
        method = method_label(manifest["mode"], manifest["objective"])
        categories = ()
        if benchmark in {"imgedit", "geditbench"}:
            categories = importlib.import_module(f"harnessedit.benchmarks.{benchmark}.scoring").CATEGORIES
        rows.sort(key=lambda r: r["order_index"])
        baseline = direct.get((variant, generator, benchmark, seed), {})
        for end in range(window, len(rows) + 1, stride):
            selected = rows[end - window:end]
            quality = score_mean(selected, "_native_quality", categories)
            seconds = mean([active_seconds(r) for r in selected])
            timing = paired_latency(selected, baseline)
            relative = timing["relative_latency"]
            row = {"generator": generator, "benchmark": benchmark, "variant": variant,
                "method": method, "seed": seed, "processed_requests": end,
                "window_requests": window, "stride_requests": stride,
                "quality": quality, "editing_seconds": seconds, "relative_latency": relative,
                "timing_pairs": timing["timing_pairs"], "direct_reference_seconds": timing["direct_reference_seconds"],
                "valid": sum(r["_native_quality"] is not None for r in selected),
                "source": str(folder), "data_origin": "saved_primary_outputs"}
            per_run.append(row)
            grouped[(generator, benchmark, variant, method, end)].append(row)
    rows = []
    for (generator, benchmark, variant, method, end), values in sorted(grouped.items()):
        row = {"generator": generator, "benchmark": benchmark, "variant": variant,
            "method": method, "processed_requests": end, "window_requests": window,
            "stride_requests": stride, "std_ddof": 1, "data_origin": "saved_primary_outputs"}
        for field in ["quality", "editing_seconds", "relative_latency"]:
            observed = [v[field] for v in values if v[field] is not None]
            row.update({field + "_mean": mean(observed),
                        field + "_sd": statistics.stdev(observed) if len(observed) > 1 else None,
                        field + "_runs": len(observed)})
        rows.append(row)
    folder = root / "report"
    paired = _paired_curves(sources, folder, window, stride)
    csv_file(folder / "online_windows.csv", per_run)
    csv_file(folder / "online_curves.csv", rows)
    return {"curves": str(folder / "online_curves.csv"), "windows": len(per_run),
            "sources": len(sources), "incomplete_sources": missing, "paired": paired}


def _paired_curves(sources, folder, window, stride):
    streams = defaultdict(dict)
    for manifest, variant, seed, rows, path in sources:
        if manifest["mode"] in {"warm-frozen", "warm-online"}:
            key = (manifest["generator_id"], manifest["benchmark"], variant, seed)
            if manifest["mode"] in streams[key]:
                raise ValueError("duplicate Online curve stream")
            streams[key][manifest["mode"]] = manifest, rows, path
    samples, windows, grouped, unavailable = [], [], defaultdict(list), []
    for (generator, benchmark, variant, seed), modes in sorted(streams.items()):
        if set(modes) != {"warm-frozen", "warm-online"}:
            continue
        left, right = modes["warm-frozen"], modes["warm-online"]
        if left[0].get("evaluation_context_id") != right[0].get("evaluation_context_id"):
            unavailable.append({"seed": seed, "reason": "different evaluation contexts"})
            continue
        order = {r["sample_id"]: r["order_index"] for r in left[1]}
        if any(r["sample_id"] in order and order[r["sample_id"]] != r["order_index"] for r in right[1]):
            unavailable.append({"seed": seed, "reason": "different request order"})
            continue
        categories = importlib.import_module(f"harnessedit.benchmarks.{benchmark}.scoring").CATEGORIES if benchmark in {"imgedit", "geditbench"} else ()
        values = [{**r, "method": mode, "Score": r.get("_native_quality"),
                   "selected_workflow": r.get("selected_workflow", "")} for mode, item in modes.items() for r in item[1]]
        pairs, _, info = warm_comparison(values, {mode: item[0] for mode, item in modes.items()},
            baseline="warm-frozen", target="warm-online", categories=categories)
        if not info["available"]:
            unavailable.append({"seed": seed, "reason": info["reason"]})
            continue
        tags = {"generator": generator, "benchmark": benchmark, "variant": variant, "seed": seed}
        samples.extend({**tags, **pair} for pair in pairs)
        for end in range(window, len(right[1]) + 1, stride):
            selected = [p for p in pairs if end - window <= p["order_index"] < end]
            row = {**tags, "processed_requests": end, "window_requests": window,
                "paired_samples": len(selected), "delta": score_mean(selected, "Delta", categories),
                "data_origin": "paired_saved_primary_outputs"}
            windows.append(row)
            grouped[(generator, benchmark, variant, end)].append(row)
    curves = []
    for (generator, benchmark, variant, end), rows in sorted(grouped.items()):
        observed = [r["delta"] for r in rows if r["delta"] is not None]
        curves.append({"generator": generator, "benchmark": benchmark, "variant": variant,
            "processed_requests": end, "window_requests": window, "stride_requests": stride,
            "delta_mean": mean(observed), "delta_sd": statistics.stdev(observed) if len(observed) > 1 else None,
            "runs": len(observed), "std_ddof": 1, "data_origin": "paired_saved_primary_outputs"})
    csv_file(folder / "online_paired_samples.csv", samples)
    csv_file(folder / "online_paired_windows.csv", windows)
    csv_file(folder / "online_paired_curves.csv", curves)
    return {"samples": len(samples), "windows": len(windows), "curves": str(folder / "online_paired_curves.csv"),
            "unavailable": unavailable}
