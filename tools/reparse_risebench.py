#!/usr/bin/env python
"""Reparse saved RISEBench answers offline; write separate judgement files."""
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harnessedit.common.paths import atomic_json, read_json
from harnessedit.benchmarks.risebench.judge import PARSER_ID, recover_dimension
from harnessedit.benchmarks.risebench.scoring import PROTOCOL_ID, score


def reparse(root):
    summary = {"records": 0, "recovered_dimensions": 0, "valid_records": 0, "model_calls": 0}
    for path in sorted(Path(root).rglob("judge.json")):
        record = copy.deepcopy(read_json(path))
        if record.get("judge_identity", {}).get("protocol_id") != PROTOCOL_ID:
            continue
        sample = path.with_name("sample.json")
        if not sample.is_file():
            continue
        category = read_json(sample).get("category")
        if not category:
            continue
        summary["records"] += 1
        for dimension in record["dimensions"].values():
            if "raw_score" not in dimension:
                summary["recovered_dimensions"] += int(recover_dimension(dimension, category == "logical_reasoning"))
        dimensions = set(record["dimensions"])
        complete = dimensions == {"AC", "R"} if category == "logical_reasoning" else dimensions in ({"AC", "R", "VP"}, {"R", "VP"})
        if complete and all("raw_score" in d for d in record["dimensions"].values()):
            context = {"category": category, "consistency_free": "AC" not in record["dimensions"]}
            metrics = score(context, {k: d["raw_score"] for k, d in record["dimensions"].items()})
            record["evaluation"] = {**record.get("evaluation", {}), "valid": True, "metrics": metrics,
                "score": metrics["score_percentage"], "learning_reward": metrics["learning_reward"],
                "completion": metrics["completion"], "error": ""}
            summary["valid_records"] += 1
        record["parser_identity"] = PARSER_ID
        atomic_json(path.with_name("judge.reparsed.json"), record)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True)
    args = parser.parse_args()
    print(json.dumps(reparse(args.results_root), ensure_ascii=False, indent=2))
