"""Public Bash contracts and lifecycle integration without starting model services."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from harnessedit.case import parser as case_parser, run as run_case
from harnessedit.common.generators import QWEN, FLUX, OLD_QWEN
from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
from harnessedit.config import load_project_config
from harnessedit.experiments import benchmark
from harnessedit.memory.knowledge import write_snapshot
from harnessedit.memory.layout import dataset_source, package_root
from harnessedit.training import entry
from harnessedit.training.dataset import load_dataset
from harnessedit.training.publication import resolve_snapshot
from tests.helpers import ROOT, build_runtime, image_bytes


@pytest.mark.parametrize("value,expected", [("flux", FLUX), ("qwen_image2.1", QWEN),
    ("qwen image2.1", QWEN), (OLD_QWEN, QWEN)])
def test_generator_aliases_share_one_canonical_config(value, expected):
    cfg = load_project_config(ROOT / "configs", generator=value)
    assert cfg.default["generator"]["name"] == expected
    assert OLD_QWEN not in cfg.generators


def test_default_matrix_has_four_benchmarks_and_seven_settings():
    args = benchmark.parser().parse_args([])
    with patch.object(benchmark, "published_asset", return_value=None):
        cfg = benchmark.definition(args)
    assert cfg["benchmarks"] == list(benchmark.BENCHMARKS)
    assert cfg["methods"] == list(benchmark.MODES)
    assert cfg["generators"] == [QWEN] and cfg["workflow"] == "auto"
    assert len(cfg["benchmarks"]) * len(cfg["methods"]) == 28


def test_script_help_exposes_only_relevant_method_controls():
    baseline = benchmark.parser(baselines=True).format_help()
    framework = benchmark.parser().format_help()
    assert "run_baselines.sh" in baseline and "--method" in baseline
    assert "--mode" not in baseline and "--workflow" not in baseline
    assert "run_benchmarks.sh" in framework and "--mode" in framework
    assert "--method" not in framework


def test_multivalue_selection_and_baseline_direct_deduplication():
    args = benchmark.parser().parse_args(["--baseline-suite", "--benchmark", "risebench", "geditbench",
        "--generator", "flux", "qwen_image2.1", "--method", "hunyuanpe", "qwenpei2i", "hunyuanpe"])
    with patch.object(benchmark, "published_asset", return_value=None):
        cfg = benchmark.definition(args)
    assert cfg["generators"] == [FLUX, QWEN]
    assert cfg["methods"] == ["direct", "hunyuan-promptenhancer-edit", "qwen-edit-pe"]
    assert cfg["services"] == "auto"
    all_args = benchmark.parser().parse_args(["--baseline-suite"])
    with patch.object(benchmark, "published_asset", return_value=None):
        default = benchmark.definition(all_args)
    assert default["methods"] == ["direct", "editthinker", "qwen-edit-pe", "hunyuan-promptenhancer-edit", "boogu-edit-prompt"]


def test_boogu_selection_uses_both_generators_without_memory_or_specialist_assets():
    args = benchmark.parser().parse_args(["--baseline-suite", "--method", "boogu", "boogu",
        "--generator", "flux", "qwen_image2.1"])
    with patch.object(benchmark, "published_asset", side_effect=AssertionError("Boogu does not use memory")):
        cfg = benchmark.definition(args)
    assert cfg["methods"] == ["direct", "boogu-edit-prompt"]
    assert cfg["benchmarks"] == list(benchmark.BENCHMARKS)
    assert cfg["generators"] == [FLUX, QWEN]
    assert cfg["snapshots"] == cfg["checkpoints"] == {FLUX: None, QWEN: None}


def test_preflight_uses_no_services_or_output_writes(tmp_path):
    args = benchmark.parser().parse_args(["--mode", "direct", "--benchmark", "risebench",
        "--output-dir", str(tmp_path / "new-run"), "--dry-run"])
    def preview(config, root, generator, **kwargs):
        assert kwargs["dry_run"]
        return {"jobs": [{"status": "planned"}]}
    with patch.object(benchmark, "_run", side_effect=preview), patch(
            "harnessedit.serving.studies.running", side_effect=AssertionError("no services in dry-run")):
        result = benchmark.run(args)
    assert result["status"] == "dry_run" and result["model_calls"] == 0
    assert not (tmp_path / "new-run").exists()


def test_case_runs_exactly_one_selected_workflow(tmp_path):
    image = tmp_path / "input.png"
    image.write_bytes(image_bytes())
    args = case_parser().parse_args(["--image", str(image), "--instruction", "Make the square red",
        "--workflow", "ConstrainedPE", "--output-dir", str(tmp_path / "case"), "--run-name", "test"])
    runtime = build_runtime(tmp_path)
    with patch("harnessedit.case.build_runtime", return_value=runtime):
        result = run_case(args)
    assert result["status"] == "completed" and len(result["cases"]) == 1
    folder = Path(result["cases"][0]["output_dir"])
    assert read_json(folder / "manifest.json")["workflow"] == "ConstrainedPE"
    assert read_json(folder / "result.json")["costs"]["generator"]["edit_calls"] == 1


def frozen_dataset(root):
    files = {}
    for split in ("train", "dev"):
        sid = split + "-task"
        blob = image_bytes() + split.encode()
        image = root / f"data/assets/{sid}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(blob)
        spec = root / f"data/specs/{sid}.json"
        atomic_json(spec, {"instruction": "Make the square red"})
        row = {"sample_id": sid, "parent_group_id": sid, "primary_category": "C1",
            "instruction": "Make the square red", "images": [str(image.relative_to(root))],
            "image_roles": ["edit"], "image_metadata": [{"sha256": digest(blob)}],
            "source": {"dataset": "fixture", "sample_id": sid}, "instruction_origin": {"kind": "original"},
            "judge_spec": str(spec.relative_to(root))}
        table = root / f"data/{split}.jsonl"
        atomic_text(table, json.dumps(row) + "\n")
        for path in (image, spec, table):
            files[str(path.relative_to(root))] = digest(path.read_bytes())
    atomic_json(root / "data/manifest.json", {"complete": True, "files": files})


def test_workspace_keeps_original_dataset_readonly_and_validates_identity(tmp_path):
    source, work = tmp_path / "inputs", tmp_path / "work"
    frozen_dataset(source)
    atomic_json(work / "dataset_source.json", {"path": str(source),
        "manifest_sha256": digest((source / "data/manifest.json").read_bytes())})
    a, b = load_dataset(source), load_dataset(work)
    assert a[1] == b[1] and b[0]["train"][0].images[0].is_relative_to(source)
    assert package_root(work / "memory/test/snapshot.json") == work
    manifest = read_json(source / "data/manifest.json")
    atomic_json(source / "data/manifest.json", {**manifest, "changed": True})
    with pytest.raises(ValueError, match="changed"):
        dataset_source(work)


def test_warmup_build_collects_then_distills_and_publishes(tmp_path):
    source, work = tmp_path / "inputs", tmp_path / "run"
    frozen_dataset(source)
    before = {str(p): digest(p.read_bytes()) for p in source.rglob("*") if p.is_file()}
    def collect(**kwargs):
        assert not kwargs["collect_dev"] and Path(kwargs["dataset_root"]) == work
        assert load_dataset(work)[1] == load_dataset(source)[1]
        return {"history": str(work / "history/collected")}
    def distill(**kwargs):
        assert kwargs["source_history"] == str(work / "history/collected")
        snapshot = work / "memory/p0/snapshot.json"
        atomic_json(snapshot, {"published": True})
        return {"snapshot": str(snapshot)}
    args = entry.parser().parse_args(["--dataset-root", str(source), "--output-dir", str(work)])
    with patch("harnessedit.training.runner.train", side_effect=collect), patch(
            "harnessedit.training.distilled.prepare", side_effect=distill), patch(
            "harnessedit.training.entry.warmup_root", return_value=tmp_path / "shared"):
        result = entry.run(args)
    assert result["status"] == "completed" and list(result["stages"]) == ["collect", "distill"]
    assert before == {str(p): digest(p.read_bytes()) for p in source.rglob("*") if p.is_file()}
    assert not (tmp_path / "outputs").exists()


def test_old_qwen_publication_is_read_without_rewriting_assets(tmp_path):
    folder = tmp_path / "memory" / OLD_QWEN
    atomic_text(folder / "trajectories.jsonl", "")
    atomic_json(folder / "knowledge.json", {"memory_kind": "distilled_experience", "identity": "p0", "rules": []})
    write_snapshot(folder / "snapshot.json", trajectories=folder / "trajectories.jsonl", knowledge=folder / "knowledge.json")
    atomic_json(folder / "manifest.json", {"source_generator": {"id": OLD_QWEN, "model": "Qwen-Image-2.1"}})
    atomic_json(folder / "knowledge_active.json", {"snapshot": str((folder / "snapshot.json").relative_to(tmp_path)),
        "snapshot_sha256": digest((folder / "snapshot.json").read_bytes())})
    before = (folder / "manifest.json").read_bytes()
    assert resolve_snapshot(warmup_root=tmp_path, source_generator=QWEN) == folder / "snapshot.json"
    assert (folder / "manifest.json").read_bytes() == before


def test_fixed_workflow_keeps_warm_mode_and_native_routers(tmp_path):
    # Exercise actual suite binding and inspect the shared executor arguments.
    from tests.test_experiment_suite import SuiteTests
    fixture = SuiteTests(methodName="runTest")
    fixture.setUp()
    try:
        with patch("harnessedit.experiments.engine.runner.run_experiment", return_value={"status": "completed"}) as execute:
            result = benchmark.recipes.run(generator=QWEN, benchmarks=["risebench"],
                methods=["direct", "warm-frozen", "llm-router"], settings_override=fixture.options,
                results_root=fixture.root / "fixed", workflow="ReasonedPE", local_snapshot=fixture.snapshot(QWEN))
        calls = [c.kwargs for c in execute.call_args_list]
        assert calls[0]["mode"] == "direct" and calls[0]["workflow"] == ""
        warm = next(c for c in calls if c["mode"] == "warm-frozen")
        assert warm["workflow"] == "ReasonedPE" and warm["experience_snapshot"]
        router = next(c for c in calls if c.get("router_strategy") == "llm")
        assert router["workflow"] == ""
        assert result["status"] == "completed"
    finally:
        fixture.doCleanups()


def test_fixed_workflow_reads_execution_memory_without_changing_snapshot(tmp_path):
    from tests.helpers import request
    from tests.test_memory_retrieval import record
    folder = tmp_path / "memory"
    row = record("a", "Make the square red", "ReasonedPE", .8)
    atomic_text(folder / "trajectories.jsonl", json.dumps(row) + "\n")
    atomic_json(folder / "knowledge.json", {"memory_kind": "distilled_experience", "identity": "p0", "rules": []})
    snapshot = folder / "snapshot.json"
    write_snapshot(snapshot, trajectories=folder / "trajectories.jsonl", knowledge=folder / "knowledge.json")
    before = {str(p): digest(p.read_bytes()) for p in folder.iterdir()}
    runtime = build_runtime(tmp_path)
    runtime.router.routing["experience"].update(snapshot=str(snapshot), min_similarity=0)
    outcome = runtime.run(request(), output_dir=str(tmp_path / "runs"), workflow_name="ReasonedPE", evaluate_outcome=False)
    assert outcome.route_decision.selected_workflow == "ReasonedPE"
    assert outcome.route_decision.decision_evidence["matched_case_ids"]
    assert before == {str(p): digest(p.read_bytes()) for p in folder.iterdir()}


def test_baseline_auto_switches_only_selected_specialists(tmp_path):
    from contextlib import contextmanager
    args = benchmark.parser().parse_args(["--baseline-suite", "--benchmark", "risebench", "--output-dir", str(tmp_path / "run")])
    sessions, executed = [], []
    @contextmanager
    def running(generator, root, options):
        assert options['vlm_gpus'] == [0, 1, 2, 3]
        assert options['judge_gpus'] == [4, 5]
        assert options['generator_gpus'] == [6, 7]
        extra = options["serve_args"]
        if extra:
            assert extra[0] == "--prompt-enhancer"
            assert extra[-2:] == ["--pe-gpus", "0,1"]
        assert "prompt_enhancer" not in options
        sessions.append(extra[1] if extra else None)
        yield
    def execute(config, root, generator, *, methods=None, dry_run=False):
        if not dry_run:
            executed.append(methods)
        return {"jobs": [{"status": "planned" if dry_run else "completed"}]}
    with patch.object(benchmark, "_run", side_effect=execute), patch(
            "harnessedit.serving.studies.running", side_effect=running):
        result = benchmark.run(args)
    assert result["status"] == "completed"
    assert sessions == ["editthinker", "qwen-edit-pe", "hunyuan-promptenhancer-edit", None]
    assert executed == [[m] for m in sessions[:-1]] + [["boogu-edit-prompt"]]


def test_boogu_auto_uses_standard_services_for_each_generator(tmp_path):
    from contextlib import contextmanager
    args = benchmark.parser().parse_args(["--baseline-suite", "--method", "boogu",
        "--benchmark", "risebench", "--generator", "flux", "qwen_image2.1",
        "--output-dir", str(tmp_path / "run")])
    sessions, executed = [], []
    @contextmanager
    def running(generator, root, options):
        assert options["serve_args"] == []
        assert "prompt_enhancer" not in options
        assert options["vlm_gpus"] == [0, 1, 2, 3]
        assert options["judge_gpus"] == [4, 5]
        assert options["generator_gpus"] == [6, 7]
        sessions.append(generator)
        yield
    def execute(config, root, generator, *, methods=None, dry_run=False):
        assert config["methods"] == ["direct", "boogu-edit-prompt"]
        if not dry_run:
            executed.append((generator, methods))
        return {"jobs": [{"status": "planned" if dry_run else "completed"}]}
    with patch.object(benchmark, "_run", side_effect=execute), patch(
            "harnessedit.serving.studies.running", side_effect=running):
        result = benchmark.run(args)
    assert result["status"] == "completed"
    assert sessions == [FLUX, QWEN]
    assert executed == [(FLUX, ["boogu-edit-prompt"]), (QWEN, ["boogu-edit-prompt"])]


def test_report_only_uses_saved_matrix_without_loading_models(tmp_path):
    args = benchmark.parser().parse_args(["--mode", "direct", "--output-dir", str(tmp_path / "run")])
    cfg = benchmark.definition(args)
    atomic_json(tmp_path / "run/manifest.json", cfg)
    args = benchmark.parser().parse_args(["--resume", str(tmp_path / "run"), "--report-only"])
    with patch.object(benchmark.recipes, "report_study", return_value={}) as report, patch(
            "harnessedit.serving.studies.running", side_effect=AssertionError("report cannot load models")):
        result = benchmark.run(args)
    assert result["model_calls"] == 0 and report.call_count == 1


def test_real_distillation_publishes_from_external_readonly_history(tmp_path):
    from tests.test_distilled_experience import DistilledExperienceTests, CountingVLM
    from harnessedit.training.distilled import prepare
    from harnessedit.training.publication import load_training_snapshot
    fixture = DistilledExperienceTests(methodName="runTest")
    fixture.setUp()
    try:
        before = {str(p): digest(p.read_bytes()) for p in fixture.root.rglob("*") if p.is_file()}
        work = tmp_path / "workspace"
        args = entry.parser().parse_args(["--stage", "distill", "--dataset-root", str(fixture.root),
            "--settings", str(fixture.settings), "--output-dir", str(work), "--source-history", str(fixture.history)])
        with patch("harnessedit.training.distilled.prepare", side_effect=lambda **kwargs: prepare(backend=CountingVLM(), **kwargs)), patch(
                "harnessedit.training.entry.warmup_root", return_value=tmp_path / "shared"):
            result = entry.run(args)
        snapshot = Path(result["stages"]["distill"]["snapshot"])
        records, identity = load_training_snapshot(snapshot, [])
        assert records and identity["source_generator"]["id"] == QWEN
        assert package_root(snapshot) == work
        assert before == {str(p): digest(p.read_bytes()) for p in fixture.root.rglob("*") if p.is_file()}
    finally:
        fixture.doCleanups()


def test_mlp_entry_publishes_generator_specific_checkpoint(tmp_path):
    from harnessedit.training import router_entry
    checkpoint = tmp_path / "checkpoint"
    atomic_json(checkpoint / "manifest.json", {"router_id": "r0"})
    source, workspace = tmp_path / "inputs", tmp_path / "workspace"
    frozen_dataset(source)
    atomic_json(workspace / "dataset_source.json", {"path": str(source), "generator": FLUX,
        "manifest_sha256": digest((source / "data/manifest.json").read_bytes())})
    with patch("harnessedit.training.router_entry.published_asset", return_value=None), patch(
            "harnessedit.training.router_entry.warmup_root", return_value=tmp_path / "shared"), patch(
            "harnessedit.training.router_baselines.train", return_value={"checkpoint": str(checkpoint)}) as train:
        result = router_entry.main(["train", "--root", str(workspace), "--signature-source", "history"])
    assert result == 0
    assert train.call_args.kwargs["generator"] == FLUX
    assert train.call_args.kwargs["signature_source"] == "history"
    pointer = read_json(workspace / "routers" / FLUX / "active.json")
    assert pointer["path"] == str(checkpoint)


def test_warmup_resume_recovers_generator_and_rejects_cross_model_reuse(tmp_path):
    source, work = tmp_path / "inputs", tmp_path / "flux-work"
    frozen_dataset(source)
    atomic_json(work / "dataset_source.json", {"path": str(source), "generator": FLUX,
        "manifest_sha256": digest((source / "data/manifest.json").read_bytes())})
    args = entry.parser().parse_args(["--stage", "collect", "--resume", str(work)])
    with patch("harnessedit.training.runner.train", return_value={"history": "fixture"}) as collect, patch(
            "harnessedit.training.entry.warmup_root", return_value=tmp_path / "shared"):
        result = entry.run(args)
    assert result["generator"] == FLUX and collect.call_args.kwargs["generator"] == FLUX
    args.generator = QWEN
    with pytest.raises(ValueError, match="different generator"):
        entry.run(args)
