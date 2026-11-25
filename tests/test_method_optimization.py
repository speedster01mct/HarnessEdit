"""Contracts introduced by the manuscript audit; no external models or services."""
import copy
import io
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import patch

import pytest
from PIL import Image

from harnessedit.backends.image_payloads import image_data_url, request_image_cache
from harnessedit.common.paths import atomic_json, atomic_text, read_json
from harnessedit.config import load_mapping
from harnessedit.edit import _parser
from harnessedit.memory.knowledge import load_snapshot, write_snapshot
from harnessedit.primitives import ConstructStructure
from harnessedit.primitives.assemble_input import AssembleInput
from harnessedit.primitives.construct_structure import _build_structure_guide, _structure_spec
from harnessedit.primitives.sketch.layout import compile_layout
from harnessedit.primitives.sketch.validate import validate_semantics
from harnessedit.requirements import structure_blocked_goals
from harnessedit.router.candidate_policy import structure_needed
from harnessedit.router.proposal import ProposalPolicy
from harnessedit.router.workflow_plan import AXES, compose_plan, fixed_plan, hybrid_plan
from harnessedit.schemas import ConstraintSet, EditState, EvidenceItem, GoalResult, InformationGap, Need, ReasonResult
from harnessedit.testing import FakeStructureBackend, FakeVLMBackend
from harnessedit.router.plans import WorkflowEstimate
from tests.helpers import ROOT, build_runtime, inference_analysis, request
from tests.test_memory_retrieval import record


@pytest.fixture
def state(tmp_path):
    runtime = build_runtime(tmp_path)
    task = request()
    profiled, buckets = runtime.analyze(task)
    return EditState(task, profiled.task_profile, profiled.task_analysis, profiled.signature_result, buckets, str(tmp_path))


@pytest.mark.parametrize("requirements,inference,expected", [
    ({"text_changes": [{"layout": "lower right"}]}, False, False),
    ({"counts": [{"value": 3}]}, False, False),
    ({}, True, False),
    ({"text_changes": [{"layout": "two aligned columns"}]}, False, True),
    ({"relations": [{"relation": "left of"}, {"relation": "above"}]}, False, True),
])
def test_structure_needs_explicit_complex_geometry(state, requirements, inference, expected):
    analysis = inference_analysis(state.task_analysis) if inference else state.task_analysis
    assert structure_needed(replace(analysis, requirements=requirements)) is expected


def test_structure_dependencies_require_supported_target_state(state):
    state.task_analysis = inference_analysis(state.task_analysis)
    assert structure_blocked_goals(state.task_analysis) == {"g1"}
    assert _structure_spec(state, 160, 100)["goals"] == []
    condition, trace, cost = ConstructStructure(FakeStructureBackend(), {"enabled": True})(state)
    assert condition is None and trace.status == "no_op" and cost.structure_model_calls == 0
    state.reason_result = ReasonResult([], goal_results=[GoalResult("g1", "solved", "Place the solved target")])
    assert _structure_spec(state, 160, 100)["target_goal_ids"] == ["g1"]
    state.task_analysis = replace(state.task_analysis, unresolved_gaps=[InformationGap("fact", "missing name", "g1")])
    assert _structure_spec(state, 160, 100)["goals"] == []
    state.evidence_items = [EvidenceItem("text", "supported name", "fact", provenance={"gap_indices": [0]})]
    assert _structure_spec(state, 160, 100)["goals"]


def layout_spec(state):
    state.task_analysis = replace(state.task_analysis, requirements={"counts": [
        {"goal_id": "g1", "scope": "add", "value": 2, "target": "balloons"}]})
    return _structure_spec(state, 160, 100)


def nodes():
    return [{"goal_id": "g1", "kind": "ellipse", "name": "balloons", "box": [x, .2, .15, .2]}
            for x in (.2, .6)]


def test_layout_compiles_one_instance_per_node_and_preserves_counts(state):
    spec = layout_spec(state)
    plan = compile_layout({"layout_spec": {"nodes": nodes()}}, spec)
    checks = validate_semantics(plan["code"], "svg", plan["records"], spec["requirements"], (160, 100))
    assert checks["checked_counts"] == 1
    assert plan["code"].count("<ellipse") == 2
    assert "normalized_full_canvas" == plan["layout_spec"]["coordinate_system"]
    bad = compile_layout({"layout_spec": {"nodes": nodes()[:1]}}, spec)
    with pytest.raises(ValueError, match="count mismatch"):
        validate_semantics(bad["code"], "svg", bad["records"], spec["requirements"])


@pytest.mark.parametrize("change", [
    {"goal_id": "foreign"}, {"box": [0, 0, 1, 1]}, {"box": [float("nan"), 0, .1, .1]},
    {"box": [.95, 0, .1, .1]}, {"kind": "script"}, {"layer": True},
    {"color": 'url(http://example.invalid)'}, {"kind": "text", "exact_text": "invented label"},
])
def test_layout_rejects_unsafe_or_unsupported_geometry(state, change):
    spec = layout_spec(state)
    with pytest.raises(ValueError):
        compile_layout({"layout_spec": {"nodes": [{**nodes()[0], **change}]}}, spec)


def test_sparse_layout_bypasses_browser_and_keeps_source_as_edit_base(state):
    layout_spec(state)
    with patch("harnessedit.primitives.sketch.render._browser_screenshot", side_effect=AssertionError("no browser")):
        condition, trace, cost = ConstructStructure(FakeStructureBackend(),
            {"enabled": True, "sketch_type": "layout_v1"})(state)
    assert condition is not None
    assert condition.validation["renderer"] == "pillow_layout"
    assert cost.structure_model_calls == 1
    state.structure_condition = condition
    # Even a model mentioning Image 2 must not omit the geometry/appearance boundary.
    class Rewrite:
        last_usage = {}
        def think_json_messages(self, messages):
            return {"rewritten_prompt": "Add two balloons using Image 2.", "negative_prompt": ""}
    prepared, _, _ = AssembleInput(Rewrite())(state)
    assert prepared.images[0].role == "edit_base"
    assert prepared.images[-1].producer == "ConstructStructure"
    assert "perspective, lighting, material and occlusion" in prepared.prompt
    assert "Do not copy guide outlines" in prepared.prompt
    assert read_json(Path(condition.image.provenance["plan_path"]))["layout_spec"]["nodes"]


def test_overlay_preserves_semantic_colors(tmp_path):
    source = io.BytesIO()
    Image.new("RGB", (20, 10), "gray").save(source, format="PNG")
    rendered = Image.new("RGB", (20, 10), "white")
    rendered.paste("red", (1, 1, 8, 8))
    rendered.paste("blue", (11, 1, 18, 8))
    rendered.save(tmp_path / "raw.png")
    _build_structure_guide(source.getvalue(), tmp_path / "raw.png", tmp_path / "overlay.png", mode="overlay", opacity=.68)
    with Image.open(tmp_path / "overlay.png") as image:
        red, blue = image.getpixel((3, 3)), image.getpixel((13, 3))
    assert red[0] > red[1] and red[0] > red[2]
    assert blue[2] > blue[0] and blue[2] > blue[1]


def test_explicit_constraints_assemble_without_a_control_model(state):
    state.task_analysis = replace(state.task_analysis, ambiguities=[], unresolved_gaps=[], reasoning_requirements=[])
    state.task_signature = replace(state.task_signature, signature=replace(state.task_signature.signature,
        constraint_need=Need("low", "explicit", 1)))
    state.constraint_set = ConstraintSet(["Make the square red"], ["Keep the circle green"], [], [])
    prepared, trace, cost = AssembleInput(None)(state)
    assert trace.details["assembly_mode"] == "deterministic_constraints"
    assert cost.vlm_calls == 0 and "Keep the circle green" in prepared.prompt
    plan = fixed_plan("ConstrainedPE", state.task_signature, state.task_analysis)
    assert plan.calls == {} and plan.model_stages == ()


def test_cached_snapshots_are_readonly_and_revalidate_ancestors(tmp_path):
    atomic_text(tmp_path / "trajectories.jsonl", json.dumps(record("a", "car")) + "\n")
    atomic_json(tmp_path / "knowledge.json", {"memory_kind": "distilled_experience", "identity": "p0", "rules": []})
    parent = tmp_path / "snapshot.json"
    write_snapshot(parent, trajectories=tmp_path / "trajectories.jsonl", knowledge=tmp_path / "knowledge.json")
    child = tmp_path / "child.json"
    write_snapshot(child, trajectories=None, parent=parent)
    first = load_snapshot(child)
    assert load_snapshot(child) is first
    with pytest.raises(TypeError):
        first.records[0]["reward"] = 0
    mutable = copy.deepcopy(first.records)
    mutable[0]["reward"] = 0
    assert first.records[0]["reward"] != 0
    assert first.retrieval_view is first.retrieval_view
    atomic_text(tmp_path / "trajectories.jsonl", json.dumps(record("a", "different car")) + "\n")
    with pytest.raises(ValueError, match="changed"):
        load_snapshot(child)


def test_hybrid_composition_is_bounded_and_can_satisfy_three_step_dependencies(state):
    analysis = inference_analysis(state.task_analysis)
    analysis = replace(analysis, unresolved_gaps=[InformationGap("fact", "missing input", "g1")],
                       requirements={"relations": [{"relation": "left of"}, {"relation": "above"}]})
    fixed = {w: fixed_plan(w, state.task_signature, analysis) for w in ("EvidencePE", "ReasonedPE", "StructurePE")}
    fallback = hybrid_plan(fixed, state.task_signature, analysis)
    valid = compose_plan(["SearchEvidence", "Reason", "ConstructStructure"], fixed, state.task_signature, analysis)
    assert len([p for p in valid.primitives if p in AXES]) == 3
    for cores in (["Reason", "ConstructStructure"], ["SearchEvidence", "SearchEvidence"], ["Reason", "SearchEvidence"]):
        with pytest.raises(ValueError):
            compose_plan(cores, fixed, state.task_signature, analysis)
    class Client:
        calls, last_usage = 0, {}
        def think_json_messages(self, messages):
            self.calls += 1
            return {"hybrid_primitives": ["SearchEvidence", "Reason", "ConstructStructure"]}
    client = Client()
    policy = ProposalPolicy({}, client)
    context = {"prefix": "", "case_ids": [], "rule_ids": []}
    compiled, evidence = policy.compose(state.request, analysis, state.task_signature, fixed, fallback, context)
    assert compiled.primitives == valid.primitives and client.calls == 1
    assert evidence["composition_status"] == "validated"
    assert evidence["routing_cost"]["vlm_calls"] == 1


def test_image_encoding_is_request_scoped():
    with patch("harnessedit.backends.image_payloads.base64.b64encode", wraps=__import__("base64").b64encode) as encode:
        with request_image_cache():
            assert image_data_url(b"image bytes") == image_data_url(b"image bytes")
            assert encode.call_count == 1
        with request_image_cache():
            image_data_url(b"image bytes")
        assert encode.call_count == 2


def test_new_edit_and_paper_protocol_defaults():
    args = _parser().parse_args(["edit", "--image", "source.png", "--instruction", "red"])
    assert not args.evaluate
    paper = load_mapping(ROOT / "configs/experiments/extensions/tradeoff_paper.yaml")
    assert paper["effective_lambdas"] == [0, .01, .02, .03, .05, .08]
    assert paper["controls"] == ["direct", "warm-frozen"]
    assert paper["generators"] == ["flux2_klein_9b"] and paper["benchmarks"] == ["risebench"]
    assert not paper["timing"]["fallback"]["enabled"]


def test_paper_tradeoff_controls_and_lambdas_use_independent_m0(tmp_path):
    from harnessedit.experiments.extensions.tradeoff import execute
    from harnessedit.experiments.extensions.progress import work_plan
    config = load_mapping(ROOT / "configs/experiments/extensions/tradeoff_paper.yaml")
    jobs, exports = [], []
    def job(**kwargs):
        jobs.append(kwargs)
        return tmp_path / str(len(jobs))
    study = SimpleNamespace(config=config, root=tmp_path, progress=None,
        bindings={"flux2_klein_9b": {"path": "frozen-source-M0"}}, job=job,
        export_memory=lambda *args: exports.append(args))
    pools = {"risebench": [object()]}
    with patch("harnessedit.experiments.extensions.tradeoff.running", return_value=nullcontext()), patch(
            "harnessedit.experiments.extensions.tradeoff.timing_reference", return_value={"stages": {}}):
        execute(study, pools, {"risebench": {}})
    assert [j.get("mode", "warm-online") for j in jobs] == ["direct", "warm-frozen"] + ["warm-online"] * 6
    assert jobs[0]["memory"] is None
    assert all(j["memory"] == "frozen-source-M0" for j in jobs[1:])
    assert len(exports) == 6 and len(work_plan(config, pools)) == 8


def test_execution_context_is_deferred_and_keeps_numeric_support(state, tmp_path):
    rows = [record("a", "replace the car", "DirectPE", .4), record("b", "replace the car", "ReasonedPE", .8)]
    atomic_text(tmp_path / "trajectories.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    atomic_json(tmp_path / "knowledge.json", {"memory_kind": "distilled_experience", "identity": "p", "rules": []})
    write_snapshot(tmp_path / "snapshot.json", trajectories=tmp_path / "trajectories.jsonl", knowledge=tmp_path / "knowledge.json")
    policy = ProposalPolicy({"experience": {"snapshot": str(tmp_path / "snapshot.json"), "min_similarity": 0}}, FakeVLMBackend())
    plans = {name: fixed_plan(name, state.task_signature, state.task_analysis).to_dict() for name in ("DirectPE", "ReasonedPE")}
    context = policy.context(state.request, state.task_analysis, state.task_profile, state.task_signature,
                             candidates=plans, anchor="DirectPE")
    assert context["prefix"] == "" and context["case_ids"] == []
    assert context["preferences"]["ReasonedPE"]["correction"] > 0
    estimates = [WorkflowEstimate(name, plan=plan, selection_utility=.2 if name == "ReasonedPE" else 0)
                 for name, plan in plans.items()]
    chosen = policy.choose(state.request, state.task_analysis, state.task_signature, estimates, "DirectPE", context)
    assert chosen["matched_case_ids"] and context["prefix"]
    assert context["retrieval_summary"]["routing_actions"] == ["ReasonedPE"]
    assert all(r["selected_workflow"] == "ReasonedPE" for case in json.loads(context["prefix"])["cases"] for r in case["observations"])
