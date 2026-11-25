from __future__ import annotations

import os
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harnessedit.common.costs import method_cost, method_calls
from harnessedit.common.paths import benchmarks_root, inside, project_path, project_root
from harnessedit.experiments.paths import benchmark_output_root
from harnessedit.memory.quality import quality


class EvaluationContractTests(unittest.TestCase):
    def test_benchmark_entrypoints_share_configured_output_roots(self):
        from harnessedit.config import load_mapping
        settings = load_mapping(project_root() / "configs/experiments/legacy.yaml")
        self.assertEqual(benchmark_output_root("risebench"), project_root() / settings["output_root"] / "standalone/risebench/qwen_image_edit_local")
        self.assertEqual(benchmark_output_root("risebench", warmup=True), project_path(settings["memory"]["warmup_root"]))

    def test_external_judge_does_not_change_method_cost_or_calls(self):
        costs = {"routing": {"vlm_calls": 1}, "pe": {"vlm_calls": 2},
                 "generator": {"edit_calls": 1}, "evaluation": {"vlm_calls": 1000}}
        self.assertEqual(method_cost(costs, {"vlm_calls": .1, "edit_calls": 1}), 1.3)
        self.assertEqual(method_calls(costs), 4)
        costs["evaluation"] = {"vlm_calls": 9999, "input_tokens": 100000}
        self.assertEqual(method_calls(costs), 4)

    def test_root_is_independent_of_working_directory(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            try:
                os.chdir(temporary)
                self.assertEqual(project_path("configs"), project_root() / "configs")
                with patch.dict(os.environ, {"EDITROUTER_BENCHMARKS_ROOT": "../my-benchmarks"}):
                    self.assertEqual(benchmarks_root({}), project_root().parent / "my-benchmarks")
                    self.assertEqual(benchmarks_root({}, "../edit_benchmarks"), project_root().parent / "edit_benchmarks")
            finally:
                os.chdir(previous)

    def test_containment(self):
        for value in ("../outside.png", "/outside.png"):
            with self.assertRaises(ValueError):
                inside(Path(tempfile.gettempdir()), value)




    def test_service_pool_need_not_start_at_zero(self):
        from harnessedit.config import load_project_config
        with patch("harnessedit.config.load_pool", return_value={"groups": [{"group_id": 5}]}), \
             patch("harnessedit.config.service_group_urls", return_value=("http://localhost:9051/v1", "http://localhost:9048/v1")) as urls, \
             patch.dict(os.environ, {"EDITROUTER_VLM_BASE_URL": "", "EDITROUTER_GENERATOR_BASE_URL": "", "EDITROUTER_SERVICE_GROUP": ""}):
            config = load_project_config(project_root() / "configs")
        urls.assert_called_once_with(5)
        self.assertEqual(config.default["mllm"]["base_url"], "http://localhost:9051/v1")

    def test_explicit_reward_not_reweighted(self):
        outcome = {"valid": True, "learning_reward": .7, "evaluation_context_id": "context"}
        self.assertEqual(quality(outcome, {"visual_quality": 100}), .7)
        self.assertEqual(quality(outcome), .7)
        for value in (True, float("nan"), -1, 2):
            with self.assertRaises(ValueError):
                quality({**outcome, "learning_reward": value})
