from __future__ import annotations

import copy
import io
import json
import os
import tempfile
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harnessedit.backends.chat import build_mllm_backend
from harnessedit.config import load_mapping, load_project_config, with_service_group
from harnessedit.common.identity import method_configuration
from harnessedit.common.paths import atomic_json
from harnessedit.experiments.engine.execution import judge_backend, judge_settings
from harnessedit.serving.pool import check_services
from tests.helpers import ROOT


class GroupJudgeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        environment = patch.dict(os.environ, {"EDITROUTER_SERVICE_MANIFEST": str(self.root / "pool.json")}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def test_four_workers_share_two_dedicated_27b_judges(self):
        base = load_project_config(ROOT / "configs")
        for group in range(4):
            config = with_service_group(base, group)
            for section in ("signature_llm", "mllm", "structure"):
                self.assertEqual(config.default[section]["model"], "Qwen3.5-9B")
                self.assertEqual(config.default[section]["base_url"], f"http://127.0.0.1:{8011 + 10 * group}/v1")
            evaluator = config.default["evaluator"]
            self.assertEqual(evaluator["model"], "Qwen3.8-27B")
            self.assertNotIn("base_urls", evaluator)
            self.assertEqual(evaluator["base_url"], f"http://127.0.0.1:{8051 + 10 * (group % 2)}/v1")
            backend = judge_backend(base, group, {"model": evaluator["model"]})
            self.assertEqual(backend.spec.base_url, evaluator["base_url"])
            self.assertFalse(backend.spec.default_params["enable_thinking"])
            self.assertEqual(build_mllm_backend(evaluator).spec.model, "Qwen3.8-27B")
            generator = config.generators[config.default["generator"]["name"]]
            self.assertEqual(generator["model"], "Qwen-Image-2.1")
            self.assertEqual(generator["base_url"], f"http://127.0.0.1:{8008 + 10 * (group % 2)}/v1")
            for benchmark in ("risebench", "krisbench"):
                settings = load_mapping(ROOT / "configs" / "benchmarks" / f"{benchmark}.yaml")
                values = judge_settings(settings, config, {"dataset_sha256": "fixture"})
                native_backend = judge_backend(base, group, values)
                self.assertEqual(native_backend.spec.model, evaluator["model"])
                self.assertEqual(native_backend.spec.base_url, evaluator["base_url"])
                self.assertFalse(native_backend.spec.default_params["enable_thinking"])
        self.assertEqual(base.default["mllm"]["base_url"], "http://127.0.0.1:8011/v1")

    def test_explicit_scoring_identity_is_preserved_and_old_plural_endpoint_is_ignored(self):
        atomic_json(self.root / "pool.json", {"groups": [{"group_id": 0,
            "vlm_base_url": "http://127.0.0.1:8111/v1", "generator_base_url": "http://127.0.0.1:8108/v1"}],
            "judges": [{"base_url": "http://127.0.0.1:9111/v1"}]})
        with patch.dict(os.environ, {"EDITROUTER_JUDGE_BASE_URLS": "http://127.0.0.1:9211/v1"}):
            base = load_project_config(ROOT / "configs")
            default = copy.deepcopy(base.default)
            default["evaluator"].update(use_service_group=False, model="old-judge",
                                        base_urls=["http://127.0.0.1:9311/v1"])
            config = with_service_group(replace(base, default=default), 0)
            self.assertEqual(config.default["evaluator"]["model"], "old-judge")
            self.assertNotIn("use_service_group", config.default["evaluator"])
            self.assertNotIn("base_urls", config.default["evaluator"])
            backend = judge_backend(config, 0, {"model": "old-judge"})
            self.assertEqual(backend.spec.base_url, "http://127.0.0.1:8051/v1")
            self.assertEqual(backend.spec.model, "old-judge")

    def test_service_checks_probe_only_selected_worker_pairs(self):
        from harnessedit.experiments.engine.execution import check_services as check_trial_services
        base = load_project_config(ROOT / "configs")
        with patch("harnessedit.serving.health.check_model_services") as health:
            check_trial_services(base, [2, 3], judge_model="Qwen3.8-27B")
            health.assert_called_once_with([2, 3], vlm_model="Qwen3.5-9B", judge_model="Qwen3.8-27B", judge_base_url="http://127.0.0.1:8051/v1", generator_model="Qwen-Image-2.1", generator_id="qwen_image2.1")
            with self.assertRaisesRegex(ValueError, "Judge must use the configured evaluator"):
                check_trial_services(base, [2], judge_model="old-judge")

    def test_judge_model_changes_cache_identity_but_endpoint_changes_do_not(self):
        base = load_project_config(ROOT / "configs")
        default = copy.deepcopy(base.default)
        default["evaluator"].update(base_url="http://other:9011/v1", base_urls=["http://other:9011/v1"])
        relocated = replace(base, default=default)
        self.assertEqual(method_configuration(base), method_configuration(relocated))
        default["evaluator"]["model"] = "Qwen3-VL-8B-Instruct"
        self.assertNotEqual(method_configuration(base), method_configuration(relocated))

    def test_four_groups_score_on_two_judges_after_framework_calls(self):
        seen, lock, barrier = [], threading.Lock(), threading.Barrier(4)
        def transport(request, **kwargs):
            payload = json.loads(request.data)
            url = request.full_url.removesuffix("/chat/completions")
            if payload["messages"][0]["content"] == "framework":
                barrier.wait(timeout=3)
            with lock:
                seen.append((url, payload["model"]))
            return json.dumps({"choices": [{"message": {"content": "Final Score: 4"}}],
                               "usage": {"completion_tokens": 5}}).encode(), {}
        base = load_project_config(ROOT / "configs")
        def call(group):
            framework = build_mllm_backend(with_service_group(base, group).default["mllm"])
            framework.think("framework")
            backend = judge_backend(base, group, {})
            answer = backend.think("score")
            return answer, framework.last_base_url, backend.last_base_url
        with patch("harnessedit.backends.chat.urlopen_with_retry", side_effect=transport):
            with ThreadPoolExecutor(max_workers=4) as executor:
                rows = list(executor.map(call, range(4)))
        for group, (answer, framework_url, judge_url) in enumerate(rows):
            expected = f"http://127.0.0.1:{8011 + 10 * group}/v1"
            self.assertEqual((answer, framework_url, judge_url), ("Final Score: 4", expected, f"http://127.0.0.1:{8051 + 10 * (group % 2)}/v1"))
        self.assertEqual(Counter(url for url, _ in seen),
                         Counter({**{f"http://127.0.0.1:{8011 + 10 * group}/v1": 1 for group in range(4)},
                                  "http://127.0.0.1:8051/v1": 2, "http://127.0.0.1:8061/v1": 2}))
        self.assertEqual({model for _, model in seen}, {"Qwen3.5-9B", "Qwen3.8-27B"})

    def test_health_check_catches_an_old_vlm_before_framework_or_scoring(self):
        class Response(io.BytesIO):
            status = 200
        def opened(url, **kwargs):
            model = "Qwen-Image-2.1" if ":8008/" in url else "Qwen3-VL-8B-Instruct"
            return Response(json.dumps({"model": model}).encode())
        with patch("harnessedit.serving.pool.build_opener") as opener:
            opener.return_value.open.side_effect = opened
            with self.assertRaisesRegex(RuntimeError, "group 0 VLM.*expected 'Qwen3.8-27B'"):
                check_services([0], vlm_model="Qwen3.8-27B", generator_model="Qwen-Image-2.1", generator_id="qwen_image2.1")
            self.assertEqual(opener.return_value.open.call_count, 2)

    def test_health_check_rejects_an_old_or_unidentified_generator_before_trials(self):
        class Response(io.BytesIO):
            status = 200
        for health in ({"model": "Qwen-Image-Edit-2511"}, {}):
            with self.subTest(health=health), patch("harnessedit.serving.pool.build_opener") as opener:
                opener.return_value.open.side_effect = lambda *args, **kwargs: Response(json.dumps(health).encode())
                with self.assertRaisesRegex(RuntimeError, "group 0 Generator.*expected 'Qwen-Image-2.1'"):
                    check_services([0], generator_model="Qwen-Image-2.1", generator_id="qwen_image2.1")

    def test_health_check_accepts_official_model_ids_and_directory_names(self):
        class Response(io.BytesIO):
            status = 200
        def opened(url, **kwargs):
            model = "Qwen-Image-2.1" if ":8008/" in url else "Qwen3.8-27B"
            return Response(json.dumps({"model": f"Qwen/{model}"}).encode())
        with patch("harnessedit.serving.pool.build_opener") as opener:
            opener.return_value.open.side_effect = opened
            check_services([0], vlm_model="Qwen3.8-27B", generator_model="Qwen-Image-2.1", generator_id="qwen_image2.1")

    def test_group_judge_follows_custom_vlm_url_without_environment_overrides(self):
        from harnessedit.config import _set_service_endpoints
        default = {"mllm": {"base_url": "http://127.0.0.1:8111/v1", "model": "Qwen3.8-27B", "api_key_env": "VLM_KEY"},
                   "evaluator": {"use_service_group": True, "base_url": "http://127.0.0.1:9011/v1",
                                 "base_urls": ["http://127.0.0.1:9011/v1"]}}
        _set_service_endpoints(default, {}, "", "")
        self.assertEqual(default["evaluator"]["base_url"], default["mllm"]["base_url"])
        self.assertNotIn("base_urls", default["evaluator"])
        self.assertEqual(default["evaluator"]["model"], "Qwen3.8-27B")
        self.assertEqual(default["evaluator"]["api_key_env"], "VLM_KEY")


if __name__ == "__main__":
    unittest.main()
