"""Independent replica scheduling, exercised without model services or CUDA."""
from __future__ import annotations

import json
import io
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from harnessedit.backends.chat import ChatBackendSpec, ChatCompletionBackend
from harnessedit.backends.generator import build_generator_backend
from harnessedit.config import load_project_config, with_service_group
from harnessedit.experiments.engine.online import feedback_policy
from harnessedit.common.concurrency import parallel_samples
from harnessedit.experiments.engine.online import run_batches
from harnessedit.registries import build_generator_registry
from harnessedit.serving.pool import (
    check_services,
    group_lease,
    load_pool,
    model_lease,
    resolve_groups,
    resolve_vlm_groups,
    service_group_urls,
)
from tests.helpers import ROOT, image_bytes


def pool(vlm=6, generator=2):
    return {role: [{"devices": str(offset + i), "base_url": f"http://127.0.0.1:{port + 10 * i}/v1"}
                   for i in range(count)]
            for role, count, port, offset in (("vlm", vlm, 8011, 0), ("generator", generator, 8008, vlm))}


class ModelPoolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "pool.json"
        self.manifest = pool()
        self.write_pool()
        environment = patch.dict(os.environ, {"EDITROUTER_SERVICE_MANIFEST": str(self.path)}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def write_pool(self):
        self.path.write_text(json.dumps(self.manifest))

    def test_auto_capacity_and_configuration_follow_independent_pools(self):
        self.assertEqual(resolve_groups("auto"), list(range(6)))
        with patch("harnessedit.serving.pool.build_opener", side_effect=AssertionError("manifest needs no port discovery")):
            self.assertEqual(resolve_vlm_groups("auto", model="model"), list(range(6)))
        self.assertEqual(service_group_urls(5), (self.manifest["vlm"][5]["base_url"],
                                               self.manifest["generator"][1]["base_url"]))
        config = load_project_config(ROOT / "configs")
        self.assertEqual(config.default["mllm"]["base_url"], self.manifest["vlm"][0]["base_url"])
        self.assertEqual(config.default["evaluator"]["base_url"], "http://127.0.0.1:8051/v1")
        with self.assertRaises(ValueError):
            service_group_urls(6)

    def test_official_pe_pool_uses_an_idle_replica_without_taking_a_judge(self):
        self.manifest = pool(5, 1)
        self.manifest["prompt_enhancer"] = [
            {"devices": str(6 + i), "base_url": f"http://127.0.0.1:{8079 + i * 10}/v1",
             "method": "qwen-edit-pe", "model": "Qwen-Image-2.1-PE-I2I"} for i in range(2)]
        self.write_pool()
        self.assertEqual(resolve_groups("auto"), [0, 1, 2, 3, 4])
        endpoints = [row["base_url"] for row in self.manifest["prompt_enhancer"]]
        with patch("harnessedit.serving.pool.random.SystemRandom.shuffle", return_value=None):
            with model_lease(endpoints[0]) as first:
                self.assertEqual(first, endpoints[0])
                with model_lease(endpoints[0]) as second:
                    self.assertEqual(second, endpoints[1])
                    with model_lease(self.manifest["vlm"][0]["base_url"]) as judge:
                        self.assertEqual(judge, self.manifest["vlm"][0]["base_url"])

    def test_missing_manifest_discovers_four_vlms_and_two_judges_and_generators(self):
        self.manifest = pool(4, 2)
        self.manifest['judge'] = [{'devices': str(i + 4), 'model': 'Qwen3.8-27B',
                                  'base_url': f'http://127.0.0.1:{8051 + i * 10}/v1'} for i in range(2)]
        self.path.unlink()
        health = {}
        for role, entries in self.manifest.items():
            for entry in entries:
                health[entry["base_url"].removesuffix("/v1") + "/health"] = {
                    "model": {"vlm": "Qwen3.5-9B", "judge": "Qwen3.8-27B", "generator": "BAGEL-7B-MoT"}[role],
                    "visible_devices": entry["devices"],
                    **({"generator_id": "bagel_7b_mot"} if role == "generator" else {})}
        def open_health(url, **kwargs):
            if url not in health:
                raise OSError("not running")
            response = io.BytesIO(json.dumps(health[url]).encode())
            response.status = 200
            return response
        with patch("harnessedit.serving.pool.build_opener") as opener:
            opener.return_value.open.side_effect = open_health
            self.assertEqual(resolve_groups("auto"), list(range(4)))
            self.assertEqual(opener.return_value.open.call_count, 8)
            config = load_project_config(ROOT / "configs", generator="bagel_7b_mot")
            for worker in range(4):
                assigned = with_service_group(config, worker)
                self.assertEqual(assigned.default["mllm"]["base_url"], self.manifest["vlm"][worker]["base_url"])
                self.assertEqual(assigned.default["evaluator"]["base_url"], self.manifest["judge"][worker % 2]["base_url"])
                self.assertEqual(assigned.generators["bagel_7b_mot"]["base_url"],
                                 self.manifest["generator"][worker % 2]["base_url"])
            self.assertEqual(opener.return_value.open.call_count, 8)
        self.assertFalse(self.path.exists())
        self.assertEqual(len(load_pool()["generator"]), 2)

    def test_discovered_pool_keeps_custom_ports_and_missing_replica_mapping(self):
        self.path.unlink()
        def open_health(url, **kwargs):
            port = int(url.split(":")[2].split("/")[0])
            if port in {9011, 9031, 9041}:
                model, device = "vlm", str((port - 9011) // 10)
            elif port == 9008:
                model, device = "generator", "7"
            else:
                raise OSError("not running")
            response = io.BytesIO(json.dumps({"model": model, "visible_devices": device}).encode())
            response.status = 200
            return response
        with patch.dict(os.environ, {"EDITROUTER_VLM_BASE_PORT": "9011", "EDITROUTER_GENERATOR_BASE_PORT": "9008"}), \
                patch("harnessedit.serving.pool.build_opener") as opener:
            opener.return_value.open.side_effect = open_health
            self.assertEqual(resolve_groups("auto"), [0, 1, 2])
            self.assertEqual(service_group_urls(2), ("http://127.0.0.1:9041/v1", "http://127.0.0.1:9008/v1"))
        self.assertIsNone(load_pool())

    def test_six_vlm_and_two_generator_requests_run_together_without_duplicate_leases(self):
        barrier = threading.Barrier(8, timeout=4)
        def request(role, index):
            with model_lease(self.manifest[role][index]["base_url"]) as url:
                barrier.wait()
                return role, url
        with ThreadPoolExecutor(max_workers=8) as workers:
            futures = [workers.submit(request, role, index) for role in ("vlm", "generator")
                       for index in range(len(self.manifest[role]))]
            rows = [future.result(timeout=6) for future in futures]
        for role in ("vlm", "generator"):
            self.assertEqual({url for kind, url in rows if kind == role},
                             {entry["base_url"] for entry in self.manifest[role]})

    def test_framework_and_judge_stay_on_own_vlm_and_generator_uses_free_replica(self):
        self.manifest = pool(2, 2)
        self.write_pool()
        answer = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        config = load_project_config(ROOT / "configs")
        spec = build_generator_registry(config.generators).get(config.default["generator"]["name"])
        backend = build_generator_backend(spec)
        with patch("harnessedit.serving.pool.random.SystemRandom.shuffle", return_value=None):
            with model_lease(self.manifest["vlm"][1]["base_url"]), \
                    patch("harnessedit.backends.chat.urlopen_with_retry", return_value=(answer, {})) as transport:
                for name in ("framework", "benchmark_judge"):
                    client = ChatCompletionBackend(ChatBackendSpec(name, self.manifest["vlm"][0]["base_url"], "model"))
                    self.assertEqual(client.think("edit"), "ok")
                    self.assertEqual(client.last_base_url, self.manifest["vlm"][0]["base_url"])
                    self.assertEqual(transport.call_args.args[0].full_url, client.last_base_url + "/chat/completions")
            with model_lease(self.manifest["generator"][0]["base_url"]), \
                    patch("harnessedit.backends.generator.urlopen_with_retry", return_value=(image_bytes(), "image/png")) as transport:
                backend.generate("edit", image_bytes())
                self.assertEqual(transport.call_args.args[0].full_url,
                                 self.manifest["generator"][1]["base_url"] + "/images/edits")

    def test_endpoint_lease_is_shared_with_a_separate_process(self):
        self.manifest = pool(2, 1)
        self.write_pool()
        url = self.manifest["vlm"][0]["base_url"]
        script = ('import sys\nfrom harnessedit.serving.pool import model_lease\n'
                  'with model_lease(sys.argv[1]) as url:\n print(url,flush=True)\n sys.stdin.read(1)\n')
        child = subprocess.Popen([sys.executable, "-c", script, url], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        try:
            borrowed = child.stdout.readline().strip()
            self.assertIn(borrowed, [item["base_url"] for item in self.manifest["vlm"]])
            waiting, entered = threading.Event(), threading.Event()
            def same_vlm():
                waiting.set()
                with model_lease(url):
                    entered.set()
            worker = threading.Thread(target=same_vlm)
            worker.start()
            self.assertTrue(waiting.wait(2))
            try:
                self.assertFalse(entered.wait(.05))
                with model_lease(self.manifest["vlm"][1]["base_url"]) as other:
                    self.assertNotEqual(other, borrowed)
            finally:
                child.stdin.write("x")
                child.stdin.flush()
                worker.join(4)
            self.assertTrue(entered.is_set())
            self.assertEqual(child.wait(timeout=4), 0)
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=4)

    def test_transport_failure_releases_replica_and_custom_urls_stay_pinned(self):
        self.manifest = pool(1, 1)
        self.write_pool()
        url = self.manifest["vlm"][0]["base_url"]
        with self.assertRaisesRegex(RuntimeError, "transport"):
            with model_lease(url):
                raise RuntimeError("transport")
        with model_lease(url) as actual:
            self.assertEqual(actual, url)
        custom = "http://127.0.0.1:9999/v1"
        with model_lease(custom) as actual:
            self.assertEqual(actual, custom)

    def test_single_gpu_shared_models_cannot_infer_concurrently(self):
        self.manifest = pool(1, 1)
        self.manifest["generator"][0]["devices"] = "0"
        self.write_pool()
        waiting, entered = threading.Event(), threading.Event()
        def generate():
            waiting.set()
            with model_lease(self.manifest["generator"][0]["base_url"]):
                entered.set()
        with model_lease(self.manifest["vlm"][0]["base_url"]):
            worker = threading.Thread(target=generate)
            worker.start()
            self.assertTrue(waiting.wait(2))
            self.assertFalse(entered.wait(.05))
        worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(entered.is_set())

    def test_health_checks_cover_every_replica_once(self):
        calls = []
        class Response:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return b'{"model": "same-model"}'
        class Opener:
            def open(self, url, **kwargs):
                calls.append(url)
                return Response()
        with patch("harnessedit.serving.pool.build_opener", return_value=Opener()):
            check_services(resolve_groups("auto"), vlm_model="same-model", generator_model="same-model")
        expected = {item["base_url"].removesuffix("/v1") + "/health"
                    for role in self.manifest.values() for item in role}
        self.assertEqual(set(calls), expected)
        self.assertEqual(len(calls), 8)

    def test_pool_validation_rejects_missing_roles_and_duplicate_urls(self):
        for invalid in ({"vlm": self.manifest["vlm"]}, {"vlm": [], "generator": self.manifest["generator"]},
                        {"vlm": self.manifest["vlm"], "generator": self.manifest["vlm"]}):
            with self.subTest(invalid=invalid):
                self.path.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    load_pool()

    def test_online_feedback_width_matches_vlm_entrances_and_preserves_resume(self):
        policy = feedback_policy(resolve_groups("auto"), None, has_history=False, batch_size="auto")
        self.assertEqual(policy, {"mode": "batched", "batch_size": 6})
        self.assertEqual(feedback_policy([0, 1], policy, has_history=True, batch_size=4), policy)
        self.assertEqual(feedback_policy([0, 1], None, has_history=False, batch_size=6), policy)
        for size in (0, True, 1.5):
            with self.assertRaises(ValueError):
                feedback_policy([0], None, has_history=False, batch_size=size)

    def test_online_gives_each_vlm_one_task_before_committing_even_for_fast_jobs(self):
        groups = resolve_groups("auto")
        policy = feedback_policy(groups, None, has_history=False, batch_size="auto")
        memory, observations, commits = [], {}, []
        def process(item, worker, index):
            observations[item] = list(memory)
            return {"item": item, "worker": worker}
        def commit(rows):
            self.assertEqual(len({row["worker"] for row in rows}), len(rows))
            values = [row["item"] for row in rows]
            commits.append(values)
            memory.extend(values)
        run_batches(items=list(range(13)), groups=groups, policy=policy,
            state_path=self.path.parent / "state.json", process=process, save=lambda row: None,
            commit=commit, resolved=lambda row: True, verify_prefix=lambda rows: None, verify_wave=lambda rows: None)
        self.assertEqual(commits, [list(range(6)), list(range(6, 12)), [12]])
        self.assertTrue(all(observations[item] == [] for item in range(6)))
        self.assertTrue(all(observations[item] == list(range(6)) for item in range(6, 12)))
        self.assertEqual(observations[12], list(range(12)))

    def test_ordinary_entrances_refill_without_waiting_for_a_slow_vlm_task(self):
        groups = resolve_groups("auto")
        first = threading.Barrier(6, timeout=3)
        release, guard, counts = threading.Event(), threading.Lock(), Counter()
        def process(item, worker, index):
            if index < 6:
                first.wait()
            if worker == 0 and index < 6:
                if not release.wait(3):
                    raise AssertionError("fast entrances waited for the slow case")
            with guard:
                counts[worker] += 1
                if sum(count for group, count in counts.items() if group != 0) >= 8:
                    release.set()
            return item
        try:
            rows = list(parallel_samples(range(18), groups, process))
        finally:
            release.set()
        self.assertEqual(sorted(item for _, item in rows), list(range(18)))
        self.assertEqual(set(counts), set(groups))
        self.assertTrue(any(counts[group] > 1 for group in groups if group != 0))

    def test_vlm_task_entrance_is_reentrant_and_held_while_waiting_for_generation(self):
        waiting, entered, finished = threading.Event(), threading.Event(), threading.Event()
        def competing_task():
            waiting.set()
            with group_lease(0):
                entered.set()
            finished.set()
        with group_lease(0):
            with group_lease(0):  # Runner/CLI nesting must not deadlock.
                thread = threading.Thread(target=competing_task)
                thread.start()
                self.assertTrue(waiting.wait(2))
                self.assertFalse(entered.wait(.05))
                # An entrance holds no Generator: other workers may still use it.
                with model_lease(self.manifest["generator"][0]["base_url"]):
                    self.assertFalse(entered.is_set())
        thread.join(3)
        self.assertTrue(finished.is_set())

    def test_publish_and_remove_independent_pool_preserve_owner_checks(self):
        from harnessedit.serving.pool import main
        args = ["services", "publish", "--owner-pid", "123", "--host", "127.0.0.1",
                "--vlm-base-port", "8011", "--generator-base-port", "8008", "--port-stride", "10",
                "--vlm-devices", "1", "--vlm-devices", "3", "--generator-devices", "7"]
        with patch.object(sys, "argv", args):
            main()
        actual = load_pool()
        self.assertEqual([item["devices"] for item in actual["vlm"]], ["1", "3"])
        self.assertEqual(actual["generator"][0]["devices"], "7")
        self.assertNotIn("groups", actual)
        with patch.object(sys, "argv", ["services", "remove", "--owner-pid", "456"]):
            main()
        self.assertTrue(self.path.is_file())
        with patch.object(sys, "argv", ["services", "remove", "--owner-pid", "123"]):
            main()
        self.assertFalse(self.path.exists())

    def test_publish_prompt_enhancer_pool_keeps_five_judge_entrances(self):
        from harnessedit.serving.pool import main
        args = ["services", "publish", "--owner-pid", "123", "--host", "127.0.0.1",
                "--vlm-base-port", "8011", "--generator-base-port", "8008", "--port-stride", "10",
                "--generator-devices", "2", "--pe-devices", "0", "--pe-devices", "1",
                "--pe-method", "qwen-edit-pe", "--pe-model", "Qwen-Image-2.1-PE-I2I"]
        for device in range(3, 8):
            args.extend(["--vlm-devices", str(device)])
        with patch.object(sys, "argv", args):
            main()
        actual = load_pool()
        self.assertEqual(resolve_groups("auto"), list(range(5)))
        self.assertEqual([item["devices"] for item in actual["vlm"]], [str(device) for device in range(3, 8)])
        self.assertEqual([item["base_url"] for item in actual["prompt_enhancer"]],
                         ["http://127.0.0.1:8079/v1", "http://127.0.0.1:8089/v1"])
        self.assertTrue(all(item["method"] == "qwen-edit-pe" for item in actual["prompt_enhancer"]))
        self.assertTrue(all(item["model"] == "Qwen-Image-2.1-PE-I2I" for item in actual["prompt_enhancer"]))


if __name__ == "__main__":
    unittest.main()
