from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

from harnessedit.config import ProjectConfig, with_service_group
from harnessedit.serving.pool import (
    file_lease,
    parse_group_ids,
    resolve_groups,
    resolve_vlm_groups,
    service_group_urls,
    stop_service_groups,
    _live_groups,
)


class VLMServingTests(unittest.TestCase):
    def test_editthinker_generation_enables_cache_disabled_in_training_checkpoint(self):
        import numpy as np
        from harnessedit.serving.qwen3_vl import _generate, _parser
        class Inputs(dict):
            def to(self, device):
                return self
        processor = Mock()
        processor.apply_chat_template.return_value = Inputs(input_ids=np.array([[1, 2]]))
        processor.batch_decode.return_value = ["<score>{}</score><answer>edit</answer>"]
        model = SimpleNamespace(device="cpu", generation_config=SimpleNamespace(eos_token_id=4),
                                generate=Mock(return_value=np.array([[1, 2, 3, 4]])))
        args = _parser().parse_args([])
        args.method, args.model_name = "editthinker", "EditThinker-8B"
        _generate(processor, model, SimpleNamespace(inference_mode=nullcontext),
                  {"model": "EditThinker-8B", "messages": [{"role": "user", "content": "feedback"}]}, args)
        self.assertTrue(model.generate.call_args.kwargs["use_cache"])

    def test_official_edit_pe_passes_sampling_seed_and_image_cap(self):
        import numpy as np
        from PIL import Image
        from harnessedit.backends.image_payloads import image_data_url
        from harnessedit.serving.qwen3_vl import _generate, _parser
        import io

        class Inputs(dict):
            def to(self, device):
                return self
        class Processor:
            tokenizer = SimpleNamespace(eos_token_id=4)
            def apply_chat_template(self, messages, **kwargs):
                self.messages, self.template = messages, kwargs
                return Inputs(input_ids=np.array([[1, 2]]))
            def create_mm_token_type_ids(self, tokens):
                return np.zeros_like(tokens)
            def batch_decode(self, generated, **kwargs):
                return ['reasoning</think>{"rewritten_prompt":"Make it red."}']
        output = io.BytesIO()
        Image.new("RGB", (2048, 2048)).save(output, format="PNG")
        args = _parser().parse_args([])
        args.method, args.image_max_pixels = "qwen-edit-pe", 1024 * 1024
        args.model_name = "Qwen-Image-2.1-PE-I2I"
        processor = Processor()
        model = SimpleNamespace(device="cpu", generation_config=SimpleNamespace(eos_token_id=4),
            generate=Mock(return_value=np.array([[1, 2, 3, 4]])))
        torch = SimpleNamespace(inference_mode=nullcontext, manual_seed=Mock())
        content, usage, finish = _generate(processor, model, torch, {"model": args.model_name,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_data_url(output.getvalue())}}]}],
            "temperature": 1., "top_p": .95, "top_k": 20, "seed": 42, "max_tokens": 24000,
            "chat_template_kwargs": {"enable_thinking": True}}, args)
        self.assertEqual(processor.messages[0]["content"][0]["image"].size, (1024, 1024))
        self.assertTrue(processor.template["enable_thinking"])
        torch.manual_seed.assert_called_once_with(42)
        kwargs = model.generate.call_args.kwargs
        self.assertEqual((kwargs["temperature"], kwargs["top_p"], kwargs["top_k"]), (1., .95, 20))
        self.assertEqual(kwargs["max_new_tokens"], 24000)
        self.assertEqual(kwargs["pad_token_id"], 4)
        self.assertIn("mm_token_type_ids", kwargs)
        self.assertIn("</think>", content)
        self.assertEqual(finish, "stop")

    def test_qwen38_uses_non_thinking_template_and_separates_prompt_tokens(self):
        import numpy as np
        from harnessedit.serving.qwen3_vl import _generate, _parser

        class Inputs(dict):
            def to(self, device):
                return self
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                self.messages, self.kwargs = messages, kwargs
                return Inputs(input_ids=np.array([[1, 2]]))
            def batch_decode(self, generated, **kwargs):
                np.testing.assert_array_equal(generated, [[3, 4]])
                return ['{"ok": true}']
        processor = Processor()
        model = SimpleNamespace(device="cpu", generation_config=SimpleNamespace(eos_token_id=4), generate=lambda **kwargs: np.array([[1, 2, 3, 4]]))
        defaults = _parser().parse_args([])
        self.assertIn("Qwen3.8-27B", defaults.model_path)
        payload = {"messages": [{"role": "user", "content": "Return JSON"}]}
        result, usage, finish = _generate(processor, model, SimpleNamespace(inference_mode=nullcontext), payload, defaults)
        self.assertEqual(result, '{"ok": true}')
        self.assertFalse(processor.kwargs["enable_thinking"])
        self.assertFalse(processor.kwargs["preserve_thinking"])
        self.assertEqual(usage["prompt_tokens"], 2)
        self.assertEqual(usage["completion_tokens"], 2)
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        _generate(processor, model, SimpleNamespace(inference_mode=nullcontext), payload, defaults)
        self.assertTrue(processor.kwargs["enable_thinking"])

    def test_vlm_rejects_malformed_template_settings_before_inference(self):
        from harnessedit.serving.qwen3_vl import _generate, _parser
        for template in ([], {"enable_thinking": "false"}):
            with self.subTest(template=template), self.assertRaises(ValueError):
                _generate(None, None, None, {"messages": [{"content": "JSON"}],
                    "chat_template_kwargs": template}, _parser().parse_args([]))

    def test_vlm_rejects_a_different_model_before_processing_inputs(self):
        from harnessedit.serving.qwen3_vl import _generate, _parser
        with self.assertRaisesRegex(ValueError, "loaded service serves 'Qwen3.8-27B'"):
            _generate(None, None, None, {"model": "Qwen3-VL-8B-Instruct"}, _parser().parse_args([]))

    def test_service_responses_report_served_identity_and_generator_rejects_mismatches(self):
        import harnessedit.serving.qwen3_vl as qwen3_vl
        import harnessedit.serving.image_edit as image_edit
        class App:
            def __init__(self, **kwargs):
                self.routes = {}
            def route(self, path):
                def register(fn):
                    self.routes[path] = fn
                    return fn
                return register
            get = post = route
        class HTTPError(Exception):
            def __init__(self, status_code, detail):
                self.status_code = status_code
                super().__init__(detail)
        # Test endpoint contracts without a running server, model or CUDA.
        with patch.dict(sys.modules, fastapi=SimpleNamespace(FastAPI=App, HTTPException=HTTPError)):
            args = qwen3_vl._parser().parse_args([])
            app = qwen3_vl._create_app(None, None, None, args)
            with patch.object(qwen3_vl, "_generate", return_value=("ok", {}, "stop")):
                result = app.routes["/v1/chat/completions"]({"model": "Qwen/Qwen3.8-27B"})
                self.assertEqual(result["model"], "Qwen3.8-27B")
            from PIL import Image
            args = image_edit._parser().parse_args([])
            spec = image_edit.resolve(args)
            import harnessedit.serving.generator_adapters.qwen as qwen
            app = image_edit.create_app(qwen, None, SimpleNamespace(__version__="test"), args, spec, "single", "test")
            with patch.object(qwen, "edit", return_value=(Image.new("RGB", (8, 8), "red"), {"steps": 40})) as inference:
                with self.assertRaises(HTTPError) as rejected:
                    app.routes["/v1/images/edits"]({"model": "Qwen-Image-Edit-2511"})
                self.assertEqual(rejected.exception.status_code, 400)
                inference.assert_not_called()
                result = app.routes["/v1/images/edits"]({"model": "Qwen/Qwen-Image-2.1", "prompt": "edit"})
                self.assertEqual(result["model"], "Qwen-Image-2.1")

    def test_chat_client_sends_official_thinking_parameter_to_the_group_service(self):
        from harnessedit.backends.chat import ChatBackendSpec, ChatCompletionBackend
        backend = ChatCompletionBackend(ChatBackendSpec("test", "http://127.0.0.1:8011/v1", "Qwen3.8-27B",
            default_params={"enable_thinking": False}))
        response = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        with patch("harnessedit.backends.chat.urlopen_with_retry", return_value=(response, {})) as transport:
            self.assertEqual(backend.think("hello"), "ok")
        sent = json.loads(transport.call_args.args[0].data)
        self.assertNotIn("enable_thinking", sent)
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})


class ServicePoolTests(unittest.TestCase):
    def test_stop_only_owned_group_including_stubborn_worker(self) -> None:
        command = (
            "import signal,subprocess,sys,time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print('ready', flush=True)\n"
            "time.sleep(60)\n"
        )
        owned = subprocess.Popen([sys.executable, "-u", "-c", command],
                                 start_new_session=True, stdout=subprocess.PIPE, text=True)
        unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                     start_new_session=True)
        try:
            self.assertEqual(owned.stdout.readline().strip(), "ready")
            stop_service_groups([owned.pid], grace_seconds=0.05)
            owned.wait(timeout=3)
            self.assertEqual(_live_groups({owned.pid}), set())
            self.assertIsNone(unrelated.poll())
            stop_service_groups([owned.pid], grace_seconds=0)  # Idempotent.
        finally:
            for proc in (owned, unrelated):
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=3)
            owned.stdout.close()

    def test_stop_rejects_unsafe_group_ids(self) -> None:
        for groups in ([0], [-1], [1], [os.getpgrp()]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                stop_service_groups(groups, grace_seconds=0)

    def test_auto_tracks_the_actual_pool_and_custom_ports(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "pool.json"
            groups = [
                {
                    "group_id": index,
                    "vlm_base_url": f"http://127.0.0.1:{9011 + 10 * index}/v1",
                    "generator_base_url": f"http://127.0.0.1:{9008 + 10 * index}/v1",
                }
                for index in range(2)
            ]
            manifest.write_text(json.dumps({"groups": groups}))
            with patch.dict(
                os.environ, {"EDITROUTER_SERVICE_MANIFEST": str(manifest)}, clear=True
            ):
                self.assertEqual(resolve_groups("auto"), [0, 1])
                self.assertEqual(
                    service_group_urls(1),
                    (groups[1]["vlm_base_url"], groups[1]["generator_base_url"]),
                )
                with self.assertRaises(ValueError):
                    service_group_urls(2)

    def test_missing_pool_requires_live_services_instead_of_a_phantom_worker(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(
                os.environ,
                {"EDITROUTER_SERVICE_MANIFEST": str(Path(temp) / "missing.json")},
                clear=True,
            ), patch("harnessedit.serving.pool.build_opener") as opener:
                opener.return_value.open.side_effect = OSError("not running")
                with self.assertRaisesRegex(RuntimeError, "No vlm replicas found"):
                    resolve_groups("auto")
                self.assertEqual(
                    service_group_urls(3),
                    ("http://127.0.0.1:8041/v1", "http://127.0.0.1:8038/v1"),
                )

    def test_group_validation_rejects_duplicates_and_empty_tokens(self) -> None:
        for value in ("0,0", "0,", "", "-1", "zero"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_group_ids(value)

    def test_distillation_auto_probes_vlms_without_generator_or_manifest(self) -> None:
        calls = []
        class Response:
            status = 200
            def __init__(self, model): self.model = model
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return json.dumps({"model": self.model}).encode()
        class Opener:
            def open(self, url, **kwargs):
                calls.append(url)
                port = int(url.split(":")[2].split("/")[0])
                group = (port - 9011) // 10
                if group == 7:
                    raise OSError("not running")
                return Response("other-model" if group == 6 else "vlm-model")
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
                "EDITROUTER_SERVICE_MANIFEST": str(Path(temp) / "missing.json"),
                "EDITROUTER_VLM_BASE_PORT": "9011"}, clear=True), \
                patch("harnessedit.serving.pool.build_opener", return_value=Opener()):
            self.assertEqual(resolve_vlm_groups("auto", model="vlm-model"), list(range(6)))
            self.assertEqual(len(calls), 8)
            self.assertTrue(all(url.endswith("/health") for url in calls))
            calls.clear()
            self.assertEqual(resolve_vlm_groups("0,2,5", model="vlm-model"), [0, 2, 5])
            self.assertFalse(calls)

    def test_distillation_auto_requires_a_discovered_vlm(self) -> None:
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
                "EDITROUTER_SERVICE_MANIFEST": str(Path(temp) / "missing.json")}, clear=True), \
                patch("harnessedit.serving.pool.build_opener") as opener:
            opener.return_value.open.side_effect = OSError("not running")
            with self.assertRaisesRegex(RuntimeError, "No VLM replicas found"):
                resolve_vlm_groups("auto", model="vlm-model")

    def test_group_override_does_not_mutate_other_workers(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            config = ProjectConfig(
                {"mllm": {"base_url": "original"}}, {}, {}, {}, {}, Path(temp)
            )
            with patch.dict(
                os.environ,
                {"EDITROUTER_SERVICE_MANIFEST": str(Path(temp) / "missing.json")},
                clear=True,
            ):
                grouped = with_service_group(config, 2)
            self.assertEqual(config.default["mllm"]["base_url"], "original")
            self.assertEqual(
                grouped.default["mllm"]["base_url"], "http://127.0.0.1:8031/v1"
            )

    def test_second_experiment_writer_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "experiment.lock"
            with file_lease(path, label="experiment"):
                with self.assertRaises(RuntimeError):
                    with file_lease(path, label="experiment"):
                        self.fail("second writer entered the lease")


if __name__ == "__main__":
    unittest.main()
