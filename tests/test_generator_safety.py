from __future__ import annotations

import urllib.error
import unittest
import base64
import json
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from harnessedit.backends.image_payloads import generator_artifact_reason
from harnessedit.backends.http_client import urlopen_with_retry
from harnessedit.serving.image_edit import _parser
from harnessedit.serving.generator_adapters.common import (
    GenerationNumericsError,
    _validated_pil_image,
)
from harnessedit.serving.generator_adapters.qwen import load as _load_pipeline, edit as _run_edit
from tests.helpers import image_bytes


class GeneratorSafetyTests(unittest.TestCase):
    def test_pipeline_loader_uses_checkpoint_class_with_single_and_multiple_gpus(self):
        for name in ("QwenImage21Pipeline", "QwenImageEditPlusPipeline"):
            for devices, expected_mode, expected_map in ((1, "single", "cuda"), (2, "balanced", "balanced")):
                with self.subTest(name=name, devices=devices), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    (root / "model_index.json").write_text(json.dumps({"_class_name": name}))
                    pipe = SimpleNamespace(set_progress_bar_config=Mock())
                    constructor = Mock(return_value=pipe)
                    library = SimpleNamespace(__version__="0.41.0",
                                              **{name: SimpleNamespace(from_pretrained=constructor)})
                    torch = SimpleNamespace(bfloat16="bf16", cuda=SimpleNamespace(device_count=lambda: devices))
                    args = _parser().parse_args(["--model-path", directory])
                    with patch.dict(sys.modules, diffusers=library, torch=torch):
                        loaded, _, mode, _ = _load_pipeline(args)
                    self.assertIs(loaded, pipe)
                    self.assertEqual(mode, expected_mode)
                    self.assertEqual(constructor.call_args.kwargs["device_map"], expected_map)
                    self.assertTrue(constructor.call_args.kwargs["local_files_only"])

    def test_checkpoint_with_unknown_pipeline_is_rejected_without_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "model_index.json").write_text('{"_class_name": "UnknownPipeline"}')
            with patch.dict(sys.modules, diffusers=SimpleNamespace(__version__="0.41.0"), torch=SimpleNamespace()):
                with self.assertRaisesRegex(ValueError, "unsupported image editing pipeline"):
                    _load_pipeline(_parser().parse_args(["--model-path", directory]))

    def test_native_image21_edit_uses_no_cfg_and_preserves_order_and_cache_settings(self):
        seen = {}
        def call(_, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(images=[np.full((8, 8, 3), .5, dtype=np.float32)])
        pipe = type("QwenImage21Pipeline", (), {"__call__": call})()
        pipe.transformer = SimpleNamespace(config=SimpleNamespace(guidance_embeds=True))
        image = "data:image/png;base64," + base64.b64encode(image_bytes()).decode()
        result, metadata = _run_edit(pipe, SimpleNamespace(inference_mode=nullcontext), {
            "prompt": "Edit the first image using the second as reference", "images": [image, image],
            "use_kv_cache": True, "output_resolution": 1024})
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(metadata["steps"], 40)
        self.assertEqual(len(seen["image"]), 2)
        self.assertEqual(seen["true_cfg_scale"], 1.0)
        self.assertEqual(seen["num_inference_steps"], 40)
        self.assertTrue(seen["use_kv_cache"])
        self.assertEqual(seen["output_resolution"], 1024)
        self.assertNotIn("negative_prompt", seen)
        self.assertNotIn("guidance_scale", seen)

    def test_image21_rejects_too_many_references_and_incomplete_cfg_request(self):
        pipe = type("QwenImage21Pipeline", (), {})()
        image = "data:image/png;base64," + base64.b64encode(image_bytes()).decode()
        with self.assertRaisesRegex(ValueError, "at most 10"):
            _run_edit(pipe, None, {"prompt": "edit", "images": [image] * 11})
        with self.assertRaisesRegex(ValueError, "negative_prompt"):
            _run_edit(pipe, None, {"prompt": "edit", "images": [image], "true_cfg_scale": 4})

    def test_timeout_is_wrapped_without_retry(self) -> None:
        calls = 0

        def opener(request, *, timeout):
            nonlocal calls
            del request, timeout
            calls += 1
            raise TimeoutError("timed out")

        with self.assertRaisesRegex(RuntimeError, "timed out after 1800 seconds"):
            urlopen_with_retry(
                object(),
                timeout=1800,
                max_retries=2,
                label="generator",
                error_cls=RuntimeError,
                opener=opener,
                retry_on_timeout=False,
            )
        self.assertEqual(calls, 1)

    def test_wrapped_url_timeout_is_not_retried(self) -> None:
        calls = 0

        def opener(request, *, timeout):
            nonlocal calls
            del request, timeout
            calls += 1
            raise urllib.error.URLError(TimeoutError("timed out"))

        with self.assertRaisesRegex(RuntimeError, "timed out after 1800 seconds"):
            urlopen_with_retry(
                object(),
                timeout=1800,
                max_retries=2,
                label="generator",
                error_cls=RuntimeError,
                opener=opener,
                retry_on_timeout=False,
            )
        self.assertEqual(calls, 1)

    def test_non_finite_decoded_image_is_rejected(self) -> None:
        image = np.zeros((8, 8, 3), dtype=np.float32)
        image[0, 0, 0] = np.nan
        with self.assertRaisesRegex(GenerationNumericsError, "VAE decoded image"):
            _validated_pil_image(image)

    def test_uniform_black_decoded_image_is_rejected(self) -> None:
        image = np.zeros((8, 8, 3), dtype=np.float32)
        with self.assertRaisesRegex(GenerationNumericsError, "uniform black"):
            _validated_pil_image(image)

    def test_finite_decoded_image_becomes_rgb_pil(self) -> None:
        image = np.full((8, 8, 3), 0.5, dtype=np.float32)
        result = _validated_pil_image(image)
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, (8, 8))

    def test_black_generator_response_is_classified_as_artifact(self) -> None:
        from PIL import Image
        import io

        output = io.BytesIO()
        Image.new("RGB", (16, 16), "black").save(output, format="PNG")
        reason = generator_artifact_reason(image_bytes(), output.getvalue())
        self.assertIn("uniform black image", reason)


if __name__ == "__main__":
    unittest.main()
