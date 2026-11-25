from __future__ import annotations

import base64
import copy
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from harnessedit.config import load_project_config
from harnessedit.common.identity import method_configuration
from harnessedit.common.paths import atomic_json, digest
from harnessedit.registries import (
    build_generator_registry,
    build_workflow_registry,
    validate_fixed_generator,
)
from harnessedit.memory.layout import active_pointer
import harnessedit.serving.generator_adapters.flux as flux
import harnessedit.serving.generator_adapters.bagel as bagel
from tests.helpers import ROOT, image_bytes


class GeneratorSelectionTests(unittest.TestCase):
    def test_all_registered_models_select_one_runtime_generator(self):
        for name in ("qwen_image_edit_local", "flux2_klein_9b", "bagel_7b_mot"):
            config = load_project_config(ROOT / "configs", generator=name)
            spec = validate_fixed_generator(build_generator_registry(config.generators), name,
                                            build_workflow_registry(config.workflows))
            self.assertEqual(spec.name, name)
            self.assertTrue(spec.model_path.startswith("../models/generators/"))

    def test_unused_model_or_deployment_path_does_not_change_execution_identity(self):
        config = load_project_config(ROOT / "configs")
        expected = digest(method_configuration(config))
        generators = copy.deepcopy(config.generators)
        generators["flux2_klein_9b"]["default_params"]["steps"] = 999
        generators["qwen_image_edit_local"]["model_path"] = "../another-machine/weights"
        self.assertEqual(digest(method_configuration(replace(config, generators=generators))), expected)
        generators["qwen_image_edit_local"]["default_params"]["steps"] = 2
        self.assertNotEqual(digest(method_configuration(replace(config, generators=generators))), expected)


    def test_foreign_generator_never_uses_legacy_active_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            atomic_json(root / "memory/knowledge_active.json", {"snapshot": "source"})
            self.assertEqual(active_pointer(root, "knowledge_active.json", "qwen_image_edit_local"), root / "memory/knowledge_active.json")
            self.assertFalse(active_pointer(root, "knowledge_active.json", "bagel_7b_mot").exists())


class NativeAdapterTests(unittest.TestCase):
    def test_bagel_vae_aligns_encode_and_decode_under_autocast(self):
        import torch

        class Autoencoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Conv2d(3, 3, 1, dtype=torch.bfloat16)
                self.decoder = torch.nn.Conv2d(3, 3, 1, dtype=torch.bfloat16)

            def encode(self, image):
                return self.encoder(image)

            def decode(self, latent):
                return self.decoder(latent)

        native = Autoencoder()
        image = torch.ones(1, 3, 4, 4, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "Input type .* and bias type"):
            native.encode(image)

        vae = bagel.float32_autoencoder(native, torch, "cpu")
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            encoded = vae.encode(image)
            decoded = vae.decode(encoded.to(torch.bfloat16))
        self.assertEqual(encoded.dtype, torch.float32)
        self.assertEqual(decoded.dtype, torch.float32)
        self.assertTrue(torch.isfinite(decoded).all())
        self.assertFalse(vae.training)
        self.assertFalse(native.training)

    def test_flux_preserves_image_order_and_uses_four_step_native_parameters(self):
        def encoded(size, color):
            import io
            value = io.BytesIO()
            Image.new("RGB", size, color).save(value, format="PNG")
            return "data:image/png;base64," + base64.b64encode(value.getvalue()).decode()
        pipe = Mock(return_value=SimpleNamespace(images=[np.full((8, 8, 3), .5)]))
        torch = SimpleNamespace(inference_mode=nullcontext, Generator=Mock())
        _, actual = flux.edit(pipe, torch, {"prompt": "Edit the first image", "seed": 0,
            "images": [encoded((16, 8), "red"), encoded((8, 16), "blue")]})
        args = pipe.call_args.kwargs
        self.assertEqual([image.size for image in args["image"]], [(16, 8), (8, 16)])
        self.assertGreater(args["width"], args["height"])
        self.assertEqual(args["num_inference_steps"], 4)
        self.assertEqual(args["guidance_scale"], 1.0)
        self.assertNotIn("true_cfg_scale", args)
        self.assertEqual(actual["steps"], 4)

    def test_bagel_canvas_is_not_replaced_by_the_last_reference_shape(self):
        class Native:
            def gen_image(self, shape, **kwargs):
                return shape
        instance = bagel.source_canvas_inferencer(Native)()
        instance.output_shape = (768, 1024)
        self.assertEqual(instance.gen_image((1024, 512)), (768, 1024))

    def test_bagel_seed_zero_and_interleaved_inputs(self):
        image = "data:image/png;base64," + base64.b64encode(image_bytes()).decode()
        pipe = SimpleNamespace(vae_transform=SimpleNamespace(resize_transform=lambda value: value),
            interleave_inference=Mock(return_value=[Image.new("RGB", (16, 16), "red")]))
        torch = SimpleNamespace(random=SimpleNamespace(fork_rng=lambda **kwargs: nullcontext()),
            cuda=SimpleNamespace(device_count=lambda: 0), inference_mode=nullcontext, manual_seed=Mock())
        _, actual = bagel.edit(pipe, torch, {"prompt": "Use the second as reference", "images": [image, image], "seed": 0})
        torch.manual_seed.assert_called_once_with(0)
        inputs = pipe.interleave_inference.call_args.args[0]
        self.assertIsInstance(inputs[0], Image.Image)
        self.assertIsInstance(inputs[1], Image.Image)
        self.assertEqual(inputs[2], "Use the second as reference")
        self.assertFalse(pipe.interleave_inference.call_args.kwargs["think"])
        self.assertEqual(actual["steps"], 50)
