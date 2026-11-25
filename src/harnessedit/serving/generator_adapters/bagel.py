from __future__ import annotations

import random
import sys
from pathlib import Path

from harnessedit.serving.generator_adapters.common import (
    _parse_max_memory,
    _resolved_load_mode,
    _source_images,
    _validated_pil_image,
    canvas_size,
)


def float32_autoencoder(vae, torch, device):
    class Float32Autoencoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = vae.to(device=device, dtype=torch.float32).eval()

        def _run(self, method, value):
            parameter = next(self.model.parameters())
            with torch.autocast(device_type=parameter.device.type, enabled=False):
                return getattr(self.model, method)(value.to(parameter))

        def encode(self, image):
            return self._run("encode", image)

        def decode(self, latent):
            return self._run("decode", latent)

    return Float32Autoencoder().eval()


def source_canvas_inferencer(base):
    class SourceCanvasInferencer(base):
        def gen_image(self, image_shape, *args, **kwargs):
            return super().gen_image(self.output_shape, *args, **kwargs)
    return SourceCanvasInferencer


def load(args):
    import torch
    from accelerate import infer_auto_device_map, init_empty_weights, load_checkpoint_and_dispatch
    code = Path(args.code_root)
    if not (code / "inferencer.py").is_file():
        raise FileNotFoundError(f"BAGEL code_root must contain the official inferencer.py: {code}")
    sys.path.insert(0, str(code))
    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from inferencer import InterleaveInferencer
    from modeling.autoencoder import load_ae
    from modeling.bagel import BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
    from modeling.qwen2 import Qwen2Tokenizer

    root = Path(args.model_path)
    llm = Qwen2Config.from_json_file(str(root / "llm_config.json"))
    llm.qk_norm, llm.tie_word_embeddings, llm.layer_module = True, False, "Qwen2MoTDecoderLayer"
    vit = SiglipVisionConfig.from_json_file(str(root / "vit_config.json"))
    vit.rope = False
    vit.num_hidden_layers -= 1
    vae, vae_config = load_ae(local_path=str(root / "ae.safetensors"))
    config = BagelConfig(visual_gen=True, visual_und=True, llm_config=llm, vit_config=vit,
        vae_config=vae_config, vit_max_num_patch_per_side=70, connector_act="gelu_pytorch_tanh",
        latent_patch_size=2, max_latent_size=64)
    with init_empty_weights():
        model = Bagel(Qwen2ForCausalLM(llm), SiglipVisionModel(vit), config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit, meta=True)
    mode = _resolved_load_mode(args.load_mode, torch.cuda.device_count())
    if mode == "cpu_offload":
        raise ValueError("BAGEL supports single/balanced loading; use its dedicated Generator GPUs")
    device_map = {"": "cuda:0"}
    if mode == "balanced":
        memory = _parse_max_memory(args.max_memory) or {i: int(torch.cuda.mem_get_info(i)[0] * .9)
                                                     for i in range(torch.cuda.device_count())}
        device_map = infer_auto_device_map(model, max_memory=memory,
            no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"], dtype=getattr(torch, args.dtype))
        for key in ("language_model.model.embed_tokens", "time_embedder", "latent_pos_embed",
                    "vae2llm", "llm2vae", "connector", "vit_pos_embed"):
            device_map[key] = device_map.get("language_model.model.embed_tokens", 0)
    model = load_checkpoint_and_dispatch(model, checkpoint=str(root / "ema.safetensors"),
        device_map=device_map, dtype=getattr(torch, args.dtype), offload_buffers=True, force_hooks=True).eval()
    tokenizer, tokens, _ = add_special_tokens(Qwen2Tokenizer.from_pretrained(str(root), local_files_only=True))
    cls = source_canvas_inferencer(InterleaveInferencer)
    pipe = cls(model=model, vae_model=float32_autoencoder(vae, torch, "cuda:0"), tokenizer=tokenizer,
        vae_transform=ImageTransform(1024, 512, 16), vit_transform=ImageTransform(980, 224, 14), new_token_ids=tokens)
    return pipe, torch, mode, "native"


def edit(pipe, torch, payload):
    import numpy as np
    from PIL import Image
    sources = _source_images(payload)
    width, height = canvas_size(sources[0], payload.get("output_resolution", 1024))
    base = sources[0].resize((width, height))
    pipe.output_shape = pipe.vae_transform.resize_transform(base).size[::-1]
    params = {key: payload[key] for key in ("cfg_text_scale", "cfg_img_scale", "cfg_interval",
        "cfg_renorm_min", "cfg_renorm_type", "timestep_shift", "enable_taylorseer") if key in payload}
    params.update(num_timesteps=int(payload.get("steps", 50)), think=bool(payload.get("think", False)),
                  understanding_output=False)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))), torch.inference_mode():
            if payload.get("seed") is not None:
                seed = int(payload["seed"])
                random.seed(seed)
                np.random.seed(seed % 2**32)
                torch.manual_seed(seed)
            outputs = pipe.interleave_inference([base, *sources[1:], payload["prompt"]], **params)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    images = [item for item in outputs if isinstance(item, Image.Image)]
    if len(images) != 1:
        raise ValueError("BAGEL must return exactly one edited image")
    image = _validated_pil_image(np.asarray(images[0].convert("RGB"), dtype=np.float32) / 255)
    return image, {"steps": params["num_timesteps"], "seed": payload.get("seed"),
                   "width": image.width, "height": image.height, "parameters": params}
