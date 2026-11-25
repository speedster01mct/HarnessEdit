"""Frozen multimodal features and a masked, nine-output quality regressor."""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from harnessedit.common.paths import digest, project_path, read_json
from harnessedit.registries import WORKFLOW_IDS
from harnessedit.router.llm import RouterChoice
from harnessedit.schemas import SIGNATURE_AXES, SignatureResult
from harnessedit.serving.pool import file_lease


WORKFLOWS = tuple(WORKFLOW_IDS)
FEATURE_CONTRACT = {"encoder": "siglip", "text": "lowercase_token_overflow_mean_l2",
                    "images": "first_and_reference_mean_l2", "scalars": ["image_count", "has_reference"],
                    "signature_axes": list(SIGNATURE_AXES), "signature": "levels_div3_then_confidences"}
_LOAD_LOCK = threading.Lock()


def signature_features(signature):
    if isinstance(signature, dict):
        signature = SignatureResult.from_profiler_dict(signature.get("needs", signature))
    needs = [getattr(signature.signature, axis) for axis in SIGNATURE_AXES]
    return np.asarray([v.value / 3 for v in needs] + [v.confidence for v in needs], dtype=np.float32)


@lru_cache(maxsize=8)
def encoder_identity(folder):
    folder = project_path(folder)
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"local SigLIP encoder not found: {folder}; download it explicitly first")
    files = sorted(p for p in folder.iterdir() if p.suffix in {".json", ".safetensors", ".bin", ".model"})
    state = hashlib.sha256()
    for path in files:
        state.update(path.name.encode() + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                state.update(block)
    return {"sha256": state.hexdigest(), "contract": FEATURE_CONTRACT}


class TaskEncoder:
    def __init__(self, folder, *, device="cpu", cpu_threads=2):
        from transformers import AutoModel, AutoProcessor
        self.identity = encoder_identity(str(project_path(folder)))
        self.device, self.lock = torch.device(device), threading.Lock()
        if self.device.type == "cpu":
            torch.set_num_threads(cpu_threads)
        self.processor = AutoProcessor.from_pretrained(project_path(folder), local_files_only=True)
        self.model = AutoModel.from_pretrained(project_path(folder), local_files_only=True).to(self.device).eval()
        self.model.requires_grad_(False)
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

    @staticmethod
    def _vector(value):
        value = value if isinstance(value, torch.Tensor) else value.pooler_output
        return nn.functional.normalize(value.float(), dim=-1)

    def encode(self, request, cache_root):
        key = digest({"encoder": self.identity, "instruction": request.text_instruction,
                      "images": [hashlib.sha256(i.data).hexdigest() for i in request.images]})
        path = project_path(cache_root) / f"{key}.npy"
        with file_lease(path.with_suffix(".lock"), label="task feature cache", blocking=True):
            if path.is_file():
                return np.load(path, allow_pickle=False)
            from PIL import Image
            tokenizer = self.processor.tokenizer
            limit = self.model.config.text_config.max_position_embeddings
            images = [Image.open(io.BytesIO(image.data)).convert("RGB") for image in request.images]
            with self.lock, torch.inference_mode():
                encoded = tokenizer(request.text_instruction.lower(), max_length=limit,
                    padding="max_length", truncation=True, return_overflowing_tokens=True,
                    return_attention_mask=True, return_token_type_ids=False, return_tensors="pt")
                inputs = {name: encoded[name].to(self.device) for name in ("input_ids", "attention_mask")}
                pixels = self.processor(images=images, return_tensors="pt").to(self.device)
                t = self._vector(self.model.get_text_features(**inputs)).mean(0)
                v = self._vector(self.model.get_image_features(**pixels))
                refs = self._vector(v[1:].mean(0, keepdim=True))[0] if len(v) > 1 else torch.zeros_like(v[0])
                value = torch.cat((self._vector(t[None])[0], v[0], refs,
                                   torch.tensor([len(v), len(v) > 1], device=self.device))).cpu().numpy()
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as stream:
                temp = Path(stream.name)
                np.save(stream, value.astype(np.float32), allow_pickle=False)
            os.replace(temp, path)
            return value.astype(np.float32)


@lru_cache(maxsize=4)
def _task_encoder(folder, device, cpu_threads):
    return TaskEncoder(folder, device=device, cpu_threads=cpu_threads)


def task_encoder(folder, device="cpu", cpu_threads=2):
    with _LOAD_LOCK:
        return _task_encoder(folder, device, cpu_threads)


class QualityMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 64), dropout=.1):
        super().__init__()
        layers = []
        for width in hidden_dims:
            layers.extend((nn.Linear(input_dim, width), nn.ReLU(), nn.Dropout(dropout)))
            input_dim = width
        layers.extend((nn.Linear(input_dim, len(WORKFLOWS)), nn.Sigmoid()))
        self.network = nn.Sequential(*layers)

    def forward(self, features):
        return self.network(features)


def masked_quality_loss(prediction, targets, mask):
    """Each task has equal weight; unobserved actions contribute no gradient."""
    observed = mask.sum(dim=1)
    if not bool((observed > 0).all()):
        raise ValueError("every training task requires an observed score")
    loss = nn.functional.smooth_l1_loss(prediction, targets, reduction="none")
    return ((loss * mask).sum(dim=1) / observed).mean()


def load_manifest(checkpoint):
    folder = project_path(checkpoint)
    folder = folder.parent if folder.is_file() else folder
    manifest = read_json(folder / "manifest.json")
    if manifest["workflows"] != list(WORKFLOWS) or manifest["features"] != FEATURE_CONTRACT:
        raise ValueError("MLP action/feature contract differs; train a new checkpoint")
    if digest((folder / "checkpoint.pt").read_bytes()) != manifest["checkpoint_sha256"]:
        raise ValueError("MLP checkpoint content differs from its manifest")
    return folder, manifest


class MLPRouter:
    def __init__(self, checkpoint, *, encoder_path=None, encoder_device="cpu", feature_cache=None, cpu_threads=2):
        self.folder, self.manifest = load_manifest(checkpoint)
        self.encoder_path = str(project_path(encoder_path or self.manifest["encoder_path"]))
        if encoder_identity(self.encoder_path) != self.manifest["encoder_identity"]:
            raise ValueError("MLP encoder differs from its training encoder")
        self.encoder_device, self.cpu_threads = encoder_device, cpu_threads
        self.cache = feature_cache or "../edit_benchmarks/warm_up/feature_cache"
        saved = torch.load(self.folder / "checkpoint.pt", map_location="cpu", weights_only=True)
        self.model = QualityMLP(**saved["architecture"])
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval().requires_grad_(False)
        self.use_signature = self.manifest["use_signature"]

    def select(self, request, signature, estimates, objective):
        start = time.perf_counter()
        encoder = task_encoder(self.encoder_path, self.encoder_device, self.cpu_threads)
        value = encoder.encode(request, self.cache)
        if self.use_signature:
            value = np.concatenate((value, signature_features(signature)))
        with torch.inference_mode():
            q = self.model(torch.from_numpy(value).float()[None])[0].tolist()
        quality = dict(zip(WORKFLOWS, q))
        best = max(estimates, key=lambda e: (quality[e.workflow] - (
            e.predicted_incremental_cost if objective == "full" else 0), -WORKFLOWS.index(e.workflow)))
        return RouterChoice(best.workflow, f"highest learned {'quality minus incremental cost' if objective == 'full' else 'quality'}",
                            self.manifest["router_id"], "mlp", seconds=time.perf_counter() - start, qualities=quality)


@lru_cache(maxsize=8)
def mlp_router(checkpoint, encoder_path=None, encoder_device="cpu", feature_cache=None, cpu_threads=2):
    return MLPRouter(checkpoint, encoder_path=encoder_path, encoder_device=encoder_device,
                     feature_cache=feature_cache, cpu_threads=cpu_threads)
