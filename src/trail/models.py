"""Pinned frozen-DINO adapters used by the paper experiments."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .core import IMAGENET_MEAN, IMAGENET_STD, as_float_rgb


def load_model_specs(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text())
    models = payload.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError(f"model manifest has no models: {path}")
    return {str(key): dict(value) for key, value in models.items()}


class FrozenDino:
    """Extract final-normalized spatial tokens from selected one-based blocks."""

    def __init__(
        self,
        model_key: str,
        spec: Mapping[str, Any],
        *,
        layers: Sequence[int],
        device: str = "cuda",
        cache_dir: str | None = None,
        offline: bool = False,
    ) -> None:
        try:
            import torch
            import torch.nn.functional as functional
        except ImportError as exc:
            raise RuntimeError("install the inference extra to run a frozen encoder") from exc
        self.torch = torch
        self.functional = functional
        self.model_key = model_key
        self.spec = dict(spec)
        self.family = str(self.spec["family"])
        self.device = torch.device(device)
        self.cache_dir = cache_dir
        self.offline = offline
        self.model_revision: str | None = None
        self._load()
        self.layers = tuple(sorted(set(int(layer) for layer in layers)))
        if not self.layers or self.layers[0] < 1 or self.layers[-1] > self.depth:
            raise ValueError(f"invalid layers {self.layers} for model depth {self.depth}")
        self._validate_spec()
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 1, 1, 3)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 1, 1, 3)

    def _load(self) -> None:
        torch = self.torch
        if self.family in {"dino", "dinov2"}:
            self.model = torch.hub.load(
                self.spec["repository"],
                self.spec["entrypoint"],
                pretrained=True,
                trust_repo=True,
                verbose=False,
            ).to(self.device)
            self.blocks = list(self.model.blocks)
            patch = self.model.patch_embed.patch_size
            self.depth = len(self.blocks)
            self.patch_size = int(patch[0] if isinstance(patch, tuple | list) else patch)
            self.embed_dim = int(self.model.embed_dim)
            self.register_tokens = int(getattr(self.model, "num_register_tokens", 0))
            return
        if self.family != "dinov3_hf":
            raise ValueError(f"unsupported model family: {self.family}")
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError("transformers is required for DINOv3") from exc
        if self.model_key == "dinov3_vit7b16" and self.device.type != "cuda":
            raise RuntimeError("the exact 7B paper checkpoint requires a CUDA device")
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            self.spec["model_id"],
            revision=self.spec.get("revision"),
            cache_dir=self.cache_dir,
            local_files_only=self.offline,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        config = self.model.config
        self.depth = int(config.num_hidden_layers)
        patch = config.patch_size
        self.patch_size = int(patch[0] if isinstance(patch, tuple | list) else patch)
        self.embed_dim = int(config.hidden_size)
        self.register_tokens = int(getattr(config, "num_register_tokens", 0))
        self.model_revision = getattr(config, "_commit_hash", None)
        self.blocks = self._huggingface_blocks()

    def _huggingface_blocks(self) -> list[Any]:
        candidates = [
            getattr(self.model, "layer", None),
            getattr(getattr(self.model, "model", None), "layer", None),
            getattr(getattr(self.model, "encoder", None), "layer", None),
        ]
        for candidate in candidates:
            if candidate is not None and len(list(candidate)) == self.depth:
                return list(candidate)
        raise RuntimeError(f"could not resolve {self.depth} transformer blocks")

    def _validate_spec(self) -> None:
        actual = {
            "depth": self.depth,
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
            "register_tokens": self.register_tokens,
        }
        expected = {
            "depth": int(self.spec["expected_depth"]),
            "patch_size": int(self.spec["expected_patch_size"]),
            "embed_dim": int(self.spec["expected_embed_dim"]),
            "register_tokens": int(self.spec["expected_register_tokens"]),
        }
        if actual != expected:
            raise RuntimeError(f"runtime model spec mismatch: expected {expected}, got {actual}")

    def _final_norm(self, hidden: Any) -> Any:
        for name in ("layernorm", "norm"):
            layer = getattr(self.model, name, None)
            if layer is not None:
                return layer(hidden)
        raise RuntimeError(f"could not locate final normalization on {type(self.model)}")

    def _tensor_batch(self, images: Sequence[np.ndarray]) -> Any:
        values = np.stack([as_float_rgb(image) for image in images])
        tensor = self.torch.from_numpy(values).to(self.device, dtype=self.torch.float32)
        tensor = (tensor - self.mean) / self.std
        tensor = tensor.permute(0, 3, 1, 2).contiguous()
        if self.family == "dinov3_hf" and self.device.type == "cuda":
            tensor = tensor.to(self.torch.bfloat16)
        return tensor

    def pair_drift(
        self,
        left_images: Sequence[np.ndarray],
        right_images: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Return pair x layer x grid-height x grid-width cosine-drift maps."""
        if not left_images or len(left_images) != len(right_images):
            raise ValueError("pair_drift needs equally sized non-empty image lists")
        shapes = {tuple(as_float_rgb(image).shape) for image in [*left_images, *right_images]}
        if len(shapes) != 1:
            raise ValueError(f"all pair images must share one shape, got {shapes}")
        height, width, _ = next(iter(shapes))
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("image geometry must be divisible by model patch size")
        grid_h, grid_w = height // self.patch_size, width // self.patch_size
        patch_count = grid_h * grid_w
        pair_count = len(left_images)
        batch = self._tensor_batch([*left_images, *right_images])
        captured: dict[int, np.ndarray] = {}
        hooks = []

        for layer_number in self.layers:
            block = self.blocks[layer_number - 1]

            def capture(
                _module: Any,
                _inputs: tuple[Any, ...],
                output: Any,
                layer: int = layer_number,
            ) -> None:
                value = output[0] if isinstance(output, tuple | list) else output
                if not isinstance(value, self.torch.Tensor):
                    raise RuntimeError(f"block {layer} returned {type(output)}")
                normalized = self._final_norm(value)
                if normalized.ndim != 3 or normalized.shape[1] < patch_count:
                    raise RuntimeError(f"unexpected block state {tuple(normalized.shape)}")
                patches = self.functional.normalize(normalized[:, -patch_count:, :].float(), dim=-1)
                left = patches[:pair_count]
                right = patches[pair_count:]
                drift = 1.0 - (left * right).sum(dim=-1).clamp(-1.0, 1.0)
                captured[layer] = drift.detach().cpu().numpy()

            hooks.append(block.register_forward_hook(capture))
        try:
            with self.torch.inference_mode():
                if self.family == "dinov3_hf":
                    self.model(pixel_values=batch, return_dict=True)
                else:
                    self.model(batch)
        finally:
            for hook in hooks:
                hook.remove()
        if set(captured) != set(self.layers):
            raise RuntimeError(f"captured layers {sorted(captured)}, expected {list(self.layers)}")
        stacked = np.stack([captured[layer] for layer in self.layers])
        return (
            stacked.transpose(1, 0, 2)
            .reshape(pair_count, len(self.layers), grid_h, grid_w)
            .astype(np.float32)
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "model_id": self.spec.get("model_id", self.spec.get("entrypoint")),
            "revision": self.spec.get("revision", self.spec.get("repository")),
            "observed_revision": self.model_revision,
            "depth": self.depth,
            "layers": list(self.layers),
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
            "register_tokens": self.register_tokens,
            "parameters": int(sum(parameter.numel() for parameter in self.model.parameters())),
            "device": str(self.device),
            "frozen": True,
        }
