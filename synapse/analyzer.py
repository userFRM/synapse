"""Model structure analysis — computes SVD rank estimates, sparsity, and importance."""

import os
from typing import Dict

import numpy as np

from synapse import ModelManifest, TensorMeta, score_importance


def _load_tensors(model_path: str) -> Dict[str, np.ndarray]:
    """Load tensors from safetensors or torch format."""
    ext = os.path.splitext(model_path)[1].lower()

    if ext == ".safetensors":
        from safetensors.numpy import load_file
        return load_file(model_path)

    if ext in (".bin", ".pt", ".pth"):
        try:
            import torch
            state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
            return {k: v.numpy() for k, v in state_dict.items()}
        except ImportError:
            raise ImportError("torch required for .bin/.pt files; install it or use safetensors format")

    if ext == ".npz":
        data = np.load(model_path)
        return dict(data)

    raise ValueError(f"Unsupported model format: {ext}")


def _estimate_rank(tensor: np.ndarray, energy_threshold: float = 0.99) -> int:
    """Estimate effective rank by finding how many singular values capture threshold of energy."""
    if tensor.ndim != 2:
        return 0
    try:
        s = np.linalg.svd(tensor, compute_uv=False)
    except np.linalg.LinAlgError:
        return min(tensor.shape)

    total_energy = np.sum(s ** 2)
    if total_energy == 0:
        return 1
    cumulative = np.cumsum(s ** 2) / total_energy
    rank = int(np.searchsorted(cumulative, energy_threshold)) + 1
    return min(rank, min(tensor.shape))


def _compute_sparsity(tensor: np.ndarray, threshold: float = 1e-6) -> float:
    """Fraction of near-zero elements."""
    return float(np.mean(np.abs(tensor) < threshold))


class ModelAnalyzer:
    def analyze(self, model_path: str) -> ModelManifest:
        tensors = _load_tensors(model_path)
        manifest = ModelManifest()
        total_params = 0
        total_bytes = 0

        for name, tensor in tensors.items():
            importance = score_importance(name)
            sparsity = _compute_sparsity(tensor)
            is_2d = tensor.ndim == 2 and min(tensor.shape) >= 4
            est_rank = _estimate_rank(tensor) if is_2d else 0

            meta = TensorMeta(
                name=name,
                shape=list(tensor.shape),
                dtype=str(tensor.dtype),
                importance=importance,
                sparsity=sparsity,
                estimated_rank=est_rank,
                is_decomposable=is_2d,
            )
            manifest.tensors[name] = meta
            total_params += tensor.size
            total_bytes += tensor.nbytes

        manifest.total_params = total_params
        manifest.original_size_bytes = total_bytes
        return manifest

    def load_tensors(self, model_path: str) -> Dict[str, np.ndarray]:
        return _load_tensors(model_path)
