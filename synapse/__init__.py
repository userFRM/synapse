"""SYNAPSE — Structured Yielding of Neural Architectures via Progressive Spectral Exchange."""

__version__ = "0.1.0"

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


MAGIC = b"SYNAPSE\x01"
NUM_QUALITY_LEVELS = 4

# Layer importance scoring
IMPORTANCE_RULES = {
    "embed": 1.0,
    "lm_head": 1.0,
    "wte": 1.0,
    "wpe": 1.0,
    "word_embedding": 1.0,
    "output": 0.9,
    "q_proj": 0.7,
    "k_proj": 0.7,
    "v_proj": 0.7,
    "query": 0.7,
    "key": 0.7,
    "value": 0.7,
    "attn": 0.7,
    "attention": 0.7,
    "o_proj": 0.7,
    "dense": 0.6,
    "mlp": 0.5,
    "gate_proj": 0.5,
    "up_proj": 0.5,
    "down_proj": 0.5,
    "fc1": 0.5,
    "fc2": 0.5,
    "ffn": 0.5,
    "layernorm": 0.3,
    "layer_norm": 0.3,
    "ln": 0.3,
    "norm": 0.3,
    "bias": 0.3,
    "gamma": 0.3,
    "beta": 0.3,
}

DEFAULT_IMPORTANCE = 0.5


@dataclass
class TensorMeta:
    name: str
    shape: List[int]
    dtype: str
    importance: float
    sparsity: float
    estimated_rank: int
    is_decomposable: bool  # True if 2D and large enough for SVD

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TensorMeta":
        return cls(**d)


@dataclass
class LevelEntry:
    tensor_name: str
    component: str  # "full", "U", "S", "Vt", "residual"
    rank_start: int  # for SVD components: starting rank index
    rank_end: int    # ending rank index
    data_offset: int  # byte offset within level data
    data_length: int  # byte length
    shape: List[int]
    dtype: str

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LevelEntry":
        return cls(**d)


@dataclass
class ModelManifest:
    tensors: Dict[str, TensorMeta] = field(default_factory=dict)
    levels: Dict[int, List[LevelEntry]] = field(default_factory=dict)
    total_params: int = 0
    original_size_bytes: int = 0

    def to_json(self) -> str:
        d = {
            "tensors": {k: v.to_dict() for k, v in self.tensors.items()},
            "levels": {str(k): [e.to_dict() for e in v] for k, v in self.levels.items()},
            "total_params": self.total_params,
            "original_size_bytes": self.original_size_bytes,
        }
        return json.dumps(d)

    @classmethod
    def from_json(cls, s: str) -> "ModelManifest":
        d = json.loads(s)
        manifest = cls()
        manifest.tensors = {k: TensorMeta.from_dict(v) for k, v in d["tensors"].items()}
        manifest.levels = {int(k): [LevelEntry.from_dict(e) for e in v] for k, v in d["levels"].items()}
        manifest.total_params = d["total_params"]
        manifest.original_size_bytes = d["original_size_bytes"]
        return manifest


def score_importance(tensor_name: str) -> float:
    name_lower = tensor_name.lower()
    matched = False
    best_score = 0.0
    for key, score in IMPORTANCE_RULES.items():
        if key in name_lower:
            matched = True
            best_score = max(best_score, score)
    return best_score if matched else DEFAULT_IMPORTANCE
