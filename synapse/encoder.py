"""Progressive encoder — creates .synapse files with layered quality levels."""

import io
import json
import struct
from typing import Dict, List, Tuple

import numpy as np

from synapse import MAGIC, NUM_QUALITY_LEVELS, LevelEntry, ModelManifest
from synapse.analyzer import ModelAnalyzer


def _svd_decompose(tensor: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full SVD of a 2D tensor."""
    U, s, Vt = np.linalg.svd(tensor, full_matrices=False)
    return U, s, Vt


def _rank_splits(total_rank: int, num_levels: int = NUM_QUALITY_LEVELS) -> List[Tuple[int, int]]:
    """Split rank indices across quality levels with exponentially increasing allocation.

    Level 0: top ~5% of singular values (rough approximation)
    Level 1: next ~15%
    Level 2: next ~40%
    Level 3: remaining ~40% (residual/full precision)
    """
    fractions = [0.05, 0.15, 0.40, 0.40]
    splits = []
    start = 0
    for i, frac in enumerate(fractions):
        count = max(1, int(round(total_rank * frac))) if i < num_levels - 1 else total_rank - start
        end = min(start + count, total_rank)
        if start >= total_rank:
            splits.append((total_rank, total_rank))
        else:
            splits.append((start, end))
        start = end
    return splits


class SynapseEncoder:
    def __init__(self):
        self._analyzer = ModelAnalyzer()

    def encode(self, model_path: str, output_path: str, quality_levels: int = NUM_QUALITY_LEVELS):
        manifest = self._analyzer.analyze(model_path)
        tensors = self._analyzer.load_tensors(model_path)

        level_buffers: Dict[int, io.BytesIO] = {i: io.BytesIO() for i in range(quality_levels)}
        manifest.levels = {i: [] for i in range(quality_levels)}

        for name, meta in manifest.tensors.items():
            tensor = tensors[name]

            if meta.importance >= 0.8 or not meta.is_decomposable:
                # High-importance or non-decomposable: send full tensor at level 0
                buf = level_buffers[0]
                offset = buf.tell()
                data = tensor.astype(np.float32).tobytes()
                buf.write(data)
                manifest.levels[0].append(LevelEntry(
                    tensor_name=name,
                    component="full",
                    rank_start=0,
                    rank_end=0,
                    data_offset=offset,
                    data_length=len(data),
                    shape=list(tensor.shape),
                    dtype="float32",
                ))
            else:
                # Decomposable: SVD and split across levels
                U, s, Vt = _svd_decompose(tensor.astype(np.float32))
                total_rank = len(s)
                splits = _rank_splits(total_rank, quality_levels)

                for level_idx, (r_start, r_end) in enumerate(splits):
                    if r_start >= r_end:
                        continue
                    buf = level_buffers[level_idx]
                    offset = buf.tell()

                    # Store U[:, r_start:r_end], s[r_start:r_end], Vt[r_start:r_end, :]
                    U_chunk = np.ascontiguousarray(U[:, r_start:r_end])
                    s_chunk = np.ascontiguousarray(s[r_start:r_end])
                    Vt_chunk = np.ascontiguousarray(Vt[r_start:r_end, :])

                    u_data = U_chunk.tobytes()
                    s_data = s_chunk.tobytes()
                    vt_data = Vt_chunk.tobytes()

                    # Pack: [u_len: u32][u_data][s_len: u32][s_data][vt_len: u32][vt_data]
                    packed = (
                        struct.pack("<I", len(u_data)) + u_data +
                        struct.pack("<I", len(s_data)) + s_data +
                        struct.pack("<I", len(vt_data)) + vt_data
                    )
                    buf.write(packed)
                    data_length = len(packed)

                    m, n = tensor.shape
                    k = r_end - r_start
                    manifest.levels[level_idx].append(LevelEntry(
                        tensor_name=name,
                        component="svd",
                        rank_start=r_start,
                        rank_end=r_end,
                        data_offset=offset,
                        data_length=data_length,
                        shape=[m, n],
                        dtype="float32",
                    ))

        # Write .synapse file
        manifest_json = manifest.to_json().encode("utf-8")

        with open(output_path, "wb") as f:
            # Magic
            f.write(MAGIC)
            # Manifest length + manifest
            f.write(struct.pack("<I", len(manifest_json)))
            f.write(manifest_json)
            # Level data: for each level, write [level_data_length: u32][level_data]
            level_offsets = {}
            for level_idx in range(quality_levels):
                data = level_buffers[level_idx].getvalue()
                level_offsets[level_idx] = f.tell()
                f.write(struct.pack("<I", len(data)))
                f.write(data)

    def encode_from_dict(self, tensors: Dict[str, np.ndarray], output_path: str,
                         quality_levels: int = NUM_QUALITY_LEVELS):
        """Encode from an in-memory dict of tensors (for testing)."""
        import tempfile
        from safetensors.numpy import save_file

        # Save to temporary safetensors, then encode
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # safetensors requires contiguous arrays
            clean = {}
            for k, v in tensors.items():
                arr = np.ascontiguousarray(v)
                clean[k] = arr
            save_file(clean, tmp_path)
            self.encode(tmp_path, output_path, quality_levels)
        finally:
            import os
            os.unlink(tmp_path)
