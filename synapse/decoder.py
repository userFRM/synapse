"""Progressive decoder — reconstructs model from .synapse files at any quality level."""

import io
import json
import struct
from typing import Dict

import numpy as np

from synapse import MAGIC, LevelEntry, ModelManifest


def _read_synapse_header(f) -> ModelManifest:
    """Read and validate .synapse file header, return manifest."""
    magic = f.read(len(MAGIC))
    if magic != MAGIC:
        raise ValueError(f"Not a valid .synapse file (bad magic: {magic!r})")

    manifest_len = struct.unpack("<I", f.read(4))[0]
    manifest_json = f.read(manifest_len).decode("utf-8")
    return ModelManifest.from_json(manifest_json)


def _read_level_data(f, manifest: ModelManifest, target_level: int) -> Dict[int, bytes]:
    """Read level data blobs up to target_level."""
    level_data = {}
    max_level = max(int(k) for k in manifest.levels.keys()) if manifest.levels else 0
    for level_idx in range(max_level + 1):
        data_len = struct.unpack("<I", f.read(4))[0]
        if level_idx <= target_level:
            level_data[level_idx] = f.read(data_len)
        else:
            f.seek(data_len, 1)  # skip
    return level_data


def _reconstruct_svd_component(data: bytes, entry: LevelEntry) -> np.ndarray:
    """Reconstruct a partial matrix from packed SVD components."""
    buf = io.BytesIO(data[entry.data_offset:entry.data_offset + entry.data_length])

    u_len = struct.unpack("<I", buf.read(4))[0]
    u_data = buf.read(u_len)
    s_len = struct.unpack("<I", buf.read(4))[0]
    s_data = buf.read(s_len)
    vt_len = struct.unpack("<I", buf.read(4))[0]
    vt_data = buf.read(vt_len)

    m, n = entry.shape
    k = entry.rank_end - entry.rank_start

    U = np.frombuffer(u_data, dtype=np.float32).reshape(m, k)
    s = np.frombuffer(s_data, dtype=np.float32).reshape(k)
    Vt = np.frombuffer(vt_data, dtype=np.float32).reshape(k, n)

    return U * s[np.newaxis, :] @ Vt


class SynapseDecoder:
    def decode_level(self, synapse_path: str, level: int, output_path: str = None) -> Dict[str, np.ndarray]:
        """Reconstruct model up to the given quality level.

        Returns dict of tensor name -> numpy array.
        If output_path is given, also saves as safetensors.
        """
        with open(synapse_path, "rb") as f:
            manifest = _read_synapse_header(f)
            level_data = _read_level_data(f, manifest, level)

        reconstructed: Dict[str, np.ndarray] = {}

        for level_idx in range(level + 1):
            entries = manifest.levels.get(level_idx, [])
            if level_idx not in level_data:
                continue
            data = level_data[level_idx]

            for entry in entries:
                name = entry.tensor_name

                if entry.component == "full":
                    shape = entry.shape
                    tensor = np.frombuffer(
                        data[entry.data_offset:entry.data_offset + entry.data_length],
                        dtype=np.dtype(entry.dtype),
                    ).reshape(shape)
                    reconstructed[name] = tensor.copy()

                elif entry.component == "svd":
                    partial = _reconstruct_svd_component(data, entry)
                    if name in reconstructed:
                        reconstructed[name] = reconstructed[name] + partial
                    else:
                        reconstructed[name] = partial

        # Cast back to original dtypes
        for name, meta in manifest.tensors.items():
            if name in reconstructed:
                target_dtype = np.dtype(meta.dtype)
                if target_dtype != np.float32 and level == max(manifest.levels.keys()):
                    # Only cast to original dtype at full reconstruction
                    pass  # Keep float32 for partial reconstructions
            elif name not in reconstructed:
                # Tensor not yet received at this level — fill with zeros
                reconstructed[name] = np.zeros(meta.shape, dtype=np.float32)

        if output_path:
            self._save(reconstructed, output_path)

        return reconstructed

    def decode_full(self, synapse_path: str, output_path: str = None) -> Dict[str, np.ndarray]:
        """Full reconstruction (all levels)."""
        with open(synapse_path, "rb") as f:
            manifest = _read_synapse_header(f)
        max_level = max(int(k) for k in manifest.levels.keys()) if manifest.levels else 0
        return self.decode_level(synapse_path, max_level, output_path)

    def get_manifest(self, synapse_path: str) -> ModelManifest:
        """Read just the manifest from a .synapse file."""
        with open(synapse_path, "rb") as f:
            return _read_synapse_header(f)

    @staticmethod
    def _save(tensors: Dict[str, np.ndarray], output_path: str):
        """Save tensors to safetensors format."""
        from safetensors.numpy import save_file
        clean = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
        save_file(clean, output_path)
