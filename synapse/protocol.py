"""Simple streaming wire protocol for progressive model transmission over TCP.

Frame format:
  [level: u8][tensor_name_len: u16][tensor_name: bytes][data_len: u32][data: bytes]

Control signals:
  level=0xFF, tensor_name=b"__DONE__"  -> transmission complete
  level=0xFE, tensor_name=b"__SUFFICIENT__" -> receiver signals early stop
"""

import io
import json
import socket
import struct
from typing import Callable, Dict, Optional

import numpy as np

from synapse import MAGIC, ModelManifest

FRAME_HEADER = struct.Struct("<BHI")  # level(u8), name_len(u16), data_len(u32) — but we need name in between
DONE_SIGNAL = b"__DONE__"
SUFFICIENT_SIGNAL = b"__SUFFICIENT__"
MANIFEST_TENSOR = b"__MANIFEST__"

RECV_BUF = 65536


def _send_frame(sock: socket.socket, level: int, tensor_name: bytes, data: bytes):
    """Send a single frame."""
    name_len = len(tensor_name)
    data_len = len(data)
    header = struct.pack("<BH", level, name_len)
    sock.sendall(header)
    sock.sendall(tensor_name)
    sock.sendall(struct.pack("<I", data_len))
    sock.sendall(data)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Receive exactly n bytes."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), RECV_BUF))
        if not chunk:
            raise ConnectionError("Connection closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(sock: socket.socket):
    """Receive a single frame. Returns (level, tensor_name, data)."""
    header = _recv_exact(sock, 3)  # u8 + u16
    level, name_len = struct.unpack("<BH", header)
    tensor_name = _recv_exact(sock, name_len)
    data_len_bytes = _recv_exact(sock, 4)
    data_len = struct.unpack("<I", data_len_bytes)[0]
    data = _recv_exact(sock, data_len) if data_len > 0 else b""
    return level, tensor_name, data


class SynapseSender:
    """Streams a .synapse file over TCP, level by level."""

    def __init__(self, synapse_path: str):
        self.synapse_path = synapse_path

    def send(self, host: str, port: int, min_level: int = 0,
             on_level_sent: Optional[Callable[[int], None]] = None):
        """Connect to receiver and stream quality levels."""
        from synapse.decoder import _read_synapse_header

        with open(self.synapse_path, "rb") as f:
            manifest = _read_synapse_header(f)
            # Read remaining file content (level data)
            level_data_start = f.tell()
            f.seek(0)
            file_bytes = f.read()

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.connect((host, port))

            # Send manifest first
            manifest_json = manifest.to_json().encode("utf-8")
            _send_frame(sock, 0xFF, MANIFEST_TENSOR, manifest_json)

            # Re-read file to extract level data properly
            with open(self.synapse_path, "rb") as f:
                _ = _read_synapse_header(f)  # skip header

                max_level = max(int(k) for k in manifest.levels.keys()) if manifest.levels else 0

                for level_idx in range(max_level + 1):
                    data_len = struct.unpack("<I", f.read(4))[0]
                    data = f.read(data_len)

                    if level_idx < min_level:
                        continue

                    _send_frame(sock, level_idx, f"__LEVEL_{level_idx}__".encode(), data)

                    if on_level_sent:
                        on_level_sent(level_idx)

                    # Check for sufficient signal from receiver (non-blocking)
                    sock.setblocking(False)
                    try:
                        peek_level, peek_name, _ = _recv_frame(sock)
                        if peek_name == SUFFICIENT_SIGNAL:
                            break
                    except (BlockingIOError, ConnectionError):
                        pass
                    finally:
                        sock.setblocking(True)

            # Send done signal
            _send_frame(sock, 0xFF, DONE_SIGNAL, b"")

        finally:
            sock.close()


class SynapseReceiver:
    """Listens for incoming .synapse streams and reconstructs progressively."""

    def __init__(self, port: int):
        self.port = port

    def receive(self, output_path: str, stop_at_level: Optional[int] = None,
                on_level_received: Optional[Callable[[int, Dict[str, np.ndarray]], None]] = None
                ) -> Dict[str, np.ndarray]:
        """Listen for a connection, receive and reconstruct progressively."""
        from synapse.decoder import _reconstruct_svd_component

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("0.0.0.0", self.port))
        server.listen(1)

        try:
            conn, addr = server.accept()
            try:
                manifest = None
                level_blobs: Dict[int, bytes] = {}
                reconstructed: Dict[str, np.ndarray] = {}

                while True:
                    level, tensor_name, data = _recv_frame(conn)

                    if tensor_name == DONE_SIGNAL:
                        break

                    if tensor_name == MANIFEST_TENSOR:
                        manifest = ModelManifest.from_json(data.decode("utf-8"))
                        continue

                    if manifest is None:
                        raise RuntimeError("Received data before manifest")

                    # Parse level index from tensor name __LEVEL_X__
                    name_str = tensor_name.decode("utf-8")
                    if name_str.startswith("__LEVEL_") and name_str.endswith("__"):
                        level_idx = int(name_str[8:-2])
                    else:
                        level_idx = level

                    level_blobs[level_idx] = data

                    # Reconstruct up to this level
                    reconstructed = {}
                    for li in sorted(level_blobs.keys()):
                        entries = manifest.levels.get(li, [])
                        blob = level_blobs[li]
                        for entry in entries:
                            name = entry.tensor_name
                            if entry.component == "full":
                                tensor = np.frombuffer(
                                    blob[entry.data_offset:entry.data_offset + entry.data_length],
                                    dtype=np.dtype(entry.dtype),
                                ).reshape(entry.shape)
                                reconstructed[name] = tensor.copy()
                            elif entry.component == "svd":
                                partial = _reconstruct_svd_component(blob, entry)
                                if name in reconstructed:
                                    reconstructed[name] = reconstructed[name] + partial
                                else:
                                    reconstructed[name] = partial

                    # Fill missing tensors with zeros
                    for name, meta in manifest.tensors.items():
                        if name not in reconstructed:
                            reconstructed[name] = np.zeros(meta.shape, dtype=np.float32)

                    if on_level_received:
                        on_level_received(level_idx, reconstructed)

                    # Check if we should stop early
                    if stop_at_level is not None and level_idx >= stop_at_level:
                        try:
                            _send_frame(conn, 0xFE, SUFFICIENT_SIGNAL, b"")
                        except (BrokenPipeError, ConnectionError, OSError):
                            pass  # Sender may have already closed
                        break

                # Save final result
                if output_path and reconstructed:
                    from safetensors.numpy import save_file
                    clean = {k: np.ascontiguousarray(v) for k, v in reconstructed.items()}
                    save_file(clean, output_path)

                return reconstructed

            finally:
                conn.close()
        finally:
            server.close()
