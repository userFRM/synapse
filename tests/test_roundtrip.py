"""Roundtrip tests for SYNAPSE encode/decode pipeline."""

import os
import tempfile
import threading

import numpy as np
import pytest

from synapse import ModelManifest, score_importance
from synapse.analyzer import ModelAnalyzer
from synapse.decoder import SynapseDecoder
from synapse.encoder import SynapseEncoder


def _make_synthetic_model():
    """Create a synthetic model dict mimicking a small transformer."""
    rng = np.random.RandomState(42)
    hidden = 128
    vocab = 256
    ffn = 512

    return {
        "model.embed_tokens.weight": rng.randn(vocab, hidden).astype(np.float32),
        "model.layers.0.self_attn.q_proj.weight": rng.randn(hidden, hidden).astype(np.float32),
        "model.layers.0.self_attn.k_proj.weight": rng.randn(hidden, hidden).astype(np.float32),
        "model.layers.0.self_attn.v_proj.weight": rng.randn(hidden, hidden).astype(np.float32),
        "model.layers.0.self_attn.o_proj.weight": rng.randn(hidden, hidden).astype(np.float32),
        "model.layers.0.mlp.gate_proj.weight": rng.randn(ffn, hidden).astype(np.float32),
        "model.layers.0.mlp.up_proj.weight": rng.randn(ffn, hidden).astype(np.float32),
        "model.layers.0.mlp.down_proj.weight": rng.randn(hidden, ffn).astype(np.float32),
        "model.layers.0.input_layernorm.weight": rng.randn(hidden).astype(np.float32),
        "model.layers.0.post_attention_layernorm.weight": rng.randn(hidden).astype(np.float32),
        "model.norm.weight": rng.randn(hidden).astype(np.float32),
        "lm_head.weight": rng.randn(vocab, hidden).astype(np.float32),
    }


@pytest.fixture
def synthetic_model():
    return _make_synthetic_model()


@pytest.fixture
def model_safetensors(synthetic_model, tmp_path):
    """Save synthetic model to safetensors and return path."""
    from safetensors.numpy import save_file
    path = str(tmp_path / "model.safetensors")
    save_file(synthetic_model, path)
    return path


@pytest.fixture
def synapse_file(model_safetensors, tmp_path):
    """Encode model to .synapse and return path."""
    output = str(tmp_path / "model.synapse")
    encoder = SynapseEncoder()
    encoder.encode(model_safetensors, output)
    return output


class TestImportanceScoring:
    def test_embedding_high(self):
        assert score_importance("model.embed_tokens.weight") >= 0.8

    def test_lm_head_high(self):
        assert score_importance("lm_head.weight") >= 0.8

    def test_attention_medium(self):
        assert 0.6 <= score_importance("model.layers.0.self_attn.q_proj.weight") <= 0.8

    def test_mlp_lower(self):
        assert score_importance("model.layers.0.mlp.gate_proj.weight") <= 0.7

    def test_layernorm_low(self):
        assert score_importance("model.layers.0.input_layernorm.weight") <= 0.4


class TestAnalyzer:
    def test_analyze_returns_manifest(self, model_safetensors):
        analyzer = ModelAnalyzer()
        manifest = analyzer.analyze(model_safetensors)
        assert isinstance(manifest, ModelManifest)
        assert len(manifest.tensors) == 12
        assert manifest.total_params > 0

    def test_tensor_metadata(self, model_safetensors):
        analyzer = ModelAnalyzer()
        manifest = analyzer.analyze(model_safetensors)
        embed = manifest.tensors["model.embed_tokens.weight"]
        assert embed.shape == [256, 128]
        assert embed.importance >= 0.8
        assert embed.is_decomposable is True

    def test_1d_not_decomposable(self, model_safetensors):
        analyzer = ModelAnalyzer()
        manifest = analyzer.analyze(model_safetensors)
        ln = manifest.tensors["model.layers.0.input_layernorm.weight"]
        assert ln.is_decomposable is False


class TestEncoding:
    def test_creates_file(self, model_safetensors, tmp_path):
        output = str(tmp_path / "test.synapse")
        encoder = SynapseEncoder()
        encoder.encode(model_safetensors, output)
        assert os.path.exists(output)
        assert os.path.getsize(output) > 0

    def test_magic_header(self, synapse_file):
        from synapse import MAGIC
        with open(synapse_file, "rb") as f:
            assert f.read(len(MAGIC)) == MAGIC

    def test_encode_from_dict(self, synthetic_model, tmp_path):
        output = str(tmp_path / "from_dict.synapse")
        encoder = SynapseEncoder()
        encoder.encode_from_dict(synthetic_model, output)
        assert os.path.exists(output)


class TestDecoding:
    def test_decode_full_shapes_match(self, synapse_file, synthetic_model):
        decoder = SynapseDecoder()
        result = decoder.decode_full(synapse_file)
        assert set(result.keys()) == set(synthetic_model.keys())
        for name in synthetic_model:
            assert result[name].shape == synthetic_model[name].shape, f"Shape mismatch for {name}"

    def test_decode_full_values_close(self, synapse_file, synthetic_model):
        """Full decode should reconstruct very close to original (float32 SVD roundtrip)."""
        decoder = SynapseDecoder()
        result = decoder.decode_full(synapse_file)
        for name in synthetic_model:
            np.testing.assert_allclose(
                result[name], synthetic_model[name].astype(np.float32),
                rtol=1e-4, atol=1e-4,
                err_msg=f"Value mismatch for {name}",
            )

    def test_decode_level0_has_all_tensors(self, synapse_file, synthetic_model):
        decoder = SynapseDecoder()
        result = decoder.decode_level(synapse_file, level=0)
        # All tensors should exist (high-importance as full, others as partial or zero)
        assert set(result.keys()) == set(synthetic_model.keys())

    def test_decode_level0_shapes_match(self, synapse_file, synthetic_model):
        decoder = SynapseDecoder()
        result = decoder.decode_level(synapse_file, level=0)
        for name in synthetic_model:
            assert result[name].shape == synthetic_model[name].shape, f"Shape mismatch at level 0 for {name}"

    def test_progressive_quality_improves(self, synapse_file, synthetic_model):
        """Each level should be closer to original than the previous one."""
        decoder = SynapseDecoder()
        errors = []
        for level in range(4):
            result = decoder.decode_level(synapse_file, level=level)
            # Compute total reconstruction error
            total_err = 0.0
            total_norm = 0.0
            for name in synthetic_model:
                diff = result[name] - synthetic_model[name].astype(np.float32)
                total_err += np.sum(diff ** 2)
                total_norm += np.sum(synthetic_model[name].astype(np.float32) ** 2)
            rel_err = np.sqrt(total_err / max(total_norm, 1e-10))
            errors.append(rel_err)

        # Each level should be <= previous (quality monotonically improves)
        for i in range(1, len(errors)):
            assert errors[i] <= errors[i - 1] + 1e-6, (
                f"Quality did not improve: level {i} error {errors[i]:.6f} > level {i-1} error {errors[i-1]:.6f}"
            )

    def test_save_to_safetensors(self, synapse_file, tmp_path):
        decoder = SynapseDecoder()
        output = str(tmp_path / "reconstructed.safetensors")
        decoder.decode_full(synapse_file, output_path=output)
        assert os.path.exists(output)

        from safetensors.numpy import load_file
        loaded = load_file(output)
        assert len(loaded) == 12

    def test_get_manifest(self, synapse_file):
        decoder = SynapseDecoder()
        manifest = decoder.get_manifest(synapse_file)
        assert isinstance(manifest, ModelManifest)
        assert len(manifest.tensors) == 12


class TestProtocol:
    def test_send_recv_roundtrip(self, synapse_file, synthetic_model, tmp_path):
        """Test streaming protocol by running sender and receiver in threads."""
        from synapse.protocol import SynapseReceiver, SynapseSender

        output = str(tmp_path / "received.safetensors")
        port = 19100  # Use high port to avoid conflicts

        received_levels = []

        def on_level(level, tensors):
            received_levels.append(level)

        # Start receiver in background
        receiver = SynapseReceiver(port)
        result_holder = [None]
        error_holder = [None]

        def run_receiver():
            try:
                result_holder[0] = receiver.receive(
                    output, on_level_received=on_level
                )
            except Exception as e:
                error_holder[0] = e

        recv_thread = threading.Thread(target=run_receiver, daemon=True)
        recv_thread.start()

        import time
        time.sleep(0.2)  # Let receiver start listening

        # Send
        sender = SynapseSender(synapse_file)
        sender.send("127.0.0.1", port)

        recv_thread.join(timeout=10)

        assert error_holder[0] is None, f"Receiver error: {error_holder[0]}"
        assert result_holder[0] is not None, "No result received"
        assert len(received_levels) > 0, "No levels received"

        # Verify shapes
        for name in synthetic_model:
            assert result_holder[0][name].shape == synthetic_model[name].shape

    def test_early_stop(self, synapse_file, synthetic_model, tmp_path):
        """Test that receiver can signal early stop."""
        from synapse.protocol import SynapseReceiver, SynapseSender

        output = str(tmp_path / "early_stop.safetensors")
        port = 19101

        receiver = SynapseReceiver(port)
        result_holder = [None]

        def run_receiver():
            result_holder[0] = receiver.receive(output, stop_at_level=1)

        recv_thread = threading.Thread(target=run_receiver, daemon=True)
        recv_thread.start()

        import time
        time.sleep(0.2)

        sender = SynapseSender(synapse_file)
        sender.send("127.0.0.1", port)

        recv_thread.join(timeout=10)

        assert result_holder[0] is not None
        # All tensor names should be present
        assert set(result_holder[0].keys()) == set(synthetic_model.keys())


class TestManifestSerialization:
    def test_roundtrip_json(self, model_safetensors):
        analyzer = ModelAnalyzer()
        manifest = analyzer.analyze(model_safetensors)
        json_str = manifest.to_json()
        restored = ModelManifest.from_json(json_str)
        assert len(restored.tensors) == len(manifest.tensors)
        for name in manifest.tensors:
            assert restored.tensors[name].shape == manifest.tensors[name].shape
            assert restored.tensors[name].importance == manifest.tensors[name].importance
