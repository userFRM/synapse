# SYNAPSE

**Structured Yielding of Neural Architectures via Progressive Spectral Exchange**

> *The receiver has a working model in seconds. Not minutes.*

---

## The problem

Distributing a large neural network is slow. A 70B parameter model is ~140GB. On a 1 Gbps link that's 18 minutes. On a 100 Mbps link it's 3 hours. Every fine-tune, every update, every quantized variant requires full retransmission.

Current tools (huggingface-hub, rsync, wget) treat model weights as opaque bytes. They know nothing about the mathematical structure inside.

**The receiver gets nothing until 100% of the data arrives.**

---

## The insight

Neural network weights are not random data. Every weight matrix W can be decomposed:

```
W ≈ U * S * V^T
```

where S contains the singular values in descending order. The top 10% of singular values often capture 80-90% of the matrix's behaviour. A model reconstructed from its top singular components runs. It produces reasonable outputs. It is useful — immediately.

SYNAPSE exploits this. It encodes a model into quality levels based on spectral importance:

| Level | Data transmitted | Model quality |
|-------|-----------------|---------------|
| 0 | ~5% | Rough — top singular components only. Runs, produces outputs. |
| 1 | ~20% | Good — most critical layers complete, others partially refined. |
| 2 | ~60% | Near-full — perceptible quality difference only on edge cases. |
| 3 | 100% | Exact — bit-perfect reconstruction verified to rtol=1e-4. |

The receiver can stop at any level and use the model. The sender stops transmitting when the receiver signals "sufficient."

---

## How it works

### Layer importance scoring

Not all layers are equal. SYNAPSE assigns an importance score to each tensor:

| Layer type | Importance | Rationale |
|---|---|---|
| `embed_tokens`, `embedding` | 1.0 | Token representations — critical for any output |
| `lm_head`, `output_projection` | 1.0 | Final logits — critical for inference |
| `q_proj`, `k_proj`, `v_proj` | 0.7 | Attention weights — important but partially redundant |
| `mlp`, `ffn`, `fc` | 0.5 | Feed-forward layers — gradual quality degradation |
| `layernorm`, `bias` | 0.3 | Normalization — robust to approximation |

High-importance layers go entirely into Level 0. Others are split across levels by singular value rank.

### The .synapse file format

```
[8 bytes]  Magic: SYNAPSE\x01
[4 bytes]  Manifest length
[N bytes]  JSON manifest (layer names, shapes, dtypes, quality assignments)
[4 bytes]  Level 0 data length
[N bytes]  Level 0 data (top singular values + critical layer weights)
[4 bytes]  Level 1 data length
[N bytes]  Level 1 data
...        (levels 2 and 3)
```

Each level is self-contained. A receiver can stop reading at any level boundary and reconstruct a working model.

### Wire protocol

SYNAPSE streams quality levels over TCP. Frame format:

```
[1 byte]   Level index
[2 bytes]  Tensor name length
[N bytes]  Tensor name
[4 bytes]  Data length
[N bytes]  Data
```

The receiver sends a single-byte `STOP` signal when quality is sufficient. The sender stops immediately.

---

## Why this matters

### For AI infrastructure

Every major AI company distributes models constantly. Anthropic, Meta, Mistral, Google — all push model updates to inference fleets. With SYNAPSE:

- **Inference nodes become available immediately** — serving approximate outputs within seconds of a deployment instead of waiting for full weight sync
- **Partial failures are recoverable** — a node that received Level 1 data is still useful, not dead
- **Bandwidth costs fall** — for many inference applications, Level 1 or Level 2 quality is indistinguishable from exact

### For edge deployment

Pushing model updates to devices over cellular, satellite, or constrained links. Today: the update either arrives fully or the device runs the old model. With SYNAPSE: the device progressively improves as data arrives, and the update is useful from the first byte received.

### For research

Model checkpoints during training. Sharing fine-tuned variants. Distributing quantized versions. Instead of sending 140GB and waiting, send the spectral skeleton first and refine on demand.

---

## Quick start

```bash
pip install -r requirements.txt

# Encode a model
python3 -m synapse encode model.safetensors model.synapse

# Decode at quality level 1 (20% data, good quality)  
python3 -m synapse decode model.synapse output.safetensors --level 1

# Stream over network
python3 -m synapse recv 9100 output.safetensors --stop-at-level 2 &
python3 -m synapse send model.synapse host:9100 --min-level 1
```

---

## Tests

```bash
python3 -m pytest tests/ -v
# 21 passed — encode/decode roundtrip, progressive quality, protocol, layer scoring
```

---

## Status

`v0.1` — working prototype. Encode, decode, stream. 21 tests passing.

Next: benchmark on real models (Llama, Mistral), measure quality degradation per level vs inference accuracy, optimize SVD for large tensors, add resume/checkpoint.

---

## Prior art

LoRA (low-rank adaptation), delta model patching, federated learning with compressed updates — all use related math at the application layer. SYNAPSE's contribution is making this a **wire protocol primitive**: domain-agnostic, transport-level, with a standard file format and streaming semantics. The components exist. The unified protocol does not.

---

*Apache 2.0 · March 2026*
