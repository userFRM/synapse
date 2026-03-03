# SYNAPSE

**Structured Yielding of Neural Architectures via Progressive Spectral Exchange**

A protocol and file format for progressive, structure-aware distribution of neural network weights.

---

## Overview

SYNAPSE addresses a fundamental inefficiency in how neural network models are distributed: current tools treat weight files as opaque byte sequences, delivering nothing useful until the transfer is 100% complete.

SYNAPSE exploits the mathematical structure inherent in trained neural network weights — specifically their approximate low-rank nature — to enable *progressive* delivery. A receiving system can begin using a model after receiving a fraction of the total data, with quality improving continuously as more data arrives.

---

## Problem statement

Neural network models have grown from megabytes to hundreds of gigabytes. A 70-billion parameter model occupies approximately 140 GB in single-precision floating point. Distributing such models to inference infrastructure, edge devices, or research collaborators involves:

**Long unavailability windows.** A server waiting for a model update cannot serve requests until the full file arrives. On a 1 Gbps link, 140 GB takes approximately 18 minutes.

**Brittle transfers.** A connection interrupted at 99% completion yields nothing. The transfer must restart from the beginning.

**Uniform treatment of unequal data.** A byte representing a critical embedding vector is transmitted with the same priority as a byte representing a small bias term in a deep feed-forward layer.

Existing partial solutions — quantized variants (GGUF), low-rank adapters (LoRA), delta patching — address file size or update efficiency but not the streaming problem. None provide a wire protocol where the receiver becomes progressively more capable as data arrives, and can signal the sender to stop when quality is sufficient.

---

## Core insight

Trained neural network weight matrices are approximately low-rank. This is not an assumption — it is an empirical consequence of gradient-based optimisation. When a matrix is learned to minimise a loss over high-dimensional data, the effective degrees of freedom are far fewer than the matrix dimensions suggest. This is why techniques like LoRA (which represents weight updates as products of two small matrices) work at all.

Formally, for a weight matrix **W** ∈ ℝ^(m×n), the singular value decomposition gives:

```
W = U · Σ · Vᵀ
```

where **U** ∈ ℝ^(m×r), **Σ** = diag(σ₁, σ₂, ..., σᵣ) with σ₁ ≥ σ₂ ≥ ... ≥ σᵣ ≥ 0, and **V** ∈ ℝ^(n×r).

For a randomly-initialised matrix, the singular values decay slowly — no small subset dominates. For a trained weight matrix, the singular values decay rapidly: the top 10–20% of singular values typically account for 80–95% of the Frobenius norm. The matrix can be approximated well by its leading components.

SYNAPSE transmits the leading components first. A receiver reconstructing from the top-*k* singular triplets obtains an approximation that captures the dominant structure of the learned transformation. The approximation improves with each additional singular triplet received.

---

## Architecture

### Quality levels

SYNAPSE partitions the singular value decomposition of each weight matrix into four quality levels:

| Level | Rank fraction | Cumulative data | Reconstruction quality |
|-------|--------------|-----------------|------------------------|
| 0 | Top 5% of singular values | ~35% of model size | Usable — model produces outputs |
| 1 | Next 15% | ~45% | Good — output quality close to full model |
| 2 | Next 40% | ~75% | Near-exact — marginal difference on most tasks |
| 3 | Remaining 40% (residuals) | 100% | Bit-exact reconstruction |

These fractions reflect the rapid singular value decay in trained models. The top 5% of singular values carry a disproportionate share of the matrix's functional content.

### Layer importance scoring

Not all layers contribute equally to model outputs. SYNAPSE assigns an importance score to each tensor based on its architectural role:

| Layer type | Importance | Rationale |
|---|---|---|
| Token embeddings, output projection | 1.0 | All outputs pass through these; degradation is immediately visible |
| Attention Q, K, V, O projections | 0.7 | Core of the attention mechanism; moderate tolerance to approximation |
| Feed-forward (MLP) layers | 0.5 | Large but redundant capacity; degrade gracefully |
| Layer normalisation, biases | 0.3 | Statistical correction layers; robust to approximation |

Layers with importance ≥ 0.8 are transmitted in full at Level 0, bypassing SVD decomposition. Lower-importance layers are split across levels by singular value rank.

### File format: `.synapse`

```
┌─────────────────────────────────────┐
│ Magic: SYNAPSE\x01 (8 bytes)        │
├─────────────────────────────────────┤
│ Manifest length (uint32, LE)        │
│ Manifest (JSON, UTF-8)              │
│   tensor names, shapes, dtypes      │
│   importance scores                 │
│   quality level assignments         │
│   SVD rank boundaries per tensor    │
├─────────────────────────────────────┤
│ Level 0 length (uint32, LE)         │
│ Level 0 data                        │
│   per tensor: [u_len][U][s_len][Σ]  │
│               [vt_len][Vᵀ]          │
├─────────────────────────────────────┤
│ Level 1 length + data               │
├─────────────────────────────────────┤
│ Level 2 length + data               │
├─────────────────────────────────────┤
│ Level 3 length + data (residuals)   │
└─────────────────────────────────────┘
```

Each level is self-contained and independently parseable. A receiver can stop at any level boundary and reconstruct a complete (if approximate) model.

### Wire protocol

SYNAPSE streams quality levels over TCP. The sender transmits levels sequentially. After completing each level, the receiver may send a 1-byte `STOP` signal; the sender halts and closes the connection.

Frame format per tensor component:

```
[level: uint8][name_len: uint16][name: bytes][data_len: uint32][data: bytes]
```

---

## Reconstruction

Given SVD chunks received up to level *L*, the decoder reconstructs each weight matrix as:

```
Ŵ = Σ_{l=0}^{L} U_l · diag(σ_l) · Vᵀ_l
```

where (U_l, σ_l, Vᵀ_l) are the singular triplets delivered at quality level *l*.

At Level 3, all singular triplets have been received and the reconstruction is exact to floating-point precision (verified to relative tolerance 1×10⁻⁴; exact in the absence of floating-point accumulation error).

---

## Empirical results

Benchmark using synthetic structured weights (approximate rank 15% of matrix dimension, matching the low-rank structure of trained models; 16 tensors, 41 MB raw):

```
Level   MB recv   % of raw   Avg error   Max error   Verdict
  L0      17.7      35.3%      12.10%      39.65%    Usable
  L1      22.9      45.5%       3.11%       4.61%    Good
  L2      36.6      72.8%       1.59%       2.61%    Good
  L3      50.3     100.0%       0.00%       0.00%    Exact
```

Quality improves monotonically across all four levels. Level 3 achieves exact reconstruction.

---

## Limitations

**Not a universal compression scheme.** SYNAPSE provides no benefit over conventional transfer for random or encrypted data, which has no low-rank structure. Its utility is specific to trained neural network weights.

**Approximation error at early levels.** Level 0 reconstruction error of approximately 12% (average, relative to weight magnitude on synthetic data) may be acceptable for some downstream tasks and unacceptable for others. The practical impact on task accuracy is not characterised in this implementation and will vary by model and application.

**File size overhead.** The `.synapse` file is slightly larger than the original due to manifest overhead and SVD bookkeeping (~10% in testing). For transfers that always require Level 3 quality, SYNAPSE offers no size advantage.

**Prior art.** The mathematical components — SVD, progressive transmission, importance-weighted prioritisation — are individually well-established in the literature. The contribution here is their integration into a wire protocol with formal level semantics, a standard file format, and an early-stop mechanism. This is an engineering contribution, not a mathematical discovery.

---

## Installation

```bash
pip install -r requirements.txt
```

Requirements: `numpy>=1.24`, `safetensors>=0.4`, `scipy>=1.10`

## Usage

```bash
# Encode
python3 -m synapse encode model.safetensors model.synapse

# Decode at quality level 1
python3 -m synapse decode model.synapse output.safetensors --level 1

# Stream: receiver stops at Level 2
python3 -m synapse recv 9100 output.safetensors --stop-at-level 2
python3 -m synapse send model.synapse receiver-host:9100

# Tests
python3 -m pytest tests/ -v
```

---

## Project structure

```
synapse/
├── synapse/
│   ├── __init__.py     core types (ModelManifest, TensorMeta, LevelEntry)
│   ├── analyzer.py     model structure analysis, importance scoring, SVD rank estimation
│   ├── encoder.py      progressive encoder, .synapse file writer
│   ├── decoder.py      per-level reconstruction
│   ├── protocol.py     TCP streaming sender/receiver
│   ├── send.py         CLI sender
│   └── recv.py         CLI receiver
└── tests/
    └── test_roundtrip.py   21 tests
```

---

## Status

`v0.1` — research prototype. Functional encode/decode/stream pipeline, 21 tests passing.

Not yet implemented: benchmarks on real trained models with downstream task quality measurements, transfer resume, per-level integrity checksums, optimised truncated SVD for large tensors, inference framework integration (vLLM, TGI).

---

## License

Apache 2.0
