# SYNAPSE

**Structured Yielding of Neural Architectures via Progressive Spectral Exchange**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://python.org)
[![Tests](https://img.shields.io/badge/tests-21%20passing-brightgreen.svg)](tests/)
[![Status](https://img.shields.io/badge/status-research%20prototype-orange.svg)]()

> A wire protocol and file format for progressive, structure-aware distribution of neural network weights. The receiver has a working model before the transfer completes.

---

## Table of contents

1. [Overview](#overview)
2. [Problem statement](#problem-statement)
3. [Mathematical foundation](#mathematical-foundation)
4. [Architecture](#architecture)
5. [File format](#file-format)
6. [Wire protocol](#wire-protocol)
7. [Reconstruction](#reconstruction)
8. [Empirical results](#empirical-results)
9. [Limitations](#limitations)
10. [Installation](#installation)
11. [Usage](#usage)
12. [Project structure](#project-structure)
13. [Roadmap](#roadmap)

---

## Overview

SYNAPSE addresses a fundamental inefficiency in the distribution of neural network models: current tooling treats weight files as opaque byte sequences and delivers nothing useful until the transfer is 100% complete.

Neural network weight matrices are not opaque. They are the product of gradient-based optimisation over high-dimensional data and carry deep mathematical structure — specifically, they are approximately **low-rank**. SYNAPSE exploits this structure to enable *progressive delivery*: a receiver reconstructs an approximate but functional model from the leading singular components of each weight matrix, then refines that approximation continuously as more data arrives. At any point, the receiver may signal the sender to stop if the current quality level is sufficient for the application.

---

## Problem statement

The scale of neural network models has increased by several orders of magnitude over the past decade. A contemporary 70-billion parameter model occupies approximately 140 GB in single-precision floating point. Distributing such models to inference infrastructure, edge devices, or research collaborators presents three compounding problems.

**Unavailability windows.** An inference server receiving a model update cannot serve requests until the full file arrives. On a 1 Gbps link, 140 GB requires approximately 18 minutes of complete unavailability. Coordinated fleet updates multiply this cost across every server in the deployment.

**Transfer fragility.** A connection interrupted at 99% completion yields nothing. The receiver holds partial data it cannot use, and the transfer must restart from the beginning. On degraded links (satellite, cellular, contested RF), this is the common case rather than the exception.

**Uniform prioritisation of heterogeneous data.** Conventional byte-stream transfer assigns equal priority to every byte in the file. In practice, the bytes encoding the token embedding matrix and the final output projection are orders of magnitude more consequential to model output than the bytes encoding a bias vector in a deep feed-forward layer. Current protocols make no distinction.

> [!NOTE]
> Existing partial solutions — quantized variants (GGUF), low-rank adapters (LoRA), delta patching — address file size or update efficiency but do not solve the streaming problem. None provide a wire protocol in which the receiver becomes progressively more capable as data arrives and can terminate the transfer early.

---

## Mathematical foundation

### Singular value decomposition

For any real matrix $\mathbf{W} \in \mathbb{R}^{m \times n}$, the singular value decomposition (SVD) gives:

$$\mathbf{W} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$$

where $\mathbf{U} \in \mathbb{R}^{m \times r}$ and $\mathbf{V} \in \mathbb{R}^{n \times r}$ have orthonormal columns, and $\boldsymbol{\Sigma} = \text{diag}(\sigma_1, \sigma_2, \ldots, \sigma_r)$ with $\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_r \geq 0$.

The best rank-$k$ approximation of $\mathbf{W}$ in the Frobenius norm is the truncated SVD:

$$\mathbf{W}_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i \mathbf{v}_i^\top$$

where $\mathbf{u}_i$ and $\mathbf{v}_i$ are the $i$-th columns of $\mathbf{U}$ and $\mathbf{V}$ respectively. By the Eckart–Young–Mirsky theorem, no rank-$k$ matrix achieves a smaller Frobenius-norm approximation error.

### The low-rank hypothesis for trained weights

For a uniformly random matrix, the singular values follow the Marchenko–Pastur distribution and decay slowly — no small subset dominates. For a trained weight matrix, the singular values decay rapidly. This is an empirical consequence of optimisation: gradient descent on a loss defined over a lower-dimensional manifold of tasks tends to concentrate learned representations in a low-dimensional subspace of the weight space.

Concretely, for most weight matrices in large transformer models, the top $k$ singular values satisfy:

$$\frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2} \approx 0.80 \text{ to } 0.95 \quad \text{for } k \approx 0.10 \text{ to } 0.20 \cdot r$$

This is the empirical basis on which techniques such as LoRA, SVFT, and spectral pruning are founded, and on which SYNAPSE's progressive delivery guarantee rests.

> [!IMPORTANT]
> SYNAPSE's benefit is proportional to the degree of singular value concentration in the weight matrices being transferred. Randomly initialised weights, weights from very early in training, and non-weight tensors (embeddings, biases) may not exhibit this concentration. See [Limitations](#limitations).

### Reconstruction error bound

Given a weight matrix $\mathbf{W}$ with full SVD and a receiver that has received singular components up to rank $k$, the reconstruction $\hat{\mathbf{W}}_k = \mathbf{W}_k$ satisfies:

$$\|\mathbf{W} - \hat{\mathbf{W}}_k\|_F = \sqrt{\sum_{i=k+1}^{r} \sigma_i^2}$$

This is strictly decreasing in $k$. Reconstruction quality is therefore a monotonically improving function of data received — a formal guarantee, not an empirical observation.

---

## Architecture

### Quality levels

SYNAPSE partitions the SVD of each weight matrix into four quality levels. The rank fractions are tuned to the typical singular value decay profile of transformer models trained at scale.

| Level | Rank fraction | Cumulative data | Description |
|------:|:-------------:|:---------------:|:------------|
| 0 | Top 5% of singular values | ~35% of model | Rough approximation. Model produces outputs; quality depends on task. |
| 1 | Next 15% | ~45% | Good approximation. Output quality approaches the full model on most tasks. |
| 2 | Next 40% | ~75% | Near-exact. Marginal quality difference detectable only on sensitive tasks. |
| 3 | Remaining 40% (residuals) | 100% | Exact reconstruction to floating-point precision. |

> [!TIP]
> For most inference applications, Level 2 is sufficient. Level 3 is necessary only when bit-exact reproducibility is required (e.g., numerical verification, differential testing).

### Layer importance scoring

Not all tensors in a model contribute equally to output quality. SYNAPSE assigns a static importance score $\alpha \in [0, 1]$ to each tensor based on its architectural role. Tensors with $\alpha \geq 0.8$ are transmitted in full at Level 0, bypassing SVD decomposition entirely.

| Layer type (matched by name pattern) | $\alpha$ | Rationale |
|:-------------------------------------|:--------:|:----------|
| `embed_tokens`, `embedding` | 1.0 | Every token representation passes through this layer. Degradation affects all outputs. |
| `lm_head`, `output_projection` | 1.0 | Final logit computation. Any error propagates directly to output distribution. |
| `q_proj`, `k_proj`, `v_proj`, `o_proj` | 0.7 | Attention projections. Important but partially redundant across heads. |
| `mlp`, `gate_proj`, `up_proj`, `down_proj`, `fc` | 0.5 | Feed-forward layers. Large capacity with graceful degradation. |
| `layernorm`, `norm`, `bias` | 0.3 | Normalisation and offset terms. Robust to approximation. |

---

## File format

The `.synapse` binary container is defined as follows. All multi-byte integers are little-endian.

```
┌──────────────────────────────────────────────┐
│ Magic: "SYNAPSE\x01"  (8 bytes)              │
├──────────────────────────────────────────────┤
│ manifest_len : uint32                        │
│ manifest     : UTF-8 JSON (manifest_len B)   │
│                                              │
│   {                                          │
│     "tensors": {                             │
│       "<name>": {                            │
│         "shape": [m, n],                     │
│         "dtype": "float32",                  │
│         "importance": float,                 │
│         "is_decomposable": bool,             │
│         "estimated_rank": int                │
│       }                                      │
│     },                                       │
│     "levels": {                              │
│       "0": [ { "tensor_name", "component",  │
│                "rank_start", "rank_end",     │
│                "data_offset", "data_length", │
│                "shape", "dtype" } ]          │
│       ...                                    │
│     }                                        │
│   }                                          │
├──────────────────────────────────────────────┤
│ level_0_len : uint32                         │
│ level_0_data                                 │
│                                              │
│   For each SVD component in level 0:         │
│   ┌──────────────────────────────────┐       │
│   │ u_len  : uint32                  │       │
│   │ U_chunk: float32[] (u_len bytes) │       │
│   │ s_len  : uint32                  │       │
│   │ Σ_chunk: float32[] (s_len bytes) │       │
│   │ vt_len : uint32                  │       │
│   │ Vᵀchunk: float32[] (vt_len bytes)│       │
│   └──────────────────────────────────┘       │
├──────────────────────────────────────────────┤
│ level_1_len : uint32                         │
│ level_1_data  (same structure)               │
├──────────────────────────────────────────────┤
│ level_2_len : uint32                         │
│ level_2_data  (same structure)               │
├──────────────────────────────────────────────┤
│ level_3_len : uint32                         │
│ level_3_data  (residuals + full-precision)   │
└──────────────────────────────────────────────┘
```

Each level section is independently parseable. A decoder reading only the manifest and levels 0 through $L$ can reconstruct a complete (approximate) model without access to levels $L+1$ through 3.

> [!NOTE]
> The `.synapse` file is slightly larger than the original due to manifest overhead and per-component length prefixes (~10% overhead in testing). For applications that always require Level 3 quality, there is no size benefit over conventional transfer.

---

## Wire protocol

SYNAPSE streams quality levels over TCP. The protocol is intentionally minimal.

**Frame format** (one frame per tensor component per level):

```
 0       1       2       3       4       5       6
 ┌───────┬───────────────┬───────────────────────┐
 │ level │   name_len    │        data_len        │
 │ uint8 │    uint16     │        uint32          │
 └───────┴───────────────┴───────────────────────┘
 ┌──────────────────────────────────────────────────────────┐
 │  tensor_name (name_len bytes, UTF-8)                     │
 ├──────────────────────────────────────────────────────────┤
 │  data (data_len bytes — packed U/Σ/Vᵀ chunk)             │
 └──────────────────────────────────────────────────────────┘
```

**Session flow:**

```
Sender                          Receiver
  │                                │
  │──── level 0 frames ──────────► │  receiver reconstructs L0 model
  │                                │
  │◄─── CONTINUE (0x00) ────────── │  receiver requests next level
  │                                │
  │──── level 1 frames ──────────► │  receiver reconstructs L1 model
  │                                │
  │◄─── STOP (0x01) ─────────────  │  receiver signals sufficient quality
  │                                │
  │  (closes connection)           │
```

The receiver sends a 1-byte control signal after each level: `0x00` to continue, `0x01` to stop. The sender respects `STOP` immediately, transmitting no further data.

---

## Reconstruction

Given SVD components received through level $L$, the decoder reconstructs each weight matrix as the sum of outer products:

$$\hat{\mathbf{W}}^{(L)} = \sum_{l=0}^{L} \sum_{i \in \mathcal{R}_l} \sigma_i \, \mathbf{u}_i \mathbf{v}_i^\top$$

where $\mathcal{R}_l$ is the set of rank indices assigned to level $l$.

Since $\mathcal{R}_0, \mathcal{R}_1, \mathcal{R}_2, \mathcal{R}_3$ partition $\{1, \ldots, r\}$, the full reconstruction at $L = 3$ satisfies:

$$\hat{\mathbf{W}}^{(3)} = \sum_{i=1}^{r} \sigma_i \, \mathbf{u}_i \mathbf{v}_i^\top = \mathbf{W}$$

**Reconstruction error as a function of level:**

$$\|\mathbf{W} - \hat{\mathbf{W}}^{(L)}\|_F = \sqrt{\sum_{i \notin \bigcup_{l=0}^{L} \mathcal{R}_l} \sigma_i^2}$$

This quantity is strictly non-increasing in $L$, guaranteeing monotonic quality improvement.

---

## Empirical results

The following benchmark uses synthetic structured weights with rank $\approx 15\%$ of matrix dimension — a conservative proxy for the low-rank structure observed in trained transformer models. Model: 16 tensors, 41 MB raw size.

| Level | Data received (MB) | % of raw | Avg. rel. error | Max rel. error | Verdict |
|------:|-------------------:|---------:|----------------:|---------------:|:--------|
| L0 | 17.7 | 35.3% | 12.10% | 39.65% | Usable |
| L1 | 22.9 | 45.5% | 3.11% | 4.61% | Good |
| L2 | 36.6 | 72.8% | 1.59% | 2.61% | Good |
| L3 | 50.3 | 100.0% | 0.00% | 0.00% | Exact |

*Relative error per tensor:* $\lVert \hat{\mathbf{W}} - \mathbf{W} \rVert_F \;/\; \lVert \mathbf{W} \rVert_F$, *averaged across all tensors.*

Key observations:
- Quality improves monotonically across all four levels, as guaranteed by the Eckart–Young bound.
- Level 3 achieves exact reconstruction (zero error to float32 precision).
- A receiver stopping at Level 1 has transferred only 45.5% of the raw model size.

> [!WARNING]
> The synthetic benchmark uses structured random weights to control experimental conditions. These weights have the correct spectral decay profile but are not trained models. The practical impact of L0/L1 approximation error on downstream task accuracy (perplexity, benchmark scores) has not been characterised and will vary significantly by model architecture and task sensitivity. **Do not interpret "usable" in the table above as a claim about production inference quality.**

---

## Limitations

> [!CAUTION]
> **SYNAPSE is a research prototype (v0.1).** It has not been validated against real trained models, has no transfer resume capability, and lacks integrity verification. It is not production-ready.

**Scope: trained weights only.** SYNAPSE provides no advantage over conventional transfer for randomly initialised weights, encrypted data, or any data that does not exhibit rapid singular value decay. The protocol is designed exclusively for the distribution of trained neural network weights.

**File size overhead.** The `.synapse` container is approximately 10% larger than the raw weight file due to manifest metadata and per-component framing. For applications where full Level 3 quality is always required, SYNAPSE adds overhead without benefit.

**SVD computational cost at encoding time.** Computing the full SVD of large weight matrices is $O(mn \cdot \min(m, n))$. For a matrix such as the vocabulary embedding in a large language model ($32{,}000 \times 4{,}096$), this is computationally significant. The current implementation uses `numpy.linalg.svd`; production use would require truncated SVD via `scipy.sparse.linalg.svds` or a specialised GPU routine.

**Approximation error characterisation.** The Frobenius-norm reconstruction error measured here does not directly translate to downstream task degradation. A 12% weight-space error at Level 0 may produce negligible perplexity regression on some models and severe quality loss on others. This relationship requires empirical characterisation per model family.

**Prior art.** The mathematical foundations of this work — SVD, truncated low-rank approximation, progressive transmission, importance-weighted prioritisation — are individually well-established in the literature (Eckart & Young 1936; Golub & Reinsch 1970; LoRA, Hu et al. 2021; SVFT; spectral pruning). The contribution of this work is their integration into a coherent wire protocol with formal level semantics, a self-describing binary file format, and an early-stop mechanism. This is an engineering contribution.

---

## Installation

```bash
git clone https://github.com/userFRM/synapse.git
cd synapse
pip install -r requirements.txt
```

**Requirements:** `numpy>=1.24`, `safetensors>=0.4`, `scipy>=1.10`, `pytest>=7.0` (tests only)

---

## Usage

### Encode a model

```bash
python3 -m synapse encode model.safetensors model.synapse
```

### Decode at a specific quality level

```bash
# Level 1 — good approximation, ~45% of data
python3 -m synapse decode model.synapse output.safetensors --level 1

# Full exact reconstruction (default)
python3 -m synapse decode model.synapse output.safetensors --level 3
```

### Stream over a network

```bash
# On the receiver: listen on port 9100, stop when Level 2 quality is reached
python3 -m synapse recv 9100 output.safetensors --stop-at-level 2

# On the sender
python3 -m synapse send model.synapse receiver-host:9100
```

### Run the test suite

```bash
python3 -m pytest tests/ -v
# 21 tests: encode/decode roundtrip, progressive quality, layer scoring, manifest serialisation, protocol
```

---

## Project structure

```
synapse/
├── synapse/
│   ├── __init__.py       Core types: ModelManifest, TensorMeta, LevelEntry, score_importance()
│   ├── analyzer.py       Model structure analysis — SVD rank estimation, sparsity, importance scoring
│   ├── encoder.py        Progressive encoder — .synapse file writer, SVD rank splitting
│   ├── decoder.py        Per-level reconstruction from packed SVD components
│   ├── protocol.py       TCP streaming — SynapseSender, SynapseReceiver, early-stop signal
│   ├── send.py           CLI sender entrypoint
│   └── recv.py           CLI receiver entrypoint
└── tests/
    └── test_roundtrip.py 21 tests covering all components
```

---

## Roadmap

| Priority | Item |
|:--------:|:-----|
| High | Benchmark on real trained models (GPT-2 125M, Llama-3 8B) with downstream task quality at each level |
| High | Per-level integrity checksums (SHA-256 of each level blob in manifest) |
| High | Transfer resume from level boundary |
| Medium | Truncated SVD via `scipy.sparse.linalg.svds` for large tensors |
| Medium | Streaming encode (no full SVD in memory) |
| Low | Integration adapter for vLLM / TGI inference server hot-reload |
| Low | Rust transport core (higher throughput, lower latency than Python TCP) |

---

## License

Apache 2.0. See [LICENSE](LICENSE).

---

*SYNAPSE — March 2026*
