# MiniGPT — Decoder-Only Transformer from Scratch

A clean, modular **~13.87M-parameter GPT-style decoder-only Transformer** built from scratch in PyTorch and trained on **TinyStories**, optimized to run on a single **6 GB VRAM GPU (NVIDIA RTX 3050)**.

---

## Highlights

* **From-Scratch Architecture:** Pre-LayerNorm (`bias=False`), Causal Multi-Head Self-Attention via PyTorch `F.scaled_dot_product_attention` (FlashAttention / SDPA), GELU MLP, weight tying between token embeddings and `lm_head`, and GPT-2 residual initialization.
* **Custom Streaming BPE Tokenizer:** 8,192-vocab Byte-Level BPE tokenizer trained directly on streamed `roneneldan/TinyStories` data—zero local Arrow cache bloat.
* **Memory-Mapped Data Pipeline:** Pre-tokenized `uint16` binary datasets (`train.bin`, `val.bin`) loaded via `np.memmap` for fast, low-RAM streaming.
* **6 GB VRAM Training Optimizations:** Automatic Mixed Precision (`bfloat16` / `float16`), Gradient Accumulation (effective batch size of 128 sequences / 32,768 tokens per step), fused `AdamW` with parameter-group weight decay, linear warmup + Cosine Annealing LR, and gradient clipping.
* **Autoregressive Generation:** Top-k and temperature-controlled sampling with clean `<|endoftext|>` termination.

---

## Model & Training Specifications

| Component | Configuration |
| :--- | :--- |
| **Parameters** | `13,865,856` (~13.87M, weight-tied) |
| **Layers / Heads / Dim** | `6` layers / `6` heads / `384` embedding dim (`64` per head) |
| **Context Window** | `256` tokens |
| **Tokenizer** | Custom Byte-Level BPE (`vocab_size = 8,192`) |
| **Dataset** | `roneneldan/TinyStories` (50k train / 2k val stories) |
| **Effective Batch Size** | `128` (`batch_size=32` × `grad_accum_steps=4`) |
| **Optimizer & LR** | Fused AdamW (`lr=6e-4` → `6e-5`, 200-step warmup, cosine decay) |
| **Precision** | AMP (`bfloat16` on CUDA) |
| **Training Steps** | `5,000` iterations |

---

## Results

| Metric | Value |
| :--- | :--- |
| **Best Validation Loss** | `1.8500` |
| **Validation Perplexity (PPL)** | `6.36` |

### Training & Validation Loss Curve
![MiniGPT Loss Curve](outputs/loss_curve.png)

---

## Sample Generation

**Command:**
```bash
python -m src.generate --prompt "Once upon a time, a little" --temperature 0.8 --top_k 40 --max_tokens 200
