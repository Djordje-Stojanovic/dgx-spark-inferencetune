# Pushing Qwen4-35B-A3B Past 100 tok/s on One DGX Spark Without Custom CUDA

*Djordje Stojanovic | December 2026*

Existing Spark Arena recipes on one NVIDIA DGX Spark (GB10) serve `Qwen4-35B-A3B` at 42.6 tok/s on vLLM MTP-3, or 61.9 tok/s on SGLang with a draft model. At 100K context, prior entries sit at 38.8 tok/s (c1) and 86.1 tok/s (c10), or stop at 32K.

This recipe does **100.2 tok/s** (c1), **284.2 tok/s** (c10) and **85.0 / 196.7 tok/s** at 100K context, at **0.0247 KLD** vs official BF16. It uses stock Hugging Face weights, three small Python patches to vLLM and zero custom CUDA kernels. One command: `bash serve.sh`.

![Qwen4-35B-A3B on a single DGX Spark vs Spark Arena baselines](benchmark.png)

## 1. Why the Spark Stalls at 40-62 tok/s

The GB10 has 121 GiB of unified memory on a **273 GB/s** bus. An H100 has 3.35 TB/s. Each decode step streams ~1.6-2.0 GB of active 4-bit routed experts plus ~3 GB of block-FP8 dense/attention projections, embeddings and KV cache (~4.5-6 GB total per step; even more in full FP8). At ~80% effective bus utilization (~220 GB/s), one token takes ~20-26 ms of memory traffic, pinning single-token decode to ~38-50 tok/s.

Two moves get past 100 tok/s without touching quality (no 4-bit KV, no W4A4 experts):

1. **Share one weight read across 8 tokens.** DFlash2 drafts 7 tokens in parallel. The target model then verifies 8 positions in one pass, for about the memory cost of one token.
2. **Remove three Python-level delays** that show up in GB10 profiles once DFlash2 is on. Each one is a patch below.

## 2. Three Small Python Fixes

Every diff in `patches/` is SHA-256 checked at launch and small enough to upstream to vLLM.

### Fix 1: `s1-c` (ring alignment + quantized drafter)

- `71242.diff` rounds `compress_ratio + num_speculative_tokens` up to a power of two in the QSA indexer. The ring then lines up with `--block-size 2176`, and rejected draft rows stop overwriting committed keys at `K=7`.
- `body.diff` passes `quantization_config` from `SpeculativeConfig` into the draft `ModelConfig`. The drafter now runs `nvfp4_weight_only` on MLP/FC and `fp8_per_block` on attention. The full target model still verifies every drafted token, so the output distribution does not change.

### Fix 2: `w5-07-sync-fix` (no sync stall at fixed `K=7`)

A 4-line diff in `vllm/v1/worker/gpu/spec_decode/speculator.py`:

```python
_W5_NO_OBSERVE = __import__("os").environ.get("W5_NO_DEPTH_OBSERVE") == "1"  # W5-07
...
if _mbx_depth is not None and _mbx_depth.D.on and not _W5_NO_OBSERVE:
    _mbx_depth.observe(idx_mapping, num_sampled, num_rejected)
```

Even with `MBX_DEPTH_MODE=off`, `_mbx_depth.observe(...)` forced a GPU-to-CPU sync every round. `W5_NO_DEPTH_OBSERVE=1` plus `MBX_DEPTH_SYNCFREE=1` removes it, so the `FULL_AND_PIECEWISE` CUDA graphs stay fed.

### Fix 3: `w5-02-split128` (Humming for decode, DeepGEMM for prefill)

`split128.diff` registers `w4a_dense_split128` on all 160 block-FP8 dense layers:

- **`M <= 128`** (decode and draft verify) goes to `HummingFP8ScaledMMLinearKernel`, which skips the DeepGEMM launch overhead on small batches.
- **`M > 128`** (prefill chunks up to 32K) stays on `DeepGemmFp8BlockScaledMMKernel`.

**The rest of the setup:** Marlin W4A16 experts (`VLLM_MARLIN_USE_ATOMIC_ADD=0`), FP8 target and indexer KV (2,647,966 tokens at `0.75` utilization and 262K max length), BF16 Mamba SSM state, Engram kept in unified RAM, `taskset -c 5-9,15-19` on the fast Cortex-X925 cores, `VLLM_USE_RUST_FRONTEND=1`, `--disable-flashinfer-autotune`.

## 3. Numbers (`@official/spark-arena-v2`)

Clean single GB10, `sparkrun 0.4.2`, `llama-benchy 0.4.0`, 104/104 tests, mean +/- std of 3 runs, zero errors. Reproduce: `sparkrun benchmark ./qwen4-35b-a3b.yaml --skip-run --solo --arena`.

| Test (tok/s) | This recipe | Prev #1 (`szymon`, SGLang) | Prev best 100K (`janos`, vLLM MTP-3) |
|---|---:|---:|---:|
| `tg128` d=0, c1 | **100.2 +/- 10.2** (`1.62x`) | 61.9 | 42.6 |
| `tg128` d=0, c2 | **148.2 +/- 10.4** (`1.52x`) | 97.5 | 74.7 |
| `tg128` d=0, c5 | **216.2 +/- 22.1** (`1.90x`) | 113.8 | 110.7 |
| `tg128` d=0, c10 | **284.2 +/- 45.3** (`1.98x`) | 143.2 | 113.0 |
| `tg128` d=8192, c10 | **334.5 +/- 14.0** | 46.8 | 92.7 |
| `tg128` @ 100K, c1 | **85.0 +/- 11.3** (`2.19x`) | stops at 32K | 38.8 |
| `tg128` @ 100K, c10 | **196.7 +/- 4.2** (`2.28x`) | not run | 86.1 |
| `pp2048` d=0 (c1 / c10) | **5,842 / 6,649** | 3,511 / 4,162 | 5,147 / 2,221 |
| `ctx_pp` @ 100K (c1 / c10) | **6,441 / 6,150** | not run | 5,269 / 4,910 |

Draft acceptance changes with the prompt, so the spread is real: `receipts/benchmark.csv` includes `65K c1` at 105.4 +/- 24.3.

**Quality vs official BF16** (4,133 positions across code, tool JSON, reasoning and prose, 3 live runs, `receipts/kld.json`): mean KLD **0.0247 nats/token**, **95.75%** top-1 agreement, **1.0001** PPL ratio, official Qwen4 sampling (`T=1.0, top_p=0.95, top_k=20`).

## 4. Two Things That Will Bite You

1. **The `pp2048` sawtooth is block-tail re-prefill, not throttling.** `--block-size 2176` leaves a partial prefix tail at several benchmark depths (`4096 mod 2176 = 1920`, also 16K, 32K and 100K), dropping `pp2048` to about 3.4-3.8K there. Depths with smaller partial tails (8K, 65K) stay at 4.3-5.8K, and full `ctx_pp` holds 6,150-6,649 tok/s up to 100K.
2. **Clear the `ENTRYPOINT` for `sparkrun`, and cache `gpt2`.** The `myllmbox` image sets `ENTRYPOINT ["vllm", "serve"]`, which breaks `sparkrun` shell hooks until you clear it (`executor_config: {entrypoint: ""}` in the YAML, or `-o entrypoint=`). For `--offline`, cache `gpt2/tokenizer.json` (1.4 MB) first, because `llama-benchy` falls back to `gpt2` when `trust_remote_code=False`.

## 5. What Comes Next

The blue bar ([`sub1796609670356`](https://spark-arena.com/benchmark/sub1796609670356), 108.7 tok/s) is my custom heavy recipe, still in progress and not ready to release yet. When it is polished I may release it with a guide too, and I see room for another 5-15% faster serving.

Next up: Qwen4-27B on DGX Spark when it is released, and standardizing on Spark Arena so Spark benchmarks stay reproducible and apples-to-apples.
