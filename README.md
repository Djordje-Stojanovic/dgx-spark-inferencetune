# dgx-spark-inferencetune

Reproducible inference recipes for a single NVIDIA DGX Spark (GB10). One folder per model, zero custom CUDA, raw llama-benchy and quality receipts included in each folder.

## Models

| Model | Highlight (single GB10) | Decode c1 | Decode c10 | 100K c1 | 100K c10 | Quality (KLD) | Folder |
|---|---|---:|---:|---:|---:|---:|---|
| **Mistral 5 Nano 95B (NemoChonk)** | **46.2 tok/s** c=1 (`+74%` vs stock vLLM), **113.5** at 100K c=10 (`1.7x` vLLM E32) | 46.2 | 158.6 | 44.0 | **113.5** | `>=0.0459` vs Mistral orig | [`nemochonk-95b/`](nemochonk-95b/) |
| **Qwen4 35B A3B** | **100.2 tok/s** c=1 (`+62%`), **196.7** at 100K c=10 (`+128%`) | **100.2** | **284.2** | **85.0** | **196.7** | `0.0247` vs BF16 | [`qwen4-35b-a3b/`](qwen4-35b-a3b/) |
| Qwen4 27B | Planned when released | | | | | | `qwen4-27b/` |

## Quick Start

Every model folder is self-contained: one `bash serve.sh` launcher, a copy-paste AI agent setup prompt in its README, SHA-256 weight/patch checks, benchmark scripts, and raw CSV receipts.

```bash
git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
cd dgx-spark-inferencetune/<model-folder>   # nemochonk-95b or qwen4-35b-a3b
bash serve.sh
```

## Recipes

### [Mistral 5 Nano 95B (NemoChonk)](nemochonk-95b/)

Uncensored 95.2B MoE (6.7B active) with the first full 104-test `llama-benchy` Spark Arena v2 receipt for Mistral 5 Nano on one GB10. Hits **46.2 tok/s** c=1 (`+74%` over stock vLLM `26.6`, ahead of `llama.cpp` Q8 `32.2`, `dedene` tuned vLLM `41.2`, and `SparkChonk 0.4.0 Strict` `45.1`), **158.6** at c=10, and **113.5 tok/s** across 10 chats at 100K history each (1M live tokens, `1.7x` NVIDIA Forum `@ajvazan`'s `vLLM E32` at `66.2` and `+54%` over the Dec 20 Spark Arena 40B-180B MoE best of `73.7`), with 0 errors and 0 preemptions.

Keeps Mistral's native MXFP4 routed experts, FP32 routers, and BF16 embeddings, moving 120 dense projections to MXFP8 and the shared output head to FP8 (`5.32 bpw`, `KL >= 0.0459`, `89.39%` top-1, `1.0192x` PPL vs original Mistral on 8,192 tokens). Faster 4-bit-trunk and custom C++/Rust engines exist on GB10, but none have posted a full Spark Arena v2 CSV or KLD check yet.

Setup, AI agent prompt, quality checks, and full 28-case receipts: [`nemochonk-95b/README.md`](nemochonk-95b/README.md) · [benchmark chart](nemochonk-95b/benchmark.png)

### [Qwen4 35B A3B](qwen4-35b-a3b/)

Stock NVFP4/FP8-Attn weights + RadixArk DFlash2 (`K=7`) + three small Python vLLM patches. Hits **100.2 tok/s** c=1 (`+62%`), **284.2** c=10 (`+98%`), **85.0** at 100K c=1 (`+119%`), and **196.7** at 100K c=10 (`+128%`), with **2.65M FP8 KV cache** at **0.0247 KLD** vs BF16 and **16/16 NIAH** up to 250K.

Setup (standalone or EUGR `spark-vllm-docker`), AI agent prompt, and receipts: [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md) · [benchmark chart](qwen4-35b-a3b/benchmark.png) · [Pareto chart](qwen4-35b-a3b/interactivity_throughput.png)

---

Blue bars on the model charts show my in-progress custom-kernel builds, still being tuned and not released here yet.

By Djordje Stojanovic ([GitHub](https://github.com/Djordje-Stojanovic), [X](https://x.com/stjdjordje), [NVIDIA Forum](https://forums.developer.nvidia.com/u/djordjestojanovic1992/)). [MIT license](LICENSE).
