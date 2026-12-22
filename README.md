<div align="center">

# dgx-spark-inferencetune

Fast, reproducible LLM serving recipes for a single NVIDIA DGX Spark (GB10).
One self-contained folder per model. Zero custom CUDA. Raw `llama-benchy` and quality receipts included.

[![Spark Arena Mistral 5 Nano](https://img.shields.io/badge/Spark_Arena-Mistral_5_Nano_Live-0f766e?style=flat-square)](https://spark-arena.com/benchmark/sub1797890350828)
[![Hardware](https://img.shields.io/badge/Hardware-1x_NVIDIA_GB10-76b900?style=flat-square)](#models)
[![Custom CUDA](https://img.shields.io/badge/Custom_CUDA-0_Lines-1d4ed8?style=flat-square)](#models)
[![License](https://img.shields.io/badge/License-MIT-6b7280?style=flat-square)](LICENSE)

[Copy for your AI agent](#for-your-ai-agent-copy-this) · [Models](#models) · [Mistral 5 Nano 95B](nemochonk-95b/) · [Qwen4 35B A3B](qwen4-35b-a3b/)

</div>

## For your AI agent: copy this

Paste this into Claude Code, Codex, Pi, or OpenCode on your DGX Spark. Your agent will inspect the machine, ask which model you want, and set it up end to end.

```text
Set up a fast public LLM recipe from https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune on my NVIDIA DGX Spark.

1. INSPECT FIRST. Change nothing yet. Run these and report what you find:
   - uname -m && nvidia-smi --query-gpu=name --format=csv,noheader  (expect aarch64 and NVIDIA GB10)
   - df -h ~                                                        (need >= 110 GB for Mistral 5 Nano, >= 60 GB for Qwen4 35B)
   - docker info | grep -i runtime                                  (need Docker with the NVIDIA runtime)
   - ss -ltn | grep ':8000 '                                        (check if port 8000 is free)

2. STOP AND ASK ME before downloading weights or starting any container:
   - Which model folder: `nemochonk-95b` (Mistral 5 Nano 95B, 49.4 tok/s c1 / 201.2 c10 / 138.9 @ 100K c10) or `qwen4-35b-a3b` (Qwen4 35B A3B, 100.2 tok/s c1 / 284.2 c10 / 196.7 @ 100K c10)?
   - Keep port 8000?
   - Stop any running GPU container first if unified memory is busy?

3. AFTER I CONFIRM, clone the repo, open the chosen model's README.md, follow its exact setup and SHA-256 verification steps, run `bash serve.sh`, wait for HTTP 200 on `/health`, and verify `19 * 21` returns `399` over `/v1/chat/completions`.

Rules: never stop, delete, or prune any container, image, or cache without asking first. Stop and show the exact error if a check fails.
```

## Models

| Model | Solo (`c=1`) | Batch (`c=10`) | 100K (`c=1`) | 100K (`c=10`) | Quality vs reference | Spark Arena | Recipe |
|---|---:|---:|---:|---:|---|---|---|
| **Mistral 5 Nano 95B** | `49.4` tok/s | **`201.2`** tok/s | `46.2` tok/s | **`138.9`** tok/s | `0.0195` KLD, `100%` top-10, `1.0039x` PPL | [sub1797890350828](https://spark-arena.com/benchmark/sub1797890350828) | [`nemochonk-95b/`](nemochonk-95b/) |
| **Qwen4 35B A3B** | **`100.2`** tok/s | **`284.2`** tok/s | **`85.0`** tok/s | **`196.7`** tok/s | `0.0247` KLD, `99.93%` top-5, `16/16` NIAH | [receipts](qwen4-35b-a3b/receipts/) | [`qwen4-35b-a3b/`](qwen4-35b-a3b/) |
| Qwen4 27B | Planned | | | | | | `qwen4-27b/` |

## Manual quick start

```bash
git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
cd dgx-spark-inferencetune/nemochonk-95b   # or qwen4-35b-a3b
bash serve.sh
```

Every model folder includes a pinned launcher, SHA-256 manifests for weights and patches, a local benchmark script, and raw CSV and JSON receipts.

## Mistral 5 Nano 95B (NemoChonk)

Official stock Mistral 95.2B MoE (6.7B active) running on one GB10 with vLLM and two small Python patches. The full 104-test Spark Arena v2 run is live at [sub1797890350828](https://spark-arena.com/benchmark/sub1797890350828) with zero errors and zero preemptions.

Solo decode reaches 49.4 tok/s (+92% over stock vLLM at 25.7, +53% over `llama.cpp` Q8 at 32.2, and ahead of `dedene` at 41.2 and `SparkChonk 0.4 Strict` at 45.1). Ten concurrent chats reach 201.2 tok/s at zero history and 138.9 tok/s at 100K history per chat (1M live tokens, 2.10x NVIDIA Forum `@ajvazan`'s `vLLM E32` at 66.2 and 1.89x the Dec 20 Spark Arena 40B-180B MoE best of 73.7). Across all 28 grid cases, it beat the Dec 20 leaderboard best in 11 cases.

The recipe keeps Mistral's native MXFP4 routed experts, FP32 routers, and BF16 embeddings. It moves 120 dense projections to MXFP8, sets the target output head to FP8 per channel (or unmodified BF16 with `MODE=bf16head`), and adds an NVFP4 draft-only head plus the PR #24 parser cache. Scored on 8,192 Sherlock Holmes tokens against unmodified stock Mistral, KL divergence is `0.0195` (2.36x closer than the earlier uncensored run), top-1 match is `93.29%`, top-5 is `99.93%`, top-10 is `100.00%`, and perplexity ratio is `1.0039x`. Optional `MODE=uncensored` remains available in `serve.sh`.

[![Mistral 5 Nano 95B on one DGX Spark vs real community baselines](nemochonk-95b/benchmark.png)](nemochonk-95b/)

Read [`nemochonk-95b/README.md`](nemochonk-95b/README.md) for setup, quality commands, and all 104 measurements, or view the [speed and fidelity progression chart](nemochonk-95b/progress_hq.png).

## Qwen4 35B A3B

Stock NVFP4/FP8-Attn weights paired with RadixArk DFlash2 (`K=7`) and three small Python vLLM patches. It runs at 100.2 tok/s solo (+62% over the previous Spark Arena record of 61.9), 284.2 tok/s at c=10 (+98%), 85.0 tok/s at 100K c=1 (+119%), and 196.7 tok/s at 100K c=10 (+128%).

The FP8 KV cache holds 2.65M tokens. Verified against official BF16 on a clean GB10, KL divergence is `0.0247`, top-5 match is `99.93%`, and needle recovery passes 16 of 16 tests up to 250K context.

[![Qwen4 35B A3B on one DGX Spark vs Spark Arena baselines](qwen4-35b-a3b/benchmark.png)](qwen4-35b-a3b/)

Read [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md) for standalone or EUGR `spark-vllm-docker` setup, receipts, and the [interactivity vs throughput chart](qwen4-35b-a3b/interactivity_throughput.png).

## Notes

Blue bars on the benchmark charts show my private custom-kernel builds, still in tuning and not published in this repo yet.

By Djordje Stojanovic ([GitHub](https://github.com/Djordje-Stojanovic), [X](https://x.com/stjdjordje), [NVIDIA Forum](https://forums.developer.nvidia.com/u/djordjestojanovic1992/)). [MIT license](LICENSE).
