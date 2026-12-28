<div align="center">

# Mistral 5 Nano 95B on one NVIDIA DGX Spark

Official stock [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07) running on vLLM with public kernels and two small Python patches. Zero custom CUDA.

[![Spark Arena Live](https://img.shields.io/badge/Spark_Arena-sub1797890350828-0f766e?style=flat-square)](https://spark-arena.com/benchmark/sub1797890350828)
[![Solo Decode](https://img.shields.io/badge/Solo_c1-49.4_tok%2Fs-1d4ed8?style=flat-square)](#benchmark-results)
[![100K c10](https://img.shields.io/badge/100K_c10-138.9_tok%2Fs-1d4ed8?style=flat-square)](#benchmark-results)
[![Quality](https://img.shields.io/badge/KLD-0.0195_(100%25_top--10)-059669?style=flat-square)](#quality-checks)

[Copy for your AI agent](#for-your-ai-agent-copy-this) · [Manual setup](#manual-setup) · [Benchmark results](#benchmark-results) · [Precision and patches](#precision-and-patches) · [Quality checks](#quality-checks)

</div>

## For your AI agent: copy this

```text
Set up the public Mistral 5 Nano 95B (NemoChonk) official stock recipe on my NVIDIA DGX Spark.
Repo: https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune (folder nemochonk-95b/)

1. INSPECT FIRST. Change nothing yet. Run these and report what you find:
   - uname -m && nvidia-smi --query-gpu=name --format=csv,noheader  (expect aarch64 and NVIDIA GB10)
   - df -h ~                                                        (need >= 110 GB free)
   - docker info | grep -i runtime                                  (need Docker with the NVIDIA runtime)
   - command -v hf python3                                          (need Hugging Face CLI and Python 3.10+)
   - ss -ltn | grep ':8000 '                                        (port 8000 must be free)

2. STOP AND ASK ME. Do not download weights (63.29 GB) or build/start the container until I answer:
   - Port: keep default 8000?
   - Cache directory: keep default ~/.cache/nemochonk-gb10?
   - Mode: default `MODE=fast` (official stock, 49.4 c1 / 201.2 c10 / 138.9 @ 100K, KL 0.0195), `MODE=bf16head` (BF16 target head, KL 0.0181, 1.0009x PPL), or `MODE=uncensored` (OpenUncensored)?
   - Stop any other GPU inference container first if VRAM/unified memory is in use?

3. AFTER I CONFIRM, ship it end to end:
   - git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
   - cd dgx-spark-inferencetune/nemochonk-95b
   - Run `bash serve.sh` (or `MODE=bf16head bash serve.sh` / `MODE=uncensored bash serve.sh`). It builds the pinned GB10 image, downloads & SHA-256 verifies the 7 files in weights.sha256, applies the two pure-Python patches, and serves on 127.0.0.1:<PORT>.
   - Wait until `curl -fsS http://127.0.0.1:<PORT>/health` returns HTTP 200.
   - Verify: POST http://127.0.0.1:<PORT>/v1/chat/completions with model "nano", reasoning_effort "low", max_tokens 512, and "What is 19 times 21?". The answer must contain 399.
   - Offer to run `bash benchmark.sh short` (or full `bash benchmark.sh`) and compare with results/results.csv.

Rules: do not stop, remove or prune any container, image or cache already on the machine without asking.
If a check fails, stop and show me the exact error.
Done when /health returns 200 and the 19 * 21 check returns 399.
```

## Benchmark results

Live Spark Arena v2 submission ([sub1797890350828](https://spark-arena.com/benchmark/sub1797890350828)): 49.39 tok/s solo (+92% over stock vLLM), 201.18 tok/s across 10 chats, and 138.89 tok/s across 10 chats with 100,000 tokens of history each (1M live tokens). All 104 measurements finished with 0 errors and 0 preemptions.

Compared with published single-GB10 Mistral 5 Nano runs on GitHub and the NVIDIA Developer Forum, 49.39 tok/s solo (53.60 at d=4096) beats stock vLLM (25.69, +92%), `llama.cpp` Q8 (32.2, +53%, [jaylate/spark-experiments](https://github.com/jaylate/spark-experiments)), our base [dedene vLLM image](https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark) (41.2, +20%), and [SparkChonk 0.4.0 Strict](https://github.com/Enntity/sparkchonk) (45.1 code, 42.4 prose). At long context, 138.89 tok/s across 10 chats at 100K (three batches: 137.73, 137.99, 140.96) is 2.10x `@ajvazan`'s `vLLM E32` (66.2 at c=8 @ 128K in the [NVIDIA Forum 5-way test](https://forums.developer.nvidia.com/t/mistral-5-nano-and-flash-released/392680/26)) and ahead of `Tandem H2` (80.5 at c=8 @ 128K) and `Nosia 9.0` (89.5 at c=4 @ 128K). Generation rates exclude loading the initial 100K histories (196.6 seconds to first token on average; follow-up prompts took 9.9 seconds).

Those external community runs used custom harnesses rather than `llama-benchy` Spark Arena v2. Faster 4-bit-trunk or custom C++/Rust engines (`Basalt`, `SparkChonk 0.4.0 Spark`, `chonkengine-opt`, `SmallTide`, `Relay`) exist on GB10 without published Spark Arena v2 CSVs or KLD checks yet.

![Mistral 5 Nano 95B on one DGX Spark vs real community baselines](benchmark.png)

![Mistral 5 Nano 95B speed and fidelity progression on one DGX Spark](progress_hq.png)

Against the Dec 20 cross-model [Spark Arena 40B-180B MoE snapshot](results/comparison.csv) (recorded before Mistral 5 Nano was on the board), this build beat the highest matching mean in 11 of 28 cases. That includes +88.5% (1.89x) at 100K c=10 (138.89 vs 73.68 on [sub1797139619142](https://spark-arena.com/benchmark/sub1797139619142)), +63.7% at 65K c=10, +45.0% at 32K c=10, and 201.18 vs 195.45 at d=0 c=10. The blue bar on `benchmark.png` is my in-progress private custom-kernel build (52.5 c=1, 137.6 at 100K c=10). Every number in the table and receipt files comes from the public build or its stock reference.

| History per chat | 1 chat | 2 chats | 5 chats | 10 chats |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 49.39 | 78.90 | 145.95 | **201.18** |
| 4,096 | 53.60 | 78.14 | **145.69** | **196.66** |
| 8,192 | 46.73 | 76.35 | 140.96 | **183.48** |
| 16,384 | 45.70 | 80.42 | **142.58** | 174.43 |
| 32,768 | 48.87 | 70.62 | **138.71** | **156.75** |
| 65,535 | 43.95 | 76.58 | **131.48** | **133.94** |
| 100,000 | 46.16 | 69.85 | **129.56** | **138.89** |

Combined generation tok/s. Bold entries are above the Dec 20 snapshot's best matching mean.

## Manual setup

You need an ARM64 GB10 with its standard 20-core CPU topology, Docker with the NVIDIA runtime, Python 3.10+, the Hugging Face CLI (`hf`), and about 110 GB of free disk space for the image, weights, and caches. The scripts pin vLLM to the ten performance cores. Stop other GPU workloads first if they compete for unified memory.

```bash
git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
cd dgx-spark-inferencetune/nemochonk-95b
bash serve.sh
```

`serve.sh` builds the [pinned GB10 port](https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark/tree/8245b36188618aa11c3f30ad8553a2bff9423b27) of [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3), downloads and SHA-256 checks the seven files in `weights.sha256` (63.29 GB across four shards), mounts the two Python patches in `patches/`, and binds the API to `127.0.0.1:8000`. Set `PORT` to change the port or `CACHE_DIR` to move `~/.cache/nemochonk-gb10`. Press Ctrl+C to stop the container while keeping the cached weights. Every start, including a `MODE` switch, checks all 63 GB again. The four shards are hashed side by side, which took about 20 seconds on a GB10 with a cold file cache (43 seconds one after another).

| Mode | Command | What it runs | Speed (`c1` / `c10` / `100K c10`) | Sherlock KLD |
|---|---|---|---|---:|
| `fast` (default) | `bash serve.sh` | Stock Mistral, 120 MXFP8 dense, FP8 target head, NVFP4 draft-only head, PR #24 parser cache | `49.4` / `201.2` / `138.9` | `0.0195` |
| `bf16head` | `MODE=bf16head bash serve.sh` | Same as `fast`, keeping the target `lm_head` in unmodified BF16 | `47.1` / `201.7` / `135.7` | `0.0181` |
| `reference` | `MODE=reference bash serve.sh` | Stock Mistral at released precision with the same MTP schedule | `25.7` / `144.8` / `96.3` | `0.0000` |
| `uncensored` | `MODE=uncensored bash serve.sh` | [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/541ca7db5c66d9a4576f6f4afaf0ed1a1a5997c7) (`uncensored.sha256`) with `fast` flags | `46.2` / `158.6` / `113.5` | `0.0459` |

From a second terminal, wait for HTTP 200 on `/health` and send a quick prompt:

```bash
curl -f -i http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nano","messages":[{"role":"user","content":"What is 19 times 21?"}],"reasoning_effort":"low","max_tokens":512}'
```

The model has 95.2B total parameters and about 6.7B active per token. Every mode keeps Mistral's released MXFP4 routed experts, FP32 routers, BF16 embeddings, a 16 GiB KV cache (2.70M tokens), prefix caching, a 304,640-token context window, up to 65,536 generated tokens, and up to 10 concurrent sequences.

## Precision and patches

No custom CUDA is compiled or loaded. Two small reversible Python patches in [`patches/`](patches/) apply at container start:

1. [`patches/parser_apply.py`](patches/parser_apply.py) caches `StreamingParserEngine` drop-info per tokenizer with a bounded weakref LRU, hardened from [mistral/Mistral5-NemoChonk-Preview#24](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/24). It removes per-request regex compilation overhead with zero logit change.
2. [`patches/draft4_apply.py`](patches/draft4_apply.py) lets vLLM keep an NVFP4 copy of `lm_head` for the MTP drafter only (`draft_lm_head_quantization: "nvfp4"`) while target verification stays FP8 per channel (or BF16 in `MODE=bf16head`).

The [runtime logs](results/precision.txt) confirm every selected kernel:

| Component | Original Mistral | Public `MODE=fast` | Public `MODE=bf16head` |
| --- | --- | --- | --- |
| Routed expert weights, 28 layers | MXFP4 | MXFP4 | MXFP4 |
| Routers, 28 layers | FP32 | FP32 | FP32 |
| Token embeddings | BF16 | BF16 | BF16 |
| Linear attention and expert projections, 120 linears | BF16 | MXFP8 | MXFP8 |
| Other MXFP8 linears | 88 | 88 | 88 |
| Target output projection (`lm_head`) | BF16 | FP8 per channel | BF16 |
| MTP draft output projection (draft-only) | shared | NVFP4 (Humming) | NVFP4 (Humming) |

The four safetensors files average 5.32 bits per parameter on disk including scales and file overhead ([storage audit](results/original-storage.csv)). A [`sparkrun`](https://github.com/spark-arena/sparkrun)-compatible recipe is in [`nemochonk-95b.yaml`](nemochonk-95b.yaml).

### What we tested and reverted

We screened several 0-CUDA ideas on the same GB10 and cut everything that lost speed or quality:

| Experiment | Outcome | Measured result |
|---|---|---|
| 120 MXFP8 dense + FP8 target head + NVFP4 draft-only + PR #24 | Kept (`MODE=fast`) | `49.39` c1 / `201.18` c10 / `138.89` @ 100K (`KL 0.0195`) |
| Same with unmodified BF16 target head | Kept (`MODE=bf16head`) | `47.12` c1 / `201.73` c10 / `135.69` @ 100K (`KL 0.0181`, `1.0009x` PPL) |
| Adaptive MTP-3 (`[[1,2,3],[3,4,2],[5,10,1]]`) | Reverted | Dropped solo decode from `49.6` to `43.8` (`-11.7%`) |
| `VLLM_MISTRAL_GDN_VERIFY_GLUE=1` | Reverted | Dropped solo decode from `49.6` to `44.9` (`-9.5%`) |
| `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`K=7`) | Reverted | Passed `399` and tool calling via a 15-line hook, but averaged `1.59-1.74` accepted tokens (`33.19` c1 / `115.71` c10) |
| Alternative engines (`Relay`, `SmallTide`, `SparkChonk Strict`) | Not adopted | `Relay` is source-available and uses a 4-bit trunk; `SmallTide` is a closed binary needing `+46.3 GiB` `.stide` storage and 4 default lanes; `SparkChonk Strict` (`45.1` c1) is slower than `MODE=fast` |

## Quality checks

Both passes ran on the same GB10 against unmodified stock `MODE=reference` on identical token IDs. Switching the default from OpenUncensored (`KL 0.04592`) to official stock Mistral cut KL divergence by 2.36x and raised speed at every concurrency.

| Fixed text | Scored tokens | KL lower bound (nats/tok) | Top-1 | Top-5 | Top-10 | Perplexity ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Sherlock Holmes](results/book.json) | 8,192 | **0.01946** | **93.29%** | **99.93%** | **100.00%** | **1.0039x** |
| [Eight short passages](results/mixed.json) | 286 | **0.01152** | **88.81%** | **100.00%** | **100.00%** | **0.9984x** |

Across 8,192 tokens of Sherlock Holmes, perplexity moved by +0.39% (`1.0039x`, down from +1.92%), `99.93%` of reference top-1 tokens landed in the top 5 (`8,186/8,192`), and `100.00%` landed in the top 10 (`8,192/8,192`). For an unmodified BF16 target head (`KL 0.01811`, `1.0009x` PPL), run `MODE=bf16head bash serve.sh`.

To reproduce on your Spark, start `MODE=reference bash serve.sh`, capture the reference logits, stop it, start `bash serve.sh`, and score:

```bash
python3 quality.py reference.json --capture
python3 quality.py reference.json
```

For the 8,192-token Sherlock Holmes check, download the pinned text once and add `--book holmes.txt` to both commands:

```bash
python3 - <<'PY'
from pathlib import Path
from urllib.request import urlopen
raw = urlopen("https://www.gutenberg.org/files/1661/1661-0.txt", timeout=60).read()
with Path("holmes.txt").open("xb") as f:
    f.write(raw[raw.index(b"*** START OF THE PROJECT GUTENBERG EBOOK"):])
PY
```

## Run the benchmark

Install Git and `uv` on the host. With the server running, run `bash benchmark.sh short` for depth zero (`c=1,2,5,10`) or `bash benchmark.sh` for all 28 combinations (104 measurements) in the Spark Arena v2 schedule. The script runs [llama-benchy](https://github.com/eugr/llama-benchy/tree/e9be344578cec17745066b220798b80a0d2686d3) with three runs per case, 2,048 prompt tokens, 128 output tokens, prefix caching, and local Tekken tokenizer SHA-256 verification.

## Receipts and environment

[Live Spark Arena submission](https://spark-arena.com/benchmark/sub1797890350828) · [Generation comparisons](results/comparison.csv) · [All 104 measurements](results/results.csv) · [Timing](results/timing.csv) · [Per-case JSON reports](results/) · [Tokenizer and schedule hashes](results/runtime.json)

The 21 December 2026 run used one NVIDIA GB10 (driver `615.71.09`, CUDA `13.2`, PyTorch `2.14.0+cu132`, vLLM `0.35.0rc1.dev1031+g5443de9e9`) inside the pinned vLLM nightly container (`5443de9e`) with Mistral's fork (`16916ca8`), `mistral-common 2.0.0rc1`, the `dedene` GB10 patch (`8245b361`), and the two Python patches in `patches/`. All seven checkpoint files passed `weights.sha256`, 6,310 token IDs matched between server and local tokenizer, smoke checks passed (`19 * 21 = 399` and OpenAI `get_weather` tool call), and all 104 rows completed with 0 errors and 0 preemptions in 5,081 seconds.
