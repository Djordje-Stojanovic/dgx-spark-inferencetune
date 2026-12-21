# Mistral 5 Nano on a single DGX Spark

Run [OpenUncensored's NemoChonk 95B-A7B](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/541ca7db5c66d9a4576f6f4afaf0ed1a1a5997c7) with vLLM and public kernels. This standalone recipe targets concurrent chats with long histories. It uses no custom CUDA code from this repository.

**First full 104-test `llama-benchy` Spark Arena v2 receipt for Mistral 5 Nano 95B on one GB10: 46.15 tok/s solo (`+74%` over stock vLLM), 158.60 tok/s at c=10, and 113.50 tok/s across ten chats at 100,000 tokens of history each (1M live tokens).**

Against published single-GB10 Mistral 5 Nano runs on GitHub and the NVIDIA Developer Forum:
- **Single-user decode (c=1, 8-bit / strict precision):** `46.15` tok/s beats stock vLLM (`26.6`, `+74%`), `llama.cpp` Q8 (`32.2`, `+43%`, [jaylate/spark-experiments](https://github.com/jaylate/spark-experiments)), our base [dedene vLLM image](https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark) (`41.2`), and [SparkChonk 0.4.0 Strict](https://github.com/Enntity/sparkchonk) (`45.1` code / `42.4` prose).
- **Long-context concurrency (32K-128K):** `113.50` tok/s at `c=10 @ 100K` (batches: `112.45`, `107.56`, `120.50`) is `1.7x` `@ajvazan`'s `vLLM E32` (`66.2` at `c8 @ 128K`, [NVIDIA Forum 5-way test](https://forums.developer.nvidia.com/t/mistral-5-nano-and-flash-released/392680/26)) and ahead of `Tandem H2` (`80.5` at `c8 @ 128K`) and `Nosia 9.0` (`89.5` at `c4 @ 128K`). Generation excludes loading the 100K histories (about 198 seconds to first token on average; follow-up prompts took 10.9 seconds).

External community runs used custom harnesses rather than `llama-benchy` Spark Arena v2, and faster custom C++/Rust or 4-bit-trunk engines (`Basalt`, `SparkChonk 0.4.0 Spark`, `chonkengine-opt`, `SmallTide`, `Relay`) exist on GB10 without published Spark Arena v2 CSVs or KLD numbers yet.

![Mistral 5 Nano 95B on one DGX Spark vs real community baselines](benchmark.png)

In the separate cross-model [Spark Arena 40B-180B MoE snapshot](results/comparison.csv) from 20 December 2026 (where Mistral 5 Nano had no entry yet), this public build beat the highest matching mean in **6 of 28 cases**, including `+54%` at `100K c=10` (`113.50` vs `73.68` on [sub1797139619142](https://spark-arena.com/benchmark/sub1797139619142)). The public build omits the private LA-95 custom kernels (shown as the blue bar on the chart: `52.5` c=1, `203.1` c=10, `137.6` at `100K c=10`, still being tuned). Every table entry and receipt file here comes from the public build or its stated reference.

| History per chat | 1 chat | 2 chats | 5 chats | 10 chats |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 46.15 | 69.25 | 137.71 | 158.60 |
| 4,096 | 43.30 | 70.21 | 127.52 | 151.66 |
| 8,192 | 40.04 | 70.96 | 126.92 | 130.42 |
| 16,384 | 39.56 | 70.71 | 122.67 | 156.63 |
| 32,768 | 43.18 | 67.04 | **118.28** | **128.99** |
| 65,535 | 42.57 | 65.80 | **125.96** | **119.67** |
| 100,000 | 43.99 | 66.61 | **114.73** | **113.50** |

Combined generation tokens/s. Bold means above the snapshot’s best matching mean. Small differences can reverse on a repeat.

## For Your AI Agent: Copy This

```text
Set up the public Mistral 5 Nano 95B (NemoChonk) recipe on my NVIDIA DGX Spark.
Repo: https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune (folder nemochonk-95b/)

1. INSPECT FIRST. Change nothing yet. Run these and report what you find:
   - uname -m && nvidia-smi --query-gpu=name --format=csv,noheader  (expect aarch64 and NVIDIA GB10)
   - df -h ~                                                        (need >= 110 GB free; +64 GB if running quality.py)
   - docker info | grep -i runtime                                  (need Docker with the NVIDIA runtime)
   - command -v hf python3                                          (need Hugging Face CLI and Python 3.10+)
   - ss -ltn | grep ':8000 '                                        (port 8000 must be free)

2. STOP AND ASK ME. Do not download weights (63.29 GB) or build/start the container until I answer:
   - Port: keep default 8000?
   - Cache directory: keep default ~/.cache/nemochonk-gb10?
   - Stop any other GPU inference container first if VRAM/unified memory is in use?

3. AFTER I CONFIRM, ship it end to end:
   - git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
   - cd dgx-spark-inferencetune/nemochonk-95b
   - Run `bash serve.sh` (builds the pinned GB10 image, downloads & SHA-256 verifies the 7 files in weights.sha256, serves on 127.0.0.1:<PORT>).
   - Wait until `curl -fsS http://127.0.0.1:<PORT>/health` returns HTTP 200.
   - Verify: POST http://127.0.0.1:<PORT>/v1/chat/completions with model "nano", reasoning_effort "low", max_tokens 512, and "What is 19 times 21?". The answer must contain 399.
   - Offer to run `bash benchmark.sh short` (or full `bash benchmark.sh`) and compare with results/results.csv.

Rules: do not stop, remove or prune any container, image or cache already on the machine without asking.
If a check fails, stop and show me the exact error.
Done when /health returns 200 and the 19 * 21 check returns 399.
```

## Run

Use an ARM64 GB10 with its standard 20-core topology, Docker with NVIDIA GPU support, Python 3.10+, the Hugging Face CLI (`hf`) and about 110 GB free for the image, weights and caches. Allow another 64 GB to keep both checkpoints for the quality test. The scripts use the ten performance cores on a stock Spark. Stop other inference workloads first if they compete for unified memory.

```bash
git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
cd dgx-spark-inferencetune/nemochonk-95b
bash serve.sh
```

The foreground launcher builds the [pinned GB10 port](https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark/tree/8245b36188618aa11c3f30ad8553a2bff9423b27) of [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3). It downloads the seven files in `weights.sha256` (or `original.sha256` for the reference), verifies them and binds the API to localhost. The four weight shards total 63.29 GB. Set `PORT` to change the host port or `CACHE_DIR` to change the default cache at `~/.cache/nemochonk-gb10`. Ctrl+C stops the foreground container and leaves the weights in place.

From a second terminal, wait for the health endpoint to return HTTP 200, then try a request.

```bash
curl -f -i http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nano","messages":[{"role":"user","content":"What is 19 times 21?"}],"reasoning_effort":"low","max_tokens":512}'
```

The model has 95.2B total parameters and about 6.7B active per token. Both modes retain the released MXFP4 experts, a 16 GiB KV cache budget, prefix caching, a 304,640-token context and up to 65,536 new tokens within that window. The server admits up to ten concurrent sequences. Available KV space limits how many long conversations fit at once.

Fast mode uses MXFP8 for linear attention and the projections around routed experts. The target and drafter share an FP8 vocabulary projection. MTP proposes two tokens for one to four scheduled requests and one for five to ten. Reference mode loads [Mistral’s original checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07) at its released precision and keeps the same MTP schedule. Mistral released the routed experts in MXFP4. This reference is mixed precision.

## What changed in precision?

The [runtime logs](results/precision.txt) identify the kernels vLLM selected. Counts below cover the target model. The log lists the MTP layer separately.

| Component | Original Mistral | Public build |
| --- | --- | --- |
| Routed expert weights, 28 layers | MXFP4 | MXFP4 |
| Routers, 28 layers | FP32 | FP32 |
| Token embeddings | BF16 | BF16 |
| Linear attention and expert projections, 120 linears | BF16 | MXFP8 |
| Other MXFP8 linears | 88 | 88 |
| Output projection | BF16 | FP8 per channel |

The four safetensors files average **5.32 bits per parameter** including scales and file overhead, using Mistral’s rounded 95.2B count. This describes storage on disk. To inspect the two checkpoint layouts, compare [original](results/original-storage.csv) and [public](results/public-storage.csv) or run `python3 audit.py /path/to/checkpoint` on each directory containing the shards. Matching storage types do not imply matching weights.

## Check quality

Both passes ran on the same GB10. The reference is Mistral’s published mixed-precision model with no extra weight conversion. We did not have an all-BF16 original.

| Fixed text | Scored tokens | KL lower bound (nats/token) | Top-1 match | Perplexity ratio |
| --- | ---: | ---: | ---: | ---: |
| [Sherlock Holmes](results/book.json) | 8,192 | 0.04592 | 89.39% | 1.0192× |
| [Eight short passages](results/mixed.json) | 286 | 0.02830 | 86.01% | 1.0658× |

Perplexity rose 1.92% on the book and 6.58% on the smaller sample. These tests measure prediction drift on fixed text. They don’t establish how often the model solves a coding task.

Start with `MODE=reference bash serve.sh`. With that server ready, run the first command below from this folder in another terminal. Stop the reference server, launch `bash serve.sh`, then run the second command.

```bash
python3 quality.py reference.json --capture
python3 quality.py reference.json
```

The commands above use eight short passages. To reproduce the longer test, prepare the fixed text once and append `--book holmes.txt` to both quality commands. Use a separate reference file for each test.

```bash
python3 - <<'PY'
from pathlib import Path
from urllib.request import urlopen
raw = urlopen("https://www.gutenberg.org/files/1661/1661-0.txt", timeout=60).read()
with Path("holmes.txt").open("xb") as f:
    f.write(raw[raw.index(b"*** START OF THE PROJECT GUTENBERG EBOOK"):])
PY
```

The long test checks the book digest, then takes 16 passages of 513 tokens each. The first token in each passage supplies context, leaving 8,192 scored positions. The script compares identical token IDs. It reports mean KL divergence in nats per position as a lower bound using the shared top-20 tokens and one bucket for the remaining probability. Top-1 agreement compares the most likely token at each position. The perplexity ratio is fast divided by reference. This measures the combined effect of the OpenUncensored edit, the online precision changes and runtime variation. It cannot isolate any one change, establish task equivalence or validate speculative decoding.

## Benchmark

Install Git and uv on the host. With the fast server running, use `bash benchmark.sh short` for zero history or `bash benchmark.sh` for all 28 combinations in the Spark Arena v2 grid. The full run can take hours. The script runs [llama-benchy](https://github.com/eugr/llama-benchy/tree/e9be344578cec17745066b220798b80a0d2686d3) in the Spark Arena v2 schedule order with three measured batches, 2,048 new prompt tokens, 128 requested output tokens and prefix caching. It converts the checkpoint's Tekken tokenizer locally. It writes a new directory containing a CSV and per-case JSON reports, with no automatic upload. At concurrency above one, `tg128` measures combined generation speed. The `ctx_*` rows measure the separate history load.


## How to read the results

[Generation comparisons](results/comparison.csv) · [All 104 measurements](results/results.csv) · [Timing](results/timing.csv) · [Per-case reports](results/) · [Tokenizer and schedule hashes](results/runtime.json)

The 21 December 2026 run used one rented NVIDIA GB10 with driver 580.178.04. It ran the published `engine.sh` inside the provider’s vLLM nightly container at commit `5443de9e`, with the pinned Mistral fork, mistral-common 2.0.0rc1 and the GB10 patch installed in place. The outer Docker launcher was checked separately with mocked commands. We verified all checkpoint files against their SHA-256 manifests and matched 6,310 token IDs between the server and the local tokenizer.

The comparison uses the [Spark Arena snapshot](https://spark-arena.com/leaderboard) from 20 December 2026, 08:00 UTC. Each row uses the highest matching TG128 mean from a single-node MoE with 40B to under 180B total parameters. We used Arena metadata and model names for older entries, counted Qwen3-Coder-Next as 80B and excluded entries of uncertain size or architecture. The leading model can change with history length and concurrency. The comparison CSV links each source. This independent run has no official Arena rank.

TTFT includes the wait for the first generated token. At nonzero depth, look at both the initial history load and the follow-up prompt. The case duration repeats for both rows in `timing.csv`. Count it once. Each JSON report includes the three measured batches. The first case also ran warmup and coherence checks.
