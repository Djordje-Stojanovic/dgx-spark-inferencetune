# Mistral 5 Nano 95B on a single DGX Spark

Run Mistral's official stock [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07) with vLLM, public kernels, and two small reversible Python patches. This standalone recipe targets concurrent chats with long histories and strict fidelity. It uses **zero custom CUDA** from this repository.

**Live Spark Arena v2 submission ([sub1797890350828](https://spark-arena.com/benchmark/sub1797890350828)): 49.39 tok/s solo (`+92%` vs stock vLLM), 201.18 tok/s at c=10, and 138.89 tok/s across ten chats at 100,000 tokens of history each (1M live tokens) with 0 errors, 0 preemptions, `0.0195` KLD, `99.93%` top-5, `100.00%` top-10, and `1.0039x` PPL.**

Against published single-GB10 Mistral 5 Nano runs on GitHub and the NVIDIA Developer Forum:
- **Single-user decode (c=1, 8-bit / strict precision):** `49.39` tok/s (`53.60` at d=4096) beats stock vLLM (`25.69`, `+92%`), `llama.cpp` Q8 (`32.2`, `+53%`, [jaylate/spark-experiments](https://github.com/jaylate/spark-experiments)), our base [dedene vLLM image](https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark) (`41.2`, `+20%`), and [SparkChonk 0.4.0 Strict](https://github.com/Enntity/sparkchonk) (`45.1` code / `42.4` prose).
- **Long-context concurrency (32K-128K):** `138.89` tok/s at `c=10 @ 100K` (batches: `137.73`, `137.99`, `140.96`) is `2.10x` `@ajvazan`'s `vLLM E32` (`66.2` at `c8 @ 128K`, [NVIDIA Forum 5-way test](https://forums.developer.nvidia.com/t/mistral-5-nano-and-flash-released/392680/26)) and ahead of `Tandem H2` (`80.5` at `c8 @ 128K`) and `Nosia 9.0` (`89.5` at `c4 @ 128K`). Generation excludes loading the 100K histories (196.6 seconds to first token on average; follow-up prompts took 9.9 seconds).

External community runs used custom harnesses rather than `llama-benchy` Spark Arena v2, and faster 4-bit-trunk or custom C++/Rust engines (`Basalt`, `SparkChonk 0.4.0 Spark`, `chonkengine-opt`, `SmallTide`, `Relay`) exist on GB10 without published Spark Arena v2 CSVs or KLD numbers yet.

![Mistral 5 Nano 95B on one DGX Spark vs real community baselines](benchmark.png)

![Mistral 5 Nano 95B speed and fidelity progression on one DGX Spark](progress_hq.png)

In the separate cross-model [Spark Arena 40B-180B MoE snapshot](results/comparison.csv) from 20 December 2026 (before Mistral 5 Nano appeared on the board), this public stock build beat the highest matching mean in **11 of 28 cases**, including `+88.5%` (`1.89x`) at `100K c=10` (`138.89` vs `73.68` on [sub1797139619142](https://spark-arena.com/benchmark/sub1797139619142)), `+63.7%` at `65K c=10`, `+45.0%` at `32K c=10`, and `201.18` vs `195.45` at `d=0 c=10`. The blue bar on `benchmark.png` shows an in-progress private custom-kernel build (`52.5` c=1, `137.6` at `100K c=10`). Every table entry and receipt file here comes from the public build or its stated stock reference.

| History per chat | 1 chat | 2 chats | 5 chats | 10 chats |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 49.39 | 78.90 | 145.95 | **201.18** |
| 4,096 | 53.60 | 78.14 | **145.69** | **196.66** |
| 8,192 | 46.73 | 76.35 | 140.96 | **183.48** |
| 16,384 | 45.70 | 80.42 | **142.58** | 174.43 |
| 32,768 | 48.87 | 70.62 | **138.71** | **156.75** |
| 65,535 | 43.95 | 76.58 | **131.48** | **133.94** |
| 100,000 | 46.16 | 69.85 | **129.56** | **138.89** |

Combined generation tokens/s. Bold means above the 20 December 2026 snapshot's best matching mean. Live submission: [sub1797890350828](https://spark-arena.com/benchmark/sub1797890350828).

## For Your AI Agent: Copy This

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

## Run

Use an ARM64 GB10 with its standard 20-core topology, Docker with NVIDIA GPU support, Python 3.10+, the Hugging Face CLI (`hf`), and about 110 GB free for the image, weights, and caches. The scripts use the ten performance cores on a stock Spark. Stop other inference workloads first if they compete for unified memory.

```bash
git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
cd dgx-spark-inferencetune/nemochonk-95b
bash serve.sh
```

The foreground launcher builds the [pinned GB10 port](https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark/tree/8245b36188618aa11c3f30ad8553a2bff9423b27) of [Mistral's vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3), verifies the seven files in `weights.sha256` (official stock Mistral, 63.29 GB across four shards), mounts the two pure-Python patches in `patches/`, and binds the API to localhost. Set `PORT` to change the host port or `CACHE_DIR` to change `~/.cache/nemochonk-gb10`. Ctrl+C stops the container and keeps the weights.

Available modes:
- `MODE=fast` (default): official stock Mistral, 120 MXFP8 dense projections, FP8 per-channel target `lm_head`, NVFP4 draft-only `lm_head` (zero target drift), PR #24 parser cache (`49.4` c1 / `201.2` c10 / `138.9` @ 100K, `KL 0.0195`).
- `MODE=bf16head`: official stock Mistral, 120 MXFP8 dense projections, **unmodified BF16 target `lm_head`**, NVFP4 draft-only `lm_head` (`47.1` c1 / `201.7` c10 / `135.7` @ 100K, `KL 0.0181`, `1.0009x` PPL).
- `MODE=reference`: official stock Mistral at unmodified released precision and the same MTP schedule (`25.7` c1 / `144.8` c10 / `96.3` @ 100K).
- `MODE=uncensored`: optional [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/541ca7db5c66d9a4576f6f4afaf0ed1a1a5997c7) checkpoint (`uncensored.sha256`) with the same `MODE=fast` flags.

From a second terminal, wait for `/health` to return HTTP 200, then test:

```bash
curl -f -i http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nano","messages":[{"role":"user","content":"What is 19 times 21?"}],"reasoning_effort":"low","max_tokens":512}'
```

The model has 95.2B total parameters and about 6.7B active per token. All modes retain the released MXFP4 experts, FP32 routers, BF16 embeddings, a 16 GiB KV cache budget (2.70M tokens), prefix caching, a 304,640-token context, and up to 65,536 new tokens within that window. The server admits up to ten concurrent sequences.

## What changed in precision and patches?

No custom CUDA is compiled or loaded. Two pinned, reversible pure-Python overlays in [`patches/`](patches/) run at container boot:
1. [`patches/parser_apply.py`](patches/parser_apply.py): hardened version of [mistral/Mistral5-NemoChonk-Preview#24](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/24) caching `StreamingParserEngine` drop-info per tokenizer with a bounded weakref LRU (removes per-request regex compilation overhead; zero logit change).
2. [`patches/draft4_apply.py`](patches/draft4_apply.py): lets vLLM build an NVFP4 **draft-only** `lm_head` copy (`draft_lm_head_quantization: "nvfp4"`) alongside an online FP8 per-channel target `lm_head`. Only the MTP drafter reads the NVFP4 head; exact target verification and output logits stay FP8 per-channel (or BF16 in `MODE=bf16head`).

The [runtime logs](results/precision.txt) record the exact kernels vLLM selected:

| Component | Original Mistral | Public `MODE=fast` | Public `MODE=bf16head` |
| --- | --- | --- | --- |
| Routed expert weights, 28 layers | MXFP4 | MXFP4 | MXFP4 |
| Routers, 28 layers | FP32 | FP32 | FP32 |
| Token embeddings | BF16 | BF16 | BF16 |
| Linear attention and expert projections, 120 linears | BF16 | MXFP8 | MXFP8 |
| Other MXFP8 linears | 88 | 88 | 88 |
| Target output projection (`lm_head`) | BF16 | FP8 per channel | BF16 |
| MTP draft output projection (draft-only) | shared | NVFP4 (Humming) | NVFP4 (Humming) |

The four safetensors files average **5.32 bits per parameter** on disk including scales and overhead ([storage audit](results/original-storage.csv)). A [`sparkrun`](https://github.com/spark-arena/sparkrun)-compatible recipe is included in [`nemochonk-95b.yaml`](nemochonk-95b.yaml).

### What we tested and reverted (0-CUDA screening on GB10)

Every lever was screened on the same stock checkpoint before locking `MODE=fast`:
- **Kept:** 120 MXFP8 dense projections + FP8 per-channel target head + NVFP4 draft-only head (`draft4_apply.py`) + PR #24 parser cache (`parser_apply.py`) + adaptive MTP `[[1,4,2],[5,10,1]]` -> `49.39` c1 / `201.18` c10 / `138.89` @ 100K c10 (`KL 0.0195`).
- **Kept as `MODE=bf16head`:** Unmodified BF16 target head + NVFP4 draft-only head -> `47.12` c1 / `201.73` c10 / `135.69` @ 100K c10 (`KL 0.0181`, `93.41%` top-1, `99.90%` top-5, `99.98%` top-10, `1.0009x` PPL).
- **Reverted — MTP-3 at low concurrency (`[[1,2,3],[3,4,2],[5,10,1]]`):** dropped solo decode from `49.6` to `43.8` (`-11.7%`).
- **Reverted — `VLLM_MISTRAL_GDN_VERIFY_GLUE=1`:** dropped solo decode from `49.6` to `44.9` (`-9.5%`).
- **Reverted — `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` (`K=7`):** booted and passed `19*21=399` and tool calling via a 15-line `SupportsEagle3` tap hook, but mean acceptance was `1.59-1.74` (`33.19` c1 / `115.71` c10), slower than native MTP-2 (`49.4` / `201.2`).
- **Not adopted — alternative engines:** `Relay-Engine` is source-available (not open-source) and quantizes the dense trunk to 4-bit NVFP4; `SmallTide v0.4.3` is a precompiled binary requiring a `+46.3 GiB` `.stide` sidecar and defaults to 4 lanes; `SparkChonk 0.4 Strict` (`45.1` c1 code / `42.4` prose) is slower than this 0-CUDA vLLM recipe (`49.4` c1 / `201.2` c10 / `138.9` @ 100K).

## Check quality

Both passes ran on the same NVIDIA GB10 against unmodified stock `MODE=reference` on identical token IDs. Moving from the morning OpenUncensored checkpoint (`KL 0.04592`) to official stock Mistral cut KL divergence by **2.36x** while raising speed at every concurrency.

| Fixed text | Scored tokens | KL lower bound (nats/tok) | Top-1 | Top-5 | Top-10 | Perplexity ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Sherlock Holmes](results/book.json) | 8,192 | **0.01946** | **93.29%** | **99.93%** | **100.00%** | **1.0039x** |
| [Eight short passages](results/mixed.json) | 286 | **0.01152** | **88.81%** | **100.00%** | **100.00%** | **0.9984x** |

On 8,192 scored tokens of Sherlock Holmes, perplexity shifted by just `+0.39%` (`1.0039x`, vs `+1.92%` before), `99.93%` of reference top-1 tokens stayed in the top-5 (`8,186/8,192`), and `100.00%` stayed in the top-10 (`8,192/8,192`). If you want an unmodified BF16 target head (`KL 0.01811`, `1.0009x` PPL), run `MODE=bf16head bash serve.sh`.

To reproduce on your own Spark, start with `MODE=reference bash serve.sh`, capture the reference, stop it, launch `bash serve.sh`, and score:

```bash
python3 quality.py reference.json --capture
python3 quality.py reference.json
```

For the 8,192-token Sherlock Holmes test, download the pinned text once and pass `--book holmes.txt` to both commands:

```bash
python3 - <<'PY'
from pathlib import Path
from urllib.request import urlopen
raw = urlopen("https://www.gutenberg.org/files/1661/1661-0.txt", timeout=60).read()
with Path("holmes.txt").open("xb") as f:
    f.write(raw[raw.index(b"*** START OF THE PROJECT GUTENBERG EBOOK"):])
PY
```

## Benchmark

Install Git and `uv` on the host. With the server running, run `bash benchmark.sh short` for depth-zero (`c=1,2,5,10`) or `bash benchmark.sh` for all 28 combinations (104 measurements) in the official Spark Arena v2 schedule. The script uses [llama-benchy](https://github.com/eugr/llama-benchy/tree/e9be344578cec17745066b220798b80a0d2686d3) with three measured runs, 2,048 new prompt tokens, 128 generated tokens, and prefix caching, verifying the converted Tekken tokenizer SHA-256 locally.

## How to read the results

[Live Spark Arena submission](https://spark-arena.com/benchmark/sub1797890350828) · [Generation comparisons](results/comparison.csv) · [All 104 measurements](results/results.csv) · [Timing](results/timing.csv) · [Per-case reports](results/) · [Tokenizer and schedule hashes](results/runtime.json)

The 21 December 2026 run used one NVIDIA GB10 (driver `615.71.09`, CUDA `13.2`, PyTorch `2.14.0+cu132`, vLLM `0.35.0rc1.dev1031+g5443de9e9`) inside the pinned vLLM nightly container (`5443de9e`) with Mistral's fork (`16916ca8`), `mistral-common 2.0.0rc1`, the `dedene` GB10 patch (`8245b361`), and the two pure-Python patches in `patches/`. All seven checkpoint files were verified against `weights.sha256`, 6,310 token IDs matched exactly between server and local tokenizer, smoke checks passed (`19 * 21 = 399` and OpenAI `get_weather` tool call), and all 104 Spark Arena v2 rows completed with `0` errors and `0` preemptions in 5,081 seconds.
