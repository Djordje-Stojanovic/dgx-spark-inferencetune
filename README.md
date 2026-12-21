# dgx-spark-inferencetune

Tuned, reproducible inference recipes for the NVIDIA DGX Spark (single GB10). One folder per model. Every number has raw receipts in its model folder.

## Models

| Model | Status | Decode c1 | Decode c10 | 100K c1 | 100K c10 | Quality (KLD) | Folder |
|---|---|---:|---:|---:|---:|---:|---|
| **Mistral 5 Nano 95B (NemoChonk)** | Ready | 46.15 tok/s | 158.60 tok/s | 43.99 tok/s | **113.50 tok/s** (`+54%`) | `>=0.0459` vs Mistral orig | [`nemochonk-95b/`](nemochonk-95b/) |
| **Qwen4 35B A3B** | Ready | **100.2 tok/s** (`+62%`) | **284.2 tok/s** (`+98%`) | **85.0 tok/s** (`+119%`) | **196.7 tok/s** (`+128%`) | `0.0247` vs BF16 | [`qwen4-35b-a3b/`](qwen4-35b-a3b/) |
| Qwen4 27B | Coming when released | | | | | | `qwen4-27b/` |

---

## Mistral 5 Nano 95B (NemoChonk)

Public single-GB10 recipe for [OpenUncensored's NemoChonk 95B-A7B](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/541ca7db5c66d9a4576f6f4afaf0ed1a1a5997c7) (95.2B total, 6.7B active) built for concurrent long-context chats: **113.50 tok/s combined across 10 chats at 100K history each** (**+54%** vs the best matching Spark Arena 40B–180B MoE entry at `73.68` tok/s, Dec 20 snapshot), winning **6 of 28** Arena cases (all at 32K–100K with 5 or 10 chats). Zero custom CUDA.

Keeps Mistral's native MXFP4 routed experts, FP32 routers, and BF16 embeddings, moves 120 dense projections to MXFP8 and the shared output head to FP8, with dynamic MTP (`2` draft tokens at 1–4 chats, `1` at 5–10), `304,640` context, and `65,536` max output tokens. Drift vs Mistral's original checkpoint on 8,192 positions: **0.04592 nats/token KL lower bound**, **89.39% top-1 agreement**, **1.0192× perplexity**.

![Ten-chat generation speed by history length on one Spark](nemochonk-95b/benchmark.png)

### For Your AI Agent: Copy This (`nemochonk-95b`)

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

### Manual Setup (`nemochonk-95b`)

You need one ARM64 DGX Spark (GB10), Docker with NVIDIA runtime, Python 3.10+, `hf` CLI, 110 GB free disk, and a free port 8000.

```bash
git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
cd dgx-spark-inferencetune/nemochonk-95b
bash serve.sh
```

Benchmark against the Spark Arena v2 grid (`short` for zero history, or omit for all 28 cases):

```bash
bash benchmark.sh short
```

Full precision breakdown, quality verification (`quality.py`), and all 104 receipts: [`nemochonk-95b/README.md`](nemochonk-95b/README.md).

---

## Qwen4 35B A3B

The fastest public Qwen4-35B-A3B recipe on NVIDIA DGX Spark: **+62% decode** (100.2 tok/s c1, 284.2 c10), **+66% prefill** (5,842 tok/s), **+119% at 100K context** (85.0 tok/s c1, 196.7 c10), **2.65M FP8 KV cache** at **0.0247 KLD** vs BF16. Zero custom CUDA.

Gains are against the previous best Spark Arena entries: 61.9 tok/s decode, 3,511 tok/s prefill, 38.8 tok/s at 100K context. The blue bar ([`sub1796609670356`](https://spark-arena.com/benchmark/sub1796609670356), 108.7 tok/s) is my custom heavy recipe, still in progress and not ready to release yet.

![Qwen4-35B-A3B on a single DGX Spark vs Spark Arena baselines](qwen4-35b-a3b/benchmark.png)

### For Your AI Agent: Copy This (`qwen4-35b-a3b`)

```text
Set up the fastest public Qwen4-35B-A3B recipe on my NVIDIA DGX Spark.
Repo: https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune (folder qwen4-35b-a3b/)

1. INSPECT FIRST. Change nothing yet. Run these and report what you find:
   - nvidia-smi                               (expect one NVIDIA GB10)
   - df -h ~                                  (need >= 60 GB free)
   - docker info | grep -i runtime            (need Docker with the NVIDIA runtime)
   - ss -ltn | grep ':8000 '                  (port 8000 must be free)
   - command -v sparkrun                      (is sparkrun installed?)
   - ls ~/spark-vllm-docker/run-recipe.sh; docker images | grep -E 'vllm-node|spark-vllm'
                                              (is eugr/spark-vllm-docker already here?)

2. STOP AND ASK ME. Do not download weights (~45 GB) or start a container until I answer:
   - Setup path: standalone `bash serve.sh` (default), or EUGR spark-vllm-docker if I already use it?
   - GPU_MEM_UTIL: keep the default 0.75?
   - Port: keep 8000?

3. AFTER I CONFIRM, ship it end to end:
   - git clone the repo, then cd dgx-spark-inferencetune/qwen4-35b-a3b
   - (cd patches && sha256sum -c SHA256SUMS)  every line must say OK
   - Standalone: bash serve.sh
     EUGR: follow "Option 2" in qwen4-35b-a3b/README.md
   - Wait until `curl -s http://localhost:<PORT>/v1/models` (default port 8000) lists "qwen".
     First boot downloads ~45 GB. Follow `docker logs -f qwen4-35b-a3b` (EUGR: vllm_node).
   - Verify: POST http://localhost:<PORT>/v1/chat/completions with model "qwen" and the question "What is 19 * 21?".
     The answer must contain 399.
   - Offer to run `sparkrun benchmark ./qwen4-35b-a3b.yaml --skip-run --solo --arena`
     and compare the result with receipts/benchmark.csv.

Rules: do not stop, remove or prune any container, image or cache that is already on the machine.
If a check fails, stop and show me the exact error.
Done when /v1/models lists "qwen" and the 19 * 21 check returns 399. Report the endpoint,
the setup path you used and each check that passed.
```

### Manual Setup (`qwen4-35b-a3b`)

You need one DGX Spark, Docker with the NVIDIA runtime, 60 GB of free disk and a free port 8000.

**Option 1: One command.** Serves an OpenAI API on `http://localhost:8000/v1`, model name `qwen`.

```bash
git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
cd dgx-spark-inferencetune/qwen4-35b-a3b
bash serve.sh
```

**Option 2: EUGR `spark-vllm-docker`.** For people who already run [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker). Start in `qwen4-35b-a3b/`.

```bash
bash eugr/install.sh ~/spark-vllm-docker    # your checkout path
cd ~/spark-vllm-docker
./hf-download.sh RadixArk/Qwen4-35B-A3B-Dflash2
./run-recipe.sh qwen4-35b-a3b-3patch --solo --setup
```

**Reproduce on Spark Arena.** With the server up, from `qwen4-35b-a3b/`:

```bash
sparkrun benchmark ./qwen4-35b-a3b.yaml --skip-run --solo --arena
```

Checks, knobs, traps and the full numbers: [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md).

---

By Djordje Stojanovic ([GitHub](https://github.com/Djordje-Stojanovic), [NVIDIA Forum](https://forums.developer.nvidia.com/u/djordjestojanovic1992/)). [MIT license](LICENSE).
