# dgx-spark-inferencetune

Tuned, reproducible inference recipes for the NVIDIA DGX Spark. One folder per model.

- [Mistral 5 Nano 95B (NemoChonk)](nemochonk-95b/) · **113.50 tok/s across 10 chats at 100K history each** · [chart](nemochonk-95b/benchmark.png) · [quality vs original Mistral](nemochonk-95b/#check-quality)
- [Qwen4 35B A3B](qwen4-35b-a3b/) · launch commands and benchmark results

## Qwen4 35B A3B

The fastest public Qwen4-35B-A3B recipe on NVIDIA DGX Spark: **+62% decode** (100.2 tok/s c1, 284.2 c10), **+66% prefill** (5,842 tok/s), **+119% at 100K context** (85.0 tok/s c1, 196.7 c10), **2.65M FP8 KV cache** at **0.0247 KLD** vs BF16. Zero custom CUDA.

![Qwen4-35B-A3B on a single DGX Spark vs Spark Arena baselines](qwen4-35b-a3b/benchmark.png)

## For Your AI Agent: Copy This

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

## Manual Setup (Humans)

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

## Models

| Model | Status | Decode c1 | Decode c10 | 100K c1 | KLD vs BF16 | Folder |
|---|---|---:|---:|---:|---:|---|
| Qwen4-35B-A3B | Ready | 100.2 tok/s | 284.2 tok/s | 85.0 tok/s | 0.0247 | [`qwen4-35b-a3b/`](qwen4-35b-a3b/) |
| Qwen4-27B | Coming when it is released | | | | | `qwen4-27b/` |

Gains in the headline are against the previous best Spark Arena entries: 61.9 tok/s decode, 3,511 tok/s prefill, 38.8 tok/s at 100K context. Every number has a raw receipt in the model folder.

The blue bar ([`sub1796609670356`](https://spark-arena.com/benchmark/sub1796609670356), 108.7 tok/s) is my custom heavy recipe, still in progress and not ready to release yet. When it is polished I may release it with a guide too, and I see room for another 5-15% faster serving.

By Djordje Stojanovic ([GitHub](https://github.com/Djordje-Stojanovic), [NVIDIA Forum](https://forums.developer.nvidia.com/u/djordjestojanovic1992/)). [MIT license](LICENSE).
