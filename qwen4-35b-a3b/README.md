# Qwen4-35B-A3B on One NVIDIA DGX Spark

The fastest public Qwen4-35B-A3B recipe on NVIDIA DGX Spark: **+62% decode** (100.2 tok/s c1, 284.2 c10), **+66% prefill** (5,842 tok/s), **+119% at 100K context** (85.0 tok/s c1, 196.7 c10), **2.65M FP8 KV cache** at **0.0247 KLD** vs BF16. Zero custom CUDA.

Gains are against the previous best Spark Arena entries: 61.9 tok/s decode, 3,511 tok/s prefill, 38.8 tok/s at 100K context.

![Qwen4-35B-A3B on a single DGX Spark vs Spark Arena baselines](benchmark.png)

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

### Option 1: One command

```bash
git clone https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune.git
cd dgx-spark-inferencetune/qwen4-35b-a3b
bash serve.sh
docker logs -f qwen4-35b-a3b    # first boot downloads ~45 GB
```

Check it:

```bash
curl -s http://localhost:8000/v1/models
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"What is 19 * 21?"}],"max_tokens":128,"reasoning_effort":"low"}'
```

Stop it with `bash serve.sh stop`. Knobs, all optional: `GPU_MEM_UTIL` (`0.75`), `MAX_MODEL_LEN` (`262144`), `PORT` (`8000`), `HF_HOME_HOST` (`~/.cache/huggingface`).

### Option 2: EUGR `spark-vllm-docker`

Already on [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker)? Put the recipe and its patch mod into your checkout. Run the first line from this folder:

```bash
bash eugr/install.sh ~/spark-vllm-docker                 # your checkout path
cd ~/spark-vllm-docker
./hf-download.sh RadixArk/Qwen4-35B-A3B-Dflash2          # draft model; --setup only fetches the target
./run-recipe.sh qwen4-35b-a3b-3patch --dry-run --solo    # preview, changes nothing
./run-recipe.sh qwen4-35b-a3b-3patch --solo --setup      # pull image, download target, patch, serve
```

`install.sh` adds `recipes/qwen4-35b-a3b-3patch.yaml` and `mods/qwen4-35b-a3b-3patch/` and touches nothing else. The launcher runs the mod's `run.sh` in the fresh container. It checks every SHA-256, then applies the three patches.

Add `-d` to run in the background. Override with `--gpu-mem`, `--port` and `--max-model-len`. Logs: `docker logs --tail 100 vllm_node`. Stop: `./launch-cluster.sh stop`.

I measured the numbers below with Option 1. Option 2 runs the same image, the same patches and the same `vllm serve` command. I dry-ran its recipe against `spark-vllm-docker` commit `3b70124`.

### Reproduce on Spark Arena

With the server up, run the official `@official/spark-arena-v2` suite and post your receipts on [Spark Arena](https://spark-arena.com):

```bash
sparkrun benchmark ./qwen4-35b-a3b.yaml --skip-run --solo --arena
```

Compare your CSV with [`receipts/benchmark.csv`](receipts/benchmark.csv).

## Numbers

Clean single GB10, `sparkrun 0.4.2`, `llama-benchy 0.4.0`, 104/104 tests, mean +/- std of 3 runs. Raw data: [`receipts/`](receipts/). Story: [`BLOG.md`](BLOG.md).

| Test (tok/s) | This recipe | Prev #1 (`szymon`, SGLang) | Prev best 100K (`janos`, vLLM MTP-3) |
|---|---:|---:|---:|
| `tg128` d=0, c1 | **100.2 +/- 10.2** (`1.62x`) | 61.9 | 42.6 |
| `tg128` d=0, c10 | **284.2 +/- 45.3** (`1.98x`) | 143.2 | 113.0 |
| `tg128` d=8192, c10 | **334.5 +/- 14.0** | 46.8 | 92.7 |
| `tg128` @ 100K, c1 | **85.0 +/- 11.3** (`2.19x`) | stops at 32K | 38.8 |
| `tg128` @ 100K, c10 | **196.7 +/- 4.2** (`2.28x`) | not run | 86.1 |
| `pp2048` d=0 / `ctx_pp` 100K (c1) | **5,842 / 6,441** | 3,511 / not run | 5,147 / 5,269 |

- **Quality vs BF16:** 0.0247 nats/token KLD, 95.75% top-1 agreement, 1.0001 PPL ratio. 4,133 positions, 3 live runs, official Qwen4 sampling (`T=1.0, top_p=0.95, top_k=20`). See [`kld.json`](receipts/kld.json).
- **Extended 5-metric quality verification vs BF16** (fresh single GB10 running `bash serve.sh`, [`extended_quality.json`](receipts/extended_quality.json)):
  - **BPB & PPL** (4,133 pos): BPB `0.2475` vs `0.2454` (`+0.0021`), PPL ratio `1.0049x` (`code 0.9948x`, `tool_json 0.9970x`).
  - **Token Agreement:** Top-1 `95.57%` (`77.1%` of flips land on BF16 rank-2), BF16-top1 in top-5 **`99.93%`**, ground-truth Top-1 `83.72%` vs BF16 `83.81%` (`-0.10 pp`).
  - **Tail-KLD & Calibration:** median KLD `0.00052`, mean `0.02407`, p95 `0.1206`, p99 `0.2835`; 15-bin ECE `0.02908` vs BF16 `0.02881` (`+0.00027`).
  - **Tool-Grammar Drift & Probe:** pure JSON delimiters KLD `0.00791` (8x tighter than prose `0.06329`), `98.88%` top-1; **15/15 (100%)** OpenAI tool-call probe pass, **15/15** valid JSON.
  - **Long-Context NIAH & 3-Needle RULER (100K-250K):** **16/16 (100%)** verbatim recovery (`3/3` multi-needle + `1/1` single-needle at 100K, 160K, 200K and 250K; `5,995-6,489` tok/s prefill, `85.8-128.0` tok/s decode).
- **No quality shortcuts:** FP8 KV cache (2.65M tokens at 262K context), no 4-bit KV, no W4A4 experts.
- **Variance:** draft acceptance changes with the prompt. The CSV includes `65K c1` at 105.4 +/- 24.3.

The blue bar ([`sub1796609670356`](https://spark-arena.com/benchmark/sub1796609670356), 108.7 tok/s) is my custom heavy recipe, still in progress and not ready to release yet. When it is polished I may release it with a guide too, and I see room for another 5-15% faster serving.

## What Is Inside

Two stock Hugging Face checkpoints, pinned by revision:

- [`kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn`](https://huggingface.co/kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn) (`629eca16`): NVFP4 experts on Marlin, block-FP8 dense and attention. Half the weight reads of full FP8.
- [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`cb9d9b21`): drafts 7 tokens at once, so one target pass verifies 8 positions.

Three small Python patches to vLLM in [`patches/`](patches/), each SHA-256 checked at launch, on the base image `myllmbox/qwen4-35b-a3b-vllm@sha256:0ce8fa44...`:

1. `s1-c`: aligns the QSA indexer ring for `K=7` and lets the drafter run quantized (NVFP4 MLP, FP8 attention).
2. `w5-07-sync-fix`: removes a GPU-to-CPU sync that stalled every draft round.
3. `w5-02-split128`: sends small batches (decode, verify) to the Humming kernel and large ones (prefill) to DeepGEMM.

## Traps I Already Hit

- **`sparkrun` hooks exit 137.** The base image sets `ENTRYPOINT ["vllm", "serve"]`. Clear it: `executor_config: {entrypoint: ""}` (already in the YAML) or `-o entrypoint=`.
- **Offline benchmark crashes on `gpt2`.** The checkpoint has no `tokenizer.json`, so `llama-benchy` falls back to `gpt2`. Cache `gpt2/tokenizer.json` (1.4 MB) before you pass `--offline`.
- **Marlin determinism.** Keep `VLLM_MARLIN_USE_ATOMIC_ADD=0`.
- **`pp2048` dips at 4K, 16K, 32K and 100K.** That is `--block-size 2176` re-prefilling partial prefix blocks, not throttling (8K and 65K dip less, and full `ctx_pp` holds 6,150-6,649 tok/s to 100K). Keep `GPU_MEM_UTIL` at `0.75` so the host keeps headroom.

## Next

All three diffs are small enough to upstream to vLLM. Qwen4-27B on DGX Spark is next when it is released.

By Djordje Stojanovic ([GitHub](https://github.com/Djordje-Stojanovic), [NVIDIA Forum](https://forums.developer.nvidia.com/u/djordjestojanovic1992/)). Credits: Qwen, Kenway Labs, RadixArk, vLLM, Marlin (IST-DASLab), FlashInfer, `myllmbox`, EUGR `spark-vllm-docker`. MIT license.
