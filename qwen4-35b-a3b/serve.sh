#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (NVFP4 experts + FP8 dense + DFlash2 K=7) on one DGX Spark / GB10.
#   bash serve.sh            # start container; OpenAI API on http://localhost:8000/v1, model name "qwen"
#   bash serve.sh stop       # stop and remove the container
#   bash serve.sh inside     # run directly inside a myllmbox/qwen4-35b-a3b-vllm container
# Env: GPU_MEM_UTIL (default 0.75), MAX_MODEL_LEN (default 262144), PORT (default 8000),
#      HF_HOME_HOST (default ~/.cache/huggingface; weights download once at the pinned revisions).
set -euo pipefail
image=myllmbox/qwen4-35b-a3b-vllm@sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34
name=qwen4-35b-a3b
here=$(cd "$(dirname "$0")" && pwd)

if [[ ${1:-} == inside ]]; then
    bash "$here/patches/apply.sh"
    exec env \
        W5_DENSE_SPLIT=128 \
        W5_NO_DEPTH_OBSERVE=1 \
        VLLM_ENGINE_READY_TIMEOUT_S=1800 \
        VLLM_MARLIN_USE_ATOMIC_ADD=0 \
        TORCH_CUDA_ARCH_LIST=12.1a \
        FLASHINFER_CUDA_ARCH_LIST=12.1a \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        MALLOC_MMAP_THRESHOLD_=65536 \
        MALLOC_TRIM_THRESHOLD_=131072 \
        VLLM_USE_RUST_FRONTEND=1 \
        MBX_DEPTH_MODE=off \
        MBX_DEPTH_SYNCFREE=1 \
        MBX_DFLASH_DRAFT_HEAD=nvfp4 \
        taskset -c 5-9,15-19 vllm serve kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn \
        --revision 629eca1696ea76aa640a5aee0b5cd9945480eccf \
        --served-model-name qwen \
        --host 0.0.0.0 --port 8000 \
        --trust-remote-code \
        --moe-backend marlin \
        --kv-cache-dtype fp8 \
        --attention-config.indexer_kv_dtype fp8 \
        --engram-config '{"cpu_offload":false,"disk_offload":false}' \
        --gpu-memory-utilization "${GPU_MEM_UTIL:-0.75}" \
        --max-model-len "${MAX_MODEL_LEN:-262144}" \
        --max-num-batched-tokens 32768 \
        --max-num-seqs 16 \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --disable-flashinfer-autotune \
        --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
        --speculative-config '{"num_speculative_tokens": 7, "method": "dflash", "model": "RadixArk/Qwen4-35B-A3B-Dflash2", "revision": "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7", "draft_sample_method": "probabilistic", "rejection_sample_method": "block", "kv_cache_dtype": "bfloat16", "quantization_config": {"targets": {"re:.*\\.mlp\\.(gate_up_proj|down_proj)$": "nvfp4_weight_only", "re:.*\\.fc$": "nvfp4_weight_only", "re:.*\\.self_attn\\.(qkv_proj|o_proj)$": "fp8_per_block"}}}' \
        --tool-call-parser qwen4 \
        --reasoning-parser qwen4 \
        --enable-auto-tool-choice \
        --override-generation-config '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0}' \
        --mamba-ssm-cache-dtype bfloat16 \
        --block-size 2176
fi

if [[ ${1:-} == stop ]]; then docker rm -f "$name" 2>/dev/null || true; exit 0; fi
port=${PORT:-8000}
hf=${HF_HOME_HOST:-$HOME/.cache/huggingface}
mkdir -p "$hf"
docker inspect "$name" >/dev/null 2>&1 && { echo "Container $name exists; run: bash $0 stop" >&2; exit 1; }
docker run -d --name "$name" --gpus all --ipc=host -p "$port:8000" \
    -e GPU_MEM_UTIL -e MAX_MODEL_LEN \
    -v "$here:/recipe:ro" -v "$hf:/root/.cache/huggingface" \
    --entrypoint bash "$image" /recipe/serve.sh inside >/dev/null
echo "Started $name. First boot downloads ~45 GB at pinned revisions. Follow logs: docker logs -f $name"
echo "Ready when this responds: curl -s http://localhost:$port/v1/models"
