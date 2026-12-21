#!/usr/bin/env bash
# Launch inside the pinned, public GB10 image (0 custom CUDA).
set -euo pipefail
weights=${1:-/weights}
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_ML5_FAST_MOE_ACT=1 VLLM_ML5_GDP_RECUR=1 VLLM_ML5_FUSED_MTP_GRAPH=1

if [[ -f /patches/apply.sh ]]; then
  bash /patches/apply.sh
fi

args=()
spec_cfg='{"method":"mtp","num_speculative_tokens":2,"num_speculative_tokens_per_batch_size":[[1,4,2],[5,10,1]]}'

case ${MODE:-fast} in
  fast|uncensored)
    export VLLM_SPARK_DRAFT_HEAD_QUANT=1
    config=$(python3 - "$weights/params.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    blocks = [c for c in json.load(f)["hybrid_layer_pattern"] if c in "M*"]
if len(blocks) != 40 or blocks.count("M") != 32:
    sys.exit("Unexpected checkpoint layout")
linear = "|".join(str(i) for i, block in enumerate(blocks) if block == "M")
print(json.dumps({"targets": {
    rf"re:^language_model\.model\.layers\.({linear})\.self_attn\.(wqkv_gate|o_proj)$": "mxfp8",
    r"re:^language_model\.model\.layers\.\d+\.mlp\.routed_expert_(down|up)_proj$": "mxfp8",
    r"re:^language_model\.lm_head$": "fp8_per_channel"
}}))
PY
)
    spec_cfg='{"method":"mtp","num_speculative_tokens":2,"num_speculative_tokens_per_batch_size":[[1,4,2],[5,10,1]],"draft_lm_head_quantization":"nvfp4"}'
    args+=(--quantization-config "$config") ;;
  bf16head)
    export VLLM_SPARK_DRAFT_HEAD_QUANT=1
    config=$(python3 - "$weights/params.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    blocks = [c for c in json.load(f)["hybrid_layer_pattern"] if c in "M*"]
if len(blocks) != 40 or blocks.count("M") != 32:
    sys.exit("Unexpected checkpoint layout")
linear = "|".join(str(i) for i, block in enumerate(blocks) if block == "M")
print(json.dumps({"targets": {
    rf"re:^language_model\.model\.layers\.({linear})\.self_attn\.(wqkv_gate|o_proj)$": "mxfp8",
    r"re:^language_model\.model\.layers\.\d+\.mlp\.routed_expert_(down|up)_proj$": "mxfp8"
}}))
PY
)
    spec_cfg='{"method":"mtp","num_speculative_tokens":2,"num_speculative_tokens_per_batch_size":[[1,4,2],[5,10,1]],"draft_lm_head_quantization":"nvfp4"}'
    args+=(--quantization-config "$config") ;;
  reference)
    # Native checkpoint precision, same tokenizer and draft schedule.
    ;;
  *) echo "Use MODE=fast, MODE=bf16head, MODE=reference, or MODE=uncensored" >&2; exit 2 ;;
esac

exec taskset -c 5-9,15-19 vllm serve "$weights" \
  --served-model-name nano --host "${BIND:-127.0.0.1}" --port 8000 \
  --config-format mistral --tokenizer-mode mistral --load-format mistral \
  --tool-call-parser mistral --reasoning-parser mistral --enable-auto-tool-choice \
  --gpu-memory-utilization 0.75 --kv-cache-memory-bytes 17179869184 \
  --max-model-len 304640 --max-num-seqs 10 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --enable-chunked-prefill \
  --kernel-config '{"linear_backend_per_quant":{"mxfp8":"b12x"}}' \
  --speculative-config "$spec_cfg" \
  --override-generation-config '{"temperature":1.0,"top_p":1.0,"min_p":0.005,"max_new_tokens":65536}' \
  "${args[@]}"
