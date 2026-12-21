#!/usr/bin/env bash
# Apply the two pure-Python vLLM patches (0 custom CUDA):
#  1. parser_apply.py: PR #24 bounded weakref cache for StreamingParserEngine drop-info
#  2. draft4_apply.py: allow NVFP4 draft-only lm_head copy when target lm_head is FP8 per-channel
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
vllm_root=$(env CUDA_VISIBLE_DEVICES= python3 -P -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')
env CUDA_VISIBLE_DEVICES= python3 "$here/parser_apply.py" "$vllm_root/parser/engine/streaming_parser_engine.py"
env CUDA_VISIBLE_DEVICES= python3 "$here/draft4_apply.py" "$vllm_root"
