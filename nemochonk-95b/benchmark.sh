#!/usr/bin/env bash
# Full private run by default. Pass "short" for just the depth-zero sweep.
set -euo pipefail
case ${1:-full} in full|short) ;; *) echo "Use full or short" >&2; exit 2 ;; esac
out=$(mktemp -d "$PWD/nano-results.XXXXXXXX")
echo "Writing local files in $out"
docker exec -e CUDA_VISIBLE_DEVICES="" nemochonk-95b python3 -c \
 'from transformers.integrations.mistral.tokenizer import MistralConverter; print(MistralConverter("/weights/tekken.json").converted().to_str())' >"$out/tokenizer.json"
echo "bb66cead676098bc6293b9eb59607d44adbc06914674a707158dfd080996d7da  $out/tokenizer.json" | sha256sum -c -
here=$(cd "$(dirname "$0")" && pwd)
uv run --no-project --with 'git+https://github.com/eugr/llama-benchy.git@e9be344578cec17745066b220798b80a0d2686d3' \
  python "$here/grid.py" "$out" "${1:-full}" "${PORT:-8000}"
