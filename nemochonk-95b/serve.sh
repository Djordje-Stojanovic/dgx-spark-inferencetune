#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case ${MODE:-fast} in
  fast|bf16head)
    repo=mistralai/NemoChonk-Nano-95B-A7B-Preview
    rev=8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07
    manifest=weights.sha256 ;;
  reference)
    repo=mistralai/NemoChonk-Nano-95B-A7B-Preview
    rev=8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07
    manifest=original.sha256 ;;
  uncensored)
    repo=OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored
    rev=541ca7db5c66d9a4576f6f4afaf0ed1a1a5997c7
    manifest=uncensored.sha256 ;;
  *) echo "Use MODE=fast, MODE=bf16head, MODE=reference, or MODE=uncensored" >&2; exit 2 ;;
esac
port=${PORT:-8000}
cache=${CACHE_DIR:-$HOME/.cache/nemochonk-gb10}
image=nano-gb10:8245b36
[[ $(uname -m) == aarch64 ]] && nvidia-smi --query-gpu=name --format=csv,noheader | grep -Fxq 'NVIDIA GB10' || { echo "One NVIDIA GB10 required" >&2; exit 1; }
python3 - "$port" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PY
mkdir -p "$cache/$rev"
weights=$(realpath "$cache/$rev")
docker build -t "$image" 'https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark.git#8245b36188618aa11c3f30ad8553a2bff9423b27'
mapfile -t files < <(awk '{print $2}' "$manifest")
# Every start checks every byte. One sha256sum per file, four at a time: the four shards hash side by side.
check() { (cd "$weights" && xargs -P 4 -I{} sh -c 'printf "%s\n" "$1" | sha256sum -c -' _ {}) <"$manifest"; }
if ! check >/dev/null 2>&1; then
  HF_HUB_DISABLE_IMPLICIT_TOKEN=1 hf download "$repo" "${files[@]}" --revision "$rev" --local-dir "$weights"
  check
fi
exec docker run --rm --name nemochonk-95b --gpus all --ipc=host -p "127.0.0.1:$port:8000" \
  -v "$weights:/weights:ro" -v "$PWD/engine.sh:/engine.sh:ro" \
  -v "$PWD/patches:/patches:ro" \
  -v "$cache/kernels:/root/.cache" -e BIND=0.0.0.0 -e MODE="${MODE:-fast}" \
  --entrypoint /bin/bash "$image" /engine.sh /weights
