#!/bin/bash
# Copy this recipe and its patch mod into an eugr/spark-vllm-docker checkout.
#   bash eugr/install.sh /path/to/spark-vllm-docker
# It adds two things and changes nothing else:
#   recipes/qwen4-35b-a3b-3patch.yaml
#   mods/qwen4-35b-a3b-3patch/   (run.sh + patches/)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
eugr=${1:?usage: bash eugr/install.sh /path/to/spark-vllm-docker}
[[ -f $eugr/run-recipe.sh && -d $eugr/recipes && -d $eugr/mods ]] || { echo "$eugr is not a spark-vllm-docker checkout" >&2; exit 1; }
(cd "$here/../patches" && sha256sum --quiet -c SHA256SUMS)
mod=$eugr/mods/qwen4-35b-a3b-3patch
rm -rf "$mod"
mkdir -p "$mod"
cp -r "$here/../patches" "$mod/patches"
cp "$here/run.sh" "$mod/run.sh"
chmod +x "$mod/run.sh"
cp "$here/qwen4-35b-a3b-3patch.yaml" "$eugr/recipes/"
echo "Installed. Next, in $eugr:"
echo "  ./hf-download.sh RadixArk/Qwen4-35B-A3B-Dflash2"
echo "  ./run-recipe.sh qwen4-35b-a3b-3patch --dry-run --solo"
echo "  ./run-recipe.sh qwen4-35b-a3b-3patch --solo --setup"
